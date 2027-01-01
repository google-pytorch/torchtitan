# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast

from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.components.optim import Optim
from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optim.optimizer import default_adamw
from torchtitan.config import derive
from torchtitan.config.configs import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    ContextParallelTransform,
    apply_transforms,
)
from torchtitan.experiments.tpu.tpu_job_config import TPUTrainerConfig
from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu.components.datasets import (
    c4_test_dataloader,
)
from torchtitan.experiments.tpu.components.expert_parallel import (
    enable_expert_parallel,
    tune_expert_parallel,
)
from torchtitan.experiments.tpu.components.ffn import (
    TpuSingleProjPackedFeedForward,
)
from torchtitan.experiments.tpu.components.grouped_experts import (
    GmmV2SwigluTilings,
    TpuGroupedExperts,
    TpuGroupedExpertsConverter,
)
from torchtitan.experiments.tpu.components.loss import PallasCrossEntropyLoss
from torchtitan.experiments.tpu.components.packed_sdpa import use_packed_document_sdpa
from torchtitan.experiments.tpu.components.remat_regions import (
    ATTENTION_INDEXER_MASK,
    ATTENTION_INNER_ATTENTION,
    MOE_ROE_ROUTING,
    MOE_ROUTING,
)
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
    TpuRoutedExpertsConverter,
    TpuTokenDispatcherConverter,
)
from torchtitan.experiments.tpu.deepseek_v3 import model_registry
from torchtitan.experiments.tpu.deepseek_v3.mla_attention import (
    TpuMLAAttentionConverter,
)
from torchtitan.experiments.tpu.deepseek_v32 import with_indexer
from torchtitan.experiments.tpu.distributed.cp_attention import (
    KVAllGatherCPScaledDotProductInnerAttention,
    tpu_cp_load_balancer,
)
from torchtitan.experiments.tpu.graph_trainer.config import (
    DualScPinOp,
    DualSparseCoreConfig,
    GraphSplitterConfig,
    TpuGraphTrainerCompileConfig,
    TpuGraphTrainerOptimizerCompileMode,
)
from torchtitan.experiments.tpu.graph_trainer.deepseek_v3 import (
    TpuGraphTrainerDeepSeekV3Model,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
    TpuGraphTrainer,
)
from torchtitan.experiments.tpu.kernels import fp8_linear
from torchtitan.experiments.tpu.tpu_job_config import (
    LossKernelConfig,
    SplashAttentionKernelConfig,
    TPUConfig,
)
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.moe import MoE, MoELoadBalanceAuxLoss
from torchtitan.models.deepseek_v3.model import DeepSeekV3Model
from torchtitan.observability.profiler import Profiler


_FUSED_LOSS_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.fused_loss.fused_loss_lm_head"
)
_DISCARDED_TOKEN_COUNTER_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.discarded_token_counter"
    ".tpu_discarded_token_counter"
)
# DeepSeek-V3's `ComplexRoPE` calls `view_as_complex`, which cannot be traced
# inside a higher-order op such as `scan`; see `overrides/real_rope.py`. The
# rewrite is bit-identical.
_REAL_ROPE_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.real_rope"
    ".tpu_real_arithmetic_complex_rope"
)

# libtpu flags from the Qwen3-235B offload recipe (qwen3/config_registry.py:
# _Q235_COMPILED_OFFLOAD_FLAGS). On the full 671B model at 256 chips, the
# tuning flags together gave +1.8% tok/s against the same recipe with only
# the memory/correctness entries below (same job). Not measured one by one.
_DSV3_671B_OFFLOAD_FLAGS = tpu_flags.merge_flags(
    tpu_flags.TPU7X_THROUGHPUT_P_STATE,
    tpu_flags.SPARSECORE_LATENCY_HIDING_SCHEDULER,
    tpu_flags.DUAL_SPARSECORE_REDUCE_SCATTER,
    {
        "xla_tpu_scoped_vmem_limit_kib": 131072,
        # Keep activation host copies off SparseCore, where the FSDP
        # collectives run.
        "xla_tpu_enable_offloading_copy_to_sparsecore": False,
        # Prove copy/overwrite ordering across donated aliases instead of
        # snapshotting activations defensively.
        "xla_tpu_copy_insertion_use_region_analysis": True,
        "xla_tpu_copy_insertion_use_region_analysis_limit": 1000,
        # The native non-leading-axis FSDP gathers (wkv_a; at 512 ranks also
        # the expert banks and the router gate) need async all-gathers kept as
        # all-gathers rather than rewritten to all-reduce plus slice.
        "xla_tpu_prefer_async_allgather_to_allreduce": True,
    },
)

# TPU v6e only. The expert matmul tiles in `_deepseek_v3_671b_fsdp` are sized
# for a TPU7x core's 64 MiB of VMEM: W2's forward holds a [1024, 7168] bf16
# weight block (14 MiB, 28 double-buffered) and needs 58 MiB in all, over
# v6e's 32 MiB default scoped limit (E1001 CompileTimeScopedVmemOom).
_V6E_FLAGS = tpu_flags.merge_flags({"xla_tpu_scoped_vmem_limit_kib": 65536})


def _tpu_moe_converters() -> list:
  return [
      TpuTokenDispatcherConverter.Config(),
      TpuGroupedExpertsConverter.Config(),
      TpuRoutedExpertsConverter.Config(),
  ]


def _enable_pallas_cross_entropy(config: TPUTrainerConfig) -> None:
  """Select the fused loss and its pre-construction LM-head override together."""
  config.loss = PallasCrossEntropyLoss.Config()
  if _FUSED_LOSS_OVERRIDE not in config.override.imports:
    config.override.imports.append(_FUSED_LOSS_OVERRIDE)


def _disable_expert_bias_balancer(config: TPUTrainerConfig) -> None:
  """Turn off the expert-bias balancer, keeping DeepSeek's aux loss.

  The balancer (``load_balance_coeff``) updates ``expert_bias`` in place from
  a counter that the router's forward accumulates; neither has been exercised
  on the TPU graph path. DeepSeek-V3's own microbatch-wise aux loss (coeff 1e-3,
  computed locally with no collective) stays on. This is a numerics change
  against upstream: recipes that call this are labelled as such.
  """
  assert config.model is not None
  for _, moe, _, _ in config.model.traverse(MoE.Config):
    moe.load_balance_coeff = None


def deepseek_v3_debugmodel() -> TPUTrainerConfig:
  """DeepSeek-v3 debug model configuration for TPU."""
  return TPUTrainerConfig(
      loss=CrossEntropyLoss.Config(),
      hf_assets_path="./tests/assets/tokenizer",
      metrics=MetricsProcessor.Config(log_freq=1),
      # No Splash patch: the SDPA itself must mask the packed documents.
      model=use_packed_document_sdpa(
          model_registry("debugmodel", attn_backend="sdpa")
      ),
      dataloader=c4_test_dataloader(),
      optim=Optim.Config(
          optimizer=default_adamw(lr=8e-4, implementation="foreach"),
          lr_scheduler=LRSchedulersContainer.Config(
              warmup_steps=2,
              decay_ratio=0.8,
              decay_type="linear",
              min_lr_factor=0.0,
          ),
      ),
      training=TrainingConfig(
          num_tokens_per_microbatch_per_dp_rank=8 * 2048,
          max_context_length=2048,
          steps=10,
      ),
      parallelism=ParallelismConfig(
          expert_parallel_degree=1,
      ),
      checkpointer=None,
      activation_checkpoint=SelectiveAC.Config(),
  )


def graph_trainer_deepseek_v3_debugmodel() -> TpuGraphTrainer.Config:
  """DeepSeek-v3 debug model using TPU GraphTrainer."""
  config = TpuGraphTrainer.Config.from_tpu_trainer_config(
      deepseek_v3_debugmodel(), TpuGraphTrainerDeepSeekV3Model.Config
  )
  config.compile = TpuGraphTrainerCompileConfig(
      enable=True,
      components=["model"],
  )
  return config


def _with_tpu_kernels(config: TPUTrainerConfig) -> None:
  """TPU MoE modules, SimpleFSDP, and Tokamax Splash for MLA attention.

  Tokamax Splash takes MLA's unequal head dims (q/k 192, v 128) and turns the
  per-document positions into segment ids, so packed rows stop attending
  across documents as they do under the plain ``sdpa`` backend. Every query
  head has its own K/V head here, so there is nothing to stack.
  """
  assert config.model is not None
  model = config.model
  for converter in _tpu_moe_converters():
    model = converter.build().convert(model)
  config.model = model
  _disable_expert_bias_balancer(config)
  config.parallelism = ParallelismConfig(
      use_simple_fsdp=True,
      data_parallel_shard_degree=-1,
      expert_parallel_degree=1,
  )
  config.splash_attention_kernel = SplashAttentionKernelConfig(
      use_splash_attention_kernel=True,
      use_tokamax_splash_attention_kernel=True,
      # Tokamax has no document-aware block skipping; segment ids still mask
      # packed documents exactly.
      sa_use_document_aware_block_skipping=False,
  )
  # Shardy HLO sharding v3 (on by default since libtpu 0.0.48) segfaults in
  # mlir::sdy::buildTensorFactorShardings on GraphTrainer; see qwen3_moe_30b.
  config.xla_flags = tpu_flags.merge_flags(
      config.xla_flags,
      xla_enable_hlo_sharding_v3=False,
  )


def deepseek_v3_debugmodel_tokamax() -> TPUTrainerConfig:
  """Debug model on the TPU stack: TPU MoE, SimpleFSDP, Tokamax Splash.

  The eager / per-block compile reference for the GraphTrainer recipe below.
  Numerics differ from ``deepseek_v3_debugmodel`` by design: document-masked
  attention instead of causal-only, and no expert-bias balancer
  (``_disable_expert_bias_balancer``).
  """
  config = deepseek_v3_debugmodel()
  _with_tpu_kernels(config)
  return config


def graph_trainer_deepseek_v3_debugmodel_tokamax() -> TpuGraphTrainer.Config:
  """``deepseek_v3_debugmodel_tokamax`` on the TPU GraphTrainer.

  One graph-split executable per layer, with layer-boundary host offload.
  Compiled as one program instead, XLA fails in the vmapped Tokamax forward
  ("reshape should have supported layout before reaching the emitter", libtpu
  0.0.47); split, each layer compiles.
  """
  config = TpuGraphTrainer.Config.from_tpu_trainer_config(
      deepseek_v3_debugmodel_tokamax(), TpuGraphTrainerDeepSeekV3Model.Config
  )
  config.parallelism.fsdp_reshard_after_forward = "always"
  config.compile = TpuGraphTrainerCompileConfig(
      enable=True,
      components=["model"],
      memory_policy="full_and_offload",
  )
  split = config.compile.graph_split
  split.enabled = True
  split.forward_layers_per_executable = 1
  split.forward_isolate_prefix = True
  split.backward_partition_mode = "by_layer"
  split.backward_layers_per_executable = 1
  split.cpu_offload_prefetch_executables = 1
  return config


# DeepSeek-V3 671B's depth and routed-expert count (``model_registry("671B")``).
_NUM_DENSE_LAYERS_671B = 3
_NUM_MOE_LAYERS_671B = 58
_NUM_ROUTED_EXPERTS_671B = 256
# 671B's group-limited routing (``model_registry("671B")``): experts form 8
# groups and each token picks its experts from its best 4 groups.
_NUM_EXPERT_GROUPS_671B = 8
_NUM_LIMITED_GROUPS_671B = 4


def _set_moe_to_deepseek_v3_routing(
    model_config: DeepSeekV3Model.Config, num_experts: int
) -> None:
  """Sets the routed-expert count and DeepSeek-V3's routing, minus two features.

  Each token picks its top 8 experts from its best 4 of 8 expert groups, as
  upstream's ``deepseek_v3`` 671B flavor and MaxText's
  deepseek3-671b-lineage.yml route. Both also nudge a per-expert bias toward
  balanced load every step (``load_balance_coeff``) and add a load-balancing
  aux loss; these recipes keep both off until each is shown to work on the TPU
  graph path (the bias update has not been tested there). The ``*_scan_aux``
  recipes turn the sequence-wise aux loss back on (``_enable_sequence_aux_loss``).
  The stock tpu-recipes deepseek3-671b TPU7x recipes also turn groups off, so
  step times from before groups were on here compare with those, not with these
  recipes.
  """
  for _, moe, _, _ in model_config.traverse(MoE.Config):
    moe.num_experts = num_experts
    moe.load_balance_coeff = None
    moe.router.num_experts = num_experts
    moe.router.gate.out_features = num_experts
    moe.router.num_expert_groups = _NUM_EXPERT_GROUPS_671B
    moe.router.num_limited_groups = _NUM_LIMITED_GROUPS_671B
    moe.router.aux_loss = None
    moe.routed_experts.inner_experts.num_experts = num_experts
    moe.routed_experts.token_dispatcher.num_experts = num_experts


# Sequence-wise balance loss weight: upstream DeepSeek-V3's aux_loss_coeff.
# (The DeepSeek-V3 paper uses 1e-4; MaxText Lineage uses 0.01.)
_SEQUENCE_AUX_LOSS_COEFF = 1e-3


def _enable_sequence_aux_loss(config: TpuGraphTrainer.Config) -> None:
  """Adds DeepSeek-V3's sequence-wise balance loss to every MoE router.

  This is DeepSeek-V3's loss (Eqs 17-20), counting each token's actual
  group-limited expert picks; coeff 1e-3 as in upstream DeepSeek-V3. It is
  not Lineage's loss: Lineage counts a plain top-k with no group limit.

  ``MoELoadBalanceAuxLoss`` runs under scan: with the routing metrics off it
  writes no buffer in the forward, while DeepSeek-V3's own aux loss does. The
  optimizer hooks are the model class's (``DeepSeekV3Model``: the MoE
  load-balancing hook, and the aux-loss zero hook, which skips this loss since
  it has no buffer).
  Limit: the value is not logged (routing metrics are off).
  """
  assert config.model is not None
  for _, moe, _, _ in config.model.traverse(MoE.Config):
    moe.router.aux_loss = MoELoadBalanceAuxLoss.Config(
        type="sequence_wise",
        top_k=moe.router.top_k,
        coeff=_SEQUENCE_AUX_LOSS_COEFF,
    )


def _deepseek_v3_671b_fsdp(
    *,
    num_moe_layers: int,
    num_experts: int,
    seqs_per_rank: int,
    num_dense_layers: int = 1,
    seq_len: int = 4096,
) -> TpuGraphTrainer.Config:
  """DeepSeek-V3 671B with ``num_dense_layers`` dense and ``num_moe_layers`` MoE layers.

  Builds the full model (3 dense + 58 MoE, 256 experts) and its smaller proxies;
  every layer keeps the 671B shapes. Tokamax Splash attention, Pallas grouped
  matmuls, FSDP only, full rematerialization with host offload at layer
  boundaries. Routing: see ``_set_moe_to_deepseek_v3_routing``; MTP off.
  Random weights, test tokenizer and the local C4 sample, so it runs without
  assets.
  """
  from torchtitan.models.common.rope import ComplexRoPE  # pylint: disable=g-import-not-at-top

  base = TPUTrainerConfig(
      loss=CrossEntropyLoss.Config(),
      hf_assets_path="./tests/assets/tokenizer",
      metrics=MetricsProcessor.Config(log_freq=1),
      model=model_registry("671B", seq_len=min(seq_len, 4096)),
      dataloader=c4_test_dataloader(),
      optim=Optim.Config(
          optimizer=default_adamw(lr=2.2e-4, implementation="fused"),
          # Upstream 671B schedule (torchtitan_recipes/models/deepseek_v3.py).
          # A 2-step warmup from random init spikes the loss and collapses routing
          # onto 8 experts per layer.
          lr_scheduler=LRSchedulersContainer.Config(
              warmup_steps=2000,
              # Upstream's training.steps. Short runs keep the same warmup ramp
              # instead of shrinking it to training.steps
              # (components/optim/lr_scheduler.py).
              total_steps=10000,
              decay_ratio=0.8,
              decay_type="cosine",
              min_lr_factor=0.1,
          ),
      ),
      training=TrainingConfig(
          max_context_length=min(seq_len, 4096),
          num_tokens_per_microbatch_per_dp_rank=seqs_per_rank * seq_len,
          steps=20,
      ),
      checkpointer=None,
      profiler=Profiler.Config(enable_profiling=False),
      validator=None,
      tpu_config=TPUConfig(),
      loss_kernel=LossKernelConfig(use_loss_kernel=False),
  )
  _with_tpu_kernels(base)
  base.training.max_context_length = seq_len
  assert base.model is not None
  model_config = cast(DeepSeekV3Model.Config, base.model)
  model_config.max_context_length = max(
      model_config.max_context_length, seq_len
  )
  for _, rope, _, _ in model_config.traverse(ComplexRoPE.Config):
    rope.max_context_length = max(rope.max_context_length, seq_len)
  _enable_pallas_cross_entropy(base)
  base.parallelism = ParallelismConfig(
      use_simple_fsdp=True,
      enable_tpu_topo_mesh=True,
      data_parallel_shard_degree=-1,
      expert_parallel_degree=1,
      fsdp_reshard_after_forward="always",
  )
  # 671B's layers 0-2 are dense, 3-60 MoE: keep the last dense layers and the
  # first MoE layers.
  first_layer = _NUM_DENSE_LAYERS_671B - num_dense_layers
  end_layer = _NUM_DENSE_LAYERS_671B + num_moe_layers
  model_config.layers = model_config.layers[first_layer:end_layer]
  _set_moe_to_deepseek_v3_routing(model_config, num_experts)
  for _, experts, _, _ in model_config.traverse(TpuGroupedExperts.Config):
    experts.use_pallas_grouped_mm = True
    # The paired W1/W3 kernel holds a whole W1 and W3 block in VMEM at once,
    # which overflows a TPU7x core; the unpaired kernel holds one.
    experts.use_pallas_paired_grouped_mm = False
    # A whole [7168, 2048] bf16 expert block (28 MiB, 56 double-buffered)
    # overflows a TPU7x core's 64 MiB VMEM: tile K by 1024 (divides D = 7168 and
    # F = 2048), rows by 512 (MaxText's GMM default).
    experts.pallas_grouped_mm_tile_m = 512
    experts.pallas_grouped_mm_tile_k = 1024
    experts.use_kernel_native_weight_layout = True
    # dWeight: K tiles of 1024. W2's N axis (D) is halved: whole, its block
    # needs just over 64 MiB.
    experts.pallas_grouped_mm_tgmm_tiling = (512, 1024, 0)
    experts.pallas_grouped_mm_w2_tgmm_tiling = (256, 1024, 3584)
    # When 256 experts don't divide the ranks (512), W2 is sharded on D and
    # stored [E, D, F]: tile D, keep F whole.
    experts.pallas_grouped_mm_w2_transposed_tgmm_tiling = (256, 0, 1024)

  config = TpuGraphTrainer.Config.from_tpu_trainer_config(
      base, TpuGraphTrainerDeepSeekV3Model.Config
  )
  config.compile = TpuGraphTrainerCompileConfig(
      enable=True,
      backend="tpu",
      components=["model"],
      memory_policy="full_and_offload",
      compile_grad_norm=True,
      enable_remat_barriers=False,
      fsdp_barrier_policy="none",
      optimizer_compile="eager",
  )
  split = config.compile.graph_split
  split.enabled = True
  split.forward_layers_per_executable = 1
  split.forward_isolate_prefix = True
  # Each layer's gradient reduce-scatter runs in its own backward executable,
  # so only one layer's gradients are live at a time.
  split.backward_partition_mode = "by_layer"
  split.backward_layers_per_executable = 1
  split.cpu_offload_prefetch_executables = 1
  split.expert_all_gathers_under_splash = True
  return config


def deepseek_v3_671b_proxy() -> TpuGraphTrainer.Config:
  """671B-width proxy for 8 chips (TPU v6e-8): 1 dense + 3 MoE layers.

  32 routed experts at 1 x 4096 tokens per rank keep the routed rows per expert
  per rank (4096 x 8 / 32 = 1,024) equal to the full model's at 128 chips
  (8 x 4096 x 8 / 256). 64 experts (11.6B params, ~23 GB/chip of fp32 states)
  ran out of HBM on 32 GB v6e chips. The tpu7x flags do not apply here; the
  only libtpu flag is the scoped VMEM limit (``_V6E_FLAGS``).
  """
  config = _deepseek_v3_671b_fsdp(
      num_moe_layers=3, num_experts=32, seqs_per_rank=1
  )
  config.libtpu_init_flags = tpu_flags.merge_flags(
      config.libtpu_init_flags, _V6E_FLAGS
  )
  return config


def _scale_to_tpu7x_slice(
    config: TpuGraphTrainer.Config,
    num_ranks: int,
    *,
    cp_degree: int = 1,
    hierarchical_rs: bool = True,
) -> None:
  """FSDP (x optional CP) over all ``num_ranks`` TensorCores of a TPU7x slice.

  Hierarchical n-D reduce-scatter lowering, as in the Qwen3-235B 4x4x4 recipe.
  """
  if num_ranks % cp_degree != 0:
    raise ValueError(
        f"num_ranks ({num_ranks}) must be divisible by cp_degree ({cp_degree})."
    )
  dp_degree = num_ranks // cp_degree
  config.parallelism.data_parallel_shard_degree = dp_degree
  config.training.num_tokens_per_train_step = (
      dp_degree * config.training.num_tokens_per_microbatch_per_dp_rank
  )
  flag_bundles = [config.libtpu_init_flags, _DSV3_671B_OFFLOAD_FLAGS]
  if hierarchical_rs:
    flag_bundles.append(tpu_flags.HIERARCHICAL_REDUCE_SCATTER)
  config.libtpu_init_flags = tpu_flags.merge_flags(*flag_bundles)
  # bf16 gradient reduce-scatter (as MaxText): one MoE layer's expert gradients
  # are 42 GiB in fp32.
  config.training.mixed_precision_reduce = "bfloat16"


def deepseek_v3_671b_proxy_4x4x4() -> TpuGraphTrainer.Config:
  """671B-width proxy on a TPU7x 4x4x4 slice (128 ranks): 1 dense + 7 MoE.

  All 256 routed experts and the full model's 8 x 4096 tokens per rank.
  """
  config = _deepseek_v3_671b_fsdp(
      num_moe_layers=7,
      num_experts=_NUM_ROUTED_EXPERTS_671B,
      seqs_per_rank=8,
  )
  _scale_to_tpu7x_slice(config, num_ranks=128)
  return config


def deepseek_v3_671b_proxy_4x4x8() -> TpuGraphTrainer.Config:
  """The 4x4x4 proxy on a TPU7x 4x4x8 slice (256 ranks), the full model's slice.

  Each layer does the same per-rank work as in ``deepseek_v3_671b_fsdp_4x4x8``,
  with 8 of its 61 layers, so the gap between the two comes from depth
  (optimizer step, host offload, compile).
  """
  config = _deepseek_v3_671b_fsdp(
      num_moe_layers=7,
      num_experts=_NUM_ROUTED_EXPERTS_671B,
      seqs_per_rank=8,
  )
  _scale_to_tpu7x_slice(config, num_ranks=256)
  return config


def deepseek_v3_671b_fsdp_4x4x8() -> TpuGraphTrainer.Config:
  """The full DeepSeek-V3 671B (3 dense + 58 MoE layers) on a TPU7x 4x4x8.

  FSDP over 256 ranks, 8 x 4096 tokens per rank, as the stock MaxText
  ``4k-*-tpu7x-4x4x8`` recipes (pure FSDP, 16 sequences per chip). fp32
  parameters, gradients and Adam states are 671B x 16 B / 256 = 39 GiB per
  rank; one MoE layer gathered in bf16 adds 21 GiB.
  """
  config = _deepseek_v3_671b_fsdp(
      num_dense_layers=_NUM_DENSE_LAYERS_671B,
      num_moe_layers=_NUM_MOE_LAYERS_671B,
      num_experts=_NUM_ROUTED_EXPERTS_671B,
      seqs_per_rank=8,
  )
  _scale_to_tpu7x_slice(config, num_ranks=256)
  return config


def deepseek_v3_671b_fsdp_4x8x8() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_fsdp_4x4x8`` on a TPU7x 4x8x8 slice (512 ranks).

  Same per-rank tokens (8 x 4096); the fp32 states halve to 19.5 GiB per rank.
  """
  config = deepseek_v3_671b_fsdp_4x4x8()
  _scale_to_tpu7x_slice(config, num_ranks=512)
  return config


def _scan_dense_then_moe_layers(config: TpuGraphTrainer.Config) -> None:
  """Runs the dense layers as one scan and the MoE layers as a second one.

  DeepSeek-V3's dense and MoE layers have different weights, so they cannot
  share one stack; MaxText scans them separately too. The rest is the
  Qwen3-235B scan recipe's setup (``qwen3_moe_235b`` in qwen3/config_registry.py):
  full recompute with each layer's input offloaded to host from inside the
  scan (MaxText's ``remat_policy=custom``, ``decoder_layer_input=offload``),
  no graph split, and no writes from the scan body to module state.
  """
  model_config = cast(DeepSeekV3Model.Config, config.model)
  num_dense_layers = sum(layer.moe is None for layer in model_config.layers)
  config.compile.use_scan_layers = True
  config.compile.scan_segment_lengths = (
      num_dense_layers,
      len(model_config.layers) - num_dense_layers,
  )
  config.compile.memory_policy = "full_and_scan_offload"
  # The scan replaces the per-layer executables of the graph splitter.
  config.compile.graph_split = GraphSplitterConfig()
  # With the balancer off nothing reads `tokens_per_expert_E`, but the router's
  # forward still adds to it, and a scan body cannot write to a tensor it
  # closed over.
  # TODO(#22): delete once `TokenChoiceTopKRouter.forward` guards that write.
  config.override.imports.append(_DISCARDED_TOKEN_COUNTER_OVERRIDE)
  # MLA rotates q/k with `ComplexRoPE` inside the scan body.
  config.override.imports.append(_REAL_ROPE_OVERRIDE)
  # The routing metrics stash tensors on the module, which a scan body cannot
  # do (https://github.com/google-pytorch/torchtitan/issues/28).
  config.metrics.enable_moe_routing = False


def deepseek_v3_671b_proxy_scan() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_proxy`` (TPU v6e-8) with its layers run as scans."""
  config = deepseek_v3_671b_proxy()
  _scan_dense_then_moe_layers(config)
  return config


def deepseek_v3_671b_proxy_scan_4x4x4() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_proxy_4x4x4`` with its layers run as two scans."""
  config = deepseek_v3_671b_proxy_4x4x4()
  _scan_dense_then_moe_layers(config)
  return config


def deepseek_v3_671b_fsdp_scan_4x4x8() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_fsdp_4x4x8`` with its layers run as two scans.

  Compile time stays that of 2 layers instead of growing with all 61.
  """
  config = deepseek_v3_671b_fsdp_4x4x8()
  _scan_dense_then_moe_layers(config)
  return config


def deepseek_v3_671b_fsdp_scan_4x8x8() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_fsdp_4x8x8`` with its layers run as two scans."""
  config = deepseek_v3_671b_fsdp_4x8x8()
  _scan_dense_then_moe_layers(config)
  return config


def deepseek_v3_671b_proxy_scan_aux() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_proxy_scan`` with the sequence-wise aux loss."""
  config = deepseek_v3_671b_proxy_scan()
  _enable_sequence_aux_loss(config)
  return config


def deepseek_v3_671b_fsdp_scan_aux_4x4x8() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_fsdp_scan_4x4x8`` with the sequence-wise aux loss."""
  config = deepseek_v3_671b_fsdp_scan_4x4x8()
  _enable_sequence_aux_loss(config)
  return config


def deepseek_v3_671b_fsdp_scan_aux_4x8x8() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_fsdp_scan_4x8x8`` with the sequence-wise aux loss."""
  config = deepseek_v3_671b_fsdp_scan_4x8x8()
  _enable_sequence_aux_loss(config)
  return config


def _use_mla_splash_kernel(
    config: TPUTrainerConfig, save_output_fp8: bool = False
) -> None:
  """Run MLA attention on the packed-q MLA Splash kernel (TpuMLAAttention).

  The kernel reads ``wq_b`` / ``wkv_b`` outputs as they are and ropes q_pe
  in VMEM, so the q/k concat, k_pe broadcast and [B, H, S, D] transposes the
  Tokamax path needs are gone. Same parameters and state dict.
  ``save_output_fp8``: see ``TpuMLAAttention.Config``.
  """
  assert config.model is not None
  config.model = TpuMLAAttentionConverter(
      TpuMLAAttentionConverter.Config(save_output_fp8=save_output_fp8)
  ).convert(config.model)


def deepseek_v3_671b_proxy_scan_mla() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_proxy_scan`` (TPU v6e-8) with the MLA Splash kernel."""
  config = deepseek_v3_671b_proxy_scan()
  _use_mla_splash_kernel(config)
  return config


def deepseek_v3_671b_proxy_scan_mla_attn_fp8() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_proxy_scan_mla`` saving the attention output in e4m3.

  Each layer keeps the MLA kernel's output (e4m3, one scale per token and
  head) and LSE for backward instead of replaying the Splash forward; the rest
  of the layer is still recomputed from its offloaded input.
  """
  config = deepseek_v3_671b_proxy_scan()
  _use_mla_splash_kernel(config, save_output_fp8=True)
  config.compile.memory_policy = "tpu_selective_and_offload"
  config.compile.save_regions = ("attention.inner_attention",)
  return config


def deepseek_v3_671b_fsdp_scan_4x8x8_mla() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_fsdp_scan_4x8x8`` with the MLA Splash kernel."""
  config = deepseek_v3_671b_fsdp_scan_4x8x8()
  _use_mla_splash_kernel(config)
  return config


def _add_v32_indexer(config: TpuGraphTrainer.Config) -> None:
  """Turns a DeepSeek-V3 scan recipe into DeepSeek-V3.2 on the MLA kernel + top-k mask.

  Every layer gets an indexer; each query keeps its ``indexer.topk`` best keys
  (MaxText ``indexer_topk``), passed to the MLA Splash kernel as a mask
  (``DeepSeekV32Attention(sparse_attention="mla")``, which calls the kernel
  itself, so no ``_use_mla_splash_kernel``). No indexer loss, as MaxText's
  stock V3.2 recipe (``indexer_loss_scaling_factor: 0``).

  The indexer is made cheaper for scan's full recompute: the top-k threshold
  comes from a bit search instead of a full sort (same mask), and each layer's
  packed mask (``[B, S, 128]`` int32) is saved for the backward, so the
  recompute does not re-run the indexer. ``tpu_selective_and_offload`` on scan
  is ``full_and_scan_offload`` plus that save.
  """
  with_indexer(
      cast(DeepSeekV3Model.Config, config.model),
      sparse_attention="mla",
      threshold_search="bits",
  )
  config.compile.memory_policy = "tpu_selective_and_offload"
  config.compile.save_regions = (ATTENTION_INDEXER_MASK,)


def deepseek_v32_671b_proxy_scan_mla() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_proxy_scan`` (TPU v6e-8) as V3.2 on the MLA kernel + mask."""
  config = deepseek_v3_671b_proxy_scan()
  _add_v32_indexer(config)
  return config


def deepseek_v32_671b_fsdp_scan_4x8x8_mla() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_fsdp_scan_4x8x8`` as V3.2 on the MLA kernel + mask."""
  config = deepseek_v3_671b_fsdp_scan_4x8x8()
  _add_v32_indexer(config)
  return config


def _with_fp8_linears(config: TpuGraphTrainer.Config) -> TpuGraphTrainer.Config:
  """Runs the MLA projections, dense FFNs and shared experts in FP8.

  Each becomes a ``TpuFp8Linear``: e4m3 forward with dynamic row-wise scales,
  BF16 backward (``kernels/fp8_linear.py``). ``convert_linears`` skips the
  FFNs' stacked ``[2, F, D]`` w13, so those FFNs become
  ``TpuSingleProjPackedFeedForward`` with an FP8 w13 over ``[2F, D]`` rows.
  The backward stays BF16 as #93 picks for Qwen3's attention projections,
  where quantizing dy cost more than the FP8 GEMM saved; not yet measured at
  DeepSeek's shapes. The router gate stays BF16: FP8 error there can flip
  top-k picks, for 0.25% of the FLOPs (``convert_linears`` skips its
  ``RouterGateLinear`` anyway; listing it keeps the exclusion explicit).
  lm_head stays BF16: its error lands on the logits, and the fused loss
  override replaces it as a plain ``Linear.Config``. The routed experts are
  unchanged.
  """
  assert config.model is not None
  config.model = fp8_linear.convert_linears(
      config.model,
      filter_fqns=("router.gate", "lm_head"),
      fp8_grad_input=False,
  )
  for _, ffn, parent, attr in list(config.model.traverse(FeedForward.Config)):
    if type(ffn) is not FeedForward.Config:
      continue
    w13 = ffn.w13
    fp8_w13 = fp8_linear.TpuFp8Linear.Config(
        in_features=w13.in_features,
        out_features=w13.out_features,
        num_linears=w13.num_linears,
        param_init=w13.param_init,
        sharding_config=w13.sharding_config,
        fp8_grad_input=False,
    )
    setattr(
        parent,
        attr,
        derive(ffn, TpuSingleProjPackedFeedForward.Config, w13=fp8_w13),
    )
  return config


def deepseek_v3_671b_proxy_scan_fp8_linears() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_proxy_scan`` with ``_with_fp8_linears``."""
  return _with_fp8_linears(deepseek_v3_671b_proxy_scan())


def deepseek_v3_671b_fsdp_scan_4x4x8_fp8_linears() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_fsdp_scan_4x4x8`` with ``_with_fp8_linears``."""
  return _with_fp8_linears(deepseek_v3_671b_fsdp_scan_4x4x8())


def deepseek_v3_671b_fsdp_scan_4x8x8_fp8_linears() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_fsdp_scan_4x8x8`` with ``_with_fp8_linears``."""
  return _with_fp8_linears(deepseek_v3_671b_fsdp_scan_4x8x8())


def _deepseek_v3_scan_ep(
    config: TpuGraphTrainer.Config, *, ep_degree: int
) -> TpuGraphTrainer.Config:
  """A graph-split DeepSeek-V3 recipe at ``ep_degree``, run as scans.

  EP is set before the scans because ``tune_expert_parallel`` tunes a
  graph-split recipe; the scans then replace its graph-split settings and keep
  its EP settings. Only the MoE scan has routed experts. Then the MLA Splash
  kernel, BF16 gradient reduce and BF16 optimizer states, and Ring-of-Experts
  at capacity factor 2.0 in 2 token chunks, with 3-D token rows and BF16
  chunked expert weight gradients.
  """
  enable_expert_parallel(config, ep_degree=ep_degree)
  tune_expert_parallel(config)
  _scan_dense_then_moe_layers(config)
  _use_mla_splash_kernel(config)
  config.training.mixed_precision_reduce = "bfloat16"
  config.optim.optimizer.implementation = "fused_opt_states_bf16"
  tpu = config.tpu_config
  tpu.ep_transport = "ring_of_experts"
  tpu.ep_capacity_factor = 2.0
  # The drop counter is off under scan; this logs each MoE layer's required
  # capacity factor, the only signal that the 2.0 cap drops routes.
  tpu.log_required_ep_capacity_factor = True
  tpu.ep_token_chunks = 2
  tpu.ep_roe_3d_tokens = True
  tpu.ep_chunk_dw_fp32 = False
  return config


def deepseek_v3_671b_proxy_scan_ep() -> TpuGraphTrainer.Config:
  """v6e-8 proxy of ``deepseek_v3_671b_fsdp_scan_ep16_4x8x8`` at EP 8.

  ``deepseek_v3_671b_proxy`` (1 dense + 3 MoE layers, 32 experts, 4 per rank)
  with the same scan and EP settings, to check a change runs on v6e before
  it runs at 256 chips.
  """
  return _deepseek_v3_scan_ep(deepseek_v3_671b_proxy(), ep_degree=8)


def deepseek_v3_671b_fsdp_scan_ep16_4x8x8() -> TpuGraphTrainer.Config:
  """DeepSeek-V3 671B on TPU7x 4x8x8 (512 ranks) at EP 16, as two scans.

  16 of the 256 routed experts per rank. 32,768 tokens per rank per
  microbatch, 16M tokens per step. Reduce-scatters of 16 KiB and up run on
  the SparseCore.
  """
  config = _deepseek_v3_scan_ep(deepseek_v3_671b_fsdp_4x8x8(), ep_degree=16)
  config.libtpu_init_flags = tpu_flags.merge_flags(
      config.libtpu_init_flags,
      xla_tpu_sparse_core_reduce_scatter_offload_min_size_in_bytes=16384,
      # Gathers back on the SparseCore. `tune_expert_parallel` keeps them on
      # the TensorCore because the ragged all-to-all can halt the SparseCore;
      # this recipe uses Ring-of-Experts instead.
      xla_tpu_offload_gather_to_sparsecore=tpu_flags.REMOVE,
  )
  return config


# Gathered BF16 expert weights per layer at EP 16 (16 local experts): W13
# 896 MiB, W2 448 MiB. The largest dense projection, wo, is 224 MiB. Gathers
# under a `.moe.` module are anchored at any size; for other gathers, 384 MiB
# would take both expert gathers and leave wo out.
_BF16_EXPERT_AG_UNDER_ATTN_MIN_BYTES = 384 * 1024**2


def deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_gbs1024() -> (
    TpuGraphTrainer.Config
):
  """``deepseek_v3_671b_fsdp_scan_ep16_4x8x8`` for BF16 training at small batch.

  No FP8 anywhere. Precision:
  - FP32: master weights, Adam states, and every cross-rank weight-gradient
    reduce-scatter (dense and expert FSDP).
  - BF16: matmuls, expert GMMs, activations and their gradients, including the
    EP token all-gather's backward reduce-scatter.
  - BF16 sums before the FP32 reduce: each layer's expert weight gradients over
    the 2 token chunks (``ep_chunk_dw_fp32=False``) and over the 2 MoE pipeline
    microbatches (#480 makes this sum FP32).

  Global batch 1024 x 4096 (2 sequences per rank); ``..._bf16_gbs2048`` runs 4
  per rank. On top of the EP 16 recipe:
  - expert-bias balancer at 1e-3 (DeepSeek-V3 paper);
  - Ring-of-Experts at capacity factor 1.5, sorted row scales, router gather
    on the VPU;
  - EP and 32-way expert-FSDP all-gathers pinned to separate SparseCores;
  - the MLA kernel's output saved, the rest of each layer recomputed;
  - expert weight all-gathers anchored under attention;
  - the 2-microbatch SC/TC MoE pipeline (mode 3) with barriers;
  - the max-async-overlap pass after XLA scheduling;
  - SparseCore reduce-scatters scheduled as 6x slower, so they start earlier.
  """
  config = deepseek_v3_671b_fsdp_scan_ep16_4x8x8()
  assert config.model is not None
  for _, moe, _, _ in config.model.traverse(MoE.Config):
    moe.load_balance_coeff = 1e-3
  config.training.mixed_precision_reduce = "float32"
  config.optim.optimizer.implementation = "fused"
  config.training.num_tokens_per_microbatch_per_dp_rank = 2 * 4096
  config.training.num_tokens_per_train_step = 1024 * 4096
  config.parallelism.enable_tpu_ep_topo_mesh = True
  tpu = config.tpu_config
  tpu.ep_capacity_factor = 1.5
  tpu.ep_roe_sorted_row_scales = True
  tpu.ep_router_vpu_gather = True
  config.compile.dual_sc_collectives = DualSparseCoreConfig(
      enabled=True,
      pin_ops=("ag",),
      ep_group_size=16,
      fsdp_group_sizes=(32,),
      only_bf16=False,
      min_bytes=1024**2,
  )
  config.compile.memory_policy = "tpu_selective_and_offload"
  config.compile.save_regions = ("attention.inner_attention",)
  config.compile.scan_expert_all_gathers_under_attn = True
  config.compile.scan_expert_all_gathers_under_attn_min_bytes = (
      _BF16_EXPERT_AG_UNDER_ATTN_MIN_BYTES
  )
  config.compile.max_async_overlap = True
  config.compile.scan_moe_pipeline = 3
  config.compile.scan_moe_pipeline_barriers = 2
  config.compile.scan_native_all_gather_dim = True
  config.libtpu_init_flags = tpu_flags.merge_flags(
      config.libtpu_init_flags,
      xla_tpu_sparse_core_reduce_scatter_latency_multiplier=6,
  )
  return config


def deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_gbs2048() -> (
    TpuGraphTrainer.Config
):
  """The ``..._bf16_gbs1024`` recipe at global batch 2048 x 4096.

  4 sequences per rank instead of 2; nothing else changes.
  """
  config = deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_gbs1024()
  config.training.num_tokens_per_microbatch_per_dp_rank = 4 * 4096
  config.training.num_tokens_per_train_step = 2048 * 4096
  return config


def graph_trainer_deepseek_v3_debugmodel_tokamax_no_aux_loss() -> (
    TpuGraphTrainer.Config
):
  """``graph_trainer_deepseek_v3_debugmodel_tokamax`` without the router aux loss.

  The layer-loop reference for ``graph_trainer_deepseek_v3_debugmodel_tokamax_scan``,
  which has to drop the loss, so both train on the same objective.
  """
  config = graph_trainer_deepseek_v3_debugmodel_tokamax()
  # The aux loss enters `spmd_local_context("dp")` (models/common/moe.py),
  # which pushes onto a module-level mesh stack: a side effect a scan body
  # rejects, with or without CP. The 671B scan recipes drop it too
  # (`_set_moe_to_deepseek_v3_routing`).
  assert config.model is not None
  for _, moe, _, _ in config.model.traverse(MoE.Config):
    moe.router.aux_loss = None
  return config


def graph_trainer_deepseek_v3_debugmodel_tokamax_scan() -> (
    TpuGraphTrainer.Config
):
  """``graph_trainer_deepseek_v3_debugmodel_tokamax`` run as two scans.

  Its dense layer and its MoE layers, as the 671B scan recipes, and without
  the aux loss, as those recipes route (``_set_moe_to_deepseek_v3_routing``).
  """
  config = graph_trainer_deepseek_v3_debugmodel_tokamax()
  _scan_dense_then_moe_layers(config)
  # The aux loss enters a DP-local mesh in the router, and a scan body cannot
  # push onto the mesh stack.
  assert config.model is not None
  for _, moe, _, _ in config.model.traverse(MoE.Config):
    moe.router.aux_loss = None
  return config


# FP8 expert tilings for DeepSeek-V3 671B (D = 7168 = 7 * 1024 = 4 * 1792 =
# 2 * 3584, F = 2048, 2F = 4096). Every K/N tile is a 128-aligned exact divisor.
# Tuple order per weight: (fwd (M,K,N), dlhs (M,N,K), drhs (M,K,N)).
_DSV3_671B_FP8_W13_TILINGS_V6E = (
    (512, 1024, 2048),
    (512, 0, 1792),
    (512, 1024, 1024),
)
_DSV3_671B_FP8_W2_TILINGS_V6E = (
    (512, 0, 1792),
    (512, 1792, 0),
    (512, 1024, 1792),
)
_DSV3_671B_FP8_W13_TILINGS_TPU7X = (
    (512, 3584, 2048),
    (512, 0, 1792),
    (512, 1792, 2048),
)
_DSV3_671B_FP8_W2_TILINGS_TPU7X = (
    (512, 0, 3584),
    (512, 3584, 0),
    (512, 1024, 3584),
)


# Explicit TPU7x gmm_v2 / tgmm_v2 tilings for DeepSeek-V3 671B (D=7168, F=2048,
# 2F=4096). Tokamax's auto-tiler picks (256, 7168, 2048) with triple-buffered
# LHS/RHS for fused-lhs W13 forward, overflowing TPU7x's 57.6 MiB scoped VMEM
# by 301 KiB; explicit exact-divisor tiles use double buffering
# (`lhs_buffer_count=2, rhs_buffer_count=2`) to stay within scoped VMEM.
_DSV3_671B_FP8_V2_W13_TILINGS_TPU7X = (
    (256, 7168, 2048),
    (256, 4096, 3584),
    (512, 1792, 2048),
)
_DSV3_671B_FP8_V2_W2_TILINGS_TPU7X = (
    (256, 2048, 3584),
    (256, 7168, 2048),
    (512, 1024, 3584),
)


def _with_fp8_experts(
    config: TpuGraphTrainer.Config,
    *,
    fused_lhs_quant: bool,
    w13_tilings: tuple[
        tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]
    ],
    w2_tilings: tuple[
        tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]
    ],
    use_gmm_v2: bool = False,
    scale_before_down_proj: bool = True,
) -> TpuGraphTrainer.Config:
  """Enables FP8 routed-expert GEMMs and pre-quantized FP8 scan gathers."""
  assert config.model is not None
  for _, experts, _, _ in config.model.traverse(
      TpuGroupedExperts.Config
  ):
    experts.use_fp8_grouped_mm = True
    experts.fp8_w13_tilings = w13_tilings
    experts.fp8_w2_tilings = w2_tilings
    experts.fp8_w13_fused_lhs_quant = fused_lhs_quant
    experts.fp8_gather_quantized_weights = True
    experts.fp8_use_gmm_v2 = use_gmm_v2
  for _, routed, _, _ in config.model.traverse(
      TpuRoutedExperts.Config
  ):
    routed.scale_before_down_proj = scale_before_down_proj
  for _, dispatcher, _, _ in config.model.traverse(
      TpuAllToAllTokenDispatcher.Config
  ):
    dispatcher.fuse_route_score_backward = not scale_before_down_proj
  return config


# SparseCore collective offload tuning for DeepSeek-V3 671B FP8 EP scan recipes.
# Measured on TPU7x 4x8x8 (512 ranks, full 61 layers): dropping TensorCore-pinned
# gather/scatter/sort from `EP_GATHER_COPY_ON_TENSORCORE` while keeping
# `xla_tpu_enable_offloading_copy_to_sparsecore=false` (from
# `_DSV3_671B_OFFLOAD_FLAGS`) and enabling dual-SparseCore 2D/3D all-gather,
# reduce-scatter v2, dependent-collective layer scheduling, and concurrent
# SparseCore offloading cut steady step time by ~0.85s/step on EP=8 chunks=2
# (and pairs with `ParallelDims` multi-axis TPU topology placement to cut
# EP=8 steady step time from 38.57s -> 32.45s and EP=4 to 30.12s at ~65 GiB HBM).
_DSV3_671B_EP_SPARSECORE_FLAGS = tpu_flags.merge_flags(
    tpu_flags.SPARSECORE_COLLECTIVE_OFFLOAD,
    tpu_flags.SPARSECORE_REDUCE_SCATTER_V2,
    tpu_flags.LAYER_SCHEDULER_FOR_DEPENDENT_COLLECTIVES,
    {
        "xla_tpu_enable_concurrent_sparse_core_offloading": True,
        "xla_tpu_use_single_sparse_core_for_all_gather_offload": False,
        "xla_tpu_aggressive_opt_barrier_removal": False,
        "xla_tpu_sparse_core_reduce_scatter_latency_multiplier": 6,
        "xla_tpu_disable_sparse_core_collective_offload_remover": True,
    },
)


def _with_ep_scan(
    config: TpuGraphTrainer.Config,
    *,
    ep_degree: int,
    ep_transport: str = "auto",
    ep_capacity_factor: float = 2.0,
    num_token_chunks: int = 2,
    ep_roe_3d_tokens: bool = True,
    scale_before_down_proj: bool = True,
) -> TpuGraphTrainer.Config:
  """Configures a scanned DeepSeek-V3 recipe for TPU expert parallelism."""
  enable_expert_parallel(config, ep_degree=ep_degree)
  config.parallelism.enable_tpu_ep_topo_mesh = True
  config.tpu_config.ep_transport = ep_transport
  config.tpu_config.ep_capacity_factor = ep_capacity_factor
  config.tpu_config.ep_token_chunks = num_token_chunks
  config.tpu_config.ep_roe_3d_tokens = ep_roe_3d_tokens
  config.tpu_config.ep_scale_before_down_proj = scale_before_down_proj
  config.libtpu_init_flags = tpu_flags.merge_flags(
      config.libtpu_init_flags,
      _DSV3_671B_EP_SPARSECORE_FLAGS,
  )
  return config


def deepseek_v3_671b_proxy_scan_fp8_experts() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_proxy_scan`` (TPU v6e-8) with FP8 routed experts."""
  return _with_fp8_experts(
      deepseek_v3_671b_proxy_scan(),
      fused_lhs_quant=False,
      w13_tilings=_DSV3_671B_FP8_W13_TILINGS_V6E,
      w2_tilings=_DSV3_671B_FP8_W2_TILINGS_V6E,
  )


def deepseek_v3_671b_proxy_scan_4x4x4_fp8_experts() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_proxy_scan_4x4x4`` (TPU7x 4x4x4) with FP8 v2 experts."""
  return _with_fp8_experts(
      deepseek_v3_671b_proxy_scan_4x4x4(),
      fused_lhs_quant=True,
      w13_tilings=_DSV3_671B_FP8_V2_W13_TILINGS_TPU7X,
      w2_tilings=_DSV3_671B_FP8_V2_W2_TILINGS_TPU7X,
      use_gmm_v2=True,
      scale_before_down_proj=True,
  )


def deepseek_v3_671b_proxy_scan_ep8_4x4x4_fp8_experts() -> (
    TpuGraphTrainer.Config
):
  """TPU7x 4x4x4 proxy (128 ranks) with EP=8, efsdp=16, and FP8 v2 experts."""
  config = deepseek_v3_671b_proxy_scan_4x4x4_fp8_experts()
  return _with_ep_scan(config, ep_degree=8, scale_before_down_proj=True)


def deepseek_v3_671b_fsdp_scan_4x4x8_fp8_experts() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_fsdp_scan_4x4x8`` (TPU7x 4x4x8) with FP8 v2 experts."""
  return _with_fp8_experts(
      deepseek_v3_671b_fsdp_scan_4x4x8(),
      fused_lhs_quant=True,
      w13_tilings=_DSV3_671B_FP8_V2_W13_TILINGS_TPU7X,
      w2_tilings=_DSV3_671B_FP8_V2_W2_TILINGS_TPU7X,
      use_gmm_v2=True,
      scale_before_down_proj=True,
  )


def deepseek_v3_671b_fsdp_scan_4x8x8_fp8_experts() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_fsdp_scan_4x8x8`` (TPU7x 4x8x8, 512 ranks) with FP8 v2 experts.

  Flattens the 256-expert stacks over 512 ranks and pre-quantizes/gathers them
  in FP8 inside the scan body.
  """
  return _with_fp8_experts(
      deepseek_v3_671b_fsdp_scan_4x8x8(),
      fused_lhs_quant=True,
      w13_tilings=_DSV3_671B_FP8_V2_W13_TILINGS_TPU7X,
      w2_tilings=_DSV3_671B_FP8_V2_W2_TILINGS_TPU7X,
      use_gmm_v2=True,
      scale_before_down_proj=True,
  )


def deepseek_v3_671b_fsdp_scan_ep4_4x8x8_fp8_experts() -> (
    TpuGraphTrainer.Config
):
  """Full DeepSeek-V3 671B on TPU7x 4x8x8 (512 ranks): EP=4, efsdp=128, FP8 v2 experts.

  Maps ``efsdp=128`` to the 8x8 Y*Z*Core torus and ``ep=4`` to the closed 4-chip
  X-torus, flattening the 64 EP-local experts per rank into 2-D contiguous
  stacks (``gather_dim=0``) with FP8 pre-quantized gathers,
  ``scale_before_down_proj=True``, ``ep_roe_3d_tokens=True``,
  ``ep_token_chunks=2``, and full ``gmm_v2``/``tgmm_v2``.
  """
  config = deepseek_v3_671b_fsdp_scan_4x8x8_fp8_experts()
  return _with_ep_scan(config, ep_degree=4, scale_before_down_proj=True)


def deepseek_v3_671b_fsdp_scan_ep8_4x8x8_fp8_experts() -> (
    TpuGraphTrainer.Config
):
  """Full DeepSeek-V3 671B on TPU7x 4x8x8 (512 ranks): EP=8, efsdp=64, FP8 v2 experts.

  Maps ``efsdp=64`` to the contiguous 8x8 Y*Z 2-D square torus and ``ep=8`` to
  the closed 4x2 X*Core torus, flattening the 32 EP-local experts per rank into
  2-D contiguous stacks (``gather_dim=0``) with FP8 pre-quantized gathers,
  ``scale_before_down_proj=True``, ``ep_roe_3d_tokens=True``,
  ``ep_token_chunks=2``, and full ``gmm_v2``/``tgmm_v2``.
  """
  config = deepseek_v3_671b_fsdp_scan_4x8x8_fp8_experts()
  return _with_ep_scan(config, ep_degree=8, scale_before_down_proj=True)


def deepseek_v3_671b_fsdp_scan_ep16_4x8x8_fp8_experts() -> (
    TpuGraphTrainer.Config
):
  """Full DeepSeek-V3 671B on TPU7x 4x8x8 (512 ranks): EP=16, efsdp=32, FP8 v2 experts.

  Uses explicit ``ring_of_experts`` (since ``ep_transport="auto"`` only selects
  Ring-of-Experts when ``ep_degree <= top_k == 8``), maps ``efsdp=32`` to the
  4x8 X*Z 2-D torus and ``ep=16`` to the closed 8x2 Y*Core torus, and flattens
  the 16 EP-local experts per rank into 2-D contiguous stacks
  (``gather_dim=0``) with FP8 pre-quantized gathers,
  ``scale_before_down_proj=True``, ``ep_roe_3d_tokens=True``,
  ``ep_token_chunks=2``, and full ``gmm_v2``/``tgmm_v2``.
  """
  config = deepseek_v3_671b_fsdp_scan_4x8x8_fp8_experts()
  return _with_ep_scan(
      config,
      ep_degree=16,
      ep_transport="ring_of_experts",
      scale_before_down_proj=True,
  )



def _add_v32_pallas_short_ctx(
    config: TpuGraphTrainer.Config,
    *,
    seq_len: int = 4096,
    enable_kl: bool = True,
    use_pallas_kl_bwd: bool = True,
    use_pallas_mask_bits_indexer: bool = False,
    save_output_fp8: bool = False,
    fused_output_quant: bool = False,
) -> None:
  """Configures DeepSeek-V3.2 short-context (4K/8K) with 2D Pallas KL."""
  from torchtitan.experiments.tpu.deepseek_v32 import IndexerLoss  # pylint: disable=g-import-not-at-top
  from torchtitan.models.common.rope import ComplexRoPE, CosSinRoPE  # pylint: disable=g-import-not-at-top

  model_config = cast(DeepSeekV3Model.Config, config.model)
  config.training.max_context_length = seq_len
  model_config.max_context_length = max(
      model_config.max_context_length, seq_len
  )
  for _, rope, _, _ in model_config.traverse(ComplexRoPE.Config):
    rope.max_context_length = max(rope.max_context_length, seq_len)
  indexer_loss = (
      IndexerLoss.Config(coeff=1e-4, sparse=True, log_metric=False)
      if enable_kl
      else None
  )
  with_indexer(
      model_config,
      sparse_attention="mla",
      threshold_search="bits",
      indexer_loss=indexer_loss,
      use_pallas_kl_bwd=enable_kl and use_pallas_kl_bwd,
      use_pallas_mask_bits_indexer=use_pallas_mask_bits_indexer,
      save_output_fp8=save_output_fp8,
      fused_output_quant=fused_output_quant,
  )
  for _, rope, _, _ in model_config.traverse(CosSinRoPE.Config):
    rope.max_context_length = max(rope.max_context_length, seq_len)
  config.compile.memory_policy = "tpu_selective_and_offload"
  config.compile.save_regions = (
      (ATTENTION_INDEXER_MASK, ATTENTION_INNER_ATTENTION)
      if save_output_fp8
      else (ATTENTION_INDEXER_MASK,)
  )


def deepseek_v32_671b_fsdp_scan_4x8x8_mla_kl_xla() -> TpuGraphTrainer.Config:
  """61L 4K DeepSeek-V3.2 + XLA KL baseline (scan-compatible, log_metric=False)."""
  config = deepseek_v3_671b_fsdp_scan_4x8x8()
  _add_v32_pallas_short_ctx(
      config, seq_len=4096, enable_kl=True, use_pallas_kl_bwd=False,
  )
  return config


def deepseek_v32_671b_fsdp_scan_4x8x8_mla_kl_pallas() -> TpuGraphTrainer.Config:
  """61L 4K DeepSeek-V3.2 + pure-TC mask_bits indexer + 2D Pallas KL backward."""
  config = deepseek_v3_671b_fsdp_scan_4x8x8()
  _add_v32_pallas_short_ctx(
      config,
      seq_len=4096,
      enable_kl=True,
      use_pallas_kl_bwd=True,
      use_pallas_mask_bits_indexer=True,
  )
  return config


def deepseek_v32_671b_fsdp_scan_4x8x8_8k_mla_kl_xla() -> TpuGraphTrainer.Config:
  """61L 8K DeepSeek-V3.2 + XLA KL baseline (B=4/rank, scan-compatible)."""
  config = deepseek_v3_671b_fsdp_scan_4x8x8()
  _add_v32_pallas_short_ctx(
      config, seq_len=8192, enable_kl=True, use_pallas_kl_bwd=False,
  )
  return config


def deepseek_v32_671b_fsdp_scan_4x8x8_8k_mla_kl_pallas() -> TpuGraphTrainer.Config:
  """61L 8K DeepSeek-V3.2 + pure-TC mask_bits indexer + 2D Pallas KL backward."""
  config = deepseek_v3_671b_fsdp_scan_4x8x8()
  _add_v32_pallas_short_ctx(
      config,
      seq_len=8192,
      enable_kl=True,
      use_pallas_kl_bwd=True,
      use_pallas_mask_bits_indexer=True,
  )
  return config


def deepseek_v32_671b_proxy_4k_mla_kl_pallas() -> TpuGraphTrainer.Config:
  """4L 8-rank TPU7x 4K DeepSeek-V3.2 + pure-TC mask_bits + 2D Pallas KL proxy."""
  config = _deepseek_v3_671b_fsdp(num_moe_layers=3, num_experts=32, seqs_per_rank=8)
  _scale_to_tpu7x_slice(config, num_ranks=8)
  _scan_dense_then_moe_layers(config)
  _add_v32_pallas_short_ctx(
      config,
      seq_len=4096,
      enable_kl=True,
      use_pallas_kl_bwd=True,
      use_pallas_mask_bits_indexer=True,
  )
  return config


def deepseek_v32_671b_proxy_8k_mla_kl_pallas() -> TpuGraphTrainer.Config:
  """4L 8-rank TPU7x 8K DeepSeek-V3.2 + pure-TC mask_bits + 2D Pallas KL proxy."""
  config = _deepseek_v3_671b_fsdp(num_moe_layers=3, num_experts=32, seqs_per_rank=4)
  config.training.num_tokens_per_microbatch_per_dp_rank = 4 * 8192
  _scale_to_tpu7x_slice(config, num_ranks=8)
  _scan_dense_then_moe_layers(config)
  _add_v32_pallas_short_ctx(
      config,
      seq_len=8192,
      enable_kl=True,
      use_pallas_kl_bwd=True,
      use_pallas_mask_bits_indexer=True,
  )
  return config


def _apply_v32_p4_sys_tuning(
    config: TpuGraphTrainer.Config,
    *,
    ep_degree: int,
    fsdp_group_sizes: tuple[int, ...],
    enable_dual_sc: bool,
    enable_layer_scheduler_bwd_tuning: bool = False,
    optimizer_compile: TpuGraphTrainerOptimizerCompileMode = "in_graph",
    dual_sc_pin_ops: tuple[DualScPinOp, ...] = ("ag", "ep_rs"),
    dual_sc_offload_small_ep_rs: bool = True,
    disable_pipeline_memory_host_transfers: bool = False,
    enable_ici_ag_pipelining: bool = True,
) -> None:
  """Applies in-tree high-yield EP/scan/Dual-SC/bucketing/XLA switches.

  Mirrors the verified switches in ``qwen3_8/config_registry.py`` plus
  ``ep_quantize_token_all_gather`` (FP8 RoE token all-gather),
  ``ep_roe_sorted_row_scales``, and ``ep_router_vpu_gather`` while preserving
  DeepSeek-V3's ``ep_capacity_factor=2.0`` and ``fused_opt_states_bf16``.

  Absorbed SparseMLA CP recipes pass ``optimizer_compile="eager"``,
  ``fsdp_group_sizes=(efsdp,)``, ``dual_sc_pin_ops=("ag",)``,
  ``dual_sc_offload_small_ep_rs=False``, and
  ``disable_pipeline_memory_host_transfers=True``: 61L TPU7x 4x8x8 OFAT
  isolation showed ``in_graph`` (+4.35 GiB / +0.24 s measured) and 512-way
  ``sc1_ag`` + ``ep_rs`` pinning (+4.31 GiB / +0.37 s [derived, additive]
  residual; crashes standalone without scan bucketing) regress alongside custom
  Pallas SparseCore gather/scatter kernels, and disabling host-transfer pipelining
  avoids the libtpu 0.0.51 ``HostOffloadLegalize`` S(5) DUS layout abort on
  3-layer scans (and b/582971646).
  """
  assert config.model is not None
  tpu = config.tpu_config
  tpu.ep_token_chunks = 1
  tpu.ep_overflow_mode = "drop"
  tpu.ep_pack_routing_all_gather = True
  tpu.ep_scale_before_down_proj = True
  tpu.ep_roe_sorted_row_scales = True
  tpu.ep_router_vpu_gather = True
  tpu.ep_quantize_token_all_gather = True
  for _, moe, _, _ in config.model.traverse(MoE.Config):
    moe.skip_padding_tokens = False
  for _, dispatcher, _, _ in config.model.traverse(
      TpuAllToAllTokenDispatcher.Config
  ):
    dispatcher.ep_overflow_mode = "drop"
    dispatcher.fuse_route_score_backward = False
  for _, routed, _, _ in config.model.traverse(TpuRoutedExperts.Config):
    routed.scale_before_down_proj = True
    routed.pack_routing_all_gather = True

  config.compile.scan_bucket_reduce_scatter_max_input_bytes = 16 * 1024**2
  config.compile.scan_bucket_reduce_scatter_max_bucket_bytes = 64 * 1024**2
  config.compile.scan_bucket_all_gather_max_output_bytes = 16 * 1024**2
  config.compile.scan_bucket_all_gather_max_bucket_bytes = 64 * 1024**2
  config.compile.optimizer_compile = optimizer_compile
  if optimizer_compile == "in_graph":
    config.compile.compile_grad_norm = False

  if enable_dual_sc:
    config.compile.dual_sc_collectives = DualSparseCoreConfig(
        enabled=True,
        pin_ops=dual_sc_pin_ops,
        ep_group_size=ep_degree,
        fsdp_group_sizes=fsdp_group_sizes,
        only_bf16=False,
        min_bytes=1024**2,
        offload_small_ep_rs=dual_sc_offload_small_ep_rs,
    )

  config.compile.scan_moe_pipeline = 3
  config.compile.scan_moe_pipeline_barriers = 2
  config.compile.scan_native_all_gather_dim = True

  extra_xla: dict[str, tpu_flags.FlagValue] = {
      "xla_latency_hiding_scheduler_rerun": "2",
      "xla_tpu_use_single_sparse_core_for_all_gather_offload": "true",
      "xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes": "16384",
      "xla_tpu_sparse_core_reduce_scatter_offload_min_size_in_bytes": "16384",
      "xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes": "256",
      "xla_tpu_scheduler_percent_shared_memory_limit": "102",
      "xla_jf_rematerialization_percent_shared_memory_limit": "92",
  }
  if enable_layer_scheduler_bwd_tuning:
    extra_xla["xla_tpu_layer_scheduler_min_compute_latency_for_backward_pass"] = (
        25000000
    )
  if disable_pipeline_memory_host_transfers:
    extra_xla["xla_tpu_pipeline_memory_host_transfers"] = "false"
  flag_bundles: list[tpu_flags.FlagMap] = [
      config.libtpu_init_flags,
      tpu_flags.MAXTEXT_SPARSECORE_COLLECTIVES,
  ]
  if enable_ici_ag_pipelining:
    flag_bundles.append(tpu_flags.ICI_AG_PIPELINING)
  flag_bundles.append(extra_xla)
  config.libtpu_init_flags = tpu_flags.merge_flags(*flag_bundles)


def _with_v32_rowwise_fp8_linears(
    config: TpuGraphTrainer.Config,
    *,
    absorbed: bool,
) -> None:
  """Converts V3.2 dense projections to rowwise torchao ``Float8Linear``.

  Keeps ``router.gate``, ``lm_head``, and ``indexer.*`` in BF16 (plus ``wkv_b``
  on Absorbed long-context recipes, where ``DeepSeekV32Attention`` slices
  ``self.wkv_b.weight`` directly into ``w_uk`` / ``w_uv``).
  """
  assert config.model is not None
  from torchtitan.experiments.tpu.components.float8_converter import (  # pylint: disable=g-import-not-at-top
      TpuFloat8LinearConverter,
  )

  filter_fqns = (
      ["router.gate", "lm_head", "indexer", "wkv_b"]
      if absorbed
      else ["router.gate", "lm_head", "indexer"]
  )
  converter = TpuFloat8LinearConverter.Config(
      recipe_name="rowwise",
      filter_fqns=filter_fqns,
  ).build()
  config.model = converter.convert(config.model)


def _with_v32_ep_scan_fp8_stack(
    config: TpuGraphTrainer.Config,
    *,
    ep_degree: int,
    fsdp_group_sizes: tuple[int, ...],
    expert_ag_min_bytes: int,
    enable_dual_sc: bool,
    save_output_fp8: bool = False,
    fused_output_quant: bool = False,
    enable_fp8_linears: bool = True,
) -> TpuGraphTrainer.Config:
  """Applies main+#394 EP/scan/FP8/Dual-SC/pipeline/bucketing levers + V3.2 Pallas KL.

  Matches ``deepseek_v3_671b_fsdp_scan_ep16_4x8x8`` (BF16 reduce/opt states,
  SC collective offload flags, ``DEFER_AND_FUSE``, 3D RoE tokens) plus
  ``qwen3_8``'s full Dual-SC/bucketing/in-graph opt/MAXTEXT SC/ICI AG pipelining
  and FP8 RoE token all-gather on top of FP8 routed experts, V3.2 pure-TC
  ``mask_bits``, and 2D Pallas KL backward.
  """
  assert config.model is not None
  config.training.mixed_precision_reduce = "bfloat16"
  config.optim.optimizer.implementation = "fused_opt_states_bf16"
  tpu = config.tpu_config
  if not tpu.eager_mode:
    tpu.eager_mode = "DEFER_AND_FUSE"
  tpu.ep_transport = "ring_of_experts"
  tpu.ep_capacity_factor = 2.0
  tpu.log_required_ep_capacity_factor = True
  tpu.ep_roe_3d_tokens = True
  tpu.ep_chunk_dw_fp32 = False
  config.compile.scan_expert_all_gathers_under_attn = True
  config.compile.scan_expert_all_gathers_under_attn_bwd = True
  config.compile.scan_expert_all_gathers_under_attn_min_bytes = (
      expert_ag_min_bytes
  )
  config.libtpu_init_flags = tpu_flags.merge_flags(
      config.libtpu_init_flags,
      tpu_flags.SPARSECORE_COLLECTIVE_OFFLOAD,
      tpu_flags.SPARSECORE_REDUCE_SCATTER_V2,
      tpu_flags.LAYER_SCHEDULER_FOR_DEPENDENT_COLLECTIVES,
      tpu_flags.EP_GATHER_COPY_ON_TENSORCORE,
      xla_tpu_offload_gather_to_sparsecore=tpu_flags.REMOVE,
  )
  _apply_v32_p4_sys_tuning(
      config,
      ep_degree=ep_degree,
      fsdp_group_sizes=fsdp_group_sizes,
      enable_dual_sc=enable_dual_sc,
      enable_layer_scheduler_bwd_tuning=True,
  )
  _add_v32_pallas_short_ctx(
      config,
      seq_len=4096,
      enable_kl=True,
      use_pallas_kl_bwd=True,
      use_pallas_mask_bits_indexer=True,
      save_output_fp8=save_output_fp8,
      fused_output_quant=fused_output_quant,
  )
  if enable_fp8_linears:
    _with_v32_rowwise_fp8_linears(config, absorbed=False)
  return config


def deepseek_v32_671b_fsdp_scan_ep16_4x8x8_fp8_experts_mla_pallas_kl() -> (
    TpuGraphTrainer.Config
):
  """61L 4K DeepSeek-V3.2 on TPU7x 4x8x8: EP=16 FP8 experts + P4 sys + zero-remat + 2D Pallas KL."""
  config = deepseek_v3_671b_fsdp_scan_ep16_4x8x8_fp8_experts()
  config = _with_v32_ep_scan_fp8_stack(
      config,
      ep_degree=16,
      fsdp_group_sizes=(32, 512),
      expert_ag_min_bytes=384 * 1024**2,
      enable_dual_sc=True,
      save_output_fp8=True,
      fused_output_quant=True,
  )
  config.compile.scan_offload = ("layer_input", ATTENTION_INNER_ATTENTION)
  config.compile.scan_offload_min_bytes = 2 * 1024**3
  return config


def deepseek_v32_671b_fsdp_scan_ep8_4x8x8_fp8_experts_mla_pallas_kl() -> (
    TpuGraphTrainer.Config
):
  """61L 4K DeepSeek-V3.2 on TPU7x 4x8x8: EP=8 (eFSDP=64) + (64, 8) zero-stride torus + rowwise FP8."""
  config = deepseek_v3_671b_fsdp_scan_ep8_4x8x8_fp8_experts()
  config.parallelism.tpu_topo_mesh_shape = (64, 8)
  config = _with_v32_ep_scan_fp8_stack(
      config,
      ep_degree=8,
      fsdp_group_sizes=(64, 512),
      expert_ag_min_bytes=384 * 1024**2,
      enable_dual_sc=True,
      save_output_fp8=True,
      fused_output_quant=True,
  )
  config.compile.scan_offload = ("layer_input", ATTENTION_INNER_ATTENTION)
  config.compile.scan_offload_min_bytes = 2 * 1024**3
  return config


def deepseek_v32_671b_proxy_scan_ep4_fp8_experts_mla_pallas_kl() -> (
    TpuGraphTrainer.Config
):
  """4L 8-rank TPU7x-only proxy of ``deepseek_v32_671b_fsdp_scan_ep16_4x8x8_fp8_experts_mla_pallas_kl``."""
  config = _deepseek_v3_671b_fsdp(
      num_moe_layers=3, num_experts=32, seqs_per_rank=8
  )
  _scale_to_tpu7x_slice(config, num_ranks=8)
  _scan_dense_then_moe_layers(config)
  _with_fp8_experts(
      config,
      fused_lhs_quant=True,
      w13_tilings=_DSV3_671B_FP8_W13_TILINGS_TPU7X,
      w2_tilings=_DSV3_671B_FP8_W2_TILINGS_TPU7X,
  )
  _with_ep_scan(config, ep_degree=4, ep_transport="ring_of_experts")
  config = _with_v32_ep_scan_fp8_stack(
      config,
      ep_degree=4,
      fsdp_group_sizes=(2, 8),
      expert_ag_min_bytes=192 * 1024**2,
      enable_dual_sc=True,
      save_output_fp8=True,
      fused_output_quant=True,
  )
  config.compile.scan_offload = ("layer_input", ATTENTION_INNER_ATTENTION)
  config.compile.scan_offload_min_bytes = 2 * 1024**3
  return config


# Empirically swept BF16 gmm_v2 / tgmm_v2 tiles on TPU7x for DeepSeek-V3 671B
# (D=7168, F=2048), matching the V3 BF16 EP16 stack within 57.6 MiB VMEM.
_DSV32_BF16_GMM_V2_TILINGS = GmmV2SwigluTilings(
    w13_fwd=(512, 3584, 1024, 2),
    w13_remat=(512, 3584, 2048, 2),
    w2_fwd=(768, 2048, 3584, 2),
    w2_dgrad=(512, 1792, 2048, 3),
    w13_dgrad=(512, 4096, 1792, 3),
    tgmm_w13=(768, 1024, 4096),
    tgmm_w2=(768, 1024, 3584),
)


def _make_v32_bf16_ep_scan_base(
    *,
    num_ranks: int,
    seqs_per_dp_rank: int,
    seq_len: int = 4096,
    cp_degree: int = 1,
    num_dense_layers: int = _NUM_DENSE_LAYERS_671B,
    num_moe_layers: int = _NUM_MOE_LAYERS_671B,
    num_experts: int = _NUM_ROUTED_EXPERTS_671B,
    ep_degree: int = 16,
    balance_attention_window: int = 256,
    enable_moe_pipeline: bool = True,
) -> TpuGraphTrainer.Config:
  """Pure BF16 math/comm + FP32 grad reduce + FP32 fused Adam base on main.

  Zero FP8 anywhere. Combines all merged main V3 BF16+FP32 levers (#485 EP16
  scan base, #487 Dual-SC efsdp_rs + layout_pin, #482 scan deferred grad reduce,
  #476 balanced packing, #478/#479 BF16 gmm_v2 + fused w13 + DSV3 tiles + fused
  backward gather, #480 scan_fuse_fp32_grad_accum, and #510 compile fields).
  Still-open V3 PRs (#483/#484 weight prefetch, #486 drop pipeline ties, #477
  cross-layer carry, #505 chunked cf=2.0) are intentionally omitted here so the
  config builds cleanly on main.
  """
  base = _deepseek_v3_671b_fsdp(
      num_dense_layers=num_dense_layers,
      num_moe_layers=num_moe_layers,
      num_experts=num_experts,
      seqs_per_rank=seqs_per_dp_rank,
      seq_len=seq_len,
  )
  _scale_to_tpu7x_slice(base, num_ranks=num_ranks, cp_degree=cp_degree)
  cfg = _deepseek_v3_scan_ep(base, ep_degree=ep_degree)

  assert cfg.model is not None
  for _, moe, _, _ in cfg.model.traverse(MoE.Config):
    moe.load_balance_coeff = 1e-3
    moe.router.aux_loss = None
  for _, experts, _, _ in cfg.model.traverse(TpuGroupedExperts.Config):
    experts.use_pallas_grouped_mm = True
    experts.use_kernel_native_weight_layout = True
    experts.use_fp8_grouped_mm = False
    experts.fp8_gather_quantized_weights = False
    experts.use_gmm_v2 = True
    experts.use_fused_w13 = True
    experts.gmm_v2_tilings = _DSV32_BF16_GMM_V2_TILINGS

  cfg.training.dtype = "float32"
  cfg.training.mixed_precision_param = "bfloat16"
  cfg.training.mixed_precision_reduce = "float32"
  cfg.optim.optimizer.implementation = "fused"
  dp_ranks = num_ranks // cp_degree
  cfg.training.num_tokens_per_microbatch_per_dp_rank = (
      seqs_per_dp_rank * seq_len
  )
  cfg.training.num_tokens_per_train_step = (
      dp_ranks * seqs_per_dp_rank * seq_len
  )
  cfg.dataloader = c4_test_dataloader(
      shuffle=True, balance_attention_window=balance_attention_window
  )
  cfg.parallelism.enable_tpu_ep_topo_mesh = True

  tpu = cfg.tpu_config
  tpu.ep_transport = "ring_of_experts"
  tpu.ep_capacity_factor = 1.5
  tpu.ep_scale_before_down_proj = True
  tpu.ep_roe_3d_tokens = True
  tpu.ep_roe_sorted_row_scales = True
  tpu.ep_router_vpu_gather = True
  tpu.ep_roe_bf16_fused_bwd_gather = True
  tpu.log_required_ep_capacity_factor = False

  efsdp = num_ranks // ep_degree
  if ep_degree != efsdp:
    # min_bytes=4 MiB on 512 ranks skips small 3D dense shards (router.gate /
    # indexer.wk / wkv_a) while pinning 32-way eFSDP and large 512-way dense
    # gathers to SC1.
    cfg.compile.dual_sc_collectives = DualSparseCoreConfig(
        enabled=True,
        pin_ops=("ag", "efsdp_rs"),
        ep_group_size=ep_degree,
        fsdp_group_sizes=(
            (8, 32, 64, 128, 512) if num_ranks == 512 else (efsdp, num_ranks)
        ),
        only_bf16=False,
        min_bytes=4 * 1024**2 if num_ranks >= 512 else 1024**2,
        layout_pin="outer",
        offload_small_ep_rs=False,
    )

  can_pipeline = enable_moe_pipeline and (seqs_per_dp_rank % 2 == 0)
  cfg.compile.memory_policy = "tpu_selective_and_offload"
  cfg.compile.save_regions = (ATTENTION_INNER_ATTENTION,)
  cfg.compile.scan_offload = ("layer_input",)
  cfg.compile.scan_expert_all_gathers_under_attn = True
  cfg.compile.scan_expert_all_gathers_under_attn_bwd = False
  cfg.compile.scan_expert_all_gathers_under_attn_min_bytes = (
      _BF16_EXPERT_AG_UNDER_ATTN_MIN_BYTES
      if num_ranks >= 512
      else 192 * 1024**2
  )
  cfg.compile.scan_deferred_grad_reduce = (
      "moe.routed_experts.inner_experts.w13_ED2F",
      "moe.routed_experts.inner_experts.w2_EFD",
      "attention.wo.weight",
  )
  cfg.compile.scan_moe_pipeline = 3 if can_pipeline else 0
  cfg.compile.scan_moe_pipeline_barriers = 2 if can_pipeline else 0
  cfg.compile.scan_native_all_gather_dim = True
  cfg.compile.max_async_overlap = True
  cfg.compile.scan_fuse_fp32_grad_accum = can_pipeline

  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags,
      xla_tpu_sparse_core_reduce_scatter_offload_min_size_in_bytes=16384,
      xla_tpu_offload_gather_to_sparsecore=tpu_flags.REMOVE,
      xla_tpu_sparse_core_reduce_scatter_latency_multiplier=6,
  )
  return cfg


def deepseek_v32_671b_fsdp_scan_ep16_4x8x8_bf16_gbs1024() -> (
    TpuGraphTrainer.Config
):
  """61L 4K DeepSeek-V3.2 on 4x8x8: pure BF16 + FP32 reduce/Adam, EP=16, 2/core (GBS 1024)."""
  cfg = _make_v32_bf16_ep_scan_base(
      num_ranks=512,
      seqs_per_dp_rank=2,
      ep_degree=16,
      balance_attention_window=256,
  )
  _add_v32_pallas_short_ctx(
      cfg,
      seq_len=4096,
      enable_kl=True,
      use_pallas_kl_bwd=True,
      use_pallas_mask_bits_indexer=True,
      save_output_fp8=False,
      fused_output_quant=False,
  )
  cfg.compile.save_regions = (
      ATTENTION_INDEXER_MASK,
      ATTENTION_INNER_ATTENTION,
  )
  return cfg


def deepseek_v32_671b_fsdp_scan_ep16_4x8x8_bf16_gbs2048() -> (
    TpuGraphTrainer.Config
):
  """61L 4K DeepSeek-V3.2 on 4x8x8: pure BF16 + FP32 reduce/Adam, EP=16, 4/core (GBS 2048)."""
  cfg = _make_v32_bf16_ep_scan_base(
      num_ranks=512,
      seqs_per_dp_rank=4,
      ep_degree=16,
      balance_attention_window=256,
  )
  _add_v32_pallas_short_ctx(
      cfg,
      seq_len=4096,
      enable_kl=True,
      use_pallas_kl_bwd=True,
      use_pallas_mask_bits_indexer=True,
      save_output_fp8=False,
      fused_output_quant=False,
  )
  cfg.compile.save_regions = (
      ATTENTION_INDEXER_MASK,
      ATTENTION_INNER_ATTENTION,
  )
  return cfg


def deepseek_v32_671b_proxy_scan_ep2_4k_bf16() -> TpuGraphTrainer.Config:
  """4L 16-rank (2x2x2) TPU7x proxy of ``deepseek_v32_671b_fsdp_scan_ep16_4x8x8_bf16_gbs1024``."""
  cfg = _make_v32_bf16_ep_scan_base(
      num_ranks=16,
      seqs_per_dp_rank=2,
      num_dense_layers=1,
      num_moe_layers=3,
      num_experts=32,
      ep_degree=2,
      balance_attention_window=256,
  )
  _add_v32_pallas_short_ctx(
      cfg,
      seq_len=4096,
      enable_kl=True,
      use_pallas_kl_bwd=True,
      use_pallas_mask_bits_indexer=True,
      save_output_fp8=False,
      fused_output_quant=False,
  )
  cfg.compile.save_regions = (
      ATTENTION_INDEXER_MASK,
      ATTENTION_INNER_ATTENTION,
  )
  return cfg


def _enable_v32_absorbed_cp(
    config: TpuGraphTrainer.Config,
    *,
    cp_degree: int,
    enable_kl: bool = True,
    index_share_block_size: int = 1,
    save_output_fp8: bool = False,
    save_output_bf16: bool = False,
    sparse_mla_qb: int | None = None,
    cp_headtail_stripes: int = 1,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    aligned_split_bwd: bool = False,
) -> TpuGraphTrainer.Config:
  """Configures DeepSeek-V3.2 Absorbed SparseMLA + head-tail CP."""
  from torchtitan.experiments.tpu.deepseek_v32 import IndexerLoss  # pylint: disable=g-import-not-at-top
  from torchtitan.models.common.rope import CosSinRoPE  # pylint: disable=g-import-not-at-top

  assert config.model is not None
  model_config = cast(DeepSeekV3Model.Config, config.model)
  seq_len = config.training.max_context_length
  model_config.max_context_length = max(
      model_config.max_context_length, seq_len
  )
  indexer_loss = (
      IndexerLoss.Config(coeff=1e-4, sparse=True, log_metric=False)
      if enable_kl
      else None
  )
  with_indexer(
      model_config,
      sparse_attention="absorbed",
      indexer_loss=indexer_loss,
      index_share_block_size=index_share_block_size,
      save_output_fp8=save_output_fp8,
      save_output_bf16=save_output_bf16,
      sparse_mla_qb=sparse_mla_qb,
      scatter_key_tile=scatter_key_tile,
      bwd_mxu_fp8=bwd_mxu_fp8,
      aligned_split_bwd=aligned_split_bwd,
  )
  for _, rope, _, _ in model_config.traverse(CosSinRoPE.Config):
    rope.max_context_length = max(rope.max_context_length, seq_len)
  if save_output_fp8 or save_output_bf16:
    config.compile.memory_policy = "tpu_selective_and_offload"
    config.compile.save_regions = (
        ATTENTION_INDEXER_MASK,
        ATTENTION_INNER_ATTENTION,
    )
    if config.compile.use_scan_layers:
      # Threshold at 2 GiB so 58L MoE saved attention output (14.5-29 GiB) and
      # Exact topk_indices (14.5 GiB) offload to host while 3L dense + small
      # lse/scale stay in HBM.
      config.compile.scan_offload_min_bytes = 2 * 1024**3
      config.compile.scan_offload = (
          ("layer_input", ATTENTION_INNER_ATTENTION, ATTENTION_INDEXER_MASK)
          if index_share_block_size == 1
          else ("layer_input", ATTENTION_INNER_ATTENTION)
      )
  # Absorbed SparseMLA calls our Pallas kernels directly (not Tokamax Splash);
  # disable the Splash patch and Splash-anchored pass before CP validation.
  config.splash_attention_kernel = SplashAttentionKernelConfig(
      use_splash_attention_kernel=False,
      use_tokamax_splash_attention_kernel=False,
  )
  config.compile.graph_split.expert_all_gathers_under_splash = False
  # Use standard Latency-Hiding Scheduler (keeping SC AG & SC RS offload on):
  # avoids the 3-chunk SparseCore scatter sawtooth stall under custom Pallas
  # SparseCore gather/scatter kernels (-25.6 ms/L scatter wait in 6L XProf).
  config.libtpu_init_flags = tpu_flags.merge_flags(
      config.libtpu_init_flags,
      {
          "xla_tpu_enable_latency_hiding_layer_scheduler": False,
          "xla_tpu_enable_sparse_core_collective_aggregator": False,
      },
  )
  if _REAL_ROPE_OVERRIDE not in config.override.imports:
    config.override.imports.append(_REAL_ROPE_OVERRIDE)
  config.parallelism.context_parallel_degree = cp_degree
  config.parallelism.context_parallel_load_balancer = tpu_cp_load_balancer(
      "all_gather"
  )
  config = apply_transforms(
      config,
      [
          ContextParallelTransform(
              inner_attention=KVAllGatherCPScaledDotProductInnerAttention
          )
      ],
  )
  if cp_headtail_stripes != 1:
    assert config.model is not None
    for _, inner_cfg, _, _ in config.model.traverse(
        KVAllGatherCPScaledDotProductInnerAttention.Config
    ):
      inner_cfg.headtail_stripes = cp_headtail_stripes
  return config


def _with_v32_absorbed_ep_scan_fp8_stack(
    config: TpuGraphTrainer.Config,
    *,
    ep_degree: int,
    cp_degree: int,
    fsdp_group_sizes: tuple[int, ...],
    expert_ag_min_bytes: int,
    enable_dual_sc: bool,
    enable_kl: bool = True,
    index_share_block_size: int = 1,
    save_output_fp8: bool = True,
    sparse_mla_qb: int | None = None,
    enable_ici_ag_pipelining: bool = True,
    cp_headtail_stripes: int = 1,
    enable_fp8_linears: bool = True,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = True,
    aligned_split_bwd: bool | None = None,
    enable_max_async_overlap: bool = True,
    enable_pipeline_host_transfers: bool = True,
) -> TpuGraphTrainer.Config:
  """Applies Scan + EP + FP8 experts + P4 sys stack + zero-remat Absorbed SparseMLA CP."""
  assert config.model is not None
  eff_aligned_split = (
      (index_share_block_size == 1)
      if aligned_split_bwd is None
      else aligned_split_bwd
  )
  _scan_dense_then_moe_layers(config)
  _with_fp8_experts(
      config,
      fused_lhs_quant=True,
      w13_tilings=_DSV3_671B_FP8_W13_TILINGS_TPU7X,
      w2_tilings=_DSV3_671B_FP8_W2_TILINGS_TPU7X,
  )
  _with_ep_scan(
      config,
      ep_degree=ep_degree,
      ep_transport="ring_of_experts",
      num_token_chunks=1,
  )
  config.training.mixed_precision_reduce = "bfloat16"
  config.optim.optimizer.implementation = "fused_opt_states_bf16"
  tpu = config.tpu_config
  if not tpu.eager_mode:
    tpu.eager_mode = "DEFER_AND_FUSE"
  tpu.log_required_ep_capacity_factor = True
  tpu.ep_roe_3d_tokens = True
  tpu.ep_chunk_dw_fp32 = False
  config.compile.scan_expert_all_gathers_under_attn = True
  config.compile.scan_expert_all_gathers_under_attn_bwd = True
  config.compile.scan_expert_all_gathers_under_attn_min_bytes = (
      expert_ag_min_bytes
  )
  config.libtpu_init_flags = tpu_flags.merge_flags(
      config.libtpu_init_flags,
      tpu_flags.SPARSECORE_COLLECTIVE_OFFLOAD,
      tpu_flags.SPARSECORE_REDUCE_SCATTER_V2,
      tpu_flags.EP_GATHER_COPY_ON_TENSORCORE,
      xla_tpu_offload_gather_to_sparsecore=tpu_flags.REMOVE,
  )
  _apply_v32_p4_sys_tuning(
      config,
      ep_degree=ep_degree,
      fsdp_group_sizes=fsdp_group_sizes,
      enable_dual_sc=enable_dual_sc,
      enable_layer_scheduler_bwd_tuning=False,
      optimizer_compile="eager",
      dual_sc_pin_ops=("ag",),
      dual_sc_offload_small_ep_rs=False,
      disable_pipeline_memory_host_transfers=not enable_pipeline_host_transfers,
      enable_ici_ag_pipelining=enable_ici_ag_pipelining,
  )
  config = _enable_v32_absorbed_cp(
      config,
      cp_degree=cp_degree,
      enable_kl=enable_kl,
      index_share_block_size=index_share_block_size,
      save_output_fp8=save_output_fp8,
      sparse_mla_qb=sparse_mla_qb,
      cp_headtail_stripes=cp_headtail_stripes,
      scatter_key_tile=scatter_key_tile,
      bwd_mxu_fp8=bwd_mxu_fp8,
      aligned_split_bwd=eff_aligned_split,
  )
  if enable_fp8_linears:
    _with_v32_rowwise_fp8_linears(config, absorbed=True)
  if enable_max_async_overlap:
    config.compile.max_async_overlap = True
  if enable_pipeline_host_transfers:
    config.libtpu_init_flags = tpu_flags.merge_flags(
        config.libtpu_init_flags,
        {"xla_tpu_pipeline_memory_host_transfers": True},
    )
  if ep_degree == 16 and cp_degree == 8:
    config.parallelism.tpu_topo_mesh_shape = (32, 16)
  return config


def deepseek_v32_671b_proxy_32k_cp8_absorbed() -> TpuGraphTrainer.Config:
  """4L 8-rank TPU7x 32K CP=8 Exact Absorbed SparseMLA proxy (full_and_offload)."""
  config = _deepseek_v3_671b_fsdp(
      num_moe_layers=3, num_experts=32, seqs_per_rank=1, seq_len=32768
  )
  _scale_to_tpu7x_slice(config, num_ranks=8, cp_degree=8, hierarchical_rs=False)
  return _enable_v32_absorbed_cp(config, cp_degree=8)


def deepseek_v32_671b_proxy_32k_cp8_bshare4() -> TpuGraphTrainer.Config:
  """4L 8-rank TPU7x 32K CP=8 Block-Shared (qb=4) Absorbed SparseMLA proxy (full_and_offload)."""
  config = _deepseek_v3_671b_fsdp(
      num_moe_layers=3, num_experts=32, seqs_per_rank=1, seq_len=32768
  )
  _scale_to_tpu7x_slice(config, num_ranks=8, cp_degree=8, hierarchical_rs=False)
  return _enable_v32_absorbed_cp(config, cp_degree=8, index_share_block_size=4)


def deepseek_v32_671b_proxy_scan_ep4_32k_cp4_bshare4_fp8() -> (
    TpuGraphTrainer.Config
):
  """4L 16-rank TPU7x (2x2x2) proxy: B=2 S=32K CP=4 EP=4 Scan FP8 + P4 sys + zero-remat bshare4."""
  config = _deepseek_v3_671b_fsdp(
      num_moe_layers=3, num_experts=32, seqs_per_rank=2, seq_len=32768
  )
  _scale_to_tpu7x_slice(config, num_ranks=16, cp_degree=4, hierarchical_rs=False)
  return _with_v32_absorbed_ep_scan_fp8_stack(
      config,
      ep_degree=4,
      cp_degree=4,
      fsdp_group_sizes=(4,),
      expert_ag_min_bytes=192 * 1024**2,
      enable_dual_sc=True,
      index_share_block_size=4,
      save_output_fp8=True,
  )


def deepseek_v32_671b_proxy_scan_ep4_32k_cp4_absorbed_fp8() -> (
    TpuGraphTrainer.Config
):
  """4L 16-rank TPU7x (2x2x2) proxy: B=2 S=32K CP=4 EP=4 Scan FP8 + P4 sys + zero-remat Exact."""
  config = _deepseek_v3_671b_fsdp(
      num_moe_layers=3, num_experts=32, seqs_per_rank=2, seq_len=32768
  )
  _scale_to_tpu7x_slice(config, num_ranks=16, cp_degree=4, hierarchical_rs=False)
  return _with_v32_absorbed_ep_scan_fp8_stack(
      config,
      ep_degree=4,
      cp_degree=4,
      fsdp_group_sizes=(4,),
      expert_ag_min_bytes=192 * 1024**2,
      enable_dual_sc=True,
      index_share_block_size=1,
      save_output_fp8=True,
      cp_headtail_stripes=4,
  )


def deepseek_v32_671b_fsdp_4x8x8_32k_cp8_absorbed() -> TpuGraphTrainer.Config:
  """61L 671B on 4x8x8 (dp=64, cp=8), B=8 S=32K, Exact Absorbed (full_and_offload)."""
  config = _deepseek_v3_671b_fsdp(
      num_dense_layers=_NUM_DENSE_LAYERS_671B,
      num_moe_layers=_NUM_MOE_LAYERS_671B,
      num_experts=_NUM_ROUTED_EXPERTS_671B,
      seqs_per_rank=8,
      seq_len=32768,
  )
  _scale_to_tpu7x_slice(config, num_ranks=512, cp_degree=8)
  return _enable_v32_absorbed_cp(config, cp_degree=8)


def deepseek_v32_671b_fsdp_4x8x8_32k_cp8_bshare4() -> TpuGraphTrainer.Config:
  """61L 671B on 4x8x8 (dp=64, cp=8), B=8 S=32K, Block-Shared qb=4 (full_and_offload)."""
  config = _deepseek_v3_671b_fsdp(
      num_dense_layers=_NUM_DENSE_LAYERS_671B,
      num_moe_layers=_NUM_MOE_LAYERS_671B,
      num_experts=_NUM_ROUTED_EXPERTS_671B,
      seqs_per_rank=8,
      seq_len=32768,
  )
  _scale_to_tpu7x_slice(config, num_ranks=512, cp_degree=8)
  return _enable_v32_absorbed_cp(config, cp_degree=8, index_share_block_size=4)


def deepseek_v32_671b_fsdp_4x8x8_128k_cp8_absorbed() -> TpuGraphTrainer.Config:
  """61L 671B on 4x8x8 (dp=64, cp=8), B=2 S=128K (32K/rank), Exact Absorbed (full_and_offload)."""
  config = _deepseek_v3_671b_fsdp(
      num_dense_layers=_NUM_DENSE_LAYERS_671B,
      num_moe_layers=_NUM_MOE_LAYERS_671B,
      num_experts=_NUM_ROUTED_EXPERTS_671B,
      seqs_per_rank=2,
      seq_len=131072,
  )
  _scale_to_tpu7x_slice(config, num_ranks=512, cp_degree=8)
  return _enable_v32_absorbed_cp(config, cp_degree=8)


def deepseek_v32_671b_fsdp_4x8x8_128k_cp8_bshare8() -> TpuGraphTrainer.Config:
  """61L 671B on 4x8x8 (dp=64, cp=8), B=2 S=128K (32K/rank), Block-Shared qb=8 (full_and_offload)."""
  config = _deepseek_v3_671b_fsdp(
      num_dense_layers=_NUM_DENSE_LAYERS_671B,
      num_moe_layers=_NUM_MOE_LAYERS_671B,
      num_experts=_NUM_ROUTED_EXPERTS_671B,
      seqs_per_rank=2,
      seq_len=131072,
  )
  _scale_to_tpu7x_slice(config, num_ranks=512, cp_degree=8)
  return _enable_v32_absorbed_cp(config, cp_degree=8, index_share_block_size=8)


def deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_bshare4_fp8() -> (
    TpuGraphTrainer.Config
):
  """61L 671B on 4x8x8: B=8 S=32K CP=8 EP=16 Scan FP8 + P4 sys + zero-remat bshare4."""
  config = _deepseek_v3_671b_fsdp(
      num_dense_layers=_NUM_DENSE_LAYERS_671B,
      num_moe_layers=_NUM_MOE_LAYERS_671B,
      num_experts=_NUM_ROUTED_EXPERTS_671B,
      seqs_per_rank=8,
      seq_len=32768,
  )
  _scale_to_tpu7x_slice(config, num_ranks=512, cp_degree=8)
  return _with_v32_absorbed_ep_scan_fp8_stack(
      config,
      ep_degree=16,
      cp_degree=8,
      fsdp_group_sizes=(32,),
      expert_ag_min_bytes=384 * 1024**2,
      enable_dual_sc=True,
      index_share_block_size=4,
      save_output_fp8=True,
  )


def deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_absorbed_fp8() -> (
    TpuGraphTrainer.Config
):
  """61L 671B on 4x8x8: B=8 S=32K CP=8 EP=16 Scan FP8 + P4 sys + zero-remat Exact."""
  config = _deepseek_v3_671b_fsdp(
      num_dense_layers=_NUM_DENSE_LAYERS_671B,
      num_moe_layers=_NUM_MOE_LAYERS_671B,
      num_experts=_NUM_ROUTED_EXPERTS_671B,
      seqs_per_rank=8,
      seq_len=32768,
  )
  _scale_to_tpu7x_slice(config, num_ranks=512, cp_degree=8)
  return _with_v32_absorbed_ep_scan_fp8_stack(
      config,
      ep_degree=16,
      cp_degree=8,
      fsdp_group_sizes=(32,),
      expert_ag_min_bytes=384 * 1024**2,
      enable_dual_sc=True,
      index_share_block_size=1,
      save_output_fp8=True,
      cp_headtail_stripes=8,
  )


def deepseek_v32_671b_fsdp_scan_ep16_4x8x8_128k_cp8_bshare8_fp8() -> (
    TpuGraphTrainer.Config
):
  """61L 671B on 4x8x8: B=2 S=128K CP=8 EP=16 Scan FP8 + P4 sys + zero-remat bshare8."""
  config = _deepseek_v3_671b_fsdp(
      num_dense_layers=_NUM_DENSE_LAYERS_671B,
      num_moe_layers=_NUM_MOE_LAYERS_671B,
      num_experts=_NUM_ROUTED_EXPERTS_671B,
      seqs_per_rank=2,
      seq_len=131072,
  )
  _scale_to_tpu7x_slice(config, num_ranks=512, cp_degree=8)
  return _with_v32_absorbed_ep_scan_fp8_stack(
      config,
      ep_degree=16,
      cp_degree=8,
      fsdp_group_sizes=(32,),
      expert_ag_min_bytes=384 * 1024**2,
      enable_dual_sc=True,
      index_share_block_size=8,
      save_output_fp8=True,
  )


def deepseek_v32_671b_fsdp_scan_ep16_4x8x8_128k_cp8_absorbed_fp8() -> (
    TpuGraphTrainer.Config
):
  """61L 671B on 4x8x8: B=2 S=128K CP=8 EP=16 Scan FP8 + P4 sys + zero-remat Exact."""
  config = _deepseek_v3_671b_fsdp(
      num_dense_layers=_NUM_DENSE_LAYERS_671B,
      num_moe_layers=_NUM_MOE_LAYERS_671B,
      num_experts=_NUM_ROUTED_EXPERTS_671B,
      seqs_per_rank=2,
      seq_len=131072,
  )
  _scale_to_tpu7x_slice(config, num_ranks=512, cp_degree=8)
  # 128K Exact carries 14.5 GiB of topk_indices host offload + larger runtime
  # staging buffers; keep ICI_AG_PIPELINING, MAO, and pipelined host transfers
  # disabled to preserve HBM headroom (94.01 GiB / 97.9% with MAO+hostpipe on
  # 4x8x8 vs ~76.8 GiB conservative).
  return _with_v32_absorbed_ep_scan_fp8_stack(
      config,
      ep_degree=16,
      cp_degree=8,
      fsdp_group_sizes=(32,),
      expert_ag_min_bytes=384 * 1024**2,
      enable_dual_sc=True,
      index_share_block_size=1,
      save_output_fp8=True,
      enable_ici_ag_pipelining=False,
      cp_headtail_stripes=8,
      enable_max_async_overlap=False,
      enable_pipeline_host_transfers=False,
  )


def _with_v32_absorbed_ep_scan_bf16_stack(
    *,
    num_ranks: int,
    seqs_per_dp_rank: int,
    seq_len: int,
    ep_degree: int,
    cp_degree: int,
    num_dense_layers: int = _NUM_DENSE_LAYERS_671B,
    num_moe_layers: int = _NUM_MOE_LAYERS_671B,
    num_experts: int = _NUM_ROUTED_EXPERTS_671B,
    index_share_block_size: int = 1,
    cp_headtail_stripes: int = 1,
    enable_kl: bool = True,
    save_output_bf16: bool = True,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    aligned_split_bwd: bool | None = None,
) -> TpuGraphTrainer.Config:
  """Pure BF16+FP32 Scan+EP+CP Absorbed SparseMLA stack (zero FP8 anywhere).

  Defaults to zero-remat fused ``w_uv`` with BF16 saved output
  (``save_output_bf16=True``), lossless ``aligned_split_bwd=True`` on Exact
  (``index_share_block_size == 1``), 4x8x8 ``(32, 16)`` torus topology mesh
  when ``num_ranks == 512``, Dual-SC ``ep_rs`` pinning, SparseCore AllReduce
  offload, and pipelined host-memory transfers.
  """
  eff_aligned_split = (
      (index_share_block_size == 1)
      if aligned_split_bwd is None
      else aligned_split_bwd
  )
  cfg = _make_v32_bf16_ep_scan_base(
      num_ranks=num_ranks,
      seqs_per_dp_rank=seqs_per_dp_rank,
      seq_len=seq_len,
      cp_degree=cp_degree,
      num_dense_layers=num_dense_layers,
      num_moe_layers=num_moe_layers,
      num_experts=num_experts,
      ep_degree=ep_degree,
      balance_attention_window=0,
  )
  cfg = _enable_v32_absorbed_cp(
      cfg,
      cp_degree=cp_degree,
      enable_kl=enable_kl,
      index_share_block_size=index_share_block_size,
      save_output_fp8=False,
      save_output_bf16=save_output_bf16,
      cp_headtail_stripes=cp_headtail_stripes,
      scatter_key_tile=scatter_key_tile,
      bwd_mxu_fp8=bwd_mxu_fp8,
      aligned_split_bwd=eff_aligned_split,
  )
  if num_ranks == 512 and cp_degree == 8 and ep_degree == 16:
    cfg.parallelism.tpu_topo_mesh_shape = (32, 16)
  if cfg.compile.dual_sc_collectives.enabled:
    cfg.compile.dual_sc_collectives.pin_ops = ("ag", "ep_rs", "efsdp_rs")
  # Leave #483/#484/#486 (weight prefetch / drop pipeline ties) at their False
  # defaults on 32K/128K long context: 61L 4x8x8 A/B showed enabling them
  # together added +0.9-2.7 GiB HBM and regressed throughput by -0.3% to -4.0%
  # across 32K/128K (worst on 128K BS8: 1,777 vs 1,852 tok/s/chip).
  if not save_output_bf16:
    # Fallback remat path: recompute sparse_mla_fwd instead of saving O_latent.
    cfg.compile.memory_policy = "tpu_selective_and_offload"
    cfg.compile.save_regions = (ATTENTION_INDEXER_MASK,)
    cfg.compile.scan_offload = (
        ("layer_input", ATTENTION_INDEXER_MASK)
        if index_share_block_size == 1 and seq_len >= 32768
        else ("layer_input",)
    )
    cfg.compile.scan_offload_min_bytes = 2 * 1024**3
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags,
      {
          "xla_tpu_pipeline_memory_host_transfers": True,
          "xla_tpu_enable_sparse_core_collective_offload_all_reduce": True,
          "xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes": 256,
      },
  )
  return cfg


def deepseek_v32_671b_proxy_scan_ep2_32k_cp4_absorbed_bf16() -> (
    TpuGraphTrainer.Config
):
  """4L 16-rank (2x2x2) pure BF16+FP32 proxy: 32K CP=4 EP=2 Exact Absorbed."""
  return _with_v32_absorbed_ep_scan_bf16_stack(
      num_ranks=16,
      seqs_per_dp_rank=2,
      seq_len=32768,
      ep_degree=2,
      cp_degree=4,
      num_dense_layers=1,
      num_moe_layers=3,
      num_experts=32,
      index_share_block_size=1,
      cp_headtail_stripes=4,
  )


def deepseek_v32_671b_proxy_scan_ep2_32k_cp4_bshare4_bf16() -> (
    TpuGraphTrainer.Config
):
  """4L 16-rank (2x2x2) pure BF16+FP32 proxy: 32K CP=4 EP=2 bshare4 Absorbed."""
  return _with_v32_absorbed_ep_scan_bf16_stack(
      num_ranks=16,
      seqs_per_dp_rank=2,
      seq_len=32768,
      ep_degree=2,
      cp_degree=4,
      num_dense_layers=1,
      num_moe_layers=3,
      num_experts=32,
      index_share_block_size=4,
  )


def deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_absorbed_bf16_8kt() -> (
    TpuGraphTrainer.Config
):
  """61L 671B on 4x8x8: 32K CP=8 EP=16 pure BF16+FP32, 8K tok/core (2 seq/DP), Exact."""
  return _with_v32_absorbed_ep_scan_bf16_stack(
      num_ranks=512,
      seqs_per_dp_rank=2,
      seq_len=32768,
      ep_degree=16,
      cp_degree=8,
      index_share_block_size=1,
      cp_headtail_stripes=8,
  )


def deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_absorbed_bf16() -> (
    TpuGraphTrainer.Config
):
  """61L 671B on 4x8x8: 32K CP=8 EP=16 pure BF16+FP32, 16K tok/core (4 seq/DP), Exact."""
  return _with_v32_absorbed_ep_scan_bf16_stack(
      num_ranks=512,
      seqs_per_dp_rank=4,
      seq_len=32768,
      ep_degree=16,
      cp_degree=8,
      index_share_block_size=1,
      cp_headtail_stripes=8,
  )


def deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_bshare4_bf16_8kt() -> (
    TpuGraphTrainer.Config
):
  """61L 671B on 4x8x8: 32K CP=8 EP=16 pure BF16+FP32, 8K tok/core (2 seq/DP), bshare4."""
  return _with_v32_absorbed_ep_scan_bf16_stack(
      num_ranks=512,
      seqs_per_dp_rank=2,
      seq_len=32768,
      ep_degree=16,
      cp_degree=8,
      index_share_block_size=4,
  )


def deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_bshare4_bf16() -> (
    TpuGraphTrainer.Config
):
  """61L 671B on 4x8x8: 32K CP=8 EP=16 pure BF16+FP32, 16K tok/core (4 seq/DP), bshare4."""
  return _with_v32_absorbed_ep_scan_bf16_stack(
      num_ranks=512,
      seqs_per_dp_rank=4,
      seq_len=32768,
      ep_degree=16,
      cp_degree=8,
      index_share_block_size=4,
  )


def _save_moe_routing(cfg: TpuGraphTrainer.Config) -> TpuGraphTrainer.Config:
  """Save the MoE router's top-k/sort results instead of recomputing them in the backward.

  61L 4x8x8 128K CP8: -0.34% step time, peak HBM unchanged (75.54 GiB).
  """
  cfg.compile.save_regions = tuple(cfg.compile.save_regions) + tuple(
      r for r in (MOE_ROUTING, MOE_ROE_ROUTING) if r not in cfg.compile.save_regions
  )
  return cfg


def deepseek_v32_671b_fsdp_scan_ep16_4x8x8_128k_cp8_absorbed_bf16() -> (
    TpuGraphTrainer.Config
):
  """61L 671B on 4x8x8: 128K CP=8 EP=16 pure BF16+FP32, 16K tok/core (1 seq/DP), Exact."""
  return _save_moe_routing(
      _with_v32_absorbed_ep_scan_bf16_stack(
          num_ranks=512,
          seqs_per_dp_rank=1,
          seq_len=131072,
          ep_degree=16,
          cp_degree=8,
          index_share_block_size=1,
          cp_headtail_stripes=8,
      )
  )


def deepseek_v32_671b_fsdp_scan_ep16_4x8x8_128k_cp8_bshare8_bf16() -> (
    TpuGraphTrainer.Config
):
  """61L 671B on 4x8x8: 128K CP=8 EP=16 pure BF16+FP32, 16K tok/core (1 seq/DP), bshare8."""
  return _with_v32_absorbed_ep_scan_bf16_stack(
      num_ranks=512,
      seqs_per_dp_rank=1,
      seq_len=131072,
      ep_degree=16,
      cp_degree=8,
      index_share_block_size=8,
  )


def deepseek_v32_671b_l5_scan_ep16_4x8x8_128k_cp8_absorbed_bf16() -> (
    TpuGraphTrainer.Config
):
  """5L (1 dense + 4 MoE) depth proxy of ``..._128k_cp8_absorbed_bf16`` on the same 4x8x8 mesh."""
  return _save_moe_routing(
      _with_v32_absorbed_ep_scan_bf16_stack(
          num_ranks=512,
          seqs_per_dp_rank=1,
          seq_len=131072,
          ep_degree=16,
          cp_degree=8,
          num_dense_layers=1,
          num_moe_layers=4,
          index_share_block_size=1,
          cp_headtail_stripes=8,
      )
  )


def deepseek_v32_671b_l5_scan_ep16_4x8x8_bf16_gbs1024() -> (
    TpuGraphTrainer.Config
):
  """5L (1 dense + 4 MoE) depth proxy of ``deepseek_v32_671b_fsdp_scan_ep16_4x8x8_bf16_gbs1024``."""
  cfg = _make_v32_bf16_ep_scan_base(
      num_ranks=512,
      seqs_per_dp_rank=2,
      num_dense_layers=1,
      num_moe_layers=4,
      ep_degree=16,
      balance_attention_window=256,
  )
  _add_v32_pallas_short_ctx(
      cfg,
      seq_len=4096,
      enable_kl=True,
      use_pallas_kl_bwd=True,
      use_pallas_mask_bits_indexer=True,
      save_output_fp8=False,
      fused_output_quant=False,
  )
  cfg.compile.save_regions = (
      ATTENTION_INDEXER_MASK,
      ATTENTION_INNER_ATTENTION,
  )
  return cfg
