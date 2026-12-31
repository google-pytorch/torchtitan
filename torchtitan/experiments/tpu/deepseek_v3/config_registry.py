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
from torchtitan.experiments.tpu.graph_trainer.config import (
    DualSparseCoreConfig,
    GraphSplitterConfig,
    TpuGraphTrainerCompileConfig,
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
) -> TpuGraphTrainer.Config:
  """DeepSeek-V3 671B with ``num_dense_layers`` dense and ``num_moe_layers`` MoE layers.

  Builds the full model (3 dense + 58 MoE, 256 experts) and its smaller proxies;
  every layer keeps the 671B shapes. Tokamax Splash attention, Pallas grouped
  matmuls, FSDP only, full rematerialization with host offload at layer
  boundaries. Routing: see ``_set_moe_to_deepseek_v3_routing``; MTP off.
  Random weights, test tokenizer and the local C4 sample, so it runs without
  assets.
  """
  base = TPUTrainerConfig(
      loss=CrossEntropyLoss.Config(),
      hf_assets_path="./tests/assets/tokenizer",
      metrics=MetricsProcessor.Config(log_freq=1),
      model=model_registry("671B", seq_len=4096),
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
          max_context_length=4096,
          num_tokens_per_microbatch_per_dp_rank=seqs_per_rank * 4096,
          steps=20,
      ),
      checkpointer=None,
      profiler=Profiler.Config(enable_profiling=False),
      validator=None,
      tpu_config=TPUConfig(),
      loss_kernel=LossKernelConfig(use_loss_kernel=False),
  )
  _with_tpu_kernels(base)
  _enable_pallas_cross_entropy(base)
  base.parallelism = ParallelismConfig(
      use_simple_fsdp=True,
      enable_tpu_topo_mesh=True,
      data_parallel_shard_degree=-1,
      expert_parallel_degree=1,
      fsdp_reshard_after_forward="always",
  )
  model_config = cast(DeepSeekV3Model.Config, base.model)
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
    config: TpuGraphTrainer.Config, num_ranks: int
) -> None:
  """FSDP over all ``num_ranks`` TensorCores of a TPU7x slice, one microbatch.

  Hierarchical n-D reduce-scatter lowering, as in the Qwen3-235B 4x4x4 recipe.
  """
  config.parallelism.data_parallel_shard_degree = num_ranks
  config.training.num_tokens_per_train_step = (
      num_ranks * config.training.num_tokens_per_microbatch_per_dp_rank
  )
  config.libtpu_init_flags = tpu_flags.merge_flags(
      config.libtpu_init_flags,
      _DSV3_671B_OFFLOAD_FLAGS,
      tpu_flags.HIERARCHICAL_REDUCE_SCATTER,
  )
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


# Empirically swept BF16 gmm_v2 / tgmm_v2 tiles on TPU7x for DeepSeek-V3 671B
# (D=7168, F=2048): full-K (tk=7168, num_k=1) on w13_fwd (tn=512) and w13_remat
# (tn=1024) unlocks cross-M-tile VMEM weight reuse under dual-SC HBM contention,
# paired with wide tile_n on tgmm_w13 (4096) and tgmm_w2 (3584) within the
# 57.6 MiB scoped VMEM budget.
_DSV3_BF16_GMM_V2_TILINGS = GmmV2SwigluTilings(
    w13_fwd=(512, 7168, 512, 2),
    w13_remat=(512, 7168, 1024, 2),
    w2_fwd=(768, 2048, 3584, 2),
    w2_dgrad=(512, 1792, 2048, 3),
    w13_dgrad=(512, 4096, 1792, 3),
    tgmm_w13=(768, 1024, 4096),
    tgmm_w2=(768, 1024, 3584),
)


def _with_bf16_levers(config: TpuGraphTrainer.Config) -> TpuGraphTrainer.Config:
  """Turns on the scan, kernel, and SparseCore levers on the BF16 EP16 recipe.

  - Unified ``gmm_v2`` + fused ``w13_ED2F`` expert GMMs with full-K
    (``num_k=1``) DeepSeek-V3 TPU7x tiles and fused BF16 RoE forward/backward
    gathers (``ep_roe_bf16_fused_fwd_gather``, ``ep_roe_bf16_fused_bwd_gather``).
  - Lineage-aligned dropless Ring-of-Experts (``ep_capacity_factor=2.0``,
    ``ep_overflow_mode="chunked"``), using single-launch 2-microbatch FP32
    ``bf16_tgmm_2mb_f32`` + FP32 overflow-tail ``dW`` accumulation
    (``fuse_tgmm_v2_dw_accum=True``, ``ep_chunk_dw_fp32=False``) on ``<= 2``
    sequences/core (``gbs1024``) and ``ep_chunk_dw_fp32=True``
    (``fuse_tgmm_v2_dw_accum=False``) on ``4`` sequences/core (``gbs2048``).
  - Splash-attention LPT microbatch balancing (``balance_attention_window=256``),
    ``TT_MLA_SPLASH_FWD_BLOCK=512`` / ``TT_MLA_SPLASH_BWD_BLOCK=512``,
    ``PallasCrossEntropyLoss`` ``fwd_block_sizes=(2048, 1024, 2048)``, and
    ``xla_tpu_enable_sparse_core_reduce_scatter_padding=true``.
  - SparseCore pins: EP token all-gathers and EP reduce-scatters on SC0;
    expert-FSDP and 512-way dense weight all-gathers and expert weight-gradient
    reduce-scatters on SC1, plus ``"fsdp_rs"`` splitting deferred 512-way dense
    FP32 reduce-scatters across SC0 (``[48, 128) MiB``) and SC1 (``>= 128 MiB``)
    on ``<= 2`` sequences/core (``gbs1024``).
  - Cross-layer 2-microbatch MoE combine carry (``scan_moe_cross_layer``),
    backward EP dispatch token all-gather prefetch (``scan_backward_ep_prefetch``),
    host-offloaded ``layer_input`` + ``layer_output``, and batch-gated deferred
    FP32 grad reduce / selective remat (7 deferred parameters and 8 saved
    regions on ``<= 2`` sequences/core ``gbs1024``; 3 deferred parameters and 2
    saved regions on ``4`` sequences/core ``gbs2048`` to avoid adding HBM
    buffers on the larger microbatch).
  - Forward and backward weight prefetch one scan step early, including
    functionalized ``*_copy`` view chains, ``>= 1 MiB`` 1-D weight gathers
    (required so cross-layer carry prefetches all 10 MoE / 7 dense weights),
    and ``max_async_overlap_allow_kor=True`` on ``<= 2`` sequences/core
    (``gbs1024``) only (kept ``False`` on ``gbs2048`` to avoid OOM from earlier
    weight-buffer overlap with peak activations).
  - Replicated 1-D per-layer norms (``scan_replicate_1d_params``) with their
    FP32 grad all-reduce hoisted outside the scan loop.
  - Recomputed backward MoE pipeline ties dropped, microbatch weight gradients
    summed in FP32 inside the scan (``scan_fuse_fp32_grad_accum``), and
    ``xla_sink_broadcast_of_constant_into_while_loop=false``.
  """
  assert config.model is not None
  for _, experts, _, _ in config.model.traverse(TpuGroupedExperts.Config):
    experts.use_pallas_grouped_mm = True
    experts.use_kernel_native_weight_layout = True
    experts.use_gmm_v2 = True
    experts.use_fused_w13 = True
    experts.gmm_v2_tilings = _DSV3_BF16_GMM_V2_TILINGS
  config.dataloader.balance_attention_window = 256
  is_small_batch = (
      config.training.num_tokens_per_microbatch_per_dp_rank <= 2 * 4096
  )
  tpu = config.tpu_config
  tpu.ep_capacity_factor = 2.0
  tpu.ep_overflow_mode = "chunked"
  # When fuse_tgmm_v2_dw_accum is active (<= 2 sequences/core), bf16_tgmm_2mb_f32
  # accumulates dW13/dW2 across both microbatches in FP32 VMEM and outputs FP32
  # directly; keep ep_chunk_dw_fp32=False so FX matches the bf16 -> cast(f32) chain.
  tpu.ep_chunk_dw_fp32 = not is_small_batch
  tpu.ep_roe_bf16_fused_bwd_gather = True
  tpu.ep_roe_bf16_fused_fwd_gather = True
  tpu.log_required_ep_capacity_factor = False
  config.compile.dual_sc_collectives = DualSparseCoreConfig(
      enabled=True,
      pin_ops=(
          ("ag", "ep_rs", "efsdp_rs", "fsdp_rs")
          if is_small_batch
          else ("ag", "ep_rs", "efsdp_rs")
      ),
      ep_group_size=16,
      # The default sizes plus 512: the dense weights shard over all 512
      # ranks, and their gathers left on SC0 delay the EP token gathers.
      fsdp_group_sizes=(8, 32, 64, 128, 512),
      only_bf16=False,
      # Below 4 MiB, 128-minor-aligned 1-D / [1, N] FSDP BF16 weight gathers
      # >= 1 MiB (e.g. 3.5 MiB router.gate) are reshaped to 2-D on SC1.
      min_bytes=4 * 1024**2,
      # Split deferred 512-way dense FP32 reduce-scatters >= 48 MiB across SC0
      # and SC1: [48 MiB, 128 MiB) (shared.w2 56 MiB, wkv_b 64 MiB, shared.w13
      # 112 MiB) serialize cleanly on SC0 without SC0 x SC1 shared Y-axis ICI
      # contention, while [128 MiB, 1.5 GiB] (wq_b 144 MiB, dWo 448 MiB) pin to
      # SC1 in the early sandwich window; <= 42 MiB wq_a/wkv_a/router.gate stay unpinned.
      fsdp_rs_min_bytes=48 * 1024**2,
      fsdp_rs_sc0_max_bytes=128 * 1024**2 if is_small_batch else 0,
      layout_pin="outer",
  )
  # Gate HBM-adding levers (7-param deferred FP32 grad reduce and 8-region
  # selective remat) to <= 2 sequences/core (gbs1024, ~85.5 GiB/core) so the
  # 4 sequences/core recipe (gbs2048, ~93.2 GiB/core) stays within 96 GiB HBM.
  config.compile.scan_deferred_grad_reduce = (
      (
          "moe.routed_experts.inner_experts.w13_ED2F",
          "moe.routed_experts.inner_experts.w2_EFD",
          "attention.wo.weight",
          "attention.wq_b.weight",
          "attention.wkv_b.weight",
          "moe.shared_experts.w13.weight",
          "moe.shared_experts.w2.weight",
      )
      if is_small_batch
      else (
          "moe.routed_experts.inner_experts.w13_ED2F",
          "moe.routed_experts.inner_experts.w2_EFD",
          "attention.wo.weight",
      )
  )
  config.compile.scan_backward_weight_prefetch = True
  config.compile.scan_forward_weight_prefetch = True
  config.compile.scan_weight_prefetch_include_copy_views = True
  config.compile.scan_weight_prefetch_min_1d_bytes = 1024**2
  config.compile.scan_backward_drop_pipeline_ties = True
  config.compile.scan_backward_drop_pipeline_ties_fence_gather_inputs = True
  config.compile.scan_backward_ep_prefetch = True
  config.compile.fuse_tgmm_v2_dw_accum = is_small_batch
  config.compile.max_async_overlap_allow_kor = is_small_batch
  config.compile.scan_fuse_fp32_grad_accum = True
  config.compile.scan_replicate_1d_params = True
  config.compile.scan_moe_cross_layer = True
  config.compile.save_regions = (
      (
          "attention.inner_attention",
          "attention.wo",
          "attention.qkv_a",
          "feed_forward.w13",
          "moe.shared_experts.w13",
          "moe.routing",
          "moe.roe_routing",
          "layer_output",
      )
      if is_small_batch
      else ("attention.inner_attention", "layer_output")
  )
  config.compile.scan_offload = ("layer_input", "layer_output")
  config.compile.scan_offload_min_bytes = 1
  if isinstance(config.loss, PallasCrossEntropyLoss.Config):
    config.loss.fwd_block_sizes = (2048, 1024, 2048)
  config.env_vars = tpu_flags.merge_flags(
      config.env_vars,
      {
          "TT_MLA_SPLASH_FWD_BLOCK": "512",
          "TT_MLA_SPLASH_BWD_BLOCK": "512",
      },
  )
  config.libtpu_init_flags = tpu_flags.merge_flags(
      config.libtpu_init_flags,
      xla_sink_broadcast_of_constant_into_while_loop=False,
      xla_tpu_enable_sparse_core_reduce_scatter_padding=True,
  )
  return config


def deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_levers_gbs1024() -> (
    TpuGraphTrainer.Config
):
  """``..._bf16_gbs1024`` (2 sequences per rank) with the scan and SC levers."""
  return _with_bf16_levers(deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_gbs1024())


def deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_levers_gbs2048() -> (
    TpuGraphTrainer.Config
):
  """``..._bf16_gbs2048`` (4 sequences per rank) with the scan and SC levers."""
  return _with_bf16_levers(deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_gbs2048())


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
