# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast

from torchtitan.components.checkpointer.dcp import CheckpointManager
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.components.optimizer.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optimizer.optimizer import default_adamw
from torchtitan.components.validate import Validator
from torchtitan.config.configs import (
    ParallelismConfig,
    TrainingConfig,
)
from torchtitan.config.transform import (
    ContextParallelTransform,
    apply_transforms,
)
from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu.components.datasets import (
    c4_test_dataloader,
)
from torchtitan.experiments.tpu.components.grouped_experts import (
    TpuGroupedExperts,
    TpuGroupedExpertsConverter,
)
from torchtitan.experiments.tpu.components.loss import PallasCrossEntropyLoss
from torchtitan.experiments.tpu.components.remat_regions import (
    ATTENTION_INDEXER_MASK,
)
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuRoutedExpertsConverter,
    TpuTokenDispatcherConverter,
)
from torchtitan.experiments.tpu.deepseek_v3 import model_registry, with_indexer
from torchtitan.experiments.tpu.deepseek_v3.mla_attention import (
    TpuMLAAttentionConverter,
)
from torchtitan.experiments.tpu.distributed.cp_attention import (
    KVAllGatherCPScaledDotProductInnerAttention,
    tpu_cp_load_balancer,
)
from torchtitan.experiments.tpu.graph_trainer.config import (
    GraphSplitterConfig,
    TpuGraphTrainerCompileConfig,
)
from torchtitan.experiments.tpu.graph_trainer.deepseek_v3 import (
    model_registry as graph_trainer_model_registry,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
    TpuGraphTrainer,
)
from torchtitan.experiments.tpu.tpu_job_config import (
    LossKernelConfig,
    SplashAttentionKernelConfig,
    TPUConfig,
    TPUTrainerConfig,
)
from torchtitan.models.common.moe import MoE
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
  assert config.model_spec is not None
  for _, moe, _, _ in config.model_spec.model.traverse(MoE.Config):
    moe.load_balance_coeff = None


def deepseek_v3_debugmodel() -> TPUTrainerConfig:
  """DeepSeek-v3 debug model configuration for TPU."""
  return TPUTrainerConfig(
      loss=CrossEntropyLoss.Config(),
      hf_assets_path="./tests/assets/tokenizer",
      metrics=MetricsProcessor.Config(log_freq=1),
      model_spec=model_registry("debugmodel", attn_backend="sdpa"),
      dataloader=c4_test_dataloader(),
      optimizer=default_adamw(lr=8e-4, implementation="foreach"),
      lr_scheduler=LRSchedulersContainer.Config(
          warmup_steps=2,
          decay_ratio=0.8,
          decay_type="linear",
          min_lr_factor=0.0,
      ),
      training=TrainingConfig(
          num_tokens_per_microbatch_per_dp_rank=8 * 2048,
          max_context_length=2048,
          steps=10,
      ),
      parallelism=ParallelismConfig(
          expert_parallel_degree=1,
      ),
      checkpoint=CheckpointManager.Config(
          interval=10,
          last_save_model_only=False,
      ),
      activation_checkpoint=SelectiveAC.Config(),
  )


def graph_trainer_deepseek_v3_debugmodel() -> TpuGraphTrainer.Config:
  """DeepSeek-v3 debug model using TPU GraphTrainer."""
  config = TpuGraphTrainer.Config.from_tpu_trainer_config(
      deepseek_v3_debugmodel(), graph_trainer_model_registry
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
  assert config.model_spec is not None
  config.model_spec = model_registry(
      config.model_spec.flavor,
      seq_len=config.training.max_context_length,
      attn_backend="sdpa",
      converters=_tpu_moe_converters(),
  )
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
      deepseek_v3_debugmodel_tokamax(), graph_trainer_model_registry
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
  graph path (the bias update has not been tested there). The stock
  tpu-recipes deepseek3-671b TPU7x recipes also turn groups off, so step times
  from before groups were on here compare with those, not with these recipes.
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
  import dataclasses  # pylint: disable=g-import-not-at-top
  from torchtitan.models.common.rope import ComplexRoPE  # pylint: disable=g-import-not-at-top

  base = TPUTrainerConfig(
      loss=CrossEntropyLoss.Config(),
      hf_assets_path="./tests/assets/tokenizer",
      metrics=MetricsProcessor.Config(log_freq=1),
      model_spec=model_registry("671B", seq_len=min(seq_len, 4096)),
      dataloader=c4_test_dataloader(),
      optimizer=default_adamw(lr=2.2e-4, implementation="fused"),
      # Upstream 671B schedule (models/deepseek_v3/config_registry.py:271).
      # A 2-step warmup from random init spikes the loss and collapses routing
      # onto 8 experts per layer.
      lr_scheduler=LRSchedulersContainer.Config(
          warmup_steps=2000,
          # Upstream's training.steps (config_registry.py:279). Short runs keep
          # the same warmup ramp instead of shrinking it to training.steps
          # (components/optimizer/lr_scheduler.py:107-112).
          total_steps=10000,
          decay_ratio=0.8,
          decay_type="cosine",
          min_lr_factor=0.1,
      ),
      training=TrainingConfig(
          max_context_length=min(seq_len, 4096),
          num_tokens_per_microbatch_per_dp_rank=seqs_per_rank * seq_len,
          steps=20,
      ),
      checkpoint=CheckpointManager.Config(enable=False),
      profiler=Profiler.Config(enable_profiling=False),
      validator=Validator.Config(enable=False),
      tpu_config=TPUConfig(),
      loss_kernel=LossKernelConfig(use_loss_kernel=False),
  )
  _with_tpu_kernels(base)
  base.training.max_context_length = seq_len
  if seq_len > base.model_spec.max_context_length:
    base.model_spec = dataclasses.replace(
        base.model_spec, max_context_length=seq_len
    )
  for _, rope, _, _ in base.model_spec.model.traverse(ComplexRoPE.Config):
    rope.max_context_length = max(rope.max_context_length, seq_len)
  _enable_pallas_cross_entropy(base)
  base.parallelism = ParallelismConfig(
      use_simple_fsdp=True,
      enable_tpu_topo_mesh=True,
      data_parallel_shard_degree=-1,
      expert_parallel_degree=1,
      fsdp_reshard_after_forward="always",
  )
  model_config = cast(DeepSeekV3Model.Config, base.model_spec.model)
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
      base, graph_trainer_model_registry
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
  model_config = cast(DeepSeekV3Model.Config, config.model_spec.model)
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


def _use_mla_splash_kernel(config: TPUTrainerConfig) -> None:
  """Run MLA attention on the packed-q MLA Splash kernel (TpuMLAAttention).

  The kernel reads ``wq_b`` / ``wkv_b`` outputs as they are and ropes q_pe
  in VMEM, so the q/k concat, k_pe broadcast and [B, H, S, D] transposes the
  Tokamax path needs are gone. Same parameters and state dict.
  """
  assert config.model_spec is not None
  config.model_spec.model = TpuMLAAttentionConverter(
      TpuMLAAttentionConverter.Config()
  ).convert(config.model_spec.model)


def deepseek_v3_671b_proxy_scan_mla() -> TpuGraphTrainer.Config:
  """``deepseek_v3_671b_proxy_scan`` (TPU v6e-8) with the MLA Splash kernel."""
  config = deepseek_v3_671b_proxy_scan()
  _use_mla_splash_kernel(config)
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
      cast(DeepSeekV3Model.Config, config.model_spec.model),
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


def _add_v32_pallas_short_ctx(
    config: TpuGraphTrainer.Config,
    *,
    seq_len: int = 4096,
    enable_kl: bool = True,
    use_pallas_kl_bwd: bool = True,
    use_pallas_mask_bits_indexer: bool = False,
) -> None:
  """Configures DeepSeek-V3.2 short-context (4K/8K) with 2D Pallas KL."""
  from torchtitan.experiments.tpu.deepseek_v3.indexer import IndexerLoss  # pylint: disable=g-import-not-at-top
  from torchtitan.models.common.rope import ComplexRoPE, CosSinRoPE  # pylint: disable=g-import-not-at-top

  model_config = cast(DeepSeekV3Model.Config, config.model_spec.model)
  config.training.max_context_length = seq_len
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
  )
  for _, rope, _, _ in model_config.traverse(CosSinRoPE.Config):
    rope.max_context_length = max(rope.max_context_length, seq_len)
  config.compile.memory_policy = "tpu_selective_and_offload"
  config.compile.save_regions = (ATTENTION_INDEXER_MASK,)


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


def _enable_v32_absorbed_cp(
    config: TpuGraphTrainer.Config,
    *,
    cp_degree: int,
    enable_kl: bool = True,
    index_share_block_size: int = 1,
) -> TpuGraphTrainer.Config:
  """Configures DeepSeek-V3.2 Absorbed SparseMLA + head-tail CP (full_and_offload)."""
  from torchtitan.experiments.tpu.deepseek_v3.indexer import IndexerLoss  # pylint: disable=g-import-not-at-top
  from torchtitan.models.common.rope import CosSinRoPE  # pylint: disable=g-import-not-at-top

  model_config = cast(DeepSeekV3Model.Config, config.model_spec.model)
  seq_len = config.training.max_context_length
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
  )
  for _, rope, _, _ in model_config.traverse(CosSinRoPE.Config):
    rope.max_context_length = max(rope.max_context_length, seq_len)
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
  return apply_transforms(
      config,
      [
          ContextParallelTransform(
              inner_attention=KVAllGatherCPScaledDotProductInnerAttention
          )
      ],
  )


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
