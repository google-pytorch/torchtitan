"""TPU configuration registry for Qwen3.5 (Dense and MoE) models."""

from typing import Literal, TypeVar

from torchtitan.components.checkpointer.dcp import CheckpointManager
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.components.optimizer.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optimizer.optimizer import default_adamw
from torchtitan.components.validate import Validator
from torchtitan.config.configs import (
    CommConfig,
    CompileConfig,
    ParallelismConfig,
    TrainingConfig,
)
from torchtitan.config.transform import ContextParallelTransform, apply_transforms
from torchtitan.distributed.activation_checkpoint import FullAC, SelectiveAC
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu.components.datasets import (
    TPUGrainDataLoader,
    c4_test_dataloader,
)
from torchtitan.experiments.tpu.distributed.cp_attention import (
    tpu_cp_inner_attention,
    tpu_cp_load_balancer,
)
from torchtitan.experiments.tpu.graph_trainer.config import (
    DualSparseCoreConfig,
    GraphSplitterConfig,
    TpuGraphTrainerCompileConfig,
    TpuGraphTrainerMemoryPolicy,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
    TpuGraphTrainer,
)
from torchtitan.experiments.tpu.components import expert_parallel
from torchtitan.experiments.tpu.components.grouped_experts import (
    TpuGroupedExperts,
    TpuGroupedExpertsConverter,
)
from torchtitan.experiments.tpu.components.loss import PallasCrossEntropyLoss
from torchtitan.experiments.tpu.components.router import (
    TpuRouterConverter,
    TpuTokenChoiceTopKRouter,
)
from torchtitan.experiments.tpu.qwen3_5 import model_registry
from torchtitan.experiments.tpu.qwen3_5.cp_gated_delta import GatedDeltaNetCPStrategy, GatedDeltaNetContextParallelTransform, ReduceDtype
from torchtitan.experiments.tpu.qwen3_5.gated_delta import TpuGatedDeltaNet
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuTokenDispatcherConverter,
)
from torchtitan.experiments.tpu.tpu_job_config import (
    SplashAttentionKernelConfig,
    TPUConfig,
    TPUTrainerConfig,
    TpuTrainerCompileConfig,
)
from torchtitan.models.common.attention import BaseAttention
from torchtitan.models.common.moe import TokenChoiceTopKRouter

_DISCARDED_TOKEN_COUNTER_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.discarded_token_counter"
    ".tpu_discarded_token_counter"
)

_TPU_MOE_CONVERTERS = [
    TpuTokenDispatcherConverter.Config(),
    TpuGroupedExpertsConverter.Config(),
    TpuRouterConverter.Config(),
]

FUSED_LOSS_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.fused_loss.fused_loss_lm_head"
)
# Applied via override resolution so recipes can pass `min_log_decay` /
# `max_num_segments` kwargs (`tokamax_gated_delta` imports KDA lazily).
TOKAMAX_GATED_DELTA_OVERRIDE = (
    "torchtitan.experiments.tpu.qwen3_5.tokamax_gated_delta."
    "tokamax_gated_delta_kernel"
)


def _enable_pallas_cross_entropy(
    cfg: TPUTrainerConfig,
    *,
    b_block_size: int = 1024,
    h_block_size: int = 512,
    v_block_size: int = 2048,
) -> None:
  """Selects the Pallas fused linear cross-entropy loss and LM-head wrapper."""
  cfg.loss = PallasCrossEntropyLoss.Config(
      b_block_size=b_block_size,
      h_block_size=h_block_size,
      v_block_size=v_block_size,
  )
  if FUSED_LOSS_OVERRIDE not in cfg.override.imports:
    cfg.override.imports.append(FUSED_LOSS_OVERRIDE)


def _use_tpu_moe_kernels(cfg: TPUTrainerConfig, *, tile_m: int = 256) -> None:
  """Selects the Qwen3-30B-A3B TPU recipe's MoE kernels.

  Pallas paired grouped matmuls with kernel-native expert weights, and dScore
  in one fused FP32 reduction instead of saving an FP32 copy of every expert
  output. These are per-model-config settings, so a recipe that replaces
  `model_spec` must apply them again.

  Args:
    cfg: The recipe to update in place.
    tile_m: Forward and dWeight row tile size for the Pallas grouped matmuls.
  """
  assert cfg.model_spec is not None
  experts = list(cfg.model_spec.model.traverse(TpuGroupedExperts.Config))
  dispatchers = list(
      cfg.model_spec.model.traverse(TpuAllToAllTokenDispatcher.Config)
  )
  if not experts or not dispatchers:
    raise ValueError(
        "The TPU MoE kernels need TpuGroupedExperts and a TPU token "
        "dispatcher (_TPU_MOE_CONVERTERS)"
    )
  for _, experts_config, _, _ in experts:
    experts_config.use_pallas_grouped_mm = True
    experts_config.use_pallas_paired_grouped_mm = True
    experts_config.pallas_grouped_mm_tile_m = tile_m
    experts_config.pallas_grouped_mm_tgmm_tiling = (tile_m, 0, 0)
    experts_config.use_kernel_native_weight_layout = True
  for _, dispatcher, _, _ in dispatchers:
    dispatcher.fuse_route_score_backward = True


def _no_gated_delta_document_resets(cfg: TPUTrainerConfig) -> None:
  """Runs every GatedDeltaNet over whole rows, without packed-document resets.

  Pretraining on packed text does not need the causal convolution and the
  recurrence to restart at each document (upstream does not without
  `cu_seqlens`), and the Tokamax kernels' restarts lay every document out
  from a 64-token chunk boundary. Full attention still masks documents.

  Args:
    cfg: The recipe to update in place.
  """
  assert cfg.model_spec is not None
  delta_nets = list(cfg.model_spec.model.traverse(TpuGatedDeltaNet.Config))
  if not delta_nets:
    raise ValueError("Expected TpuGatedDeltaNet layers in cfg.model_spec.model")
  for _, delta_net, _, _ in delta_nets:
    delta_net.reset_at_documents = False


def _use_tokamax_gated_delta(
    cfg: TPUTrainerConfig, **override_kwargs: float | int | None
) -> None:
  """Runs every GatedDeltaNet with Tokamax's Mosaic TPU KDA kernels."""
  has_existing = any(
      (entry if isinstance(entry, str) else entry[0])
      == TOKAMAX_GATED_DELTA_OVERRIDE
      for entry in cfg.override.imports
  )
  if has_existing and not override_kwargs:
    return
  cfg.override.imports = [
      entry
      for entry in cfg.override.imports
      if (entry if isinstance(entry, str) else entry[0])
      != TOKAMAX_GATED_DELTA_OVERRIDE
  ]
  cfg.override.imports.append(
      (TOKAMAX_GATED_DELTA_OVERRIDE, override_kwargs)
      if override_kwargs
      else TOKAMAX_GATED_DELTA_OVERRIDE
  )


def _use_graph_split(
    base_cfg: TPUTrainerConfig,
    *,
    layers_per_executable: int,
    memory_policy: TpuGraphTrainerMemoryPolicy = "full",
    save_regions: tuple[str, ...] = (),
) -> TpuGraphTrainer.Config:
  """Converts `base_cfg` to per-layer executables on `TpuGraphTrainer`.

  As one unrolled step graph, the 40-layer model neither compiles within an
  hour on 8 host CPUs nor fits in HBM on one tpu7x-2x2x1 host: XLA keeps most
  layers' unsharded expert gradients (3 x 512 MiB bf16 weights, 3 x 1 GiB fp32
  gradients per layer) alive until late in the step. Per-layer forward and
  backward executables bound both: each backward child reduce-scatters its own
  layers' gradients, and repeated layers hit the compilation cache. As in the
  Qwen3-235B recipes, `fsdp_pipeline` issues each child's all-gather one child
  early and its reduce-scatter one child late, and AdamW runs outside the step
  graph as torch_tpu's fused AdamW (graph splitting does not support
  `optimizer_compile='in_graph'`).

  Args:
    base_cfg: The base TPU recipe to convert.
    layers_per_executable: Transformer layers per forward and backward child. On
      the 40-layer model, 2 layers per executable cut the 84 children to 44; in
      the A/B that chose it (32K tokens per rank, one tpu7x-2x2x1 host) that had
      24% shorter step time (+31% throughput) than 1.
    memory_policy: GraphTrainer activation checkpointing policy (`"full"` or
      `"tpu_selective"`).
    save_regions: Region names kept alive across forward/backward executables
      when `memory_policy == "tpu_selective"`.

  Returns:
    A `TpuGraphTrainer.Config` configured for ZeRO-3 graph splitting.
  """
  # Imported lazily because `qwen3_5.__init__` re-exports `config_registry`
  # while `graph_trainer.qwen3_5` imports `qwen3_5`.
  # pylint: disable=g-import-not-at-top
  from torchtitan.experiments.tpu.graph_trainer.qwen3_5 import (
      model_registry as graph_trainer_model_registry,
  )
  # pylint: enable=g-import-not-at-top

  cfg = TpuGraphTrainer.Config.from_tpu_trainer_config(
      base_cfg, graph_trainer_model_registry
  )
  cfg.parallelism.fsdp_reshard_after_forward = "always"
  cfg.compile = TpuGraphTrainerCompileConfig(
      enable=True,
      components=["model"],
      mode="aot_fx_trace",
      memory_policy=memory_policy,
      save_regions=save_regions,
      optimizer_compile="eager",
      compile_grad_norm=True,
      enable_remat_barriers=False,
      fsdp_barrier_policy="none",
      graph_split=GraphSplitterConfig(
          enabled=True,
          forward_layers_per_executable=layers_per_executable,
          forward_isolate_prefix=True,
          backward_partition_mode="fsdp_pipeline",
          backward_layers_per_executable=layers_per_executable,
      ),
  )
  # torch_tpu's fused AdamW updates every parameter in one program, computing
  # in FP32 and storing in each parameter buffer's dtype.
  cfg.optimizer.implementation = "fused"
  return cfg


def qwen35_debugmodel() -> TPUTrainerConfig:
  """Debug config for hybrid Qwen3.5 (dense) on TPU."""
  return TPUTrainerConfig(
      loss=CrossEntropyLoss.Config(),
      hf_assets_path="./tests/assets/tokenizer",
      metrics=MetricsProcessor.Config(log_freq=1),
      model_spec=model_registry("debugmodel", seq_len=256),
      optimizer=default_adamw(lr=8e-4, implementation="foreach"),
      lr_scheduler=LRSchedulersContainer.Config(
          warmup_steps=2,
          decay_ratio=0.8,
          decay_type="linear",
          min_lr_factor=0.0,
      ),
      training=TrainingConfig(
          num_tokens_per_microbatch_per_dp_rank=8 * 256,
          max_context_length=256,
          steps=10,
      ),
      dataloader=c4_test_dataloader(),
      parallelism=ParallelismConfig(
          use_simple_fsdp=True,
      ),
      checkpoint=CheckpointManager.Config(
          interval=10,
          last_save_model_only=False,
      ),
      activation_checkpoint=SelectiveAC.Config(preserve_rng_state=False),
      compile=CompileConfig(enable=False, backend="tpu"),
      validator=Validator.Config(enable=False),
      tpu_config=TPUConfig(enable_amp=False),
  )


def qwen35_moe_debugmodel() -> TPUTrainerConfig:
  """Debug config for 4-layer hybrid Qwen3.5 MoE on TPU."""
  cfg = qwen35_debugmodel()
  cfg.model_spec = model_registry(
      "debugmodel_moe", seq_len=256, converters=_TPU_MOE_CONVERTERS
  )
  return cfg


def qwen35_moe_debugmodel_fused_ce() -> TPUTrainerConfig:
  """Debug config for 4-layer hybrid Qwen3.5 MoE with Pallas fused CE loss."""
  cfg = qwen35_moe_debugmodel()
  cfg.training.max_context_length = 256
  cfg.training.num_tokens_per_microbatch_per_dp_rank = 1024
  _enable_pallas_cross_entropy(
      cfg, b_block_size=1024, h_block_size=128, v_block_size=512
  )
  return cfg


def qwen35_moe_debugmodel_pallas_gmm() -> TPUTrainerConfig:
  """`qwen35_moe_debugmodel` with unpaired Pallas grouped matmuls.

  Canonical weight layout and 256-row tiles, and nothing else from
  `_use_tpu_moe_kernels`. EP tests that apply routing weights before W2
  (`--tpu_config.ep_scale_before_down_proj`) use it, since only the Pallas
  grouped matmuls take per-row scales.
  """
  cfg = qwen35_moe_debugmodel()
  assert cfg.model_spec is not None
  for _, experts, _, _ in cfg.model_spec.model.traverse(
      TpuGroupedExperts.Config
  ):
    experts.use_pallas_grouped_mm = True
    experts.pallas_grouped_mm_tile_m = 256
    experts.pallas_grouped_mm_tgmm_tiling = (256, 0, 0)
  return cfg


def qwen35_moe_debugmodel_fp8_experts() -> TPUTrainerConfig:
  """`qwen35_moe_debugmodel_pallas_gmm` with every expert GEMM in FP8.

  The tokamax FP8 GMM/TGMM (`use_fp8_grouped_mm`) on 256-row tiles with full
  K and N, which fit the debug model's D = F = 256. For the EP parity tests of
  the FP8 experts, including routing weights before W2.
  """
  cfg = qwen35_moe_debugmodel_pallas_gmm()
  assert cfg.model_spec is not None
  tiles = ((256, 0, 0), (256, 0, 0), (256, 0, 0))
  for _, experts, _, _ in cfg.model_spec.model.traverse(
      TpuGroupedExperts.Config
  ):
    experts.use_fp8_grouped_mm = True
    experts.fp8_w13_tilings = tiles
    experts.fp8_w2_tilings = tiles
  return cfg


def qwen35_moe_debugmodel_tpu_moe_kernels() -> TPUTrainerConfig:
  """Debug config for 4-layer hybrid Qwen3.5 MoE with the TPU MoE kernels.

  The routed experts of `qwen35_moe_35b` (`_use_tpu_moe_kernels`): Pallas
  paired grouped matmuls on kernel-native expert weights, and the fused
  route-score backward.
  """
  cfg = qwen35_moe_debugmodel()
  _use_tpu_moe_kernels(cfg)
  return cfg


def qwen35_moe_debugmodel_pallas_experts() -> TPUTrainerConfig:
  """Debug Qwen3.5 MoE with paired Pallas grouped matmuls on standard weights.

  `qwen35_moe_debugmodel_pallas_gmm` with Pallas paired W1+W3 (and unpaired
  W2) grouped matmuls, with the expert weights in the standard `(E, out, in)`
  layout, so a CPU reference that runs `torch._grouped_mm` on the same
  parameters can check loss, gradients and parameters
  (`test_ep_parity_distributed`).
  """
  cfg = qwen35_moe_debugmodel_pallas_gmm()
  assert cfg.model_spec is not None
  for _, experts, _, _ in cfg.model_spec.model.traverse(
      TpuGroupedExperts.Config
  ):
    experts.use_pallas_paired_grouped_mm = True
  return cfg


def graph_trainer_qwen35_moe_debugmodel() -> TpuGraphTrainer.Config:
  """`qwen35_moe_debugmodel` on TpuGraphTrainer, split as the 35B recipes are.

  `_use_graph_split` with one layer per forward and backward executable and
  `tpu_selective` rematerialization saving the MoE routing (the 35B benchmark
  also saves the Splash attention output, which the debug model's SDPA does
  not produce). Runs on any TPU: no Tokamax GatedDeltaNet.
  """
  return _use_graph_split(
      qwen35_moe_debugmodel(),
      layers_per_executable=1,
      memory_policy="tpu_selective",
      save_regions=("moe.routing",),
  )


def graph_trainer_qwen35_moe_debugmodel_tpu_moe_kernels() -> (
    TpuGraphTrainer.Config
):
  """`graph_trainer_qwen35_moe_debugmodel` with the 35B/397B TPU MoE kernels.

  Paired Pallas grouped matmuls on kernel-native expert weights and the fused
  route-score backward (`_use_tpu_moe_kernels`), as the split benchmark
  recipes run them, for GraphTrainer EP-vs-EP=1 tests.
  """
  cfg = graph_trainer_qwen35_moe_debugmodel()
  _use_tpu_moe_kernels(cfg)
  return cfg


def qwen35_moe_35b(flavor: str = "35B-A3B") -> TPUTrainerConfig:
  """Qwen3.5-35B-A3B (40 hybrid layers, 256 experts) on the regular trainer.

  As in the Qwen3 TPU recipes, FP32 parameters, gradients and AdamW state
  (16 bytes per parameter) with bf16 compute and FP32 gradient reduction.
  That is 65 GiB per rank on one tpu7x-2x2x1 host (4 chips, 8 ranks), which
  then runs out of HBM in the second step: use two or more hosts, or
  `--training.dtype=bfloat16` (8 bytes per parameter) on one. SimpleFSDP
  resharding after forward (ZeRO-3), full activation checkpointing, Pallas
  paired grouped matmuls for the experts, Splash attention, Pallas fused
  linear cross-entropy, and torch_tpu's DEFER_AND_FUSE eager mode with a
  compiled gradient norm. 32K tokens per rank (16 sequences of 2048).

  Args:
    flavor: Model flavor. The 397B-A17B recipe reuses this one with
      `"397B-A17B"` and then overrides the batch, dtypes and parallelism.
  """
  cfg = TPUTrainerConfig(
      loss=CrossEntropyLoss.Config(),
      hf_assets_path=f"./assets/hf/Qwen3.5-{flavor}",
      # Logging syncs the host on the loss; every 5 steps lets the host
      # dispatch the next step while the current one runs.
      metrics=MetricsProcessor.Config(log_freq=5),
      model_spec=model_registry(flavor, converters=_TPU_MOE_CONVERTERS),
      optimizer=default_adamw(lr=3e-4, implementation="foreach"),
      # A 2-step warmup to the peak LR diverged the randomly initialized
      # 40-layer model (loss 12.77 -> 6.45 -> 8.48 -> NaN at step 4 on
      # tpu7x-2x2x1). Match the upstream Qwen3-30B-A3B schedule (LR 3e-4, 200
      # warmup steps); short benchmark runs clamp the warmup to
      # `training.steps`, as the Qwen3 TPU benchmark recipes do.
      lr_scheduler=LRSchedulersContainer.Config(
          warmup_steps=200,
          decay_ratio=0.8,
          decay_type="cosine",
          min_lr_factor=0.1,
      ),
      training=TrainingConfig(
          num_tokens_per_microbatch_per_dp_rank=16 * 2048,
          max_context_length=2048,
          steps=10,
          mixed_precision_reduce="float32",
      ),
      dataloader=TPUGrainDataLoader.Config(dataset="c4"),
      parallelism=ParallelismConfig(
          expert_parallel_degree=1,
          fsdp_reshard_after_forward="always",
          use_simple_fsdp=True,
      ),
      comm=CommConfig(train_timeout_seconds=600),
      activation_checkpoint=FullAC.Config(preserve_rng_state=False),
      compile=TpuTrainerCompileConfig(
          enable=False, backend="tpu", compile_grad_norm=True
      ),
      validator=Validator.Config(enable=False),
      # Full attention in Qwen3.5 35B-A3B has head_dim=256 (2x Qwen3's 128):
      # Splash's backward overflows the default 32 MiB of scoped VMEM with
      # 2048 blocks, so use 1024.
      splash_attention_kernel=SplashAttentionKernelConfig(
          use_splash_attention_kernel=True,
          sa_block_q=1024,
          sa_block_kv=1024,
          sa_block_dkv=1024,
          sa_block_kv_compute=512,
          sa_block_q_dkv=1024,
          sa_block_kv_dkv=1024,
          sa_block_kv_dkv_compute=512,
          sa_block_q_dq=1024,
          sa_block_kv_dq=1024,
      ),
      # The largest scoped VMEM limit TPU7x accepts (65536 is rejected); the
      # default is 32 MiB.
      libtpu_init_flags=tpu_flags.merge_flags(
          {"xla_tpu_scoped_vmem_limit_kib": 65472}
      ),
      tpu_config=TPUConfig(
          enable_amp=False,
          eager_mode="DEFER_AND_FUSE",
      ),
  )
  _use_tpu_moe_kernels(cfg)
  _enable_pallas_cross_entropy(cfg)
  return cfg


def qwen35_moe_35b_split_tokamax_benchmark(
    flavor: str = "35B-A3B",
) -> TpuGraphTrainer.Config:
  """Qwen3.5-35B-A3B benchmark: ZeRO-3, graph split, Tokamax GatedDeltaNet.

  Runs on any TPU7x slice from tpu7x-2x2x2 (2 hosts, 8 chips, 16 ranks) up to
  256 FSDP ranks (256 routed experts sharded on dim 0; pass
  `--training.dtype=bfloat16` to fit one tpu7x-2x2x1 host): FP32 master
  weights, gradients and AdamW state with bf16 compute, ZeRO-3 with selective
  rematerialization, GraphTrainer with 2 layers per forward and backward
  executable, Tokamax's Mosaic KDA kernels for the 30 GatedDeltaNet layers
  (without packed-document resets), Pallas paired grouped matmuls for the
  experts, Splash attention, and the Pallas fused linear cross-entropy. 32K
  tokens per rank (16 sequences of 2048).

  Args:
    flavor: Model flavor. The 397B-A17B EP recipe reuses this one with
      `"397B-A17B"` (60 layers, 512 experts) and then overrides the batch,
      dtypes and parallelism.
  """
  base_cfg = qwen35_moe_35b(flavor)
  base_cfg.dataloader = c4_test_dataloader()
  base_cfg.hf_assets_path = "./tests/assets/tokenizer"
  base_cfg.parallelism = ParallelismConfig(
      data_parallel_replicate_degree=1,
      data_parallel_shard_degree=-1,
      tensor_parallel_degree=1,
      pipeline_parallel_degree=1,
      context_parallel_degree=1,
      expert_parallel_degree=1,
      use_simple_fsdp=True,
      enable_tpu_topo_mesh=True,
  )
  # Match the Qwen3 GraphTrainer recipes: disable HLO sharding v3 (Shardy) on
  # partitioned child executables.
  base_cfg.xla_flags = tpu_flags.merge_flags(
      xla_enable_hlo_sharding_v3=False,
  )
  base_cfg.tpu_config = TPUConfig(
      enable_amp=False,
      enable_mfu_benchmark=False,
  )
  _use_tokamax_gated_delta(base_cfg)
  _no_gated_delta_document_resets(base_cfg)
  # One hidden block (H=2048) keeps every x tile resident in the fused LCE
  # backward; v=640 divides the 248320 vocabulary (388 blocks). Needs bf16
  # activations: on TPU7x the backward fits the kernel's VMEM limit (90% of 64
  # MiB) only single-buffered (~51.9 MiB; fp32 hidden states would need ~69.9
  # MiB), which `linear_softmax_cross_entropy_loss` selects. On one TPU7x
  # core at 64K tokens (measured with 8 x 8192 tokens/rank): 564 vs 633 ms
  # forward + backward with (1024, 512, 2048).
  _enable_pallas_cross_entropy(
      base_cfg, b_block_size=1024, h_block_size=2048, v_block_size=640
  )
  # Save each layer's MoE router top-k / sort permutation and the 10 full
  # attention layers' Splash output + LSE (~5.98 GiB logical at 64K tokens/rank)
  # so backward skips re-running router top-k/argsort and Splash forward.
  cfg = _use_graph_split(
      base_cfg,
      layers_per_executable=2,
      memory_policy="tpu_selective",
      save_regions=("moe.routing", "attention.inner_attention"),
  )
  # 512-row expert tiles, measured at EP=1 with 64K tokens per rank (8 x 8192,
  # ~2K routed rows per expert on average): the routed-expert MLP's forward +
  # backward takes 22.9 vs 26.8 ms per layer on one TPU7x core with the
  # Qwen3-30B tiles (256). The 32K-token default and the EP recipes inherit
  # this tile.
  _use_tpu_moe_kernels(cfg, tile_m=512)
  # Throughput DVFS operating point (p_state=7) and SparseCore collective
  # offload (async AG, dual-SC RS, latency-hiding scheduler), merged onto
  # qwen35_moe_35b's 65472 KiB scoped VMEM limit.
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags,
      tpu_flags.TPU7X_THROUGHPUT_P_STATE,
      tpu_flags.SPARSECORE_LATENCY_HIDING_SCHEDULER,
      tpu_flags.SPARSECORE_ASYNC_ALL_GATHER,
      tpu_flags.DUAL_SPARSECORE_REDUCE_SCATTER,
  )
  return cfg


def qwen35_moe_35b_split_tokamax_ep_benchmark() -> TpuGraphTrainer.Config:
  """`qwen35_moe_35b_split_tokamax_benchmark` with expert parallelism (EP = 4).

  `tune_expert_parallel` at EP = 4: Ring-of-Experts (EP <= top_k = 8) in 4
  token chunks per MoE layer. Runs on tpu7x-2x2x2 (16 ranks) and larger
  slices. Pass `--parallelism.expert_parallel_degree` together with
  `--tpu_config.ep_token_chunks` for another EP degree.
  """
  cfg = qwen35_moe_35b_split_tokamax_benchmark()
  expert_parallel.enable_expert_parallel(cfg, ep_degree=4)
  expert_parallel.tune_expert_parallel(cfg)
  # Keep the 35B EP = 4 benchmark baseline on 2D tokens until 3D is measured
  # here (auto would select 3D at BF16 D = 2048).
  cfg.tpu_config.ep_roe_3d_tokens = False
  return cfg


def qwen35_moe_397b_split_tokamax_ep_benchmark() -> TpuGraphTrainer.Config:
  """Qwen3.5-397B-A17B 8K-context benchmark with expert parallelism (EP = 8).

  `qwen35_moe_35b_split_tokamax_benchmark` for the 60-layer, 512-expert,
  top-10 397B-A17B model on tpu7x-2x4x4 (32 chips, 64 ranks) and larger
  slices, with EP = 8 (`tune_expert_parallel`, Ring-of-Experts):

  - BF16 parameters, gradients and AdamW state (8 bytes per parameter, about
    46 GiB per rank on 64 ranks, where FP32 would need about 92 GiB) and a
    BF16 gradient reduce-scatter.
  - 24,576 tokens per rank (3 sequences of 8192), in 12 token chunks of 2,048
    per MoE layer.
  - The default fused cross-entropy tiles (the 35B recipe's assume one
    H = 2048 hidden block) and K-tiled expert dWeight matmuls that fit VMEM at
    D = 4096, F = 1024.
  - The Ring-of-Experts all-gather and reduce-scatter on the 3D token layout
    (`ep_roe_3d_tokens`), so XLA relayouts each rank's tokens rather than the
    all-gathered buffer. Pinned explicitly; it matches the dispatcher's
    automatic choice at BF16 D = 4096 (D // 128 = 32, a multiple of 16).

  `--parallelism.expert_parallel_degree=16 --tpu_config.ep_token_chunks=16`
  switches to the ragged all-to-all (EP > top_k), and
  `--parallelism.expert_parallel_degree=1` runs the same split and
  rematerialization without EP.
  """
  cfg = qwen35_moe_35b_split_tokamax_benchmark("397B-A17B")
  cfg.training.dtype = "bfloat16"
  cfg.training.mixed_precision_param = "bfloat16"
  cfg.training.mixed_precision_reduce = "bfloat16"
  cfg.training.max_context_length = 8192
  cfg.training.num_tokens_per_microbatch_per_dp_rank = 3 * 8192
  _enable_pallas_cross_entropy(cfg)
  for _, experts, _, _ in cfg.model_spec.model.traverse(
      TpuGroupedExperts.Config
  ):
    # Untiled, the paired W1 + W3 dWeight needs two FP32 (K, N) accumulators
    # plus double-buffered BF16 slabs, 86 MiB of VMEM at D = 4096, F = 1024:
    # tile K at 1024. W2's K (F = 1024) needs no tiling; tile D at 2048 when W2
    # is transposed.
    tile_m = experts.pallas_grouped_mm_tile_m
    experts.pallas_grouped_mm_tgmm_tiling = (tile_m, 1024, 0)
    experts.pallas_grouped_mm_w2_tgmm_tiling = (tile_m, 0, 0)
    experts.pallas_grouped_mm_w2_transposed_tgmm_tiling = (tile_m, 0, 2048)
  expert_parallel.enable_expert_parallel(cfg, ep_degree=8)
  expert_parallel.tune_expert_parallel(cfg, num_token_chunks=12)
  # Only Ring-of-Experts reads it: the ragged all-to-all (EP = 16) ignores it.
  # Same as the automatic default at BF16 D = 4096; pinned so the recipe does
  # not depend on it.
  cfg.tpu_config.ep_roe_3d_tokens = True
  return cfg


# A TPUTrainerConfig or a subclass (e.g. TpuGraphTrainer.Config).
_TPUConfigT = TypeVar("_TPUConfigT", bound=TPUTrainerConfig)


def _qwen35_cp(
    config: _TPUConfigT,
    *,
    strategy: Literal["ulysses", "all_gather"],
    cp_degree: int,
    gated_delta_cp_strategy: GatedDeltaNetCPStrategy = "all_to_all",
    gated_delta_cp_reduce_dtype: ReduceDtype = "float32",
) -> _TPUConfigT:
  """Enables TPU context parallelism for hybrid Qwen3.5.

  As ``qwen3/config_registry.py::_qwen3_cp``, sets the CP degree and the load
  balancer of ``strategy`` and applies core ``ContextParallelTransform`` with
  the TPU CP inner attention to the full-attention layers. Also applies
  ``GatedDeltaNetContextParallelTransform``, which runs the GatedDeltaNet
  layers head-parallel over the same token layout (``cp_gated_delta``):
  ``n_key_heads`` and ``n_value_heads`` must be divisible by ``cp_degree``.

  Args:
    config: The recipe to enable CP on.
    strategy: The full-attention CP strategy, ``"all_gather"`` (load-balanced KV
      all-gather) or ``"ulysses"``.
    cp_degree: The context-parallel degree.
    gated_delta_cp_strategy: ``GatedDeltaNetContextParallelTransform``'s
      ``cp_strategy``.
    gated_delta_cp_reduce_dtype: Its ``cp_reduce_dtype``.

  Returns:
    A validated copy of ``config`` with CP enabled.
  """
  assert config.model_spec is not None
  load_balancer = tpu_cp_load_balancer(strategy)
  config.parallelism.context_parallel_degree = cp_degree
  config.parallelism.context_parallel_load_balancer = load_balancer
  inner_attention = config.model_spec.model.first_full_attention_backend
  assert inner_attention is not None
  return apply_transforms(
      config,
      [
          ContextParallelTransform(
              inner_attention=tpu_cp_inner_attention(
                  inner_attention._owner, strategy
              )
          ),
          GatedDeltaNetContextParallelTransform(
              load_balancer=load_balancer,
              cp_strategy=gated_delta_cp_strategy,
              cp_reduce_dtype=gated_delta_cp_reduce_dtype,
          ),
      ],
  )


def _allow_reference_attention(cfg: TPUTrainerConfig) -> None:
  """Lets KV all-gather CP run its plain-PyTorch attention (no Splash)."""
  assert cfg.model_spec is not None
  for _, attn, _, _ in cfg.model_spec.model.traverse(BaseAttention.Config):
    attn.inner_attention.allow_reference_attention = True


def qwen35_debugmodel_allgather_cp2() -> TPUTrainerConfig:
  """Qwen3.5 debug model with KV all-gather CP degree 2 (head-parallel GDN).

  The debug model runs without the Splash kernel, so KV all-gather CP opts in
  to its plain-PyTorch reference attention, which is fine at this size.
  """
  cfg = _qwen35_cp(qwen35_debugmodel(), strategy="all_gather", cp_degree=2)
  _allow_reference_attention(cfg)
  return cfg


def qwen35_debugmodel_ulysses_cp2() -> TPUTrainerConfig:
  """Qwen3.5 debug model with Ulysses CP degree 2 (head-parallel GDN)."""
  return _qwen35_cp(qwen35_debugmodel(), strategy="ulysses", cp_degree=2)


def qwen35_debugmodel_ulysses_cp2_agrs() -> TPUTrainerConfig:
  """``qwen35_debugmodel_ulysses_cp2``, ``allgather_reducescatter`` GDN CP."""
  return _qwen35_cp(
      qwen35_debugmodel(),
      strategy="ulysses",
      cp_degree=2,
      gated_delta_cp_strategy="allgather_reducescatter",
  )


def qwen35_moe_debugmodel_allgather_cp2() -> TPUTrainerConfig:
  """Qwen3.5 MoE debug model with KV all-gather CP degree 2."""
  cfg = _qwen35_cp(qwen35_moe_debugmodel(), strategy="all_gather", cp_degree=2)
  _allow_reference_attention(cfg)
  return cfg


def qwen35_moe_debugmodel_ulysses_cp2() -> TPUTrainerConfig:
  """Qwen3.5 MoE debug model with Ulysses CP degree 2."""
  return _qwen35_cp(qwen35_moe_debugmodel(), strategy="ulysses", cp_degree=2)


def _split_tokamax_benchmark_for_cp(cp: int) -> TpuGraphTrainer.Config:
  """``qwen35_moe_35b_split_tokamax_benchmark`` sized for context parallelism.

  32K-token sequences and 64K tokens per device (a CP group shares one
  data-parallel rank's tokens, so the per-rank budget is scaled by ``cp``),
  where CP pays off; Splash's document-aware block skipping is off, as KV
  all-gather CP cannot use it and at long context it costs more than it saves.
  Longer contexts set ``--training.max_context_length`` (and, from 64K,
  ``--splash_attention_kernel.no-sa_use_fused_bwd_kernel``).
  """
  cfg = qwen35_moe_35b_split_tokamax_benchmark()
  cfg.training.max_context_length = 32768
  cfg.training.num_tokens_per_microbatch_per_dp_rank = 65536 * cp
  cfg.splash_attention_kernel.sa_use_document_aware_block_skipping = False
  return cfg


def _397b_64k_cp(
    strategy: Literal["ulysses", "all_gather"], cp: int
) -> TpuGraphTrainer.Config:
  """``qwen35_moe_397b_split_tokamax_ep_benchmark`` tuned for 64K context.

  One 65,536-token sequence per CP group (65,536 / ``cp`` tokens per rank,
  bf16 parameters and optimizer state as in the 8K recipe). Dropless: no
  ``ep_capacity_factor``, so each chunk's expert buffer has the worst-case
  ``ep_degree * T * top_k`` rows and no route is dropped. That buffer limits
  the chunk size: 16,384-token chunks run out of HBM, so the 32K tokens per
  rank run as eight 4,096-token chunks.

  Measured on tpu7x-4x4x8 (128 chips, 256 ranks, dropless, mean of steps
  6-14):

  - EP 8, 2,048-token chunks (16 chunks), dropless: 17.87% MFU (31.06 s/step,
    94.07 GiB HBM).
  - This recipe (EP 4, 4,096-token chunks, 8 chunks, FP32 chunk dW), dropless:
    22.40% MFU (24.78 s/step, 1,321 tok/s/device, 94.73 GiB HBM) with Ulysses
    CP 2 (22.96% with BF16 chunk dW); 22.24% MFU (24.98 s/step, 1,312
    tok/s/device, 90.00 GiB HBM) with KV all-gather CP 2.
  - Tokamax Splash with 16 stacked query heads (``sa_num_stacked_q_heads``),
    fused backward, 128-row Q blocks and 1,024-row KV blocks: the stock
    Splash kernel runs these MQA heads one at a time at ~40% of peak, and its
    fused backward runs out of HBM at 64K.
  - ``backward_partition_mode="fsdp_pipeline"`` (each backward executable's
    expert/FSDP gathers issued one executable early and its gradient
    reduce-scatters one late). With ``--debug.seed`` fixed, losses match
    ``by_layer`` at steps 1-2 and within 1e-4 relative afterwards.

  ``--tpu_config.ep_capacity_factor 1.5 --tpu_config.ep_token_chunks=2``
  caps the buffer at 1.5x the routed rows, which fits 16,384-token chunks and
  measures 28.0% (KV all-gather CP 2: 27.4%), but drops the routes past the
  cap (logged as ``[ep_capacity]``; from random initialization, 0.1% at step
  1 and 7.4% at step 40). Use it for benchmarks only, not for training.
  """
  cfg = qwen35_moe_397b_split_tokamax_ep_benchmark()
  cfg.training.max_context_length = 65536
  cfg.training.num_tokens_per_microbatch_per_dp_rank = 65536
  # Tokamax Splash with all 16 query heads per KV head (32 / 2) stacked into
  # one tile: a 128-row Q block becomes a 2,048-row MXU tile. Tokamax supports
  # only the fused backward, which fits at 64K.
  _configure_397b_tokamax_splash(cfg, document_aware_block_skipping=False)
  cfg.parallelism.expert_parallel_degree = 4
  # Dropless (ep_capacity_factor None): the worst-case expert buffer fits
  # 4,096-token chunks at 64K.
  tokens = cfg.training.num_tokens_per_microbatch_per_dp_rank
  tokens_per_rank = tokens // cp
  target_chunk_tokens = 4096
  cfg.tpu_config.ep_token_chunks = max(
      1, tokens_per_rank // target_chunk_tokens
  )
  if tokens % (cp * cfg.tpu_config.ep_token_chunks):
    raise ValueError(
        f"64K recipe tokens ({tokens}) must be divisible by cp ({cp}) *"
        f" ep_token_chunks ({cfg.tpu_config.ep_token_chunks})"
    )
  cfg.tpu_config.ep_capacity_factor = None
  cfg.compile.graph_split.forward_layers_per_executable = 2
  cfg.compile.graph_split.backward_layers_per_executable = 2
  cfg.compile.graph_split.backward_partition_mode = "fsdp_pipeline"
  return _qwen35_cp(cfg, strategy=strategy, cp_degree=cp)


def qwen35_moe_397b_64k_ulysses_cp2() -> TpuGraphTrainer.Config:
  """397B-A17B, 64K context, Ulysses CP 2, EP 4 (see `_397b_64k_cp`)."""
  return _397b_64k_cp("ulysses", 2)


def qwen35_moe_397b_64k_allgather_cp2() -> TpuGraphTrainer.Config:
  """397B-A17B, 64K context, KV all-gather CP 2, EP 4 (see `_397b_64k_cp`)."""
  return _397b_64k_cp("all_gather", 2)


def _configure_397b_tokamax_splash(
    cfg: TpuGraphTrainer.Config,
    *,
    document_aware_block_skipping: bool | None = None,
) -> None:
  """Configure Tokamax Splash with all 16 query heads per KV head stacked."""
  splash = cfg.splash_attention_kernel
  if document_aware_block_skipping is not None:
    splash.sa_use_document_aware_block_skipping = document_aware_block_skipping
  splash.use_tokamax_splash_attention_kernel = True
  splash.use_batch_loop_fwd = True
  splash.sa_num_stacked_q_heads = 16
  splash.sa_use_fused_bwd_kernel = True
  splash.sa_block_q = 128
  for name in ("kv", "kv_compute", "q_dkv", "kv_dkv", "kv_dkv_compute"):
    setattr(splash, f"sa_block_{name}", 1024)


def qwen35_moe_397b_4k_ep16_dropless_benchmark() -> TpuGraphTrainer.Config:
  """397B-A17B, 4K context, 8K tokens/rank, dropless EP 16 RoE on 4x4x8.

  Matches the TPU7x-4x4x8 (128 chips, 256 ranks) pure-BF16 benchmark setting:
  ``max_context_length = 4096``, ``num_tokens_per_microbatch_per_dp_rank =
  8192`` (2 sequences per rank).

  Dropless: no ``ep_capacity_factor``, so each chunk's Ring-of-Experts buffer
  has the worst-case ``ep_degree * T * top_k`` rows and no route is dropped.
  The 8,192 tokens per rank run as eight 1,024-token chunks, which keeps that
  buffer at 163,840 rows (measured dropless on TPU7x-4x4x8: 10.55% MFU,
  7.06 s/step, 94.42 GiB HBM; recovering full dropless EP 16 throughput
  requires bounded-capacity overflow chunking).
  """
  cfg = qwen35_moe_397b_split_tokamax_ep_benchmark()
  cfg.training.max_context_length = 4096
  cfg.training.num_tokens_per_microbatch_per_dp_rank = 8192
  _configure_397b_tokamax_splash(cfg)
  cfg.parallelism.expert_parallel_degree = 16
  cfg.parallelism.fsdp_reshard_after_forward = "never"
  cfg.tpu_config.ep_transport = "ring_of_experts"
  # Dropless (ep_capacity_factor None) with 1,024-token chunks (see above).
  cfg.tpu_config.ep_token_chunks = 8
  cfg.tpu_config.ep_capacity_factor = None
  # 2 * 896 (14 * 128) vs. the 896 default: halves block count in
  # ragged_gather_reduce_tc while staying under TPU7x's 64 MiB VMEM ceiling
  # at D=4096 BF16.
  cfg.tpu_config.ep_roe_reduce_block_size = 1792
  cfg.compile.save_regions = ("attention.inner_attention", "moe.roe_routing")
  graph_split = cfg.compile.graph_split
  graph_split.forward_layers_per_executable = 1
  graph_split.backward_layers_per_executable = 1
  graph_split.backward_partition_mode = "fsdp_pipeline"
  graph_split.pipeline_kinds = ("rs",)
  graph_split.forward_prefetch_parameter_gathers = True
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags,
      {"xla_latency_hiding_scheduler_rerun": "2"},
  )
  return cfg


def qwen35_moe_397b_4k_ep16_maxtext_sc_flags_benchmark() -> (
    TpuGraphTrainer.Config
):
  """`qwen35_moe_397b_4k_ep16_dropless_benchmark` with MaxText's SC flags.

  Opt-in: `tpu_flags.MAXTEXT_SPARSECORE_COLLECTIVES` also changes the
  gradient reduction's rounding (towards the FP32-reduce run).
  """
  cfg = qwen35_moe_397b_4k_ep16_dropless_benchmark()
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags, tpu_flags.MAXTEXT_SPARSECORE_COLLECTIVES
  )
  return cfg


# Runtime switches of the scan stack for the 397B 4K scan recipes, exported via
# `config.env_vars` (`tpu_flags.apply_tpu_flags` uses `setdefault`, so a value
# set in the launch environment wins).
_397B_4K_SCAN_ENV = {
    "TT_SCAN_MOE_PIPELINE": "3",
    "TT_SCAN_MOE_PIPELINE_BARRIERS": "2",
    "TT_SCAN_NATIVE_AG_DIM": "0",
    "TT_FUSED_GDN": "1",
    "TT_FUSED_GDN_PALLAS_CONV_BWD": "1",
}

_397B_4K_SCAN_DROPPED_FLAGS = (
    "xla_tpu_offload_gather_to_sparsecore",
    "xla_tpu_enable_offloading_scatter_to_sparsecore",
    "xla_tpu_enable_offloading_sort_to_sparsecore",
    "xla_tpu_enable_latency_hiding_layer_scheduler",
)


def _qwen35_moe_397b_4k_ep16_scan() -> TpuGraphTrainer.Config:
  """397B-A17B, 4K context, 16,384 tokens/chip, EP 16, on the periodic scan."""
  cfg = qwen35_moe_397b_4k_ep16_maxtext_sc_flags_benchmark()
  cfg.env_vars = tpu_flags.merge_flags(cfg.env_vars, _397B_4K_SCAN_ENV)
  cfg.parallelism.fsdp_reshard_after_forward = "always"
  cfg.compile = TpuGraphTrainerCompileConfig(
      enable=True,
      components=["model"],
      mode="aot_fx_trace",
      use_scan_layers=True,
      memory_policy="tpu_selective",
      save_regions=("layer_output", "attention.inner_attention"),
      enable_passes=True,
      scan_bucket_reduce_scatter_max_input_bytes=16 * 1024**2,
      scan_bucket_all_gather_max_output_bytes=16 * 1024**2,
      scan_bucket_all_gather_max_bucket_bytes=64 * 1024**2,
      scan_expert_all_gathers_under_attn=False,
      optimizer_compile="in_graph",
      compile_grad_norm=False,
  )
  if _DISCARDED_TOKEN_COUNTER_OVERRIDE not in cfg.override.imports:
    cfg.override.imports.append(_DISCARDED_TOKEN_COUNTER_OVERRIDE)
  cfg.tpu_config.ep_transport = "ring_of_experts"
  cfg.tpu_config.ep_roe_3d_tokens = True
  cfg.tpu_config.ep_token_chunks = 1
  cfg.tpu_config.ep_capacity_factor = 1.05
  cfg.tpu_config.ep_chunk_dw_fp32 = False
  cfg.tpu_config.ep_scale_before_down_proj = True
  cfg.optimizer.implementation = "fused"
  assert cfg.model_spec is not None
  for _, experts, _, _ in cfg.model_spec.model.traverse(
      TpuGroupedExperts.Config
  ):
    experts.use_kernel_native_weight_layout = True
    experts.use_gmm_v2 = True
    experts.use_fused_w13 = True
  for _, dispatcher, _, _ in cfg.model_spec.model.traverse(
      TpuAllToAllTokenDispatcher.Config
  ):
    dispatcher.fuse_route_score_backward = False
  for name in _397B_4K_SCAN_DROPPED_FLAGS:
    cfg.libtpu_init_flags.pop(name, None)
  cfg.libtpu_init_flags[
      "xla_tpu_sparse_core_reduce_scatter_offload_min_size_in_bytes"
  ] = "65536"
  return cfg


def qwen35_moe_397b_4k_ep16_benchmark() -> TpuGraphTrainer.Config:
  """397B-A17B, 4K context, 16,384 tokens/chip, EP 16 BF16 scan benchmark."""
  cfg = _qwen35_moe_397b_4k_ep16_scan()
  cfg.debug.moe_force_load_balance = True
  assert cfg.model_spec is not None
  for _, router, _, _ in cfg.model_spec.model.traverse(
      TokenChoiceTopKRouter.Config
  ):
    router._debug_force_load_balance = True  # pylint: disable=protected-access
  return cfg


# TPU7x FP8 gmm_v2 / tgmm_v2 tilings for Qwen3.5-397B (D=4096, F=1024, 2F=2048):
# (fwd (M, K, N), dlhs (M, N, K), drhs (M, K, N)). drhs tile_m=512 fits the
# 57.6 MiB scoped VMEM budget.
_QWEN35_397B_FP8_V2_W13_TILINGS_TPU7X = (
    (768, 1024, 2048),
    (768, 2048, 2048),
    (512, 2048, 2048),
)
_QWEN35_397B_FP8_V2_W2_TILINGS_TPU7X = (
    (768, 1024, 2048),
    (768, 2048, 1024),
    (512, 1024, 2048),
)

_QWEN35_397B_FP8_CHAMP_ENV = {
    "TT_RMS_NORM_GATED_2D_IO": "1",
    "TT_FUSED_GDN_BWD_LAYOUT": "states",
    "TT_DUAL_SC_LAYOUT_PIN_FP8": "1",
    "TT_FP8_BWD_TOKEN_AG": "1",
    "TT_SCAN_MOE_STAGE4_ORDER": "moe_first",
    "TT_SCAN_MOE_DEFER_PREQB": "1",
    "TT_SCAN_MOE_STAGE4_BARRIER": "0",
}

# Tuned TPU7x XLA flags for Qwen3.5-397B FP8 on 128c (4x4x8) and 256c (4x8x8).
# Note: `xla_tpu_enable_ici_rs_pipelining` is intentionally omitted — enabling
# it regresses 397B by +110 ms at 128c and +140 ms at 256c (+1.33 GiB HBM).
_QWEN35_397B_FP8_CHAMP_FLAGS = {
    "xla_tpu_enable_latency_hiding_layer_scheduler": "false",
    "xla_tpu_sparse_core_all_gather_latency_multiplier": "6",
    "xla_tpu_sparse_core_reduce_scatter_latency_multiplier": "6",
    "xla_tpu_enable_sparse_core_offload_queuing_in_lhs": "true",
    "xla_tpu_enable_sparse_core_collective_aggregator": "true",
    "xla_tpu_enable_3d_reduce_scatter_decomposer": "false",
    "xla_tpu_aggressive_opt_barrier_removal": "false",
    "xla_tpu_scoped_vmem_limit_kib": "65472",
    "xla_tpu_enable_sublane_major_scaling_bitcast_fusion": "false",
    "xla_tpu_disable_sparse_core_collective_offload_remover": "true",
    "xla_tpu_overlap_compute_collective_tc": "true",
    "xla_tpu_scheduler_percent_shared_memory_limit": "94",
    "xla_jf_rematerialization_percent_shared_memory_limit": "100",
    "xla_tpu_enable_sparse_core_collective_offload_all_reduce": "true",
    "xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes": "16384",
    "xla_tpu_sparse_core_reduce_scatter_offload_min_size_in_bytes": "65536",
}


def _with_qwen35_397b_fp8_champ(
    *,
    dense_mode: Literal["attn", "all"],
    fp8_lm_head: bool = False,
    lineage_moe: bool = False,
    force_load_balance: bool = True,
) -> TpuGraphTrainer.Config:
  """Qwen3.5-397B-A17B 4K EP16 scan recipe on the FP8 + Dual-SC stack (#419).

  Combines the #344 scan base, #355/#415 FP8-aware Dual-SC pinning, #361
  ``gated_delta.core`` save region, #452 dense RS bucketing
  (``dense_max_chunk_elems=16384``), #368/#412-#417 FP8 kernels, and optional
  #418 wrapper-only fused FP8 MoE bridge (``lineage_moe=True``).
  """
  cfg = (
      qwen35_moe_397b_4k_ep16_benchmark()
      if force_load_balance
      else _qwen35_moe_397b_4k_ep16_scan()
  )
  assert cfg.model_spec is not None
  cfg.training.steps = 22

  for _, experts, _, _ in cfg.model_spec.model.traverse(
      TpuGroupedExperts.Config
  ):
    experts.use_gmm_v2 = False
    experts.use_fp8_grouped_mm = True
    experts.fp8_use_gmm_v2 = True
    experts.use_fused_w13 = True
    experts.fp8_w13_fused_lhs_quant = True
    experts.fp8_gather_quantized_weights = True
    experts.fp8_fuse_dw_accum = True
    experts.fp8_fused_w13_fwd = True
    experts.fp8_dx_first_bwd_barrier = True
    experts.fp8_w13_tilings = _QWEN35_397B_FP8_V2_W13_TILINGS_TPU7X
    experts.fp8_w2_tilings = _QWEN35_397B_FP8_V2_W2_TILINGS_TPU7X

  for _, router, _, _ in cfg.model_spec.model.traverse(
      TpuTokenChoiceTopKRouter.Config
  ):
    router.vpu_gather_bwd = True

  cfg.tpu_config.ep_quantize_token_all_gather = True
  for _, dispatcher, _, _ in cfg.model_spec.model.traverse(
      TpuAllToAllTokenDispatcher.Config
  ):
    dispatcher.ep_quantize_token_all_gather = True

  # In `dense_mode == "all"`, GDN `in_proj_*` become `TpuFp8Linear` rather than
  # BF16 `aten.mm`, so `gated_delta.in_proj` is included only for `attn` mode.
  save_regions = [
      "layer_output",
      "attention.inner_attention",
      "gated_delta.core",
  ]
  if dense_mode != "all":
    save_regions.append("gated_delta.in_proj")
  cfg.compile.save_regions = tuple(save_regions)
  cfg.compile.scan_bucket_reduce_scatter_dense_max_chunk_elems = 16384
  # Under FP8 + Dual-SC, anchoring expert weight AGs under GDN/Splash saves
  # ~90 ms/step (unlike BF16).
  cfg.compile.scan_expert_all_gathers_under_attn = True
  cfg.compile.scan_expert_all_gathers_under_attn_bwd = True
  cfg.compile.dual_sc_collectives = DualSparseCoreConfig(
      enabled=True,
      ep_group_size=cfg.parallelism.expert_parallel_degree,
      fsdp_group_sizes_auto=True,
      min_bytes=1024 * 1024,
      only_bf16=False,
      pin_ops=("ag", "ep_rs", "efsdp_rs"),
      offload_small_ep_rs=True,
      layout_pin="outer",
      ep_core_id=0,
      fsdp_core_id=1,
  )
  cfg.env_vars = tpu_flags.merge_flags(
      cfg.env_vars, _QWEN35_397B_FP8_CHAMP_ENV
  )
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags, _QWEN35_397B_FP8_CHAMP_FLAGS
  )
  cfg.libtpu_init_flags.pop("xla_tpu_enable_ici_rs_pipelining", None)

  from torchtitan.experiments.tpu.kernels import fp8_linear  # pylint: disable=g-import-not-at-top

  if dense_mode == "attn":
    filter_fqns = ("lm_head", "gate", "delta_net", "shared_experts")
  else:
    filter_fqns = ("lm_head", "gate", "in_proj_a", "in_proj_b")
  cfg.model_spec.model = fp8_linear.convert_linears(
      cfg.model_spec.model,
      filter_fqns=filter_fqns,
      fp8_grad_weight=True,
      fp8_grad_input=True,
      fp8_gather_quantized_weights=True,
  )

  if fp8_lm_head:
    if not isinstance(cfg.loss, PallasCrossEntropyLoss.Config):
      raise ValueError(
          f"Expected PallasCrossEntropyLoss.Config for fp8_lm_head, got {type(cfg.loss)}"
      )
    cfg.loss.use_fp8 = True
    cfg.loss.b_block_size = 2048

  if lineage_moe:
    cfg.env_vars = tpu_flags.merge_flags(
        cfg.env_vars,
        {
            "TT_LINEAGE_MOE_GMMV2": "1",
            "TT_LINEAGE_MOE_ACT_SCALE_LOG2": "-1",
            "TT_LINEAGE_MOE_397B_TILES": "1",
        },
    )

  return cfg


def qwen35_moe_397b_4k_ep16_fp8_moe_attn_benchmark() -> TpuGraphTrainer.Config:
  """Pure-OSS FP8 MoE + Attention (`fp8_moe_attn`) Qwen3.5-397B 4K benchmark.

  Measured on TPU7x-4x8x8 (256 chips, forced balance, CF 1.05): 2.550 s/step
  (6,425 tokens/s/chip, 29.18% MFU, 84.74 GiB HBM).
  """
  return _with_qwen35_397b_fp8_champ(dense_mode="attn")


def qwen35_moe_397b_4k_ep16_fp8_all_benchmark() -> TpuGraphTrainer.Config:
  """Pure-OSS FP8 all-dense + LM head (`fp8_all`) Qwen3.5-397B 4K benchmark.

  Measured on TPU7x-4x8x8 (256 chips, forced balance, CF 1.05): 2.500 s/step
  (6,554 tokens/s/chip, 29.81% MFU, 75.98 GiB HBM).
  """
  return _with_qwen35_397b_fp8_champ(dense_mode="all", fp8_lm_head=True)


def qwen35_moe_397b_4k_ep16_fp8_lineage_moe_attn_benchmark() -> (
    TpuGraphTrainer.Config
):
  """FP8 MoE + Attention (`fp8_moe_attn`) with #418 fused FP8 MoE bridge.

  Recommended training precision mode (keeps GDN and LM head in BF16).
  Measured on TPU7x-4x8x8 (256 chips, forced balance, CF 1.05): 2.390 s/step
  (6,855 tokens/s/chip, 31.23% MFU, 89.21 GiB HBM).
  """
  return _with_qwen35_397b_fp8_champ(dense_mode="attn", lineage_moe=True)


def qwen35_moe_397b_4k_ep16_fp8_lineage_moe_attn_router_benchmark() -> (
    TpuGraphTrainer.Config
):
  """Real-router (CF 1.05) `fp8_moe_attn` recipe with #418 fused FP8 MoE bridge.

  Measured on TPU7x-4x8x8 (256 chips, real router, CF 1.05): 2.480 s/step
  (6,606 tokens/s/chip, 30.03% MFU, 84.08 GiB HBM).
  """
  return _with_qwen35_397b_fp8_champ(
      dense_mode="attn", lineage_moe=True, force_load_balance=False
  )


def qwen35_moe_397b_4k_ep16_fp8_lineage_all_benchmark() -> (
    TpuGraphTrainer.Config
):
  """FP8 all-dense + LM head (`fp8_all`) with #418 fused FP8 MoE bridge.

  Measured on TPU7x (forced balance, CF 1.05, 16,384 tokens/chip):
  - 4x4x8 (128 chips): 2.340 s/step (7,002 tokens/s/chip, 31.80% MFU, 86.35 GiB)
  - 4x8x8 (256 chips): 2.340 s/step (7,002 tokens/s/chip, 31.78% MFU, 76.28 GiB)
  """
  return _with_qwen35_397b_fp8_champ(
      dense_mode="all", fp8_lm_head=True, lineage_moe=True
  )


def qwen35_moe_35b_split_tokamax_benchmark_allgather_cp2() -> (
    TpuGraphTrainer.Config
):
  """``qwen35_moe_35b_split_tokamax_benchmark`` with KV all-gather CP 2."""
  return _qwen35_cp(
      _split_tokamax_benchmark_for_cp(2),
      strategy="all_gather",
      cp_degree=2,
  )


def qwen35_moe_35b_split_tokamax_benchmark_ulysses_cp2() -> (
    TpuGraphTrainer.Config
):
  """``qwen35_moe_35b_split_tokamax_benchmark`` with Ulysses CP degree 2."""
  return _qwen35_cp(
      _split_tokamax_benchmark_for_cp(2),
      strategy="ulysses",
      cp_degree=2,
  )


def qwen35_moe_35b_split_tokamax_benchmark_ulysses_cp2_agrs() -> (
    TpuGraphTrainer.Config
):
  """Ulysses CP 2 with the ``allgather_reducescatter`` GatedDeltaNet strategy.

  Reduces in bfloat16. Faster than ``all_to_all`` at long context on CP2, for
  more HBM (see ``CPTpuGatedDeltaNet``).
  """
  return _qwen35_cp(
      _split_tokamax_benchmark_for_cp(2),
      strategy="ulysses",
      cp_degree=2,
      gated_delta_cp_strategy="allgather_reducescatter",
      gated_delta_cp_reduce_dtype="bfloat16",
  )
