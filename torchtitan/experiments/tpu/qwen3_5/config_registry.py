"""TPU configuration registry for Qwen3.5 (Dense and MoE) models."""

import copy
from typing import Literal, TypeVar

from torchtitan.components.checkpointer.dcp import CheckpointManager
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optim.optimizer import default_adamw
from torchtitan.config import derive
from torchtitan.config.configs import (
    CommConfig,
    TrainingConfig,
)
from torchtitan.config.parallelism import ParallelismConfig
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
    TpuRoundRobinTokenChoiceTopKRouter,
    TpuRouterConverter,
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
from torchtitan.components.optim import Optim
from torchtitan.models.common.attention import BaseAttention
from torchtitan.models.common.moe import MoE, TokenChoiceTopKRouter

_DISCARDED_TOKEN_COUNTER_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.discarded_token_counter"
    ".tpu_discarded_token_counter"
)

_TPU_MOE_CONVERTERS = [
    TpuTokenDispatcherConverter.Config(),
    TpuGroupedExpertsConverter.Config(),
    TpuRouterConverter.Config(),
]

# With the expert-bias balancer off nothing reads the router's
# `tokens_per_expert` counter, but its forward still adds to it, which a scan
# body cannot do; as in qwen3/config_registry.py.
_DISCARDED_TOKEN_COUNTER_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.discarded_token_counter"
    ".tpu_discarded_token_counter"
)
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
  the model config must apply them again.

  Args:
    cfg: The recipe to update in place.
    tile_m: Forward and dWeight row tile size for the Pallas grouped matmuls.
  """
  assert cfg.model is not None
  experts = list(cfg.model.traverse(TpuGroupedExperts.Config))
  dispatchers = list(
      cfg.model.traverse(TpuAllToAllTokenDispatcher.Config)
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
  assert cfg.model is not None
  delta_nets = list(cfg.model.traverse(TpuGatedDeltaNet.Config))
  if not delta_nets:
    raise ValueError("Expected TpuGatedDeltaNet layers in cfg.model")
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
  cfg.optim.optimizer.implementation = "fused"
  return cfg


def qwen35_debugmodel() -> TPUTrainerConfig:
  """Debug config for hybrid Qwen3.5 (dense) on TPU."""
  return TPUTrainerConfig(
      loss=CrossEntropyLoss.Config(),
      hf_assets_path="./tests/assets/tokenizer",
      metrics=MetricsProcessor.Config(log_freq=1),
      model=model_registry("debugmodel", seq_len=256),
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
          num_tokens_per_microbatch_per_dp_rank=8 * 256,
          max_context_length=256,
          steps=10,
      ),
      dataloader=c4_test_dataloader(),
      parallelism=ParallelismConfig(
          use_simple_fsdp=True,
      ),
      checkpointer=None,
      activation_checkpoint=SelectiveAC.Config(preserve_rng_state=False),
      compile=TpuTrainerCompileConfig(enable=False, backend="tpu"),
      validator=None,
      tpu_config=TPUConfig(enable_amp=False),
  )


def qwen35_moe_debugmodel() -> TPUTrainerConfig:
  """Debug config for 4-layer hybrid Qwen3.5 MoE on TPU."""
  cfg = qwen35_debugmodel()
  cfg.model = model_registry(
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
  assert cfg.model is not None
  for _, experts, _, _ in cfg.model.traverse(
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
  assert cfg.model is not None
  tiles = ((256, 0, 0), (256, 0, 0), (256, 0, 0))
  for _, experts, _, _ in cfg.model.traverse(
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
  assert cfg.model is not None
  for _, experts, _, _ in cfg.model.traverse(
      TpuGroupedExperts.Config
  ):
    experts.use_pallas_paired_grouped_mm = True
  return cfg


def graph_trainer_qwen35_debugmodel() -> TpuGraphTrainer.Config:
  """`qwen35_debugmodel` on TpuGraphTrainer, as one step graph.

  Eight layers, two repeats of the 3 GatedDeltaNet + 1 attention period, so
  `--compile.use_scan_layers` can stack them; the 4-layer MoE debug model is a
  single period, which period stacking refuses (`LayerStack`). The
  scan-vs-loop CP test runs it with and without that flag.
  """
  # Imported lazily for the reason `_use_graph_split` gives.
  # pylint: disable=g-import-not-at-top
  from torchtitan.experiments.tpu.graph_trainer.qwen3_5 import (
      model_registry as graph_trainer_model_registry,
  )
  # pylint: enable=g-import-not-at-top

  cfg = TpuGraphTrainer.Config.from_tpu_trainer_config(
      qwen35_debugmodel(), graph_trainer_model_registry
  )
  cfg.compile = TpuGraphTrainerCompileConfig(enable=True, components=["model"])
  return cfg


def graph_trainer_qwen35_moe_debugmodel_two_periods() -> TpuGraphTrainer.Config:
  """`qwen35_moe_debugmodel` at 8 layers on TpuGraphTrainer, for scan with EP.

  Two repeats of the 3 GatedDeltaNet + 1 attention period, as
  `graph_trainer_qwen35_debugmodel` (the 4-layer MoE debug model is a single
  period). The GatedDeltaNet value heads are 8 of 64 instead of 4 of 128 (the
  same value width), so `in_proj_a` / `in_proj_b` have 8 rows: an 8-rank FSDP
  axis then shards them on the same dim per layer and stacked, and the
  scanned and looped models start from the same weights. The expert-bias
  balancer is off with its counter discarded, as in
  `graph_trainer_qwen3_moe_testmodel` (layer stacking cannot carry its
  per-layer state yet). The scan-vs-loop EP x CP test runs it with and
  without `--compile.use_scan_layers`.
  """
  # Imported lazily for the reason `_use_graph_split` gives.
  # pylint: disable=g-import-not-at-top
  from torchtitan.experiments.tpu.graph_trainer.qwen3_5 import (
      model_registry as graph_trainer_model_registry,
  )
  # pylint: enable=g-import-not-at-top

  base = qwen35_moe_debugmodel()
  assert base.model is not None
  model = base.model
  model.layers = model.layers + copy.deepcopy(model.layers)
  n_value_heads, value_head_dim = 8, 64
  for _, delta_net, _, _ in model.traverse(TpuGatedDeltaNet.Config):
    delta_net.value_head_dim = value_head_dim
    delta_net.in_proj_a.out_features = n_value_heads
    delta_net.in_proj_b.out_features = n_value_heads
    delta_net.norm.dim = value_head_dim
  for _, moe, _, _ in model.traverse(MoE.Config):
    moe.load_balance_coeff = None
  cfg = TpuGraphTrainer.Config.from_tpu_trainer_config(
      base, graph_trainer_model_registry
  )
  cfg.compile = TpuGraphTrainerCompileConfig(enable=True, components=["model"])
  cfg.override.imports.append(_DISCARDED_TOKEN_COUNTER_OVERRIDE)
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
      model=model_registry(flavor, converters=_TPU_MOE_CONVERTERS),
      optim=Optim.Config(
          optimizer=default_adamw(lr=3e-4, implementation="foreach"),
          # A 2-step warmup to the peak LR diverged the randomly initialized
          # 40-layer model (loss 12.77 -> 6.45 -> 8.48 -> NaN at step 4 on
          # tpu7x-2x2x1). Match the upstream Qwen3-30B-A3B schedule (LR 3e-4,
          # 200 warmup steps); short benchmark runs clamp the warmup to
          # `training.steps`, as the Qwen3 TPU benchmark recipes do.
          lr_scheduler=LRSchedulersContainer.Config(
              warmup_steps=200,
              decay_ratio=0.8,
              decay_type="cosine",
              min_lr_factor=0.1,
          ),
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
      validator=None,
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
  for _, experts, _, _ in cfg.model.traverse(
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
  assert config.model is not None
  load_balancer = tpu_cp_load_balancer(strategy)
  config.parallelism.context_parallel_degree = cp_degree
  config.parallelism.context_parallel_load_balancer = load_balancer
  inner_attention = config.model.first_full_attention_backend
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
  assert cfg.model is not None
  for _, attn, _, _ in cfg.model.traverse(BaseAttention.Config):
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


# Runtime switches of the scan stack for the 397B 4K scan recipes, exported via
# `config.env_vars` (`tpu_flags.apply_tpu_flags` uses `setdefault`, so a value
# set in the launch environment wins).
_397B_4K_SCAN_ENV = {
    # 2-microbatch pure-SparseCore || pure-TensorCore MoE pipeline (#297/#316)
    # with bidirectional phase barriers.
    "TT_SCAN_MOE_PIPELINE": "3",
    "TT_SCAN_MOE_PIPELINE_BARRIERS": "2",
    # Measured slower on 397B: native 3D all-gather (#312).
    "TT_SCAN_NATIVE_AG_DIM": "0",
    # Fused Conv1D + GatedDeltaNet Pallas kernel (#302), with the Pallas
    # causal-conv1d backward inside its backward. Needs the
    # `gdn_decoupled_conv1d` kernel; see `fused_gdn_op.py`.
    "TT_FUSED_GDN": "1",
    "TT_FUSED_GDN_PALLAS_CONV_BWD": "1",
    # BF16 Ring-of-Experts kernels from #500, on top of the fused backward
    # gather (`tpu_config.ep_roe_bf16_fused_bwd_gather`): the W2 forward and
    # W13 dgrad GMMs write the `[M, D // 128, 128]` token layout directly
    # (`bf16_gmm_3d_out`), and the local tokens are repacked into it before the
    # EP all-gather (`roe_repack_tokens_2d_to_3d`), so no full-size layout copy
    # follows the gather.
    "TT_BF16_DIRECT_3D_GMM": "1",
    "TT_BF16_PRE_AG_3D_LAYOUT": "1",
}

# Flags dropped from the inherited set, restoring libtpu's defaults:
# - The SparseCore gather/scatter/sort offload settings (#315) are slower on
#   397B with this stack. libtpu then offloads index gathers to SparseCore, so
#   the router's score gather runs on the VPU (`ep_router_vpu_gather`).
# - The latency-hiding layer scheduler: without it the expert-parallel and
#   expert-weight collectives overlap better, and the step is 2% faster on
#   TPU7x-4x4x8 (3.27 -> 3.19 s/step) at the same losses. MaxText's 397B
#   configuration doesn't enable it either.
_397B_4K_SCAN_DROPPED_FLAGS = (
    "xla_tpu_offload_gather_to_sparsecore",
    "xla_tpu_enable_offloading_scatter_to_sparsecore",
    "xla_tpu_enable_offloading_sort_to_sparsecore",
    "xla_tpu_enable_latency_hiding_layer_scheduler",
)


def _qwen35_moe_397b_4k_ep16_scan() -> TpuGraphTrainer.Config:
  """397B-A17B, 4K context, 16,384 tokens/chip, EP 16, on the periodic scan.

  All 60 layers, BF16 parameters, optimizer state and gradient reduce, EP 16
  Ring-of-Experts on the periodic layer scan, with the real router and a 1.05
  capacity factor:

  - Scan with each layer's output, Splash attention outputs, and GatedDeltaNet
    input projections saved
    (`save_regions=("layer_output", "attention.inner_attention",
    "gated_delta.in_proj")`), weights resharded after forward, Dual-SparseCore
    collective pinning (`#355`: EP on SC0, FSDP on SC1, outer row-major layout
    pins), reduce-scatter (#270) and all-gather (#294) bucketing of small
    collectives (16 MiB inputs/outputs, 64 MiB buckets), in-graph fused AdamW,
    and the latency-hiding layer scheduler off.
  - One 8,192-token chunk per rank through the 2-microbatch MoE pipeline
    (`_397B_4K_SCAN_ENV`).
  - `gmm_v2` / `tgmm_v2` experts (#301) with fused `w13`, route-score
    backward fusion off and the router scale applied before the down
    projection; the fused Conv1D + GatedDeltaNet kernel (#302).
  - The routers' top-k scores selected with VPU one-hot masks
    (`tpu_config.ep_router_vpu_gather`): with
    `xla_tpu_offload_gather_to_sparsecore` dropped (below), libtpu offloads a
    plain `Tensor.gather` of the scores to SparseCore, where it blocks the EP
    collectives.
  - BF16 Ring-of-Experts fused combine + backward gather
    (`tpu_config.ep_roe_bf16_fused_bwd_gather`, #478/#479).
  - The max-async-overlap XLA post-scheduler pass
    (`compile.max_async_overlap`, #410).
  - BF16 direct-3D GMM output and pre-all-gather 3D token repack
    (`TT_BF16_DIRECT_3D_GMM`, `TT_BF16_PRE_AG_3D_LAYOUT`, #500).
  - The 2-microbatch MoE pipeline's recomputed forward ties dropped from the
    backward scan body (`compile.scan_backward_drop_pipeline_ties`, #486),
    without the gather-input fence.
  - Small parameter-gradient reductions deferred to one all-reduce
    (`compile.small_param_grad_bucket_max_input_bytes = 256 KiB`, #439;
    `fsdp_min_param_bytes` stays off: it changes the loss).
  - Cross-microbatch dW13 adds folded into `tgmm_v2(partial_sum=...)`
    (`compile.fuse_tgmm_v2_dw_accum`, #362), a dense all-reduce bucket for tiny
    per-rank reduce-scatter chunks
    (`compile.scan_bucket_reduce_scatter_dense_max_chunk_elems = 16384`, #452),
    and Ring-of-Experts row scales carried through the routing sort
    (`tpu_config.ep_roe_sorted_row_scales`, #364).

  Depends on #486, #439 and #500 (see `qwen35_moe_397b_4k_ep16_benchmark`).

  On HBM-rich slices (256 chips), swapping `gated_delta.in_proj` for
  `gated_delta.core` in `save_regions` saves the GatedDeltaNet core's
  recompute (#361; measured -35 ms/step on 256 chips at 81.7 GiB peak HBM):
  `--compile.save_regions layer_output attention.inner_attention
  gated_delta.core`.
  """
  cfg = qwen35_moe_397b_split_tokamax_ep_benchmark()
  cfg.training.max_context_length = 4096
  cfg.training.num_tokens_per_microbatch_per_dp_rank = 8192
  _configure_397b_tokamax_splash(cfg)
  cfg.parallelism.expert_parallel_degree = 16
  cfg.parallelism.fsdp_reshard_after_forward = "always"
  cfg.env_vars = tpu_flags.merge_flags(cfg.env_vars, _397B_4K_SCAN_ENV)
  cfg.compile = TpuGraphTrainerCompileConfig(
      enable=True,
      components=["model"],
      mode="aot_fx_trace",
      use_scan_layers=True,
      memory_policy="tpu_selective",
      save_regions=(
          "layer_output",
          "attention.inner_attention",
          "gated_delta.in_proj",
      ),
      enable_passes=True,
      scan_bucket_reduce_scatter_max_input_bytes=16 * 1024**2,
      scan_bucket_all_gather_max_output_bytes=16 * 1024**2,
      scan_bucket_all_gather_max_bucket_bytes=64 * 1024**2,
      # Anchoring expert weight all-gathers under all 3 GDN + 1 Splash layers
      # adds ~100 ms/step on 397B; leave disabled.
      scan_expert_all_gathers_under_attn=False,
      dual_sc_collectives=DualSparseCoreConfig(
          enabled=True,
          fsdp_group_sizes_auto=True,
          layout_pin="outer",
      ),
      optimizer_compile="in_graph",
      compile_grad_norm=False,
      max_async_overlap=True,
      # #452: tiny per-rank reduce-scatter chunks go to one dense all-reduce.
      scan_bucket_reduce_scatter_dense_max_chunk_elems=16384,
      # #362: fold cross-microbatch dW13 adds into `tgmm_v2(partial_sum=...)`.
      fuse_tgmm_v2_dw_accum=True,
      # #486: drop the recomputed MoE pipeline forward ties from the backward
      # scan body (scheduling only; the gather-input fence stays off).
      scan_backward_drop_pipeline_ties=True,
      # #439: defer parameter-gradient reductions of <= 256 KiB inputs to one
      # all-reduce (-15 ms/step, same losses).
      small_param_grad_bucket_max_input_bytes=256 * 1024,
  )
  if _DISCARDED_TOKEN_COUNTER_OVERRIDE not in cfg.override.imports:
    cfg.override.imports.append(_DISCARDED_TOKEN_COUNTER_OVERRIDE)
  cfg.tpu_config.ep_transport = "ring_of_experts"
  cfg.tpu_config.ep_roe_3d_tokens = True
  cfg.tpu_config.ep_token_chunks = 1
  cfg.tpu_config.ep_capacity_factor = 1.05
  # 2 * 896 (14 * 128) vs. the 896 default: halves block count in
  # ragged_gather_reduce_tc while staying under TPU7x's 64 MiB VMEM ceiling
  # at D=4096 BF16.
  cfg.tpu_config.ep_roe_reduce_block_size = 1792
  cfg.tpu_config.ep_chunk_dw_fp32 = False
  cfg.tpu_config.ep_scale_before_down_proj = True
  cfg.tpu_config.ep_router_vpu_gather = True
  cfg.tpu_config.ep_roe_sorted_row_scales = True
  cfg.tpu_config.ep_roe_bf16_fused_bwd_gather = True
  cfg.optim.optimizer.implementation = "fused"
  for _, experts, _, _ in cfg.model.traverse(TpuGroupedExperts.Config):
    experts.use_kernel_native_weight_layout = True
    experts.use_gmm_v2 = True
    experts.use_fused_w13 = True
  for _, dispatcher, _, _ in cfg.model.traverse(
      TpuAllToAllTokenDispatcher.Config
  ):
    dispatcher.fuse_route_score_backward = False
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags,
      {"xla_latency_hiding_scheduler_rerun": "2"},
      tpu_flags.MAXTEXT_SPARSECORE_COLLECTIVES,
  )
  for name in _397B_4K_SCAN_DROPPED_FLAGS:
    cfg.libtpu_init_flags.pop(name, None)
  # Lower the SparseCore reduce-scatter offload floor from 250 KB to 64 KiB:
  # on 256 chips (512 ranks), 150 dense gradient shards (e.g. bf16[16,4096],
  # 128 KiB) otherwise fall back to synchronous TensorCore reduce-scatters
  # (+300 ms/step at 256c; neutral at 128c).
  cfg.libtpu_init_flags[
      "xla_tpu_sparse_core_reduce_scatter_offload_min_size_in_bytes"
  ] = "65536"
  # Keep XLA's automatic SparseCore all-gather offload off. Otherwise the tiny
  # router scores/ids all-gathers are offloaded to SC0, hold it while waiting
  # for the router output, and every EP token all-gather queues behind them.
  # The dual-SparseCore pass still offloads the EP and FSDP all-gathers.
  # -115 ms/step on 256 chips (2.555 -> 2.440 s).
  cfg.libtpu_init_flags[
      "xla_tpu_enable_sparse_core_collective_offload_all_gather"
  ] = "false"
  return cfg


def qwen35_moe_397b_4k_ep16_benchmark() -> TpuGraphTrainer.Config:
  """397B-A17B, 4K context, 16,384 tokens/chip, EP 16 on TPU7x-4x4x8.

  `_qwen35_moe_397b_4k_ep16_scan` (periodic scan, 2-microbatch MoE pipeline,
  `gmm_v2` experts and the fused Conv1D + GatedDeltaNet kernel) with forced
  balanced routing: `TpuRoundRobinTokenChoiceTopKRouter` assigns every
  token's top-k experts round-robin, so no route passes the 1.05 capacity
  factor. This is the closest TorchTitan setting to MaxText's synthetic
  routing; for framework comparisons, not for training. The TPU router keeps
  the VPU top-k score select (`ep_router_vpu_gather`).

  Depends on these open PRs (the rest of the stack is on `main`):

  - #486: `compile.scan_backward_drop_pipeline_ties`, drops the MoE
    pipeline's recomputed forward ties from the backward scan body.
  - #439: `compile.small_param_grad_bucket_max_input_bytes`, defers small
    parameter-gradient reductions to one all-reduce.
  - #500 (direct-3D GMM and pre-all-gather 3D repack parts only):
    `TT_BF16_DIRECT_3D_GMM`, `TT_BF16_PRE_AG_3D_LAYOUT`.

  Measured with this recipe (12/28 nightly, libtpu 0.0.55), balanced
  routing, with `gated_delta.core` saved instead of `gated_delta.in_proj`:

  - 256 chips (TPU7x-4x8x8): 2.440 s/step (2.430 s with one-step-late
    metric logging), 78.9 GiB peak HBM. MaxText Lineage: 2.475 s/step.
  - 128 chips (TPU7x-4x4x8): 2.590 s/step without the all-gather offload
    change (2.630 s with `gated_delta.in_proj`).
  - Per change, on 256 chips (earlier internal stack): VPU router score select 2.830 -> 2.655 s/step
    (26.30% -> 28.06% MFU; 3.030 -> 2.810 s/step on 128 chips);
    scan_backward_drop_pipeline_ties -135 ms; the three BF16 Ring-of-Experts
    kernels -105 ms (the fused backward gather alone -30 ms);
    max_async_overlap -40 ms; `gated_delta.core` -35 ms;
    small_param_grad_bucket_max_input_bytes -15 ms.
  """
  cfg = _qwen35_moe_397b_4k_ep16_scan()
  # Upstream #4908 replaced `debug.moe_force_load_balance` with
  # `RoundRobinTokenChoiceTopKRouter`; its TPU variant keeps the VPU score
  # select and the discarded-token-counter override.
  for _, router, parent, attr in list(
      cfg.model.traverse(TokenChoiceTopKRouter.Config)
  ):
    rr_router = derive(router, TpuRoundRobinTokenChoiceTopKRouter.Config)
    if isinstance(parent, list):
      parent[attr] = rr_router
    else:
      setattr(parent, attr, rr_router)
  return cfg


def qwen35_moe_397b_4k_ep16_router_benchmark() -> TpuGraphTrainer.Config:
  """`qwen35_moe_397b_4k_ep16_benchmark` with the real (learned) router.

  Same stack and settings as the balanced benchmark
  (`_qwen35_moe_397b_4k_ep16_scan`), with `TpuTokenChoiceTopKRouter`: routes
  past the 1.05 capacity factor are dropped.

  Two real-router-only changes (256 chips, MaxText-parity settings, with
  `gated_delta.core` saved: 2.720 -> 2.570 s/step; MaxText: 2.475 s):

  - `xla_tpu_enable_offloading_sort_to_sparsecore=false`: the router top-k
    sorts otherwise go to SparseCore and hold it while waiting for the router
    output, so the FSDP weight all-gathers queue behind them. (The balanced
    recipe keeps sort offload on: turning it off there costs 80 ms.)
  - Save `moe.routing` and `moe.roe_routing`, so the backward pass doesn't
    recompute the router, top-k and Ring-of-Experts routing tables.
  """
  cfg = _qwen35_moe_397b_4k_ep16_scan()
  cfg.libtpu_init_flags["xla_tpu_enable_offloading_sort_to_sparsecore"] = (
      "false"
  )
  cfg.compile.save_regions = (
      *cfg.compile.save_regions,
      "moe.routing",
      "moe.roe_routing",
  )
  return cfg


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
