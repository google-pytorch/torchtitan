"""TPU configuration registry for Qwen3.8 (text-only) models.

Recipe helpers come from the Qwen3.5 TPU registry: Qwen3.8 is the same
architecture (see the package docstring).

Generation portability: the debug recipes and `qwen38_2_4t_a95b_proxy` set no
libtpu flags and run on TPU v6e and TPU7x alike. The `*_tpu7x` proxies, which
target TPU7x, add TPU7x flags (``_TPU7X_FLAGS``).
"""

import dataclasses

from torchtitan.components.optimizer.optimizer import default_adamw
from torchtitan.config.configs import ParallelismConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu.components.datasets import c4_test_dataloader
from torchtitan.experiments.tpu.components.grouped_experts import TpuGroupedExperts
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
    TpuRoutedExpertsConverter,
)
from torchtitan.experiments.tpu.qwen3_5 import config_registry as qwen35_recipes
from torchtitan.experiments.tpu.qwen3_8 import model_registry
from torchtitan.experiments.tpu.tpu_job_config import TPUTrainerConfig
from torchtitan.models.common.moe import MoE, TokenChoiceTopKRouter

# The Qwen3.5 TPU MoE converters plus `TpuRoutedExperts`, which binds the
# EP rank that the ragged EP transport needs (a no-op otherwise, with
# `scale_before_down_proj` off). As in the Qwen3 EP recipes.
# pylint: disable-next=protected-access
_TPU_MOE_CONVERTERS = qwen35_recipes._TPU_MOE_CONVERTERS + [
    TpuRoutedExpertsConverter.Config()
]

# TPU7x only. The largest scoped VMEM limit TPU7x accepts (as in
# `qwen35_moe_35b`); the Splash backward at head_dim 256 needs more than the
# 32 MiB default.
_TPU7X_FLAGS = tpu_flags.merge_flags({"xla_tpu_scoped_vmem_limit_kib": 65472})


# The MoE token counter is unused with the balancer off; send it to a
# throwaway tensor instead of an in-place buffer update in the traced graph.
_DISCARDED_TOKEN_COUNTER_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.discarded_token_counter"
    ".tpu_discarded_token_counter"
)


def _use_ragged_ep_transport(
    cfg: TPUTrainerConfig, *, capacity_factor: float | None = None
) -> None:
  """Selects the `ragged_all_to_all` EP transport.

  torch_tpu's `all_to_all` rejects asymmetric output buffers, which
  upstream's variable-size EP transport produces. With `capacity_factor=None`
  the ragged transport's receive buffer is sized for the worst case
  (`ep_size * T * top_k` rows per rank) and no route is dropped, which suits
  the small debug models. At the full model's EP=64 the worst case is 64x the
  routed rows (10.7 GB bf16 per buffer at dim 8192 and T = 1024), so the
  2.4T-A95B proxies pass `capacity_factor=2.0`: a fixed buffer of twice this
  rank's balanced routed rows, with the routes past it dropped (a numerics
  change under routing imbalance, unlike the dropless buffer). A buffer that
  instead grew to fit every route reached 8x its initial size at 8 layers on
  the TPU7x proxies from random initialization and doubled the step time.
  """
  assert cfg.model_spec is not None
  dispatchers = list(
      cfg.model_spec.model.traverse(TpuAllToAllTokenDispatcher.Config)
  )
  if not dispatchers:
    raise ValueError("Expected TpuAllToAllTokenDispatcher (_TPU_MOE_CONVERTERS)")
  for _, dispatcher, _, _ in dispatchers:
    dispatcher.ep_transport = "ragged_all_to_all"
    dispatcher.ep_capacity_factor = capacity_factor

def qwen38_debugmodel() -> TPUTrainerConfig:
  """Debug config for hybrid Qwen3.8 (dense) on TPU (= `qwen35_debugmodel`)."""
  cfg = qwen35_recipes.qwen35_debugmodel()
  cfg.model_spec = model_registry("debugmodel", seq_len=256)
  return cfg


def qwen38_moe_debugmodel() -> TPUTrainerConfig:
  """Debug config for 4-layer hybrid Qwen3.8 MoE on TPU.

  TPU token dispatcher and grouped experts, with upstream's expert-bias load
  balancer (`load_balance_coeff`), as upstream's `qwen38_debugmodel_moe`.
  """
  cfg = qwen38_debugmodel()
  cfg.model_spec = model_registry(
      "debugmodel_moe", seq_len=256, converters=_TPU_MOE_CONVERTERS
  )
  return cfg


def qwen38_moe_debugmodel_ep8() -> TPUTrainerConfig:
  """`qwen38_moe_debugmodel` with EP=8 on 8 ranks (FSDP 8)."""
  cfg = qwen38_moe_debugmodel()
  cfg.parallelism.expert_parallel_degree = 8
  _use_ragged_ep_transport(cfg)
  return cfg


def _qwen38_2_4t_base(
    *,
    expert_parallel_degree: int,
    seq_len: int,
    num_layers: int = 92,
    num_experts: int = 512,
    max_seq_len: int | None = None,
) -> TPUTrainerConfig:
  """Shared Qwen3.8-2.4T-A95B base config (full 92L/512E or reduced proxies).

  Uses the full model width (dim 8192, 64 query / 4 KV heads of 256,
  GatedDeltaNet 16 key / 128 value heads, expert hidden size 2048, vocab
  248320) with `num_layers` layers (default 92) and `num_experts` routed
  experts (default 512). Reduced proxies can override `num_layers` and
  `num_experts` (e.g., keeping `num_experts / expert_parallel_degree == 8` so
  every rank holds 8 experts, as EP=64 does on 512 experts). Configures bf16
  parameters and optimizer state (`training.dtype`), full activation
  checkpointing, plain SDPA, and the reference GatedDeltaNet; downstream
  recipes layer fast kernels and scan/graph-trainer settings on top. One
  sequence of `seq_len` tokens per rank, on the ragged EP transport with a
  fixed receive buffer of twice the balanced routed rows
  (`_use_ragged_ep_transport`). Uses the `qwen35_moe_35b` LR schedule (200
  warmup steps, clamped to `training.steps` in short runs); a 2-step warmup to
  3e-4 spiked the loss. `max_seq_len` (default `seq_len`) sizes the model's
  RoPE table, the upper bound for `--training.max_context_length` overrides.
  """
  cfg = qwen38_moe_debugmodel()
  cfg.hf_assets_path = "./tests/assets/tokenizer"
  cfg.model_spec = model_registry(
      "2.4T-A95B",
      seq_len=max_seq_len or seq_len,
      converters=_TPU_MOE_CONVERTERS,
      num_layers=num_layers,
      num_experts=num_experts,
  )
  cfg.dataloader = c4_test_dataloader()
  cfg.training.max_context_length = seq_len
  cfg.training.num_tokens_per_microbatch_per_dp_rank = seq_len
  cfg.training.dtype = "bfloat16"
  cfg.parallelism = ParallelismConfig(
      data_parallel_shard_degree=-1,
      expert_parallel_degree=expert_parallel_degree,
      fsdp_reshard_after_forward="always",
      use_simple_fsdp=True,
  )
  _use_ragged_ep_transport(cfg, capacity_factor=2.0)
  cfg.activation_checkpoint = FullAC.Config(preserve_rng_state=False)
  cfg.optimizer = default_adamw(lr=3e-4, implementation="foreach")
  cfg.lr_scheduler = qwen35_recipes.qwen35_moe_35b().lr_scheduler
  cfg.checkpoint.enable = False
  return cfg


def qwen38_2_4t_a95b_proxy() -> TPUTrainerConfig:
  """2.4T-A95B proxy for one TPU v6e-8 host: 4 layers, 64 experts, EP=8.

  4 layers are one period of the 3:1 GatedDeltaNet / attention pattern. 2K
  tokens per rank peak at 30.8 of the 32 GiB per v6e chip. See
  `_qwen38_2_4t_base`.
  """
  return _qwen38_2_4t_base(
      num_layers=4, num_experts=64, expert_parallel_degree=8, seq_len=2048
  )


def _use_tpu7x_expert_tiles(cfg: TPUTrainerConfig) -> None:
  """Runs the routed experts with the Pallas grouped matmul in 512x2048x1024 tiles
  (512x2048x2048 for the dWeight).

  On TPU7x, XLA's lowering of `torch._grouped_mm` for these expert shapes
  (dim 8192, hidden 2048) needs 64.9 MB of scoped VMEM at the 63.9 MB limit
  `_TPU7X_FLAGS` sets, and the Pallas grouped matmul's default tiles (whole
  K x N weight panels) need 108-120 MB. These tiles fit, ran on a TPU7x 4x4x4
  slice, and on TPU v6e match `torch._grouped_mm` at the per-rank shapes
  (8 experts, empty leading experts included) to a relative error of about
  1e-4 in the output and every gradient. These proxies stay on the plain
  (unpaired) variant so the explicit 512x2048x1024 tiles stay within TPU7x's
  scoped VMEM limit.
  """
  assert cfg.model_spec is not None
  expert_configs = list(cfg.model_spec.model.traverse(TpuGroupedExperts.Config))
  if not expert_configs:
    raise ValueError("Expected TpuGroupedExperts (_TPU_MOE_CONVERTERS)")
  for _, experts, _, _ in expert_configs:
    experts.use_pallas_grouped_mm = True
    experts.pallas_grouped_mm_tile_m = 512
    experts.pallas_grouped_mm_tile_k = 2048
    experts.pallas_grouped_mm_tile_n = 1024
    # dWeight (TGMM) tiles for both W1/W3 ([8192, 2048] per expert) and W2
    # ([2048, 8192]). The default 128x128x128 tiles run at ~8 TFLOP/s: a full
    # 81920-row EP buffer (4K tokens, top-10, capacity factor 2) took 393 ms
    # per dWeight on TPU7x, and the step waited on that rank at the next
    # reduce-scatter. 512x2048x2048 (16 MB FP32 accumulator) is the fastest of
    # the tilings swept on TPU v6e at the 63.9 MB scoped-VMEM limit, for both
    # weights and every load (335 -> 6.0 ms for W1/W3, 4.4 ms for W2), with
    # the same error against an FP32 reference.
    experts.pallas_grouped_mm_tgmm_tiling = (512, 2048, 2048)


def qwen38_2_4t_a95b_proxy_tpu7x() -> TPUTrainerConfig:
  """2.4T-A95B proxy for one TPU7x 4x4x4 slice: 4 layers, 512 experts, EP=64.

  The full model's 512 experts at its EP degree (8 experts per rank) on 64
  chips / 128 ranks, with the TPU7x libtpu flags and the Pallas grouped
  matmul experts (`_use_tpu7x_expert_tiles`). 1K tokens per rank by default
  (39 GiB peak per rank at 4 layers, 50 GiB at 8). Raise
  `--training.max_context_length` and
  `--training.num_tokens_per_microbatch_per_dp_rank` together to sweep it, up
  to 8192 (the RoPE table's length).
  See `_qwen38_2_4t_base`.
  """
  cfg = _qwen38_2_4t_base(
      num_layers=4,
      num_experts=512,
      expert_parallel_degree=64,
      seq_len=1024,
      max_seq_len=8192,
  )
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags, _TPU7X_FLAGS
  )
  _use_tpu7x_expert_tiles(cfg)
  return cfg


def qwen38_2_4t_a95b_proxy_tpu7x_8l() -> TPUTrainerConfig:
  """`qwen38_2_4t_a95b_proxy_tpu7x` with 8 layers (two pattern periods).

  The second point of the layer sweep, from which per-layer memory and step
  time extrapolate to 92 layers.
  """
  cfg = _qwen38_2_4t_base(
      num_layers=8,
      num_experts=512,
      expert_parallel_degree=64,
      seq_len=1024,
      max_seq_len=8192,
  )
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags, _TPU7X_FLAGS
  )
  _use_tpu7x_expert_tiles(cfg)
  return cfg


def qwen38_2_4t_a95b_scan_tpu7x():
  """Qwen3.8-2.4T-A95B, all 92 layers, scanned, on a TPU7x 8x8x8 (512 chips).

  The fastest full-model configuration measured so far: 22.66 s/step and
  9.10% MFU (median of steps 3-10, natural routing, 4K tokens per rank,
  peak 79.1 GiB of 94.7). TpuGraphTrainer with the layer scan (one scanned
  period of 3 GatedDeltaNet + 1 attention layer, 23 iterations) and full
  rematerialization; bf16 parameters and AdamW state; FSDP over all ranks
  with the topology-aware mesh; EP=16 (32 experts per rank) on the ragged
  all-to-all transport with a fixed receive buffer of twice the balanced
  rows (routes past the cap are dropped) and the tokens split into
  two chunks so one chunk's all-to-all overlaps the other's expert compute;
  the TPU7x Pallas grouped-matmul tiles. Measured steps (same slice, 4K
  tokens, natural routing): 111.3 s (EP=64, 128^3 dWeight tiles) -> 42.06 s
  (dWeight tiles) -> 34.50 s (EP=16) -> 22.66 s (2 chunks). EP=8 runs at
  half the speed of EP=16 (64 experts' weights gathered per rank per layer),
  and 8K tokens per rank does not fit.

  The expert-bias balancer is off: its in-place counter update is not yet
  carried through the scanned layer body, so it would not move.
  """
  # Deferred: the GraphTrainer stack is only needed by this recipe.
  # pylint: disable=import-outside-toplevel
  from torchtitan.experiments.tpu.graph_trainer import qwen3_5 as gt_qwen3_5
  from torchtitan.experiments.tpu.graph_trainer.config import (
      TpuGraphTrainerCompileConfig,
  )
  from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
      TpuGraphTrainer,
  )

  # pylint: enable=import-outside-toplevel
  cfg = _qwen38_2_4t_base(
      num_layers=92,
      num_experts=512,
      expert_parallel_degree=16,
      seq_len=4096,
      max_seq_len=8192,
  )
  cfg.parallelism.enable_tpu_topo_mesh = True
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags, _TPU7X_FLAGS
  )
  _use_tpu7x_expert_tiles(cfg)
  for _, moe, _, _ in cfg.model_spec.model.traverse(MoE.Config):
    moe.load_balance_coeff = None
  spec = cfg.model_spec
  graph_config = TpuGraphTrainer.Config.from_tpu_trainer_config(
      cfg,
      lambda flavor: dataclasses.replace(
          spec,
          parallelize_fn=gt_qwen3_5.parallelize_qwen3_5,
          pipelining_fn=None,
      ),
  )
  graph_config.compile = TpuGraphTrainerCompileConfig(
      enable=True,
      components=["model"],
      mode="aot_fx_trace",
      use_scan_layers=True,
      memory_policy="full",
      optimizer_compile="eager",
      compile_grad_norm=False,
  )
  graph_config.override.imports.append(_DISCARDED_TOKEN_COUNTER_OVERRIDE)
  if not graph_config.tpu_config.eager_mode:
    graph_config.tpu_config.eager_mode = "DEFER_AND_FUSE"
  graph_config.tpu_config.ep_transport = "ragged_all_to_all"
  graph_config.tpu_config.ep_token_chunks = 2
  graph_config.optimizer.implementation = "fused"
  return graph_config


def _bf16_champ_env() -> tpu_flags.FlagMap:
  """Runtime env defaults for the Pure BF16 TPU7x champion stack.

  Stored as pure data on ``cfg.env_vars`` and applied at trainer launch via
  ``tpu_flags.apply_init_flags`` (never inside config factories).
  """
  return tpu_flags.FlagMap({
      "TT_SCAN_MOE_PIPELINE": "3",
      "TT_SCAN_MOE_PIPELINE_BARRIERS": "2",
      "TT_SCAN_NATIVE_AG_DIM": "1",
      "TT_FUSED_GDN": "1",
      "TT_FUSED_GDN_PALLAS_CONV_BWD": "1",
  })


def _qwen38_bf16_champ(
    *,
    num_layers: int,
    fsdp_group_sizes: tuple[int, ...],
    balanced: bool = False,
):
  """Locked Pure BF16 TPU7x champion recipe for Qwen3.8-2.4T-A95B (16K/32K tok/chip).

  Verified 15-step steady-state on TPU7x 8x8x8 (512 chips, full 92L, EP=16,
  FSDP=64, CF=1.05, 100% dense causal Splash attention):
    - 16K tok/chip (4K ctx, balanced):  12.73 s/step (min 12.72 s), 32.41% MFU, 81.79 GiB HBM
    - 32K tok/chip (4K ctx, balanced):  22.61 s/step (min 22.59 s), 36.50% MFU, 81.92 GiB HBM
    - 32K tok/chip (8K ctx, balanced):  22.68 s/step (min 22.60 s), 37.53% (peak 37.66%) MFU, 91.28 GiB HBM
    - 32K tok/chip (4K ctx, natural):   23.49 s/step (min 23.45 s), 35.16% MFU, 88.84 GiB HBM

  Key optimizations included (Pure BF16 throughout, no FP8):
    - Period-scanned GraphTrainer (3 GDN + 1 Attention per scan period) +
      in-graph fused AdamW + BF16 gradient reduce-scatter.
    - Pure-SC || pure-TC 4-phase 2-microbatch MoE pipelining
      (`TT_SCAN_MOE_PIPELINE=3`) with bidirectional optimization barriers
      (`TT_SCAN_MOE_PIPELINE_BARRIERS=2`).
    - Native 3D `tpu::_all_gather_dim` in `scan_fsdp` (`TT_SCAN_NATIVE_AG_DIM=1`)
      eliminating flatten/unflatten reshape bloat on 1 GiB MoE expert gathers.
    - Scan-body expert weight AG anchoring under GDN/Splash fwd + bwd
      (`scan_expert_all_gathers_under_attn=True`, `_bwd=True`).
    - Ring-of-Experts (3D RoE) with BF16 chunk dW accumulation,
      `scale_before_down_proj=True`, and packed routing AG
      (`pack_routing_all_gather=True`).
    - Pallas `gmm_v2` + `tgmm_v2` + fused `w13_ED2F` + `act_silu` / `dact_swiglu`
      with kernel-native weight layout.
    - Fused Conv1D+GDN Pallas kernel (`TT_FUSED_GDN=1`, 2x64 v-head VMEM split) +
      dense causal Tokamax Splash Attention (head_dim=256) + Pallas Fused Linear CE.
    - Selective scan save + host offload (`layer_input`, `layer_output`,
      `attention.inner_attention`; keeps small <512 MiB stacks such as Splash LSE
      and final `layer_output` in HBM).
    - Small-tensor fwd+bwd collective bucketing capped at 16 MiB (`bkt16`) +
      Full Dual-SparseCore pinning (`compile.dual_sc_collectives`, `only_bf16=False`,
      `>=1 MiB`, `FSDP=(64, 1024)`, `pin_ops=("ag", "ep_rs")`,
      `offload_small_ep_rs=True`,
      `use_single_sparse_core_for_all_gather_offload=true`) +
      SparseCore AG/RS offload thresholds at 16 KiB and AR threshold at 256 B.
  """
  # pylint: disable=import-outside-toplevel
  from torchtitan.experiments.tpu.graph_trainer import qwen3_5 as gt_qwen3_5
  from torchtitan.experiments.tpu.graph_trainer.config import (
      DualSparseCoreConfig,
      TpuGraphTrainerCompileConfig,
  )
  from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
      TpuGraphTrainer,
  )
  # pylint: enable=import-outside-toplevel

  ep = 16
  base = _qwen38_2_4t_base(
      num_layers=num_layers,
      num_experts=512,
      expert_parallel_degree=ep,
      seq_len=4096,
      max_seq_len=8192,
  )
  base.training.max_context_length = 4096
  base.training.num_tokens_per_microbatch_per_dp_rank = 8192  # 16K tok/chip
  base.training.mixed_precision_reduce = "bfloat16"
  base.parallelism.enable_tpu_topo_mesh = True
  base.libtpu_init_flags = tpu_flags.merge_flags(
      base.libtpu_init_flags, _TPU7X_FLAGS
  )
  _use_tpu7x_expert_tiles(base)

  # Kernels: Pallas Fused CE, Tokamax Splash Attention, Fused GDN, gmm_v2 + fused w13.
  # pylint: disable=protected-access
  qwen35_recipes._enable_pallas_cross_entropy(base)
  base.splash_attention_kernel = (
      qwen35_recipes.qwen35_moe_35b().splash_attention_kernel
  )
  qwen35_recipes._use_tokamax_gated_delta(base)
  qwen35_recipes._no_gated_delta_document_resets(base)
  # pylint: enable=protected-access

  splash = base.splash_attention_kernel
  splash.use_tokamax_splash_attention_kernel = True
  splash.sa_use_document_aware_block_skipping = False
  splash.use_batch_loop_fwd = True
  splash.sa_num_stacked_q_heads = 16
  splash.sa_use_fused_bwd_kernel = True
  splash.sa_block_q = 128
  for name in ("kv", "kv_compute", "q_dkv", "kv_dkv", "kv_dkv_compute"):
    setattr(splash, f"sa_block_{name}", 1024)

  for _, experts, _, _ in base.model_spec.model.traverse(
      TpuGroupedExperts.Config
  ):
    experts.use_kernel_native_weight_layout = True
    experts.use_gmm_v2 = True
    experts.use_fused_w13 = True

  for _, moe, _, _ in base.model_spec.model.traverse(MoE.Config):
    moe.load_balance_coeff = None
    # The default, stated because the MoE pipelining (`TT_SCAN_MOE_PIPELINE`)
    # depends on it: with the padding skip on, `LayerStack` turns the pipeline
    # off. Off, the batch's padding mask only drops padding from the router's
    # expert counts.
    moe.skip_padding_tokens = False

  for _, dispatcher, _, _ in base.model_spec.model.traverse(
      TpuAllToAllTokenDispatcher.Config
  ):
    dispatcher.ep_transport = "ring_of_experts"
    dispatcher.ep_capacity_factor = 1.05
    dispatcher.ep_overflow_mode = "drop"
    dispatcher.fuse_route_score_backward = False

  for _, routed, _, _ in base.model_spec.model.traverse(
      TpuRoutedExperts.Config
  ):
    routed.scale_before_down_proj = True
    routed.pack_routing_all_gather = True

  spec = base.model_spec
  cfg = TpuGraphTrainer.Config.from_tpu_trainer_config(
      base,
      lambda flavor: dataclasses.replace(
          spec,
          parallelize_fn=gt_qwen3_5.parallelize_qwen3_5,
          pipelining_fn=None,
      ),
  )
  cfg.parallelism.expert_parallel_degree = ep
  cfg.parallelism.fsdp_reshard_after_forward = "always"
  cfg.compile = TpuGraphTrainerCompileConfig(
      enable=True,
      components=["model"],
      mode="aot_fx_trace",
      use_scan_layers=True,
      memory_policy="tpu_selective_and_offload",
      save_regions=(
          "layer_output",
          "moe.routing",
          "moe.roe_routing",
          "attention.inner_attention",
      ),
      scan_offload=("layer_input", "layer_output", "attention.inner_attention"),
      scan_offload_min_bytes=512 * 1024**2,
      scan_offload_skip_last_layer_output=True,
      enable_passes=True,
      scan_bucket_reduce_scatter_max_input_bytes=16 * 1024**2,
      scan_bucket_reduce_scatter_max_bucket_bytes=64 * 1024**2,
      scan_bucket_all_gather_max_output_bytes=16 * 1024**2,
      scan_bucket_all_gather_max_bucket_bytes=64 * 1024**2,
      scan_expert_all_gathers_under_attn=True,
      scan_expert_all_gathers_under_attn_bwd=True,
      dual_sc_collectives=DualSparseCoreConfig(
          enabled=True,
          ep_group_size=ep,
          fsdp_group_sizes=fsdp_group_sizes,
          min_bytes=1024 * 1024,  # 1 MiB
          only_bf16=False,
          pin_ops=("ag", "ep_rs"),
          offload_small_ep_rs=True,
      ),
      optimizer_compile="in_graph",
      compile_grad_norm=False,
  )
  cfg.env_vars = _bf16_champ_env()
  cfg.override.imports.append(_DISCARDED_TOKEN_COUNTER_OVERRIDE)
  if not cfg.tpu_config.eager_mode:
    cfg.tpu_config.eager_mode = "DEFER_AND_FUSE"
  cfg.tpu_config.ep_transport = "ring_of_experts"
  cfg.tpu_config.ep_token_chunks = 1
  cfg.tpu_config.ep_roe_3d_tokens = True
  cfg.tpu_config.ep_chunk_dw_fp32 = False
  cfg.tpu_config.ep_pack_routing_all_gather = True
  cfg.optimizer.implementation = "fused"

  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags,
      tpu_flags.DISABLE_ENHANCED_LAUNCH_BARRIER,
      tpu_flags.TPU7X_THROUGHPUT_P_STATE,
      tpu_flags.HIERARCHICAL_REDUCE_SCATTER,
      tpu_flags.SPARSECORE_LATENCY_HIDING_SCHEDULER,
      tpu_flags.SPARSECORE_COLLECTIVE_OFFLOAD,
      tpu_flags.SPARSECORE_REDUCE_SCATTER_V2,
      tpu_flags.LAYER_SCHEDULER_FOR_DEPENDENT_COLLECTIVES,
      tpu_flags.EP_GATHER_COPY_ON_TENSORCORE,
      {
          "xla_tpu_layer_scheduler_min_compute_latency_for_backward_pass": (
              25000000
          ),
          "xla_latency_hiding_scheduler_rerun": "2",
      },
      tpu_flags.MAXTEXT_SPARSECORE_COLLECTIVES,
      tpu_flags.ICI_AG_PIPELINING,
      {
          "xla_tpu_use_single_sparse_core_for_all_gather_offload": "true",
          "xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes": "16384",
          "xla_tpu_sparse_core_reduce_scatter_offload_min_size_in_bytes": (
              "16384"
          ),
          "xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes": "256",
          "xla_tpu_scheduler_percent_shared_memory_limit": "102",
          "xla_jf_rematerialization_percent_shared_memory_limit": "92",
      },
  )

  if balanced:
    cfg.debug.moe_force_load_balance = True
    for _, router, _, _ in cfg.model_spec.model.traverse(
        TokenChoiceTopKRouter.Config
    ):
      router._debug_force_load_balance = True  # pylint: disable=protected-access

  return cfg


def qwen38_2_4t_a95b_bf16_champ():
  """Full 92L Qwen3.8-2.4T-A95B Pure BF16 champion for TPU7x 8x8x8 (512 chips, 16K tok/chip)."""
  return _qwen38_bf16_champ(
      num_layers=92, fsdp_group_sizes=(64, 1024), balanced=False
  )


def qwen38_2_4t_a95b_bf16_champ_bal():
  """Full 92L Pure BF16 champion (512 chips, 16K tok/chip, 4K ctx, balanced): 12.73s steady-state."""
  return _qwen38_bf16_champ(
      num_layers=92, fsdp_group_sizes=(64, 1024), balanced=True
  )


def qwen38_2_4t_a95b_bf16_champ_32k():
  """Full 92L Pure BF16 champion (512 chips, 32K tok/chip, 4K ctx, natural): 23.49s steady-state."""
  cfg = _qwen38_bf16_champ(
      num_layers=92, fsdp_group_sizes=(64, 1024), balanced=False
  )
  cfg.training.num_tokens_per_microbatch_per_dp_rank = 16384
  return cfg


def qwen38_2_4t_a95b_bf16_champ_32k_bal():
  """Full 92L Pure BF16 champion (512 chips, 32K tok/chip, 4K ctx, balanced): 22.61s (min 22.59s)."""
  cfg = _qwen38_bf16_champ(
      num_layers=92, fsdp_group_sizes=(64, 1024), balanced=True
  )
  cfg.training.num_tokens_per_microbatch_per_dp_rank = 16384
  return cfg


def qwen38_2_4t_a95b_bf16_champ_32k_8k_bal():
  """Full 92L Pure BF16 champion (512 chips, 32K tok/chip, 8K ctx, balanced): 22.68s (min 22.60s)."""
  cfg = qwen38_2_4t_a95b_bf16_champ_32k_bal()
  cfg.training.max_context_length = 8192
  return cfg


def qwen38_2_4t_a95b_bf16_champ_p12():
  """12L Qwen3.8-2.4T-A95B Pure BF16 champion proxy for TPU7x 4x4x4 (64 chips)."""
  return _qwen38_bf16_champ(
      num_layers=12, fsdp_group_sizes=(8, 128), balanced=False
  )


def qwen38_2_4t_a95b_bf16_champ_p12_bal():
  """12L Pure BF16 champion proxy (64 chips) with forced balanced routing."""
  return _qwen38_bf16_champ(
      num_layers=12, fsdp_group_sizes=(8, 128), balanced=True
  )


# Explicit TPU7x gmm_v2 / tgmm_v2 FP8 tilings for Qwen3.8-2.4T-A95B
# (D = 8192 = 2 * 4096 = 4 * 2048, F = 2048, 2F = 4096).
# Every K/N tile is a 128-aligned exact divisor of D and F.
# Tuple order per weight: (fwd (M, K, N), dlhs (M, N, K), drhs (M, K, N)).
# gmm_v2 calls use tm=768 (bucket_base=256) to amortize weight loads; tgmm_v2
# stays at tm=512 (bucket_base=128) to preserve scoped-VMEM headroom with
# in-place `partial_sum` double-buffering.
_QWEN38_2_4T_FP8_V2_W13_TILINGS_TPU7X = (
    (768, 4096, 2048),
    (768, 2048, 4096),
    (512, 2048, 2048),
)
_QWEN38_2_4T_FP8_V2_W2_TILINGS_TPU7X = (
    (768, 2048, 4096),
    (768, 4096, 2048),
    (512, 1024, 4096),
)


def _with_qwen38_fp8(
    cfg,
    *,
    dense_mode: str = "none",
    fp8_grad_weight: bool = False,
    fp8_grad_input: bool = True,
    fused_w13_fwd: bool = True,
    gather_quantized_dense: bool = False,
    quantize_token_all_gather: bool = False,
    fp8_lm_head: bool = False,
    fp8_lm_head_block_size: int | None = None,
    dual_sc_layout_pin: str | None = None,
    dual_sc_pin_ops: tuple[str, ...] | None = None,
    dual_sc_ep_core_id: int | None = None,
    dual_sc_fsdp_core_id: int | None = None,
    fsdp_group_sizes_auto: bool = False,
    hbm_mode: str = "default",
    scheduler_smem_limit: int | None = None,
    lr_override: float | None = None,
):
  """Converts a Qwen3.8 BF16 champion recipe to FP8 experts (+ optional dense FP8).

  Args:
    cfg: A scanned Qwen3.8 `TpuGraphTrainer.Config` (e.g. `_qwen38_bf16_champ`).
    dense_mode: Which dense `Linear` modules to convert to `TpuFp8Linear`:
      - `"none"`: FP8 routed experts only.
      - `"attn"`: FP8 routed experts + Attention `wq/wk/wv/wo` (convergence-safe).
      - `"all"`: FP8 routed experts + Attention + GDN (`q/k/v/z/out_proj`) +
        Shared Expert (`w13/w2`), keeping tiny `in_proj_a`/`in_proj_b`, router
        & shared-expert gates, and `lm_head` in BF16.
    fp8_grad_weight: Whether `TpuFp8Linear` runs dWeight in FP8.
    fp8_grad_input: Whether `TpuFp8Linear` runs dInput in FP8.
    fused_w13_fwd: Whether to use Tokamax `gmm_v2_fusible` fused W13+SiLU fwd.
    gather_quantized_dense: Pre-quantize `TpuFp8Linear` FSDP shards before
      scan all-gather (New PR A).
    quantize_token_all_gather: Enable 1-byte FP8 Ring-of-Experts token
      all-gather feeding fused W13 MoE directly (`#363` + New PR B).
    fp8_lm_head: Enable chunked FP8 linear CE loss (New PR C).
    dual_sc_layout_pin: Optional Dual-SC row-major layout pin (`#355`:
      `"off"`, `"outer"`, `"both"`).
    fsdp_group_sizes_auto: Derive Dual-SC FSDP group sizes automatically from
      the active mesh (`#355`), making recipes portable across 64c/512c/1024c.
    hbm_mode: Selective remat / host-offload policy for FP8 HBM reclaim:
      - `"default"`: keep champion's selective + host offload.
      - `"keep_attn"`: keep `attention.inner_attention` in HBM (only offload
        `layer_input` and `layer_output`).
      - `"no_offload"`: drop host offload (`tpu_selective`).
      - `"save_gdn_core_offload"`: add `gated_delta.core` (`#361`) to both
        `save_regions` and `scan_offload` to skip 69 GDN fwd replays in bwd.
      - `"save_gdn_in_proj"`: add `gated_delta.in_proj` (`#361`) to
        `save_regions` (for BF16 GDN projections in `fp8_moe_attn`).
  """
  if dense_mode not in ("none", "attn", "all"):
    raise ValueError(f"Unsupported dense_mode={dense_mode!r}")
  valid_hbm_modes = (
      "default",
      "keep_attn",
      "no_offload",
      "save_gdn_core_hbm",
      "no_offload_save_gdn_core",
      "save_gdn_core_offload",
      "save_gdn_in_proj",
  )
  if hbm_mode not in valid_hbm_modes:
    raise ValueError(f"Unsupported hbm_mode={hbm_mode!r}")
  assert cfg.model_spec is not None
  ep = cfg.parallelism.expert_parallel_degree
  for _, experts, _, _ in cfg.model_spec.model.traverse(
      TpuGroupedExperts.Config
  ):
    # Disable the BF16 gmm_v2_swiglu shortcut so FP8 experts execute.
    experts.use_gmm_v2 = False
    experts.use_fp8_grouped_mm = True
    experts.fp8_use_gmm_v2 = True
    experts.use_fused_w13 = True
    experts.fp8_w13_fused_lhs_quant = True
    experts.fp8_gather_quantized_weights = True
    experts.fp8_fuse_dw_accum = True
    experts.fp8_fused_w13_fwd = fused_w13_fwd
    experts.fp8_dx_first_bwd_barrier = ep > 1
    experts.fp8_w13_tilings = _QWEN38_2_4T_FP8_V2_W13_TILINGS_TPU7X
    experts.fp8_w2_tilings = _QWEN38_2_4T_FP8_V2_W2_TILINGS_TPU7X

  from torchtitan.experiments.tpu.components.router import (  # pylint: disable=g-import-not-at-top
      TpuTokenChoiceTopKRouter,
  )

  for _, router, _, _ in cfg.model_spec.model.traverse(
      TpuTokenChoiceTopKRouter.Config
  ):
    router.vpu_gather_bwd = True

  if quantize_token_all_gather:
    cfg.tpu_config.ep_quantize_token_all_gather = True
    for _, dispatcher, _, _ in cfg.model_spec.model.traverse(
        TpuAllToAllTokenDispatcher.Config
    ):
      dispatcher.ep_quantize_token_all_gather = True

  if dense_mode != "none":
    from torchtitan.experiments.tpu.kernels import fp8_linear

    if dense_mode == "attn":
      filter_fqns = ("lm_head", "gate", "delta_net", "shared_experts")
    else:
      filter_fqns = ("lm_head", "gate", "in_proj_a", "in_proj_b")
    cfg.model_spec.model = fp8_linear.convert_linears(
        cfg.model_spec.model,
        filter_fqns=filter_fqns,
        fp8_grad_weight=fp8_grad_weight,
        fp8_grad_input=fp8_grad_input,
        fp8_gather_quantized_weights=gather_quantized_dense,
    )

  if fp8_lm_head and hasattr(cfg.loss, "use_fp8"):
    cfg.loss.use_fp8 = True
  if fp8_lm_head_block_size is not None and hasattr(cfg.loss, "b_block_size"):
    cfg.loss.b_block_size = fp8_lm_head_block_size

  if fsdp_group_sizes_auto:
    cfg.compile.dual_sc_collectives.fsdp_group_sizes_auto = True
  if dual_sc_layout_pin is not None:
    cfg.compile.dual_sc_collectives.layout_pin = dual_sc_layout_pin
  if dual_sc_pin_ops is not None:
    cfg.compile.dual_sc_collectives.pin_ops = dual_sc_pin_ops
  if dual_sc_ep_core_id is not None:
    cfg.compile.dual_sc_collectives.ep_core_id = dual_sc_ep_core_id
  if dual_sc_fsdp_core_id is not None:
    cfg.compile.dual_sc_collectives.fsdp_core_id = dual_sc_fsdp_core_id
  if scheduler_smem_limit is not None:
    cfg.libtpu_init_flags = tpu_flags.merge_flags(
        cfg.libtpu_init_flags,
        {
            "xla_tpu_scheduler_percent_shared_memory_limit": str(
                scheduler_smem_limit
            )
        },
    )
  if lr_override is not None:
    for pg in cfg.optimizer.param_groups:
      pg.optimizer_kwargs["lr"] = lr_override

  if hbm_mode == "keep_attn":
    cfg.compile.scan_offload = ("layer_input", "layer_output")
  elif hbm_mode == "no_offload":
    cfg.compile.memory_policy = "tpu_selective"
    cfg.compile.scan_offload = ("layer_input",)
    cfg.compile.scan_offload_min_bytes = 0
    cfg.compile.scan_offload_skip_last_layer_output = False
  elif hbm_mode == "save_gdn_core_hbm":
    cfg.compile.scan_offload = ("layer_input", "layer_output")
    if "gated_delta.core" not in cfg.compile.save_regions:
      cfg.compile.save_regions = (*cfg.compile.save_regions, "gated_delta.core")
  elif hbm_mode == "no_offload_save_gdn_core":
    cfg.compile.memory_policy = "tpu_selective"
    cfg.compile.scan_offload = ("layer_input",)
    cfg.compile.scan_offload_min_bytes = 0
    cfg.compile.scan_offload_skip_last_layer_output = False
    if "gated_delta.core" not in cfg.compile.save_regions:
      cfg.compile.save_regions = (*cfg.compile.save_regions, "gated_delta.core")
  elif hbm_mode == "save_gdn_core_offload":
    if "gated_delta.core" not in cfg.compile.save_regions:
      cfg.compile.save_regions = (*cfg.compile.save_regions, "gated_delta.core")
    if "gated_delta.core" not in cfg.compile.scan_offload:
      cfg.compile.scan_offload = (*cfg.compile.scan_offload, "gated_delta.core")
  elif hbm_mode == "save_gdn_in_proj":
    if "gated_delta.in_proj" not in cfg.compile.save_regions:
      cfg.compile.save_regions = (
          *cfg.compile.save_regions,
          "gated_delta.in_proj",
      )

  cfg.tpu_config.mfu_flops_mode = "maxtext"
  return cfg


def qwen38_2_4t_a95b_fp8_moe_champ_32k_bal():
  """Full 92L Qwen3.8-2.4T FP8 routed experts (512c, 32K tok/chip, 4K ctx, bal)."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(), dense_mode="none"
  )


def qwen38_2_4t_a95b_fp8_moe_attn_champ_32k_bal():
  """Full 92L Qwen3.8-2.4T FP8 MoE + Attention (512c, 32K, 4K ctx, bal, Tier A)."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="attn",
      fp8_grad_weight=False,
  )


def qwen38_2_4t_a95b_fp8_all_champ_32k_bal():
  """Full 92L Qwen3.8-2.4T FP8 MoE + heavy dense (512c, 32K, 4K ctx, bal, Tier B)."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
  )


def qwen38_2_4t_a95b_fp8_all_champ_32k_8k_bal():
  """Full 92L Qwen3.8-2.4T FP8 MoE + heavy dense (512c, 32K, 8K ctx, bal)."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_8k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
  )


def qwen38_2_4t_a95b_fp8_moe_attn_champ_p12_bal():
  """12L Qwen3.8-2.4T FP8 MoE + Attention proxy (64 chips, balanced)."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_p12_bal(),
      dense_mode="attn",
      fp8_grad_weight=False,
  )


def qwen38_2_4t_a95b_fp8_s2_moe_attn_32k_bal():
  """Wave 2 Tier A (convergence-safe): FP8 MoE + Attn + New PR A + New PR B."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="attn",
      fp8_grad_weight=False,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fsdp_group_sizes_auto=True,
  )


def qwen38_2_4t_a95b_fp8_s2_all_bf16lm_32k_bal():
  """Wave 2 Tier B (BF16 LM head): FP8 MoE + Heavy Dense + New PR A + New PR B."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=False,
      fsdp_group_sizes_auto=True,
  )


def qwen38_2_4t_a95b_fp8_s2_all_32k_bal():
  """Wave 2 Tier B full: New PR A (dense prequant) + B (FP8 RoE AG) + C (FP8 LM head)."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=True,
      fsdp_group_sizes_auto=True,
  )


def qwen38_2_4t_a95b_fp8_s2_all_keepattn_32k_bal():
  """Wave 2 Tier B full + keep attention outputs in HBM + Dual-SC outer layout pin."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=True,
      dual_sc_layout_pin="outer",
      fsdp_group_sizes_auto=True,
      hbm_mode="keep_attn",
  )


def qwen38_2_4t_a95b_fp8_s2_all_gdncore_32k_bal():
  """Wave 2 Tier B full + save & offload gated_delta.core (#361) + Dual-SC pin."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=True,
      dual_sc_layout_pin="outer",
      fsdp_group_sizes_auto=True,
      hbm_mode="save_gdn_core_offload",
  )


def qwen38_2_4t_a95b_fp8_s2_all_nooff_32k_bal():
  """Wave 2 Tier B full + zero host offload (tpu_selective) + Dual-SC pin."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=True,
      dual_sc_layout_pin="outer",
      fsdp_group_sizes_auto=True,
      hbm_mode="no_offload",
  )


def qwen38_2_4t_a95b_fp8_s2_all_32k_8k_bal():
  """Wave 2 Tier B full at 8K context (512c/1024c, 32K tok/chip, balanced)."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_8k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=True,
      fsdp_group_sizes_auto=True,
  )


def qwen38_2_4t_a95b_fp8_s2_all_p12_bal():
  """12L 64-chip proxy of Wave 2 Tier B full."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_p12_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=True,
      fsdp_group_sizes_auto=True,
  )


def qwen38_2_4t_a95b_fp8_w3_sc_swap_32k_bal():
  """Wave 3 Tier B full: Dual-SC (ag,ep_rs) EP->SC1/FSDP->SC0 + native FP8 + fast bwd quant."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=True,
      fp8_lm_head_block_size=2048,
      dual_sc_layout_pin="outer",
      dual_sc_pin_ops=("ag", "ep_rs"),
      dual_sc_ep_core_id=1,
      dual_sc_fsdp_core_id=0,
      fsdp_group_sizes_auto=True,
      hbm_mode="keep_attn",
      scheduler_smem_limit=115,
  )


def qwen38_2_4t_a95b_fp8_w3_efsdp_rs_32k_bal():
  """Wave 3 Tier B full: Dual-SC (ag,ep_rs,efsdp_rs) EP->SC0 / FSDP+EFSDP_RS->SC1."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=True,
      fp8_lm_head_block_size=2048,
      dual_sc_layout_pin="outer",
      dual_sc_pin_ops=("ag", "ep_rs", "efsdp_rs"),
      dual_sc_ep_core_id=0,
      dual_sc_fsdp_core_id=1,
      fsdp_group_sizes_auto=True,
      hbm_mode="keep_attn",
      scheduler_smem_limit=115,
  )


def qwen38_2_4t_a95b_fp8_w4_efsdp_rs_default_32k_bal():
  """Wave 4a: Dual-SC (ag,ep_rs,efsdp_rs) EP->SC0/FSDP->SC1 + default HBM."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=True,
      fp8_lm_head_block_size=2048,
      dual_sc_layout_pin="outer",
      dual_sc_pin_ops=("ag", "ep_rs", "efsdp_rs"),
      dual_sc_ep_core_id=0,
      dual_sc_fsdp_core_id=1,
      fsdp_group_sizes_auto=True,
      hbm_mode="default",
      scheduler_smem_limit=115,
  )


def qwen38_2_4t_a95b_fp8_w4_efsdp_rs_noscg_32k_bal():
  """Wave 4a A/B: efsdp_rs + XLA native OFFLOAD_GATHER instead of Pallas SC 1D gather."""
  cfg = qwen38_2_4t_a95b_fp8_w3_efsdp_rs_32k_bal()
  cfg.env_vars = {**cfg.env_vars, "TT_SC_GATHER_1D": "0"}
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags,
      {"xla_tpu_offload_gather_to_sparsecore": "true"},
  )
  return cfg


def qwen38_2_4t_a95b_fp8_w4_efsdp_rs_fp8pin_gdn128_32k_bal():
  """Wave 4a A/B: efsdp_rs + FP8 layout pinning + 128v GDN (no 2x64v split/concat)."""
  cfg = qwen38_2_4t_a95b_fp8_w3_efsdp_rs_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_DUAL_SC_LAYOUT_PIN_FP8": "1",
      "TT_FUSED_GDN_MAX_V_HEADS": "128",
      "TT_FUSED_GDN_HEAD_GROUP": "2",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w4b_rmsnorm2d_32k_bal():
  """Wave 4b: efsdp_rs + keep_attn + rms_norm_gated_2d_io + 48 MiB FP8 quant VMEM."""
  cfg = qwen38_2_4t_a95b_fp8_w3_efsdp_rs_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_RMS_NORM_GATED_2D_IO": "1",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w4b_barriers0_32k_bal():
  """Wave 4b: rmsnorm2d + 48 MiB VMEM + TT_SCAN_MOE_PIPELINE_BARRIERS=0 (unlock EP/GDN overlap)."""
  cfg = qwen38_2_4t_a95b_fp8_w4b_rmsnorm2d_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_SCAN_MOE_PIPELINE_BARRIERS": "0",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w4b_barriers1_32k_bal():
  """Wave 4b: rmsnorm2d + 48 MiB VMEM + TT_SCAN_MOE_PIPELINE_BARRIERS=1 (fwd-only barriers)."""
  cfg = qwen38_2_4t_a95b_fp8_w4b_rmsnorm2d_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_SCAN_MOE_PIPELINE_BARRIERS": "1",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w4b_tierA_32k_bal():
  """Wave 4b Tier A (convergence-safe): efsdp_rs + keep_attn + rmsnorm2d + 48 MiB VMEM."""
  cfg = _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="attn",
      fp8_grad_weight=False,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      dual_sc_layout_pin="outer",
      dual_sc_pin_ops=("ag", "ep_rs", "efsdp_rs"),
      dual_sc_ep_core_id=0,
      dual_sc_fsdp_core_id=1,
      fsdp_group_sizes_auto=True,
      hbm_mode="keep_attn",
      scheduler_smem_limit=115,
  )
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_RMS_NORM_GATED_2D_IO": "1",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w4b_8k_32k_bal():
  """Wave 4b 8K context champion: efsdp_rs + keep_attn + rmsnorm2d + 48 MiB VMEM."""
  cfg = _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_8k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=True,
      fp8_lm_head_block_size=2048,
      dual_sc_layout_pin="outer",
      dual_sc_pin_ops=("ag", "ep_rs", "efsdp_rs"),
      dual_sc_ep_core_id=0,
      dual_sc_fsdp_core_id=1,
      fsdp_group_sizes_auto=True,
      hbm_mode="keep_attn",
      scheduler_smem_limit=115,
  )
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_RMS_NORM_GATED_2D_IO": "1",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w3_gdn_states_32k_bal():
  """Wave 3 Tier B full + GDN bwd_natural_layout=states (v7x transpose fix)."""
  cfg = qwen38_2_4t_a95b_fp8_w3_sc_swap_32k_bal()
  cfg.env_vars = {**cfg.env_vars, "TT_FUSED_GDN_BWD_LAYOUT": "states"}
  return cfg


def qwen38_2_4t_a95b_fp8_w3_sc_noswap_32k_bal():
  """Wave 3 Tier B full A/B: Dual-SC (ag,ep_rs) EP->SC0/FSDP->SC1."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=True,
      fp8_lm_head_block_size=2048,
      dual_sc_layout_pin="outer",
      dual_sc_pin_ops=("ag", "ep_rs"),
      dual_sc_ep_core_id=0,
      dual_sc_fsdp_core_id=1,
      fsdp_group_sizes_auto=True,
      hbm_mode="keep_attn",
      scheduler_smem_limit=115,
  )


def qwen38_2_4t_a95b_fp8_w3_moe_attn_lr1e5_32k_bal():
  """Wave 3 Tier A (convergence-safe) with lr=1e-5."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="attn",
      fp8_grad_weight=False,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      dual_sc_layout_pin="outer",
      dual_sc_pin_ops=("ag", "ep_rs"),
      dual_sc_ep_core_id=1,
      dual_sc_fsdp_core_id=0,
      fsdp_group_sizes_auto=True,
      hbm_mode="keep_attn",
      scheduler_smem_limit=115,
      lr_override=1e-5,
  )


def qwen38_2_4t_a95b_fp8_w3_all_lr1e5_32k_bal():
  """Wave 3 Tier B full with lr=1e-5 for convergence check."""
  return _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=True,
      fp8_lm_head_block_size=2048,
      dual_sc_layout_pin="outer",
      dual_sc_pin_ops=("ag", "ep_rs"),
      dual_sc_ep_core_id=1,
      dual_sc_fsdp_core_id=0,
      fsdp_group_sizes_auto=True,
      hbm_mode="keep_attn",
      scheduler_smem_limit=115,
      lr_override=1e-5,
  )


def qwen38_2_4t_a95b_fp8_w4c_rmsnorm2dv2_32k_bal():
  """Wave 4c: vectorized+fixed rms_norm_gated_2d_io + efsdp_rs + keep_attn."""
  return qwen38_2_4t_a95b_fp8_w4b_rmsnorm2d_32k_bal()


def qwen38_2_4t_a95b_fp8_w4c_fp8pin_32k_bal():
  """Wave 4c: w4c_rmsnorm2dv2 + standalone TT_DUAL_SC_LAYOUT_PIN_FP8=1."""
  cfg = qwen38_2_4t_a95b_fp8_w4b_rmsnorm2d_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_DUAL_SC_LAYOUT_PIN_FP8": "1",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w4c_fp8_bwd_ag_32k_bal():
  """Wave 4c: w4c_rmsnorm2dv2 + 1-byte e5m2 backward EP token-grad AG."""
  cfg = qwen38_2_4t_a95b_fp8_w4b_rmsnorm2d_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_FP8_BWD_TOKEN_AG": "1",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w4c_all_32k_bal():
  """Wave 4c full: rmsnorm2dv2 + FP8 bwd token AG + FP8 layout pin."""
  cfg = qwen38_2_4t_a95b_fp8_w4b_rmsnorm2d_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_FP8_BWD_TOKEN_AG": "1",
      "TT_DUAL_SC_LAYOUT_PIN_FP8": "1",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w4c_tierA_32k_bal():
  """Wave 4c Tier A: convergence-safe + rmsnorm2dv2 + FP8 bwd token AG."""
  cfg = qwen38_2_4t_a95b_fp8_w4b_tierA_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_FP8_BWD_TOKEN_AG": "1",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w4c_8k_32k_bal():
  """Wave 4c 8K ctx: rmsnorm2dv2 + FP8 bwd token AG + efsdp_rs + keep_attn."""
  cfg = qwen38_2_4t_a95b_fp8_w4b_8k_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_FP8_BWD_TOKEN_AG": "1",
  }
  return cfg


def qwen38_2_4t_a95b_bf16_champ_lr1e5_32k_bal():
  """BF16 32K champion with lr=1e-5 for apples-to-apples 30-step convergence."""
  cfg = qwen38_2_4t_a95b_bf16_champ_32k_bal()
  for pg in cfg.optimizer.param_groups:
    pg.optimizer_kwargs["lr"] = 1e-5
  return cfg


def qwen38_2_4t_a95b_fp8_w4c_tierB_lr1e5_32k_bal():
  """Wave 4c Tier B champion (rmsnorm2dv2 + efsdp_rs + keep_attn) with lr=1e-5."""
  cfg = qwen38_2_4t_a95b_fp8_w4c_rmsnorm2dv2_32k_bal()
  for pg in cfg.optimizer.param_groups:
    pg.optimizer_kwargs["lr"] = 1e-5
  return cfg


def qwen38_2_4t_a95b_fp8_w4c_tierA_lr1e5_32k_bal():
  """Wave 4c Tier A champion (fp8_moe_attn + rmsnorm2dv2 + efsdp_rs) with lr=1e-5."""
  cfg = qwen38_2_4t_a95b_fp8_w4b_tierA_32k_bal()
  for pg in cfg.optimizer.param_groups:
    pg.optimizer_kwargs["lr"] = 1e-5
  return cfg


def qwen38_2_4t_a95b_fp8_w4c_bwd_ag_lr1e5_32k_bal():
  """Wave 4c Tier B + FP8 bwd token AG (fused VMEM dequant) with lr=1e-5."""
  cfg = qwen38_2_4t_a95b_fp8_w4c_fp8_bwd_ag_32k_bal()
  for pg in cfg.optimizer.param_groups:
    pg.optimizer_kwargs["lr"] = 1e-5
  return cfg


def _w5b_base(hbm_mode: str = "keep_attn", *, fp8_bwd_ag: bool = True, maxtext_sc_flags: bool = False):
  """Wave 5b base: w1_w5a champion (16.87s, 78.85 GiB) + configurable hbm/SC flags."""
  cfg = _with_qwen38_fp8(
      qwen38_2_4t_a95b_bf16_champ_32k_bal(),
      dense_mode="all",
      fp8_grad_weight=True,
      gather_quantized_dense=True,
      quantize_token_all_gather=True,
      fp8_lm_head=True,
      fp8_lm_head_block_size=2048,
      dual_sc_layout_pin="outer",
      dual_sc_pin_ops=("ag", "ep_rs", "efsdp_rs"),
      dual_sc_ep_core_id=0,
      dual_sc_fsdp_core_id=1,
      fsdp_group_sizes_auto=True,
      hbm_mode=hbm_mode,
      scheduler_smem_limit=94 if maxtext_sc_flags else 115,
  )
  env = {
      **cfg.env_vars,
      "TT_RMS_NORM_GATED_2D_IO": "1",
      "TT_DUAL_SC_LAYOUT_PIN_FP8": "1",
  }
  if fp8_bwd_ag:
    env["TT_FP8_BWD_TOKEN_AG"] = "1"
  cfg.env_vars = env
  if maxtext_sc_flags:
    cfg.libtpu_init_flags = tpu_flags.merge_flags(
        cfg.libtpu_init_flags,
        {
            "xla_tpu_enable_sparse_core_collective_offload_all_gather": "true",
            "xla_tpu_enable_sparse_core_collective_offload_2d_all_gather": "true",
            "xla_tpu_enable_sparse_core_collective_offload_reduce_scatter": "true",
            "xla_tpu_enable_sparse_core_collective_offload_nd_reduce_scatter": "true",
            "xla_tpu_enable_sparse_core_collective_offload_all_reduce": "true",
            "xla_tpu_enable_concurrent_sparse_core_offloading": "true",
            "xla_tpu_use_single_sparse_core_for_all_gather_offload": "false",
            "xla_tpu_use_single_sparse_core_for_reduce_scatter_offload": "false",
            "xla_tpu_use_single_sparse_core_for_all_reduce_offload": "false",
            "xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes": "250000",
            "xla_tpu_sparse_core_reduce_scatter_offload_min_size_in_bytes": "250000",
            "xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes": "2000000",
            "xla_tpu_enable_sparse_core_reduce_scatter_v2": "true",
            "xla_tpu_enable_sparse_core_hierarchical_reduce_scatter": "true",
            "xla_tpu_enable_sparse_core_hierarchical_all_reduce": "true",
            "xla_tpu_disable_sparse_core_collective_offload_remover": "true",
            "xla_tpu_overlap_compute_collective_tc": "true",
            "xla_tpu_scoped_vmem_limit_kib": "65472",
            "xla_jf_rematerialization_percent_shared_memory_limit": "100",
        },
    )
  return cfg


def qwen38_2_4t_a95b_fp8_w5b_nooff_32k_bal():
  """Wave 5b: zero host offload (tpu_selective) on w1_w5a champion (16.87s)."""
  return _w5b_base(hbm_mode="no_offload")


def qwen38_2_4t_a95b_fp8_w5b_gdncore_hbm_32k_bal():
  """Wave 5b: save gated_delta.core in HBM (kills 414ms GDN remat)."""
  return _w5b_base(hbm_mode="save_gdn_core_hbm")


def qwen38_2_4t_a95b_fp8_w5b_nooff_gdncore_32k_bal():
  """Wave 5b: zero host offload + save gated_delta.core in HBM."""
  return _w5b_base(hbm_mode="no_offload_save_gdn_core")


def qwen38_2_4t_a95b_fp8_w5b_eprs_sc1_32k_bal():
  """Wave 5b: split EP Combine RS onto SC1 (EP AG on SC0, EP RS on SC1)."""
  cfg = _w5b_base(hbm_mode="keep_attn")
  cfg.env_vars = {**cfg.env_vars, "TT_DUAL_SC_EP_RS_CORE_ID": "1"}
  return cfg


def qwen38_2_4t_a95b_fp8_w5b_eprs_both_32k_bal():
  """Wave 5b: dynamic SC0/SC1 mutability for EP Combine RS."""
  cfg = _w5b_base(hbm_mode="keep_attn")
  cfg.env_vars = {**cfg.env_vars, "TT_DUAL_SC_EP_RS_CORE_ID": "both"}
  return cfg


def qwen38_2_4t_a95b_fp8_w5b_mtflags_unpin_32k_bal():
  """Wave 5b: MaxText concurrent SC flags + unpinned EP RS + zero host offload."""
  cfg = _w5b_base(hbm_mode="no_offload", maxtext_sc_flags=True)
  cfg.env_vars = {**cfg.env_vars, "TT_DUAL_SC_EP_RS_CORE_ID": "unpin"}
  return cfg


def qwen38_2_4t_a95b_fp8_w5b_mtflags_sc1_32k_bal():
  """Wave 5b: MaxText concurrent SC flags + EP RS on SC1 + zero host offload + save_gdn_core."""
  cfg = _w5b_base(hbm_mode="no_offload_save_gdn_core", maxtext_sc_flags=True)
  cfg.env_vars = {**cfg.env_vars, "TT_DUAL_SC_EP_RS_CORE_ID": "1"}
  return cfg


def qwen38_2_4t_a95b_fp8_w5b_combo_32k_bal():
  """Wave 5b combo: MaxText concurrent SC flags + unpinned EP RS + no_offload + save_gdn_core."""
  cfg = _w5b_base(hbm_mode="no_offload_save_gdn_core", maxtext_sc_flags=True)
  cfg.env_vars = {**cfg.env_vars, "TT_DUAL_SC_EP_RS_CORE_ID": "unpin"}
  return cfg


def qwen38_2_4t_a95b_fp8_w6_lineage_32k_bal():
  """Wave 6a: Lineage fused gmmv2 MoE bridge (gather_gate_gmm + linear_combine_fwd + linear_bwd_split + gate_bwd_fused)."""
  cfg = _w5b_base(hbm_mode="keep_attn", fp8_bwd_ag=True, maxtext_sc_flags=False)
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_LINEAGE_MOE_GMMV2": "1",
      "TT_LINEAGE_MOE_ACT_SCALE_LOG2": "-4",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w6_lineage_nooff_32k_bal():
  """Wave 6b: Lineage fused gmmv2 MoE bridge + zero host offload (tpu_selective)."""
  cfg = _w5b_base(hbm_mode="no_offload", fp8_bwd_ag=True, maxtext_sc_flags=False)
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_LINEAGE_MOE_GMMV2": "1",
      "TT_LINEAGE_MOE_ACT_SCALE_LOG2": "-4",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w6_lineage_mtflags_32k_bal():
  """Wave 6c: Lineage fused gmmv2 MoE bridge + MaxText concurrent SC flags + unpinned EP RS + no_offload."""
  cfg = _w5b_base(hbm_mode="no_offload", fp8_bwd_ag=True, maxtext_sc_flags=True)
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_DUAL_SC_EP_RS_CORE_ID": "unpin",
      "TT_LINEAGE_MOE_GMMV2": "1",
      "TT_LINEAGE_MOE_ACT_SCALE_LOG2": "-4",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w6_lineage_mtflags_gdncore_32k_bal():
  """Wave 6d: Lineage fused gmmv2 MoE bridge + MaxText SC flags + no_offload + save_gdn_core."""
  cfg = _w5b_base(
      hbm_mode="no_offload_save_gdn_core", fp8_bwd_ag=True, maxtext_sc_flags=True
  )
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_DUAL_SC_EP_RS_CORE_ID": "unpin",
      "TT_LINEAGE_MOE_GMMV2": "1",
      "TT_LINEAGE_MOE_ACT_SCALE_LOG2": "-4",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w6_lineage_lr1e5_32k_bal():
  """Wave 6 convergence check (lr=1e-5): Lineage fused gmmv2 MoE bridge."""
  cfg = qwen38_2_4t_a95b_fp8_w6_lineage_mtflags_32k_bal()
  for pg in cfg.optimizer.param_groups:
    pg.optimizer_kwargs["lr"] = 1e-5
  return cfg


def qwen38_2_4t_a95b_fp8_w6_lineage_8k_32k_bal():
  """Wave 6 8K context champion: Lineage fused gmmv2 MoE bridge + keep_attn."""
  cfg = qwen38_2_4t_a95b_fp8_w4c_8k_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_DUAL_SC_LAYOUT_PIN_FP8": "1",
      "TT_LINEAGE_MOE_GMMV2": "1",
      "TT_LINEAGE_MOE_ACT_SCALE_LOG2": "-4",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w5b_mtflags_keepattn_32k_bal():
  """Wave 5b: MaxText concurrent SC flags + unpinned EP RS on keep_attn (78.85 GiB base)."""
  cfg = _w5b_base(hbm_mode="keep_attn", fp8_bwd_ag=True, maxtext_sc_flags=True)
  cfg.env_vars = {**cfg.env_vars, "TT_DUAL_SC_EP_RS_CORE_ID": "unpin"}
  return cfg


def qwen38_2_4t_a95b_fp8_w6_lineage_mtflags_keepattn_32k_bal():
  """Wave 6: Lineage fused gmmv2 MoE + MaxText concurrent SC flags + unpinned EP RS + keep_attn."""
  cfg = _w5b_base(hbm_mode="keep_attn", fp8_bwd_ag=True, maxtext_sc_flags=True)
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_DUAL_SC_EP_RS_CORE_ID": "unpin",
      "TT_LINEAGE_MOE_GMMV2": "1",
      "TT_LINEAGE_MOE_ACT_SCALE_LOG2": "-4",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w6_lineage_offlo_mtflags_32k_bal():
  """Wave 6: Lineage fused gmmv2 MoE + MaxText SC flags + offload layer_output only (~86 GiB)."""
  cfg = _w5b_base(hbm_mode="keep_attn", fp8_bwd_ag=True, maxtext_sc_flags=True)
  cfg.compile.scan_offload = ("layer_output",)
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_DUAL_SC_EP_RS_CORE_ID": "unpin",
      "TT_LINEAGE_MOE_GMMV2": "1",
      "TT_LINEAGE_MOE_ACT_SCALE_LOG2": "-4",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w7_lineage_v2_32k_bal():
  """Wave 7: Lineage gmmv2 v2 (dw_acc + hoisted pure-SC quantize + amax_after + act_scale=0.5)."""
  cfg = _w5b_base(hbm_mode="keep_attn", fp8_bwd_ag=True, maxtext_sc_flags=False)
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_LINEAGE_MOE_GMMV2": "1",
      "TT_LINEAGE_MOE_ACT_SCALE_LOG2": "-1",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w7_lineage_v2_offlo_32k_bal():
  """Wave 7: Lineage gmmv2 v2 + layer_output-only offload (drops layer_input offload)."""
  cfg = qwen38_2_4t_a95b_fp8_w7_lineage_v2_32k_bal()
  cfg.compile.scan_offload = ("layer_output",)
  return cfg


def qwen38_2_4t_a95b_fp8_w7_lineage_v2_nooff_32k_bal():
  """Wave 7: Lineage gmmv2 v2 + zero host offload (unlocked by -6 GiB dw_acc)."""
  cfg = _w5b_base(hbm_mode="no_offload", fp8_bwd_ag=True, maxtext_sc_flags=False)
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_LINEAGE_MOE_GMMV2": "1",
      "TT_LINEAGE_MOE_ACT_SCALE_LOG2": "-1",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w7_lineage_v2_bar0_32k_bal():
  """Wave 7: Lineage gmmv2 v2 + TT_SCAN_MOE_PIPELINE_BARRIERS=0."""
  cfg = qwen38_2_4t_a95b_fp8_w7_lineage_v2_32k_bal()
  cfg.env_vars = {**cfg.env_vars, "TT_SCAN_MOE_PIPELINE_BARRIERS": "0"}
  return cfg


def qwen38_2_4t_a95b_fp8_w7_lineage_v2_bar1_32k_bal():
  """Wave 7: Lineage gmmv2 v2 + TT_SCAN_MOE_PIPELINE_BARRIERS=1 (fwd-only)."""
  cfg = qwen38_2_4t_a95b_fp8_w7_lineage_v2_32k_bal()
  cfg.env_vars = {**cfg.env_vars, "TT_SCAN_MOE_PIPELINE_BARRIERS": "1"}
  return cfg


def qwen38_2_4t_a95b_fp8_w7_lineage_v2_static_dy_32k_bal():
  """Wave 7: Lineage gmmv2 v2 + static dy_scale (no bwd dy all_reduce)."""
  cfg = qwen38_2_4t_a95b_fp8_w7_lineage_v2_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_LINEAGE_MOE_STATIC_DY_SCALE": "0.0005",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w7_lineage_v2_8k_32k_bal():
  """Wave 7 8K context: Lineage gmmv2 v2."""
  cfg = qwen38_2_4t_a95b_fp8_w4c_8k_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_DUAL_SC_LAYOUT_PIN_FP8": "1",
      "TT_LINEAGE_MOE_GMMV2": "1",
      "TT_LINEAGE_MOE_ACT_SCALE_LOG2": "-1",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w7_lineage_v2_lr1e5_32k_bal():
  """Wave 7 convergence check (lr=1e-5): Lineage gmmv2 v2."""
  cfg = qwen38_2_4t_a95b_fp8_w7_lineage_v2_32k_bal()
  for pg in cfg.optimizer.param_groups:
    pg.optimizer_kwargs["lr"] = 1e-5
  return cfg


_W8_NOLHLS_FLAGS = {
    # Disable latency_hiding_layer_scheduler: LHLS trapped EP RS/AG call-done
    # onto single MoE ops (exposing ~2.76 s/step in v1_w7_lineage_v2 & w1_w5a).
    "xla_tpu_enable_latency_hiding_layer_scheduler": "false",
    "xla_tpu_sparse_core_all_gather_latency_multiplier": "6",
    "xla_tpu_sparse_core_reduce_scatter_latency_multiplier": "6",
    "xla_tpu_enable_sparse_core_offload_queuing_in_lhs": "true",
    "xla_tpu_enable_sparse_core_collective_aggregator": "true",
    "xla_tpu_enable_ici_rs_pipelining": "true",
    "xla_tpu_enable_3d_reduce_scatter_decomposer": "false",
    "xla_tpu_aggressive_opt_barrier_removal": "false",
    "xla_tpu_scoped_vmem_limit_kib": "65472",
    "xla_tpu_enable_sublane_major_scaling_bitcast_fusion": "false",
    "xla_tpu_disable_sparse_core_collective_offload_remover": "true",
}


def qwen38_2_4t_a95b_fp8_w8_lin_nolhls_32k_bal():
  """Wave 8a: Lineage gmmv2 v2 + NO-LHLS + lat=6/6 + GDN bwd_layout=states."""
  cfg = qwen38_2_4t_a95b_fp8_w7_lineage_v2_32k_bal()
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags, _W8_NOLHLS_FLAGS
  )
  cfg.env_vars = {**cfg.env_vars, "TT_FUSED_GDN_BWD_LAYOUT": "states"}
  return cfg


def qwen38_2_4t_a95b_fp8_w8_lin_nolhls_offlo_32k_bal():
  """Wave 8b: Lineage gmmv2 v2 + NO-LHLS + layer_output-only offload."""
  cfg = qwen38_2_4t_a95b_fp8_w8_lin_nolhls_32k_bal()
  cfg.compile.scan_offload = ("layer_output",)
  return cfg


def qwen38_2_4t_a95b_fp8_w8_lin_nolhls_nooff_32k_bal():
  """Wave 8c: Lineage gmmv2 v2 + NO-LHLS + zero host offload (smem=92, remat=100)."""
  cfg = qwen38_2_4t_a95b_fp8_w7_lineage_v2_nooff_32k_bal()
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags,
      _W8_NOLHLS_FLAGS,
      {
          "xla_tpu_scheduler_percent_shared_memory_limit": "92",
          "xla_jf_rematerialization_percent_shared_memory_limit": "100",
      },
  )
  cfg.env_vars = {**cfg.env_vars, "TT_FUSED_GDN_BWD_LAYOUT": "states"}
  return cfg


def qwen38_2_4t_a95b_fp8_w8_w5a_nolhls_32k_bal():
  """Wave 8d: w1_w5a (non-Lineage champ) + NO-LHLS + lat=6/6 + GDN states."""
  cfg = _w5b_base(hbm_mode="keep_attn", fp8_bwd_ag=True, maxtext_sc_flags=False)
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags, _W8_NOLHLS_FLAGS
  )
  cfg.env_vars = {**cfg.env_vars, "TT_FUSED_GDN_BWD_LAYOUT": "states"}
  return cfg


def qwen38_2_4t_a95b_fp8_w8_lin_nolhls_conc_32k_bal():
  """Wave 8e: Lineage v2 + NO-LHLS + concurrent dual-SC (keeping 16KB min & EP->SC0)."""
  cfg = qwen38_2_4t_a95b_fp8_w8_lin_nolhls_32k_bal()
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags,
      {
          "xla_tpu_enable_concurrent_sparse_core_offloading": "true",
          "xla_tpu_use_single_sparse_core_for_all_gather_offload": "false",
          "xla_tpu_use_single_sparse_core_for_reduce_scatter_offload": "false",
          "xla_tpu_use_single_sparse_core_for_all_reduce_offload": "false",
          "xla_tpu_scheduler_percent_shared_memory_limit": "92",
          "xla_jf_rematerialization_percent_shared_memory_limit": "100",
      },
  )
  return cfg


def qwen38_2_4t_a95b_fp8_w8_lin_nolhls_smem92_32k_bal():
  """Wave 8f: Lineage v2 + NO-LHLS + Lineage smem=92 / remat=100."""
  cfg = qwen38_2_4t_a95b_fp8_w8_lin_nolhls_32k_bal()
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags,
      {
          "xla_tpu_scheduler_percent_shared_memory_limit": "92",
          "xla_jf_rematerialization_percent_shared_memory_limit": "100",
      },
  )
  return cfg


def qwen38_2_4t_a95b_fp8_w8_lin_nolhls_8k_32k_bal():
  """Wave 8g: 8K context Lineage v2 + NO-LHLS + lat=6/6 + GDN states."""
  cfg = qwen38_2_4t_a95b_fp8_w7_lineage_v2_8k_32k_bal()
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags, _W8_NOLHLS_FLAGS
  )
  cfg.env_vars = {**cfg.env_vars, "TT_FUSED_GDN_BWD_LAYOUT": "states"}
  return cfg


def qwen38_2_4t_a95b_fp8_w8_lin_nolhls_lr1e5_32k_bal():
  """Wave 8h: 30-step convergence (lr=1e-5) Lineage v2 + NO-LHLS."""
  cfg = qwen38_2_4t_a95b_fp8_w8_lin_nolhls_32k_bal()
  for pg in cfg.optimizer.param_groups:
    pg.optimizer_kwargs["lr"] = 1e-5
  return cfg


_W9_SC_AR_FLAGS = {
    "xla_tpu_enable_sparse_core_collective_offload_all_reduce": "true",
    "xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes": "16384",
}


def qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_32k_bal():
  """Wave 9a: Lineage v2 + NO-LHLS + GDN anchoring fix + Stage 4 moe_first + SC AR 16KB."""
  cfg = qwen38_2_4t_a95b_fp8_w8_lin_nolhls_32k_bal()
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags, _W9_SC_AR_FLAGS
  )
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_SCAN_MOE_STAGE4_ORDER": "moe_first",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w9_lin_lhls_gdn_anc_32k_bal():
  """Wave 9b: Lineage v2 + LHLS=true + GDN anchoring fix + Stage 4 moe_first + SC AR 16KB."""
  cfg = qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_32k_bal()
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags,
      {"xla_tpu_enable_latency_hiding_layer_scheduler": "true"},
  )
  return cfg


def qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_offlo_32k_bal():
  """Wave 9c: Wave 9a + layer_output-only offload (drops layer_input offload)."""
  cfg = qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_32k_bal()
  cfg.compile.scan_offload = ("layer_output",)
  return cfg


def qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_origs4_32k_bal():
  """Wave 9d: Wave 9a with orig Stage 4 order (A/B isolating moe_first)."""
  cfg = qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_32k_bal()
  cfg.env_vars = {**cfg.env_vars, "TT_SCAN_MOE_STAGE4_ORDER": "orig"}
  return cfg


def qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_v128_32k_bal():
  """Wave 9e: Wave 9a + TT_FUSED_GDN_MAX_V_HEADS=128 (single-call 128v GDN)."""
  cfg = qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_32k_bal()
  cfg.env_vars = {**cfg.env_vars, "TT_FUSED_GDN_MAX_V_HEADS": "128"}
  return cfg


def qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_8k_32k_bal():
  """Wave 9f: 8K context champion (Lineage v2 + NO-LHLS + GDN anchoring + moe_first + SC AR)."""
  cfg = qwen38_2_4t_a95b_fp8_w8_lin_nolhls_8k_32k_bal()
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags, _W9_SC_AR_FLAGS
  )
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_SCAN_MOE_STAGE4_ORDER": "moe_first",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_lr1e5_32k_bal():
  """Wave 9g: 30-step convergence (lr=1e-5) for Wave 9a champion."""
  cfg = qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_32k_bal()
  for pg in cfg.optimizer.param_groups:
    pg.optimizer_kwargs["lr"] = 1e-5
  return cfg


def qwen38_2_4t_a95b_fp8_w9_tierA_nolhls_32k_bal():
  """Wave 9h: Tier A (fp8_moe_attn) + NO-LHLS + GDN anchoring + SC AR 16KB."""
  cfg = qwen38_2_4t_a95b_fp8_w4c_tierA_32k_bal()
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags, _W8_NOLHLS_FLAGS, _W9_SC_AR_FLAGS
  )
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_FUSED_GDN_BWD_LAYOUT": "states",
      "TT_SCAN_MOE_STAGE4_ORDER": "moe_first",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w10_s4bwd0_32k_bal():
  """Wave 10a: Wave 9a + DEFER_PREQB (unblocks Stage 2 EP_AG) + Stage 4 fwd-only barrier (unblocks bwd dy_mb0 EP_AG)."""
  cfg = qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_SCAN_MOE_DEFER_PREQB": "1",
      "TT_SCAN_MOE_STAGE4_BARRIER": "1",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w10_s4nobar_32k_bal():
  """Wave 10b: Wave 9a + DEFER_PREQB + Stage 4 barrier=0 (tests Stage 4 EP_RS(mb0) || mb1 MoE overlap)."""
  cfg = qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_SCAN_MOE_DEFER_PREQB": "1",
      "TT_SCAN_MOE_STAGE4_BARRIER": "0",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w10_s4bwd0_offlo_32k_bal():
  """Wave 10c: Wave 10a + layer_output-only offload."""
  cfg = qwen38_2_4t_a95b_fp8_w10_s4bwd0_32k_bal()
  cfg.compile.scan_offload = ("layer_output",)
  return cfg


def qwen38_2_4t_a95b_fp8_w10_s4nobar_offlo_32k_bal():
  """Wave 10d: Wave 10b + layer_output-only offload."""
  cfg = qwen38_2_4t_a95b_fp8_w10_s4nobar_32k_bal()
  cfg.compile.scan_offload = ("layer_output",)
  return cfg


def qwen38_2_4t_a95b_fp8_w10_s4bwd0_8k_32k_bal():
  """Wave 10e: 8K ctx + DEFER_PREQB + Stage 4 barrier=1."""
  cfg = qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_8k_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_SCAN_MOE_DEFER_PREQB": "1",
      "TT_SCAN_MOE_STAGE4_BARRIER": "1",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w10_s4nobar_8k_32k_bal():
  """Wave 10f: 8K ctx + DEFER_PREQB + Stage 4 barrier=0."""
  cfg = qwen38_2_4t_a95b_fp8_w9_lin_nolhls_gdn_anc_8k_32k_bal()
  cfg.env_vars = {
      **cfg.env_vars,
      "TT_SCAN_MOE_DEFER_PREQB": "1",
      "TT_SCAN_MOE_STAGE4_BARRIER": "0",
  }
  return cfg


def qwen38_2_4t_a95b_fp8_w10_s4bwd0_lr1e5_32k_bal():
  """Wave 10g: 30-step convergence (lr=1e-5) for Wave 10a."""
  cfg = qwen38_2_4t_a95b_fp8_w10_s4bwd0_32k_bal()
  for pg in cfg.optimizer.param_groups:
    pg.optimizer_kwargs["lr"] = 1e-5
  return cfg


def qwen38_2_4t_a95b_fp8_w10_s4nobar_lr1e5_32k_bal():
  """Wave 10h: 30-step convergence (lr=1e-5) for Wave 10b."""
  cfg = qwen38_2_4t_a95b_fp8_w10_s4nobar_32k_bal()
  for pg in cfg.optimizer.param_groups:
    pg.optimizer_kwargs["lr"] = 1e-5
  return cfg
