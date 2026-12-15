"""TPU recipes for Kimi K3 (text only) on the TPU GraphTrainer."""

import dataclasses
import os

import torch
from torch.distributed.tensor import Shard
from torchtitan.components.checkpointer.dcp import CheckpointManager
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.components.optimizer.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optimizer.optimizer import (
    default_adamw,
    OptimizersContainer,
    ParamGroupConfig,
)
from torchtitan.components.validate import Validator
from torchtitan.config.configs import ParallelismConfig, TrainingConfig
from torchtitan.config.override import derive
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.distributed.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    Owned,
)
from torchtitan.experiments.tpu.components.datasets import c4_test_dataloader
from torchtitan.experiments.tpu.components.loss import PallasCrossEntropyLoss
from torchtitan.experiments.tpu.graph_trainer.config import (
    GraphSplitterConfig,
    TpuGraphTrainerCompileConfig,
)
from torchtitan.experiments.tpu.graph_trainer.kimi_k3 import (
    model_registry as graph_trainer_model_registry,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
    TpuGraphTrainer,
)
from torchtitan.experiments.tpu.kimi_k3 import model_registry
from torchtitan.experiments.tpu.kimi_k3.attention_residual import (
    use_tpu_attention_residual,
)
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu.tpu_job_config import (
    SplashAttentionKernelConfig,
    TPUConfig,
    TPUTrainerConfig,
)
from torchtitan.models.common.moe import TokenChoiceTopKRouter
from torchtitan.models.kimi_k3.moe import KimiLatentMoE

_OVERRIDES = "torchtitan.experiments.tpu.kimi_k3"
_FUSED_LOSS_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.fused_loss.fused_loss_lm_head"
)


def graph_trainer_kimi_k3_tiny() -> TpuGraphTrainer.Config:
  """The ``tiny`` K3 on one TPU core with the three TPU layer overrides.

  One packed 4096-token row per step (``c4_test``, documents kept apart in
  KDA and MLA), AdamW with FP32 master weights and BF16 compute, full
  rematerialization, the whole step (forward, loss, backward) as one compiled
  executable. With ``--parallelism.expert_parallel_degree`` > 1 the routed
  experts use Ring-of-Experts at capacity factor 1.0.
  """
  seq_len = 4096
  base = TPUTrainerConfig(
      loss=CrossEntropyLoss.Config(),
      hf_assets_path="./tests/assets/tokenizer",
      metrics=MetricsProcessor.Config(log_freq=1),
      model_spec=model_registry("tiny", seq_len=seq_len),
      dataloader=c4_test_dataloader(),
      optimizer=default_adamw(lr=8e-4, implementation="foreach"),
      lr_scheduler=LRSchedulersContainer.Config(
          warmup_steps=5,
          decay_ratio=0.8,
          decay_type="linear",
          min_lr_factor=0.1,
      ),
      training=TrainingConfig(
          num_tokens_per_microbatch_per_dp_rank=seq_len,
          max_context_length=seq_len,
          steps=40,
          mixed_precision_param="bfloat16",
          mixed_precision_reduce="float32",
      ),
      parallelism=ParallelismConfig(use_simple_fsdp=True),
      checkpoint=CheckpointManager.Config(interval=1000),
      activation_checkpoint=FullAC.Config(preserve_rng_state=False),
      validator=Validator.Config(enable=False),
      tpu_config=TPUConfig(enable_amp=False),
      # Tokamax Splash tiling for MLA (tokamax_mla), K3's only Splash
      # attention. Tuned on TPU7x at 4 x 4096 tokens, 48 heads: 1024-token
      # blocks and a vmapped backward take fwd+bwd from 30.1 to 19.4 ms
      # without documents and from 19.3 to 17.4 ms with 5 per row (vs 512
      # blocks and a scanned backward). At F3's per-core shape (one row of
      # 16,384 tokens, 96 heads) no block_q / block_kv in {512, 1024, 2048}
      # or block_kv_compute in {256, 512, 1024} is >5% faster.
      splash_attention_kernel=SplashAttentionKernelConfig(
          use_tokamax_splash_attention_kernel=True,
          sa_block_q=1024,
          sa_block_kv=1024,
          sa_block_kv_compute=512,
          sa_block_q_dkv=1024,
          sa_block_kv_dkv=1024,
          sa_block_kv_dkv_compute=1024,
          # None keeps TokamaxConfig's default: the fused backward has no
          # separate dq kernel.
          sa_block_q_dq=None,
          sa_block_kv_dq=None,
          use_vmap_bwd=True,
          # A Python loop over rows in the forward: with more than one row
          # per rank, the vmapped segmented forward fails to compile inside
          # the GraphTrainer step (XLA: "reshape should have supported layout
          # before reaching the emitter" on the segment ids).
          use_batch_loop_fwd=True,
      ),
  )
  base.override.imports = [
      # Tokamax lays every document out from a 64-token chunk boundary, so a
      # 4096-token row costs 4096 + 63 * max_num_segments kernel tokens: 8
      # gives 4600 (32 gave 6112, ~8% slower K3-width KDA layers). The first
      # 40 c4_test rows hold at most 7 documents; documents past the 8th in a
      # row share the 8th's sequence (rare in c4: one 9-document row in the
      # first 96 rows of a K3-width benchmark run).
      (f"{_OVERRIDES}.tokamax_kda.tokamax_kda_attention",
       {"max_num_segments": 8}),
      f"{_OVERRIDES}.tokamax_mla.tokamax_mla_attention",
      (f"{_OVERRIDES}.latent_moe.tpu_latent_moe", {"ep_capacity_factor": 1.0}),
  ]
  cfg = TpuGraphTrainer.Config.from_tpu_trainer_config(
      base, graph_trainer_model_registry
  )
  cfg.compile = TpuGraphTrainerCompileConfig(
      enable=True,
      components=["model"],
      mode="aot_fx_trace",
      memory_policy="full",
  )
  return cfg


# Runtime flags for full93 at 8x8x8: SparseCore collective aggregation and the
# hierarchical (both-SparseCore) reduce-scatter for the FSDP / expert-FSDP
# collectives, async all-gathers kept as all-gathers, activation host copies
# kept off the SparseCores, region-analysis copy insertion, convolution
# unfusing and the throughput P-state.
_K3_FULL93_LIBTPU_FLAGS = tpu_flags.merge_flags(
    tpu_flags.TPU7X_THROUGHPUT_P_STATE,
    tpu_flags.HIERARCHICAL_REDUCE_SCATTER,
    tpu_flags.CONVOLUTION_UNFUSING,
    {
        "xla_tpu_enable_sparse_core_collective_aggregator": True,
        "xla_tpu_scoped_vmem_limit_kib": 131072,
        "xla_tpu_enable_offloading_copy_to_sparsecore": False,
        "xla_tpu_copy_insertion_use_region_analysis": True,
        "xla_tpu_copy_insertion_use_region_analysis_limit": 1000,
        "xla_tpu_prefer_async_allgather_to_allreduce": True,
    },
)


def graph_trainer_kimi_k3_full93_e896() -> TpuGraphTrainer.Config:
  """``Kimi-K3`` (full-depth K3, 56 experts per core on EP16) with host
  offload of the saved layer boundaries, EP token chunking, the fused TPU
  attention residual, bf16 AdamW moments, a per-layer graph split and the
  fused Pallas cross entropy.

  Four packed 4096-token rows (16,384 tokens) per data-parallel rank and
  microbatch: 16.78M tokens per step at 1024 ranks. Forced balanced routing and Ring-of-Experts at
  capacity factor 1.0 (a throughput recipe); the tiny recipe's layer
  overrides (Tokamax KDA, Splash MLA, LatentMoE on gmm_v2).
  """
  cfg = graph_trainer_kimi_k3_tiny()
  seq_len = 4096
  cfg.model_spec = dataclasses.replace(
      graph_trainer_model_registry("Kimi-K3"), max_context_length=seq_len
  )
  cfg.training.num_tokens_per_microbatch_per_dp_rank = 4 * seq_len
  cfg.training.steps = 8
  # Balanced round-robin routing. The trainer sets every router's
  # ``_debug_force_load_balance`` from this field when it finalizes the model
  # config, so a flag set in the flavor alone is overwritten with False.
  cfg.debug.moe_force_load_balance = True
  # The fused attention residual is needed to fit full93 in HBM.
  cfg.model_spec.model = use_tpu_attention_residual(cfg.model_spec.model)
  # Two token chunks pipeline each layer's EP dispatch / experts / combine.
  cfg.override.imports[-1] = (
      f"{_OVERRIDES}.latent_moe.tpu_latent_moe",
      {"ep_capacity_factor": 1.0, "num_token_chunks": 2},
  )
  # Throughput recipes force round-robin routing and measure throughput, not
  # learned routing: the plain router in place of the flavor's quantile one.
  for layer in cfg.model_spec.model.layers:
    if layer.moe is not None:
      layer.moe = derive(
          layer.moe,
          KimiLatentMoE.Config,
          load_balance_coeff=None,
          router=derive(layer.moe.router, TokenChoiceTopKRouter.Config),
      )
  cfg.compile.memory_policy = "full_and_offload"
  # bf16 Adam moments: 8 B / parameter of optimizer state (fp32 master + two
  # bf16 moments), the same budget as Muon's fp32 master + momentum. With
  # fp32 moments the step stalls on HBM allocation (44.35 -> 38.49 s).
  cfg.optimizer.implementation = "fused_opt_states_bf16"
  # Topology-aware device mesh: each mesh dimension's process groups follow the
  # physical torus order, so the EP and expert-FSDP collectives get the
  # multi-axis SparseCore algorithms instead of a 1-D ring. With the flags
  # above, full93 DistMuon at 8x8x8 goes from 121.5 to 45.1 s per step.
  cfg.parallelism.enable_tpu_topo_mesh = True
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags, _K3_FULL93_LIBTPU_FLAGS
  )
  # One layer per executable; the backward fsdp_pipeline moves parameter
  # all-gathers and gradient reductions to the neighbouring executables
  # (pipeline_kinds None: both).
  cfg.compile.graph_split = GraphSplitterConfig(
      enabled=True,
      forward_layers_per_executable=1,
      forward_isolate_prefix=True,
      backward_partition_mode="fsdp_pipeline",
      backward_layers_per_executable=1,
      cpu_offload_prefetch_executables=1,
  )
  # Fused Pallas linear + cross entropy: never materializes the logits or the
  # fp32 log-softmax (f32[16384, 163840], 10 GiB per core at 16,384 tokens).
  # The loss and its pre-construction LM-head override go together.
  cfg.loss = PallasCrossEntropyLoss.Config()
  cfg.override.imports.append(_FUSED_LOSS_OVERRIDE)
  return cfg


def _full93_dist_muon_layouts_and_buckets(
    model_config, *, num_moe_layers_per_bucket: int
) -> tuple[dict[str, ComputeLayout], tuple[BucketConfig, ...]]:
  """DistMuon compute layouts and buckets for
  ``graph_trainer_kimi_k3_full93_e896`` (FSDP 1024 x EP16); the bucket split
  is tuned for that recipe.

  Dense matrices are stored on ``fsdp``, routed experts on ``efsdp`` x ``ep``.
  KDA and MLA matrices are split per head, routed experts per expert, and
  everything else is computed whole by one owner.

  Dense buckets hold one parameter type across all layers. A bucket finishes
  only when its slowest owner does: bucketing by layer pair would put a whole
  output projection (one owner) next to hundreds of small per-head jobs in
  every bucket. Routed experts are bucketed per
  ``num_moe_layers_per_bucket`` MoE layers, with contiguous owners.
  """
  owned = ComputeLayout(
      shardings_by_mesh_axis={"fsdp": Owned()}, compute_dtype=torch.bfloat16
  )
  per_expert = ComputeLayout(
      shardings_by_mesh_axis={"efsdp": Shard(0), "ep": Shard(0)},
      shard_order_by_tensor_dim={0: ("ep", "efsdp")},
      compute_dtype=torch.bfloat16,
  )
  # DistMuon takes one layout per parameter FQN.
  layouts = {}
  for layer_id, layer in enumerate(model_config.layers):
    prefix = f"layers.{layer_id}"
    if layer.delta_attention is not None:
      kda = layer.delta_attention
      kda_head = ComputeLayout(
          shardings_by_mesh_axis={
              "fsdp": BlockShard(dim=0, block_sizes=(kda.head_dim,))
          },
          compute_dtype=torch.bfloat16,
      )
      layouts[f"{prefix}.delta_attention.q_proj.weight"] = kda_head
      layouts[f"{prefix}.delta_attention.k_proj.weight"] = kda_head
      layouts[f"{prefix}.delta_attention.v_proj.weight"] = kda_head
      layouts[f"{prefix}.delta_attention.forget_a.weight"] = owned
      layouts[f"{prefix}.delta_attention.forget_b.weight"] = kda_head
      layouts[f"{prefix}.delta_attention.output_gate.weight"] = kda_head
      layouts[f"{prefix}.delta_attention.output_proj.weight"] = owned
    if layer.attention is not None:
      mla = layer.attention
      layouts[f"{prefix}.attention.wq_a.weight"] = owned
      layouts[f"{prefix}.attention.wq_b.weight"] = ComputeLayout(
          shardings_by_mesh_axis={
              "fsdp": BlockShard(
                  dim=0,
                  block_sizes=(mla.qk_nope_head_dim, mla.qk_rope_head_dim),
              )
          },
          compute_dtype=torch.bfloat16,
      )
      # Owned, not per head: it is stored Shard(1) (dim-1 FSDP) at K3 widths,
      # and Owned needs no Shard(1) -> BlockShard transition.
      layouts[f"{prefix}.attention.wkv_a.weight"] = owned
      layouts[f"{prefix}.attention.wkv_b.weight"] = ComputeLayout(
          shardings_by_mesh_axis={
              "fsdp": BlockShard(
                  dim=0, block_sizes=(mla.qk_nope_head_dim, mla.v_head_dim)
              )
          },
          compute_dtype=torch.bfloat16,
      )
      layouts[f"{prefix}.attention.gate.weight"] = ComputeLayout(
          shardings_by_mesh_axis={
              "fsdp": BlockShard(dim=0, block_sizes=(mla.v_head_dim,))
          },
          compute_dtype=torch.bfloat16,
      )
      layouts[f"{prefix}.attention.wo.weight"] = owned
    if layer.feed_forward is not None:
      # Fused gate/up projection: one whole matrix, as upstream's DistMuon
      # recipes treat w13.
      layouts[f"{prefix}.feed_forward.w13.weight"] = owned
      layouts[f"{prefix}.feed_forward.w2.weight"] = owned
    if layer.moe is not None:
      layouts[f"{prefix}.moe.router.gate.weight"] = owned
      layouts[f"{prefix}.moe.routed_down.weight"] = owned
      layouts[f"{prefix}.moe.routed_up.weight"] = owned
      layouts[f"{prefix}.moe.shared_experts.w13.weight"] = owned
      layouts[f"{prefix}.moe.shared_experts.w2.weight"] = owned
      # TpuGroupedExperts' kernel-native (transposed) names.
      experts = f"{prefix}.moe.routed_experts.inner_experts"
      layouts[f"{experts}.w1_EDF"] = per_expert
      layouts[f"{experts}.w2_EFD"] = per_expert
      layouts[f"{experts}.w3_EDF"] = per_expert

  buckets = [
      BucketConfig(
          name="head_q", patterns=("layers.*.delta_attention.q_proj.weight",)
      ),
      BucketConfig(
          name="head_k", patterns=("layers.*.delta_attention.k_proj.weight",)
      ),
      BucketConfig(
          name="head_v", patterns=("layers.*.delta_attention.v_proj.weight",)
      ),
      BucketConfig(
          name="lora_down",
          patterns=(
              "layers.*.delta_attention.forget_a.weight",
              "layers.*.attention.wq_a.weight",
              "layers.*.attention.wkv_a.weight",
          ),
      ),
      BucketConfig(
          name="head_small",
          patterns=(
              "layers.*.delta_attention.forget_b.weight",
              "layers.*.attention.wq_b.weight",
              "layers.*.attention.wkv_b.weight",
          ),
      ),
      BucketConfig(
          name="head_gate",
          patterns=(
              "layers.*.delta_attention.output_gate.weight",
              "layers.*.attention.gate.weight",
          ),
      ),
      BucketConfig(
          name="o_proj",
          patterns=(
              "layers.*.delta_attention.output_proj.weight",
              "layers.*.attention.wo.weight",
          ),
      ),
      BucketConfig(name="dense_ffn", patterns=("layers.*.feed_forward.*",)),
      BucketConfig(
          name="router", patterns=("layers.*.moe.router.gate.weight",)
      ),
      BucketConfig(
          name="latent",
          patterns=(
              "layers.*.moe.routed_down.weight",
              "layers.*.moe.routed_up.weight",
          ),
      ),
      BucketConfig(
          name="shared_w13",
          patterns=("layers.*.moe.shared_experts.w13.weight",),
      ),
      BucketConfig(
          name="shared_w2", patterns=("layers.*.moe.shared_experts.w2.weight",)
      ),
  ]
  # Routed experts: num_moe_layers_per_bucket consecutive MoE layers per
  # bucket; the last bucket may hold fewer.
  moe_layer_ids = [
      layer_id
      for layer_id, layer in enumerate(model_config.layers)
      if layer.moe is not None
  ]
  for start in range(0, len(moe_layer_ids), num_moe_layers_per_bucket):
    layer_ids = moe_layer_ids[start : start + num_moe_layers_per_bucket]
    buckets.append(
        BucketConfig(
            name=f"layers.{layer_ids[0]}-{layer_ids[-1]}.routed-experts",
            patterns=tuple(
                f"layers.{layer_id}.moe.routed_experts.*"
                for layer_id in layer_ids
            ),
            owner_assignment="contiguous",
        )
    )
  return layouts, tuple(buckets)


# Muon matrices by raw parameter name; every other parameter goes to AdamW:
# embedding, LM head, norms, KDA's A_log / dt_bias / short convolutions, the
# per-head scalar matrices of KDA's ``beta`` and the single-row attention
# residual projections (Newton-Schulz would only rescale those).
_K3_MUON_PATTERN = (
    r"(?:^|\.)(?:"
    r"delta_attention\.(?:q_proj|k_proj|v_proj|forget_a|forget_b|output_gate"
    r"|output_proj)\.weight"
    r"|attention\.(?:wq_a|wq_b|wkv_a|wkv_b|gate|wo)\.weight"
    r"|feed_forward\.w(?:13|2)\.weight"
    r"|moe\.(?:router\.gate|shared_experts\.w(?:13|2)|routed_down|routed_up)"
    r"\.weight"
    r"|moe\.routed_experts\.inner_experts\.w[123]_E[DF][DF]"
    r")$"
)


def _k3_adamw_rest(lr: float) -> ParamGroupConfig:
  """AdamW on the parameters DistMuon does not take (norms, biases, embeddings).

  DistMuon needs ``implementation="for-loop"``, which would also give this
  group the per-parameter AdamW: ~8 eager programs for each of ~1,200
  parameters at full93, host-dispatch bound on TPU. The group asks for the
  foreach implementation itself.
  """
  return ParamGroupConfig(
      pattern=r".*",
      optimizer_name="AdamW",
      optimizer_kwargs={
          "lr": lr,
          "betas": (0.9, 0.95),
          "eps": 1e-8,
          "weight_decay": 0.1,
          "foreach": True,
      },
  )


def _k3_dist_muon_optimizer(
    model_config, *, lr: float = 8e-4
) -> OptimizersContainer.Config:
  """DistMuon on every K3 matrix, AdamW on the rest. lr 8e-4, weight decay
  0.1, AdamW-RMS matched Muon LR. Layouts and buckets from
  ``_full93_dist_muon_layouts_and_buckets``.
  """
  layouts, buckets = _full93_dist_muon_layouts_and_buckets(
      model_config, num_moe_layers_per_bucket=2
  )
  return OptimizersContainer.Config(
      implementation="for-loop",
      param_groups=[
          ParamGroupConfig(
              pattern=_K3_MUON_PATTERN,
              optimizer_name="DistMuon",
              optimizer_kwargs={
                  "lr": lr,
                  "weight_decay": 0.1,
                  "adjust_lr_fn": "match_rms_adamw",
              },
          ),
          _k3_adamw_rest(lr),
      ],
      optimizer_factory_kwargs_by_name={
          "DistMuon": {
              "compute_sharding_by_fqn": layouts,
              "bucket_configs": buckets,
              # Fresh concatenated buffers; each (source, destination) pair
              # sends only its own bytes in a ragged all-to-all.
              "runtime": "concat",
          }
      },
  )


def graph_trainer_kimi_k3_dist_muon_routed() -> TpuGraphTrainer.Config:
  """``graph_trainer_kimi_k3_full93_e896`` (full depth, 8x8x8: FSDP 1024, 56
  experts per core on EP16) with DistMuon on every matrix
  (``_k3_dist_muon_optimizer``) and AdamW on the rest, in place of the
  recipe's bf16-moment AdamW, and learned routing: a training recipe rather
  than a throughput one.

  Every LatentMoE layer keeps the flavor's quantile-balanced sigmoid router,
  whose expert bias the K3 model spec updates before each optimizer step
  (``register_moe_quantile_balancing_hook`` hangs off the optimizer
  container, so it runs the same under DistMuon as under AdamW). Routing is
  not forced. Ring-of-Experts keeps a capacity factor, from the environment
  variable ``K3_EP_CF`` (default 1.25; ``none`` is drop-free); the trainer
  logs dropped routes per step whenever the capacity is bounded.
  """
  cfg = graph_trainer_kimi_k3_full93_e896()
  # full93 swaps in the plain router for forced routing; restore the
  # flavor's quantile-balanced one.
  flavor_layers = graph_trainer_model_registry("Kimi-K3").model.layers
  for layer, flavor_layer in zip(cfg.model_spec.model.layers, flavor_layers):
    if layer.moe is not None:
      layer.moe = dataclasses.replace(layer.moe, router=flavor_layer.moe.router)
  cf = os.environ.get("K3_EP_CF", "1.25")
  cf = None if cf == "none" else float(cf)
  cfg.override.imports = [
      (imp[0], {**imp[1], "ep_capacity_factor": cf})
      if isinstance(imp, tuple) and imp[0].endswith(".tpu_latent_moe")
      else imp
      for imp in cfg.override.imports
  ]
  cfg.debug.moe_force_load_balance = False
  cfg.optimizer = _k3_dist_muon_optimizer(cfg.model_spec.model)
  return cfg
