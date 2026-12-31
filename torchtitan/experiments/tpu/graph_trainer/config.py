# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Configuration and validation owned by TPU GraphTrainer."""

import dataclasses
import logging
from dataclasses import dataclass, field
from typing import Any, Literal, TYPE_CHECKING

from torch import nn
from torchtitan.experiments.graph_trainer.configs import (
    GraphTrainerCompileConfig,
    GraphTrainerMemoryPolicy,
)
from torchtitan.experiments.tpu.graph_trainer.graph_split_options import (
    check_deferred_rs_pin_options,
    check_prefetch_pin_options,
)
from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
    with_tpu_stacked_layers,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    set_native_all_gather_dim,
)
from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
    SCAN_ONLY_SAVE_REGIONS,
    SCAN_SAVE_REGIONS,
)
from torchtitan.experiments.tpu.graph_trainer.scan_guards import (
    check_scan_parallelism,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_host_offload import SAVED_CARRY
from torchtitan.experiments.tpu.graph_trainer.tpu_memory_policy import (
    resolve_save_regions,
)
from torchtitan.experiments.tpu.components.layer_loop import builds_layer_loop
from torchtitan.experiments.tpu.components.remat_regions import LAYER_OUTPUT

from torchtitan.experiments.tpu.tpu_job_config import (
    sync_compile_components,
    TPUTrainerConfig,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
  from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
      TpuGraphTrainer,
  )


GraphTrainerFSDPBarrierPolicy = Literal["none", "prefetch", "interleave"]
BackwardPartitionMode = Literal["none", "by_layer", "fsdp_pipeline"]
PipelinedCollective = Literal["ag", "rs"]
DualScPinOp = Literal["ag", "rs", "ep_rs", "efsdp_rs"]
DualScLayoutPin = Literal["off", "outer", "both"]
# This extends TPUTrainer's optimizer_compile modes with joint-graph execution.
TpuGraphTrainerOptimizerCompileMode = Literal[
    "eager", "separate_graph", "in_graph"
]
# These policies are registered by TPU-only modules, so keep their CLI/config
# type out of the shared GraphTrainer policy Literal.
TpuGraphTrainerMemoryPolicy = Literal[
    "none",
    "default",
    "full",
    "eager",
    "min_cut",
    "sac_and_offload",
    "sac_and_paged_stash",
    "full_and_offload",
    "full_and_scan_offload",
    "tpu_selective",
    "tpu_selective_and_offload",
]


@dataclass(kw_only=True, slots=True)
class DualSparseCoreConfig:
  """Pin EP and FSDP collectives to separate TPU v7x SparseCores in StableHLO.

  Disabled by default. When ``enabled`` is true, the post-lowering MLIR pass in
  ``graph_trainer/mlir_passes/dual_sc_collectives.py`` outlines qualifying
  ``stablehlo.all_gather`` and ``stablehlo.reduce_scatter`` ops into private
  functions called with ``_xla_compute_type = "sparseoffload"`` so XLA pins
  EP collectives to SparseCore 0 (``SC0``) and FSDP collectives to SparseCore 1
  (``SC1``).

  EP collectives are identified by their replica groups: when meshes are
  registered, a collective of size ``ep_group_size`` is pinned to SC0 only if
  its groups are the ``ep``-axis groups. Expert-FSDP collectives of the same
  size (e.g. ``ep=16, efsdp=16``) then go to SC1 if that size is an FSDP group
  size (see ``fsdp_group_sizes_auto``), and stay unpinned otherwise.
  """

  enabled: bool = False
  # EP collective replica-group size pinned to SC0. If no EP mesh is registered
  # (or replica groups cannot be read), any collective of this size is EP, even
  # if the size is also in ``fsdp_group_sizes``.
  ep_group_size: int = 16
  # FSDP collective replica-group sizes pinned to SC1.
  fsdp_group_sizes: tuple[int, ...] = (8, 32, 64, 128)
  # Derive FSDP group sizes ``{efsdp, dp_shard, world}`` from the registered
  # meshes instead of ``fsdp_group_sizes`` (which remains the fallback).
  fsdp_group_sizes_auto: bool = False
  # Minimum tensor byte size (max of input/output) eligible for SC0/SC1 pinning.
  min_bytes: int = 256 * 1024
  # Pin only ``bf16`` collectives, leaving small/unaligned ``f32``/``s32``
  # collectives untouched (unless ``offload_small_ep_rs`` is enabled).
  only_bf16: bool = True
  # Which collectives to pin: ``"ag"`` (all-gather), ``"rs"`` (all
  # reduce-scatters), ``"ep_rs"`` (EP reduce-scatters on SC0 only, leaving
  # FSDP reduce-scatters unpinned across both SparseCores), and/or
  # ``"efsdp_rs"`` (non-EP reduce-scatters whose group is as wide as the
  # expert-FSDP axis, on SC1: the expert weight-gradient reduce-scatters, so
  # they stop queuing behind the token reduce-scatters on SC0). Their call
  # operand and result are pinned row-major (see ``layout_pin``). f32
  # gradients need ``only_bf16=False``.
  pin_ops: tuple[DualScPinOp, ...] = ("ag", "rs")
  # Offload small (< ``min_bytes``) ``f32`` EP reduce-scatters (e.g. router
  # score gradients) asynchronously onto SparseCore with mutable core_ids
  # ``[0, 1]`` so XLA does not fall back to a synchronous TensorCore barrier.
  offload_small_ep_rs: bool = False
  # Pin row-major layouts around outlined collectives with
  # ``stablehlo.custom_call @LayoutConstraint`` so XLA does not insert relayout
  # copies at the SparseCore call boundary: ``"outer"`` wraps the call operand
  # and result, ``"both"`` also the collective inside the helper. Applies only
  # to bf16 tensors of rank >= 3 with ``shape[-1] % 128 == 0``,
  # ``shape[-2] % 8 == 0`` and all dims before the collective dim equal to 1.
  layout_pin: DualScLayoutPin = "off"
  # Minimum tensor byte size (max of input/output) for ``layout_pin``.
  layout_pin_min_bytes: int = 2 * 1024 * 1024


@dataclass(kw_only=True, slots=True)
class GraphSplitterConfig:
  """Partition a joint forward/backward trace into TPU executables.

  Splitting is disabled by default. When ``enabled`` is false, no split is
  performed, although the remaining fields are still validated. When enabled
  with ``backward_partition_mode='none'``, GraphSplitter still makes separate
  top-level forward and backward executables; the mode only controls finer
  subdivision of the backward executable.

  ``GraphSplitterConfig()`` performs no split because ``enabled`` defaults to
  false. Enabling it with all other defaults produces one forward executable
  and one backward executable. ``backward_partition_mode='by_layer'`` or
  ``'fsdp_pipeline'`` additionally partitions backward, using
  ``backward_layers_per_executable`` as the grouping size.

  The explicit ``enabled`` switch keeps all splitter options on one stable CLI
  path. Making this config optional would instead require selecting a Tyro union
  subcommand before setting any of its fields.

  Layerwise remat barriers may run before splitting and can still help inside
  a child containing multiple layers. ``fsdp_barrier_policy`` is rejected with
  GraphSplitter: it moves collectives across layers on the complete graph and
  is not yet aware of the later executable boundaries.
  """

  enabled: bool = False
  # Maximum number of complete transformer layers assigned to one forward
  # executable. -1 keeps forward as one executable.
  forward_layers_per_executable: int = -1
  # Assign non-layer work before the first transformer layer to its own partition.
  forward_isolate_prefix: bool = False
  # Issue each forward parameter all-gather (FSDP/expert-FSDP weights) in the
  # forward executable before the one that reads it, so the previous
  # executable's compute hides it. Holds one executable's gathered weights
  # across the boundary. Needs ``forward_layers_per_executable`` > 0.
  forward_prefetch_parameter_gathers: bool = False
  # Opt-in (default None: off). When set to a fraction in (0, 1), join the
  # waits of the prefetched forward parameter gathers (already hoisted to the
  # start of their executable) with a pivot compute node via an optimization
  # barrier, so XLA must finish them before anything that reads the pivot
  # instead of scheduling them freely. The pivot sits at this fraction of the
  # eligible compute nodes after the hoisted collectives, by FX node count
  # (views, getitems and collectives are not counted), not at a fraction of
  # compute time. Needs ``compile.graph_split.enabled`` and
  # ``forward_prefetch_parameter_gathers``. Scheduling only; values are
  # unchanged.
  forward_prefetch_pin_fraction: float | None = None
  # Backward subdivision applied after the top-level forward/backward split.
  # ``by_layer`` groups adjacent layer backward computations and co-locates any
  # attributable FSDP collective chains with their layer. ``fsdp_pipeline``
  # instead moves each layer's AG earlier and RS later to form overlap stages.
  backward_partition_mode: BackwardPartitionMode = "none"
  # Maximum number of complete transformer layers assigned to one backward
  # executable. Grouping layers widens the compiler scheduling window without
  # changing activation-checkpoint boundaries.
  backward_layers_per_executable: int = 1
  # ``fsdp_pipeline`` only, opt-in (default None: off): when set to a fraction
  # in (0, 1), hoist the launches of gradient reductions deferred to a later
  # backward executable than their layer to the start of that executable
  # (after any gathers its own layers read) and join their waits with a pivot
  # compute node via an optimization barrier. The pivot sits at this fraction
  # of the eligible compute nodes after the hoisted collectives, by FX node
  # count (views, getitems and collectives are not counted). The barrier
  # bounds when each reduction must finish, so it overlaps backward compute
  # instead of forming a serial tail at executable exit; its input buffer can
  # be freed early only when it is a donated internal split buffer
  # (``donate_internal_buffers``). Reductions kept in their layer's executable
  # are not pinned. Scheduling only; values are unchanged.
  backward_pin_deferred_rs_fraction: float | None = None
  # Positive value restricts ``backward_pin_deferred_rs_fraction`` to gradient
  # reductions whose collective input buffer (after any dtype cast) is at most
  # this many bytes (for example, pinning small dense FSDP reductions without
  # pinning large expert dW reductions). A reduction whose input has no static
  # size is treated as exceeding the cap. Applies only with
  # ``backward_pin_deferred_rs_fraction``.
  backward_pin_deferred_rs_max_bytes: int = 0
  # Reuse dead internal split-boundary buffers through XLA input donation.
  # Without it, every executable queued ahead of the device reserves fresh
  # HBM for its outputs at enqueue time. TorchTPU includes donation in its
  # compilation cache key (torch_tpu#3614 is fixed). Original graph inputs
  # and forward-saved tensors are never candidates. Keep the opt-out for
  # diagnostics.
  donate_internal_buffers: bool = True
  # Number of complete backward child executables by which to advance each H2D
  # reload pair relative to its first consumer.
  cpu_offload_prefetch_executables: int = 0
  # Join each layer's gathered MoE weights (FSDP all-gathers under ``moe``)
  # with its Splash attention output in an optimization barrier, so they
  # finish while attention runs instead of queueing on the SparseCore behind
  # the routed-token gathers. Values are unchanged. Applies to layers that
  # have both an MoE and Splash; raises if no layer does.
  expert_all_gathers_under_splash: bool = False
  # With ``expert_all_gathers_under_splash`` only: also join the expert
  # all-gathers of layers without Splash (Qwen3.5 GatedDeltaNet layers) with
  # their Tokamax GDN forward output. Rejected without
  # ``expert_all_gathers_under_splash``.
  expert_all_gathers_under_gdn: bool = False
  # ``fsdp_pipeline`` only: which collectives move to the neighbouring
  # executables, parameter all-gathers ("ag") and/or gradient reductions
  # ("rs"). The rest stay with their layer, as in ``by_layer``. ``None``
  # moves both. Rejected with any other mode, and when empty.
  pipeline_kinds: tuple[PipelinedCollective, ...] | None = None


@dataclass(kw_only=True, slots=True)
class TpuGraphTrainerCompileConfig(GraphTrainerCompileConfig):
  """Compilation and graph-transformation policy for TPU GraphTrainer.

  ``mode='aot_fx_trace'`` captures model, loss, and backward jointly regardless
  of ``components``. The inherited ``components`` field still controls ordinary
  component-level ``torch.compile`` wrapping; TPU recipes therefore omit
  ``"loss"`` unless a separately compiled loss is intentional.
  """

  # Fork: the TPU compile config carries knobs that apply even when
  # torch.compile is off; upstream removed ``CompileConfig.enable`` in
  # ec953b36 and uses ``compile is None`` instead.
  # TODO: move the TPU graph-trainer controls (pass_pipeline, memory_policy,
  # optimizer_compile, compile_grad_norm, use_scan_layers, graph_split) out of
  # this config so it can follow upstream's `compile=None` convention, then
  # drop `enable`, `enabled_components` and the enable/components sync and
  # validation.
  enable: bool = False
  # Upstream #4895 removed ``CompileConfig`` (and with it the ``components``
  # / ``backend`` fields GraphTrainerCompileConfig inherited); the TPU graph
  # trainer still keys its compile policy off them.
  enable_async_tensor_parallel: bool = False
  components: list[str] = field(default_factory=lambda: ["model", "loss"])
  # ``LocalCompileConfig.regions`` counterpart: the inductor-compiled regions
  # (gated RMSNorm, loss) have no TPU lowering, so none are bound.
  regions: list[str] = field(default_factory=list)
  mode: str = "aot_fx_trace"
  backend: str = "tpu"
  pass_pipeline: str = "tpu"
  memory_policy: TpuGraphTrainerMemoryPolicy = "default"
  # ``tpu_selective`` and ``tpu_selective_and_offload`` only: full recompute,
  # except these save regions, whose values are saved for backward in every
  # layer: "moe.routing", "attention.inner_attention", "feed_forward.w2" and
  # "gated_delta" (Tokamax KDA/GDN forward outputs and residuals; see
  # ``experiments/tpu/components/remat_regions.py`` and
  # ``tpu_memory_policy.SAVE_REGIONS``).
  save_regions: tuple[str, ...] = ()
  # ``tpu_selective`` and ``tpu_selective_and_offload`` only: save regions to
  # save only in their last N transformer layers, which backward reaches
  # first. List each region here or in save_regions, not both. Example:
  # {"attention.inner_attention": 4}, or on the CLI
  # --compile.save-last-n-layers attention.inner_attention 4
  save_last_n_layers: dict[str, int] = field(default_factory=dict)
  # ``full_and_scan_offload`` and ``tpu_selective_and_offload`` with scan only:
  # the scan saves to keep on host, by name. "layer_input" is the saved layer
  # input; a save region (also listed in save_regions) is its saved values.
  # Example: --compile.scan-offload layer_input attention.inner_attention
  scan_offload: tuple[str, ...] = (SAVED_CARRY,)
  # With scan_offload: skip host-offloading non-carry saved stacks smaller than
  # this many bytes (e.g. small Splash LSE buffers). 0 offloads all matching
  # saves regardless of size.
  scan_offload_min_bytes: int = 0
  # With scan_offload including "layer_output": keep the final saved
  # layer_output in each multi-layer scan body in HBM rather than offloading it.
  scan_offload_skip_last_layer_output: bool = False
  # Execute optimizer.step eagerly, in a separate compiled FX graph, or inside
  # the joint forward/loss/backward graph.
  optimizer_compile: TpuGraphTrainerOptimizerCompileMode = "eager"
  # Compile the DTensor-aware global gradient norm as a separate static graph.
  compile_grad_norm: bool = False
  # Stack decoder-layer parameters and execute the layers with one scan.
  # Checkpoint keys remain per-layer; optimizer checkpoint names change, so a
  # run cannot resume across a flip of this flag.
  # https://github.com/google-pytorch/torchtitan/issues/21
  use_scan_layers: bool = False
  # With use_scan_layers: run the decoder layers as consecutive scans of these
  # many layers, each with its own stacks, for models whose layers are not all
  # the same shape, e.g. (3, 58) for DeepSeek-V3 671B's dense then MoE layers.
  # Empty: one scan over every layer. Optimizer state is keyed by these stacks,
  # so a run resumes only under the same lengths; other lengths fail at load.
  # Model checkpoints load either way.
  scan_segment_lengths: tuple[int, ...] = ()
  # Gradients to reduce-scatter one layer late, so the reduce-scatter
  # overlaps the next layer's backward instead of running after its own.
  # Example: "moe.routed_experts.inner_experts.w2_EFD". Empty: off.
  # Measured on DeepSeek-V3 671B, 256 chips, with these reduce-scatters
  # pinned to a SparseCore (dual_sc_collectives.pin_ops "efsdp_rs"):
  # -6.0% step time, +10.5 GiB peak HBM. Without the pin it was slower.
  # Needs a period-1 scan, one shard axis, no replicate axis, no FP8 gathers.
  scan_deferred_grad_reduce: tuple[str, ...] = ()
  # Make each layer's local parameter gradients a dependency of the next
  # layer's recomputation. This prevents XLA from starting the next layer and
  # retaining both layers' recompute workspaces at once. It can lower peak HBM
  # for an unsplit or multi-layer executable, but can reduce scheduling freedom;
  # a one-layer GraphSplitter child already supplies the same lifetime boundary.
  # ``memory_policy`` independently decides what is saved or recomputed, so
  # these barriers do nothing when rematerialization is disabled.
  enable_remat_barriers: bool = False
  # Bound recomputed SimpleFSDP parameter lifetimes and place their collectives
  # near dense backward work. ``prefetch`` permits AG/compute overlap within a
  # bounded window. ``interleave`` additionally makes each next AG wait for the
  # prior RS, reducing HBM at the cost of AG/RS concurrency. This requires
  # ``enable_remat_barriers`` and is not yet partition-aware, so it cannot be
  # combined with GraphSplitter.
  fsdp_barrier_policy: GraphTrainerFSDPBarrierPolicy = "none"
  # Release layer L's recomputed parameters at backward layer L+N.
  fsdp_barrier_prefetch_distance: int = 1
  graph_split: GraphSplitterConfig = field(default_factory=GraphSplitterConfig)
  # Lower selected FSDP gradient reduce-scatters as all-reduce plus rank-local
  # slice. Patterns match parameter FQNs; an empty tuple disables the rewrite.
  fsdp_allreduce_slice_parameter_patterns: tuple[str, ...] = ()
  fsdp_allreduce_slice_max_input_bytes: int = 0
  # With scan: in each scan body, bundle each layer's gradient reduce-scatters
  # whose input is at most this many bytes into one reduce-scatter. 0 disables.
  scan_bucket_reduce_scatter_max_input_bytes: int = 0
  # With the above: split a layer's bucket into buckets of at most this many
  # bytes; 0 = one bucket. 512 MiB keeps a Qwen3.5-397B layer's dense grads
  # (256 MiB in bf16) in one bucket and bounds the extra buffer for bigger ones.
  scan_bucket_reduce_scatter_max_bucket_bytes: int = 512 * 1024**2
  # With the above: gradients whose per-rank chunk has at most this many
  # elements (norms, biases, small per-head parameters) go to one dense
  # all-reduce bucket per layer instead of the reduce-scatter bucket, where each
  # rank's chunk would take a whole padded 1024-element row. 0 disables.
  scan_bucket_reduce_scatter_dense_max_chunk_elems: int = 0
  # Accumulate microbatch gradients with one grouped ``torch._foreach_add_``
  # per dtype/device instead of one add per parameter.
  foreach_grad_accum: bool = False
  # ``tpu_selective_and_offload`` without scan only (experimental): offload the
  # saved values of this many GatedDeltaNet layers not kept in HBM to CPU host
  # RAM (evenly spaced). Slower than keeping them in HBM in measured runs.
  offload_gdn_layers: int = 0
  # With scan: in each scan body (fwd + bwd), bundle each layer's small weight
  # all-gathers whose gathered output is at most this many bytes. 0 disables.
  scan_bucket_all_gather_max_output_bytes: int = 0
  # With the above: split a layer's all-gather bucket into buckets of at most
  # this many gathered bytes; 0 = one bucket.
  scan_bucket_all_gather_max_bucket_bytes: int = 512 * 1024**2
  # ``aot_fx_trace`` only: how many distinct step input signatures (pytree
  # structure plus tensor shapes / dtypes and non-tensor values) to trace,
  # compile and keep. XLA compiles static shapes, so each signature is its own
  # executable. 1 keeps single-shape behavior and rejects a new shape; callers
  # with a few shape buckets (e.g. RL micro-batch lengths) raise it. Non-tensor
  # input values count too: each distinct value is a separate graph. Each new
  # signature is traced and compiled lazily at the first step that needs it,
  # so that step stalls for a full trace + XLA compile, and a cap that is too
  # low fails only when that signature first appears.
  # With optimizer_compile='in_graph', each traced shape recompiles the
  # optimizer; prefer 'separate_graph' for many shapes.
  # TODO: optionally warm the cache at init from caller-provided example inputs
  # (see TpuGraphTrainer._select_active_trace).
  max_traced_shapes: int = 1
  # With scan: join each layer's MoE expert weight all-gathers with its
  # preceding GDN/Splash output via an optimization barrier so the gathers
  # overlap with attention/GDN compute.
  scan_expert_all_gathers_under_attn: bool = False
  # With the above: also anchor expert weight all-gathers under GDN/Splash
  # backward outputs inside backward scan bodies.
  scan_expert_all_gathers_under_attn_bwd: bool = False
  # With the above: minimum gathered tensor size in bytes used as a fallback
  # when scan-body functional_call omits `.moe.` module FQN metadata.
  scan_expert_all_gathers_under_attn_min_bytes: int = 128 * 1024**2
  # Fold cross-microbatch / cross-chunk `gmm_v2_swiglu` dW13 gradient adds into
  # `tgmm_v2(..., partial_sum=...)` in backward (top-level and scan bodies).
  fuse_tgmm_v2_dw_accum: bool = False
  # With scan: the backward scan body gathers the next layer's weights and
  # carries them to the next step, so each gather overlaps a whole layer's
  # backward instead of stalling the start of the body. Costs one more layer
  # of gathered weights in HBM.
  scan_backward_weight_prefetch: bool = False
  # The same for the forward scan body, whose MLA weight gathers otherwise
  # stall its start. Costs one more layer of gathered weights in HBM. With
  # scan_expert_all_gathers_under_attn, the expert gathers it moves leave
  # that pass's barrier and start a layer earlier instead.
  scan_forward_weight_prefetch: bool = False
  # With scan_forward_weight_prefetch / scan_backward_weight_prefetch: allow
  # functionalized `*_copy` view ops (`aten::view_copy`, `aten::permute_copy`,
  # etc.) inside weight gather chains so row-folded (`_fold_rows`) and
  # `gather_dim > 0` (`_movedim_all_gather_tensor`) weights (e.g. `wo`,
  # `wq_a`, `wkv_a`, `shared_w2`, `dense_ffn.w2`) are prefetched too.
  scan_weight_prefetch_include_copy_views: bool = False
  # With scan_forward_weight_prefetch / scan_backward_weight_prefetch: when
  # > 0, also prefetch 1-D weight gathers whose gathered output is at least
  # this many bytes (e.g. 3.5 MiB flattened `router.gate`), while still
  # skipping tiny synchronous 1-D norm all-reduces (< 1 MiB). 0 skips all 1-D.
  scan_weight_prefetch_min_1d_bytes: int = 0
  # Drop the 2-microbatch MoE pipeline's forward tie barriers where the
  # backward scan body recomputes them (keeps the forward ties and the
  # backward mirror ties), so a recomputed token gather can finish at its
  # first use. Needs scan_moe_pipeline=3 and scan_moe_pipeline_barriers >= 1.
  # Scheduling only; values are unchanged.
  scan_backward_drop_pipeline_ties: bool = False
  # With the above: a dropped tie's value that a token all-gather reads (the
  # dispatch's local shard) keeps its own single-operand barrier, which keeps
  # the shard's layout (no full-size layout copy after each gather at 4
  # sequences/core). Scheduling and layout only; values are unchanged.
  scan_backward_drop_pipeline_ties_fence_gather_inputs: bool = False
  # With scan and EP: split each layer's MoE into 2 microbatches so one's expert
  # dispatch overlaps the other's compute. 0 off; 1 on; 2 also splits each
  # microbatch in 2; 3 Ring-of-Experts only, pure-SparseCore dispatch stages in
  # parallel with pure-TensorCore compute stages. Layers it does not fit run
  # unpipelined.
  scan_moe_pipeline: int = 0
  # With scan_moe_pipeline: optimization barriers that keep the 2 microbatches'
  # stages in order. 0 none; 1 forward only; 2 forward and backward.
  scan_moe_pipeline_barriers: int = 0
  # With scan: carry microbatch 1's MoE combine reduce-scatter across scanned
  # layer boundaries so it overlaps with the next layer's microbatch 0
  # attention/router/shared block. Requires ``--compile.use-scan-layers``,
  # ``compile.scan_moe_pipeline=3`` (pure-SC/TC mode),
  # ``compile.enable_passes=True`` (without disabling
  # ``tag_with_memory_policy_pass``),
  # ``compile.memory_policy='tpu_selective_and_offload'``, and
  # ``'layer_output'`` in both ``compile.save_regions`` and
  # ``compile.scan_offload`` (so saved ``layer_output`` tensors are offloaded
  # to host instead of retaining carried partials in HBM).
  scan_moe_cross_layer: bool = False
  # With scan: gather and reduce-scatter aligned 3-D+ TPU tensors on a non-zero
  # dim with TorchTPU's native tpu::_all_gather_dim / _reduce_scatter_dim
  # instead of a transpose around a dim-0 collective (see scan_fsdp).
  scan_native_all_gather_dim: bool = False
  # With scan: rewrite single-consumer `add(bf16, bf16) -> view* -> cast(f32)`
  # gradient-output chains (whose cast reaches scan output solely through
  # layout, cast, and FSDP collective ops, covering parameter gradients and any
  # FP32 gradient carry while skipping recomputed forward activations such as
  # RMSNorm residual upcasts) into `add(cast(view*(a)), cast(view*(b)))` so
  # 2-microbatch gradient sums accumulate in FP32 and fuse in XLA. Complementary
  # to `fuse_tgmm_v2_dw_accum`: when both are enabled, `fuse_tgmm_v2_dw_accum`
  # folds `gmm_v2_swiglu` dW13 adds into `tgmm_v2(..., partial_sum=...)` first
  # and this pass rewrites the remaining gradient adds (`dW2`, dense, shared).
  scan_fuse_fp32_grad_accum: bool = False
  # With use_scan_layers: replicate stacked 1D parameters (e.g. RMSNorm
  # weights `[L, D]`) across FSDP ranks and hoist their backward gradient
  # all-reduce outside the scan loop so norm grads become one `[L, D]`
  # all-reduce after the scan instead of per-layer collectives inside the
  # scan body. Flattened 2D/3D stacks (e.g. router gates) are excluded via
  # ``holder.layer_shapes``.
  scan_replicate_1d_params: bool = False
  # Explicit Dual-SparseCore collective pinning MLIR pass (TPU v7x).
  dual_sc_collectives: DualSparseCoreConfig = field(
      default_factory=DualSparseCoreConfig
  )
  # During step 1, run Lineage's max-async-overlap XLA post-scheduler pass
  # (``graph_trainer/mlir_passes/post_sched_pass.py``) on each step module with
  # a loop issuing async collectives: it moves each async start as early and
  # each done as late as the schedule allows.
  max_async_overlap: bool = False
  # With the above: only modules whose name contains one of these substrings.
  # Empty: every such module.
  max_async_overlap_modules: tuple[str, ...] = ()
  # ``components`` to restore when ``enable`` is set; maintained by
  # ``sync_compile_components``, not a user option.
  enabled_components: list[str] | None = None
  # Last synchronized ``(optimizer_compile, trace_optimizer_step)`` values so
  # subsequent ``__post_init__`` runs (e.g. after CLI override mutation) know
  # which field changed.
  _synced_optimizer_compile: str | None = field(
      default=None, init=False, repr=False, compare=False
  )
  _synced_trace_optimizer_step: bool | None = field(
      default=None, init=False, repr=False, compare=False
  )

  def apply(self) -> None:
    """No-op matching LocalCompileConfig; TPU lowers without inductor regions."""

  def apply_model_compile(
      self, model: Any, *, parallelism_context: Any = None
  ) -> None:
    """Applies block-level ``torch.compile`` when enabled for ``"model"``."""
    from torchtitan.experiments.tpu.components.compile import apply_compile  # pylint: disable=g-import-not-at-top

    apply_compile(
        model,
        compile_config=self,
        parallelism_context=parallelism_context,
    )

  def sync_optimizer_compile(self) -> None:
    """Keeps ``optimizer_compile`` and ``trace_optimizer_step`` synchronized."""
    if self._synced_optimizer_compile is None:
      if (
          self.optimizer_compile == "separate_graph"
          and self.trace_optimizer_step
      ):
        raise ValueError(
            "compile.trace_optimizer_step=True cannot be combined with "
            "compile.optimizer_compile='separate_graph'."
        )
      if self.optimizer_compile == "in_graph":
        self.trace_optimizer_step = True
      elif self.trace_optimizer_step:
        self.optimizer_compile = "in_graph"
    else:
      opt_changed = self.optimizer_compile != self._synced_optimizer_compile
      trace_changed = (
          self.trace_optimizer_step != self._synced_trace_optimizer_step
      )
      if opt_changed and not trace_changed:
        self.trace_optimizer_step = self.optimizer_compile == "in_graph"
      elif trace_changed and not opt_changed:
        if self.trace_optimizer_step:
          self.optimizer_compile = "in_graph"
        elif self.optimizer_compile == "in_graph":
          self.optimizer_compile = "eager"
      elif opt_changed and trace_changed:
        if (self.optimizer_compile == "in_graph") != bool(
            self.trace_optimizer_step
        ):
          raise ValueError(
              f"compile.trace_optimizer_step={self.trace_optimizer_step} "
              "cannot be combined with "
              f"compile.optimizer_compile={self.optimizer_compile!r}."
          )
    self._synced_optimizer_compile = self.optimizer_compile
    self._synced_trace_optimizer_step = self.trace_optimizer_step

  def __post_init__(self) -> None:
    post_init = getattr(
        super(TpuGraphTrainerCompileConfig, self), "__post_init__", None
    )
    if post_init is not None:
      post_init()
    unknown = [c for c in self.components if c not in ("model", "loss")]
    if unknown:
      raise ValueError(
          f"Unknown compile.components entries {unknown}; "
          "allowed values are ['loss', 'model']"
      )
    if self.scan_weight_prefetch_min_1d_bytes < 0:
      raise ValueError(
          "compile.scan_weight_prefetch_min_1d_bytes must be >= 0, got "
          f"{self.scan_weight_prefetch_min_1d_bytes}"
      )
    # Upstream consumers read "compile is not None and <component> in
    # components"; keep the fork's explicit switch consistent with that.
    sync_compile_components(self)
    # Keep TPU's optimizer_compile="in_graph" and upstream's
    # trace_optimizer_step (#5626) synchronized.
    self.sync_optimizer_compile()


def _validate_dual_sc_collectives(config: "TpuGraphTrainer.Config") -> None:
  dual_sc = config.compile.dual_sc_collectives
  if dual_sc.ep_group_size < 2:
    raise ValueError(
        "compile.dual_sc_collectives.ep_group_size must be >= 2, got "
        f"{dual_sc.ep_group_size}"
    )
  if any(s < 2 for s in dual_sc.fsdp_group_sizes):
    raise ValueError(
        "compile.dual_sc_collectives.fsdp_group_sizes entries must be >= 2, "
        f"got {dual_sc.fsdp_group_sizes}"
    )
  if dual_sc.min_bytes < 0:
    raise ValueError(
        "compile.dual_sc_collectives.min_bytes must be >= 0, got "
        f"{dual_sc.min_bytes}"
    )
  valid_ops = {"ag", "rs", "ep_rs", "efsdp_rs"}
  invalid_ops = [op for op in dual_sc.pin_ops if op not in valid_ops]
  if invalid_ops:
    raise ValueError(
        f"Unknown compile.dual_sc_collectives.pin_ops {invalid_ops}; "
        f"expected entries from {sorted(valid_ops)}"
    )
  if len(set(dual_sc.pin_ops)) != len(dual_sc.pin_ops):
    raise ValueError(
        "Duplicate entries in compile.dual_sc_collectives.pin_ops: "
        f"{list(dual_sc.pin_ops)}"
    )
  valid_layout_pins = ("off", "outer", "both")
  if dual_sc.layout_pin not in valid_layout_pins:
    raise ValueError(
        "Unknown compile.dual_sc_collectives.layout_pin "
        f"{dual_sc.layout_pin!r}; expected one of {list(valid_layout_pins)}"
    )
  if dual_sc.layout_pin_min_bytes < 0:
    raise ValueError(
        "compile.dual_sc_collectives.layout_pin_min_bytes must be >= 0, got "
        f"{dual_sc.layout_pin_min_bytes}"
    )
  if not dual_sc.enabled:
    return
  if not dual_sc.pin_ops and not dual_sc.offload_small_ep_rs:
    raise ValueError(
        "compile.dual_sc_collectives.enabled requires non-empty pin_ops "
        "or offload_small_ep_rs=True"
    )
  if config.compile.graph_split.enabled:
    raise ValueError(
        "compile.dual_sc_collectives.enabled is not yet supported with "
        "compile.graph_split.enabled"
    )


def _validate_fsdp_allreduce_slice(config: "TpuGraphTrainer.Config") -> None:
  patterns = config.compile.fsdp_allreduce_slice_parameter_patterns
  if not patterns:
    return

  if config.compile.fsdp_allreduce_slice_max_input_bytes <= 0:
    raise ValueError(
        "fsdp all-reduce-plus-slice requires a positive maximum input size"
    )

  parallelism = config.parallelism
  if not parallelism.use_simple_fsdp:
    raise ValueError("fsdp all-reduce-plus-slice requires SimpleFSDP")
  if (
      parallelism.data_parallel_replicate_degree != 1
      or parallelism.data_parallel_shard_degree != -1
      or parallelism.tensor_parallel_degree != 1
      or parallelism.context_parallel_degree != 1
      or parallelism.pipeline_parallel_degree != 1
      or parallelism.expert_parallel_degree != 1
  ):
    raise ValueError(
        "fsdp all-reduce-plus-slice currently requires full-world FSDP "
        "with DP-replicate/TP/CP/PP/EP degrees all equal to 1"
    )

def _validate_max_traced_shapes(config: "TpuGraphTrainer.Config") -> None:
  compile_config = config.compile
  if compile_config.max_traced_shapes < 1:
    raise ValueError(
        "compile.max_traced_shapes must be >= 1, got "
        f"{compile_config.max_traced_shapes}"
    )
  if compile_config.precompile_artifact_dir and compile_config.max_traced_shapes > 1:
    # TODO: allow this once a precompile artifact records the input signature
    # it was traced for, so each cache miss loads only a matching artifact and
    # traces other signatures in-process (google-pytorch/torchtitan#335). Then
    # store one artifact per trace cache key, plus the compiled TPU executable,
    # so restarts skip the XLA compile as well.
    raise ValueError(
        "compile.max_traced_shapes > 1 does not support "
        "compile.precompile_artifact_dir"
    )


def validate_graph_split_pin_options(graph_split: GraphSplitterConfig) -> None:
  """Validates the opt-in barrier pin options of ``GraphSplitterConfig``.

  The value checks are shared with the split pass entry points through
  ``graph_split_options``. A pin fraction is rejected when graph split is off,
  where it would have no effect.
  """
  prefix = "compile.graph_split."
  fwd_pin = graph_split.forward_prefetch_pin_fraction
  bwd_pin = graph_split.backward_pin_deferred_rs_fraction
  for name, value in (
      ("forward_prefetch_pin_fraction", fwd_pin),
      ("backward_pin_deferred_rs_fraction", bwd_pin),
  ):
    if value is not None and not graph_split.enabled:
      raise ValueError(f"{prefix}{name} requires {prefix}enabled")
  if fwd_pin is not None and graph_split.forward_layers_per_executable < 1:
    raise ValueError(
        f"{prefix}forward_prefetch_pin_fraction requires "
        f"{prefix}forward_layers_per_executable > 0"
    )
  check_prefetch_pin_options(
      fwd_pin,
      prefetch_parameter_gathers=(
          graph_split.forward_prefetch_parameter_gathers
      ),
      fraction_name=f"{prefix}forward_prefetch_pin_fraction",
      prefetch_name=f"{prefix}forward_prefetch_parameter_gathers",
  )
  if bwd_pin is not None:
    if graph_split.backward_partition_mode != "fsdp_pipeline":
      raise ValueError(
          f"{prefix}backward_pin_deferred_rs_fraction requires "
          f"{prefix}backward_partition_mode='fsdp_pipeline'"
      )
    if (
        graph_split.pipeline_kinds is not None
        and "rs" not in graph_split.pipeline_kinds
    ):
      raise ValueError(
          f"{prefix}backward_pin_deferred_rs_fraction requires "
          f"'rs' in {prefix}pipeline_kinds"
      )
  check_deferred_rs_pin_options(
      bwd_pin,
      graph_split.backward_pin_deferred_rs_max_bytes,
      fraction_name=f"{prefix}backward_pin_deferred_rs_fraction",
      bytes_name=f"{prefix}backward_pin_deferred_rs_max_bytes",
  )


def _validate_graph_split(config: "TpuGraphTrainer.Config") -> None:
  graph_split = config.compile.graph_split
  # Knobs that would leave the split unchanged are rejected, so a sweep cannot
  # record a no-op arm as a real result.
  if (
      graph_split.expert_all_gathers_under_gdn
      and not graph_split.expert_all_gathers_under_splash
  ):
    raise ValueError(
        "compile.graph_split.expert_all_gathers_under_gdn requires "
        "compile.graph_split.expert_all_gathers_under_splash"
    )
  validate_graph_split_pin_options(graph_split)
  kinds = graph_split.pipeline_kinds
  if kinds is None:
    return
  if graph_split.backward_partition_mode != "fsdp_pipeline":
    raise ValueError(
        "compile.graph_split.pipeline_kinds applies only to "
        "backward_partition_mode='fsdp_pipeline', got "
        f"{graph_split.backward_partition_mode!r}"
    )
  if not kinds:
    raise ValueError(
        "compile.graph_split.pipeline_kinds is empty, which gives the "
        "by_layer layout; use backward_partition_mode='by_layer'"
    )


def _validate_tpu_selective(config: "TpuGraphTrainer.Config") -> None:
  compile_config = config.compile
  save_regions = compile_config.save_regions
  last_n_layers = compile_config.save_last_n_layers
  policy = compile_config.memory_policy
  if policy not in ("tpu_selective", "tpu_selective_and_offload"):
    if save_regions or last_n_layers:
      raise ValueError(
          "compile.save_regions and compile.save_last_n_layers only apply to "
          "compile.memory_policy='tpu_selective' or "
          "'tpu_selective_and_offload'"
      )
    return
  if compile_config.use_scan_layers:
    # One scan body runs every layer, so a region is saved in all or none.
    unsupported = set(save_regions) - SCAN_SAVE_REGIONS
    if last_n_layers or unsupported:
      raise ValueError(
          "--compile.use-scan-layers supports only "
          "compile.memory_policy='tpu_selective' or "
          "'tpu_selective_and_offload' with "
          f"compile.save_regions from {sorted(SCAN_SAVE_REGIONS)}, and no "
          "compile.save_last_n_layers"
      )
    if len(set(save_regions)) != len(save_regions):
      raise ValueError(f"Duplicate entries in save_regions: {list(save_regions)}.")
    # `resolve_save_regions` checks against the unrolled policy's regions.
    scan_only = set(save_regions) & SCAN_ONLY_SAVE_REGIONS
    save_regions = tuple(r for r in save_regions if r not in scan_only)
    if scan_only and not save_regions:
      return
  resolve_save_regions(save_regions, last_n_layers, policy)


def _validate_offload_gdn_layers(config: "TpuGraphTrainer.Config") -> None:
  compile_config = config.compile
  offload_gdn_layers = compile_config.offload_gdn_layers
  if offload_gdn_layers < 0:
    raise ValueError(
        f"compile.offload_gdn_layers must be >= 0, got {offload_gdn_layers}"
    )
  if offload_gdn_layers and (
      compile_config.memory_policy != "tpu_selective_and_offload"
      or compile_config.use_scan_layers
  ):
    raise ValueError(
        "compile.offload_gdn_layers only applies to "
        "compile.memory_policy='tpu_selective_and_offload' without "
        "--compile.use-scan-layers"
    )


def _validate_scan_offload(config: "TpuGraphTrainer.Config") -> None:
  compile_config = config.compile
  names = compile_config.scan_offload
  min_bytes = compile_config.scan_offload_min_bytes
  skip_last = compile_config.scan_offload_skip_last_layer_output
  if min_bytes < 0:
    raise ValueError("compile.scan_offload_min_bytes must be 0 or positive")
  if not (
      compile_config.use_scan_layers
      and compile_config.memory_policy
      in ("full_and_scan_offload", "tpu_selective_and_offload")
  ):
    if names != (SAVED_CARRY,) or min_bytes != 0 or skip_last:
      raise ValueError(
          "compile.scan_offload only applies with --compile.use-scan-layers "
          "and compile.memory_policy='full_and_scan_offload' or "
          "'tpu_selective_and_offload'"
      )
    return
  # Allow offloading all scan save regions including layer_output.
  known = {SAVED_CARRY, *SCAN_SAVE_REGIONS}
  unknown = [name for name in names if name not in known]
  if unknown or not names or len(set(names)) != len(names):
    raise ValueError(
        f"compile.scan_offload must name each of {sorted(known)} at most "
        f"once, and at least one; got {list(names)}"
    )
  # `_validate_tpu_selective` already rejects save_regions under other policies.
  saved = set(compile_config.save_regions)
  not_saved = [n for n in names if n != SAVED_CARRY and n not in saved]
  if not_saved:
    raise ValueError(
        f"compile.scan_offload names {not_saved}, which are not saved; add "
        "them to compile.save_regions with "
        "memory_policy='tpu_selective_and_offload'"
    )
  if skip_last and LAYER_OUTPUT not in names:
    raise ValueError(
        "compile.scan_offload_skip_last_layer_output requires "
        f"'{LAYER_OUTPUT}' in compile.scan_offload"
    )


def _validate_scan_moe_cross_layer(config: "TpuGraphTrainer.Config") -> None:
  compile_config = config.compile
  if not compile_config.scan_moe_cross_layer:
    return
  if not compile_config.use_scan_layers:
    raise ValueError(
        "compile.scan_moe_cross_layer requires --compile.use-scan-layers"
    )
  if compile_config.scan_moe_pipeline != 3:
    raise ValueError(
        "compile.scan_moe_cross_layer requires compile.scan_moe_pipeline=3 "
        f"(pure-SC/TC mode), got {compile_config.scan_moe_pipeline}"
    )
  if LAYER_OUTPUT not in compile_config.save_regions:
    raise ValueError(
        f"compile.scan_moe_cross_layer requires '{LAYER_OUTPUT}' in "
        "compile.save_regions so backward does not retain carried partial_b "
        "tensors in HBM"
    )
  if not compile_config.enable_passes or (
      "tag_with_memory_policy_pass" in (compile_config.disable_passes or ())
  ):
    raise ValueError(
        "compile.scan_moe_cross_layer requires compile.enable_passes with the "
        "memory-policy pass enabled, so saved layer_output tensors are offloaded"
    )
  if (
      compile_config.memory_policy != "tpu_selective_and_offload"
      or LAYER_OUTPUT not in compile_config.scan_offload
  ):
    raise ValueError(
        "compile.scan_moe_cross_layer requires "
        "compile.memory_policy='tpu_selective_and_offload' and "
        f"'{LAYER_OUTPUT}' in compile.scan_offload (with "
        "compile.scan_offload_min_bytes below the layer_output stack size) "
        "so saved layer_output tensors are offloaded to host"
    )
  if getattr(
      getattr(config, "tpu_config", None),
      "log_required_ep_capacity_factor",
      False,
  ):
    raise ValueError(
        "compile.scan_moe_cross_layer is not compatible with "
        "tpu_config.log_required_ep_capacity_factor"
    )
  if config.model is not None and hasattr(config.model, "traverse"):
    # pylint: disable-next=g-import-not-at-top
    from torchtitan.experiments.tpu.components.grouped_experts import (
        TpuGroupedExperts,
    )

    if any(
        experts.fp8_gather_quantized_weights
        for _, experts, _, _ in config.model.traverse(TpuGroupedExperts.Config)
    ):
      raise ValueError(
          "compile.scan_moe_cross_layer is not compatible with "
          "fp8_gather_quantized_weights=True (prequantized FP8 scan gathers)"
      )


def maybe_use_maxtext_flops(
    train_config: TPUTrainerConfig, graph_config: "TpuGraphTrainer.Config"
) -> None:
  """Carry a recipe's MaxText FLOP accounting into its GraphTrainer config.

  The ``*maxtext*`` recipes put their model config in ``MaxTextQwen3Config``.
  GraphTrainer rebuilds the model config in its own class from the field
  values, which drops that class; this re-applies it.
  """
  model_cfg = getattr(train_config, "model", None)
  if model_cfg is None:
    return
  # Imported here: importing the Qwen3 package also imports its recipes.
  # pylint: disable=g-import-not-at-top
  from torchtitan.experiments.tpu.graph_trainer.qwen3 import with_maxtext_flops
  from torchtitan.experiments.tpu.qwen3.model import MaxTextQwen3Config
  # pylint: enable=g-import-not-at-top

  if isinstance(model_cfg, MaxTextQwen3Config):
    graph_config.model = with_maxtext_flops(graph_config.model)  # type: ignore[arg-type]


def apply_tpu_graph_trainer_model_transforms(
    config: "TpuGraphTrainer.Config",
) -> None:
  """Validate TPU graph options and apply CLI-selected model transforms.

  Recipes construct the final ``TpuGraphTrainer.Config`` before CLI parsing,
  but scan is itself a model-class choice and the CLI value is only known
  afterward. TpuGraphTrainer calls this once, before its base class builds the
  model, so ``compile.use_scan_layers`` can select the scanned model class.
  """
  if config.model is not None:
    from torchtitan.experiments.graph_trainer.common_utils import (  # pylint: disable=g-import-not-at-top
        disable_inplace_wgrad_accum,
    )

    disable_inplace_wgrad_accum(config.model)

  _validate_fsdp_allreduce_slice(config)
  _validate_graph_split(config)
  _validate_max_traced_shapes(config)
  _validate_dual_sc_collectives(config)

  compile_config = config.compile
  if compile_config.pass_pipeline != "tpu":
    raise ValueError("TPU GraphTrainer requires compile.pass_pipeline='tpu'")

  aot_only_options = []
  if compile_config.use_scan_layers:
    aot_only_options.append("compile.use_scan_layers")
  if compile_config.scan_moe_cross_layer:
    aot_only_options.append("compile.scan_moe_cross_layer")
  if compile_config.graph_split.enabled:
    aot_only_options.append("compile.graph_split.enabled")
  if compile_config.dual_sc_collectives.enabled:
    aot_only_options.append("compile.dual_sc_collectives.enabled")
  if compile_config.enable_remat_barriers:
    aot_only_options.append("compile.enable_remat_barriers")
  if compile_config.fsdp_barrier_policy != "none":
    aot_only_options.append("compile.fsdp_barrier_policy")
  if compile_config.fsdp_allreduce_slice_parameter_patterns:
    aot_only_options.append(
        "compile.fsdp_allreduce_slice_parameter_patterns"
    )
  if compile_config.optimizer_compile == "in_graph":
    aot_only_options.append("compile.optimizer_compile='in_graph'")
  if compile_config.mode != "aot_fx_trace" and aot_only_options:
    raise ValueError(
        "TPU joint-graph options require compile.mode='aot_fx_trace': "
        + ", ".join(aot_only_options)
    )
  _validate_scan_moe_cross_layer(config)

  if (
      compile_config.optimizer_compile == "in_graph"
      and compile_config.compile_grad_norm
  ):
    raise ValueError(
        "compile.compile_grad_norm cannot be combined with "
        "compile.optimizer_compile='in_graph'"
    )
  if compile_config.compile_grad_norm and (
      config.parallelism.expert_parallel_degree > 1
      or config.parallelism.pipeline_parallel_degree > 1
  ):
    raise ValueError(
        "compile.compile_grad_norm currently requires EP1 and PP1; pass"
        " --compile.no-compile_grad_norm with"
        " --parallelism.expert_parallel_degree > 1 or"
        " --parallelism.pipeline_parallel_degree > 1"
    )
  if compile_config.fsdp_barrier_policy != "none" and (
      compile_config.memory_policy in (None, "none")
      or not compile_config.enable_remat_barriers
  ):
    raise ValueError(
        "compile.fsdp_barrier_policy requires GraphTrainer "
        "rematerialization and compile.enable_remat_barriers"
    )
  if (
      compile_config.fsdp_barrier_policy != "none"
      and compile_config.fsdp_barrier_prefetch_distance < 1
  ):
    raise ValueError(
        "compile.fsdp_barrier_prefetch_distance must be positive"
    )
  if (
      config.parallelism.storage_sharding.reshard_after_forward == "always"
      and not compile_config.use_scan_layers
      and not compile_config.graph_split.enabled
      and compile_config.fsdp_barrier_policy == "none"
  ):
    raise ValueError(
        "TPU GraphTrainer ZeRO-3 requires compile.use_scan_layers, "
        "compile.graph_split.enabled, or compile.fsdp_barrier_policy="
        "'prefetch'/'interleave'; without one, XLA can merge forward and "
        "recomputed all-gathers and retain full parameters through backward."
    )

  memory_policy = compile_config.memory_policy
  if (
      compile_config.use_scan_layers
      and memory_policy.endswith("_and_offload")
      and memory_policy
      not in ("full_and_scan_offload", "tpu_selective_and_offload")
  ):
    raise ValueError(
        f"generic offload policy {memory_policy!r} is unsupported with scan; "
        "use 'full_and_scan_offload' or 'tpu_selective_and_offload', which "
        "offload from inside the scan"
    )
  if compile_config.cpu_offload_budget_gb < 0:
    raise ValueError("CPU-offload budget must be nonnegative")
  default_budget = next(
      f.default
      for f in dataclasses.fields(compile_config)
      if f.name == "cpu_offload_budget_gb"
  )
  if (
      compile_config.use_scan_layers
      and memory_policy in ("full_and_scan_offload", "tpu_selective_and_offload")
      and compile_config.cpu_offload_budget_gb != default_budget
  ):
    logger.warning(
        "compile.cpu_offload_budget_gb is ignored with --compile.use-scan-layers:"
        " every save named in compile.scan_offload goes to host."
    )
  _validate_tpu_selective(config)
  _validate_scan_offload(config)
  bucket_bytes = compile_config.scan_bucket_reduce_scatter_max_input_bytes
  if compile_config.scan_bucket_reduce_scatter_max_bucket_bytes < 0:
    raise ValueError(
        "compile.scan_bucket_reduce_scatter_max_bucket_bytes must be 0 or positive"
    )
  dense_elems = compile_config.scan_bucket_reduce_scatter_dense_max_chunk_elems
  if dense_elems < 0 or (dense_elems and not bucket_bytes):
    raise ValueError(
        "compile.scan_bucket_reduce_scatter_dense_max_chunk_elems must be 0, or "
        "positive with compile.scan_bucket_reduce_scatter_max_input_bytes"
    )
  if bucket_bytes < 0 or (
      bucket_bytes
      and not (compile_config.use_scan_layers and compile_config.enable_passes)
  ):
    raise ValueError(
        "compile.scan_bucket_reduce_scatter_max_input_bytes must be 0, or "
        "positive with --compile.use-scan-layers and compile.enable_passes"
    )
  _validate_offload_gdn_layers(config)
  ag_bucket_bytes = compile_config.scan_bucket_all_gather_max_output_bytes
  if compile_config.scan_bucket_all_gather_max_bucket_bytes < 0:
    raise ValueError(
        "compile.scan_bucket_all_gather_max_bucket_bytes must be 0 or positive"
    )
  if ag_bucket_bytes < 0 or (
      ag_bucket_bytes
      and not (compile_config.use_scan_layers and compile_config.enable_passes)
  ):
    raise ValueError(
        "compile.scan_bucket_all_gather_max_output_bytes must be 0, or "
        "positive with --compile.use-scan-layers and compile.enable_passes"
    )
  if compile_config.scan_expert_all_gathers_under_attn_min_bytes < 0:
    raise ValueError(
        "compile.scan_expert_all_gathers_under_attn_min_bytes must be 0 or "
        "positive"
    )
  if (
      compile_config.scan_expert_all_gathers_under_attn_bwd
      and not compile_config.scan_expert_all_gathers_under_attn
  ):
    raise ValueError(
        "compile.scan_expert_all_gathers_under_attn_bwd requires "
        "compile.scan_expert_all_gathers_under_attn"
    )
  if compile_config.scan_backward_weight_prefetch and not (
      compile_config.use_scan_layers and compile_config.enable_passes
  ):
    raise ValueError(
        "compile.scan_backward_weight_prefetch requires "
        "--compile.use-scan-layers and compile.enable_passes"
    )
  if compile_config.scan_forward_weight_prefetch and not (
      compile_config.use_scan_layers and compile_config.enable_passes
  ):
    raise ValueError(
        "compile.scan_forward_weight_prefetch requires "
        "--compile.use-scan-layers and compile.enable_passes"
    )
  if compile_config.scan_weight_prefetch_min_1d_bytes < 0:
    raise ValueError(
        "compile.scan_weight_prefetch_min_1d_bytes must be >= 0, got "
        f"{compile_config.scan_weight_prefetch_min_1d_bytes}"
    )
  if compile_config.scan_weight_prefetch_include_copy_views and not (
      compile_config.scan_forward_weight_prefetch
      or compile_config.scan_backward_weight_prefetch
  ):
    raise ValueError(
        "compile.scan_weight_prefetch_include_copy_views requires "
        "compile.scan_forward_weight_prefetch or "
        "compile.scan_backward_weight_prefetch"
    )
  if compile_config.scan_weight_prefetch_min_1d_bytes > 0 and not (
      compile_config.scan_forward_weight_prefetch
      or compile_config.scan_backward_weight_prefetch
  ):
    raise ValueError(
        "compile.scan_weight_prefetch_min_1d_bytes requires "
        "compile.scan_forward_weight_prefetch or "
        "compile.scan_backward_weight_prefetch"
    )
  if compile_config.scan_backward_drop_pipeline_ties and not (
      compile_config.use_scan_layers and compile_config.enable_passes
  ):
    raise ValueError(
        "compile.scan_backward_drop_pipeline_ties requires "
        "--compile.use-scan-layers and compile.enable_passes"
    )
  if compile_config.scan_backward_drop_pipeline_ties and (
      compile_config.scan_moe_pipeline != 3
      or compile_config.scan_moe_pipeline_barriers < 1
  ):
    raise ValueError(
        "compile.scan_backward_drop_pipeline_ties requires "
        "compile.scan_moe_pipeline=3 and "
        "compile.scan_moe_pipeline_barriers >= 1, got "
        f"{compile_config.scan_moe_pipeline} and "
        f"{compile_config.scan_moe_pipeline_barriers}"
    )
  if (
      compile_config.scan_backward_drop_pipeline_ties_fence_gather_inputs
      and not compile_config.scan_backward_drop_pipeline_ties
  ):
    raise ValueError(
        "compile.scan_backward_drop_pipeline_ties_fence_gather_inputs requires "
        "compile.scan_backward_drop_pipeline_ties"
    )
  if (
      compile_config.scan_backward_weight_prefetch
      and compile_config.scan_expert_all_gathers_under_attn_bwd
  ):
    # That pass would join the prefetched gather with this layer's Splash
    # backward output, so it would finish inside this layer again.
    raise ValueError(
        "compile.scan_backward_weight_prefetch and "
        "compile.scan_expert_all_gathers_under_attn_bwd are exclusive"
    )
  if compile_config.scan_expert_all_gathers_under_attn and not (
      compile_config.use_scan_layers and compile_config.enable_passes
  ):
    raise ValueError(
        "compile.scan_expert_all_gathers_under_attn requires "
        "--compile.use-scan-layers and compile.enable_passes"
    )
  if compile_config.scan_fuse_fp32_grad_accum and not (
      compile_config.use_scan_layers and compile_config.enable_passes
  ):
    raise ValueError(
        "compile.scan_fuse_fp32_grad_accum requires "
        "--compile.use-scan-layers and compile.enable_passes"
    )

  # Zero-3 recipes (parameters resharded after forward) use the packed
  # two-projection FFN, as the regular trainer does; see TpuPackedFeedForward
  # for the measurements. Zero-2 keeps upstream's FeedForward (qwen3_8b: two
  # projections cost +3.3% step time and +4.3 GiB), as do scan layers
  # (185d6b57) and tensor-parallel runs (the packed layout is TP-1 only).
  if (
      not compile_config.use_scan_layers
      and config.model is not None
      and config.parallelism.storage_sharding.reshard_after_forward == "always"
      and config.parallelism.tensor_parallel_degree <= 1
  ):
    from torchtitan.experiments.tpu.components.ffn import TpuTwoProjFeedForwardConverter  # pylint: disable=g-import-not-at-top

    config.model = (
        TpuTwoProjFeedForwardConverter.Config(packed=True)
        .build()
        .convert(config.model)
    )

  # Process-wide, so set on every build: a non-scan trainer must not inherit a
  # previous scanned trainer's setting.
  set_native_all_gather_dim(
      compile_config.use_scan_layers
      and compile_config.scan_native_all_gather_dim
  )
  if not compile_config.use_scan_layers:
    if compile_config.scan_segment_lengths:
      raise ValueError(
          "compile.scan_segment_lengths only applies with "
          "--compile.use-scan-layers"
      )
    if compile_config.scan_deferred_grad_reduce:
      raise ValueError(
          "compile.scan_deferred_grad_reduce only applies with "
          "--compile.use-scan-layers"
      )
    if compile_config.scan_replicate_1d_params:
      raise ValueError(
          "compile.scan_replicate_1d_params only applies with "
          "--compile.use-scan-layers"
      )
    return

  check_scan_parallelism(config.parallelism)
  assert config.model is not None
  config.model = with_tpu_stacked_layers(
      config.model,
      use_scan=True,
      save_regions=tuple(compile_config.save_regions)
      if memory_policy in ("tpu_selective", "tpu_selective_and_offload")
      else (),
      segment_lengths=tuple(compile_config.scan_segment_lengths),
      deferred_grad_reduce=tuple(compile_config.scan_deferred_grad_reduce),
      moe_pipeline=compile_config.scan_moe_pipeline,
      moe_pipeline_barriers=compile_config.scan_moe_pipeline_barriers,
      cross_layer_moe_carry=compile_config.scan_moe_cross_layer,
      replicate_1d_params=compile_config.scan_replicate_1d_params,
  )  # type: ignore[arg-type]
  if not builds_layer_loop(config.model):  # type: ignore[arg-type]
    raise AssertionError("--compile.use-scan-layers did not produce a scan")


__all__ = [
    "GraphSplitterConfig",
    "GraphTrainerFSDPBarrierPolicy",
    "TpuGraphTrainerCompileConfig",
    "TpuGraphTrainerMemoryPolicy",
    "TpuGraphTrainerOptimizerCompileMode",
    "apply_tpu_graph_trainer_model_transforms",
    "maybe_use_maxtext_flops",
    "validate_graph_split_pin_options",
]
