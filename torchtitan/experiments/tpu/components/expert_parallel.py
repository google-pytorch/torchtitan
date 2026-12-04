# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Expert parallelism helpers for TPU.

Model configs: `use_expert_parallel` configures a model's MoE layers for TPU
EP, and `use_expert_parallel_from_config` calls it with a job config's EP
settings from `update_from_config`.

Recipes: `enable_expert_parallel` sets what a GraphTrainer recipe needs to run
EP at all, and `tune_expert_parallel` adds the tuned EP settings.
"""

import torchtitan.config
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu.components.grouped_experts import TpuGroupedExperts
from torchtitan.experiments.tpu.components.token_dispatcher import TpuAllToAllTokenDispatcher, TpuRoutedExperts
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.token_dispatcher import AllToAllTokenDispatcher


def default_num_token_chunks(ep_degree: int) -> int:
  """Recommended EP sequence chunks per MoE layer: ``ep_degree`` clamped to 4..16."""
  if ep_degree <= 1:
    return 1
  return max(4, min(ep_degree, 16))


def use_expert_parallel(
    model_config,
    *,
    ep_degree: int,
    ep_transport: str | None = None,
    scale_before_down_proj: bool | None = None,
    ep_capacity_factor: float | None = None,
    num_token_chunks: int | None = None,
    max_inflight_chunks: int | None = None,
    accumulate_chunk_weight_grads_fp32: bool | None = None,
    paired_grouped_mm: bool | None = None,
    roe_3d_tokens: bool | None = None,
    roe_reduce_block_size: int | None = None,
) -> None:
  """Configures a MoE model config for expert parallelism on TPU.

  A no-op when ``ep_degree`` is 1. Under EP > 1 it:

  - turns plain ``RoutedExperts`` configs into ``TpuRoutedExperts``, whose
    ``parallelize`` binds the EP rank buffer that the TPU transports need, and
    optionally sets ``scale_before_down_proj``, ``num_token_chunks``, and
    ``max_inflight_chunks``;
  - turns the all-to-all dispatchers into ``TpuAllToAllTokenDispatcher``,
    sets ``ep_transport`` (see below), and optionally sets
    ``ep_capacity_factor``;
  - keeps the paired (w1 + w3) Pallas grouped matmul where the recipe enabled
    it, unless ``paired_grouped_mm`` is False.

  Args:
    model_config: The model configuration to update in place.
    ep_degree: The expert-parallel degree.
    ep_transport: Explicit EP transport to set on every dispatcher, or
      ``None`` to keep each dispatcher's explicit ``ep_transport`` (including
      ``"all_to_all"``) and set ``"auto"`` only where it is unset (``None``).
      ``"auto"`` picks Ring-of-Experts when ``ep_degree <= top_k`` and it can
      run (TPU, ``hidden_dim % 128 == 0``), else ragged all-to-all. An
      explicit ``"ring_of_experts"`` that cannot run raises.
    scale_before_down_proj: Optional override for applying routing weights
      before ``w2`` on ``TpuRoutedExperts``. Requires the routed experts to
      use the Pallas grouped matmuls (the only ones that take per-row scales);
      raises ``ValueError`` otherwise.
    ep_capacity_factor: Optional per-rank capacity factor, in multiples of the
      balanced per-rank routed rows ``T * top_k`` (MaxText's
      ``ragged_buffer_factor``). On ``ragged_all_to_all`` it bounds the
      receive buffer, which is also the expert row count; on
      ``ring_of_experts`` it bounds only the locally gathered expert rows,
      rounded up to a multiple of 1024 (the all-gather and reduce-scatter
      stay full size). ``None`` preserves any factor set on the dispatcher
      (default ``None``, dropless worst-case buffer).
    num_token_chunks: Optional override for the number of sequence chunks per
      MoE layer on ``TpuRoutedExperts``.
    max_inflight_chunks: Optional override for the maximum simultaneously live
      EP chunks enforced by ``insert_ep_chunk_barriers``.
    accumulate_chunk_weight_grads_fp32: Optional override for summing the
      chunked expert weight gradients across token chunks in FP32 (the
      ``TpuRoutedExperts`` default) instead of the weight dtype.
    paired_grouped_mm: ``False`` switches paired Pallas grouped matmuls to the
      unpaired kernels under EP; ``None`` or ``True`` leaves the recipe's
      choice. The paired kernel skips rows past the routed count like the
      unpaired ones, so it is safe on EP's static-size receive buffers.
    roe_3d_tokens: Optional override for running the Ring-of-Experts token
      all-gather and combine reduce-scatter on the 3D ``[T, D // 128, 128]``
      token view (``TpuAllToAllTokenDispatcher.Config.roe_3d_tokens``);
      ``None`` preserves the dispatcher's setting.
  """
  if ep_degree > 1:
    # TpuRoutedExperts binds the EP rank buffer in `parallelize`.
    for _, experts, parent, field_name in list(
        model_config.traverse(RoutedExperts.Config)
    ):
      if type(experts) is RoutedExperts.Config:  # pylint: disable=unidiomatic-typecheck
        ep_experts = torchtitan.config.derive(
            experts,
            TpuRoutedExperts.Config,
        )
        if isinstance(parent, list):
          parent[field_name] = ep_experts
        else:
          setattr(parent, field_name, ep_experts)
      elif type(experts) is TpuRoutedExperts.Config:  # pylint: disable=unidiomatic-typecheck
        ep_experts = experts
      else:
        continue

      if scale_before_down_proj is not None:
        ep_experts.scale_before_down_proj = scale_before_down_proj
      if num_token_chunks is not None:
        ep_experts.num_token_chunks = num_token_chunks
      if max_inflight_chunks is not None:
        ep_experts.max_inflight_chunks = max_inflight_chunks
      if accumulate_chunk_weight_grads_fp32 is not None:
        ep_experts.accumulate_chunk_weight_grads_fp32 = (
            accumulate_chunk_weight_grads_fp32
        )
      # Routing weights before W2 pass `row_scale_R`, which only the Pallas
      # grouped matmuls accept (stock `GroupedExperts` has no such argument).
      # Fail at config time, not in the first forward, and leave the kernel
      # choice to the config.
      inner = ep_experts.inner_experts
      if ep_experts.scale_before_down_proj and not (
          isinstance(inner, TpuGroupedExperts.Config)
          and inner.use_pallas_grouped_mm
      ):
        raise ValueError(
            "scale_before_down_proj needs the Pallas grouped matmuls; set"
            " use_pallas_grouped_mm on the routed experts (for example with"
            " _use_tpu_moe_kernels)"
        )

    if paired_grouped_mm is False:
      for _, group_experts, _, _ in model_config.traverse(
          TpuGroupedExperts.Config
      ):
        group_experts.use_pallas_paired_grouped_mm = False

    for _, dispatcher, parent, field_name in list(
        model_config.traverse(AllToAllTokenDispatcher.Config)
    ):
      if type(dispatcher) in (  # pylint: disable=unidiomatic-typecheck
          AllToAllTokenDispatcher.Config,
          TpuAllToAllTokenDispatcher.Config,
      ):
        # Upstream's config has no `ep_transport`; on the TPU config `None`
        # means unset. Only an unset transport becomes "auto".
        existing_transport = getattr(dispatcher, "ep_transport", None)
        if ep_transport is not None:
          chosen_transport = ep_transport
        elif existing_transport is not None:
          chosen_transport = existing_transport
        else:
          chosen_transport = "auto"
        derive_kwargs = {"ep_transport": chosen_transport}
        if ep_capacity_factor is not None:
          derive_kwargs["ep_capacity_factor"] = ep_capacity_factor
        if roe_3d_tokens is not None:
          derive_kwargs["roe_3d_tokens"] = roe_3d_tokens
        if roe_reduce_block_size is not None:
          derive_kwargs["roe_reduce_block_size"] = roe_reduce_block_size
        ep_dispatcher = torchtitan.config.derive(
            dispatcher,
            TpuAllToAllTokenDispatcher.Config,
            **derive_kwargs,
        )
        if isinstance(parent, TpuRoutedExperts.Config) and (
            parent.scale_before_down_proj
        ):
          ep_dispatcher.fuse_route_score_backward = False
        if isinstance(parent, list):
          parent[field_name] = ep_dispatcher
        else:
          setattr(parent, field_name, ep_dispatcher)


def use_expert_parallel_from_config(model_config, config) -> None:
  """Calls `use_expert_parallel` with a job config's EP settings.

  Reads the EP degree from ``config.parallelism.expert_parallel_degree`` and
  the optional overrides from the ``config.tpu_config.ep_*`` fields (each
  ``None`` when the config has no ``tpu_config`` or leaves it unset). Meant to
  be called from a model config's ``update_from_config``, so the EP command-line
  flags apply to recipes that never set them. A no-op at EP = 1.

  Args:
    model_config: The model configuration to update in place.
    config: The job config passed to ``update_from_config``.
  """
  tpu_cfg = getattr(config, "tpu_config", None)
  use_expert_parallel(
      model_config,
      ep_degree=config.parallelism.expert_parallel_degree,
      ep_transport=getattr(tpu_cfg, "ep_transport", None),
      scale_before_down_proj=getattr(
          tpu_cfg, "ep_scale_before_down_proj", None
      ),
      ep_capacity_factor=getattr(tpu_cfg, "ep_capacity_factor", None),
      num_token_chunks=getattr(tpu_cfg, "ep_token_chunks", None),
      max_inflight_chunks=getattr(tpu_cfg, "ep_max_inflight_chunks", None),
      accumulate_chunk_weight_grads_fp32=getattr(
          tpu_cfg, "ep_chunk_dw_fp32", None
      ),
      paired_grouped_mm=getattr(tpu_cfg, "ep_paired_grouped_mm", None),
      roe_3d_tokens=getattr(tpu_cfg, "ep_roe_3d_tokens", None),
      roe_reduce_block_size=getattr(tpu_cfg, "ep_roe_reduce_block_size", None),
  )


def enable_expert_parallel(cfg, *, ep_degree: int) -> None:
  """Sets what a TpuGraphTrainer recipe needs to run expert parallelism.

  Sets `parallelism.expert_parallel_degree` and turns off the two graph
  features that support only EP = 1, which config validation would otherwise
  reject:

  - The compiled gradient norm needs a single mesh, and the experts live on the
    `(efsdp, ep)` mesh, so the norm runs eagerly.
  - FSDP all-reduce-plus-slice supports only full-world FSDP.

  With only this, the model config's `update_from_config` still applies TPU EP
  (`use_expert_parallel_from_config`), with each dispatcher's transport or
  `auto`. This is what `--parallelism.expert_parallel_degree` on the command
  line also needs, as `--compile.no-compile_grad_norm` and no
  `--compile.fsdp_allreduce_slice_parameter_patterns`;
  `tune_expert_parallel` adds the tuned settings. Scan + EP is refused.

  Args:
    cfg: The `TpuGraphTrainer.Config` recipe to update in place.
    ep_degree: The expert-parallel degree. It must divide the number of routed
      experts and the number of FSDP ranks.
  """
  cfg.parallelism.expert_parallel_degree = ep_degree
  cfg.compile.compile_grad_norm = False
  cfg.compile.fsdp_allreduce_slice_parameter_patterns = ()
  cfg.compile.fsdp_allreduce_slice_max_input_bytes = 0


def tune_expert_parallel(cfg, *, num_token_chunks: int | None = None) -> None:
  """Adds the tuned expert-parallel settings to a graph-split EP recipe.

  For a recipe that `enable_expert_parallel` has already set up. The
  `tpu_config.ep_*` fields set here reach `use_expert_parallel` through the
  model config's `update_from_config`:

  - `ep_transport="auto"`: Ring-of-Experts while EP <= top_k (and the hidden
    size is a multiple of 128), the ragged all-to-all above that. Dropless
    (no capacity factor), with the real router.
  - Routing weights applied before the down projection
    (`ep_scale_before_down_proj`); the TPU transports carry each row's weight
    to its expert. Needs the Pallas grouped matmuls.
  - `num_token_chunks` sequence chunks per MoE layer, which divide each
    chunk's dropless `[ep_degree * T / C * top_k, D]` expert buffer by C and
    let one chunk's token exchange overlap another chunk's expert matmuls.

  It also changes the rest of the recipe:

  - `DEFER_AND_FUSE` eager mode (unless the recipe set one), which fuses the
    eager gradient norm across parameters.
  - One layer per forward and backward executable, with
    `backward_partition_mode="by_layer"` and no `pipeline_kinds`.
    `fsdp_pipeline` also works with EP (it moves only collectives on the FSDP
    groups; the EP token exchange stays with its layer); a recipe can switch
    to it afterwards.
  - SparseCore offload for the EP and expert-FSDP collectives, with gathers
    and copies kept on the TensorCore (the `tpu_flags` bundles below).

  `--parallelism.expert_parallel_degree` on the command line changes the EP
  degree but not the chunk count: pass `--tpu_config.ep_token_chunks` with it.

  Args:
    cfg: The `TpuGraphTrainer.Config` recipe to update in place. It must have
      graph split enabled.
    num_token_chunks: Sequence chunks per MoE layer, or `None` for
      `default_num_token_chunks` of the recipe's EP degree (clamped to 4..16).

  Raises:
    ValueError: If the recipe does not use the graph splitter.
  """
  graph_split = cfg.compile.graph_split
  if not graph_split.enabled:
    raise ValueError("tune_expert_parallel needs a graph-split recipe")
  if not cfg.tpu_config.eager_mode:
    cfg.tpu_config.eager_mode = "DEFER_AND_FUSE"
  cfg.tpu_config.ep_transport = "auto"
  cfg.tpu_config.ep_scale_before_down_proj = True
  cfg.tpu_config.ep_token_chunks = (
      default_num_token_chunks(cfg.parallelism.expert_parallel_degree)
      if num_token_chunks is None
      else num_token_chunks
  )
  graph_split.forward_layers_per_executable = 1
  graph_split.backward_layers_per_executable = 1
  graph_split.backward_partition_mode = "by_layer"
  graph_split.pipeline_kinds = None
  cfg.libtpu_init_flags = tpu_flags.merge_flags(
      cfg.libtpu_init_flags,
      tpu_flags.SPARSECORE_COLLECTIVE_OFFLOAD,
      tpu_flags.SPARSECORE_REDUCE_SCATTER_V2,
      tpu_flags.LAYER_SCHEDULER_FOR_DEPENDENT_COLLECTIVES,
      tpu_flags.EP_GATHER_COPY_ON_TENSORCORE,
  )
