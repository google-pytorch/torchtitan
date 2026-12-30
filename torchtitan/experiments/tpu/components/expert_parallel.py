# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Expert parallelism helpers for TPU.

Model configs call `use_expert_parallel` (through
`use_expert_parallel_from_config`); recipes call `enable_expert_parallel` and
`tune_expert_parallel`.
"""

import logging

import torchtitan.config
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu.components.grouped_experts import (
    grouped_linears_to_tpu_experts,
    TpuGroupedExperts,
)
from torchtitan.experiments.tpu.components.router import to_tpu_router_config
from torchtitan.experiments.tpu.components.token_dispatcher import TpuAllToAllTokenDispatcher, TpuRoutedExperts
from torchtitan.models.common.moe import RoutedExperts, TokenChoiceTopKRouter
from torchtitan.models.common.token_dispatcher import AllToAllTokenDispatcher

logger = logging.getLogger(__name__)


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
    ep_overflow_mode: str | None = None,
    num_token_chunks: int | None = None,
    max_inflight_chunks: int | None = None,
    accumulate_chunk_weight_grads_fp32: bool | None = None,
    pack_routing_all_gather: bool | None = None,
    paired_grouped_mm: bool | None = None,
    roe_3d_tokens: bool | None = None,
    roe_reduce_block_size: int | None = None,
    roe_sorted_row_scales: bool | None = None,
    router_vpu_gather: bool | None = None,
    router_iterative_topk: bool | None = None,
    router_approx_topk: bool | None = None,
    router_approx_topk_recall: float | None = None,
    quantize_token_all_gather: bool | None = None,
    roe_bf16_fused_bwd_gather: bool | None = None,
    roe_fuse_routing_into_token_ag: bool | None = None,
    roe_presort_routing: bool | None = None,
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
    ep_overflow_mode: Optional ``"drop"`` or ``"chunked"``: what happens
      to routes past ``ep_capacity_factor``'s capacity. ``"chunked"`` runs
      them in extra capacity-sized windows (Ring-of-Experts only), so no
      route is dropped. ``None`` keeps the dispatcher's mode (``"drop"``).
    num_token_chunks: Optional override for the number of sequence chunks per
      MoE layer on ``TpuRoutedExperts``.
    max_inflight_chunks: Optional override for the maximum simultaneously live
      EP chunks enforced by ``insert_ep_chunk_barriers``.
    accumulate_chunk_weight_grads_fp32: Optional override for summing the
      chunked expert weight gradients across token chunks in FP32 (the
      ``TpuRoutedExperts`` default) instead of the weight dtype.
    pack_routing_all_gather: Optional override for all-gathering Ring-of-Experts
      top-k expert ids and routing scores once per layer across EP instead of
      once per token chunk.
    paired_grouped_mm: ``False`` switches paired Pallas grouped matmuls to the
      unpaired kernels under EP; ``None`` or ``True`` leaves the recipe's
      choice. The paired kernel skips rows past the routed count like the
      unpaired ones, so it is safe on EP's static-size receive buffers.
    roe_3d_tokens: Optional override for running the Ring-of-Experts token
      all-gather and combine reduce-scatter on the 3D ``[T, D // 128, 128]``
      token view (``TpuAllToAllTokenDispatcher.Config.roe_3d_tokens``):
      ``True`` / ``False`` force the 3D / 2D view; ``None`` preserves the
      dispatcher's setting (by default automatic: 3D when ``D // 128`` is a
      multiple of the dtype's packed sublane tile).
    roe_sorted_row_scales: Optional override for carrying the routes' scores
      through the Ring-of-Experts routing sort
      (``TpuAllToAllTokenDispatcher.Config.roe_sorted_row_scales``); ``None``
      preserves the dispatcher's setting.
    router_vpu_gather: Optional override for selecting the routers' top-k
      scores with VPU masks (``TpuTokenChoiceTopKRouter.Config.vpu_gather_fwd``,
      which implies the backward one): ``True`` / ``False`` force it on / off;
      ``None`` preserves the recipe's routers.
    router_iterative_topk: Optional override for selecting the routers' top-k
      expert ids via ``top_k`` VPU ``argmax`` + ``where`` iterations
      (``TpuTokenChoiceTopKRouter.Config.iterative_topk``) instead of
      ``torch.topk``'s full-width sort: ``True`` / ``False`` force it on / off;
      ``None`` preserves the recipe's routers.
    quantize_token_all_gather: Optional override for quantizing the tokens
      row-wise to ``float8_e4m3fn`` before the Ring-of-Experts all-gather and
      feeding them to the FP8 W1/W3 GEMM
      (``TpuAllToAllTokenDispatcher.Config.ep_quantize_token_all_gather``).
      Needs ``use_fp8_grouped_mm`` on the routed experts (raises otherwise)
      and a Ring-of-Experts transport (an explicit ``"all_to_all"`` or
      ``"ragged_all_to_all"`` raises when the dispatcher is built). Experts
      with ``fp8_w13_fused_lhs_quant`` get a warning: W1/W3 then use the
      gathered rows' per-row scales, not GMM v2's per-512-K-block ones.
    roe_bf16_fused_bwd_gather: Optional override for fusing BF16
      Ring-of-Experts combine + backward dY gather + W2 dgrad + SwiGLU backward
      (``TpuRoutedExperts.Config.roe_bf16_fused_bwd_gather``). Requires
      ``scale_before_down_proj=True`` and ``use_gmm_v2=True`` on
      ``TpuGroupedExperts``; raises ``ValueError`` otherwise.
    roe_fuse_routing_into_token_ag: Optional override for sending the routing
      scores and expert ids in the Ring-of-Experts token all-gather
      (``TpuAllToAllTokenDispatcher.Config.roe_fuse_routing_into_token_ag``);
      ``None`` preserves the dispatcher's setting.
  """
  if ep_degree > 1 and (
      router_vpu_gather is not None
      or router_iterative_topk is not None
      or router_approx_topk is not None
      or router_approx_topk_recall is not None
  ):
    for _, router, parent, field_name in list(
        model_config.traverse(TokenChoiceTopKRouter.Config)
    ):
      deltas = {}
      if router_vpu_gather is not None and (
          router_vpu_gather or getattr(router, "vpu_gather_fwd", False)
      ):
        deltas["vpu_gather_fwd"] = router_vpu_gather
      if router_iterative_topk is not None and (
          router_iterative_topk or getattr(router, "iterative_topk", False)
      ):
        deltas["iterative_topk"] = router_iterative_topk
      if router_approx_topk is not None and (
          router_approx_topk or getattr(router, "approx_topk", False)
      ):
        deltas["approx_topk"] = router_approx_topk
      if router_approx_topk_recall is not None and (
          router_approx_topk
          or getattr(router, "approx_topk", False)
      ):
        deltas["approx_topk_recall"] = router_approx_topk_recall
      if not deltas:
        continue  # Already off; keep the router's type.
      replacement = to_tpu_router_config(router, **deltas)
      if isinstance(parent, list):
        parent[field_name] = replacement
      else:
        setattr(parent, field_name, replacement)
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

      # The TPU EP paths drive the pluggable ``inner_experts`` module; move
      # upstream's ``w13`` / ``w2`` GroupedLinears into it (reference
      # grouped matmuls unless a recipe selects the Pallas kernels).
      grouped_linears_to_tpu_experts(ep_experts)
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
      if pack_routing_all_gather is not None:
        ep_experts.pack_routing_all_gather = pack_routing_all_gather
      if roe_bf16_fused_bwd_gather is not None:
        ep_experts.roe_bf16_fused_bwd_gather = roe_bf16_fused_bwd_gather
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
      if ep_experts.roe_bf16_fused_bwd_gather and not (
          ep_experts.scale_before_down_proj
          and isinstance(inner, TpuGroupedExperts.Config)
          and inner.use_gmm_v2
      ):
        raise ValueError(
            "roe_bf16_fused_bwd_gather requires scale_before_down_proj=True"
            " and use_gmm_v2=True on TpuGroupedExperts"
        )

    if paired_grouped_mm is False:
      for _, group_experts, _, _ in model_config.traverse(
          TpuGroupedExperts.Config
      ):
        group_experts.use_pallas_paired_grouped_mm = False

    warned_fused_lhs = False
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
        if ep_overflow_mode is not None:
          derive_kwargs["ep_overflow_mode"] = ep_overflow_mode
        if roe_3d_tokens is not None:
          derive_kwargs["roe_3d_tokens"] = roe_3d_tokens
        if roe_reduce_block_size is not None:
          derive_kwargs["roe_reduce_block_size"] = roe_reduce_block_size
        if roe_sorted_row_scales is not None:
          derive_kwargs["roe_sorted_row_scales"] = roe_sorted_row_scales
        if roe_fuse_routing_into_token_ag is not None:
          derive_kwargs["roe_fuse_routing_into_token_ag"] = (
              roe_fuse_routing_into_token_ag
          )
        if roe_presort_routing is not None:
          derive_kwargs["roe_presort_routing"] = roe_presort_routing
        if quantize_token_all_gather is not None:
          derive_kwargs["ep_quantize_token_all_gather"] = (
              quantize_token_all_gather
          )
        ep_dispatcher = torchtitan.config.derive(
            dispatcher,
            TpuAllToAllTokenDispatcher.Config,
            **derive_kwargs,
        )
        if (
            ep_dispatcher.ep_quantize_token_all_gather
            and isinstance(parent, TpuRoutedExperts.Config)
            and not (
                isinstance(parent.inner_experts, TpuGroupedExperts.Config)
                and parent.inner_experts.use_fp8_grouped_mm
            )
        ):
          raise ValueError(
              "ep_quantize_token_all_gather requires use_fp8_grouped_mm=True"
              " on TpuGroupedExperts"
          )
        if (
            ep_dispatcher.ep_quantize_token_all_gather
            and isinstance(parent, TpuRoutedExperts.Config)
            and getattr(parent.inner_experts, "fp8_w13_fused_lhs_quant", False)
            and not warned_fused_lhs
        ):
          # A warning, not an error: the quantized gather already removes the
          # standalone quantization passes over the routed rows that
          # fp8_w13_fused_lhs_quant exists to remove, and per-row scales are
          # the FP8 experts' default (fused_lhs_quant=False) numerics. FP8
          # recipes that turn fused_lhs_quant on keep working with the flag.
          warned_fused_lhs = True
          logger.warning(
              "ep_quantize_token_all_gather with fp8_w13_fused_lhs_quant:"
              " W1/W3 take the all-gathered e4m3 rows with one scale per row"
              " (as with fp8_w13_fused_lhs_quant=False) instead of quantizing"
              " BF16 rows in-kernel with a scale per 512-wide K block."
          )
        if isinstance(parent, TpuRoutedExperts.Config) and (
            parent.scale_before_down_proj
        ):
          ep_dispatcher.fuse_route_score_backward = False
        if (
            ep_dispatcher.roe_presort_routing
            and isinstance(parent, TpuRoutedExperts.Config)
            and not parent.scale_before_down_proj
        ):
          raise ValueError(
              "roe_presort_routing requires scale_before_down_proj=True on"
              " TpuRoutedExperts"
          )
        if isinstance(parent, list):
          parent[field_name] = ep_dispatcher
        else:
          setattr(parent, field_name, ep_dispatcher)


def use_expert_parallel_from_config(model_config, config) -> None:
  """Calls `use_expert_parallel` with a job config's EP settings.

  Passes `config.parallelism.expert_parallel_degree` and every
  `config.tpu_config.ep_*` field. Called from a model config's
  `update_from_config`, so the EP command-line flags work on any recipe.
  A no-op at EP = 1.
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
      ep_overflow_mode=getattr(tpu_cfg, "ep_overflow_mode", None),
      num_token_chunks=getattr(tpu_cfg, "ep_token_chunks", None),
      max_inflight_chunks=getattr(tpu_cfg, "ep_max_inflight_chunks", None),
      accumulate_chunk_weight_grads_fp32=getattr(
          tpu_cfg, "ep_chunk_dw_fp32", None
      ),
      pack_routing_all_gather=getattr(
          tpu_cfg, "ep_pack_routing_all_gather", None
      ),
      paired_grouped_mm=getattr(tpu_cfg, "ep_paired_grouped_mm", None),
      roe_3d_tokens=getattr(tpu_cfg, "ep_roe_3d_tokens", None),
      roe_reduce_block_size=getattr(tpu_cfg, "ep_roe_reduce_block_size", None),
      roe_sorted_row_scales=getattr(
          tpu_cfg, "ep_roe_sorted_row_scales", None
      ),
      router_vpu_gather=getattr(tpu_cfg, "ep_router_vpu_gather", None),
      router_iterative_topk=getattr(tpu_cfg, "ep_router_iterative_topk", None),
      router_approx_topk=getattr(tpu_cfg, "ep_router_approx_topk", None),
      router_approx_topk_recall=getattr(
          tpu_cfg, "ep_router_approx_topk_recall", None
      ),
      quantize_token_all_gather=getattr(
          tpu_cfg, "ep_quantize_token_all_gather", None
      ),
      roe_bf16_fused_bwd_gather=getattr(
          tpu_cfg, "ep_roe_bf16_fused_bwd_gather", None
      ),
      roe_fuse_routing_into_token_ag=getattr(
          tpu_cfg, "ep_roe_fuse_routing_into_token_ag", None
      ),
      roe_presort_routing=getattr(tpu_cfg, "ep_roe_presort_routing", None),
  )


def enable_expert_parallel(cfg, *, ep_degree: int) -> None:
  """Sets what a TpuGraphTrainer recipe needs to run expert parallelism.

  Sets the EP degree and turns off the compiled gradient norm (it needs a
  single mesh; the experts live on `(edp_shard, ep)`) and FSDP
  all-reduce-plus-slice (full-world FSDP only). The model config then applies
  TPU EP with each dispatcher's transport, or `auto`. On the command line the
  same is `--parallelism.expert_parallel_degree` plus
  `--compile.no-compile_grad_norm`. `tune_expert_parallel` adds the tuned
  settings.

  Args:
    cfg: The `TpuGraphTrainer.Config` recipe to update in place.
    ep_degree: Must divide the number of routed experts and of FSDP ranks.
  """
  cfg.parallelism.expert_parallel_degree = ep_degree
  cfg.compile.compile_grad_norm = False
  cfg.compile.fsdp_allreduce_slice_parameter_patterns = ()
  cfg.compile.fsdp_allreduce_slice_max_input_bytes = 0


def tune_expert_parallel(cfg, *, num_token_chunks: int | None = None) -> None:
  """Adds the tuned EP settings to a graph-split recipe.

  For a recipe that `enable_expert_parallel` has set up:

  - `ep_transport="auto"`: Ring-of-Experts while EP <= top_k, else the ragged
    all-to-all. Dropless, with the real router.
  - Routing weights applied before W2 (needs the Pallas grouped matmuls).
  - `num_token_chunks` chunks per MoE layer: each chunk's dropless expert
    buffer is 1/C of the layer's, and chunks overlap exchange with compute.
  - `DEFER_AND_FUSE` eager mode (unless set), to fuse the eager grad norm.
  - One layer per executable with `by_layer` (a recipe may switch to
    `fsdp_pipeline` afterwards; it works with EP).
  - SparseCore offload for the EP and expert-FSDP collectives, gathers and
    copies on the TensorCore.

  `--parallelism.expert_parallel_degree` changes the EP degree but not the
  chunk count; pass `--tpu_config.ep_token_chunks` with it.

  Args:
    cfg: The `TpuGraphTrainer.Config` recipe to update in place.
    num_token_chunks: Chunks per MoE layer, or `None` for
      `default_num_token_chunks` of the EP degree.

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
