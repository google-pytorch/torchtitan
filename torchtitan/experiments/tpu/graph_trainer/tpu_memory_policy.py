# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TPU-only GraphTrainer memory policies."""

import operator
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import CheckpointPolicy

from torchtitan.experiments.graph_trainer.common_utils import (
    _get_layer_id,
    _get_module_fqn,
    _is_backward_node,
    _NOT_IN_LAYERS,
    matches_module_fqn_pattern,
)
from torchtitan.experiments.graph_trainer.cpu_offload import (
    tag_all_offloadable_activations,
)
from torchtitan.experiments.graph_trainer.memory_policy import (
    _configured_fsdp_force_save_nodes,
    _full_memory_policy_pass,
    _make_full_memory_policy,
    tag_sac_policy,
)
from torchtitan.experiments.graph_trainer.registry import register_memory_policy
from torchtitan.experiments.tpu.components.remat_regions import (
    ATTENTION_INNER_ATTENTION,
    FEED_FORWARD_W2,
    LAYER_ALL,
    LAYER_MIXER,
    MOE_EP_DISPATCH,
    MOE_ROE_ROUTING,
    MOE_ROUTING,
    REMAT_REGION,
)
from torchtitan.tools.logging import logger


@dataclass(frozen=True)
class SaveRegion:
    """One kind of forward value that a TPU selective policy may keep.

    Attributes:
        name: The name used in ``save_regions``.
        select: Returns this region's candidate forward nodes, in forward order.
    """

    name: str
    select: Callable[[torch.fx.GraphModule], list[torch.fx.Node]]


def _forward_call_nodes(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    return [
        node
        for node in gm.graph.nodes
        if node.op == "call_function" and not _is_backward_node(node)
    ]


def _in_remat_region(node: torch.fx.Node, region: str) -> bool:
    return node.meta.get("custom", {}).get(REMAT_REGION) == region


def _is_integer_tensor(value: object, ndim: int) -> bool:
    return (
        isinstance(value, torch.Tensor)
        and value.ndim == ndim
        and value.dtype in (torch.int32, torch.int64)
    )


def select_route_permutations(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    """Return the nodes of the expert sort that ``local_reorder`` marks.

    ``token_dispatcher.py`` has three argsorts, so an op or module FQN alone
    cannot pick this one; the dispatcher computes it inside an
    ``annotate_region`` block instead. Everything the block marks is returned.
    ``MUST_SAVE`` only stops a node from being recomputed for backward, and
    data dependencies decide what stays live, so a marked node that backward
    never reads is still freed after its last forward use. Such nodes do show
    up in the logged candidate counts and logical bytes.
    """
    return [
        node for node in _forward_call_nodes(gm) if _in_remat_region(node, MOE_ROUTING)
    ]


# The module that runs ``TokenChoiceTopKRouter._select_experts``.
_ROUTER_FQN_PATTERN = "layers.*.moe.router"


def select_routing_decisions(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    """Return each MoE router's top-k expert ids.

    ``TokenChoiceTopKRouter._select_experts`` ends in ``torch.topk``, whose
    indices are the routing decision. Group-limited routing runs group
    top-ks before it, so keep the indices of the last top-k in each router.
    Raises if they are not one 2-D integer value, so a router change fails
    loudly instead of silently saving the wrong thing.
    """
    last_topk: dict[str, torch.fx.Node] = {}
    for node in _forward_call_nodes(gm):
        fqn = _get_module_fqn(node)
        if node.target is torch.ops.aten.topk.default and (
            matches_module_fqn_pattern(_ROUTER_FQN_PATTERN, fqn)
        ):
            last_topk[fqn] = node
    decisions = set()
    for topk in last_topk.values():
        indices = [
            user
            for user in topk.users
            if user.target is operator.getitem and user.args[1] == 1
        ]
        if len(indices) != 1 or not _is_integer_tensor(
            indices[0].meta.get("val"), ndim=2
        ):
            raise ValueError(
                f"Router top-k {topk.name} does not have one 2-D integer indices "
                "value; update select_routing_decisions for this router."
            )
        decisions.add(indices[0])
    return [node for node in _forward_call_nodes(gm) if node in decisions]


def select_routing(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    """Return each MoE layer's top-k expert ids and route permutation.

    Raises unless both are found, in the same layers, so that neither is saved
    without the other.
    """
    decisions = select_routing_decisions(gm)
    permutations = select_route_permutations(gm)
    decision_layers = sorted({_get_layer_id(node) for node in decisions})
    permutation_layers = sorted({_get_layer_id(node) for node in permutations})
    if decision_layers != permutation_layers:
        raise ValueError(
            f"Save region {MOE_ROUTING!r} found router top-k ids in layers "
            f"{decision_layers} but route permutations in layers "
            f"{permutation_layers}; every MoE layer needs both."
        )
    selected = {*decisions, *permutations}
    return [node for node in _forward_call_nodes(gm) if node in selected]


# Saving the routing keeps backward on the forward's routing: a recomputed
# top-k can pick different experts when scores (nearly) tie. Backward reads
# both values (the permutation, and the top-k ids for the per-expert counts and
# the score gather). A saved permutation next to recomputed top-k ids could
# pair some tokens with the wrong expert, so the two form one region. Upstream
# eager AC always keeps the top-k ids (``recompute=False``) for the same
# reason. Saving both also skips re-running the router top-ks and the stable
# sort in backward, and both are small (top_k integers per token), so recipes
# save them in every layer.
ROUTING_REGION = SaveRegion(name=MOE_ROUTING, select=select_routing)

# The forward ops of both TPU Splash kernels. Stock Splash
# (``kernels/splash_attention.py``) registers one op per kernel configuration,
# ``pallas::splash_attn_fwd_<16 hex digits>``; Tokamax Splash
# (``kernels/tokamax_splash_attention.py``) registers
# ``pallas::tokamax_splash_attn_fwd``.
_SPLASH_FORWARD_OP_NAME = re.compile(
    r"pallas::(?:splash_attn_fwd_[0-9a-f]{16}|tokamax_splash_attn_fwd)"
)


def is_splash_forward_op_name(name: str) -> bool:
    """Whether ``name`` (``namespace::op``) is a Splash forward op."""
    return _SPLASH_FORWARD_OP_NAME.fullmatch(name) is not None


def _is_splash_forward_op(target: object) -> bool:
    return isinstance(target, torch._ops.OpOverload) and is_splash_forward_op_name(
        target.name()
    )


def _is_splash_output(value: object) -> bool:
    """Whether ``value`` is a (4-D BF16 output, 3-D FP32 LSE) pair.

    The LSE is (batch, heads, seq) for both kernels. Stock Splash returns the
    output in kernel layout (batch, heads, seq, head_dim); Tokamax returns it
    in model layout (batch, seq, heads, head_dim).
    """
    if not (isinstance(value, (tuple, list)) and len(value) == 2):
        return False
    output, lse = value
    if not (
        isinstance(output, torch.Tensor)
        and isinstance(lse, torch.Tensor)
        and output.ndim == 4
        and lse.ndim == 3
        and output.dtype == torch.bfloat16
        and lse.dtype == torch.float32
    ):
        return False
    kernel_layout = tuple(output.shape[:3])
    model_layout = (output.shape[0], output.shape[2], output.shape[1])
    return tuple(lse.shape) in (kernel_layout, model_layout)


def select_splash_attention(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    """Return the Splash forward nodes, whose output and LSE backward reads.

    Matched by op rather than by module FQN, so the match does not depend on
    whether the Splash patch replaced ``inner_attention`` before or after
    ``annotate_module_fqns`` ran. ``TpuGraphTrainer`` applies the patches
    before ``parallelize_fn``, so the replacement module is annotated with
    ``layers.N.attention.inner_attention``. Raises if a Splash op does not
    return the expected pair, so a kernel change fails loudly instead of
    silently saving the wrong thing.
    """
    nodes = []
    for node in _forward_call_nodes(gm):
        if not _is_splash_forward_op(node.target):
            continue
        if not _is_splash_output(node.meta.get("val")):
            raise ValueError(
                f"Splash forward {node.name} ({node.target}) does not return a "
                "(4-D BF16 output, 3-D FP32 LSE) pair; update "
                "select_splash_attention for this kernel."
            )
        nodes.append(node)
    return nodes


# Saving the output and LSE lets backward skip re-running the Splash forward.
# It is large (and the LSE is padded on device), so recipes may save it only in
# the last few layers with ``save_last_n_layers``.
#
# This is not the same as an eager ``RegionAC`` save region of the same name.
# Here only what the Splash backward reads is saved (output and LSE); its
# q/k/v inputs are still recomputed from the layer boundary. An eager save
# region also keeps the region's inputs. The difference is on purpose, so
# don't "align" the two.
SPLASH_ATTENTION_REGION = SaveRegion(
    name=ATTENTION_INNER_ATTENTION,
    select=select_splash_attention,
)

_FFN_W2_FQN_PATTERN = "layers.*.feed_forward.w2"
_MATMUL_OPS = (
    torch.ops.aten.linear.default,
    torch.ops.aten.mm.default,
    torch.ops.aten.addmm.default,
    torch.ops.aten.bmm.default,
)


def select_ffn_down_projection(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    """Return each layer's FFN down-projection (``w2``) matmul.

    Raises unless every ``layers.*.feed_forward.w2`` module traced exactly one
    matmul in the forward, so a layout change fails loudly instead of saving
    the wrong value.
    """
    by_fqn: dict[str, list[torch.fx.Node]] = {}
    for node in _forward_call_nodes(gm):
        fqn = _get_module_fqn(node)
        if node.target in _MATMUL_OPS and matches_module_fqn_pattern(
            _FFN_W2_FQN_PATTERN, fqn
        ):
            by_fqn.setdefault(fqn, []).append(node)
    bad = {fqn: len(nodes) for fqn, nodes in by_fqn.items() if len(nodes) != 1}
    if bad:
        raise ValueError(
            f"FFN w2 modules without exactly one forward matmul: {bad}; update "
            "select_ffn_down_projection for this model."
        )
    chosen = {nodes[0] for nodes in by_fqn.values()}
    return [node for node in _forward_call_nodes(gm) if node in chosen]


# Saving the w2 output lets backward skip re-running the down-projection
# matmul. Only blocks whose backward reads that output gain from it, i.e. a
# norm after the FFN as in Muse Glimmer. In a pre-norm block the output only
# feeds the residual add, so backward never reads it and the save is a no-op.
# Under tensor parallelism the matmul output is a partial sum, and backward
# would still redo the reduction that follows it.
FFN_W2_REGION = SaveRegion(name=FEED_FORWARD_W2, select=select_ffn_down_projection)


def select_ep_dispatch(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    """Return Ring-of-Experts activation all-gather outputs marked in dispatch."""
    return [
        node
        for node in _forward_call_nodes(gm)
        if _in_remat_region(node, MOE_EP_DISPATCH)
    ]


EP_DISPATCH_REGION = SaveRegion(name=MOE_EP_DISPATCH, select=select_ep_dispatch)


def select_gated_delta(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    """Return Tokamax KDA or MaxText GDN forward+residual nodes so backward skips replay."""
    nodes = []
    for node in _forward_call_nodes(gm):
        target = node.target
        if isinstance(target, torch._ops.OpOverload) and target.name().startswith(
            ("tt_qwen35::gated_delta", "tt_qwen35::maxtext_gdn_seg_fwd_res")
        ):
            nodes.append(node)
    return nodes


def select_moe_gate_up(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    """Return MoE gate/up grouped-matmul + SwiGLU forward nodes."""
    nodes = []
    for node in _forward_call_nodes(gm):
        target = node.target
        if isinstance(target, torch._ops.OpOverload) and any(
            k in target.name()
            for k in (
                "paired_segment_matmul",
                "expert_swiglu",
                "segment_matmul",
            )
        ):
            fqn = _get_module_fqn(node)
            if "w2" not in fqn:
                nodes.append(node)
    return nodes


GATED_DELTA_REGION = SaveRegion(name="gated_delta", select=select_gated_delta)
MOE_GATE_UP_REGION = SaveRegion(name="moe.gate_up", select=select_moe_gate_up)

def select_roe_routing(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    """Return the Ring-of-Experts routing-table nodes marked in dispatch."""
    return [
        node
        for node in _forward_call_nodes(gm)
        if _in_remat_region(node, MOE_ROE_ROUTING)
    ]


ROE_ROUTING_REGION = SaveRegion(name=MOE_ROE_ROUTING, select=select_roe_routing)

def select_layer_values(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    """Return every forward node inside a transformer layer.

    Saving all of them means backward recomputes nothing for that layer;
    data dependencies still free values that backward never reads.
    """
    return [
        node
        for node in _forward_call_nodes(gm)
        if _get_layer_id(node) >= 0 and _has_tensor_value(node)
    ]


def _has_tensor_value(node: torch.fx.Node) -> bool:
    value = node.meta.get("val")
    values = value if isinstance(value, (tuple, list)) else (value,)
    return bool(values) and all(isinstance(v, torch.Tensor) for v in values)


LAYER_ALL_REGION = SaveRegion(name=LAYER_ALL, select=select_layer_values)


def select_layer_mixer_values(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    """Return every forward node in each layer before its FFN/MoE sub-block.

    Stops at the first ``ffn_norm`` / ``moe`` / ``feed_forward`` node of each
    layer, so the attention or GatedDeltaNet mixer and the post-mixer residual
    are saved without saving the 16x gathered MoE token buffers.
    """
    seen_ffn: set[int] = set()
    selected: list[torch.fx.Node] = []
    for node in _forward_call_nodes(gm):
        layer_id = _get_layer_id(node)
        if layer_id < 0 or layer_id in seen_ffn:
            continue
        fqn = _get_module_fqn(node) or ""
        if ".ffn_norm" in fqn or ".moe" in fqn or ".feed_forward" in fqn:
            seen_ffn.add(layer_id)
            continue
        if _has_tensor_value(node):
            selected.append(node)
    return selected


LAYER_MIXER_REGION = SaveRegion(name=LAYER_MIXER, select=select_layer_mixer_values)

SAVE_REGIONS: dict[str, SaveRegion] = {
    region.name: region
    for region in (
        ROUTING_REGION,
        SPLASH_ATTENTION_REGION,
        FFN_W2_REGION,
        EP_DISPATCH_REGION,
        GATED_DELTA_REGION,
        MOE_GATE_UP_REGION,
        ROE_ROUTING_REGION,
        LAYER_ALL_REGION,
        LAYER_MIXER_REGION,
    )
}


@register_memory_policy("full_and_offload")
def _full_and_offload_memory_policy_pass(
    gm: torch.fx.GraphModule,
    *,
    config: "GraphTrainer.Config",
) -> torch.fx.GraphModule:
    """Full recompute plus CPU offload of saved layer boundaries."""
    _full_memory_policy_pass(gm, config=config)
    tag_all_offloadable_activations(
        gm,
        cpu_budget_gb=config.compile.cpu_offload_budget_gb,
    )
    return gm


def full_remat_with_saves(
    gm: torch.fx.GraphModule,
    config: "GraphTrainer.Config",
    save_nodes: Iterable[torch.fx.Node],
) -> torch.fx.GraphModule:
    """Recompute everything except ``save_nodes`` and layer boundaries.

    Every TPU selective policy tags the graph through this one function, so
    none of them can drop the FSDP contract: with
    ``reshard_after_forward=False`` (ZeRO-2) the all-gather outputs stay
    ``MUST_SAVE`` whatever else the policy chose to keep.
    """
    force_save_nodes = set(save_nodes)
    force_save_nodes |= _configured_fsdp_force_save_nodes(gm, config) or set()
    return tag_sac_policy(
        gm,
        policy_fn=_make_full_memory_policy(),
        force_save_nodes=force_save_nodes,
    )


def _saved_bytes(node: torch.fx.Node) -> int:
    """Bytes of a node's outputs, from the fake values FX recorded.

    These are logical sizes (numel times element size); on-device padding or
    tiling is not counted.
    """
    value = node.meta["val"]
    values = value if isinstance(value, (tuple, list)) else (value,)
    return sum(
        int(v.numel()) * v.element_size()
        for v in values
        if isinstance(v, torch.Tensor)
    )


def _log_region(name: str, selected: int, candidates: int, nbytes: int) -> None:
    logger.info(
        f"tpu_selective: {name}: saving {selected}/{candidates} candidates, "
        f"{nbytes / 1024**3:.3f} GiB (logical)"
    )


def _in_last_n_layers(
    nodes: list[torch.fx.Node], name: str, n_layers: int
) -> list[torch.fx.Node]:
    """Keep the ``nodes`` in the ``n_layers`` highest-numbered layers."""
    layer_ids = {_get_layer_id(node) for node in nodes}
    if _NOT_IN_LAYERS in layer_ids:
        raise ValueError(
            f"save_last_n_layers limits {name!r}, but some of its "
            "values are outside the transformer layers."
        )
    kept_layer_ids = set(sorted(layer_ids)[-n_layers:])
    return [node for node in nodes if _get_layer_id(node) in kept_layer_ids]


def select_saves(
    gm: torch.fx.GraphModule,
    regions: Sequence[SaveRegion],
    last_n_layers: Mapping[str, int],
) -> set[torch.fx.Node]:
    """Choose which candidate nodes of ``regions`` to save.

    A region named in ``last_n_layers`` is saved only in its last N layers:
    backward reaches later layers first, so their values are held for the
    shortest time. Other regions are saved in every layer.

    Raises if a region matches no forward nodes, so a model or tracing change
    that hides its values fails loudly instead of quietly recomputing them.
    """
    selected: set[torch.fx.Node] = set()
    for region in regions:
        candidates = region.select(gm)
        if not candidates:
            raise ValueError(
                f"Save region {region.name!r} matched no forward nodes; the "
                "model or its tracing no longer exposes it."
            )
        nodes = candidates
        if region.name in last_n_layers:
            nodes = _in_last_n_layers(nodes, region.name, last_n_layers[region.name])
        selected.update(nodes)
        region_bytes = sum(_saved_bytes(node) for node in nodes)
        _log_region(region.name, len(nodes), len(candidates), region_bytes)
    total_bytes = sum(_saved_bytes(node) for node in selected)
    logger.info(
        f"tpu_selective: saving {total_bytes / 1024**3:.3f} GiB in total (logical)"
    )
    return selected


def resolve_save_regions(
    save_regions: Sequence[str],
    last_n_layers: Mapping[str, int],
    policy: str = "tpu_selective",
) -> list[SaveRegion]:
    """Check the save-region settings and return the regions they name.

    ``save_regions`` (``compile.save_regions``) are saved in every
    layer. ``last_n_layers`` (``compile.save_last_n_layers``) maps
    regions to save only in their last N layers. Each region goes in one of
    the two.
    """
    known = ", ".join(sorted(SAVE_REGIONS))
    names = [*save_regions, *last_n_layers]
    if not names:
        raise ValueError(
            f"memory_policy={policy!r} needs a region in "
            "save_regions or save_last_n_layers; "
            f"known regions: {known}."
        )
    unknown = [name for name in names if name not in SAVE_REGIONS]
    if unknown:
        raise ValueError(f"Unknown save regions {unknown}; known regions: {known}.")
    if len(set(save_regions)) != len(save_regions):
        raise ValueError(
            f"Duplicate entries in save_regions: {list(save_regions)}."
        )
    in_both = [name for name in last_n_layers if name in save_regions]
    if in_both:
        raise ValueError(
            f"Save regions {in_both} are in both save_regions and "
            "save_last_n_layers. List each region once: in "
            "save_regions to save it in every layer, or in "
            "save_last_n_layers to save it in its last N layers."
        )
    for name, n_layers in last_n_layers.items():
        if isinstance(n_layers, bool) or not isinstance(n_layers, int) or n_layers < 1:
            raise ValueError(
                f"save_last_n_layers[{name!r}] must be a positive "
                f"integer, got {n_layers!r}."
            )
    return [SAVE_REGIONS[name] for name in names]


@register_memory_policy("tpu_selective")
def _tpu_selective_memory_policy_pass(
    gm: torch.fx.GraphModule,
    *,
    config: "GraphTrainer.Config",
) -> torch.fx.GraphModule:
    """Full recompute, except the configured save regions."""
    last_n_layers = config.compile.save_last_n_layers
    regions = resolve_save_regions(config.compile.save_regions, last_n_layers)
    full_remat_with_saves(gm, config, select_saves(gm, regions, last_n_layers))
    return gm


def _tag_saved(node: torch.fx.Node, policy: CheckpointPolicy) -> None:
    """Tag ``node`` and the getitems that unpack it, which share its tag."""
    for saved in (node, *(u for u in node.users if u.target is operator.getitem)):
        saved.meta["recompute"] = policy


def _select_offload_gdn_nodes(
    gm: torch.fx.GraphModule,
    hbm_save_nodes: set[torch.fx.Node],
    num_offload_layers: int,
) -> set[torch.fx.Node]:
    """Select earlier GDN layers (+ their gated RMSNorm) for async CPU offload."""
    if num_offload_layers <= 0:
        return set()
    gdn_candidates = select_gated_delta(gm)
    hbm_layer_ids = {_get_layer_id(n) for n in hbm_save_nodes if n in gdn_candidates}
    rem_gdn = [n for n in gdn_candidates if _get_layer_id(n) not in hbm_layer_ids]
    if not rem_gdn:
        return set()
    k = min(num_offload_layers, len(rem_gdn))
    if k == len(rem_gdn):
        chosen_gdn = rem_gdn
    elif k == 1:
        chosen_gdn = [rem_gdn[-1]]
    else:
        chosen_idx = {int(round(i * (len(rem_gdn) - 1) / (k - 1))) for i in range(k)}
        for idx in range(len(rem_gdn) - 1, -1, -1):
            if len(chosen_idx) >= k:
                break
            chosen_idx.add(idx)
        chosen_gdn = [rem_gdn[i] for i in sorted(chosen_idx)]
    chosen_layer_ids = {_get_layer_id(n) for n in chosen_gdn}
    norm_nodes = [
        n
        for n in _forward_call_nodes(gm)
        if isinstance(n.target, torch._ops.OpOverload)
        and "rms_norm_gated_fwd" in n.target.name()
        and _get_layer_id(n) in chosen_layer_ids
    ]
    logger.warning(
        "tpu_selective_and_offload: offloading"
        f" {len(chosen_gdn)}/{len(gdn_candidates)} GDN layers"
        f" {sorted(chosen_layer_ids)} (+ {len(norm_nodes)} rms_norm_gated) to CPU"
    )
    return {*chosen_gdn, *norm_nodes}


@register_memory_policy("tpu_selective_and_offload")
def _tpu_selective_and_offload_memory_policy_pass(
    gm: torch.fx.GraphModule,
    *,
    config: "GraphTrainer.Config",
) -> torch.fx.GraphModule:
    """``tpu_selective`` saves kept in HBM, plus CPU offload of layer boundaries.

    The layer boundaries are offloaded as in ``full_and_offload``. The chosen
    save-region values stay on device: backward reads them first, and
    offloading them too would add their bytes to the host link every layer.
    When ``TT_OFFLOAD_GDN_LAYERS`` > 0, earlier GDN layers not kept in HBM are
    additionally offloaded to CPU host RAM via ``ao.offload`` / ``ao.reload``.
    """
    last_n_layers = config.compile.save_last_n_layers
    regions = resolve_save_regions(
        config.compile.save_regions,
        last_n_layers,
        "tpu_selective_and_offload",
    )
    save_nodes = select_saves(gm, regions, last_n_layers)
    offload_gdn_layers = int(os.environ.get("TT_OFFLOAD_GDN_LAYERS", "0"))
    offload_region_nodes = _select_offload_gdn_nodes(gm, save_nodes, offload_gdn_layers)
    # Tag full remat first, so the layer boundaries (plus optional offloaded GDN
    # regions) are the only saved values the offload tagger sends to host.
    full_remat_with_saves(gm, config, offload_region_nodes)
    tag_all_offloadable_activations(
        gm,
        cpu_budget_gb=config.compile.cpu_offload_budget_gb,
    )
    # Then save the HBM region values on device.
    for node in save_nodes:
        _tag_saved(node, CheckpointPolicy.MUST_SAVE)
    return gm
