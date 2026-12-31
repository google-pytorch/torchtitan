# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Finish each layer's expert FSDP all-gathers under its Splash attention.

The expert weight all-gathers run on a SparseCore, serially with the
routed-token gathers that follow routing. Left to itself, the TPU layer
scheduler overlaps at most one of them with attention and queues the rest
behind the dispatch gather, where nothing hides them; meanwhile the SparseCore
idles through attention.

This pass joins the gathered expert weights of a layer with that layer's Splash
output in one optimization barrier. Nothing that reads the Splash output can
start until every expert all-gather is done, so the scheduler issues them
during QKV and Splash. The Splash output is a kernel output, materialized
either way, so the barrier changes no values.

Each layer copy that runs Splash gets its own barrier: the forward, and the
backward copy that recomputes it. A backward copy that reuses a saved Splash
output has no Splash to anchor on and is left alone.

The pass applies to any model whose MoE weights live under a ``moe`` module
(TorchTitan's decoder convention) and whose attention runs Splash: it matches
TorchTPU's dim-d all-gather and the functional all-gather. Layers without both
are left alone; a graph with none raises, since enabling it there is a
configuration error.
"""

from __future__ import annotations

import logging
import operator
from collections import defaultdict

import torch
from torch._inductor.fx_passes.bucketing import (
    is_all_gather_into_tensor,
    is_wait_tensor,
)

from torchtitan.experiments.graph_trainer.common_utils import (
    _get_layer_id,
    _get_module_fqn,
    _NOT_IN_LAYERS,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    _is_recomputed,
    _optimization_barrier,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_memory_policy import (
    _is_splash_forward_op,
    is_gated_delta_op,
)

logger = logging.getLogger(__name__)


# Upstream moved ``layer.moe`` to ``layer.feed_forward``; keep ``.moe.`` for
# models such as Gemma4 while matching only MoE submodules under
# ``.feed_forward.`` so dense FFN weights (e.g. ``.feed_forward.w13``) stay
# excluded.
_MOE_FQN_INFIXES = (
    ".moe.",
    ".feed_forward.routed_experts.",
    ".feed_forward.shared_experts.",
    ".feed_forward.router.",
)


def _is_moe_fqn(fqn: str) -> bool:
    return any(infix in fqn for infix in _MOE_FQN_INFIXES)


def _is_gathered_expert_weight(node: torch.fx.Node) -> bool:
    """A gathered expert weight: TorchTPU's dim-d all-gather, or a funcol wait."""
    fqn = _get_module_fqn(node) + "."
    if (
        node.op != "call_function"
        or not _is_moe_fqn(fqn)
        or ".token_dispatcher." in fqn
    ):
        return False
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor) and not val.is_floating_point():
        return False
    if is_wait_tensor(node):
        return isinstance(node.args[0], torch.fx.Node) and is_all_gather_into_tensor(
            node.args[0]
        )
    return (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target.name() == "tpu::_all_gather_dim"
    )


def _is_gdn_forward_op(target: object) -> bool:
    """Whether ``target`` is a Tokamax KDA/GDN forward (not backward) op."""
    return is_gated_delta_op(target) and "_bwd" not in target.name()


def _is_splash_output(node: torch.fx.Node, under_gdn: bool = False) -> bool:
    """Whether ``node`` is the primal output of an anchor forward op.

    That is ``getitem(splash_or_gdn_fwd, 0)``, or, under ``under_gdn``
    (``compile.graph_split.expert_all_gathers_under_gdn``), a GDN forward
    that returns a single tensor (the primal-only ops
    ``_demote_unused_gdn_residuals_pass`` produces).
    """
    if node.op != "call_function":
        return False
    if under_gdn and _is_gdn_forward_op(node.target):
        return isinstance(node.meta.get("val"), torch.Tensor)
    if not (
        node.target is operator.getitem
        and node.args[1] == 0
        and isinstance(node.args[0], torch.fx.Node)
    ):
        return False
    src_target = node.args[0].target
    return _is_splash_forward_op(src_target) or (
        under_gdn and _is_gdn_forward_op(src_target)
    )


def _layer_copy(node: torch.fx.Node) -> tuple[int, bool, bool]:
    """Which copy of which layer ``node`` belongs to."""
    return (
        _get_layer_id(node),
        _is_recomputed(node),
        bool(node.meta.get("autograd_backward")),
    )


def _reads(node: torch.fx.Node, anchor: torch.fx.Node, order: dict) -> bool:
    """Whether ``node`` depends on ``anchor`` (searching nodes after it)."""
    stack, seen = [node], set()
    while stack:
        current = stack.pop()
        if current is anchor:
            return True
        if current in seen or order.get(current, -1) <= order[anchor]:
            continue
        seen.add(current)
        stack.extend(current.all_input_nodes)
    return False


def apply_expert_all_gathers_under_splash(
    gm: torch.fx.GraphModule, *, under_gdn: bool = False
) -> torch.fx.GraphModule:
    """Joins each layer's gathered expert weights with its anchor output.

    Args:
        gm: The joint graph, modified in place.
        under_gdn: Also anchor under the Tokamax GDN forward ops. Qwen3.5's
            GatedDeltaNet layers have no Splash attention, so by default their
            expert all-gathers have no compute to hide under
            (``compile.graph_split.expert_all_gathers_under_gdn``).

    Returns:
        ``gm``.
    """
    gathered: dict[tuple, list[torch.fx.Node]] = defaultdict(list)
    splash: dict[tuple, torch.fx.Node] = {}
    for node in gm.graph.nodes:
        if _get_layer_id(node) == _NOT_IN_LAYERS:
            continue
        if _is_gathered_expert_weight(node):
            gathered[_layer_copy(node)].append(node)
        elif _is_splash_output(node, under_gdn):
            splash[_layer_copy(node)] = node

    order = {node: index for index, node in enumerate(gm.graph.nodes)}
    barriers = 0
    skipped_prequant = 0
    for layer_copy, weights in gathered.items():
        anchor = splash.get(layer_copy)
        if anchor is None:
            continue
        # A gather computed from the Splash output (e.g. the MoE token
        # dispatch gather) cannot be joined with it: that would be a cycle.
        weights = [w for w in weights if not _reads(w, anchor, order)]
        # A BF16 weight read only by a pre-quantized FP8 op stays out, so XLA
        # DCE can drop its gather (see `_is_ignored_prequant_weight`).
        live = [w for w in weights if not _is_ignored_prequant_weight(w)]
        skipped_prequant += len(weights) - len(live)
        weights = live
        if not weights:
            continue
        values = [anchor, *weights]
        users = {value: list(value.users) for value in values}
        with gm.graph.inserting_after(anchor):
            barrier = gm.graph.call_function(_optimization_barrier, args=tuple(values))
        barrier.meta = {**anchor.meta, "val": tuple(v.meta["val"] for v in values)}

        # The weights' gather chains depend only on parameters; move the parts
        # traced after the anchor ahead of the barrier.
        hoisted: set[torch.fx.Node] = set()

        def hoist(node: torch.fx.Node) -> None:
            if order.get(node, -1) <= order[anchor] or node in hoisted:
                return
            hoisted.add(node)
            for input_node in node.all_input_nodes:
                hoist(input_node)
            barrier.prepend(node)

        for weight in weights:
            hoist(weight)

        insertion_point = barrier
        for index, value in enumerate(values):
            with gm.graph.inserting_after(insertion_point):
                output = gm.graph.call_function(operator.getitem, args=(barrier, index))
            output.meta = {**value.meta}
            insertion_point = output
            for user in users[value]:
                if (
                    _layer_copy(user) == layer_copy
                    and order.get(user, len(order)) > order[anchor]
                    and user not in hoisted
                ):
                    user.replace_input_with(value, output)
        barriers += 1

    if not barriers:
        if skipped_prequant:
            # Every gathered weight was a dead BF16 pre-quantization input:
            # nothing to join, and nothing misconfigured.
            logger.info(
                "expert_all_gathers_under_splash: all %d gathered weights feed"
                " only pre-quantized FP8 ops; no barriers",
                skipped_prequant,
            )
            return gm
        raise ValueError(
            "expert_all_gathers_under_splash found no layer with both gathered "
            "MoE weights and a Splash attention output"
        )
    gm.graph.lint()
    gm.recompile()
    logger.info(
        "Joined the expert all-gathers of %d layer copies with their Splash output",
        barriers,
    )
    return gm


def _is_large_weight_all_gather(
    node: torch.fx.Node, min_bytes: int = 128 * 1024**2
) -> bool:
    """Match an MoE expert weight all-gather inside a scan body.

    Always excludes ``tpu::_all_gather_dim(..., dim=0)`` (Ring-of-Experts token
    gathers) and ``.token_dispatcher.`` collectives. When ``.moe.`` module FQN
    metadata is present inside the scan body, matches any MoE expert weight
    gather regardless of size; otherwise falls back to ``min_bytes`` so
    scan-body ``functional_call`` graphs without FQN metadata still match large
    expert weight gathers.
    """
    if node.op != "call_function":
        return False
    val = node.meta.get("val")
    if not (isinstance(val, torch.Tensor) and val.is_floating_point()):
        return False
    is_ag_dim = (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target.name() == "tpu::_all_gather_dim"
    )
    if is_ag_dim:
        if len(node.args) < 2 or node.args[1] == 0:
            return False
    elif not (
        is_wait_tensor(node)
        and isinstance(node.args[0], torch.fx.Node)
        and is_all_gather_into_tensor(node.args[0])
    ):
        return False
    fqn = _get_module_fqn(node) + "."
    if ".token_dispatcher." in fqn:
        return False
    if _is_moe_fqn(fqn):
        return True
    # FP8 weights (1 byte/elem) hold the same parameter count at half the bytes
    # of BF16 (2 bytes/elem): compare 1-byte FP8 at its BF16-equivalent size so
    # e.g. a 128 MiB e4m3 W2 gather still clears a 200 MiB BF16 threshold
    # without catching 128 MiB BF16 attention projections.
    effective_bytes = val.numel() * max(2, val.element_size())
    return effective_bytes >= min_bytes


_VIEW_NAMES = (
    "view",
    "reshape",
    "transpose",
    "permute",
    "slice",
    "expand",
    "clone",
    "_to_copy",
    # `_ChunkWeight.apply` (ep_token_chunks >= 2) hands each chunk an alias or
    # a detached view of the gathered weight.
    "alias",
    "detach",
)


def _is_view_op(target: object) -> bool:
    """Whether ``target`` returns one view of its input.

    By name, or ``OpOverload.is_view`` for single-tensor ops. Multi-output views
    (``split``, ``unbind``, ``chunk``) are excluded: the barrier-placement walk
    would otherwise wrap their tuple output.
    """
    if any(v in str(target) for v in _VIEW_NAMES):
        return True
    if not (
        isinstance(target, torch._ops.OpOverload)
        and getattr(target, "is_view", False)
    ):
        return False
    returns = target._schema.returns
    return len(returns) == 1 and str(returns[0].type) == "Tensor"


def _is_ignored_prequant_weight(node: torch.fx.Node) -> bool:
    """Whether ``node`` is a BF16 weight kept only for FP8 prequant grad routing.

    Pre-quantized FP8 expert ops (``tt_experts::fp8_*_pre``) take both the
    gathered e4m3 weight and the BF16 gathered weight, ignoring the BF16 value
    so XLA DCE drops its forward all-gather. Putting that BF16 weight into an
    optimization barrier alongside a live anchor would keep the BF16 all-gather
    alive.
    """
    val = node.meta.get("val")
    if not (isinstance(val, torch.Tensor) and val.element_size() > 1):
        return False
    if not node.users:
        return False
    seen: set[torch.fx.Node] = set()
    stack = list(node.users)
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        if u.op != "call_function":
            return False
        if _is_view_op(u.target):
            # Follow views to their readers. A view nobody reads (left over
            # from tracing) neither keeps the BF16 value live nor routes it.
            stack.extend(u.users)
            continue
        if not isinstance(u.target, torch._ops.OpOverload):
            return False
        op_name = u.target.name().split(".")[0]
        if not (
            op_name.startswith("tt_experts::fp8_") and op_name.endswith("_pre")
        ):
            return False
    return True


def _is_gdn_backward_op(target: object) -> bool:
    """Whether ``target`` is a Tokamax/fused GDN backward op."""
    return is_gated_delta_op(target) and "_bwd" in target.name()


def _is_splash_backward_op(target: object) -> bool:
    """Whether ``target`` is a Tokamax/Pallas Splash attention backward op."""
    return (
        isinstance(target, torch._ops.OpOverload)
        and "splash_attn_bwd" in target.name()
    )


def _is_bwd_anchor_output(node: torch.fx.Node) -> bool:
    """Primary output ``getitem(op, 0)`` (or single-tensor output) of Splash/GDN bwd."""
    if node.op != "call_function":
        return False
    if _is_gdn_backward_op(node.target) or _is_splash_backward_op(node.target):
        return isinstance(node.meta.get("val"), torch.Tensor)
    if (
        node.target is operator.getitem
        and len(node.args) >= 2
        and node.args[1] == 0
        and isinstance(node.args[0], torch.fx.Node)
    ):
        src_target = node.args[0].target
        return _is_splash_backward_op(src_target) or _is_gdn_backward_op(
            src_target
        )
    return False


def _apply_to_scan_body(
    sub_gm: torch.fx.GraphModule,
    sub_name: str = "",
    include_bwd: bool = False,
    min_bytes: int = 128 * 1024**2,
) -> int:
    order = {node: index for index, node in enumerate(sub_gm.graph.nodes)}
    # Inside scan bodies (functional_call), _get_layer_id returns _NOT_IN_LAYERS.
    # Match anchors (GDN / Splash forward outputs, plus backward outputs when
    # `include_bwd=True`) and MoE expert weight all-gathers in topological order.
    anchors: list[torch.fx.Node] = []
    large_ags: list[torch.fx.Node] = []
    for node in sub_gm.graph.nodes:
        if _is_splash_output(node, under_gdn=True) or (
            include_bwd and _is_bwd_anchor_output(node)
        ):
            anchors.append(node)
        elif _is_large_weight_all_gather(node, min_bytes=min_bytes):
            large_ags.append(node)

    if not anchors or not large_ags:
        logger.debug(
            "[scan_expert_ag_under_attn] %s: skipped (anchors=%d, large_ags=%d)",
            sub_name,
            len(anchors),
            len(large_ags),
        )
        return 0

    # Assign each large expert weight all-gather to the latest anchor that
    # precedes its first non-view consumer (the MoE GMM op consuming w1/w3/w2).
    # Unwrap single-user view chains so the barrier output feeds the post-anchor
    # MoE consumers directly.
    by_anchor: dict[int, list[torch.fx.Node]] = defaultdict(list)
    for w in large_ags:
        cur = w
        while len(cur.users) == 1:
            only_u = next(iter(cur.users))
            if (
                only_u.op == "call_function"
                and _is_view_op(only_u.target)
                and only_u.users
            ):
                cur = only_u
            else:
                break
        if _is_ignored_prequant_weight(cur):
            continue
        first_use = min((order[u] for u in cur.users if u in order), default=-1)
        best_idx = -1
        for idx, anc in enumerate(anchors):
            if order[anc] < first_use:
                best_idx = idx
        if best_idx >= 0:
            by_anchor[best_idx].append(cur)

    barriers = 0
    for idx, weights in sorted(by_anchor.items()):
        order = {node: index for index, node in enumerate(sub_gm.graph.nodes)}
        anchor = anchors[idx]
        weights = [w for w in weights if not _reads(w, anchor, order)]
        if not weights:
            continue
        values = [anchor, *weights]
        users = {value: list(value.users) for value in values}
        with sub_gm.graph.inserting_after(anchor):
            barrier = sub_gm.graph.call_function(
                _optimization_barrier, args=tuple(values)
            )
        barrier.meta = {**anchor.meta, "val": tuple(v.meta["val"] for v in values)}

        hoisted: set[torch.fx.Node] = set()

        def hoist(node: torch.fx.Node) -> None:
            if order.get(node, -1) <= order[anchor] or node in hoisted:
                return
            hoisted.add(node)
            for input_node in node.all_input_nodes:
                hoist(input_node)
            barrier.prepend(node)

        for weight in weights:
            hoist(weight)

        insertion_point = barrier
        for index, value in enumerate(values):
            with sub_gm.graph.inserting_after(insertion_point):
                output = sub_gm.graph.call_function(
                    operator.getitem, args=(barrier, index)
                )
            output.meta = {**value.meta}
            insertion_point = output
            for user in users[value]:
                if order.get(user, len(order)) > order[anchor] and user not in hoisted:
                    user.replace_input_with(value, output)
        barriers += 1

    if barriers:
        sub_gm.graph.lint()
        sub_gm.recompile()
    logger.info(
        "[scan_expert_ag_under_attn] %s: anchors=%d large_ags=%d -> joined %d barriers (weights/barrier=%s)",
        sub_name,
        len(anchors),
        len(large_ags),
        barriers,
        [len(by_anchor[k]) for k in sorted(by_anchor)],
    )
    return barriers


def apply_scan_expert_all_gathers_under_attn(
    gm: torch.fx.GraphModule,
    example_inputs=None,
    *,
    include_bwd: bool = False,
    min_bytes: int = 128 * 1024**2,
) -> torch.fx.GraphModule:
    """Join each scan layer's MoE expert weight all-gathers with its GDN/Splash output."""
    del example_inputs
    total_barriers = 0
    subgraphs = 0
    seen_subs: set[str] = set()
    for node in gm.graph.nodes:
        if (
            node.op == "call_function"
            and node.target is torch.ops.higher_order.scan
            and node.args
            and isinstance(node.args[0], torch.fx.Node)
            and node.args[0].op == "get_attr"
        ):
            sub_name = str(node.args[0].target)
            if sub_name in seen_subs:
                continue
            seen_subs.add(sub_name)
            sub_gm = getattr(gm, sub_name, None)
            if isinstance(sub_gm, torch.fx.GraphModule):
                n = _apply_to_scan_body(
                    sub_gm,
                    sub_name=sub_name,
                    include_bwd=include_bwd,
                    min_bytes=min_bytes,
                )
                if n:
                    subgraphs += 1
                    total_barriers += n
    logger.info(
        "[scan_expert_ag_under_attn] Total: joined %d barriers across %d scan subgraphs",
        total_barriers,
        subgraphs,
    )
    return gm
