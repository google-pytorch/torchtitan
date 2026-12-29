# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FX pass: bound in-flight chunks in sequence-chunked MoE EP layers.

When ``TpuRoutedExperts`` splits ``T`` tokens into ``C`` sequence chunks, each
chunk runs ``dispatch -> inner_experts -> combine`` independently. Without
cross-chunk scheduling edges, XLA can launch all ``C`` chunks' collectives and
gathers ahead of their consumers (especially in activation-rematerialized
backward), keeping ``C`` copies of the ``(ep_size * (T / C) * top_k, D)``
expert buffers live simultaneously (``O(ep_size * T * top_k)`` HBM instead of
``O(ep_size * (T / C) * top_k)``).

Inserting ``_optimization_barrier`` between chunk ``k - W``'s exits (including
any completed intra-layer FP32 weight-gradient accumulation ops) and chunk
``k``'s entry inputs bounds simultaneously live chunks to ``W`` (default
``W = 2`` for double-buffered SparseCore/TensorCore pipelining) in both forward
and backward.
"""

from __future__ import annotations

from collections import defaultdict
import logging
import operator
from typing import Any

import torch

from torchtitan.experiments.graph_trainer.common_utils import (
    _MODULE_FQN,
    _get_layer_id,
    _get_module_fqn,
    _is_backward_node,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    _optimization_barrier,
)

logger = logging.getLogger(__name__)


_CHUNK_IDX_KEY = "ep_chunk_idx"
_MAX_INFLIGHT_KEY = "ep_max_inflight_chunks"
# Set on each chunk's `_ChunkWeight` (`TpuRoutedExperts._forward_ep`).
_CHUNK_WEIGHT_KEY = "ep_chunk_weight"
_DEFAULT_MAX_INFLIGHT_CHUNKS = 2
# Set on each chunk's dispatch/combine (`TokenDispatcher`
# `@annotate_fn({"EP": "dispatch" | "combine"})`).
_EP_STAGE_KEY = "EP"
_EP_CHUNK_START_STAGES = frozenset({"dispatch", "combine"})
_SCAN = torch.ops.higher_order.scan


def _chunk_idx(node: torch.fx.Node) -> int | None:
    custom = node.meta.get("custom")
    if not isinstance(custom, dict) or _CHUNK_IDX_KEY not in custom:
        return None
    return int(custom[_CHUNK_IDX_KEY])


def _max_inflight_chunks(node: torch.fx.Node) -> int:
    custom = node.meta.get("custom")
    if not isinstance(custom, dict):
        return _DEFAULT_MAX_INFLIGHT_CHUNKS
    return max(1, int(custom.get(_MAX_INFLIGHT_KEY, _DEFAULT_MAX_INFLIGHT_CHUNKS)))


def _from_first_ep_stage(chunk_nodes: list[torch.fx.Node]) -> list[torch.fx.Node]:
    """The chunk's nodes from its first EP dispatch/combine node on.

    Nodes before the first EP stage can be work shared by all chunks that only
    carries one chunk's annotation: in the scan backward body, all chunks use
    one set of views of the unsharded expert weight, annotated as chunk 0's and
    placed where the first chunk to run (the last one) needs them. Counting
    them would make chunk 0 start before every other chunk, so its barrier
    would be skipped.

    Matching both ``dispatch`` and ``combine`` handles backward chunks with
    activation rematerialization (dispatch recomputed first) as well as
    backward chunks without dispatch recompute (where autograd runs
    ``combine_bwd -> experts_bwd -> dispatch_bwd``). Without either stage
    annotation the chunk is kept whole.
    """
    for idx, node in enumerate(chunk_nodes):
        custom = node.meta.get("custom")
        if (
            isinstance(custom, dict)
            and custom.get(_EP_STAGE_KEY) in _EP_CHUNK_START_STAGES
        ):
            return chunk_nodes[idx:]
    return chunk_nodes


def _reads_shared_chunk_weight(node: torch.fx.Node) -> bool:
    """True for a chunk's view of the layer's shared unsharded expert weight.

    With FP32 cross-chunk weight-gradient accumulation, each chunk reads the
    unsharded expert weight through a ``_ChunkWeight`` view. The weight it
    reads is never a chunk-entry barrier operand, in forward or in backward
    (where ZeRO-3 rematerialization recomputes the all-gather and the views
    for the backward chunks). Ordering is unaffected: every chunk reads the
    same weight. The per-chunk FP32 dW partials and their running
    ``aten.add`` accumulators are chunk exits, not entries, so they stay
    barrier operands. Only the view is matched, not the FP32 cast of its
    gradient that carries the same annotation in backward.
    """
    custom = node.meta.get("custom")
    return (
        isinstance(custom, dict)
        and bool(custom.get(_CHUNK_WEIGHT_KEY))
        and bool(getattr(node.target, "is_view", False))
    )


def _apply_ep_chunk_barriers_to_graph(
    gm: torch.fx.GraphModule,
    *,
    in_scan_body: bool = False,
) -> tuple[int, int]:
    """Insert chunk barriers into a single FX GraphModule (top-level or scan body)."""
    graph = gm.graph
    nodes = list(graph.nodes)
    order = {node: idx for idx, node in enumerate(nodes)}

    by_layer_phase: dict[tuple[int, bool], dict[int, list[torch.fx.Node]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    # Unchunked nodes of each (layer, phase) in graph order: the only
    # candidates for "completed after chunk k - W", so each chunk scans its own
    # layer's bucket instead of the whole joint graph. PyTorch autograd does
    # not attach ``seq_nr`` or ``autograd_backward`` to cross-chunk weight-grad
    # accumulation ``aten.add`` ops (``setup_stacktrace_preservation_hooks``
    # resets both in the node posthook before ``InputBuffer::add`` runs), so
    # unchunked nodes with ``layer_id < 0`` inherit their bucket when all of
    # their input nodes belong to the same ``(layer_id, is_bwd)`` bucket.
    unchunked: dict[tuple[int, bool], list[torch.fx.Node]] = defaultdict(list)
    node_key: dict[torch.fx.Node, tuple[int, bool]] = {}
    for node in nodes:
        if node.op != "call_function":
            continue
        cidx = _chunk_idx(node)
        layer_id = _get_layer_id(node)
        if cidx is not None:
            if layer_id < 0:
                if not in_scan_body:
                    continue
                layer_id = 0
            key = (layer_id, _is_backward_node(node))
            by_layer_phase[key][cidx].append(node)
            node_key[node] = key
            continue
        if not node.all_input_nodes:
            continue
        if layer_id >= 0:
            key = (layer_id, _is_backward_node(node))
        else:
            inp_keys = {node_key.get(inp) for inp in node.all_input_nodes}
            if len(inp_keys) != 1 or None in inp_keys:
                continue
            key = next(iter(inp_keys))  # type: ignore[assignment]
        unchunked[key].append(node)
        node_key[node] = key

    if not by_layer_phase:
        return 0, 0

    plans: list[
        tuple[
            bool,
            torch.fx.Node,
            dict[torch.fx.Node, list[torch.fx.Node]],
            list[torch.fx.Node],
        ]
    ] = []

    for (layer_id, is_bwd), chunk_map in by_layer_phase.items():
        ordered_chunks = sorted(
            (_from_first_ep_stage(grp) for grp in chunk_map.values()),
            key=lambda grp: order[grp[0]],
        )
        max_inflight = _max_inflight_chunks(ordered_chunks[0][0])
        if len(ordered_chunks) <= max_inflight:
            continue

        completed_prev: set[torch.fx.Node] = set()
        for seq_pos in range(max_inflight, len(ordered_chunks)):
            curr_nodes = ordered_chunks[seq_pos]
            curr_set = set(curr_nodes)
            first_curr = curr_nodes[0]
            first_curr_pos = order[first_curr]

            prev_chunk_nodes = ordered_chunks[seq_pos - max_inflight]
            if order[prev_chunk_nodes[-1]] >= first_curr_pos:
                continue

            completed_curr: set[torch.fx.Node] = set().union(
                *ordered_chunks[: seq_pos - max_inflight + 1]
            )
            for candidate in unchunked[(layer_id, is_bwd)]:
                if order[candidate] >= first_curr_pos:
                    break
                if candidate not in completed_curr and all(
                    inp in completed_curr for inp in candidate.all_input_nodes
                ):
                    completed_curr.add(candidate)

            newly_completed = completed_curr - completed_prev
            completed_prev = completed_curr

            prev_exits = [
                exit_node
                for exit_node in sorted(newly_completed, key=order.__getitem__)
                if order[exit_node] < first_curr_pos
                and isinstance(exit_node.meta.get("val"), torch.Tensor)
                and any(user not in completed_curr for user in exit_node.users)
            ]
            if not prev_exits:
                continue

            entry_users: dict[torch.fx.Node, list[torch.fx.Node]] = {}
            for curr_node in curr_nodes:
                if _reads_shared_chunk_weight(curr_node):
                    continue
                for inp in curr_node.all_input_nodes:
                    if (
                        inp in curr_set
                        or inp.op != "call_function"
                        or order[inp] >= first_curr_pos
                        or not isinstance(inp.meta.get("val"), torch.Tensor)
                    ):
                        continue
                    users = entry_users.setdefault(inp, [])
                    if curr_node not in users:
                        users.append(curr_node)

            prev_exits_unique = [
                exit_node
                for exit_node in prev_exits
                if exit_node not in entry_users
            ]
            if not entry_users or not prev_exits_unique:
                continue

            plans.append((is_bwd, first_curr, entry_users, prev_exits_unique))

    if not plans:
        return 0, 0

    n_fwd_barriers = 0
    n_bwd_barriers = 0
    for is_bwd, first_curr, entry_users, prev_exits_unique in plans:
        entries = list(entry_users.keys())
        boundaries = (*entries, *prev_exits_unique)
        curr_fqn = _get_module_fqn(first_curr)
        curr_stack = first_curr.meta.get("nn_module_stack")

        with graph.inserting_before(first_curr):
            barrier = graph.call_function(
                _optimization_barrier,
                args=boundaries,
            )
            barrier.meta["val"] = tuple(b.meta["val"] for b in boundaries)
            barrier.meta["custom"] = {_MODULE_FQN: curr_fqn}
            if curr_stack is not None:
                barrier.meta["nn_module_stack"] = curr_stack.copy()
            if is_bwd:
                barrier.meta["autograd_backward"] = True

            for idx, entry in enumerate(entries):
                output = graph.call_function(
                    operator.getitem,
                    args=(barrier, idx),
                )
                output.meta = entry.meta.copy()
                output.meta["custom"] = dict(entry.meta.get("custom", {}))
                output.meta["custom"][_MODULE_FQN] = curr_fqn
                if curr_stack is not None:
                    output.meta["nn_module_stack"] = curr_stack.copy()
                if is_bwd:
                    output.meta["autograd_backward"] = True
                else:
                    output.meta.pop("autograd_backward", None)
                for user in entry_users[entry]:
                    user.replace_input_with(entry, output)

        if is_bwd:
            n_bwd_barriers += 1
        else:
            n_fwd_barriers += 1

    graph.lint()
    gm.recompile()
    return n_fwd_barriers, n_bwd_barriers


def _scan_bodies(gm: torch.fx.GraphModule) -> list[torch.fx.GraphModule]:
    """The unique body graph modules of ``higher_order.scan`` calls in ``gm``."""
    bodies = []
    visited: set[int] = set()
    for node in gm.graph.nodes:
        if node.op != "call_function" or node.target is not _SCAN or not node.args:
            continue
        body = node.args[0]
        if isinstance(body, torch.fx.Node) and body.op == "get_attr":
            body = getattr(gm, str(body.target), None)
        if isinstance(body, torch.fx.GraphModule) and id(body) not in visited:
            visited.add(id(body))
            bodies.append(body)
    return bodies


def _warn_if_backward_chunks_unannotated(
    graphs: list[torch.fx.GraphModule],
) -> None:
    """Warns when forward chunks are annotated but no backward chunk is.

    The backward chunks then get no barriers, so all of them can be live at
    once. The usual cause is a re-trace that drops node annotations, as the
    scan backward body did before ``scan_backward_patch`` kept them.
    Forward-only graphs (no backward nodes at all) are skipped.
    """
    has_backward = any(
        _is_backward_node(node) for gm in graphs for node in gm.graph.nodes
    )
    if not has_backward:
        return
    phases = {
        _is_backward_node(node)
        for gm in graphs
        for node in gm.graph.nodes
        if node.op == "call_function" and _chunk_idx(node) is not None
    }
    if phases == {False}:
        logger.warning(
            "[insert_ep_chunk_barriers] found forward EP chunks but no "
            "backward ones in %d graph(s): backward chunks are unbounded. "
            "Check that the backward graph keeps the '%s' annotation.",
            len(graphs),
            _CHUNK_IDX_KEY,
        )


def apply_ep_chunk_barrier_pass(
    gm: torch.fx.GraphModule,
    example_inputs: Any = None,
) -> torch.fx.GraphModule:
    """Insert ``_optimization_barrier`` to cap live MoE EP sequence chunks.

    Applies to both the top-level graph (graph-split / unrolled layers) and
    every ``torch.ops.higher_order.scan`` body subgraph (scanned layers).
    """
    del example_inputs
    bodies = _scan_bodies(gm)
    n_fwd_barriers, n_bwd_barriers = _apply_ep_chunk_barriers_to_graph(
        gm, in_scan_body=False
    )
    for body_gm in bodies:
        body_fwd, body_bwd = _apply_ep_chunk_barriers_to_graph(
            body_gm, in_scan_body=True
        )
        n_fwd_barriers += body_fwd
        n_bwd_barriers += body_bwd

    _warn_if_backward_chunks_unannotated([gm, *bodies])
    if n_fwd_barriers or n_bwd_barriers:
        logger.info(
            "[insert_ep_chunk_barriers] inserted %d forward + %d backward chunk barriers",
            n_fwd_barriers,
            n_bwd_barriers,
        )
    return gm


__all__ = ["apply_ep_chunk_barrier_pass"]
