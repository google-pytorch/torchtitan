# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gather the next layer's weights one step early in the backward scan.

The backward scan body for layer ``i`` re-gathers layer ``i``'s weights
(``scan_fsdp.gather_slice``, recomputed under ``scan_remat_policy``) and the
first ones are needed at once: with the Splash output saved, the body starts by
recomputing the attention output projection ``wo`` from it. XLA does not move a
collective across ``while`` iterations, so that gather has nothing to hide
under. In DeepSeek-V3 671B bf16 on 256 chips (tpu7x) that gather,
bf16[16384,7168], waits 5 ms per layer exposed, 289 ms/step.

This pass carries the gathered weights instead, as Lineage does
(``maxtext/src/maxtext/experimental/lineage/ops.py:1220-1232``):

    before                            after
    body(row):                        init: W[L-1] = gather(stack[L-1])
      W = gather(stack[row])          body(row, W):
      ... bwd(W) ...                    W_next = gather(stack[max(row-1, 0)])
                                        ... bwd(W) ...
                                        return ..., W_next

``row - 1`` is the next layer the reverse loop visits (``scan_backward_patch``:
the backward runs over a row index, from ``L - 1`` down to 0). The gather has no
input from the body's compute, so the scheduler can start it at the top of the
body and finish it at the end. Values are unchanged. Costs: one more layer of
gathered weights resident, and one redundant gather of layer 0 in the last
step.

Every all-gather whose inputs are only the row index and loop-invariant stacks
moves, which is what makes it a weight gather; a gather that reads activations
or a carry (MoE token gathers) stays in the body. So do the gathers of 1-D
weights (the norm scales): XLA lowers those to one synchronous all-reduce, not
an async gather. Carried, XLA schedules it at the end of the body instead of
the top, and its exposed wait grows (same 256-chip setup: 22.5 -> 202.5
ms/step).
"""

from __future__ import annotations

import contextlib
import logging
import operator

import torch
from torch import fx
from torch._guards import detect_fake_mode
from torch._inductor.fx_passes.bucketing import (
    is_all_gather_into_tensor,
    is_wait_tensor,
)
try:
    from torch_tpu._internal.compile.scan import SCAN_REVERSE_ANNOTATION
except ImportError:
    SCAN_REVERSE_ANNOTATION = "torch_tpu_scan_reverse"

from torchtitan.experiments.tpu.graph_trainer.collectives import op_name
from torchtitan.experiments.tpu.graph_trainer.passes.expert_all_gathers_under_splash import (
    _is_ignored_prequant_weight,
)

logger = logging.getLogger(__name__)

_SCAN = torch.ops.higher_order.scan


def _is_reverse_by_index_scan(node: fx.Node) -> bool:
    """A backward scan in ``scan_backward_patch``'s form: xs = one int64 index."""
    if not (
        node.op == "call_function"
        and node.target is _SCAN
        and node.meta.get("autograd_backward")
    ):
        return False
    xs = node.args[2]
    if len(xs) != 1:
        return False
    val = xs[0].meta.get("val")
    return (
        isinstance(val, torch.Tensor) and val.dim() == 1 and val.dtype == torch.int64
    )


def body_runs_in_reverse(body: fx.GraphModule) -> bool:
    """Whether torch_tpu runs this scan body's loop backwards.

    The test torch_tpu applies (`scan._body_asks_for_reverse`).
    """
    return any(
        (node.meta.get("custom") or {}).get(SCAN_REVERSE_ANNOTATION, False)
        for node in body.graph.nodes
    )


def _rows_descend(scan: fx.Node, body: fx.GraphModule) -> bool:
    """Whether the loop visits rows L-1, ..., 0, as the rewrite assumes.

    ``scan_backward_patch._scan_over_descending_index`` emits one of two forms:
    ``arange(L)`` with a body that asks torch_tpu to run the loop in reverse
    (TPU), or ``arange(L - 1, -1, -1)`` run forwards (elsewhere). In any other
    form, e.g. a body whose annotation a later pass dropped, each step would
    read another layer's weights.
    """
    index = scan.args[2][0]
    n_rows = index.meta["val"].shape[0]
    ascending = index.target is torch.ops.aten.arange.default
    descending = index.target is torch.ops.aten.arange.start_step and tuple(
        index.args
    ) == (n_rows - 1, -1, -1)
    reversed_loop = body_runs_in_reverse(body)
    return (ascending and reversed_loop) or (descending and not reversed_loop)


def is_gathered_tensor(node: fx.Node) -> bool:
    """A floating-point all-gather result: TorchTPU's dim-d op or a funcol wait."""
    val = node.meta.get("val")
    if not (isinstance(val, torch.Tensor) and val.is_floating_point()):
        return False
    if is_wait_tensor(node):
        return isinstance(node.args[0], fx.Node) and is_all_gather_into_tensor(
            node.args[0]
        )
    return op_name(node) == "tpu::_all_gather_dim"


# What a weight gather does to a parameter row on its way to the collective
# (`scan_fsdp.gather_slice`: pick the row, cast to the compute dtype, fold rows,
# gather). Anything else in the chain is compute and stays in the body.
_GATHER_CHAIN_OPS = frozenset({
    "aten::index_select",
    "aten::squeeze",
    "aten::view",
    "aten::reshape",
    "aten::_unsafe_view",
    "aten::clone",
    "aten::_to_copy",
    "prims::convert_element_type",
    "aten::alias",
    "aten::detach",
    "aten::t",
    "aten::transpose",
    "aten::permute",
    "aten::slice",
    "aten::select",
    "_c10d_functional::all_gather_into_tensor",
    "_c10d_functional::wait_tensor",
    "tpu::_all_gather_dim",
})

# Functionalized `*_copy` view counterparts emitted inside `scan` subgraphs by
# AOTAutograd (e.g. `_fold_rows` -> `aten::view_copy` and
# `_movedim_all_gather_tensor` -> `aten::permute_copy`). Opt-in via
# `compile.scan_weight_prefetch_include_copy_views`.
_GATHER_CHAIN_COPY_VIEW_OPS = frozenset({
    "aten::squeeze_copy",
    "aten::view_copy",
    "aten::alias_copy",
    "aten::detach_copy",
    "aten::t_copy",
    "aten::transpose_copy",
    "aten::permute_copy",
    "aten::slice_copy",
    "aten::select_copy",
})


def _is_gather_chain_op(
    node: fx.Node, *, include_copy_views: bool = False
) -> bool:
    target = node.target
    if not isinstance(target, torch._ops.OpOverload):
        return False
    name = target._schema.name
    return name in _GATHER_CHAIN_OPS or (
        include_copy_views and name in _GATHER_CHAIN_COPY_VIEW_OPS
    )


def _row_gather_chain(
    weight: fx.Node,
    rows: set[fx.Node],
    parameter_stacks: set[fx.Node],
    *,
    include_copy_views: bool = False,
) -> list[fx.Node] | None:
    """The nodes that gather ``weight`` from this step's row of parameters.

    ``rows`` are the body inputs that change per step (the row index, or the
    row slices a forward scan hands its body). In graph order. ``None`` if the
    chain reads anything but ``rows`` and ``parameter_stacks`` (a carry, a
    saved activation), does compute, or reads no row.
    """
    chain: set[fx.Node] = set()
    reads_row = False
    stack = [weight]
    while stack:
        node = stack.pop()
        if node in rows:
            reads_row = True
            continue
        if node in chain or node in parameter_stacks:
            continue
        if node.op != "call_function" or not _is_gather_chain_op(
            node, include_copy_views=include_copy_views
        ):
            return None
        chain.add(node)
        stack.extend(node.all_input_nodes)
    if not reads_row:
        return None
    return [node for node in weight.graph.nodes if node in chain]


def find_weight_gathers(
    graph: fx.Graph,
    rows: set[fx.Node],
    parameter_stacks: set[fx.Node],
    *,
    include_copy_views: bool = False,
    min_1d_bytes: int = 0,
) -> tuple[list[fx.Node], list[list[fx.Node]]]:
    """The weight gathers in a scan body that can move, and their chains.

    A weight gather reads only ``rows`` and ``parameter_stacks``; see
    ``_row_gather_chain``.
    """
    weights, chains = [], []
    for node in graph.nodes:
        if not is_gathered_tensor(node):
            continue
        # A BF16 weight read only by a pre-quantized FP8 op is dead; carrying
        # it would keep its gather alive.
        if _is_ignored_prequant_weight(node):
            continue
        # A small 1-D weight's gather (e.g. RMSNorm scales) is lowered to a
        # synchronous all-reduce; see the module docstring. Large flattened
        # 1-D weight gathers (e.g. 3.5 MiB router gate) lower to async
        # all-gathers and can opt in via `min_1d_bytes > 0`.
        val = node.meta["val"]
        if val.dim() == 1:
            if not (
                min_1d_bytes > 0
                and val.numel() * val.element_size() >= min_1d_bytes
            ):
                continue
        chain = _row_gather_chain(
            node,
            rows,
            parameter_stacks,
            include_copy_views=include_copy_views,
        )
        if chain is not None:
            weights.append(node)
            chains.append(chain)
    return weights, chains


def is_step_input(node: fx.Node, *, include_copy_views: bool = False) -> bool:
    """Whether ``node`` is a traced-step input (a parameter), through views.

    The backward scan's other loop-invariant inputs are the forward scan's
    saved activations; gathering those early would move compute, not a
    parameter gather.
    """
    while node.op == "call_function" and _is_gather_chain_op(
        node, include_copy_views=include_copy_views
    ):
        node = node.args[0]
    return node.op == "placeholder"


def fake_call(op, args: tuple, like: fx.Node, **kwargs) -> torch.Tensor:
    """``op(*args)`` on the fake tensors ``like``'s graph was traced with."""
    vals = [like.meta["val"]]
    with detect_fake_mode(vals) or contextlib.nullcontext():
        return op(*args, **kwargs)


def copy_chain(
    graph: fx.Graph, chain: list[fx.Node], env: dict[fx.Node, fx.Node]
) -> None:
    """Copies ``chain`` into ``graph`` at its insertion point, extending ``env``.

    Nodes already in ``env`` are not copied again: chains share nodes (the row
    index view; a gathered weight that another weight's gather reads), and
    each copy of a gather would be one more collective.

    A copy into the outer graph drops the body's checkpoint tags: outside the
    scan it is a plain gather, not a recompute. torch_tpu's
    ``mark_activation_checkpoints`` would otherwise treat it as a backward
    remat region and gate every input of the rest of the backward through one
    barrier, flattening the offloaded activation stacks to 2-D (XLA rejects
    that bitcast at 256 chips).
    """
    for node in chain:
        if node in env:
            continue
        copy = graph.node_copy(node, lambda n: env[n])
        if graph is not node.graph:
            copy.meta.pop("recompute", None)
            copy.meta.pop("ac_graph_id", None)
            # The reverse-scan key belongs on a scan body's nodes only.
            custom = copy.meta.get("custom")
            if custom:
                copy.meta["custom"] = {
                    k: v
                    for k, v in custom.items()
                    if k != SCAN_REVERSE_ANNOTATION
                }
        env[node] = copy


def replace_gathers_with_carries(
    body: fx.GraphModule,
    weights: list[fx.Node],
    chains: list[list[fx.Node]],
    next_weights: list[fx.Node],
    n_init: int,
) -> None:
    """Makes ``body`` read each of ``weights`` from a new carry.

    The carries go right after the ``n_init`` existing ones, and
    ``next_weights`` become their next values. The old gathers are erased.
    """
    graph = body.graph
    after_carries = graph.find_nodes(op="placeholder")[n_init]
    with graph.inserting_before(after_carries):
        for i, weight in enumerate(weights):
            carry = graph.placeholder(f"prefetched_weight_{i}")
            # Only the value: the gather's checkpoint and scan tags describe
            # a computed node, not a loop input (see `copy_chain`).
            carry.meta = {"val": weight.meta["val"]}
            weight.replace_all_uses_with(carry)
    # Nodes the old gathers share with live ones (the row index view) still
    # have users and stay.
    old_nodes = set().union(*chains)
    for node in reversed(list(graph.nodes)):
        if node in old_nodes and not node.users:
            graph.erase_node(node)
    output = graph.output_node()
    outputs = list(output.args[0])
    output.args = (
        type(output.args[0])(
            [*outputs[:n_init], *next_weights, *outputs[n_init:]]
        ),
    )
    graph.lint()
    body.recompile()


def add_carries_to_scan(
    scan: fx.Node,
    weights: list[fx.Node],
    first_weights: list[fx.Node],
    xs: list[fx.Node],
    additional: list[fx.Node],
) -> None:
    """Gives ``scan`` the new carries (initial values ``first_weights``)."""
    body_attr, init = scan.args[:2]
    n_init, added = len(init), len(weights)
    # The scan's outputs: the new carries sit after the old ones.
    for user in list(scan.users):
        if user.target is not operator.getitem:
            raise ValueError(f"scan {scan.name} has a non-getitem user {user.name}")
        if user.args[1] >= n_init:
            user.args = (scan, user.args[1] + added)
    scan.args = (
        body_attr,
        type(init)([*init, *first_weights]),
        type(scan.args[2])(xs),
        type(scan.args[3])(additional),
        *scan.args[4:],
    )
    val = list(scan.meta["val"])
    scan.meta["val"] = type(scan.meta["val"])(
        [*val[:n_init], *(w.meta["val"] for w in weights), *val[n_init:]]
    )


def _gather_first_weights(
    gm: fx.GraphModule,
    scan: fx.Node,
    row: fx.Node,
    invariant: list[fx.Node],
    weights: list[fx.Node],
    chains: list[list[fx.Node]],
) -> list[fx.Node]:
    """Gathers layer L-1's weights before ``scan``: the first carries."""
    index, additional = scan.args[2][0], scan.args[3]
    n_rows = index.meta["val"].shape[0]
    with gm.graph.inserting_before(scan):
        first_row = gm.graph.call_function(
            torch.ops.aten.scalar_tensor.default,
            (n_rows - 1,),
            {"dtype": torch.int64, "device": index.meta["val"].device},
        )
        first_row.meta["val"] = fake_call(
            torch.ops.aten.scalar_tensor.default,
            (n_rows - 1,),
            index,
            dtype=torch.int64,
            device=index.meta["val"].device,
        )
        env = {row: first_row, **dict(zip(invariant, additional))}
        for chain in chains:
            copy_chain(gm.graph, chain, env)
    return [env[w] for w in weights]


def _gather_next_weights(
    graph: fx.Graph,
    row: fx.Node,
    invariant: list[fx.Node],
    weights: list[fx.Node],
    chains: list[list[fx.Node]],
) -> list[fx.Node]:
    """Gathers row - 1's weights at the end of the body: the next carries."""
    # The new nodes carry the annotations of an index reader in the reverse
    # scan; another reader may come from an earlier pass, without them.
    row_custom = next(
        (
            user.meta["custom"]
            for user in row.users
            if SCAN_REVERSE_ANNOTATION in (user.meta.get("custom") or {})
        ),
        None,
    )
    with graph.inserting_before(graph.output_node()):
        next_row = row
        for op, arg in (
            (torch.ops.aten.sub.Tensor, 1),
            (torch.ops.aten.clamp_min.default, 0),
        ):
            val = fake_call(op, (next_row.meta["val"], arg), row)
            next_row = graph.call_function(op, (next_row, arg))
            next_row.meta = {"val": val}
            if row_custom:
                next_row.meta["custom"] = dict(row_custom)
        env = {row: next_row, **{p: p for p in invariant}}
        for chain in chains:
            copy_chain(graph, chain, env)
    return [env[w] for w in weights]


def _prefetch_in_scan(
    gm: fx.GraphModule,
    scan: fx.Node,
    *,
    include_copy_views: bool = False,
    min_1d_bytes: int = 0,
) -> int:
    """Rewrites one backward scan; returns how many gathers became carries."""
    body_attr, init, xs, additional = scan.args[:4]
    body: fx.GraphModule = getattr(gm, body_attr.target)
    # The rewrite adds inputs to the body; another scan of the same body would
    # not pass them.
    scans_of_body = [
        n
        for n in gm.graph.find_nodes(op="call_function", target=_SCAN)
        if n.args[0].target == body_attr.target
    ]
    if len(scans_of_body) > 1:
        logger.warning(
            "[scan_bwd_weight_prefetch] %s: skipped, its body %s is shared by "
            "%d scans",
            scan.name,
            body_attr.target,
            len(scans_of_body),
        )
        return 0
    placeholders = body.graph.find_nodes(op="placeholder")
    n_init = len(init)
    row = placeholders[n_init]
    invariant = placeholders[n_init + 1 :]
    if len(invariant) != len(additional):
        raise ValueError(
            f"backward scan {scan.name}: body has {len(placeholders)} inputs, "
            f"expected {n_init} carries + 1 index + {len(additional)} invariants"
        )
    if not _rows_descend(scan, body):
        logger.warning(
            "[scan_bwd_weight_prefetch] %s: skipped, the loop does not visit "
            "rows L-1, ..., 0",
            scan.name,
        )
        return 0

    parameter_stacks = {
        p
        for p, arg in zip(invariant, additional)
        if is_step_input(arg, include_copy_views=include_copy_views)
    }
    weights, chains = find_weight_gathers(
        body.graph,
        {row},
        parameter_stacks,
        include_copy_views=include_copy_views,
        min_1d_bytes=min_1d_bytes,
    )
    if not weights:
        return 0
    first_weights = _gather_first_weights(gm, scan, row, invariant, weights, chains)
    next_weights = _gather_next_weights(body.graph, row, invariant, weights, chains)
    replace_gathers_with_carries(body, weights, chains, next_weights, n_init)
    add_carries_to_scan(scan, weights, first_weights, xs, additional)
    return len(weights)


def apply_scan_backward_weight_prefetch(
    gm: fx.GraphModule,
    example_inputs=None,
    *,
    include_copy_views: bool = False,
    min_1d_bytes: int = 0,
) -> fx.GraphModule:
    """Carries each backward scan's weight gathers one step ahead.

    Args:
        gm: The traced step, modified in place.
        example_inputs: Unused; the pass-pipeline signature.
        include_copy_views: Allow functionalized `*_copy` view ops in gather
            chains (needed for `_fold_rows` and `gather_dim > 0` weights).
        min_1d_bytes: When > 0, also prefetch 1-D weight gathers whose gathered
            output is at least this many bytes (e.g. flattened router gate).

    Returns:
        ``gm``.

    Raises:
        ValueError: if no backward scan has a weight gather to move, since
            enabling the pass there is a configuration error.
    """
    del example_inputs
    moved = 0
    scans = [n for n in gm.graph.nodes if _is_reverse_by_index_scan(n)]
    for scan in scans:
        count = _prefetch_in_scan(
            gm,
            scan,
            include_copy_views=include_copy_views,
            min_1d_bytes=min_1d_bytes,
        )
        logger.info(
            "[scan_bwd_weight_prefetch] %s: %d weight gathers carried one step ahead"
            " (include_copy_views=%s, min_1d_bytes=%d)",
            scan.name,
            count,
            include_copy_views,
            min_1d_bytes,
        )
        moved += count
    if not moved:
        raise ValueError(
            "compile.scan_backward_weight_prefetch found no backward scan with "
            f"a weight all-gather to prefetch ({len(scans)} backward scans)"
        )
    gm.graph.lint()
    gm.recompile()
    return gm
