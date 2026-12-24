# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gather the next layer's weights one step early in the forward scan.

The forward mirror of ``scan_backward_weight_prefetch``. Each forward scan
body starts with its layer's MLA projections, so their weight gathers are
issued at the top of the iteration with nothing to hide under (256-chip bf16
recipe: 0.78 s/step exposed, bf16tree gate trace).

The forward scan slices the parameter stacks itself (``LayerStack.run``), so
the body only sees row ``i``. The pass hands it the whole stack and a row
index instead, and carries the gathered weights:

    before                            after
    scan(xs=[stack]):                 init: W[0] = gather(stack[0])
      body(stack[i]):                 scan(xs=[arange(L)], additional=[stack]):
        W = gather(stack[i])            body(i, W):
        ... fwd(W) ...                    W_next = gather(stack[min(i+1, L-1)])
                                          ... fwd(W) ...
                                          return ..., W_next

The stack moves from ``xs`` to ``additional_inputs`` (when nothing else reads
its row), so it is passed once and not copied. Values are unchanged; one more
layer of gathered weights is resident, and the last step gathers row L-1 again.
1-D weights (norm scales) stay gathered in the body, for the backward pass's
reason (a synchronous all-reduce, not an async gather).

With ``scan_expert_all_gathers_under_attn``, which runs earlier, the expert
weights it joins with the Splash output become carries: its barrier then joins
a carry and no longer holds their gathers. The moved gathers start a layer
earlier instead, so the two can be on together (256-chip bf16 recipe, both
on vs the under-attention pass alone: 7.412 -> 6.955 s/step).

``compile.scan_forward_weight_prefetch_mode`` carries only some of the weights,
picked by their position in a periodic (hybrid) scan body; see
``FORWARD_PREFETCH_MODES``. The default, ``"all"``, carries every one.
"""

from __future__ import annotations

import logging

import torch
from torch import fx

from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_weight_prefetch import (
    add_carries_to_scan,
    copy_chain,
    fake_call,
    filter_gathers_by_position,
    find_weight_gathers,
    is_step_input,
    replace_gathers_with_carries,
)

logger = logging.getLogger(__name__)

_SCAN = torch.ops.higher_order.scan


def _is_forward_scan(node: fx.Node) -> bool:
    return (
        node.op == "call_function"
        and node.target is _SCAN
        and not node.meta.get("autograd_backward")
    )


def _row_of(
    graph: fx.Graph, stack: fx.Node, row: fx.Node, like: fx.Node
) -> fx.Node:
    """``stack[row]`` with ``row`` a traced 0-d index (lowers to a dynamic slice)."""
    view = graph.call_function(torch.ops.aten.view.default, (row, [1]))
    view.meta = {
        "val": fake_call(torch.ops.aten.view.default, (row.meta["val"], [1]), like)
    }
    picked = graph.call_function(
        torch.ops.aten.index_select.default, (stack, 0, view)
    )
    picked.meta = {
        "val": fake_call(
            torch.ops.aten.index_select.default,
            (stack.meta["val"], 0, view.meta["val"]),
            like,
        )
    }
    squeezed = graph.call_function(torch.ops.aten.squeeze.dim, (picked, 0))
    squeezed.meta = {
        "val": fake_call(torch.ops.aten.squeeze.dim, (picked.meta["val"], 0), like)
    }
    return squeezed


# ``compile.scan_forward_weight_prefetch_mode`` -> ``filter_gathers_by_position``
# kind; the forward body runs period position 0 first.
FORWARD_PREFETCH_MODES = {
    "all": "all",
    "experts": "experts",
    "p0": "first",
    "p0_experts": "first_experts",
    "p0_dense": "first_dense",
}


def select_forward_prefetch_gathers(
    graph: fx.Graph,
    weights: list[fx.Node],
    chains: list[list[fx.Node]],
    mode: str,
) -> tuple[list[fx.Node], list[list[fx.Node]]]:
    """The forward weight gathers ``mode`` keeps.

    Modes:
      - ``"all"`` (default): every row-gathered weight.
      - ``"experts"``: only 3-D expert weight gathers (e.g. ``w13``, ``w2``).
      - ``"p0"``: every gather up through position 0's two expert weight
        gathers (no carries for sublayers 1..P-1 of a periodic body).
      - ``"p0_experts"``: only position 0's two expert weight gathers.
      - ``"p0_dense"``: only the <= 2-D gathers before the first expert
        weight gather (position 0's attention/GDN/router weights).

    Raises:
        ValueError: if ``mode`` is not a ``FORWARD_PREFETCH_MODES`` key.
    """
    kind = FORWARD_PREFETCH_MODES.get(mode)
    if kind is None:
        raise ValueError(
            "compile.scan_forward_weight_prefetch_mode must be one of "
            f"{tuple(FORWARD_PREFETCH_MODES)}, got {mode!r}"
        )
    return filter_gathers_by_position(graph, weights, chains, kind)


def _prefetch_in_forward_scan(
    gm: fx.GraphModule, scan: fx.Node, mode: str = "all"
) -> int:
    """Rewrites one forward scan; returns how many gathers became carries."""
    body_attr, init, xs, additional = scan.args[:4]
    body: fx.GraphModule = getattr(gm, body_attr.target)
    graph = body.graph
    placeholders = graph.find_nodes(op="placeholder")
    n_init, n_xs = len(init), len(xs)
    slices = placeholders[n_init : n_init + n_xs]
    invariant = placeholders[n_init + n_xs :]
    if len(invariant) != len(additional):
        raise ValueError(
            f"forward scan {scan.name}: body has {len(placeholders)} inputs, "
            f"expected {n_init} carries + {n_xs} xs + {len(additional)} invariants"
        )
    stack_of = dict(zip(slices, xs))
    parameter_rows = {s for s in slices if is_step_input(stack_of[s])}
    parameter_stacks = {
        p for p, arg in zip(invariant, additional) if is_step_input(arg)
    }

    weights, chains = find_weight_gathers(graph, parameter_rows, parameter_stacks)
    if not weights:
        return 0
    total_candidates = len(weights)
    weights, chains = select_forward_prefetch_gathers(graph, weights, chains, mode)
    if mode != "all":
        logger.info(
            "[scan_fwd_weight_prefetch] %s: mode=%s selected %d/%d gathers: %s",
            scan.name,
            mode,
            len(weights),
            total_candidates,
            [tuple(w.meta["val"].shape) for w in weights],
        )
    if not weights:
        return 0
    read_rows = [
        s for s in slices if any(s in n.all_input_nodes for c in chains for n in c)
    ]

    # The row index the body now scans over, and the stacks it reads whole.
    n_rows = xs[0].meta["val"].shape[0]
    device = xs[0].meta["val"].device
    arange_args = (0, n_rows, 1)
    arange_kwargs = {"dtype": torch.int64, "device": device}
    with gm.graph.inserting_before(scan):
        index = gm.graph.call_function(
            torch.ops.aten.arange.start_step, arange_args, arange_kwargs
        )
        index.meta = {
            "val": fake_call(
                torch.ops.aten.arange.start_step, arange_args, xs[0], **arange_kwargs
            )
        }
        # The first carry: row 0's weights, gathered before the loop.
        outer_env = dict(zip(invariant, additional))
        for s in read_rows:
            first = gm.graph.call_function(
                torch.ops.aten.select.int, (stack_of[s], 0, 0)
            )
            first.meta = {"val": s.meta["val"]}
            outer_env[s] = first
        for chain in chains:
            copy_chain(gm.graph, chain, outer_env)
    first_weights = [outer_env[w] for w in weights]

    with graph.inserting_after(slices[-1]):
        row = graph.placeholder("prefetch_row")
    row.meta = {
        "val": fake_call(
            torch.ops.aten.select.int, (index.meta["val"], 0, 0), xs[0]
        )
    }
    stacks = {}
    with graph.inserting_after(placeholders[-1] if invariant else row):
        for s in reversed(read_rows):
            stacks[s] = graph.placeholder(f"{s.name}_stack")
            stacks[s].meta = {"val": stack_of[s].meta["val"]}

    # In the body: gather min(row + 1, L - 1) for the next step.
    with graph.inserting_before(graph.output_node()):
        next_row = row
        for op, arg in (
            (torch.ops.aten.add.Tensor, 1),
            (torch.ops.aten.clamp_max.default, n_rows - 1),
        ):
            val = fake_call(op, (next_row.meta["val"], arg), xs[0])
            next_row = graph.call_function(op, (next_row, arg))
            next_row.meta = {"val": val}
        body_env = {p: p for p in invariant}
        for s in read_rows:
            body_env[s] = _row_of(graph, stacks[s], next_row, xs[0])
        for chain in chains:
            copy_chain(graph, chain, body_env)
    next_weights = [body_env[w] for w in weights]
    replace_gathers_with_carries(body, weights, chains, next_weights, n_init)

    # A row slice nothing reads any more leaves xs; its stack is still passed
    # once, as an additional input.
    kept_xs, dropped = [], 0
    for s in slices:
        if s.users:
            kept_xs.append(stack_of[s])
        else:
            graph.erase_node(s)
            dropped += 1
    graph.lint()
    body.recompile()
    add_carries_to_scan(
        scan,
        weights,
        first_weights,
        [*kept_xs, index],
        [*additional, *(stack_of[s] for s in read_rows)],
    )
    logger.info(
        "[scan_fwd_weight_prefetch] %s: %d weight gathers carried one step ahead"
        " (%d stacks moved out of xs)",
        scan.name,
        len(weights),
        dropped,
    )
    return len(weights)


def apply_scan_forward_weight_prefetch(
    gm: fx.GraphModule, example_inputs=None, *, mode: str = "all"
) -> fx.GraphModule:
    """Carries each forward scan's weight gathers one step ahead.

    Args:
        gm: The traced step, modified in place.
        example_inputs: Unused; the pass-pipeline signature.
        mode: Which weight gathers to carry (a ``FORWARD_PREFETCH_MODES``
            key); ``"all"`` carries every one.

    Returns:
        ``gm``.

    Raises:
        ValueError: if no forward scan has a weight gather to move, since
            enabling the pass there is a configuration error, or if ``mode``
            is unknown.
    """
    del example_inputs
    if mode not in FORWARD_PREFETCH_MODES:
        raise ValueError(
            "compile.scan_forward_weight_prefetch_mode must be one of "
            f"{tuple(FORWARD_PREFETCH_MODES)}, got {mode!r}"
        )
    scans = [n for n in gm.graph.nodes if _is_forward_scan(n)]
    moved = sum(_prefetch_in_forward_scan(gm, scan, mode) for scan in scans)
    if not moved:
        raise ValueError(
            "compile.scan_forward_weight_prefetch found no forward scan with "
            f"a weight all-gather to prefetch ({len(scans)} forward scans)"
        )
    gm.graph.lint()
    gm.recompile()
    return gm
