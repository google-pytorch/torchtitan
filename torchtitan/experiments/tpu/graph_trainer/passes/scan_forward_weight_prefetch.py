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

"""Gather the next layer's weights one step early in the forward scan.

The forward mirror of ``scan_backward_weight_prefetch``. Each forward scan
body starts with its layer's MLA projections, so their weight gathers are
issued at the top of the iteration with nothing to hide under. In DeepSeek-V3
671B bf16 on 256 chips (tpu7x) those gathers wait 1.111 s/step exposed.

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

The stack moves from ``xs`` to ``additional_inputs`` (any other reader of its
row reads it from the stack too), so it is passed once and not copied. Values
are unchanged; one more layer of gathered weights is resident, and the last
step gathers row L-1 again.
1-D weights (norm scales) stay gathered in the body, for the backward pass's
reason (a synchronous all-reduce, not an async gather).

With ``scan_expert_all_gathers_under_attn``, which runs earlier, the expert
weights it joins with the Splash output become carries: its barrier then joins
a carry and no longer holds their gathers. The moved gathers start a layer
earlier instead, so the two can be on together (256-chip bf16 recipe, both
on vs the under-attention pass alone: 7.412 -> 6.955 s/step).
"""

from __future__ import annotations

import logging

import torch
from torch import fx

from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_weight_prefetch import (
    add_carries_to_scan,
    body_runs_in_reverse,
    copy_chain,
    fake_call,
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


def _prefetch_in_forward_scan(
    gm: fx.GraphModule,
    scan: fx.Node,
    *,
    include_copy_views: bool = False,
    min_1d_bytes: int = 0,
) -> int:
    """Rewrites one forward scan; returns how many gathers became carries."""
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
            "[scan_fwd_weight_prefetch] %s: skipped, its body %s is shared by "
            "%d scans",
            scan.name,
            body_attr.target,
            len(scans_of_body),
        )
        return 0
    # The rewrite gathers row 0 first and min(i + 1, L - 1) next, so the loop
    # must visit rows 0, ..., L-1. A body torch_tpu runs backwards would read
    # another layer's weights at every step.
    if body_runs_in_reverse(body):
        logger.warning(
            "[scan_fwd_weight_prefetch] %s: skipped, its body asks torch_tpu "
            "to run the loop in reverse",
            scan.name,
        )
        return 0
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
    parameter_rows = {
        s
        for s in slices
        if is_step_input(stack_of[s], include_copy_views=include_copy_views)
    }
    parameter_stacks = {
        p
        for p, arg in zip(invariant, additional)
        if is_step_input(arg, include_copy_views=include_copy_views)
    }

    weights, chains = find_weight_gathers(
        graph,
        parameter_rows,
        parameter_stacks,
        include_copy_views=include_copy_views,
        min_1d_bytes=min_1d_bytes,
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
    # Other readers of a gathered row read it from the stack too, so the stack
    # leaves xs and is passed once, as an additional input.
    with graph.inserting_before(graph.find_nodes(op="placeholder")[-1].next):
        for s in read_rows:
            if s.users:
                s.replace_all_uses_with(_row_of(graph, stacks[s], row, xs[0]))

    # A row slice nothing reads any more leaves xs.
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
        " (%d stacks moved out of xs; include_copy_views=%s, min_1d_bytes=%d)",
        scan.name,
        len(weights),
        dropped,
        include_copy_views,
        min_1d_bytes,
    )
    return len(weights)


def apply_scan_forward_weight_prefetch(
    gm: fx.GraphModule,
    example_inputs=None,
    *,
    include_copy_views: bool = False,
    min_1d_bytes: int = 0,
) -> fx.GraphModule:
    """Carries each forward scan's weight gathers one step ahead.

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
        ValueError: if no forward scan has a weight gather to move, since
            enabling the pass there is a configuration error.
    """
    del example_inputs
    scans = [n for n in gm.graph.nodes if _is_forward_scan(n)]
    moved = sum(
        _prefetch_in_forward_scan(
            gm,
            scan,
            include_copy_views=include_copy_views,
            min_1d_bytes=min_1d_bytes,
        )
        for scan in scans
    )
    if not moved:
        raise ValueError(
            "compile.scan_forward_weight_prefetch found no forward scan with "
            f"a weight all-gather to prefetch ({len(scans)} forward scans)"
        )
    gm.graph.lint()
    gm.recompile()
    return gm
