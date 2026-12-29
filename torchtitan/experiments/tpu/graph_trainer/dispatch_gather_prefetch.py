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

"""Prefetch the backward's EP dispatch all-gather of saved rows one layer early.

With ``TT_M1_SAVE_Q=1`` the forward scan saves the first pipeline chunk's local
FP8 dispatch rows and scales (save region ``moe.ep_dispatch_q``, see
``scan_remat_policy``). In the backward scan each
step re-gathers its own row at its point of use, at the head of the step, where
nothing hides it:

    backward body, step for layer i (today)
      q_i  = index_select(q_stack, i)
      x_i  = all_gather(q_i)                # 8.9 ms on SC0, TC waits
      ... W13 replay / backward reads x_i

This pass gives the backward scan one more carry per gathered row. Step i
gathers the row of layer i - 1 (the next step's layer) and hands it on; step i
reads the one the previous step gathered:

    init carry: x = all_gather(index_select(q_stack, n - 1))   # before the loop
    backward body, step for layer i (after)
      x_i  = carry                          # gathered during step i + 1
      ... W13 replay / backward reads x_i
      next = all_gather(index_select(q_stack, max(i - 1, 0)))  # for step i - 1
      return (..., next, ...)

The early all-gather has no data dependence on step i's compute, so the
scheduler can start it anywhere in the step (the SC0 gap). The last step
gathers row 0 a second time and drops it.

Runs on the joint graph after the partitioner, like ``tpu_host_offload``.

Tie variant (``tie=True``, TT_M1_PREFETCH_TIE=1): with the plain prefetch the
scheduler starts the early all-gather near the head of the step, and to make
room on SC0 it moves a combine-grad reduce-scatter's done early too (on the
64-chip proxy that reduce-scatter became exposed: +223 ms/step). The tie routes the next
row through an optimization barrier with the step's first attention backward
output, so the gather cannot start before that op, which is where the
reduce-scatter's done sits in the control:

      next = all_gather(barrier(attn_bwd_out, index_select(q_stack, i - 1))[1])
"""

import logging
import operator

import torch
import torch.fx
from torch.fx import Node

from torchtitan.experiments.graph_trainer.common_utils import _is_backward_node
from torchtitan.experiments.graph_trainer.cpu_offload import _is_view
from torchtitan.experiments.tpu.components.remat_regions import (
    MOE_EP_DISPATCH_Q,
    REMAT_REGION,
)
from torchtitan.experiments.tpu.graph_trainer.passes.expert_all_gathers_under_splash import (
    _is_bwd_anchor_output,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import _optimization_barrier
from torchtitan.experiments.tpu.graph_trainer.tpu_host_offload import (
    _backward_reader,
    _outputs,
    _placeholder,
    _scan_body,
)

logger = logging.getLogger(__name__)

_SCAN_HOP = torch.ops.higher_order.scan
_ROW_OPS = (torch.ops.aten.index_select.default, torch.ops.aten.select.int)


def _is_all_gather(node: Node) -> bool:
    return node.op == "call_function" and "all_gather" in str(node.target)


def _is_wait(node: Node) -> bool:
    return node.op == "call_function" and "wait_tensor" in str(node.target)


def _is_view_copy(node: Node) -> bool:
    """A functionalized view (``aten.alias_copy``, ``aten.view_copy``, ...).

    Same values, new buffer.
    """
    target = node.target
    return (
        isinstance(target, torch._ops.OpOverload)
        and target.namespace == "aten"
        and target.__name__.split(".")[0] in _VIEW_COPY_OPS
    )


_VIEW_COPY_OPS = frozenset(
    {"alias_copy", "view_copy", "_unsafe_view", "reshape", "unsqueeze_copy", "squeeze_copy",
     "permute_copy", "transpose_copy", "t_copy", "expand_copy", "slice_copy", "select_copy"}
)


def _gather_chain(row: Node) -> list[Node]:
    """The nodes from ``row`` (exclusive) to its gathered value (inclusive).

    Views, then one all-gather, then its wait if it is a functional collective.
    Raises unless the row feeds exactly one such chain.
    """
    chain, node = [], row
    while True:
        users = [u for u in node.users if u.users or u.op == "output"]
        if len(users) != 1:
            raise RuntimeError(
                f"dispatch gather prefetch: {node.name} has {len(users)} live readers, "
                "expected a single view/all-gather chain"
            )
        (node,) = users
        chain.append(node)
        if _is_all_gather(node):
            break
        is_copy = node.target is torch.ops.aten.clone.default
        if not (_is_view(node) or _is_view_copy(node) or is_copy):
            seen = " -> ".join(f"{n.name}({n.target})" for n in chain)
            raise RuntimeError(
                f"dispatch gather prefetch: {node.name} ({node.target}) before"
                f" the all-gather; chain {seen}"
            )
    waits = [u for u in node.users if _is_wait(u)]
    if waits:
        chain.append(waits[0])
    return chain


def _copy_chain(
    graph: torch.fx.Graph, chain: list[Node], src: Node, old_src: Node, bwd: bool
) -> Node:
    """Re-emit ``chain`` reading ``src`` in place of ``old_src``; returns the last node."""
    env = {old_src: src}
    for node in chain:
        new = graph.node_copy(node, lambda n: env.get(n, n))
        new.meta = dict(node.meta)
        new.meta["autograd_backward"] = bwd
        env[node] = new
    return env[chain[-1]]


def _row_with_index(graph: torch.fx.Graph, row: Node, stack: Node, index: Node, bwd: bool) -> Node:
    """``row`` re-emitted on ``stack`` at ``index``."""
    args = list(row.args)
    args[0] = stack
    args[2] = index
    new = graph.call_function(row.target, tuple(args), dict(row.kwargs))
    new.meta = dict(row.meta)
    new.meta["autograd_backward"] = bwd
    return new


def _tie_after(graph: torch.fx.Graph, row: Node, is_anchor) -> Node:
    """``row`` passed through a barrier with the first ``is_anchor`` node of ``graph``."""
    anchor = next((n for n in graph.nodes if is_anchor(n)), None)
    if anchor is None:
        raise RuntimeError(
            "dispatch gather prefetch (tie): no attention backward output in"
            " the backward body"
        )
    with graph.inserting_after(row):
        barrier = graph.call_function(_optimization_barrier, (anchor, row))
    barrier.meta = {**row.meta, "val": (anchor.meta["val"], row.meta["val"])}
    with graph.inserting_after(barrier):
        tied = graph.call_function(operator.getitem, (barrier, 1))
    tied.meta = dict(row.meta)
    return tied


def _prefetch_one(
    gm: torch.fx.GraphModule, bwd_scan: Node, param_index: int, n_layers: int, is_anchor=None
) -> None:
    body = _scan_body(gm, bwd_scan)
    init, xs, extra = list(bwd_scan.args[1]), list(bwd_scan.args[2]), list(bwd_scan.args[3])
    n_init = len(init)
    stack_in = [*init, *xs, *extra][param_index]
    param = _placeholder(body, param_index)
    rows = [u for u in param.users if u.target in _ROW_OPS and u.users]
    if len(rows) != 1 or rows[0].args[1] != 0:
        raise RuntimeError(
            f"dispatch gather prefetch: expected one row read of {param.name} on dim 0, saw {rows}"
        )
    (row,) = rows
    chain = _gather_chain(row)
    gathered = chain[-1]
    idx = row.args[2]

    # Body: a new carry placeholder after the existing carries.
    first_after_carries = _placeholder(body, n_init)
    with body.graph.inserting_before(first_after_carries):
        carry_in = body.graph.placeholder(f"prefetched_{param.name}")
    carry_in.meta = dict(gathered.meta)
    gathered.replace_all_uses_with(carry_in)
    # Body: gather the next step's row (layer i - 1) and return it as the carry.
    output = next(iter(body.graph.find_nodes(op="output")))
    with body.graph.inserting_before(output):
        prev = body.graph.call_function(torch.ops.aten.sub.Tensor, (idx, 1))
        prev.meta["val"] = idx.meta["val"]
        prev = body.graph.call_function(torch.ops.aten.clamp_min.default, (prev, 0))
        prev.meta["val"] = idx.meta["val"]
        for n in (prev, prev.args[0]):
            n.meta["autograd_backward"] = True
        next_row = _row_with_index(body.graph, row, param, prev, True)
        if is_anchor is not None:
            next_row = _tie_after(body.graph, next_row, is_anchor)
        carry_out = _copy_chain(body.graph, chain, next_row, row, True)
    outs = _outputs(body)
    outs.insert(n_init, carry_out)
    output.args = (tuple(outs),)

    # Outer graph: the first step's (layer n - 1) gather as the new init.
    with gm.graph.inserting_before(bwd_scan):
        last = gm.graph.call_function(
            torch.ops.aten.full.default,
            (list(idx.meta["val"].shape), n_layers - 1),
            {"dtype": idx.meta["val"].dtype, "device": idx.meta["val"].device},
        )
        last.meta["val"] = idx.meta["val"]
        last.meta["autograd_backward"] = True
        first_row = _row_with_index(gm.graph, row, stack_in, last, True)
        new_init = _copy_chain(gm.graph, chain, first_row, row, True)
    # Only now drop the step's own gather (the copies above read its nodes).
    for node in reversed(chain):
        if not node.users:
            body.graph.erase_node(node)
    if not row.users:
        body.graph.erase_node(row)
    body.graph.lint()
    body.recompile()

    if isinstance(bwd_scan.args[3], tuple):
        extra = tuple(extra)
    bwd_scan.args = (bwd_scan.args[0], [*init, new_init], xs, extra)
    # The scan returns (*carries, *ys): shift every ys getitem by one.
    for user in list(bwd_scan.users):
        if user.target is operator.getitem and user.args[1] >= n_init:
            user.args = (bwd_scan, user.args[1] + 1)
    val = bwd_scan.meta.get("val")
    if isinstance(val, (tuple, list)):
        vals = list(val)
        vals.insert(n_init, gathered.meta["val"])
        bwd_scan.meta["val"] = type(val)(vals)
    gm.graph.lint()
    logger.info(
        "dispatch gather prefetch: %s row of %s %s gathered one backward step early (%s)",
        bwd_scan.name,
        param.name,
        tuple(param.meta["val"].shape),
        tuple(gathered.meta["val"].shape),
    )


def prefetch_saved_dispatch_gathers(
    gm: torch.fx.GraphModule, tie: bool = False, is_anchor=_is_bwd_anchor_output
) -> torch.fx.GraphModule:
    """Apply the prefetch to every backward scan that reads a ``moe.ep_dispatch_q`` save.

    ``tie`` holds each early gather behind the step's first ``is_anchor`` node
    (default: the first Splash/GDN backward output).

    Raises if no forward scan saves the region: asking for the prefetch and silently not
    getting it gives a correct run at the old speed.
    """
    done = 0
    for fwd in list(gm.graph.find_nodes(op="call_function", target=_SCAN_HOP)):
        if _is_backward_node(fwd):
            continue
        body = _scan_body(gm, fwd)
        for index, out in enumerate(_outputs(body)):
            if not isinstance(out, Node):
                continue
            if (out.meta.get("custom") or {}).get(REMAT_REGION) != MOE_EP_DISPATCH_Q:
                continue
            stacks = [
                u for u in fwd.users
                if u.target is operator.getitem and u.args[1] == index
            ]
            if len(stacks) != 1:
                raise RuntimeError(
                    f"dispatch gather prefetch: {fwd.name}[{index}] has"
                    f" {len(stacks)} readers"
                )
            (stack,) = stacks
            bwd_scan, param_index = _backward_reader(stack)
            _prefetch_one(
                gm, bwd_scan, param_index, stack.meta["val"].shape[0],
                is_anchor if tie else None,
            )
            done += 1
    if not done:
        raise RuntimeError(
            f"dispatch gather prefetch: no forward scan saves {MOE_EP_DISPATCH_Q}"
            " (is it in compile.save_regions?)"
        )
    gm.recompile()
    return gm
