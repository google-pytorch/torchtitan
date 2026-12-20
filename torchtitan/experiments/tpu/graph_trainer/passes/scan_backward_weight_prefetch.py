# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gather the next layer's weights one step early in the backward scan.

The backward scan body for layer ``i`` re-gathers layer ``i``'s weights
(``scan_fsdp.gather_slice``, recomputed under ``scan_remat_policy``) and the
first ones are needed at once: with the Splash output saved, the body starts by
recomputing the attention output projection ``wo`` from it. XLA does not move a
collective across ``while`` iterations, so that gather has nothing to hide
under. In the 256-chip bf16 recipe it is 5 ms of exposed wait per layer
(``all-gather.353``, bf16[16384,7168], 289 ms/step; bf16tree gate g1 trace).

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
or a carry (MoE token gathers) stays in the body.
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

from torchtitan.experiments.tpu.graph_trainer.passes.expert_all_gathers_under_splash import (
    _is_ignored_prequant_weight,
)

logger = logging.getLogger(__name__)

_SCAN = torch.ops.higher_order.scan
# torch_tpu reads this key off a body's nodes to run the loop in reverse
# (`torch_tpu._internal.compile.scan`); it must not leak onto outer-graph nodes.
_SCAN_REVERSE_ANNOTATION = "torch_tpu_scan_reverse"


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


def _is_gathered_tensor(node: fx.Node) -> bool:
    """A floating-point all-gather result: TorchTPU's dim-d op or a funcol wait."""
    val = node.meta.get("val")
    if not (
        node.op == "call_function"
        and isinstance(val, torch.Tensor)
        and val.is_floating_point()
    ):
        return False
    if is_wait_tensor(node):
        return isinstance(node.args[0], fx.Node) and is_all_gather_into_tensor(
            node.args[0]
        )
    return (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target.name() == "tpu::_all_gather_dim"
    )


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


def _is_gather_chain_op(node: fx.Node) -> bool:
    target = node.target
    return (
        isinstance(target, torch._ops.OpOverload)
        and target._schema.name in _GATHER_CHAIN_OPS
    )


def _row_gather_chain(
    weight: fx.Node, row: fx.Node, parameter_stacks: set[fx.Node]
) -> list[fx.Node] | None:
    """The nodes that gather ``weight`` from ``row`` of parameter stacks.

    In graph order. ``None`` if the chain reads anything but ``row`` and
    ``parameter_stacks`` (a carry, a saved activation), does compute, or does
    not read ``row``.
    """
    chain: set[fx.Node] = set()
    reads_row = False
    stack = [weight]
    while stack:
        node = stack.pop()
        if node is row:
            reads_row = True
            continue
        if node in chain or node in parameter_stacks:
            continue
        if node.op != "call_function" or not _is_gather_chain_op(node):
            return None
        chain.add(node)
        stack.extend(node.all_input_nodes)
    if not reads_row:
        return None
    return [node for node in weight.graph.nodes if node in chain]


def _is_step_input(node: fx.Node) -> bool:
    """Whether ``node`` is a traced-step input (a parameter), through views.

    The backward scan's other loop-invariant inputs are the forward scan's
    saved activations; gathering those early would move compute, not a
    parameter gather.
    """
    while node.op == "call_function" and _is_gather_chain_op(node):
        node = node.args[0]
    return node.op == "placeholder"


def _fake_call(op, args: tuple, like: fx.Node, **kwargs) -> torch.Tensor:
    """``op(*args)`` on the fake tensors ``like``'s graph was traced with."""
    vals = [like.meta["val"]]
    with detect_fake_mode(vals) or contextlib.nullcontext():
        return op(*args, **kwargs)


def _copy_chain(
    graph: fx.Graph, chain: list[fx.Node], env: dict[fx.Node, fx.Node]
) -> None:
    """Copies ``chain`` into ``graph`` at its insertion point, extending ``env``."""
    for node in chain:
        copy = graph.node_copy(node, lambda n: env[n])
        custom = copy.meta.get("custom")
        if graph is not node.graph and custom:
            copy.meta["custom"] = {
                k: v for k, v in custom.items() if k != _SCAN_REVERSE_ANNOTATION
            }
        env[node] = copy


def _prefetch_in_scan(gm: fx.GraphModule, scan: fx.Node) -> int:
    """Rewrites one backward scan; returns how many gathers became carries."""
    body_attr, init, xs, additional = scan.args[:4]
    body: fx.GraphModule = getattr(gm, body_attr.target)
    placeholders = body.graph.find_nodes(op="placeholder")
    n_init = len(init)
    row = placeholders[n_init]
    invariant = placeholders[n_init + 1 :]
    if len(invariant) != len(additional):
        raise ValueError(
            f"backward scan {scan.name}: body has {len(placeholders)} inputs, "
            f"expected {n_init} carries + 1 index + {len(additional)} invariants"
        )

    parameter_stacks = {
        p for p, arg in zip(invariant, additional) if _is_step_input(arg)
    }
    weights, chains = [], []
    for node in body.graph.nodes:
        if not _is_gathered_tensor(node):
            continue
        # A BF16 weight read only by a pre-quantized FP8 op is dead; carrying
        # it would keep its gather alive.
        if _is_ignored_prequant_weight(node):
            continue
        chain = _row_gather_chain(node, row, parameter_stacks)
        if chain is not None:
            weights.append(node)
            chains.append(chain)
    if not weights:
        return 0

    # The first carry: layer L-1's weights, gathered before the loop.
    index = xs[0]
    n_rows = index.meta["val"].shape[0]
    with gm.graph.inserting_before(scan):
        first_row = gm.graph.call_function(
            torch.ops.aten.scalar_tensor.default,
            (n_rows - 1,),
            {"dtype": torch.int64, "device": index.meta["val"].device},
        )
        first_row.meta["val"] = _fake_call(
            torch.ops.aten.scalar_tensor.default,
            (n_rows - 1,),
            index,
            dtype=torch.int64,
            device=index.meta["val"].device,
        )
        outer_env = {row: first_row, **dict(zip(invariant, additional))}
        for chain in chains:
            _copy_chain(gm.graph, chain, outer_env)
    first_weights = [outer_env[w] for w in weights]

    # In the body: read the carry, gather row - 1 for the next step.
    graph = body.graph
    output = graph.output_node()
    # The new nodes carry the same annotations as the index's own reader.
    row_custom = next(iter(row.users)).meta.get("custom")
    with graph.inserting_before(output):
        next_row = row
        for op, arg in (
            (torch.ops.aten.sub.Tensor, 1),
            (torch.ops.aten.clamp_min.default, 0),
        ):
            val = _fake_call(op, (next_row.meta["val"], arg), row)
            next_row = graph.call_function(op, (next_row, arg))
            next_row.meta = {"val": val}
            if row_custom:
                next_row.meta["custom"] = dict(row_custom)
        body_env = {row: next_row, **{p: p for p in invariant}}
        for chain in chains:
            _copy_chain(graph, chain, body_env)
    next_weights = [body_env[w] for w in weights]

    # The carries go right after the existing ones, before the index.
    with graph.inserting_before(row):
        for i, weight in enumerate(weights):
            carry = graph.placeholder(f"prefetched_weight_{i}")
            carry.meta = {**weight.meta}
            weight.replace_all_uses_with(carry)
    # The old gathers are dead now; nodes they share with live ones (the row
    # index view) still have users and stay.
    old_nodes = set().union(*chains)
    for node in reversed(list(graph.nodes)):
        if node in old_nodes and not node.users:
            graph.erase_node(node)

    outputs = list(output.args[0])
    output.args = (
        type(output.args[0])(
            [*outputs[:n_init], *next_weights, *outputs[n_init:]]
        ),
    )
    graph.lint()
    body.recompile()

    # The scan's outputs: the new carries sit after the old ones.
    added = len(weights)
    for user in list(scan.users):
        if user.target is not operator.getitem:
            raise ValueError(
                f"backward scan {scan.name} has a non-getitem user {user.name}"
            )
        if user.args[1] >= n_init:
            user.args = (scan, user.args[1] + added)
    scan.args = (
        body_attr,
        type(init)([*init, *first_weights]),
        xs,
        additional,
        *scan.args[4:],
    )
    val = list(scan.meta["val"])
    scan.meta["val"] = type(scan.meta["val"])(
        [*val[:n_init], *(w.meta["val"] for w in weights), *val[n_init:]]
    )
    return added


def apply_scan_backward_weight_prefetch(
    gm: fx.GraphModule, example_inputs=None
) -> fx.GraphModule:
    """Carries each backward scan's weight gathers one step ahead.

    Args:
        gm: The traced step, modified in place.
        example_inputs: Unused; the pass-pipeline signature.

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
        count = _prefetch_in_scan(gm, scan)
        logger.info(
            "[scan_bwd_weight_prefetch] %s: %d weight gathers carried one step ahead",
            scan.name,
            count,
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
