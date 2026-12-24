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
or a carry (MoE token gathers) stays in the body. So do the gathers of 1-D
weights (the norm scales): XLA lowers those to one synchronous all-reduce, not
an async gather. Carried, XLA schedules it at the end of the body instead of
the top, and its exposed wait grows (256-chip pfrsc trace: 22.5 -> 202.5
ms/step).

``compile.scan_backward_weight_prefetch_mode`` carries only some of the
weights, picked by their position in a periodic (hybrid) scan body; see
``BACKWARD_PREFETCH_MODES``. The default, ``"all"``, carries every one.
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


def is_gathered_tensor(node: fx.Node) -> bool:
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
    weight: fx.Node, rows: set[fx.Node], parameter_stacks: set[fx.Node]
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
        if node.op != "call_function" or not _is_gather_chain_op(node):
            return None
        chain.add(node)
        stack.extend(node.all_input_nodes)
    if not reads_row:
        return None
    return [node for node in weight.graph.nodes if node in chain]


def find_weight_gathers(
    graph: fx.Graph, rows: set[fx.Node], parameter_stacks: set[fx.Node]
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
        # A 1-D weight's gather is a synchronous all-reduce; see the module
        # docstring.
        if node.meta["val"].dim() == 1:
            continue
        chain = _row_gather_chain(node, rows, parameter_stacks)
        if chain is not None:
            weights.append(node)
            chains.append(chain)
    return weights, chains


def filter_gathers_by_position(
    graph: fx.Graph,
    weights: list[fx.Node],
    chains: list[list[fx.Node]],
    kind: str,
) -> tuple[list[fx.Node], list[list[fx.Node]]]:
    """Keeps the weight gathers of one sublayer of a periodic scan body.

    ``weights`` are in graph order. Sublayers are told apart by their 3-D
    (routed-expert) weight gathers, two per MoE sublayer (``w13``, ``w2``),
    each sublayer's dense gathers coming before its expert ones. ``kind``:

      - ``"all"``: every gather.
      - ``"experts"``: only 3-D expert weight gathers.
      - ``"first"``: every gather up through the first two expert gathers
        (the first sublayer the body runs).
      - ``"first_experts"``: only the first two expert gathers.
      - ``"first_dense"``: only <= 2-D gathers before the first expert gather.
      - ``"last"``: every gather after the expert gathers of all but the last
        sublayer (the last sublayer the body runs, with its experts).
      - ``"last_experts"``: only the last two expert gathers.
      - ``"last_dense"``: only the last sublayer's <= 2-D gathers.

    With fewer than three expert gathers there is one sublayer, so ``first*``
    and ``last*`` agree except that ``first_dense`` drops dense gathers after
    the experts.
    """
    if kind == "all":
        return weights, chains
    node_order = {n: i for i, n in enumerate(graph.nodes)}

    def ndim(w: fx.Node) -> int:
        return getattr(w.meta.get("val"), "ndim", 0)

    expert_indices = [i for i, w in enumerate(weights) if ndim(w) == 3]
    all_indices = range(len(weights))
    if kind == "experts":
        keep = set(expert_indices)
    elif kind == "first_experts":
        keep = set(expert_indices[:2])
    elif kind == "last_experts":
        keep = set(expert_indices[-2:])
    elif kind == "first":
        if expert_indices:
            second = expert_indices[min(1, len(expert_indices) - 1)]
            cutoff = node_order[weights[second]]
            keep = {i for i in all_indices if node_order[weights[i]] <= cutoff}
        else:
            keep = set(all_indices)
    elif kind == "first_dense":
        cutoff = (
            node_order[weights[expert_indices[0]]] if expert_indices else None
        )
        keep = {
            i
            for i in all_indices
            if ndim(weights[i]) <= 2
            and (cutoff is None or node_order[weights[i]] < cutoff)
        }
    elif kind in ("last", "last_dense"):
        # The end of the second-to-last sublayer: its second expert gather.
        cutoff = (
            node_order[weights[expert_indices[-3]]]
            if len(expert_indices) > 2
            else None
        )
        keep = {
            i
            for i in all_indices
            if (cutoff is None or node_order[weights[i]] > cutoff)
            and (kind == "last" or ndim(weights[i]) <= 2)
        }
    else:
        raise ValueError(f"unknown prefetch filter kind {kind!r}")
    return (
        [w for i, w in enumerate(weights) if i in keep],
        [c for i, c in enumerate(chains) if i in keep],
    )


# ``compile.scan_backward_weight_prefetch_mode`` -> ``filter_gathers_by_position``
# kind. The backward scan runs a period's sublayers in reverse, so the first
# sublayer its body runs is the last period position (``plast*``) and the last
# one it runs is position 0 (``p0*``).
BACKWARD_PREFETCH_MODES = {
    "all": "all",
    "experts": "experts",
    "plast": "first",
    "plast_experts": "first_experts",
    "plast_dense": "first_dense",
    "p0": "last",
    "p0_experts": "last_experts",
    "p0_dense": "last_dense",
}


def select_backward_prefetch_gathers(
    graph: fx.Graph,
    weights: list[fx.Node],
    chains: list[list[fx.Node]],
    mode: str,
) -> tuple[list[fx.Node], list[list[fx.Node]]]:
    """The backward weight gathers ``mode`` (a ``BACKWARD_PREFETCH_MODES`` key) keeps.

    Raises:
        ValueError: if ``mode`` is not a ``BACKWARD_PREFETCH_MODES`` key.
    """
    kind = BACKWARD_PREFETCH_MODES.get(mode)
    if kind is None:
        raise ValueError(
            "compile.scan_backward_weight_prefetch_mode must be one of "
            f"{tuple(BACKWARD_PREFETCH_MODES)}, got {mode!r}"
        )
    return filter_gathers_by_position(graph, weights, chains, kind)


def is_step_input(node: fx.Node) -> bool:
    """Whether ``node`` is a traced-step input (a parameter), through views.

    The backward scan's other loop-invariant inputs are the forward scan's
    saved activations; gathering those early would move compute, not a
    parameter gather.
    """
    while node.op == "call_function" and _is_gather_chain_op(node):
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

    A copy into the outer graph drops the body's checkpoint tags: outside the
    scan it is a plain gather, not a recompute. torch_tpu's
    ``mark_activation_checkpoints`` would otherwise treat it as a backward
    remat region and gate every input of the rest of the backward through one
    barrier, flattening the offloaded activation stacks to 2-D (XLA rejects
    that bitcast at 256 chips).
    """
    for node in chain:
        copy = graph.node_copy(node, lambda n: env[n])
        if graph is not node.graph:
            copy.meta.pop("recompute", None)
            copy.meta.pop("ac_graph_id", None)
            custom = copy.meta.get("custom")
            if custom:
                copy.meta["custom"] = {
                    k: v
                    for k, v in custom.items()
                    if k != _SCAN_REVERSE_ANNOTATION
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
            carry.meta = {**weight.meta}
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
    # The new nodes carry the same annotations as the index's own reader.
    row_custom = next(iter(row.users)).meta.get("custom")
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


def _prefetch_in_scan(gm: fx.GraphModule, scan: fx.Node, mode: str = "all") -> int:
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
        p for p, arg in zip(invariant, additional) if is_step_input(arg)
    }
    weights, chains = find_weight_gathers(body.graph, {row}, parameter_stacks)
    if not weights:
        return 0
    total_candidates = len(weights)
    weights, chains = select_backward_prefetch_gathers(
        body.graph, weights, chains, mode
    )
    if mode != "all":
        logger.info(
            "[scan_bwd_weight_prefetch] %s: mode=%s selected %d/%d gathers: %s",
            scan.name,
            mode,
            len(weights),
            total_candidates,
            [tuple(w.meta["val"].shape) for w in weights],
        )
    if not weights:
        return 0
    first_weights = _gather_first_weights(gm, scan, row, invariant, weights, chains)
    next_weights = _gather_next_weights(body.graph, row, invariant, weights, chains)
    replace_gathers_with_carries(body, weights, chains, next_weights, n_init)
    add_carries_to_scan(scan, weights, first_weights, xs, additional)
    return len(weights)


def apply_scan_backward_weight_prefetch(
    gm: fx.GraphModule, example_inputs=None, *, mode: str = "all"
) -> fx.GraphModule:
    """Carries each backward scan's weight gathers one step ahead.

    Args:
        gm: The traced step, modified in place.
        example_inputs: Unused; the pass-pipeline signature.
        mode: Which weight gathers to carry (a ``BACKWARD_PREFETCH_MODES``
            key); ``"all"`` carries every one.

    Returns:
        ``gm``.

    Raises:
        ValueError: if no backward scan has a weight gather to move, since
            enabling the pass there is a configuration error, or if ``mode``
            is unknown.
    """
    del example_inputs
    if mode not in BACKWARD_PREFETCH_MODES:
        raise ValueError(
            "compile.scan_backward_weight_prefetch_mode must be one of "
            f"{tuple(BACKWARD_PREFETCH_MODES)}, got {mode!r}"
        )
    moved = 0
    scans = [n for n in gm.graph.nodes if _is_reverse_by_index_scan(n)]
    for scan in scans:
        count = _prefetch_in_scan(gm, scan, mode)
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
