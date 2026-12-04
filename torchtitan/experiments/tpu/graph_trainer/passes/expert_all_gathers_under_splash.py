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

import operator
import os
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
from torchtitan.tools.logging import logger


def _is_gathered_expert_weight(node: torch.fx.Node) -> bool:
    """A gathered expert weight: TorchTPU's dim-d all-gather, or a funcol wait."""
    fqn = _get_module_fqn(node) + "."
    if (
        node.op != "call_function"
        or ".moe." not in fqn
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


def _anchor_under_gdn() -> bool:
    """Whether ``TT_EXPERT_AG_UNDER_GDN=1`` also anchors under GDN forwards.

    Qwen3.5's GatedDeltaNet layers have no splash attention, so by default
    their expert all-gathers have no compute to hide under. With the flag set,
    the Tokamax GDN forward ops count as anchors as well.

    The flag only takes effect when this pass runs at all, i.e. with
    ``compile.graph_split.expert_all_gathers_under_splash=True``
    (``GraphSplitter.split_and_compile``); otherwise it is ignored.
    """
    return os.environ.get("TT_EXPERT_AG_UNDER_GDN", "0") == "1"


def _is_gdn_forward_op(target: object) -> bool:
    """Whether ``target`` is a Tokamax KDA/GDN forward (not backward) op."""
    return is_gated_delta_op(target) and "_bwd" not in target.name()


def _is_splash_output(node: torch.fx.Node, under_gdn: bool = False) -> bool:
    """Whether ``node`` is the primal output of an anchor forward op.

    That is ``getitem(splash_or_gdn_fwd, 0)``, or, under ``under_gdn``
    (``_anchor_under_gdn()``), a GDN forward that returns a single tensor (the
    primal-only ops ``_demote_unused_gdn_residuals_pass`` produces).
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


def apply_expert_all_gathers_under_splash(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    gathered: dict[tuple, list[torch.fx.Node]] = defaultdict(list)
    splash: dict[tuple, torch.fx.Node] = {}
    under_gdn = _anchor_under_gdn()
    for node in gm.graph.nodes:
        if _get_layer_id(node) == _NOT_IN_LAYERS:
            continue
        if _is_gathered_expert_weight(node):
            gathered[_layer_copy(node)].append(node)
        elif _is_splash_output(node, under_gdn):
            splash[_layer_copy(node)] = node

    order = {node: index for index, node in enumerate(gm.graph.nodes)}
    barriers = 0
    for layer_copy, weights in gathered.items():
        anchor = splash.get(layer_copy)
        if anchor is None:
            continue
        # A gather computed from the Splash output (e.g. the MoE token
        # dispatch gather) cannot be joined with it: that would be a cycle.
        weights = [w for w in weights if not _reads(w, anchor, order)]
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
