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

"""Prefetch recomputed MoE EP dispatch token all-gathers one step early in backward.

Under ``compile.scan_moe_cross_layer`` with ``attention.wo`` saved in HBM and
``layer_input`` / ``layer_output`` offloaded to host, backward MoE iteration ``i``
starts immediately with ``MB1`` and ``MB0`` ``bf16_gather_gate_remat_and_x``,
leaving < 0.7 ms of pre-MoE TensorCore work to hide ``SC0``'s two recomputed
``bf16[65536, 56, 128]`` (896 MiB) EP dispatch token all-gathers
(``x_all_b`` and ``x_all_a``: 232.41 + 124.71 = 357.12 ms/core exposed wait on
256 TPU7x chips in ``W3b``, while ``Bwd SC0`` is 33.5% idle later in the layer).

Unlike ``dy_all_a``, ``x_all_b`` and ``x_all_a`` depend exclusively on
loop-invariant stacks indexed at ``row`` (host-offloaded ``layer_output`` /
``layer_input``, saved ``attention.wo``, and ``ffn_norm.weight``). This pass
carries ``(h_reload, x_all)`` from ``max(row - 1, 0)`` across the backward scan
loop — deduplicating the host ``ao.reload`` so PCIe H2D and ``SC0`` byte volumes
remain unchanged — and fences ``next_row`` behind each carried ``x_all``'s final
backward consumer so ``next_x_all`` launches only after ``x_all`` is dead
(avoiding ``CopyInsertion`` back-edge copies, extra 896 MiB buffers, and
``t = 0`` ``SC0`` contention with ``dy_all_a``).
"""

from __future__ import annotations

import logging
import operator

import torch
from torch import fx
from torch._inductor.fx_passes.bucketing import (
    is_all_gather_into_tensor,
    is_wait_tensor,
)

from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_weight_prefetch import (
    _is_gather_chain_op,
    _is_reverse_by_index_scan,
    _rows_descend,
    add_carries_to_scan,
    fake_call,
    is_gathered_tensor,
    SCAN_REVERSE_ANNOTATION,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    _optimization_barrier,
)

logger = logging.getLogger(__name__)

_SCAN = torch.ops.higher_order.scan

_EP_NORM_AND_RELOAD_OPS = frozenset({
    "ao::reload",
    "ao::wait_tensor",
    "aten::unsqueeze",
    "aten::unsqueeze_copy",
    "aten::expand",
    "aten::expand_copy",
    "aten::contiguous",
    "aten::add",
    "aten::sub",
    "aten::mul",
    "aten::div",
    "aten::pow",
    "aten::rsqrt",
    "aten::mean",
    "aten::sum",
    "aten::_fused_rms_norm",
    "aten::rms_norm",
    "aten::native_layer_norm",
})


def _is_single_operand_barrier(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    if node.target is _optimization_barrier:
        return len(node.args) == 1
    if isinstance(node.target, torch._ops.OpOverload):
        return (
            node.target._schema.name == "tpu::_optimization_barrier"
            and bool(node.args)
            and isinstance(node.args[0], (list, tuple))
            and len(node.args[0]) == 1
        )
    return False


def _is_ao_reload_wait(node: fx.Node) -> bool:
    if not (
        node.op == "call_function"
        and isinstance(node.target, torch._ops.OpOverload)
        and node.target._schema.name == "ao::wait_tensor"
        and node.args
        and isinstance(node.args[0], fx.Node)
    ):
        return False
    src = node.args[0]
    return (
        src.op == "call_function"
        and isinstance(src.target, torch._ops.OpOverload)
        and src.target._schema.name == "ao::reload"
    )


def _is_allowed_intermediate_op(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    if node.target is operator.getitem or _is_single_operand_barrier(node):
        return True
    if is_gathered_tensor(node) or is_all_gather_into_tensor(node):
        return False
    target = node.target
    if not isinstance(target, torch._ops.OpOverload):
        return False
    schema_name = target._schema.name
    if schema_name in (
        "_c10d_functional::all_gather_into_tensor",
        "_c10d_functional::wait_tensor",
        "tpu::_all_gather_dim",
    ):
        return False
    return schema_name in _EP_NORM_AND_RELOAD_OPS or _is_gather_chain_op(
        node, include_copy_views=True
    )


def _is_pure_view_op(node: fx.Node) -> bool:
    if node.op != "call_function" or not isinstance(
        node.target, torch._ops.OpOverload
    ):
        return False
    if node.target.is_view or torch.Tag.view_copy in node.target.tags:
        return True
    return node.target._schema.name in (
        "aten::_unsafe_view",
        "aten::reshape",
        "aten::view",
    )


def _ep_gather_chain(
    ag: fx.Node,
    rows: set[fx.Node],
    invariants: set[fx.Node],
) -> list[fx.Node] | None:
    """Nodes computing ``ag`` from ``rows`` and ``invariants`` (no carries/GEMMs)."""
    chain: set[fx.Node] = {ag}
    stack = list(ag.all_input_nodes)
    if is_wait_tensor(ag) and isinstance(ag.args[0], fx.Node) and is_all_gather_into_tensor(ag.args[0]):
        chain.add(ag.args[0])
        stack = [n for n in ag.args[0].all_input_nodes]
    reads_row = False
    reads_activation_or_norm = False
    while stack:
        node = stack.pop()
        if node in rows:
            reads_row = True
            continue
        if node in invariants:
            continue
        if node in chain:
            continue
        if not _is_allowed_intermediate_op(node):
            return None
        if isinstance(node.target, torch._ops.OpOverload) and (
            node.target._schema.name in _EP_NORM_AND_RELOAD_OPS
        ):
            reads_activation_or_norm = True
        chain.add(node)
        stack.extend(node.all_input_nodes)
    if not (reads_row and reads_activation_or_norm):
        return None
    return [n for n in ag.graph.nodes if n in chain]


def _copy_ep_chain(
    graph: fx.Graph,
    chain: list[fx.Node],
    env: dict[fx.Node, object],
) -> None:
    """Copies ``chain`` into ``graph``; elides single-operand barriers outside scan."""
    in_outer = any(n.graph is not graph for n in chain)
    for node in chain:
        if node in env:
            continue
        if in_outer and _is_single_operand_barrier(node):
            raw_in = node.args[0][0] if node.target is not _optimization_barrier else node.args[0]
            env[node] = (env[raw_in],)
            continue
        if (
            in_outer
            and node.op == "call_function"
            and node.target is operator.getitem
            and isinstance(env.get(node.args[0]), tuple)
        ):
            env[node] = env[node.args[0]][node.args[1]]  # type: ignore[index]
            continue
        copied = graph.node_copy(node, lambda n: env[n])  # type: ignore[arg-type]
        if in_outer:
            copied.meta.pop("recompute", None)
            copied.meta.pop("ac_graph_id", None)
            custom = copied.meta.get("custom")
            if custom:
                copied.meta["custom"] = {
                    k: v for k, v in custom.items() if k != SCAN_REVERSE_ANNOTATION
                }
        env[node] = copied


def _fence_next_row_after_last_reader(
    graph: fx.Graph,
    ag: fx.Node,
    next_row: fx.Node,
    excluded: set[fx.Node],
) -> fx.Node:
    """Gates ``next_row`` behind ``ag``'s final non-view consumer in ``graph``."""
    order = {n: idx for idx, n in enumerate(graph.nodes)}
    readers: list[fx.Node] = []
    pending = [ag]
    seen: set[fx.Node] = set()
    while pending:
        cur = pending.pop()
        for user in cur.users:
            if user in seen or user in excluded or user.op == "output":
                continue
            seen.add(user)
            if _is_pure_view_op(user):
                pending.append(user)
            elif user.op == "call_function":
                readers.append(user)
    if not readers:
        return next_row
    last_reader = max(readers, key=order.__getitem__)
    anchor_val: fx.Node | None = None
    insert_after = last_reader
    if isinstance(last_reader.meta.get("val"), torch.Tensor):
        anchor_val = last_reader
    else:
        getitems = sorted(
            [
                u
                for u in last_reader.users
                if u.op == "call_function"
                and u.target is operator.getitem
                and isinstance(u.meta.get("val"), torch.Tensor)
            ],
            key=order.__getitem__,
        )
        if getitems:
            anchor_val = getitems[0]
            insert_after = getitems[-1]
    if anchor_val is None:
        return next_row

    cutoff = order[insert_after]
    downstream_users = [
        u for u in list(anchor_val.users) if order.get(u, -1) > cutoff
    ]
    with graph.inserting_after(insert_after):
        barrier = graph.call_function(_optimization_barrier, (anchor_val, next_row))
        barrier.meta = {"val": (anchor_val.meta["val"], next_row.meta["val"])}
    with graph.inserting_after(barrier):
        anchor_fenced = graph.call_function(operator.getitem, (barrier, 0))
        anchor_fenced.meta = {**anchor_val.meta}
    with graph.inserting_after(anchor_fenced):
        row_fenced = graph.call_function(operator.getitem, (barrier, 1))
        row_fenced.meta = {**next_row.meta}
    for u in downstream_users:
        u.replace_input_with(anchor_val, anchor_fenced)
    return row_fenced


def _replace_ep_gathers_with_carries(
    body: fx.GraphModule,
    carried_nodes: list[fx.Node],
    chains: list[list[fx.Node]],
    next_nodes: list[fx.Node],
    n_init: int,
) -> None:
    """Replaces ``carried_nodes`` with ``prefetched_ep_*`` carries in ``body``."""
    graph = body.graph
    after_carries = graph.find_nodes(op="placeholder")[n_init]
    with graph.inserting_before(after_carries):
        for i, item in enumerate(carried_nodes):
            carry = graph.placeholder(f"prefetched_ep_{i}")
            carry.meta = {"val": item.meta["val"]}
            item.replace_all_uses_with(carry)
    old_nodes = set().union(*chains)
    for node in reversed(list(graph.nodes)):
        if node in old_nodes and not node.users:
            graph.erase_node(node)
    output = graph.output_node()
    outputs = list(output.args[0])
    output.args = (
        type(output.args[0])([*outputs[:n_init], *next_nodes, *outputs[n_init:]]),
    )
    graph.lint()
    body.recompile()


def apply_scan_backward_ep_prefetch(
    gm: fx.GraphModule,
    example_inputs=None,
    *,
    min_bytes: int = 16 * 1024**2,
    max_gathers: int = 2,
    fence_after_last_use: bool = True,
) -> fx.GraphModule:
    """Carries recomputed backward EP dispatch token all-gathers one step ahead."""
    del example_inputs
    if max_gathers <= 0:
        return gm
    total_ep = 0
    total_reloads = 0
    scans = [n for n in gm.graph.nodes if _is_reverse_by_index_scan(n)]
    for scan in scans:
        body_attr, init, xs, additional = scan.args[:4]
        body: fx.GraphModule = getattr(gm, body_attr.target)
        scans_of_body = [
            n
            for n in gm.graph.find_nodes(op="call_function", target=_SCAN)
            if n.args[0].target == body_attr.target
        ]
        if len(scans_of_body) > 1 or not _rows_descend(scan, body):
            continue
        placeholders = body.graph.find_nodes(op="placeholder")
        n_init = len(init)
        row = placeholders[n_init]
        invariant = placeholders[n_init + 1 :]
        if len(invariant) != len(additional):
            continue
        inv_set = set(invariant)

        ep_gathers: list[fx.Node] = []
        ep_chains: list[list[fx.Node]] = []
        for node in body.graph.nodes:
            if not is_gathered_tensor(node):
                continue
            val = node.meta["val"]
            if val.numel() * val.element_size() < min_bytes:
                continue
            chain = _ep_gather_chain(node, {row}, inv_set)
            if chain is not None:
                ep_gathers.append(node)
                ep_chains.append(chain)
                if len(ep_gathers) >= max_gathers:
                    break
        if not ep_gathers:
            continue

        # Also carry any host `ao::wait_tensor(ao::reload(...))` inside each
        # chain so `layer_output` / `layer_input` is reloaded only once per step.
        carried_nodes: list[fx.Node] = []
        next_nodes: list[fx.Node] = []

        # 1. Prologue before `scan` for row = L - 1.
        index = xs[0]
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
            first_env: dict[fx.Node, object] = {
                row: first_row,
                **dict(zip(invariant, additional)),
            }
            for chain in ep_chains:
                _copy_ep_chain(gm.graph, chain, first_env)

        # 2. Compute `next_row = clamp_min(row - 1, 0)` near top of `body`.
        row_custom = next(
            (
                u.meta["custom"]
                for u in row.users
                if SCAN_REVERSE_ANNOTATION in (u.meta.get("custom") or {})
            ),
            None,
        )
        insert_pt = placeholders[-1]
        with body.graph.inserting_after(insert_pt):
            sub_val = fake_call(torch.ops.aten.sub.Tensor, (row.meta["val"], 1), row)
            sub_node = body.graph.call_function(torch.ops.aten.sub.Tensor, (row, 1))
            sub_node.meta = {"val": sub_val}
            if row_custom:
                sub_node.meta["custom"] = dict(row_custom)
        with body.graph.inserting_after(sub_node):
            clamp_val = fake_call(
                torch.ops.aten.clamp_min.default, (sub_val, 0), row
            )
            next_row = body.graph.call_function(
                torch.ops.aten.clamp_min.default, (sub_node, 0)
            )
            next_row.meta = {"val": clamp_val}
            if row_custom:
                next_row.meta["custom"] = dict(row_custom)

        all_chain_nodes = set().union(*ep_chains)
        seen_carried: set[fx.Node] = set()
        next_by_orig: dict[fx.Node, fx.Node] = {}
        for ag, chain in zip(ep_gathers, ep_chains, strict=True):
            row_for_chain = (
                _fence_next_row_after_last_reader(
                    body.graph, ag, next_row, all_chain_nodes
                )
                if fence_after_last_use
                else next_row
            )
            chain_env: dict[fx.Node, object] = {
                row: row_for_chain,
                **{p: p for p in invariant},
            }
            # Share already-computed next reloads if two gathers read one reload.
            for n in chain:
                if n in next_by_orig:
                    chain_env[n] = next_by_orig[n]
            with body.graph.inserting_before(body.graph.output_node()):
                _copy_ep_chain(body.graph, chain, chain_env)
            for n in chain:
                if _is_ao_reload_wait(n) and n not in seen_carried:
                    seen_carried.add(n)
                    carried_nodes.append(n)
                    nxt = chain_env[n]
                    assert isinstance(nxt, fx.Node)
                    next_nodes.append(nxt)
                    next_by_orig[n] = nxt
                    total_reloads += 1
            if ag not in seen_carried:
                seen_carried.add(ag)
                carried_nodes.append(ag)
                nxt_ag = chain_env[ag]
                assert isinstance(nxt_ag, fx.Node)
                next_nodes.append(nxt_ag)
                next_by_orig[ag] = nxt_ag
                total_ep += 1

        first_nodes = [first_env[n] for n in carried_nodes]
        assert all(isinstance(x, fx.Node) for x in first_nodes)
        _replace_ep_gathers_with_carries(
            body, carried_nodes, ep_chains, next_nodes, n_init
        )
        add_carries_to_scan(
            scan,
            carried_nodes,
            first_nodes,  # type: ignore[arg-type]
            xs,
            additional,
        )
        logger.info(
            "[scan_bwd_ep_prefetch] %s: %d EP dispatch gathers (+ %d host reloads)"
            " carried one step ahead (fence=%s, min_bytes=%d)",
            scan.name,
            len(ep_gathers),
            len(carried_nodes) - len(ep_gathers),
            fence_after_last_use,
            min_bytes,
        )

    if not total_ep:
        raise ValueError(
            "compile.scan_backward_ep_prefetch found no backward scan with a "
            f"recomputed EP dispatch gather >= {min_bytes} bytes "
            f"({len(scans)} backward scans)"
        )
    gm.graph.lint()
    gm.recompile()
    return gm
