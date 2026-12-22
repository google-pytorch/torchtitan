# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fuse 2-microbatch BF16 gradient sums with their downstream FP32 cast.

Under ``TT_SCAN_MOE_PIPELINE=3`` with ``mixed_precision_reduce="float32"``,
each layer's two microbatches compute separate BF16 expert weight gradients
(e.g. ``dW13_0``, ``dW13_1`` of shape ``[E_local, 7168, 4096]``). Autograd sums
them in BF16 in 3-D, then ``scan_fsdp`` reshapes (when ``efsdp`` does not
divide ``E_local``, e.g. ``efsdp=128`` on 4x8x8) and casts to FP32 before the
FSDP reduce-scatter:

    s = add(a_bf16, b_bf16)          # [E_local, D, 2F] bf16
    v = view/reshape(s, [E*D, 2F])   # shape change can block XLA fusion
    f = cast(v, float32)             # [E*D, 2F] f32

In Phase-1 61L 4x8x8 EP=4 XProf, the unfused 3-D BF16 ``add`` and downstream
``bitcast_convert_fusion`` ran as two separate HBM passes (~618 ms/step total)
while accumulating the two microbatch partials in BF16 before widening to FP32.

This pass rewrites single-consumer ``add(bf16, bf16) -> view* -> to(f32)``
chains inside backward scan bodies into:

    a_v = view*(a_bf16)
    b_v = view*(b_bf16)
    f = add(cast(a_v, float32), cast(b_v, float32))

This upgrades 2-microbatch weight gradient accumulation to true FP32 before
cross-rank reduce-scatter and lets XLA lower both casts and the add into one
``convert_add_fusion`` pass (on 2x2x4 ``efsdp=8``, where no 3-D->2-D reshape
is needed and XLA already fused ``add_convert_fusion``, step time was flat;
at 4x8x8 ``EP=16``, isolated throughput delta was ``+1 / -7 tok/s/chip`` at
2/core and 4/core, while standalone 4x8x8 ``efsdp=128`` step-time delta has
not been isolated separately from the full BF16+FP32 stack).
"""

from __future__ import annotations

import contextlib
import logging
import operator
import os

import torch
from torch import fx
from torch._guards import detect_fake_mode

from torchtitan.experiments.graph_trainer.common_utils import _is_backward_node

logger = logging.getLogger(__name__)

_SCAN = torch.ops.higher_order.scan
_ADD = torch.ops.aten.add.Tensor
_TO_COPY = torch.ops.aten._to_copy.default
_CONVERT = torch.ops.prims.convert_element_type.default

# Pure shape/metadata ops (and their functionalized ``*_copy`` variants inside
# ``higher_order.scan`` bodies) that commute with elementwise cast/add on
# contiguous or stride-compatible tensors. Only ops that preserve elementwise
# 1-to-1 bijection without altering values are included.
_COMMUTABLE_VIEW_OPS = frozenset({
    torch.ops.aten.alias.default,
    torch.ops.aten.alias_copy.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.detach.default,
    torch.ops.aten.detach_copy.default,
    torch.ops.aten.permute.default,
    torch.ops.aten.permute_copy.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.squeeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.squeeze_copy.default,
    torch.ops.aten.squeeze_copy.dim,
    torch.ops.aten.squeeze_copy.dims,
    torch.ops.aten.transpose.int,
    torch.ops.aten.transpose_copy.int,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.unsqueeze_copy.default,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.view.default,
    torch.ops.aten.view_copy.default,
})


def _is_f32_cast(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    if node.target is _TO_COPY:
        return node.kwargs.get("dtype") is torch.float32
    if node.target is _CONVERT:
        return len(node.args) >= 2 and node.args[1] is torch.float32
    return False


def _trace_single_user_to_f32_cast(
    start: fx.Node,
) -> tuple[list[fx.Node], fx.Node] | None:
    """Follow a single-user chain of view/reshape ops from ``start`` to an f32 cast."""
    chain: list[fx.Node] = []
    cur = start
    while True:
        if len(cur.users) != 1:
            return None
        nxt = next(iter(cur.users))
        if _is_f32_cast(nxt):
            return chain, nxt
        if nxt.op != "call_function" or nxt.target not in _COMMUTABLE_VIEW_OPS:
            return None
        if not nxt.args or nxt.args[0] is not cur:
            return None
        chain.append(nxt)
        cur = nxt


def _replay_op(
    graph: fx.Graph,
    template: fx.Node,
    src: fx.Node,
    src_val: torch.Tensor,
) -> fx.Node:
    """Emit a clone of ``template`` with ``args[0]`` replaced by ``src``."""
    new_args = (src, *template.args[1:])
    new_kwargs = dict(template.kwargs)
    new_node = graph.call_function(template.target, new_args, new_kwargs)
    with detect_fake_mode([src_val]) or contextlib.nullcontext():
        new_val = template.target(src_val, *template.args[1:], **new_kwargs)
    new_node.meta["val"] = new_val
    if "custom" in template.meta:
        new_node.meta["custom"] = dict(template.meta["custom"])
    return new_node


def fuse_fp32_grad_accum(
    graph: fx.Graph, *, min_numel: int = 1024 * 1024
) -> int:
    """Rewrite ``add(bf16, bf16) -> view* -> cast(f32)`` into ``add(cast(view*(a)), cast(view*(b)))``."""
    candidates: list[tuple[fx.Node, list[fx.Node], fx.Node]] = []
    for node in graph.nodes:
        if node.op != "call_function" or node.target is not _ADD:
            continue
        if len(node.args) != 2 or node.kwargs:
            continue
        a, b = node.args
        if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)):
            continue
        va = a.meta.get("val")
        vb = b.meta.get("val")
        if not (isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor)):
            continue
        if va.dtype is not torch.bfloat16 or vb.dtype is not torch.bfloat16:
            continue
        if va.shape != vb.shape or va.numel() < min_numel:
            continue
        found = _trace_single_user_to_f32_cast(node)
        if found is None:
            continue
        chain, cast_node = found
        candidates.append((node, chain, cast_node))

    rewritten = 0
    for add_node, chain, cast_node in candidates:
        a, b = add_node.args
        va = a.meta["val"]
        vb = b.meta["val"]
        with graph.inserting_before(cast_node):
            cur_a, cur_b = a, b
            for op_node in chain:
                cur_a = _replay_op(graph, op_node, cur_a, cur_a.meta["val"])
                cur_b = _replay_op(graph, op_node, cur_b, cur_b.meta["val"])
            fa = _replay_op(graph, cast_node, cur_a, cur_a.meta["val"])
            fb = _replay_op(graph, cast_node, cur_b, cur_b.meta["val"])
            f32_add = graph.call_function(_ADD, (fa, fb))
            with detect_fake_mode([fa.meta["val"], fb.meta["val"]]) or contextlib.nullcontext():
                f32_add.meta["val"] = _ADD(fa.meta["val"], fb.meta["val"])
            if "custom" in cast_node.meta:
                f32_add.meta["custom"] = dict(cast_node.meta["custom"])
            cast_node.replace_all_uses_with(f32_add)
        graph.erase_node(cast_node)
        for op_node in reversed(chain):
            graph.erase_node(op_node)
        graph.erase_node(add_node)
        rewritten += 1
    return rewritten


def _can_reach(src: fx.Node, dst: fx.Node) -> bool:
    """Return True if ``dst`` is reachable from ``src`` following forward user edges."""
    seen: set[fx.Node] = set()
    stack = list(src.users)
    while stack:
        cur = stack.pop()
        if cur is dst:
            return True
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(cur.users)
    return False


_COMBINE_BWD_TO_ACCUM = {
    "tt_experts::gmm_v2_swiglu_combine_bwd": (
        "gmm_v2_swiglu_combine_bwd_accum"
    ),
    "tt_experts::gmm_v2_swiglu_combine_dxc_bwd": (
        "gmm_v2_swiglu_combine_dxc_bwd_accum"
    ),
}


def _match_combine_bwd_getitem(node: fx.Node) -> tuple[fx.Node, int] | None:
    """If ``node`` is ``getitem(combine_bwd[_dxc], idx)``, return ``(bwd, idx)``."""
    if (
        node.op != "call_function"
        or node.target is not operator.getitem
        or len(node.args) != 2
        or not isinstance(node.args[0], fx.Node)
        or not isinstance(node.args[1], int)
    ):
        return None
    src = node.args[0]
    if (
        src.op == "call_function"
        and isinstance(src.target, torch._ops.OpOverload)
        and src.target.name().split(".")[0] in _COMBINE_BWD_TO_ACCUM
    ):
        return src, node.args[1]
    return None


def fuse_tgmm_fp32_grad_accum(graph: fx.Graph) -> int:
    """Fuse paired 2-MB ``gmm_v2_swiglu_combine_bwd`` dW adds into ``tgmm_v2_fusible``.

    Matches pairs ``(first_bwd, second_bwd)`` of ``gmm_v2_swiglu_combine_bwd``
    whose ``dw13`` (output 1) and ``dw2`` (output 2) feed single-consumer
    ``add(bf16, bf16) -> view* -> cast(f32)`` chains, and rewrites ``second_bwd``
    into ``gmm_v2_swiglu_combine_bwd_accum(..., dw13_first, dw2_first)`` so
    ``second_bwd``'s ``tgmm_v2`` epilogues accumulate into ``dw*_first`` and
    emit ``float32`` directly (eliminating the HBM ``convert_add_fusion`` pass
    and the second BF16 dW buffer).
    """
    order = {n: i for i, n in enumerate(graph.nodes)}
    # Map (first_bwd, second_bwd) -> {out_idx (1 or 2): (add_node, chain, cast_node, gi_first, gi_second)}
    by_pair: dict[
        tuple[fx.Node, fx.Node],
        dict[int, tuple[fx.Node, list[fx.Node], fx.Node, fx.Node, fx.Node]],
    ] = {}
    for node in graph.nodes:
        if node.op != "call_function" or node.target is not _ADD:
            continue
        if len(node.args) != 2 or node.kwargs:
            continue
        a, b = node.args
        if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)):
            continue
        ma = _match_combine_bwd_getitem(a)
        mb = _match_combine_bwd_getitem(b)
        if ma is None or mb is None:
            continue
        bwd_a, idx_a = ma
        bwd_b, idx_b = mb
        if bwd_a is bwd_b or idx_a != idx_b or idx_a not in (1, 2):
            continue
        if len(a.users) != 1 or len(b.users) != 1:
            continue
        va = a.meta.get("val")
        vb = b.meta.get("val")
        if not (isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor)):
            continue
        if va.dtype is not torch.bfloat16 or vb.dtype is not torch.bfloat16:
            continue
        if va.shape != vb.shape:
            continue
        found = _trace_single_user_to_f32_cast(node)
        if found is None:
            continue
        chain, cast_node = found
        if order[bwd_a] < order[bwd_b]:
            first_bwd, second_bwd, gi_first, gi_second = bwd_a, bwd_b, a, b
        else:
            first_bwd, second_bwd, gi_first, gi_second = bwd_b, bwd_a, b, a
        by_pair.setdefault((first_bwd, second_bwd), {})[idx_a] = (
            node,
            chain,
            cast_node,
            gi_first,
            gi_second,
        )

    if not by_pair:
        return 0

    # Ensure `tt_experts::gmm_v2_swiglu_combine[_dxc]_bwd_accum` are registered.
    from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu as _  # noqa: F401

    rewritten = 0
    used_bwds: set[fx.Node] = set()
    for (first_bwd, second_bwd), entries in by_pair.items():
        if 1 not in entries or 2 not in entries:
            continue
        if first_bwd in used_bwds or second_bwd in used_bwds:
            continue
        if _can_reach(second_bwd, first_bwd):
            continue
        bwd_name = second_bwd.target.name().split(".")[0]
        accum_attr = _COMBINE_BWD_TO_ACCUM.get(bwd_name)
        if accum_attr is None:
            continue
        accum_op = getattr(torch.ops.tt_experts, accum_attr).default

        add13, chain13, cast13, gi13_first, gi13_second = entries[1]
        add2, chain2, cast2, gi2_first, gi2_second = entries[2]

        # Validate all users and metadata of second_bwd BEFORE mutating the graph.
        second_getitems: dict[int, list[fx.Node]] = {}
        ok = True
        for u in list(second_bwd.users):
            if (
                u.op == "call_function"
                and u.target is operator.getitem
                and len(u.args) == 2
                and isinstance(u.args[1], int)
            ):
                idx = u.args[1]
                if idx == 1 and u is not gi13_second and u.users:
                    ok = False
                    break
                if idx == 2 and u is not gi2_second and u.users:
                    ok = False
                    break
                second_getitems.setdefault(idx, []).append(u)
            else:
                ok = False
                break
        if not ok:
            continue

        sec_vals = second_bwd.meta.get("val")
        if not (isinstance(sec_vals, (tuple, list)) and len(sec_vals) == 4):
            continue

        used_bwds.add(first_bwd)
        used_bwds.add(second_bwd)

        # Ensure first_bwd's dw getitems precede second_bwd in graph order.
        first_bwd.append(gi13_first)
        gi13_first.append(gi2_first)

        with graph.inserting_before(second_bwd):
            new_second = graph.call_function(
                accum_op,
                (*second_bwd.args, gi13_first, gi2_first),
                dict(second_bwd.kwargs),
            )
            with detect_fake_mode(list(sec_vals)) or contextlib.nullcontext():
                new_vals = (
                    sec_vals[0],
                    sec_vals[1].to(torch.float32),
                    sec_vals[2].to(torch.float32),
                    sec_vals[3],
                )
            new_second.meta["val"] = new_vals
            for k in ("custom", "stack_trace", "seq_nr", "nn_module_stack"):
                if k in second_bwd.meta:
                    new_second.meta[k] = (
                        dict(second_bwd.meta[k])
                        if isinstance(second_bwd.meta[k], dict)
                        else second_bwd.meta[k]
                    )

            new_gis: dict[int, fx.Node] = {}
            for idx in (0, 1, 2, 3):
                if idx in (1, 2) or idx in second_getitems:
                    gi = graph.call_function(operator.getitem, (new_second, idx))
                    gi.meta["val"] = new_vals[idx]
                    if "custom" in new_second.meta:
                        gi.meta["custom"] = dict(new_second.meta["custom"])
                    new_gis[idx] = gi

        # Redirect dx (0) and d_row_scale (3) users from second_bwd -> new_second.
        for idx in (0, 3):
            for old_gi in second_getitems.get(idx, ()):
                old_gi.replace_all_uses_with(new_gis[idx])
                graph.erase_node(old_gi)

        # Replay view* chains directly on f32 dw13 / dw2 (dropping add + cast).
        for new_dw, add_n, chain, cast_n, old_gi in (
            (new_gis[1], add13, chain13, cast13, gi13_second),
            (new_gis[2], add2, chain2, cast2, gi2_second),
        ):
            with graph.inserting_before(cast_n):
                cur = new_dw
                for op_node in chain:
                    cur = _replay_op(graph, op_node, cur, cur.meta["val"])
                cast_n.replace_all_uses_with(cur)
            graph.erase_node(cast_n)
            for op_node in reversed(chain):
                graph.erase_node(op_node)
            graph.erase_node(add_n)
            graph.erase_node(old_gi)

        # Erase any unused duplicate getitems on 1/2 before erasing second_bwd.
        for idx in (1, 2):
            for old_gi in second_getitems.get(idx, ()):
                if old_gi in graph.nodes and not old_gi.users:
                    graph.erase_node(old_gi)
        graph.erase_node(second_bwd)
        rewritten += 1

    return rewritten


def apply_scan_fuse_fp32_grad_accum_pass(
    gm: fx.GraphModule,
    example_inputs=None,
    *,
    min_numel: int = 1024 * 1024,
) -> fx.GraphModule:
    """Run ``fuse_fp32_grad_accum`` (and optional TGMM epilogue fusion) on backward scan bodies."""
    del example_inputs
    fuse_tgmm = os.environ.get("TT_SCAN_FUSE_TGMM_FP32_ACCUM", "0") == "1"
    total = 0
    total_tgmm = 0
    for scan in gm.graph.find_nodes(op="call_function", target=_SCAN):
        if not _is_backward_node(scan):
            continue
        body = getattr(gm, scan.args[0].target)
        n_tgmm = fuse_tgmm_fp32_grad_accum(body.graph) if fuse_tgmm else 0
        n = fuse_fp32_grad_accum(body.graph, min_numel=min_numel)
        if n_tgmm > 0 or n > 0:
            body.graph.lint()
            body.recompile()
            total_tgmm += n_tgmm
            total += n
            logger.info(
                "[fuse_fp32_grad_accum] %s: fused %d tgmm-epilogue pair(s) + %d bf16-add->f32-cast chain(s)",
                scan.name,
                n_tgmm,
                n,
            )
    if total_tgmm or total:
        logger.info(
            "[fuse_fp32_grad_accum] Total: fused %d tgmm-epilogue pair(s) + %d chain(s)",
            total_tgmm,
            total,
        )
    return gm
