# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fuse 2-microbatch BF16 gradient sums with their downstream FP32 cast.

Under ``TT_SCAN_MOE_PIPELINE=3`` with ``mixed_precision_reduce="float32"``,
each layer's two microbatches compute separate BF16 weight gradients
(e.g. ``dW13_0``, ``dW13_1`` or ``dW2_0``, ``dW2_1``). Autograd sums them in
BF16, then ``scan_fsdp`` reshapes (when ``efsdp`` does not divide ``E_local``)
and casts to FP32 before the FSDP reduce-scatter:

    s = add(a_bf16, b_bf16)          # [E_local, D, 2F] bf16
    v = view/reshape(s, [E*D, 2F])   # shape change can block XLA fusion
    f = cast(v, float32)             # [E*D, 2F] f32 -> reduce_scatter -> output

This pass rewrites single-consumer ``add(bf16, bf16) -> view* -> to(f32)``
chains inside backward scan bodies into:

    a_v = view*(a_bf16)
    b_v = view*(b_bf16)
    f = add(cast(a_v, float32), cast(b_v, float32))

To avoid rewriting recomputed forward activations (for example a residual
``x + attn_out`` feeding an RMSNorm float32 upcast inside a rematerialized
backward scan body), the pass requires that ``cast(f32)`` reaches only the
scan body's ``output`` node through pure single-input gradient-transport ops
(views, pads, slices, dtype casts, and FSDP reduce-scatter / all-reduce
collectives), mirroring ``bucket_reduce_scatters._is_gradient``. This restricts
rewrites to backward scan gradient outputs (parameter gradients and any FP32
gradient carry).

When combined with ``compile.fuse_tgmm_v2_dw_accum=True``, that pass runs
first and folds ``gmm_v2_swiglu`` ``dW13`` adds into
``tgmm_v2(..., partial_sum=...)``, while this pass rewrites the remaining
2-microbatch gradient sums (``dW2``, shared experts, dense projections, etc.).
"""

from __future__ import annotations

import contextlib
import logging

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

# Single-input layout, cast, and FSDP collective ops that may sit between a
# gradient's FP32 cast and the backward scan body's ``output`` node.
_GRADIENT_TRANSPORT_OPS = _COMMUTABLE_VIEW_OPS | frozenset({
    _TO_COPY,
    _CONVERT,
    torch.ops.aten.contiguous.default,
    torch.ops.aten.constant_pad_nd.default,
    torch.ops.aten.movedim.int,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.slice_copy.Tensor,
    torch.ops._c10d_functional.reduce_scatter_tensor.default,
    torch.ops._c10d_functional.all_reduce.default,
    torch.ops._c10d_functional.wait_tensor.default,
})

_EXTRA_GRADIENT_TRANSPORT_OP_NAMES = frozenset({
    "tpu::_reduce_scatter_dim.default",
    "tpu::_reduce_scatter_dim",
})


def _is_f32_cast(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    if node.target is _TO_COPY:
        return node.kwargs.get("dtype") is torch.float32
    if node.target is _CONVERT:
        return len(node.args) >= 2 and node.args[1] is torch.float32
    return False


def _is_gradient_transport_op(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    if node.target in _GRADIENT_TRANSPORT_OPS:
        return True
    if isinstance(node.target, torch._ops.OpOverload):
        return node.target.name() in _EXTRA_GRADIENT_TRANSPORT_OP_NAMES
    return False


def _reaches_only_gradient_output(cast_node: fx.Node) -> bool:
    """Whether ``cast_node`` flows solely to ``output`` via gradient-transport ops.

    Rejects recomputed forward activations (such as a residual ``x + attn_out``
    feeding an RMSNorm float32 upcast) because their downstream users include
    math ops (``pow``, ``mul``, ``mean``, ``rsqrt``, ...) or multi-input nodes.
    """
    if not cast_node.users:
        return False
    seen: set[fx.Node] = set()
    stack = list(cast_node.users)
    saw_output = False
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if cur.op == "output":
            saw_output = True
            continue
        if (
            not cur.users
            or len(cur.all_input_nodes) != 1
            or not _is_gradient_transport_op(cur)
        ):
            return False
        stack.extend(cur.users)
    return saw_output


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
    graph: fx.Graph,
    *,
    min_numel: int = 1024 * 1024,
    fused_details: list[str] | None = None,
) -> int:
    """Rewrite gradient ``add(bf16, bf16) -> view* -> cast(f32)`` into FP32 add."""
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
        if not _reaches_only_gradient_output(cast_node):
            continue
        candidates.append((node, chain, cast_node))

    rewritten = 0
    for add_node, chain, cast_node in candidates:
        a, b = add_node.args
        add_shape = tuple(a.meta["val"].shape)
        if fused_details is not None:
            custom = cast_node.meta.get("custom") or add_node.meta.get("custom")
            fqn = (
                custom.get("module_fqn", "")
                if isinstance(custom, dict)
                else ""
            )
            tag = f"{cast_node.name}:{add_shape}"
            if fqn:
                tag = f"{tag}({fqn})"
            fused_details.append(tag)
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


def apply_scan_fuse_fp32_grad_accum_pass(
    gm: fx.GraphModule,
    example_inputs=None,
    *,
    min_numel: int = 1024 * 1024,
) -> fx.GraphModule:
    """Run ``fuse_fp32_grad_accum`` on backward scan bodies."""
    del example_inputs
    total = 0
    n_bwd_scans = 0
    for scan in gm.graph.find_nodes(op="call_function", target=_SCAN):
        if not _is_backward_node(scan):
            continue
        n_bwd_scans += 1
        body = getattr(gm, scan.args[0].target)
        details: list[str] = []
        n = fuse_fp32_grad_accum(
            body.graph, min_numel=min_numel, fused_details=details
        )
        if n > 0:
            body.graph.lint()
            body.recompile()
            total += n
            logger.info(
                "[fuse_fp32_grad_accum] %s: fused %d bf16-add->f32-cast"
                " gradient chain(s) (%s)",
                scan.name,
                n,
                ", ".join(details),
            )
    logger.info(
        "[fuse_fp32_grad_accum] Total: fused %d chain(s) across %d backward"
        " scan(s)",
        total,
        n_bwd_scans,
    )
    return gm
