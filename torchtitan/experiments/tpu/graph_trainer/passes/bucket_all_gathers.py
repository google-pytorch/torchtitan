# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bundle each scan layer's small weight all-gathers into one.

FSDP all-gathers each parameter on its own, so a scan body issues one
collective per parameter per layer (in both forward and recomputed backward).
For the small ones (norms, routers, small projections) the cost is
per-collective latency, not bytes.

This pass mirrors ``bucket_reduce_scatters.py`` for all-gathers, replacing the
small weight all-gathers of one layer on one group with one:

    x_i [n_i, ...] -> flat [n_i] -> pad to 1024 -> view [rows_i, 1024]
    -> cat [total_rows, 1024] -> tile-pad -> one all-gather
    -> view [group, padded] -> split along dim 1 -> unpad -> contiguous
    -> view back to each gathered weight [group * d0_i, ...]

Rank r's row of the gathered ``[group, padded]`` tensor holds every input's
rank-r shard in the exact same order, so splitting along dim 1 yields
``[group, width_i]`` whose contiguous reshape matches ``all_gather_into_tensor``
bit-for-bit.
"""

from __future__ import annotations

import contextlib
import logging
import operator
from collections import defaultdict

import torch
from torch._guards import detect_fake_mode
from torch import fx

from torchtitan.experiments.graph_trainer.common_utils import _get_layer_id

logger = logging.getLogger(__name__)


_ALL_GATHER = torch.ops._c10d_functional.all_gather_into_tensor.default
_WAIT_TENSOR = torch.ops._c10d_functional.wait_tensor.default
_SCAN = torch.ops.higher_order.scan
_ROW = 1024


def _closure(nodes, step) -> set[fx.Node]:
    """``nodes`` and every node reachable from them through ``step``."""
    seen, stack = set(), list(nodes)
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            stack.extend(step(node))
    return seen


_PURE_WEIGHT_OPS = frozenset({
    torch.ops.aten._to_copy.default,
    torch.ops.aten.alias.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.detach.default,
    torch.ops.aten.permute.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.select.int,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.squeeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.transpose.int,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.view.default,
    torch.ops.prims.convert_element_type.default,
})


def _is_weight_shard(x: fx.Node) -> bool:
    """Whether ``x`` only traces back to scan body placeholders via pure
    dtype/layout/slice ops (casts/views/reshapes/clones/selects), not computed
    activations or other collectives (e.g. EP RoE token all-gathers)."""
    seen: set[fx.Node] = set()
    stack: list[fx.Node] = [x]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        if n.op == "placeholder":
            continue
        if n.op != "call_function":
            return False
        if n.target is torch.ops.aten.index_select.default:
            # Backward scan bodies index reversed weight stacks via index_select(stack, 0, idx).
            idx_val = (
                n.args[2].meta.get("val")
                if len(n.args) >= 3 and isinstance(n.args[2], fx.Node)
                else None
            )
            if (
                isinstance(n.args[0], fx.Node)
                and isinstance(idx_val, torch.Tensor)
                and not idx_val.is_floating_point()
                and idx_val.numel() == 1
            ):
                stack.append(n.args[0])
                continue
            return False
        if n.target not in _PURE_WEIGHT_OPS:
            return False
        stack.extend(n.all_input_nodes)
    return True


def _bucket(graph: fx.Graph, items: list[tuple[fx.Node, fx.Node]]) -> str:
    """Replace ``items``' (all-gather, wait) pairs with one of each."""
    _, group_size, group_name = items[0][0].args[:3]
    pos = {n: i for i, n in enumerate(graph.nodes)}
    inputs = [ag.args[0] for ag, _ in items]
    anchor = max(inputs, key=pos.__getitem__)
    waits = {w for _, w in items}
    readers = _closure(waits, lambda n: n.users) - waits
    early = [n for n in graph.nodes if n in readers and pos[n] < pos[anchor]]
    if _closure(inputs, lambda n: n.all_input_nodes) & (waits | set(early)):
        return "skipped: an input reads another all-gather's result"

    custom = items[0][0].meta.get("custom")

    def emit(target, args, val, kwargs=None):
        nonlocal anchor
        with graph.inserting_after(anchor):
            anchor = graph.call_function(target, args, kwargs or {})
        anchor.meta["val"] = val
        if custom:
            anchor.meta["custom"] = dict(custom)
        return anchor

    vals = [x.meta["val"] for x in inputs]
    with detect_fake_mode(vals) or contextlib.nullcontext():
        flats, sizes = [], []
        for x, v in zip(inputs, vals):
            n_el = v.numel()
            sizes.append(n_el)
            # Ensure contiguous before flattening so multi-dim transposed views
            # preserve rank-local element order.
            if not v.is_contiguous():
                v = v.contiguous()
                x = emit(
                    torch.ops.aten.clone.default,
                    (x,),
                    v,
                    {"memory_format": torch.contiguous_format},
                )
            flat = v.reshape(n_el)
            x = emit(torch.ops.aten.reshape.default, (x, [n_el]), flat)
            pad = -n_el % _ROW
            if pad:
                flat = flat.new_empty(n_el + pad)
                x = emit(torch.ops.aten.constant_pad_nd.default, (x, [0, pad]), flat)
            flat = flat.reshape(-1, _ROW)
            x = emit(torch.ops.aten.reshape.default, (x, list(flat.shape)), flat)
            flats.append(x)

        widths = [f.meta["val"].shape[0] * _ROW for f in flats]
        k = sum(widths)
        # Whole TPU tiles ([8, 1024] f32 / [16, 1024] bf16) per shard.
        tile_rows = _tile_rows(vals[0].element_size())
        padded = -(-k // (tile_rows * _ROW)) * tile_rows * _ROW
        if padded != k:
            flats.append(
                emit(
                    torch.ops.aten.new_zeros.default,
                    (flats[0], [(padded - k) // _ROW, _ROW]),
                    vals[0].new_empty((padded - k) // _ROW, _ROW),
                )
            )
        cat = emit(
            torch.ops.aten.cat.default,
            (flats, 0),
            vals[0].new_empty(padded // _ROW, _ROW),
        )
        gathered_shape = (group_size * (padded // _ROW), _ROW)
        gathered_val = vals[0].new_empty(gathered_shape)
        ag = emit(_ALL_GATHER, (cat, group_size, group_name), gathered_val)
        out = emit(_WAIT_TENSOR, (ag,), gathered_val)
        out_2d_val = gathered_val.reshape(group_size, padded)
        out = emit(
            torch.ops.aten.reshape.default, (out, [group_size, padded]), out_2d_val
        )
        splits = widths + ([padded - k] if padded != k else [])
        parts = emit(
            torch.ops.aten.split_with_sizes.default,
            (out, splits, 1),
            list(out_2d_val.split(splits, dim=1)),
        )
        for i, (old_ag, old_wait) in enumerate(items):
            part = emit(operator.getitem, (parts, i), parts.meta["val"][i])
            if sizes[i] != widths[i]:
                part = emit(
                    torch.ops.aten.slice.Tensor,
                    (part, 1, 0, sizes[i]),
                    part.meta["val"][:, : sizes[i]],
                )
            # Split along dim 1 is strided; materialize contiguous before reshape.
            part_c = part.meta["val"].contiguous()
            part = emit(
                torch.ops.aten.clone.default,
                (part,),
                part_c,
                {"memory_format": torch.contiguous_format},
            )
            shape = old_ag.meta["val"].shape
            part = emit(
                torch.ops.aten.reshape.default,
                (part, list(shape)),
                part_c.reshape(shape),
            )
            old_wait.replace_all_uses_with(part)

    for node in early:
        anchor.append(node)
        anchor = node
    for old_ag, old_wait in items:
        graph.erase_node(old_wait)
        graph.erase_node(old_ag)
    return f"{len(items)} into {list(gathered_shape)}, {len(early)} readers moved"


def _tile_rows(element_size: int) -> int:
    """Rows of 1024 in one TPU tile: [8, 1024] f32, [16, 1024] bf16."""
    return 8 * max(1, 4 // element_size)


def _packed_output_bytes(x: fx.Node, group_size: int) -> int:
    """Gathered bytes ``x`` takes in a bucket: shard padded to whole rows."""
    val = x.meta["val"]
    rows = -(-val.numel() // _ROW)
    return group_size * rows * _ROW * val.element_size()


def bucket_all_gathers(
    graph: fx.Graph, max_output_bytes: int, max_bucket_bytes: int = 0
) -> dict:
    """Bundle weight all-gathers in ``graph`` whose gathered output is at most
    ``max_output_bytes``, one bucket per (layer, group, dtype).

    With ``max_bucket_bytes`` > 0, a key's all-gathers are split, in graph
    order, into consecutive buckets of at most that many gathered bytes,
    including the final tile pad.
    """
    keys = defaultdict(list)
    for ag in graph.find_nodes(op="call_function", target=_ALL_GATHER):
        users = list(ag.users)
        if len(users) != 1 or users[0].target is not _WAIT_TENSOR:
            continue
        wait = users[0]
        x, group_size, group_name = ag.args[:3]
        if not _is_weight_shard(x):
            continue
        out_val = ag.meta["val"]
        if out_val.numel() == 0:
            continue
        if out_val.numel() * out_val.element_size() > max_output_bytes:
            continue
        layer = max(_get_layer_id(ag), _get_layer_id(x))
        key = (layer, group_size, group_name, out_val.dtype)
        keys[key].append((ag, wait))

    buckets = {}
    for key, items in keys.items():
        chunk, size = [], 0
        for ag, wait in items:
            n = _packed_output_bytes(ag.args[0], key[1])
            element_size = ag.args[0].meta["val"].element_size()
            tile = key[1] * _tile_rows(element_size) * _ROW * element_size
            padded = -(-(size + n) // tile) * tile
            if chunk and max_bucket_bytes and padded > max_bucket_bytes:
                buckets[(*key, len(buckets))] = chunk
                chunk, size = [], 0
            chunk.append((ag, wait))
            size += n
        buckets[(*key, len(buckets))] = chunk

    return {
        key: _bucket(graph, items)
        for key, items in buckets.items()
        if len(items) > 1
    }


def apply_scan_all_gather_bucketing_pass(
    gm: fx.GraphModule,
    example_inputs=None,
    *,
    max_output_bytes: int,
    max_bucket_bytes: int = 0,
) -> fx.GraphModule:
    """Run ``bucket_all_gathers`` on every (forward and backward) scan body of ``gm``."""
    bucketed = 0
    for scan in gm.graph.find_nodes(op="call_function", target=_SCAN):
        body = getattr(gm, scan.args[0].target)
        if body.graph.find_nodes(op="call_function", target=_SCAN):
            logger.warning(
                f"[bucket_all_gathers] {scan.name}: scans inside the body "
                "are not bucketed"
            )
        done = bucket_all_gathers(body.graph, max_output_bytes, max_bucket_bytes)
        skipped = {k: v for k, v in done.items() if v.startswith("skipped")}
        if skipped:
            logger.warning(f"[bucket_all_gathers] {scan.name}: {skipped}")
        if len(done) > len(skipped):
            body.graph.lint()
            body.recompile()
        bucketed += len(done) - len(skipped)
        logger.info(f"[bucket_all_gathers] {scan.name}: {done}")
    if not bucketed:
        logger.warning(
            "[bucket_all_gathers] no scan body had two weight all-gathers "
            f"of at most {max_output_bytes} bytes to bucket"
        )
    return gm
