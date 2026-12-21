# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bundle each scan layer's small gradient reduce-scatters into one.

FSDP reduce-scatters each parameter's gradient on its own, so a scan backward
body issues one collective per parameter per layer. For the small ones (norms,
routers, small projections) the cost is per-collective latency, not bytes.

This pass replaces the small reduce-scatters of one layer on one group with
one:

    g_i [group * n_i, ...] -> view [group, k_i] -> cat [group, K] -> pad
    -> one reduce-scatter -> unpad -> split -> view back to each shard

Row r of the concatenation is every input's rank-r chunk, so rank r gets the
same sums as before; only the order of the adds inside the one collective can
change.

It takes any scan body graph. Layers come from ``module_fqn`` meta, so a body
that runs several layers gets one bucket per layer and a body without that meta
gets one bucket. Each bucket is issued right after its last input.

With ``dense_max_chunk_elems`` > 0, gradients whose per-rank chunk has at most
that many elements (norms, biases, small per-head parameters) go into a separate
dense bucket instead. In the reduce-scatter layout each rank's chunk takes a
whole 1024-element row, so a 4096-element norm on 256 ranks (16 elements per
rank) is padded 64x, and the concat of many one-row pieces is a slow copy. The
dense bucket packs each full gradient into whole rows once and all-reduces it:

    g_i [n_i] -> pad to rows of 1024 -> cat -> pad to whole tiles
    -> one all-reduce -> per gradient: slice -> [group, k_i] -> this rank's row

Same sums; all-reduce sends about twice the bytes of a reduce-scatter and
materializes the full gradient per rank (bounded by ``max_input_bytes`` per
gradient and ``max_bucket_bytes`` per bucket), which is negligible for tiny
per-rank chunks compared to a heavily padded reduce-scatter bucket.
"""

from __future__ import annotations

import contextlib
import logging
import operator
from collections import defaultdict

import torch
import torch.distributed as dist
from torch._guards import detect_fake_mode
from torch import fx

from torchtitan.experiments.graph_trainer.common_utils import (
    _get_layer_id,
    _is_backward_node,
)

logger = logging.getLogger(__name__)


_REDUCE_SCATTER = torch.ops._c10d_functional.reduce_scatter_tensor.default
_ALL_REDUCE = torch.ops._c10d_functional.all_reduce.default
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


def _is_gradient(wait: fx.Node) -> bool:
    """Whether the result only reaches the body's outputs, through ops that
    read nothing else: a gradient, not an activation (e.g. an EP combine)."""
    return all(
        n.op == "output" or len(n.all_input_nodes) == 1
        for n in _closure(wait.users, lambda n: n.users)
    )


def _bucket(graph: fx.Graph, items: list[tuple[fx.Node, fx.Node]]) -> str:
    """Replace ``items``' (reduce-scatter, wait) pairs with one of each."""
    _, reduce_op, group_size, group_name = items[0][0].args[:4]
    pos = {n: i for i, n in enumerate(graph.nodes)}
    inputs = [rs.args[0] for rs, _ in items]
    anchor = max(inputs, key=pos.__getitem__)
    # Readers of the old results placed before the last input move below the
    # bucket, unless that input needs them.
    waits = {w for _, w in items}
    readers = _closure(waits, lambda n: n.users) - waits
    early = [n for n in graph.nodes if n in readers and pos[n] < pos[anchor]]
    if _closure(inputs, lambda n: n.all_input_nodes) & (waits | set(early)):
        return "skipped: an input reads another reduce-scatter's result"

    # The custom meta carries the layer and the scan annotations.
    custom = items[0][0].meta.get("custom")

    def emit(target, args, val):
        nonlocal anchor
        with graph.inserting_after(anchor):
            anchor = graph.call_function(target, args)
        anchor.meta["val"] = val
        if custom:
            anchor.meta["custom"] = dict(custom)
        return anchor

    vals = [x.meta["val"] for x in inputs]
    with detect_fake_mode(vals) or contextlib.nullcontext():
        # Each rank's chunk of each input starts a new row of 1024: TorchTPU
        # mis-lowers a view of the result that starts mid-row.
        flats, sizes = [], []
        for x, v in zip(inputs, vals):
            flat = v.reshape(group_size, -1)
            x = emit(torch.ops.aten.reshape.default, (x, [group_size, -1]), flat)
            sizes.append(flat.shape[1])
            pad = -flat.shape[1] % _ROW
            if pad:
                flat = flat.new_empty(group_size, flat.shape[1] + pad)
                x = emit(torch.ops.aten.constant_pad_nd.default, (x, [0, pad]), flat)
            # [group, rows_i, 1024], so the concat below is along rows and
            # the bucket never changes layout (a reshape of the whole
            # [group, K] bucket made XLA copy it, +668 ms/step at 397B).
            flat = flat.reshape(group_size, -1, _ROW)
            x = emit(torch.ops.aten.reshape.default, (x, list(flat.shape)), flat)
            flats.append(x)
        widths = [f.meta["val"].shape[1] * _ROW for f in flats]
        k = sum(widths)
        # The whole shard must be [8, 1024] f32 / [16, 1024] bf16 blocks:
        # XLA TPU lowers a reduce-scatter whose shard is not whole tiles as
        # all-reduce + dynamic-slice (twice the bytes) and merges those
        # all-reduces across layers.
        rows = _tile_rows(vals[0].element_size())
        padded = -(-k // (rows * _ROW)) * rows * _ROW
        if padded != k:
            flats.append(
                emit(
                    torch.ops.aten.new_zeros.default,
                    (flats[0], [group_size, (padded - k) // _ROW, _ROW]),
                    vals[0].new_empty(group_size, (padded - k) // _ROW, _ROW),
                )
            )
        cat = emit(
            torch.ops.aten.cat.default,
            (flats, 1),
            vals[0].new_empty(group_size, padded // _ROW, _ROW),
        )
        flat = cat.meta["val"].new_empty(group_size * padded // _ROW, _ROW)
        cat = emit(torch.ops.aten.reshape.default, (cat, list(flat.shape)), flat)
        shard = flat.new_empty(padded // _ROW, _ROW)
        rs = emit(_REDUCE_SCATTER, (cat, reduce_op, group_size, group_name), shard)
        out = emit(_WAIT_TENSOR, (rs,), shard)
        out = emit(torch.ops.aten.reshape.default, (out, [-1]), shard.reshape(-1))
        # No empty part: TorchTPU also aborts on an empty slice.
        splits = widths + ([padded - k] if padded != k else [])
        parts = emit(
            torch.ops.aten.split_with_sizes.default,
            (out, splits),
            list(shard.reshape(-1).split(splits)),
        )
        for i, (old_rs, old_wait) in enumerate(items):
            part = emit(operator.getitem, (parts, i), parts.meta["val"][i])
            if sizes[i] != widths[i]:
                part = emit(
                    torch.ops.aten.slice.Tensor,
                    (part, 0, 0, sizes[i]),
                    part.meta["val"][: sizes[i]],
                )
            shape = old_rs.meta["val"].shape
            part = emit(
                torch.ops.aten.reshape.default,
                (part, list(shape)),
                part.meta["val"].reshape(shape),
            )
            # The parts are views of one buffer; scan outputs must not alias.
            part = emit(torch.ops.aten.clone.default, (part,), part.meta["val"].clone())
            old_wait.replace_all_uses_with(part)
    for node in early:
        anchor.append(node)
        anchor = node
    for old_rs, old_wait in items:
        graph.erase_node(old_wait)
        graph.erase_node(old_rs)
    return f"{len(items)} into {list(flat.shape)}, {len(early)} readers moved"


def _bucket_dense(graph: fx.Graph, items: list[tuple[fx.Node, fx.Node]]) -> str:
    """Replace ``items``' (reduce-scatter, wait) pairs with one all-reduce of
    their packed full gradients, each rank then copying out its own chunk."""
    _, reduce_op, group_size, group_name = items[0][0].args[:4]
    pos = {n: i for i, n in enumerate(graph.nodes)}
    inputs = [rs.args[0] for rs, _ in items]
    anchor = max(inputs, key=pos.__getitem__)
    waits = {w for _, w in items}
    readers = _closure(waits, lambda n: n.users) - waits
    early = [n for n in graph.nodes if n in readers and pos[n] < pos[anchor]]
    if _closure(inputs, lambda n: n.all_input_nodes) & (waits | set(early)):
        return "skipped: an input reads another reduce-scatter's result"
    group_rank = dist.get_rank(
        dist.distributed_c10d._resolve_process_group(group_name)
    )
    custom = items[0][0].meta.get("custom")

    def emit(target, args, val):
        nonlocal anchor
        with graph.inserting_after(anchor):
            anchor = graph.call_function(target, args)
        anchor.meta["val"] = val
        if custom:
            anchor.meta["custom"] = dict(custom)
        return anchor

    vals = [x.meta["val"] for x in inputs]
    with detect_fake_mode(vals) or contextlib.nullcontext():
        # Each gradient starts on a new row of 1024 (TorchTPU mis-lowers a view
        # of the result that starts mid-row).
        rows_list, flats = [], []
        for x, v in zip(inputs, vals):
            n = v.numel()
            flat = v.reshape(-1)
            x = emit(torch.ops.aten.reshape.default, (x, [-1]), flat)
            pad = -n % _ROW
            if pad:
                flat = flat.new_empty(n + pad)
                x = emit(torch.ops.aten.constant_pad_nd.default, (x, [0, pad]), flat)
            rows = flat.numel() // _ROW
            flat = flat.reshape(rows, _ROW)
            x = emit(torch.ops.aten.reshape.default, (x, [rows, _ROW]), flat)
            rows_list.append(rows)
            flats.append(x)
        total = sum(rows_list)
        tile = _tile_rows(vals[0].element_size())
        padded = -(-total // tile) * tile
        if padded != total:
            flats.append(
                emit(
                    torch.ops.aten.new_zeros.default,
                    (flats[0], [padded - total, _ROW]),
                    vals[0].new_empty(padded - total, _ROW),
                )
            )
        bucket = vals[0].new_empty(padded, _ROW)
        cat = emit(torch.ops.aten.cat.default, (flats, 0), bucket)
        ar = emit(_ALL_REDUCE, (cat, reduce_op, group_name), bucket)
        out = emit(_WAIT_TENSOR, (ar,), bucket)
        start = 0
        for (old_rs, old_wait), x, rows in zip(items, vals, rows_list):
            n = x.numel()
            chunk = n // group_size
            shard_val = old_rs.meta["val"]
            # Copy (not view) this rank's chunk out of the summed bucket: rows
            # [start, start + rows), then elements [r * chunk, (r + 1) * chunk).
            part = emit(
                torch.ops.aten.slice.Tensor,
                (out, 0, start, start + rows),
                bucket[start : start + rows],
            )
            part = emit(
                torch.ops.aten.reshape.default,
                (part, [-1]),
                part.meta["val"].reshape(-1),
            )
            part = emit(
                torch.ops.aten.slice_copy.Tensor,
                (part, 0, group_rank * chunk, (group_rank + 1) * chunk),
                part.meta["val"][:chunk].clone(),
            )
            part = emit(
                torch.ops.aten.reshape.default,
                (part, list(shard_val.shape)),
                part.meta["val"].reshape(shard_val.shape),
            )
            old_wait.replace_all_uses_with(part)
            start += rows
    for node in early:
        anchor.append(node)
        anchor = node
    for old_rs, old_wait in items:
        graph.erase_node(old_wait)
        graph.erase_node(old_rs)
    return f"{len(items)} into dense all-reduce [{padded}, {_ROW}], {len(early)} readers moved"


def _tile_rows(element_size: int) -> int:
    """Rows of 1024 in one TPU tile: [8, 1024] f32, [16, 1024] bf16."""
    return 8 * max(1, 4 // element_size)


def _packed_bytes(x: fx.Node, group_size: int) -> int:
    """Bytes ``x`` takes in a bucket: each rank's chunk padded to whole rows."""
    val = x.meta["val"]
    rows = -(-val.numel() // (group_size * _ROW))
    return group_size * rows * _ROW * val.element_size()


def _dense_packed_bytes(x: fx.Node) -> int:
    """Bytes ``x`` takes in a dense bucket: full gradient padded to whole rows."""
    val = x.meta["val"]
    rows = -(-val.numel() // _ROW)
    return rows * _ROW * val.element_size()


def bucket_reduce_scatters(
    graph: fx.Graph,
    max_input_bytes: int,
    max_bucket_bytes: int = 0,
    dense_max_chunk_elems: int = 0,
) -> dict:
    """Bundle the gradient reduce-scatters in ``graph`` whose input is at most
    ``max_input_bytes``, one bucket per (layer, op, group, dtype).

    With ``max_bucket_bytes`` > 0, a key's reduce-scatters (and dense
    all-reduce buckets) are split, in graph order, into consecutive buckets of
    at most that many bytes, including the last tile pad. With
    ``dense_max_chunk_elems`` > 0, gradients whose per-rank chunk has at most
    that many elements go to dense all-reduce buckets per (layer, op, group,
    dtype) instead (bounded by ``max_input_bytes`` and ``max_bucket_bytes``).
    Returns what happened to each bucket of two or more.
    """
    keys = defaultdict(list)
    dense_keys = defaultdict(list)
    for rs in graph.find_nodes(op="call_function", target=_REDUCE_SCATTER):
        users = list(rs.users)
        if len(users) != 1 or users[0].target is not _WAIT_TENSOR:
            continue
        wait = users[0]
        if not _is_gradient(wait):
            continue
        x, reduce_op, group_size, group_name = rs.args[:4]
        val = x.meta["val"]
        if val.numel() * val.element_size() > max_input_bytes:
            continue
        layer = max(_get_layer_id(rs), _get_layer_id(x))
        key = (layer, reduce_op, group_size, group_name, val.dtype)
        if (
            dense_max_chunk_elems > 0
            and val.numel() // group_size <= dense_max_chunk_elems
            and val.numel() % group_size == 0
            and reduce_op in ("sum", "avg")
        ):
            dense_keys[key].append((rs, wait))
            continue
        keys[key].append((rs, wait))
    # A dense key with one gradient has nothing to share an all-reduce with.
    for key in [k for k, v in dense_keys.items() if len(v) == 1]:
        keys[key].extend(dense_keys.pop(key))
    buckets = {}
    for key, items in keys.items():
        chunk, size = [], 0
        for rs, wait in items:
            n = _packed_bytes(rs.args[0], key[2])
            # The bucket is padded to whole tiles, so the cap applies after it.
            element_size = rs.args[0].meta["val"].element_size()
            tile = key[2] * _tile_rows(element_size) * _ROW * element_size
            padded = -(-(size + n) // tile) * tile
            if chunk and max_bucket_bytes and padded > max_bucket_bytes:
                buckets[(*key, len(buckets))] = chunk
                chunk, size = [], 0
            chunk.append((rs, wait))
            size += n
        buckets[(*key, len(buckets))] = chunk
    done = {
        key: _bucket(graph, items)
        for key, items in buckets.items()
        if len(items) > 1
    }
    dense_buckets = {}
    for key, items in dense_keys.items():
        chunk, size = [], 0
        for rs, wait in items:
            n = _dense_packed_bytes(rs.args[0])
            element_size = rs.args[0].meta["val"].element_size()
            tile = _tile_rows(element_size) * _ROW * element_size
            padded = -(-(size + n) // tile) * tile
            if chunk and max_bucket_bytes and padded > max_bucket_bytes:
                dense_buckets[(*key, "dense", len(dense_buckets))] = chunk
                chunk, size = [], 0
            chunk.append((rs, wait))
            size += n
        dense_buckets[(*key, "dense", len(dense_buckets))] = chunk
    for key, items in dense_buckets.items():
        if len(items) > 1:
            done[key] = _bucket_dense(graph, items)
    return done


def apply_scan_reduce_scatter_bucketing_pass(
    gm: fx.GraphModule,
    example_inputs=None,
    *,
    max_input_bytes: int,
    max_bucket_bytes: int = 0,
    dense_max_chunk_elems: int = 0,
) -> fx.GraphModule:
    """Run ``bucket_reduce_scatters`` on every backward scan body of ``gm``."""
    bucketed = 0
    for scan in gm.graph.find_nodes(op="call_function", target=_SCAN):
        if not _is_backward_node(scan):
            continue
        body = getattr(gm, scan.args[0].target)
        if body.graph.find_nodes(op="call_function", target=_SCAN):
            logger.warning(
                f"[bucket_reduce_scatters] {scan.name}: scans inside the body "
                "are not bucketed"
            )
        done = bucket_reduce_scatters(
            body.graph, max_input_bytes, max_bucket_bytes, dense_max_chunk_elems
        )
        skipped = {k: v for k, v in done.items() if v.startswith("skipped")}
        if skipped:
            logger.warning(f"[bucket_reduce_scatters] {scan.name}: {skipped}")
        if len(done) > len(skipped):
            body.graph.lint()
            body.recompile()
        bucketed += len(done) - len(skipped)
        logger.info(f"[bucket_reduce_scatters] {scan.name}: {done}")
    if not bucketed:
        logger.warning(
            "[bucket_reduce_scatters] no backward scan body had two gradient "
            f"reduce-scatters of at most {max_input_bytes} bytes to bucket"
        )
    return gm
