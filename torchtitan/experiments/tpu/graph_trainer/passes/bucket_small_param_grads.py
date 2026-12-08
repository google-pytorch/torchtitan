# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Defer the small parameter-gradient reductions of a backward to its end.

SimpleFSDP reduces every parameter gradient where backward produces it, so a
layer's tiny parameters (norm weights, GatedDeltaNet ``A_log`` / ``dt_bias``,
the shared-expert gate, short conv kernels) each add a collective to that
layer: an all-reduce for a parameter too small to shard, and a reduce-scatter
whose few-element shard XLA TPU lowers as all-reduce + dynamic-slice and then
merges into one tuple all-reduce per layer. That collective moves a few KiB
but waits for every rank, so under uneven MoE routing it becomes a per-layer
barrier that takes on the hot rank's wait.

This pass removes those per-layer collectives from the joint graph. Gradient
reductions whose input is at most ``max_input_bytes`` are grouped by (reduce
op, group, dtype) over the whole backward, and each group becomes one
all-reduce issued after its last input, i.e. at the end of backward:

    g_i (full, unreduced) -> view [1, n_i] -> pad to rows of 1024 -> cat
    -> one all-reduce -> per gradient: slice -> view -> clone

A replaced all-reduce takes its slice as is. A replaced reduce-scatter takes
this rank's chunk of its slice, as ``reduce_scatter_allreduce`` does: the
summed values are those of the reduce-scatter, at twice its ring traffic on a
few KiB, and only the order of the adds inside the collective can change. All
inputs are dense and unsharded, so the bucket is small (about 1 row of 1024
per gradient) and only the raw gradients cross GraphSplitter executables; a
reduce-scatter bucket would need every rank's chunk padded to a row (the
``bucket_reduce_scatters`` layout), 256 rows per gradient at 256 ranks.

The ops after the collective are views and clones, so
``collect_collective_chains`` keeps them with the new collective and
``classify_fsdp_roles`` still sees a gradient reduction. The new nodes carry no
layer ``module_fqn``: GraphSplitter places the bucket with its latest input,
the last backward executable that produces a small gradient.
"""

from __future__ import annotations

import contextlib
from collections import defaultdict

import torch
import torch.distributed as dist
from torch import fx
from torch._guards import detect_fake_mode

from torchtitan.experiments.graph_trainer.common_utils import (
    _is_backward_node,
    PARAMETER_GRADIENT_FQNS_META,
)
from torchtitan.tools.logging import logger

_ALL_REDUCE = torch.ops._c10d_functional.all_reduce.default
_REDUCE_SCATTER = torch.ops._c10d_functional.reduce_scatter_tensor.default
_WAIT_TENSOR = torch.ops._c10d_functional.wait_tensor.default
# TorchTPU mis-lowers a view that starts mid-row of a [rows, 1024] result, so
# each gradient starts on a new row (see ``bucket_reduce_scatters``).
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


def _gradient_fqns(wait: fx.Node) -> tuple[str, ...] | None:
  """Parameter FQNs if ``wait`` only feeds tagged gradient outputs.

  The result must reach only graph outputs, through ops that read nothing else
  (so not an activation or an in-graph optimizer input), and some node on the
  way must be a tagged parameter gradient.
  """
  downstream = _closure(wait.users, lambda n: n.users)
  if not all(
      n.op == "output" or len(n.all_input_nodes) == 1 for n in downstream
  ):
    return None
  fqns: list[str] = []
  for node in (wait, *downstream):
    fqns.extend(
        node.meta.get("custom", {}).get(PARAMETER_GRADIENT_FQNS_META, ())
    )
  return tuple(sorted(set(fqns))) or None


def _tile_rows(element_size: int) -> int:
  """Rows of 1024 in one TPU tile: [8, 1024] f32, [16, 1024] bf16."""
  return 8 * max(1, 4 // element_size)


def _bucket_meta(collective: fx.Node) -> dict:
  """Backward metadata for the bucket, without any one layer's FQN."""
  custom = dict(collective.meta.get("custom") or {})
  custom.pop("module_fqn", None)
  custom.pop(PARAMETER_GRADIENT_FQNS_META, None)
  meta: dict = {"autograd_backward": True}
  if custom:
    meta["custom"] = custom
  return meta


def _group_rank(group_name: str, group_size: int) -> int:
  """This process's rank in ``group_name``, checked against ``group_size``."""
  group = dist.distributed_c10d._resolve_process_group(group_name)
  if dist.get_world_size(group) != group_size:
    raise ValueError(
        f"reduce-scatter on {group_name!r} names group size {group_size}, but "
        f"the group has {dist.get_world_size(group)} ranks"
    )
  return dist.get_rank(group)


def _bucket(
    graph: fx.Graph,
    reduce_op: str,
    group_name: str,
    items: list[tuple[fx.Node, fx.Node]],
) -> str:
  """Replace ``items``' (collective, wait) pairs with one all-reduce."""
  pos = {n: i for i, n in enumerate(graph.nodes)}
  inputs = [c.args[0] for c, _ in items]
  anchor = max(inputs, key=pos.__getitem__)
  # Readers of the old results placed before the last input move below the
  # bucket; an input that needs one of them cannot be deferred.
  waits = {w for _, w in items}
  readers = _closure(waits, lambda n: n.users) - waits
  early = [n for n in graph.nodes if n in readers and pos[n] < pos[anchor]]
  if _closure(inputs, lambda n: n.all_input_nodes) & (waits | set(early)):
    return "skipped: an input reads another deferred reduction's result"

  meta = _bucket_meta(items[0][0])

  def emit(target, args, val):
    nonlocal anchor
    with graph.inserting_after(anchor):
      anchor = graph.call_function(target, args)
    anchor.meta.update(meta)
    anchor.meta["val"] = val
    return anchor

  vals = [x.meta["val"] for x in inputs]
  with detect_fake_mode(vals) or contextlib.nullcontext():
    flats = []
    for x, v in zip(inputs, vals):
      flat = v.reshape(1, -1)
      x = emit(torch.ops.aten.reshape.default, (x, [1, -1]), flat)
      pad = -flat.shape[1] % _ROW
      if pad:
        flat = flat.new_empty(1, flat.shape[1] + pad)
        x = emit(torch.ops.aten.constant_pad_nd.default, (x, [0, pad]), flat)
      flat = flat.reshape(1, -1, _ROW)
      x = emit(torch.ops.aten.reshape.default, (x, list(flat.shape)), flat)
      flats.append(x)
    row_counts = [f.meta["val"].shape[1] for f in flats]
    rows = sum(row_counts)
    # Whole TPU tiles, as in ``bucket_reduce_scatters``.
    tile = _tile_rows(vals[0].element_size())
    padded_rows = -(-rows // tile) * tile
    if padded_rows != rows:
      flats.append(
          emit(
              torch.ops.aten.new_zeros.default,
              (flats[0], [1, padded_rows - rows, _ROW]),
              vals[0].new_empty(1, padded_rows - rows, _ROW),
          )
      )
    cat = emit(
        torch.ops.aten.cat.default,
        (flats, 1),
        vals[0].new_empty(1, padded_rows, _ROW),
    )
    result = cat.meta["val"].new_empty(padded_rows, _ROW)
    cat = emit(
        torch.ops.aten.reshape.default, (cat, list(result.shape)), result
    )
    launch = emit(_ALL_REDUCE, (cat, reduce_op, group_name), result)
    out = emit(_WAIT_TENSOR, (launch,), result)
    out = emit(torch.ops.aten.reshape.default, (out, [-1]), result.reshape(-1))
    offset = 0
    # Slices and views (not split + getitem) keep the post-collective nodes
    # in the collective's chain for GraphSplitter.
    for (old, old_wait), v, row_count in zip(items, vals, row_counts):
      numel = v.numel()
      part_val = out.meta["val"][offset : offset + numel]
      part = emit(
          torch.ops.aten.slice.Tensor,
          (out, 0, offset, offset + numel),
          part_val,
      )
      # Each part starts on a row of the bucket; copy it out before any
      # view that starts mid-row.
      part = emit(torch.ops.aten.clone.default, (part,), part_val.clone())
      shape = old.meta["val"].shape
      if old.target is _REDUCE_SCATTER:
        group_size = old.args[2]
        rank = _group_rank(group_name, group_size)
        chunks_val = part.meta["val"].reshape(group_size, -1)
        part = emit(
            torch.ops.aten.reshape.default,
            (part, list(chunks_val.shape)),
            chunks_val,
        )
        part = emit(
            torch.ops.aten.select.int, (part, 0, rank), chunks_val[rank]
        )
      part = emit(
          torch.ops.aten.reshape.default,
          (part, list(shape)),
          part.meta["val"].reshape(shape),
      )
      # Each gradient owns its storage rather than viewing the bucket.
      part = emit(
          torch.ops.aten.clone.default, (part,), part.meta["val"].clone()
      )
      old_wait.replace_all_uses_with(part)
      offset += row_count * _ROW
  for node in early:
    anchor.append(node)
    anchor = node
  for old, old_wait in items:
    graph.erase_node(old_wait)
    graph.erase_node(old)
  return (
      f"{len(items)} into one all-reduce of {list(result.shape)}, "
      f"{len(early)} readers moved"
  )


def bucket_small_param_grads(
    graph: fx.Graph, max_input_bytes: int
) -> dict[tuple, str]:
  """Defer and bucket the small gradient reductions of ``graph``'s backward.

  Returns what happened to each bucket, keyed by (reduce op, group name,
  dtype).
  """
  if max_input_bytes <= 0:
    raise ValueError("max_input_bytes must be positive")
  groups: dict[tuple, list[tuple[fx.Node, fx.Node]]] = defaultdict(list)
  fqns_by_key: dict[tuple, list[str]] = defaultdict(list)
  for node in graph.nodes:
    if node.op != "call_function" or node.target not in (
        _ALL_REDUCE,
        _REDUCE_SCATTER,
    ):
      continue
    if not _is_backward_node(node):
      continue
    users = list(node.users)
    if len(users) != 1 or users[0].target is not _WAIT_TENSOR:
      continue
    wait = users[0]
    fqns = _gradient_fqns(wait)
    if fqns is None:
      continue
    x = node.args[0]
    val = x.meta.get("val") if isinstance(x, fx.Node) else None
    out_val = node.meta.get("val")
    if not isinstance(val, torch.Tensor) or not isinstance(
        out_val, torch.Tensor
    ):
      continue
    if not val.is_floating_point() or out_val.dtype != val.dtype:
      continue
    if val.numel() == 0 or val.numel() * val.element_size() > max_input_bytes:
      continue
    if node.target is _REDUCE_SCATTER:
      _, reduce_op, group_size, group_name = node.args[:4]
      # Dim-0 scatter of a dense input: this rank's chunk is a row block.
      if val.shape[0] != group_size * out_val.shape[0] or (
          val.shape[1:] != out_val.shape[1:]
      ):
        continue
    else:
      _, reduce_op, group_name = node.args[:3]
    key = (reduce_op, group_name, val.dtype)
    groups[key].append((node, wait))
    fqns_by_key[key].extend(fqns)
  done = {
      key: _bucket(graph, key[0], key[1], items)
      for key, items in groups.items()
  }
  for key, what in done.items():
    logger.info(
        "[bucket_small_param_grads] %s on %s (%s): %s; parameters %s",
        key[0],
        key[1],
        key[2],
        what,
        fqns_by_key[key],
    )
  return done


def apply_small_param_grad_bucketing_pass(
    gm: fx.GraphModule,
    example_inputs=None,
    *,
    max_input_bytes: int,
) -> fx.GraphModule:
  """Run ``bucket_small_param_grads`` on the joint graph ``gm``."""
  del example_inputs
  done = bucket_small_param_grads(gm.graph, max_input_bytes)
  if any(not what.startswith("skipped") for what in done.values()):
    gm.graph.lint()
    gm.recompile()
  return gm


__all__ = [
    "apply_small_param_grad_bucketing_pass",
    "bucket_small_param_grads",
]
