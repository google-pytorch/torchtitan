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

Layer scan (``--compile.use-scan-layers``): a backward scan body reduces each
layer's gradients itself, once per iteration. For a small reduction there
whose result the body only returns as a stacked (``ys``) output, through
single-input views and casts, the body returns the unreduced input instead,
so the scan stacks the unreduced gradients of all its layers (``[n_layers,
...]``, a few KiB per layer). The bucket then reduces that stack with the
other small gradients after the backward scan, takes this rank's chunk of
each layer for a reduce-scatter, and replays the body's ops after the wait on
the stack (one more leading dim). Reductions the body returns as a carry, or
reads itself, stay in the body.

Gradients are recognized by GraphTrainer's ``parameter_gradient_fqns`` tag on
the single-input chain after the reduction (after the scan output for scan
bodies); whatever reads the tagged gradient (graph outputs, or the in-graph
optimizer) runs after the bucket.

The ops after the collective are views and clones, so
``collect_collective_chains`` keeps them with the new collective and
``classify_fsdp_roles`` still sees a gradient reduction. The new nodes carry no
layer ``module_fqn``: GraphSplitter places the bucket with its latest input,
the last backward executable that produces a small gradient.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import operator
from collections import defaultdict

import torch
import torch.distributed as dist
from torch import fx
from torch._guards import detect_fake_mode
from torch.utils._pytree import tree_leaves

from torchtitan.experiments.graph_trainer.common_utils import (
    _is_backward_node,
    PARAMETER_GRADIENT_FQNS_META,
)

logger = logging.getLogger(__name__)

_ALL_REDUCE = torch.ops._c10d_functional.all_reduce.default
_REDUCE_SCATTER = torch.ops._c10d_functional.reduce_scatter_tensor.default
_WAIT_TENSOR = torch.ops._c10d_functional.wait_tensor.default
_SCAN = torch.ops.higher_order.scan
# TorchTPU mis-lowers a view that starts mid-row of a [rows, 1024] result, so
# each gradient starts on a new row (see ``bucket_reduce_scatters``).
_ROW = 1024

_aten = torch.ops.aten
# Single-input ops a scan body may apply to a reduced gradient before
# returning it; ``_stacked_call`` replays each on the [n_layers, ...] stack.
_RESHAPE_OPS = frozenset({
    _aten.view.default,
    _aten.reshape.default,
    _aten._unsafe_view.default,
    _aten.view_copy.default,
})
_SAME_ARGS_OPS = frozenset({
    _aten.clone.default,
    _aten._to_copy.default,
    _aten.alias.default,
    _aten.alias_copy.default,
    _aten.detach.default,
    _aten.mul.Tensor,
    _aten.mul.Scalar,
    _aten.div.Tensor,
    _aten.div.Scalar,
    _aten.neg.default,
    torch.ops.prims.convert_element_type.default,
})
_PERMUTE_OPS = frozenset({_aten.permute.default, _aten.permute_copy.default})
_TRANSPOSE_OPS = frozenset({_aten.transpose.int, _aten.transpose_copy.int})
_T_OPS = frozenset({_aten.t.default, _aten.t_copy.default})
_UNSQUEEZE_OPS = frozenset(
    {_aten.unsqueeze.default, _aten.unsqueeze_copy.default}
)
_SQUEEZE_DIM_OPS = frozenset({_aten.squeeze.dim, _aten.squeeze_copy.dim})
_SELECT_OPS = frozenset({_aten.select.int, _aten.select_copy.int})
_SLICE_OPS = frozenset({_aten.slice.Tensor, _aten.slice_copy.Tensor})


def _closure(nodes, step) -> set[fx.Node]:
  """``nodes`` and every node reachable from them through ``step``."""
  seen, stack = set(), list(nodes)
  while stack:
    node = stack.pop()
    if node not in seen:
      seen.add(node)
      stack.extend(step(node))
  return seen


def _gradient_fqns(start: fx.Node) -> tuple[str, ...] | None:
  """Parameter FQNs if ``start`` is a tagged parameter gradient.

  Follows ``start``'s single-input chain (each node the only user of the
  previous one and reading nothing else) until a node tagged with
  ``parameter_gradient_fqns``. Past the tag anything may read it (graph
  outputs, an in-graph optimizer); before it, a second reader (an
  activation) or a second input (e.g. a tied-weight sum) disqualifies it.
  """
  node = start
  while True:
    fqns = node.meta.get("custom", {}).get(PARAMETER_GRADIENT_FQNS_META, ())
    if fqns:
      return tuple(sorted(set(fqns)))
    users = list(node.users)
    if len(users) != 1:
      return None
    (node,) = users
    if node.op != "call_function" or len(node.all_input_nodes) != 1:
      return None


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


@dataclasses.dataclass(eq=False, frozen=True)
class _ChainOp:
  """A body op between a reduction's wait and the output, minus its input.

  Kept apart from the node, which the body rewrite erases before the bucket
  replays the op.
  """

  target: object
  args: tuple  # Everything after the input.
  kwargs: dict
  ndim: int  # Rank of the per-layer input.

  @classmethod
  def of(cls, node: fx.Node) -> "_ChainOp":
    return cls(
        node.target,
        tuple(node.args[1:]),
        dict(node.kwargs),
        node.all_input_nodes[0].meta["val"].ndim,
    )


def _stacked_call(op: _ChainOp, x, layers: int):
  """``op`` on a ``[layers, ...]`` stack of its input.

  Returns ``(target, args, kwargs)`` with ``x`` as the input, or ``None`` if
  the op has no stacked form here.
  """
  target, args, kwargs, nd = op.target, op.args, dict(op.kwargs), op.ndim
  if any(isinstance(a, fx.Node) for a in tree_leaves((args, kwargs))):
    return None
  if target in _RESHAPE_OPS:
    return target, (x, [layers, *args[0]]), kwargs
  if target in _SAME_ARGS_OPS:
    return target, (x, *args), kwargs
  if target in _UNSQUEEZE_OPS:
    return target, (x, args[0] % (nd + 1) + 1), kwargs
  if target in _T_OPS:
    if nd == 2:
      return _aten.transpose.int, (x, 1, 2), {}
    return _aten.alias.default, (x,), {}
  if nd == 0:
    return None
  if target in _PERMUTE_OPS:
    return target, (x, [0, *(d % nd + 1 for d in args[0])]), kwargs
  if target in _TRANSPOSE_OPS:
    return target, (x, args[0] % nd + 1, args[1] % nd + 1), kwargs
  if target in _SQUEEZE_DIM_OPS:
    return target, (x, args[0] % nd + 1), kwargs
  if target in _SELECT_OPS:
    return target, (x, args[0] % nd + 1, args[1]), kwargs
  if target in _SLICE_OPS:
    dim = args[0] if args else kwargs.pop("dim", 0)
    return target, (x, dim % nd + 1, *args[1:]), kwargs
  return None


@dataclasses.dataclass(eq=False)
class _Reduction:
  """One small gradient reduction to fold into a bucket.

  Without scan, ``collective`` and ``wait`` are in the joint graph and the
  bucket reads ``collective``'s input. In a backward scan body, the body is
  made to return ``collective``'s input at output ``index`` instead of the
  result, and the bucket reads ``getitem``, the scan's ``[layers, ...]``
  stack of it, then replays ``chain`` (the body's ops between the wait and
  the output) on the stack.
  """

  collective: fx.Node
  wait: fx.Node
  fqns: tuple[str, ...]
  scan: fx.Node | None = None
  body: fx.GraphModule | None = None
  index: int = -1
  getitem: fx.Node | None = None
  chain: tuple[fx.Node, ...] = ()
  ops: tuple[_ChainOp, ...] = ()
  layers: int = 0

  @property
  def input(self) -> fx.Node:
    return self.collective.args[0] if self.scan is None else self.getitem

  @property
  def result(self) -> fx.Node:
    """The joint-graph node whose readers must run after the bucket."""
    return self.wait if self.scan is None else self.getitem

  def rewrite_body(self) -> None:
    """Return the unreduced input from the body; restack the scan output."""
    graph = self.body.graph
    (out,) = graph.find_nodes(op="output")
    x = self.collective.args[0]
    outs = list(out.args[0])
    outs[self.index] = x
    out.args = (type(out.args[0])(outs),)
    if isinstance(out.meta.get("val"), (list, tuple)):
      out_vals = list(out.meta["val"])
      out_vals[self.index] = x.meta["val"]
      out.meta["val"] = type(out.meta["val"])(out_vals)
    for node in (*reversed(self.chain), self.wait, self.collective):
      graph.erase_node(node)
    x_val = x.meta["val"]
    vals = self.scan.meta["val"]
    stacked = vals[self.index].new_empty(
        (self.layers, *x_val.shape), dtype=x_val.dtype
    )
    new_vals = list(vals)
    new_vals[self.index] = stacked
    self.scan.meta["val"] = type(vals)(new_vals)
    self.getitem.meta["val"] = stacked
    for node in (self.scan, self.getitem):
      node.meta.pop("tensor_meta", None)


def _bucket(
    graph: fx.Graph,
    reduce_op: str,
    group_name: str,
    items: list[_Reduction],
) -> str:
  """Replace ``items`` with one all-reduce in ``graph``."""
  pos = {n: i for i, n in enumerate(graph.nodes)}
  inputs = [it.input for it in items]
  anchor = max(inputs, key=pos.__getitem__)
  # Readers of the old results placed before the last input move below the
  # bucket; an input that needs one of them cannot be deferred.
  results = {it.result for it in items}
  readers = _closure(results, lambda n: n.users) - results
  early = [n for n in graph.nodes if n in readers and pos[n] < pos[anchor]]
  waits = {it.wait for it in items if it.scan is None}
  if _closure(inputs, lambda n: n.all_input_nodes) & (waits | set(early)):
    return "skipped: an input reads another deferred reduction's result"

  meta = _bucket_meta(items[0].collective)

  def emit(target, args, val, kwargs=None):
    nonlocal anchor
    with graph.inserting_after(anchor):
      anchor = graph.call_function(target, args, kwargs)
    anchor.meta.update(meta)
    anchor.meta["val"] = val
    return anchor

  modes = [it.input.meta["val"] for it in items]
  with detect_fake_mode(modes) or contextlib.nullcontext():
    for it in items:
      if it.scan is not None:
        it.rewrite_body()
    vals = [x.meta["val"] for x in inputs]
    flats, first_readers = [], []
    for x, v in zip(inputs, vals):
      flat = v.reshape(1, -1)
      x = emit(torch.ops.aten.reshape.default, (x, [1, -1]), flat)
      first_readers.append(x)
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
    for it, v, row_count, first_reader in zip(
        items, vals, row_counts, first_readers
    ):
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
      # Leading dims: none without scan, the scan's layers for a stack.
      lead = [it.layers] if it.scan is not None else []
      if it.collective.target is _REDUCE_SCATTER:
        group_size = it.collective.args[2]
        rank = _group_rank(group_name, group_size)
        chunks_val = part.meta["val"].reshape(*lead, group_size, -1)
        part = emit(
            torch.ops.aten.reshape.default,
            (part, list(chunks_val.shape)),
            chunks_val,
        )
        part = emit(
            torch.ops.aten.select.int,
            (part, len(lead), rank),
            chunks_val.select(len(lead), rank),
        )
      shape = [*lead, *it.collective.meta["val"].shape]
      part = emit(
          torch.ops.aten.reshape.default,
          (part, shape),
          part.meta["val"].reshape(shape),
      )
      for op in it.ops:
        target, args, kwargs = _stacked_call(op, part, it.layers)
        part = emit(
            target,
            args,
            target(part.meta["val"], *args[1:], **kwargs),
            kwargs,
        )
      # Each gradient owns its storage rather than viewing the bucket.
      part = emit(
          torch.ops.aten.clone.default, (part,), part.meta["val"].clone()
      )
      if it.scan is None:
        it.wait.replace_all_uses_with(part)
      else:
        it.getitem.replace_all_uses_with(
            part, delete_user_cb=lambda user, keep=first_reader: user is not keep
        )
      offset += row_count * _ROW
  for node in early:
    anchor.append(node)
    anchor = node
  for it in items:
    if it.scan is None:
      graph.erase_node(it.wait)
      graph.erase_node(it.collective)
  n_scan = sum(it.scan is not None for it in items)
  return (
      f"{len(items)} ({n_scan} from scan bodies) into one all-reduce of "
      f"{list(result.shape)}, {len(early)} readers moved"
  )


def _small_reduction(node: fx.Node, max_input_bytes: int):
  """``(wait, key)`` if ``node`` is a small float gradient reduction."""
  if node.op != "call_function" or node.target not in (
      _ALL_REDUCE,
      _REDUCE_SCATTER,
  ):
    return None
  users = list(node.users)
  if len(users) != 1 or users[0].target is not _WAIT_TENSOR:
    return None
  x = node.args[0]
  val = x.meta.get("val") if isinstance(x, fx.Node) else None
  out_val = node.meta.get("val")
  if not isinstance(val, torch.Tensor) or not isinstance(
      out_val, torch.Tensor
  ):
    return None
  if not val.is_floating_point() or out_val.dtype != val.dtype:
    return None
  if val.numel() == 0 or val.numel() * val.element_size() > max_input_bytes:
    return None
  if node.target is _REDUCE_SCATTER:
    _, reduce_op, group_size, group_name = node.args[:4]
    # Dim-0 scatter of a dense input: this rank's chunk is a row block.
    if val.shape[0] != group_size * out_val.shape[0] or (
        val.shape[1:] != out_val.shape[1:]
    ):
      return None
  else:
    _, reduce_op, group_name = node.args[:3]
  return users[0], (reduce_op, group_name, val.dtype)


def _scan_reductions(
    gm: fx.GraphModule, scan: fx.Node, max_input_bytes: int
) -> list[tuple[tuple, _Reduction]]:
  """The small gradient reductions a backward scan body can hand out."""
  body_attr = scan.args[0]
  if not isinstance(body_attr, fx.Node) or body_attr.op != "get_attr":
    return []
  if len(body_attr.users) != 1:
    logger.warning(
        "[bucket_small_param_grads] %s: body shared with another node, "
        "left alone",
        scan.name,
    )
    return []
  body = getattr(gm, body_attr.target)
  if body.graph.find_nodes(op="call_function", target=_SCAN):
    logger.warning(
        "[bucket_small_param_grads] %s: scans inside the body are not "
        "deferred",
        scan.name,
    )
    return []
  vals = scan.meta.get("val")
  if not isinstance(vals, (list, tuple)):
    return []
  n_carry = len(scan.args[1])
  (out,) = body.graph.find_nodes(op="output")
  outs = list(out.args[0])
  getitems = {
      u.args[1]: u
      for u in scan.users
      if u.op == "call_function" and u.target is operator.getitem
  }
  found = []
  for node in body.graph.nodes:
    small = _small_reduction(node, max_input_bytes)
    if small is None:
      continue
    wait, key = small
    # The result must reach one stacked output through ops that read
    # nothing else and that ``_stacked_call`` can replay on the stack.
    chain, last = [], wait
    while True:
      users = list(last.users)
      if len(users) != 1:
        last = None
        break
      (user,) = users
      if user.op == "output":
        break
      if (
          user.op != "call_function"
          or len(user.all_input_nodes) != 1
          or _stacked_call(_ChainOp.of(user), None, 1) is None
      ):
        last = None
        break
      chain.append(user)
      last = user
    if last is None:
      continue
    indices = [i for i, o in enumerate(outs) if o is last]
    if len(indices) != 1 or indices[0] < n_carry:
      continue
    (index,) = indices
    x = node.args[0]
    # Scan outputs must not alias the body's inputs or each other.
    if (
        x.op == "placeholder"
        or any(o is x for o in outs)
        or any(it.collective.args[0] is x for _, it in found)
    ):
      continue
    getitem = getitems.get(index)
    if getitem is None:
      continue
    fqns = _gradient_fqns(getitem)
    if fqns is None:
      continue
    layers = vals[index].shape[0]
    found.append((
        key,
        _Reduction(
            collective=node,
            wait=wait,
            fqns=fqns,
            scan=scan,
            body=body,
            index=index,
            getitem=getitem,
            chain=tuple(chain),
            ops=tuple(_ChainOp.of(n) for n in chain),
            layers=layers,
        ),
    ))
  return found


def bucket_small_param_grads(
    graph: fx.Graph,
    max_input_bytes: int,
    gm: fx.GraphModule | None = None,
) -> dict[tuple, str]:
  """Defer and bucket the small gradient reductions of ``graph``'s backward.

  With ``gm`` (the module that owns ``graph``), small reductions inside its
  backward scan bodies are deferred too. Returns what happened to each
  bucket, keyed by (reduce op, group name, dtype).
  """
  if max_input_bytes <= 0:
    raise ValueError("max_input_bytes must be positive")
  groups: dict[tuple, list[_Reduction]] = defaultdict(list)
  scans = []
  for node in graph.nodes:
    if node.op != "call_function" or not _is_backward_node(node):
      continue
    if node.target is _SCAN:
      scans.append(node)
      continue
    small = _small_reduction(node, max_input_bytes)
    if small is None:
      continue
    wait, key = small
    fqns = _gradient_fqns(wait)
    if fqns is None:
      continue
    groups[key].append(_Reduction(collective=node, wait=wait, fqns=fqns))
  if gm is not None:
    for scan in scans:
      for key, item in _scan_reductions(gm, scan, max_input_bytes):
        groups[key].append(item)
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
        [fqn for it in groups[key] for fqn in it.fqns],
    )
  bodies = {
      id(it.body): it.body
      for key, items in groups.items()
      if not done[key].startswith("skipped")
      for it in items
      if it.body is not None
  }
  for body in bodies.values():
    body.graph.lint()
    body.recompile()
  return done


def apply_small_param_grad_bucketing_pass(
    gm: fx.GraphModule,
    example_inputs=None,
    *,
    max_input_bytes: int,
) -> fx.GraphModule:
  """Run ``bucket_small_param_grads`` on the joint graph ``gm``."""
  del example_inputs
  done = bucket_small_param_grads(gm.graph, max_input_bytes, gm=gm)
  if any(not what.startswith("skipped") for what in done.values()):
    gm.graph.lint()
    gm.recompile()
  return gm


__all__ = [
    "apply_small_param_grad_bucketing_pass",
    "bucket_small_param_grads",
]
