# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bucket a layer's small FSDP parameter all-gathers into one collective.

libtpu offloads an FSDP all-gather to the SparseCore, asynchronously, only when
its per-rank shard is large enough. On the Qwen3.5-397B run (256-way dense
FSDP), shards of 64 KiB and smaller -- GDN ``in_proj_q``/``in_proj_k``
(``[8, 4096]`` of ``[2048, 4096]``), the shared expert's ``w1``/``w3``/``w2``,
the router gate, attention ``wk``/``wv`` and the GDN convolutions -- stayed
synchronous TensorCore all-gathers (``%distributed_all_gather_into_tensor``,
1-5 ms each, latency bound), while shards of 256 KiB and up (``in_proj_v``,
``wq``, the experts) ran as ``all-gather.*.call-start/done`` on the SparseCore.
The synchronous gathers took 10.5 s of a 144 s profile window.

This pass merges the qualifying gathers of each (layer, forward/backward copy,
process group, dtype) into one all-gather of a flat buffer. Each member's shard
is flattened, padded to ``_ALIGN`` elements and concatenated; after the
collective the ``[world, total]`` result is sliced per member and copied into
the member's original ``[world * d0, ...]`` layout. The merged collective is
fed only by graph inputs, so ``classify_fsdp_roles`` still sees a parameter
gather: graph split prefetches and pipelines it like any other FSDP gather.
Gradient reduce-scatters are untouched.

Enable with ``TT_BUCKET_SMALL_PARAM_GATHERS_BYTES=<max per-rank shard bytes>``
(e.g. ``131072``). ``TT_BUCKET_SMALL_PARAM_GATHERS_CAP_BYTES`` (default 8 MiB)
caps a bucket's per-rank bytes.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch._guards import detect_fake_mode
from torch._inductor.fx_passes.bucketing import (
  is_all_gather_into_tensor,
  is_wait_tensor,
)

from torchtitan.tools.logging import logger

ENV_MAX_SHARD_BYTES = "TT_BUCKET_SMALL_PARAM_GATHERS_BYTES"
ENV_CAP_BYTES = "TT_BUCKET_SMALL_PARAM_GATHERS_CAP_BYTES"
_DEFAULT_CAP_BYTES = 8 << 20
# Members are padded to a multiple of this many elements, so the flat buffer
# reshapes to a lane-dense ``[rows, _ALIGN]`` array.
_ALIGN = 1024
# Same key as ``graph_trainer.common_utils._MODULE_FQN``; read directly so the
# pass has no heavy imports.
_MODULE_FQN = "module_fqn"

_aten = torch.ops.aten


def env_max_shard_bytes() -> int:
  return int(os.environ.get(ENV_MAX_SHARD_BYTES, "0") or 0)


def env_cap_bytes() -> int:
  return int(os.environ.get(ENV_CAP_BYTES, str(_DEFAULT_CAP_BYTES)) or 0)


def _layer_id(node: torch.fx.Node) -> int:
  parts = node.meta.get("custom", {}).get(_MODULE_FQN, "").split(".")
  if len(parts) >= 2 and parts[0] == "layers":
    try:
      return int(parts[1])
    except ValueError:
      pass
  return -1


def _arg(node: torch.fx.Node, index: int, name: str):
  if len(node.args) > index:
    return node.args[index]
  return node.kwargs[name]


def _pre_chain(node: torch.fx.Node) -> list[torch.fx.Node] | None:
  """Single-input, single-user nodes between a graph input and ``node``.

  Returns them in execution order, or ``None`` if ``node`` does not come from
  a graph input only through such nodes (then it may depend on compute and
  cannot move ahead of other gathers).
  """
  chain = []
  while node.op == "call_function":
    if len(node.all_input_nodes) != 1 or len(node.users) != 1:
      return None
    chain.append(node)
    node = node.all_input_nodes[0]
  if node.op not in ("placeholder", "get_attr"):
    return None
  return chain[::-1]


@dataclass
class _Member:
  launch: torch.fx.Node
  wait: torch.fx.Node
  shard: torch.fx.Node
  chain: list[torch.fx.Node]
  numel: int
  padded: int


def _candidate(
  node: torch.fx.Node, max_shard_bytes: int
) -> tuple[tuple, _Member] | None:
  if not is_all_gather_into_tensor(node) or len(node.users) != 1:
    return None
  wait = next(iter(node.users))
  if not is_wait_tensor(wait):
    return None
  shard = _arg(node, 0, "input")
  if not isinstance(shard, torch.fx.Node):
    return None
  val = shard.meta.get("val")
  out_val = wait.meta.get("val")
  if (
    not isinstance(val, torch.Tensor)
    or not isinstance(out_val, torch.Tensor)
    or not val.is_floating_point()
    or val.numel() == 0
    or val.dim() == 0
    or not val.is_contiguous()
    or val.numel() * val.element_size() > max_shard_bytes
  ):
    return None
  chain = _pre_chain(shard)
  if chain is None:
    return None
  group_size = int(_arg(node, 1, "group_size"))
  group_name = _arg(node, 2, "group_name")
  key = (
    group_name,
    group_size,
    val.dtype,
    _layer_id(node),
    bool(node.meta.get("autograd_backward", False)),
  )
  numel = val.numel()
  return key, _Member(
    launch=node,
    wait=wait,
    shard=shard,
    chain=chain,
    numel=numel,
    padded=math.ceil(numel / _ALIGN) * _ALIGN,
  )


def _set_val(node: torch.fx.Node, fake_mode) -> None:
  if fake_mode is None:
    return

  def to_val(arg):
    if isinstance(arg, torch.fx.Node):
      return arg.meta["val"]
    if isinstance(arg, (list, tuple)):
      return type(arg)(to_val(a) for a in arg)
    return arg

  with fake_mode:
    node.meta["val"] = node.target(*to_val(node.args), **to_val(node.kwargs))


def _rewrite_bucket(
  gm: torch.fx.GraphModule,
  members: list[_Member],
  order: dict[torch.fx.Node, int],
  index: int,
) -> None:
  graph = gm.graph
  first = min((m.launch for m in members), key=order.__getitem__)
  launch0, wait0 = members[0].launch, members[0].wait
  group_size = int(_arg(launch0, 1, "group_size"))
  group_name = _arg(launch0, 2, "group_name")
  fake_mode = detect_fake_mode([m.shard.meta["val"] for m in members])
  suffix = "_recomputed" if launch0.name.endswith("_recomputed") else ""

  # Every member's input chain reads only graph inputs and feeds only its
  # gather, so it can run before the earliest gather of the bucket.
  for m in members:
    for node in m.chain:
      first.prepend(node)

  def make(target, args, meta_src, name, kwargs=None):
    node = graph.call_function(target, tuple(args), kwargs or {})
    node.meta = dict(meta_src.meta)
    node.meta.pop("val", None)
    node.meta.pop("tensor_meta", None)
    node.name = graph._graph_namespace.create_name(name + suffix, None)
    _set_val(node, fake_mode)
    return node

  total = sum(m.padded for m in members)
  with graph.inserting_before(first):
    flats = []
    for m in members:
      flat = make(_aten.view.default, (m.shard, [-1]), m.launch, "bucket_flat")
      if m.padded != m.numel:
        flat = make(
          _aten.constant_pad_nd.default,
          (flat, [0, m.padded - m.numel], 0.0),
          m.launch,
          "bucket_pad",
        )
      flats.append(flat)
    cat = make(_aten.cat.default, (flats, 0), launch0, "bucket_cat")
    buf = make(
      _aten.view.default,
      (cat, [total // _ALIGN, _ALIGN]),
      launch0,
      "bucket_buf",
    )
    ag = make(
      launch0.target,
      (buf, group_size, group_name),
      launch0,
      f"bucket_ag_{index}",
    )
    wait = make(wait0.target, (ag,), wait0, f"bucket_wait_{index}")
    gathered = make(
      _aten.view.default, (wait, [group_size, total]), wait0, "bucket_gathered"
    )
    offset = 0
    for m in members:
      piece = make(
        _aten.slice.Tensor,
        (gathered, 1, offset, offset + m.numel),
        m.wait,
        "bucket_slice",
      )
      piece = make(
        _aten.clone.default,
        (piece,),
        m.wait,
        "bucket_copy",
        kwargs={"memory_format": torch.contiguous_format},
      )
      piece = make(
        _aten.view.default,
        (piece, list(m.wait.meta["val"].shape)),
        m.wait,
        "bucket_unshard",
      )
      offset += m.padded
      m.wait.replace_all_uses_with(piece)
  for m in members:
    graph.erase_node(m.wait)
    graph.erase_node(m.launch)


def bucket_small_param_gathers(
  gm: torch.fx.GraphModule,
  *,
  max_shard_bytes: int,
  bucket_cap_bytes: int = _DEFAULT_CAP_BYTES,
) -> torch.fx.GraphModule:
  """Merge each layer's small FSDP all-gathers; see the module docstring."""
  if max_shard_bytes <= 0:
    return gm
  order = {node: i for i, node in enumerate(gm.graph.nodes)}
  groups: dict[tuple, list[_Member]] = defaultdict(list)
  for node in gm.graph.nodes:
    found = _candidate(node, max_shard_bytes)
    if found is not None:
      groups[found[0]].append(found[1])

  buckets: list[list[_Member]] = []
  for members in groups.values():
    current: list[_Member] = []
    current_bytes = 0
    itemsize = members[0].shard.meta["val"].element_size()
    for m in members:
      nbytes = m.padded * itemsize
      if (
        current
        and bucket_cap_bytes > 0
        and current_bytes + nbytes > bucket_cap_bytes
      ):
        buckets.append(current)
        current, current_bytes = [], 0
      current.append(m)
      current_bytes += nbytes
    buckets.append(current)
  buckets = [b for b in buckets if len(b) >= 2]

  merged = 0
  for i, bucket in enumerate(buckets):
    _rewrite_bucket(gm, bucket, order, i)
    merged += len(bucket)
  if buckets:
    gm.graph.lint()
    gm.recompile()
  logger.info(
    "Bucketed %d small FSDP all-gathers (shard <= %d B) into %d collectives",
    merged,
    max_shard_bytes,
    len(buckets),
  )
  return gm


def bucket_small_param_gathers_pass(
  gm: torch.fx.GraphModule, example_inputs=None
) -> torch.fx.GraphModule:
  """Graph-pass entry point, configured from the environment."""
  del example_inputs
  return bucket_small_param_gathers(
    gm,
    max_shard_bytes=env_max_shard_bytes(),
    bucket_cap_bytes=env_cap_bytes(),
  )


__all__ = [
  "ENV_CAP_BYTES",
  "ENV_MAX_SHARD_BYTES",
  "bucket_small_param_gathers",
  "bucket_small_param_gathers_pass",
]
