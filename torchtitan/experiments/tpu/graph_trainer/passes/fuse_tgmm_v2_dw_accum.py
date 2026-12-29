"""Fold cross-microbatch / cross-chunk `dW13` adds into `tgmm_v2(..., partial_sum=...)`.

Under 2-microbatch MoE pipelining (or multi-chunk EP), each MoE layer calls
`gmm_v2_swiglu[_scaled]_bwd` once per microbatch/chunk on the same expert
weights, and PyTorch autograd sums the resulting `dw13` tensors with an XLA
`aten.add.Tensor`. For 397B (`bf16[32, 4096, 2048]` = 512 MiB per layer, 60
layers), those adds cost ~31.8 ms/step and hold both `dw13` buffers live at
once.

This FX pass walks the top-level graph and every `higher_order.scan` body
subgraph. When an `aten.add.Tensor` sums the `dw13` output (`getitem(..., 1)`)
of an earlier `gmm_v2_swiglu[_scaled]_bwd[_accum]` call and a later
`gmm_v2_swiglu[_scaled]_bwd` call — and neither `dw13` tensor has any other
user — it rewrites the later call to the `*_accum` op passing the earlier
`dw13` as `partial_sum`, eliminating the `aten.add` and chaining cleanly across
2 or more microbatches/chunks.
"""

from __future__ import annotations

import logging
import operator

import torch
import torch.fx as fx

logger = logging.getLogger(__name__)

_DW13_OUTPUT_INDEX = 1

_BASE_TO_ACCUM_OP_NAME = {
    "tt_experts::gmm_v2_swiglu_scaled_bwd": (
        "gmm_v2_swiglu_scaled_bwd_accum"
    ),
    "tt_experts::gmm_v2_swiglu_bwd": "gmm_v2_swiglu_bwd_accum",
}

_ALL_BWD_OP_NAMES = frozenset({
    *_BASE_TO_ACCUM_OP_NAME.keys(),
    "tt_experts::gmm_v2_swiglu_scaled_bwd_accum",
    "tt_experts::gmm_v2_swiglu_bwd_accum",
})


def _op_name(target: object) -> str | None:
  if isinstance(target, torch._ops.OpOverload):
    return target.name()
  return None


def _is_tensor_add(node: fx.Node) -> bool:
  if node.op != "call_function" or len(node.args) != 2:
    return False
  target = node.target
  if target is operator.add or target is torch.add:
    pass
  elif isinstance(target, torch._ops.OpOverload) and target.name() in (
      "aten::add.Tensor",
      "aten::add",
  ):
    pass
  else:
    return False
  alpha = node.kwargs.get("alpha", 1)
  return alpha == 1


def _dw13_producer(node: fx.Node) -> tuple[fx.Node, str] | None:
  """If `node` is `getitem(gmm_v2_swiglu*_bwd*, 1)`, returns `(bwd_node, op_name)`."""
  if (
      not isinstance(node, fx.Node)
      or node.op != "call_function"
      or node.target is not operator.getitem
      or len(node.args) != 2
      or node.args[1] != _DW13_OUTPUT_INDEX
      or not isinstance(node.args[0], fx.Node)
  ):
    return None
  bwd = node.args[0]
  if bwd.op != "call_function":
    return None
  name = _op_name(bwd.target)
  if name not in _ALL_BWD_OP_NAMES:
    return None
  return bwd, name


def _tensor_shape_dtype(
    node: fx.Node,
) -> tuple[torch.Size, torch.dtype] | None:
  val = node.meta.get("val")
  if isinstance(val, torch.Tensor):
    return val.shape, val.dtype
  tm = node.meta.get("tensor_meta")
  if tm is not None and hasattr(tm, "shape") and hasattr(tm, "dtype"):
    return tm.shape, tm.dtype
  return None


def _same_tensor_meta(a: fx.Node, b: fx.Node) -> bool:
  sa = _tensor_shape_dtype(a)
  sb = _tensor_shape_dtype(b)
  if sa is None or sb is None:
    return False
  return sa == sb


def _resolve_accum_target(base_name: str) -> torch._ops.OpOverload:
  # Ensure the custom ops are registered before looking them up.
  from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu  # noqa: F401  # pylint: disable=g-import-not-at-top,unused-import

  accum_attr = _BASE_TO_ACCUM_OP_NAME[base_name]
  return getattr(torch.ops.tt_experts, accum_attr).default


def _fuse_in_graph(gm: fx.GraphModule, sub_name: str = "") -> int:
  """Fuses qualifying `dw13` adds inside one FX graph (supports chaining)."""
  fused = 0
  # Loop until fixed point so chains ((dw0 + dw1) + dw2) fold cleanly.
  while True:
    order = {n: i for i, n in enumerate(gm.graph.nodes)}
    changed = False
    for node in list(gm.graph.nodes):
      if not _is_tensor_add(node):
        continue
      lhs, rhs = node.args
      p_lhs = _dw13_producer(lhs)
      p_rhs = _dw13_producer(rhs)
      if p_lhs is None or p_rhs is None:
        continue
      bwd_lhs, name_lhs = p_lhs
      bwd_rhs, name_rhs = p_rhs
      if bwd_lhs is bwd_rhs:
        continue
      if not _same_tensor_meta(lhs, rhs):
        continue
      # Neither dw13 slice may have any other consumer.
      if len(lhs.users) != 1 or len(rhs.users) != 1:
        continue

      if order[bwd_lhs] < order[bwd_rhs]:
        early_get, early_bwd = lhs, bwd_lhs
        late_get, late_bwd, late_name = rhs, bwd_rhs, name_rhs
      else:
        early_get, early_bwd = rhs, bwd_rhs
        late_get, late_bwd, late_name = lhs, bwd_lhs, name_lhs

      # Only fold into a non-accum late op (an accum op already has partial_sum).
      # Left-associated chains `((d0 + d1) + d2)` fold fully into a chain of
      # `*_bwd_accum` ops, while right-associated / balanced trees like
      # `d0 + (d1 + d2)` safely skip the outer add.
      if late_name not in _BASE_TO_ACCUM_OP_NAME:
        continue

      # Replacing `late_bwd` with `new_bwd` changes output 1 from `dw13_late`
      # to `dw13_early + dw13_late`. Guard against another separate
      # `getitem(late_bwd, 1)` projection or a consumer of the full tuple.
      dw13_users = [
          u
          for u in late_bwd.users
          if u.op == "call_function"
          and u.target is operator.getitem
          and len(u.args) == 2
          and u.args[1] == _DW13_OUTPUT_INDEX
      ]
      if dw13_users != [late_get] or any(
          u.op != "call_function" or u.target is not operator.getitem
          for u in late_bwd.users
      ):
        continue

      # Ensure early_get sits before late_bwd in the FX node list.
      if order[early_get] > order[late_bwd]:
        early_bwd.append(early_get)

      accum_target = _resolve_accum_target(late_name)
      with gm.graph.inserting_before(late_bwd):
        new_bwd = gm.graph.call_function(
            accum_target,
            args=(*late_bwd.args, early_get),
            kwargs=dict(late_bwd.kwargs),
        )
        new_bwd.meta = dict(late_bwd.meta)

      late_bwd.replace_all_uses_with(new_bwd)
      node.replace_all_uses_with(late_get)
      gm.graph.erase_node(node)
      gm.graph.erase_node(late_bwd)
      fused += 1
      changed = True
      break
    if not changed:
      break

  if fused:
    gm.graph.lint()
    gm.recompile()
    label = f" ({sub_name})" if sub_name else ""
    logger.info(
        "[fuse_tgmm_v2_dw_accum]%s: folded %d dW13 add(s) into tgmm_v2"
        " partial_sum",
        label,
        fused,
    )
  return fused


def apply_fuse_tgmm_v2_dw_accum_pass(
    gm: fx.GraphModule, example_inputs=None
) -> fx.GraphModule:
  """Folds `gmm_v2_swiglu` `dW13` adds in `gm` and its `scan` subgraphs."""
  del example_inputs
  total = _fuse_in_graph(gm)
  seen: set[str] = set()
  for node in gm.graph.nodes:
    if (
        node.op == "call_function"
        and node.target is torch.ops.higher_order.scan
        and node.args
        and isinstance(node.args[0], fx.Node)
        and node.args[0].op == "get_attr"
    ):
      sub_name = str(node.args[0].target)
      if sub_name in seen:
        continue
      seen.add(sub_name)
      sub_gm = getattr(gm, sub_name, None)
      if isinstance(sub_gm, fx.GraphModule):
        total += _fuse_in_graph(sub_gm, sub_name=sub_name)
  if total:
    logger.info(
        "[fuse_tgmm_v2_dw_accum] Total: folded %d dW13 add(s)", total
    )
  return gm
