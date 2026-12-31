"""Fold cross-microbatch / cross-chunk `dW13` (and 2-MB chunked-RoE FP32 `dW13`+`dW2`) adds.

This FX pass walks the top-level graph and every `higher_order.scan` body
subgraph:
1. **Single-launch 2-microbatch VMEM-accumulated FP32 `dW13` + `dW2`**:
   When a pair of `tt_experts::gmm_v2_swiglu_chunked_combine_bwd` calls (`mb0`,
   `mb1`, with `use_fused_bwd_gather=True` and `cap % 16 == 0`) have both
   `dw13` (`getitem(..., 2)`) and `dw2` (`getitem(..., 3)`) summed across the
   2 microbatches and upcast via `view* -> cast(float32)` into backward
   gradient outputs (`_reaches_only_gradient_output`):
   - Rewrites both calls to `gmm_v2_swiglu_chunked_combine_dgrad_only_bwd`
     (removing `4` mid-layer `tgmm_v2` launches so attention backward starts
     immediately after MoE `dgrad`), and
   - Emits two single-output `bf16_tgmm_2mb_f32_fenced` calls (`dW2`, `dW13`)
     at the original `cast(float32)` site, fenced via `optimization_barrier`
     after the last `*splash*bwd*` node in the scan body (or `dx_1` fallback).
   This eliminates both HBM-bound `convert_add_fusion` passes (`~120 ms/core`,
   `8,064 -> 2,688 MiB/layer` modeled `dW` HBM traffic) while allowing
   `max_async_overlap`'s `_cap_modified_carry_async_dones` to retire the prior
   layer's `SC1` `eFSDP=32` `reduce-scatter` dones directly ahead of each
   single-output `bf16_tgmm_2mb_f32_fenced` custom-call.
2. **Standard `gmm_v2_swiglu[_scaled]_bwd` `dW13` folding**: Folds qualifying
   `dw13` (`getitem(..., 1)`) `aten.add.Tensor` chains into
   `gmm_v2_swiglu[_scaled]_bwd_accum`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import operator
from typing import Any

import torch
from torch._guards import detect_fake_mode
import torch.fx as fx

from torchtitan.experiments.tpu.graph_trainer.passes.fuse_fp32_grad_accum import (
    _CLONE,
    _COMMUTABLE_VIEW_OPS,
    _REPLAY_ERRORS,
    _STRICT_VIEW_OPS,
    _is_f32_cast,
    _reaches_only_gradient_output,
)

logger = logging.getLogger(__name__)

_DW13_OUTPUT_INDEX = 1
_CHUNKED_DW13_OUTPUT_INDEX = 2
_CHUNKED_DW2_OUTPUT_INDEX = 3

_CHUNKED_BWD_OP_NAME = "tt_experts::gmm_v2_swiglu_chunked_combine_bwd"
_CHUNKED_DGRAD_ONLY_ATTR = "gmm_v2_swiglu_chunked_combine_dgrad_only_bwd"
_CHUNKED_DGRAD_ONLY_OVF_ACCUM_ATTR = (
    "gmm_v2_swiglu_chunked_combine_dgrad_only_bwd_ovf_accum"
)
_TGMM_2MB_F32_FENCED_ATTR = "bf16_tgmm_2mb_f32_fenced"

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


def _chunked_dw_producer(
    node: fx.Node, output_index: int
) -> fx.Node | None:
  """If `node` is `getitem(chunked_combine_bwd, output_index)`, returns `bwd`."""
  if (
      not isinstance(node, fx.Node)
      or node.op != "call_function"
      or node.target is not operator.getitem
      or len(node.args) != 2
      or node.args[1] != output_index
      or not isinstance(node.args[0], fx.Node)
  ):
    return None
  bwd = node.args[0]
  if bwd.op != "call_function":
    return None
  if _op_name(bwd.target) != _CHUNKED_BWD_OP_NAME:
    return None
  return bwd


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
  from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu  # noqa: F401  # pylint: disable=g-import-not-at-top,unused-import

  accum_attr = _BASE_TO_ACCUM_OP_NAME[base_name]
  return getattr(torch.ops.tt_experts, accum_attr).default


def _resolve_chunked_2mb_targets() -> tuple[
    torch._ops.OpOverload,
    torch._ops.OpOverload,
    torch._ops.OpOverload,
]:
  from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu  # noqa: F401  # pylint: disable=g-import-not-at-top,unused-import

  dgrad_op = getattr(torch.ops.tt_experts, _CHUNKED_DGRAD_ONLY_ATTR).default
  dgrad_ovf_accum_op = getattr(
      torch.ops.tt_experts, _CHUNKED_DGRAD_ONLY_OVF_ACCUM_ATTR
  ).default
  tgmm_2mb_op = getattr(torch.ops.tt_experts, _TGMM_2MB_F32_FENCED_ATTR).default
  return dgrad_op, dgrad_ovf_accum_op, tgmm_2mb_op


_PlannedViewStep = tuple[
    Any, tuple[Any, ...], dict[str, Any], torch.Tensor, dict[str, Any]
]


def _make_fake_like(
    ref_node: fx.Node, shape: tuple[int, ...] | torch.Size, dtype: torch.dtype
) -> torch.Tensor:
  val = ref_node.meta.get("val")
  if isinstance(val, torch.Tensor):
    with detect_fake_mode([val]) or contextlib.nullcontext():
      return torch.empty(shape, dtype=dtype, device=val.device)
  return torch.empty(shape, dtype=dtype, device="meta")


def _make_f32_proto(node: fx.Node) -> torch.Tensor | None:
  sd = _tensor_shape_dtype(node)
  if sd is None:
    return None
  return _make_fake_like(node, sd[0], torch.float32)


def _plan_view_replay(
    chain: list[fx.Node],
    src_f32_val: torch.Tensor,
    expected_out_shape: torch.Size,
) -> list[_PlannedViewStep] | None:
  """Dry-runs `chain` on `src_f32_val` without mutating the graph."""
  steps: list[_PlannedViewStep] = []
  cur_val = src_f32_val
  with detect_fake_mode([src_f32_val]) or contextlib.nullcontext():
    for op_node in chain:
      extra_args = tuple(op_node.args[1:])
      kwargs = dict(op_node.kwargs)
      if op_node.target in _STRICT_VIEW_OPS:
        try:
          torch.ops.aten.view.default(cur_val, *extra_args)
        except _REPLAY_ERRORS:
          try:
            contig_val = _CLONE(
                cur_val, memory_format=torch.contiguous_format
            )
            next_val = op_node.target(contig_val, *extra_args, **kwargs)
          except _REPLAY_ERRORS:
            return None
          steps.append((
              _CLONE,
              (),
              {"memory_format": torch.contiguous_format},
              contig_val,
              op_node.meta,
          ))
          steps.append((
              op_node.target,
              extra_args,
              kwargs,
              next_val,
              op_node.meta,
          ))
          cur_val = next_val
          continue
      try:
        next_val = op_node.target(cur_val, *extra_args, **kwargs)
      except _REPLAY_ERRORS:
        return None
      steps.append((
          op_node.target,
          extra_args,
          kwargs,
          next_val,
          op_node.meta,
      ))
      cur_val = next_val
  if cur_val.dtype is not torch.float32 or cur_val.shape != expected_out_shape:
    return None
  return steps


def _emit_view_replay(
    graph: fx.Graph,
    src: fx.Node,
    steps: list[_PlannedViewStep],
) -> fx.Node:
  cur = src
  for target, extra_args, kwargs, val, template_meta in steps:
    node = graph.call_function(target, (cur, *extra_args), kwargs)
    node.meta["val"] = val
    if "custom" in template_meta:
      node.meta["custom"] = dict(template_meta["custom"])
    cur = node
  return cur


@dataclasses.dataclass(frozen=True)
class _Chunked2MbChainMatch:
  """Matched 2-MB `add(getitem(bwd0, idx), getitem(bwd1, idx)) -> view* -> cast(f32)`."""

  ordered_bwds: tuple[fx.Node, fx.Node]
  bwd_to_get: dict[fx.Node, fx.Node]
  add_node: fx.Node
  view_chain: list[fx.Node]
  cast_node: fx.Node
  cast_shape: torch.Size


def _match_chunked_2mb_fp32_cast_chain(
    cast_node: fx.Node,
    output_index: int,
    order: dict[fx.Node, int],
) -> _Chunked2MbChainMatch | None:
  """Matches `add(bf16 getitem(bwd0, idx), bf16 getitem(bwd1, idx)) -> view* -> cast(f32)`."""
  if not _is_f32_cast(cast_node) or not cast_node.args:
    return None
  cast_sd = _tensor_shape_dtype(cast_node)
  if cast_sd is None or cast_sd[1] is not torch.float32:
    return None
  if not _reaches_only_gradient_output(cast_node):
    return None

  cur = cast_node.args[0]
  if not isinstance(cur, fx.Node):
    return None
  rev_views: list[fx.Node] = []
  while not _is_tensor_add(cur):
    if len(cur.users) != 1:
      return None
    if cur.op != "call_function" or cur.target not in _COMMUTABLE_VIEW_OPS:
      return None
    if not cur.args or not isinstance(cur.args[0], fx.Node):
      return None
    if len(cur.all_input_nodes) != 1:
      return None
    rev_views.append(cur)
    cur = cur.args[0]
  if len(cur.users) != 1:
    return None
  view_chain = list(reversed(rev_views))

  lhs, rhs = cur.args
  if not (isinstance(lhs, fx.Node) and isinstance(rhs, fx.Node)):
    return None
  if len(lhs.users) != 1 or len(rhs.users) != 1:
    return None
  bwd_l = _chunked_dw_producer(lhs, output_index)
  bwd_r = _chunked_dw_producer(rhs, output_index)
  if bwd_l is None or bwd_r is None or bwd_l is bwd_r:
    return None
  sd_l = _tensor_shape_dtype(lhs)
  sd_r = _tensor_shape_dtype(rhs)
  if (
      sd_l is None
      or sd_r is None
      or sd_l != sd_r
      or sd_l[1] is not torch.bfloat16
  ):
    return None

  bwd_to_get = {bwd_l: lhs, bwd_r: rhs}
  ordered = (
      (bwd_l, bwd_r) if order[bwd_l] < order[bwd_r] else (bwd_r, bwd_l)
  )
  return _Chunked2MbChainMatch(
      ordered_bwds=ordered,
      bwd_to_get=bwd_to_get,
      add_node=cur,
      view_chain=view_chain,
      cast_node=cast_node,
      cast_shape=cast_sd[0],
  )


def _is_valid_2mb_chunked_bwd(bwd: fx.Node) -> bool:
  """Verifies `chunked_combine_bwd` has 30 args, `use_fused_bwd_gather=True`, and aligned dims."""
  if len(bwd.args) != 30 or bwd.kwargs:
    return False
  cap = bwd.args[17]
  use_fused_bwd_gather = bwd.args[27]
  if not isinstance(cap, int) or cap <= 0 or cap % 16 != 0:
    return False
  if use_fused_bwd_gather is not True:
    return False
  w13_sd = _tensor_shape_dtype(bwd.args[3]) if isinstance(bwd.args[3], fx.Node) else None
  w2_sd = _tensor_shape_dtype(bwd.args[4]) if isinstance(bwd.args[4], fx.Node) else None
  if w13_sd is None or w2_sd is None:
    return False
  if len(w13_sd[0]) != 3 or len(w2_sd[0]) != 3:
    return False
  _, d_model, two_f = w13_sd[0]
  _, f_dim, d_w2 = w2_sd[0]
  if d_model != d_w2 or two_f != 2 * f_dim:
    return False
  if d_model % 128 != 0 or f_dim % 128 != 0:
    return False
  return True


def _find_post_splash_fence_anchor(
    gm: fx.GraphModule,
    dx_late: fx.Node,
    before_idx: int,
    order: dict[fx.Node, int],
) -> fx.Node:
  """Selects a tensor produced by the last `*splash*bwd*` node before `before_idx`, or `dx_late`."""
  best_anchor: fx.Node | None = None
  late_idx = order[dx_late]
  for node in gm.graph.nodes:
    idx = order.get(node, -1)
    if idx <= late_idx or idx >= before_idx:
      continue
    if node.op != "call_function":
      continue
    tname = (_op_name(node.target) or str(node.target)).lower()
    if "splash" in tname and "bwd" in tname:
      if _tensor_shape_dtype(node) is not None:
        best_anchor = node
      else:
        for u in node.users:
          if (
              u.op == "call_function"
              and u.target is operator.getitem
              and order.get(u, before_idx) < before_idx
              and _tensor_shape_dtype(u) is not None
          ):
            best_anchor = u
            break
  return best_anchor if best_anchor is not None else dx_late


def _fuse_chunked_2mb_fp32_dw_in_graph(
    gm: fx.GraphModule, sub_name: str = ""
) -> int:
  """Folds paired 2-MB `dW13` + `dW2` FP32 chains into single-launch `bf16_tgmm_2mb_f32_fenced`."""
  order = {n: i for i, n in enumerate(gm.graph.nodes)}
  dw13_matches: dict[tuple[fx.Node, fx.Node], _Chunked2MbChainMatch] = {}
  dw2_matches: dict[tuple[fx.Node, fx.Node], _Chunked2MbChainMatch] = {}
  for node in gm.graph.nodes:
    if not _is_f32_cast(node):
      continue
    m13 = _match_chunked_2mb_fp32_cast_chain(
        node, _CHUNKED_DW13_OUTPUT_INDEX, order
    )
    if m13 is not None and m13.ordered_bwds not in dw13_matches:
      dw13_matches[m13.ordered_bwds] = m13
      continue
    m2 = _match_chunked_2mb_fp32_cast_chain(
        node, _CHUNKED_DW2_OUTPUT_INDEX, order
    )
    if m2 is not None and m2.ordered_bwds not in dw2_matches:
      dw2_matches[m2.ordered_bwds] = m2

  paired_keys = [k for k in dw13_matches if k in dw2_matches]
  if not paired_keys:
    return 0

  (
      dgrad_target,
      dgrad_ovf_accum_target,
      tgmm_2mb_target,
  ) = _resolve_chunked_2mb_targets()
  used_bwds: set[fx.Node] = set()
  fused_chains = 0

  for bwd0, bwd1 in paired_keys:
    if bwd0 in used_bwds or bwd1 in used_bwds:
      continue
    if not (_is_valid_2mb_chunked_bwd(bwd0) and _is_valid_2mb_chunked_bwd(bwd1)):
      continue
    if bwd0.args[17] != bwd1.args[17]:
      continue
    m13 = dw13_matches[(bwd0, bwd1)]
    m2 = dw2_matches[(bwd0, bwd1)]
    if m13.cast_node is m2.cast_node:
      continue

    valid_users = True
    for bwd in (bwd0, bwd1):
      if any(
          u.op != "call_function"
          or u.target is not operator.getitem
          or len(u.args) != 2
          for u in bwd.users
      ):
        valid_users = False
        break
      u13 = [u for u in bwd.users if u.args[1] == _CHUNKED_DW13_OUTPUT_INDEX]
      u2 = [u for u in bwd.users if u.args[1] == _CHUNKED_DW2_OUTPUT_INDEX]
      if u13 != [m13.bwd_to_get[bwd]] or u2 != [m2.bwd_to_get[bwd]]:
        valid_users = False
        break
    if not valid_users:
      continue

    dw13_f32_proto = _make_f32_proto(m13.bwd_to_get[bwd1])
    dw2_f32_proto = _make_f32_proto(m2.bwd_to_get[bwd1])
    if dw13_f32_proto is None or dw2_f32_proto is None:
      continue

    steps_dw13 = _plan_view_replay(
        m13.view_chain, dw13_f32_proto, m13.cast_shape
    )
    steps_dw2 = _plan_view_replay(
        m2.view_chain, dw2_f32_proto, m2.cast_shape
    )
    if steps_dw13 is None or steps_dw2 is None:
      continue

    used_bwds.add(bwd0)
    used_bwds.add(bwd1)

    cap = int(bwd0.args[17])
    w13_shape = _tensor_shape_dtype(bwd0.args[3])[0]
    w2_shape = _tensor_shape_dtype(bwd0.args[4])[0]
    _, d_model, two_f = w13_shape
    _, f_dim, _ = w2_shape

    def _rewrite_to_dgrad_only(
        bwd_node: fx.Node,
        *,
        ovf_in: tuple[fx.Node, fx.Node, fx.Node] | None = None,
    ):
      old_gets = {
          u.args[1]: u
          for u in list(bwd_node.users)
          if u.op == "call_function" and u.target is operator.getitem
      }
      target = dgrad_target if ovf_in is None else dgrad_ovf_accum_target
      call_args = (
          bwd_node.args
          if ovf_in is None
          else (*bwd_node.args, *ovf_in)
      )
      with gm.graph.inserting_before(bwd_node):
        new_bwd = gm.graph.call_function(
            target,
            args=call_args,
            kwargs=dict(bwd_node.kwargs),
        )
      with gm.graph.inserting_after(new_bwd):
        has_ovf_n = gm.graph.call_function(
            operator.getitem, args=(new_bwd, 8)
        )
        dw2_ovf_n = gm.graph.call_function(
            operator.getitem, args=(new_bwd, 7)
        )
        dw13_ovf_n = gm.graph.call_function(
            operator.getitem, args=(new_bwd, 6)
        )
        dout_n = gm.graph.call_function(operator.getitem, args=(new_bwd, 5))
        hidden_n = gm.graph.call_function(operator.getitem, args=(new_bwd, 4))
        dgate_n = gm.graph.call_function(operator.getitem, args=(new_bwd, 3))
        x_n = gm.graph.call_function(operator.getitem, args=(new_bwd, 2))
        if 0 in old_gets:
          dx_n = old_gets[0]
          dx_n.replace_input_with(bwd_node, new_bwd)
        else:
          dx_n = gm.graph.call_function(operator.getitem, args=(new_bwd, 0))
          dx_n.meta["val"] = _make_fake_like(
              bwd_node.args[1],
              _tensor_shape_dtype(bwd_node.args[1])[0],
              torch.bfloat16,
          )
        if 1 in old_gets:
          ds_n = old_gets[1]
          ds_n.replace_input_with(bwd_node, new_bwd)
        else:
          ds_n = None

      ref_t = m13.bwd_to_get[bwd_node]
      x_n.meta["val"] = _make_fake_like(ref_t, (cap, d_model), torch.bfloat16)
      dgate_n.meta["val"] = _make_fake_like(ref_t, (cap, two_f), torch.bfloat16)
      hidden_n.meta["val"] = _make_fake_like(ref_t, (cap, f_dim), torch.bfloat16)
      dout_n.meta["val"] = _make_fake_like(ref_t, (cap, d_model), torch.bfloat16)
      dw13_ovf_n.meta["val"] = _make_fake_like(
          ref_t, w13_shape, torch.float32
      )
      dw2_ovf_n.meta["val"] = _make_fake_like(
          ref_t, w2_shape, torch.float32
      )
      has_ovf_n.meta["val"] = _make_fake_like(ref_t, (1,), torch.int32)
      old_val = bwd_node.meta.get("val")
      if isinstance(old_val, (tuple, list)) and len(old_val) == 4:
        new_bwd.meta["val"] = (
            old_val[0],
            old_val[1],
            x_n.meta["val"],
            dgate_n.meta["val"],
            hidden_n.meta["val"],
            dout_n.meta["val"],
            dw13_ovf_n.meta["val"],
            dw2_ovf_n.meta["val"],
            has_ovf_n.meta["val"],
        )
      return (
          new_bwd,
          dx_n,
          x_n,
          dgate_n,
          hidden_n,
          dout_n,
          dw13_ovf_n,
          dw2_ovf_n,
          has_ovf_n,
      )

    (
        _,
        _,
        x_0,
        dgate_0,
        hidden_0,
        dout_0,
        dw13_ovf_0,
        dw2_ovf_0,
        has_ovf_0,
    ) = _rewrite_to_dgrad_only(bwd0)
    (
        _,
        dx_1,
        x_1,
        dgate_1,
        hidden_1,
        dout_1,
        dw13_ovf,
        dw2_ovf,
        has_ovf,
    ) = _rewrite_to_dgrad_only(
        bwd1, ovf_in=(dw13_ovf_0, dw2_ovf_0, has_ovf_0)
    )
    gs_0 = bwd0.args[5]
    gs_1 = bwd1.args[5]

    cur_order = {n: i for i, n in enumerate(gm.graph.nodes)}
    early_cast_idx = min(cur_order[m13.cast_node], cur_order[m2.cast_node])
    fence_anchor = _find_post_splash_fence_anchor(
        gm, dx_1, early_cast_idx, cur_order
    )

    with gm.graph.inserting_before(m2.cast_node):
      dw2_raw = gm.graph.call_function(
          tgmm_2mb_target,
          args=(
              hidden_0,
              dout_0,
              gs_0,
              hidden_1,
              dout_1,
              gs_1,
              dw2_ovf,
              has_ovf,
              fence_anchor,
          ),
      )
      dw2_raw.meta["val"] = dw2_f32_proto
      dw2_replayed = _emit_view_replay(gm.graph, dw2_raw, steps_dw2)
    m2.cast_node.replace_all_uses_with(dw2_replayed)

    with gm.graph.inserting_before(m13.cast_node):
      dw13_raw = gm.graph.call_function(
          tgmm_2mb_target,
          args=(
              x_0,
              dgate_0,
              gs_0,
              x_1,
              dgate_1,
              gs_1,
              dw13_ovf,
              has_ovf,
              fence_anchor,
          ),
      )
      dw13_raw.meta["val"] = dw13_f32_proto
      dw13_replayed = _emit_view_replay(gm.graph, dw13_raw, steps_dw13)
    m13.cast_node.replace_all_uses_with(dw13_replayed)

    for match in (m13, m2):
      gm.graph.erase_node(match.cast_node)
      for view_node in reversed(match.view_chain):
        gm.graph.erase_node(view_node)
      gm.graph.erase_node(match.add_node)
      for bwd_k in (bwd0, bwd1):
        gm.graph.erase_node(match.bwd_to_get[bwd_k])
    gm.graph.erase_node(bwd1)
    gm.graph.erase_node(bwd0)

    fused_chains += 2

  if fused_chains:
    label = f" ({sub_name})" if sub_name else ""
    logger.info(
        "[fuse_tgmm_v2_dw_accum]%s: folded %d chunked 2-MB FP32 dW13/dW2 add(s)"
        " into single-launch bf16_tgmm_2mb_f32_fenced",
        label,
        fused_chains,
    )
  return fused_chains


def _fuse_in_graph(gm: fx.GraphModule, sub_name: str = "") -> int:
  """Fuses qualifying `dw13` (and 2-MB chunked FP32 `dw13`+`dw2`) adds inside `gm`."""
  fused = _fuse_chunked_2mb_fp32_dw_in_graph(gm, sub_name=sub_name)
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
      if len(lhs.users) != 1 or len(rhs.users) != 1:
        continue

      if order[bwd_lhs] < order[bwd_rhs]:
        early_get, early_bwd = lhs, bwd_lhs
        late_get, late_bwd, late_name = rhs, bwd_rhs, name_rhs
      else:
        early_get, early_bwd = rhs, bwd_rhs
        late_get, late_bwd, late_name = lhs, bwd_lhs, name_lhs

      if late_name not in _BASE_TO_ACCUM_OP_NAME:
        continue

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
        "[fuse_tgmm_v2_dw_accum]%s: folded %d dW add(s)",
        label,
        fused,
    )
  return fused


def apply_fuse_tgmm_v2_dw_accum_pass(
    gm: fx.GraphModule, example_inputs=None
) -> fx.GraphModule:
  """Folds `gmm_v2_swiglu` `dW13` (and 2-MB chunked FP32 `dW13`+`dW2`) adds in `gm` and its `scan` subgraphs."""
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
        "[fuse_tgmm_v2_dw_accum] Total: folded %d dW add(s)", total
    )
  return gm
