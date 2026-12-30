# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TPU VJPs for the standard MoE dispatcher's local permutation work.

The route reorder precedes expert transport, so its custom VJP applies to both
EP=1 and EP>1. The fixed-K combine is deliberately scoped to EP=1 and the
ragged EP transport. Standard
dropless EP also returns exactly ``top_k`` rows per source token, so the same
reduction should be applicable after the return all-to-all. Supporting it also
requires preserving the EP unpermute and collective, then placing an SP-local
reduction into global sequence coordinates. That broader path was not needed
for the FSDP/EP1 target and has not been benchmarked here.

This scope does not make the reduction depend on bounded ragged all-to-all.
Ragged all-to-all is a separate transport choice that can call the same local
reduction once its capacity and overflow semantics have been validated. The
earlier bounded-ragged prototype did exactly that around ``combine_route``.
``ep_transport="ragged_all_to_all"`` defaults to the dropless form of that
transport (receive buffer sized for the worst case), and ``ep_capacity_factor``
optionally bounds each rank's expert buffer on both ``ragged_all_to_all`` and
``ring_of_experts`` (see ``TpuAllToAllTokenDispatcher.Config`` for what it
bounds on each).
"""

from dataclasses import dataclass, replace
import logging
import math
import os
from typing import Any, Literal, NamedTuple, get_args
import weakref

import spmd_types as spmd
import torch
from torch.autograd.function import once_differentiable
from torch.func import functional_call
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed._functional_collectives import (
    AsyncCollectiveTensor,
    all_gather_single,
    reduce_scatter_single,
)
from torch.distributed._composable.fsdp import FSDPModule
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.fx.traceback import annotate, annotate_fn

from torchtitan.config import derive, override
from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh, spmd_sparse_mesh
from torchtitan.experiments.tpu.components.ep_overflow import (
    EpOverflowMode,
    EpOverflowRouting,
    overflow_route_count,
    overflow_tail,
    overflow_tail_weights,
)
from torchtitan.experiments.tpu.components.prefix_sum import int_cumsum
from torchtitan.experiments.tpu.kernels.route_score import route_score_grad
from torchtitan.experiments.tpu.components.remat_regions import (
    annotate_region,
    MOE_EP_DISPATCH,
    MOE_ROE_ROUTING,
    MOE_ROUTING,
)
from torchtitan.experiments.tpu.components.router import to_tpu_router_config
from torchtitan.models.common.moe import (
    _tokens_per_expert,
    RoutedExperts,
    TokenChoiceTopKRouter,
)
from torchtitan.models.common.token_dispatcher import (
    AllToAllDispatchMetadata,
    AllToAllTokenDispatcher,
    LocalDispatchMetadata,
)
from torchtitan.config.transform import ModelConfigConverter

logger = logging.getLogger(__name__)

EpTransport = Literal[
    "all_to_all", "ragged_all_to_all", "ring_of_experts", "auto"
]


def _is_tracing(tensor: torch.Tensor) -> bool:
  """Whether ``tensor`` is being traced by Dynamo or make_fx / AOT."""
  return (
      torch.compiler.is_compiling()
      or isinstance(tensor, torch._subclasses.FakeTensor)
      or get_proxy_mode() is not None
  )


def _clone_repeated_tensors(
    first: torch.Tensor, tensors: list[torch.Tensor]
) -> list[torch.Tensor]:
  """``tensors`` with every repeat of ``first`` or of an earlier entry cloned.

  Compares with ``is``, which Dynamo traces for tensors; ``id()`` of a tensor
  created inside a compiled region is unsupported under ``fullgraph=True``.
  """
  out = list(tensors)
  for i in range(len(out)):
    repeated = out[i] is first
    for j in range(i):
      repeated = repeated or out[i] is out[j]
    if repeated:
      out[i] = out[i].clone()
  return out


def _wait(tensor: torch.Tensor) -> torch.Tensor:
  """Waits on a functional collective's result."""
  if isinstance(tensor, AsyncCollectiveTensor):
    return tensor.wait()
  return tensor


def _ep_all_gather_impl(
    operand: torch.Tensor,
    ep_mesh,
    pg,
) -> torch.Tensor:
  """All-gathers ``operand`` along dim 0 over ``ep_mesh``."""
  src = operand.detach().contiguous()
  if ep_mesh is None:
    return src
  ep_size = ep_mesh.size()
  if ep_size <= 1:
    return src
  if src.device.type == "tpu":
    if pg is None or not hasattr(pg, "group_name"):
      raise RuntimeError(
          "ring_of_experts on TPU needs an EP process group with a"
          f" group_name; got pg={pg!r}"
      )
    return torch.tpu.ops.all_gather_dim(src, 0, group=pg)
  if pg is not None and not _is_tracing(src):
    if src.element_size() == 1 and src.is_floating_point():
      # Gloo has no FP8 collectives; gather the bytes (CPU views are free).
      gathered = _wait(
          all_gather_single(src.view(torch.uint8), gather_dim=0, group=ep_mesh)
      )
      return gathered.view(src.dtype)
    return _wait(all_gather_single(src, gather_dim=0, group=ep_mesh))
  raise NotImplementedError(
      "Ring-of-Experts EP all_gather needs a TPU process group with"
      " `group_name` when traced; off TPU it only runs eagerly with an EP mesh"
      f" (device={src.device.type}, pg={pg!r}, ep_mesh={ep_mesh!r})."
  )


def _ep_reduce_scatter_sum_impl(
    operand: torch.Tensor,
    ep_mesh,
    pg,
) -> torch.Tensor:
  """Reduce-scatters ``operand`` with ``sum`` along dim 0 over ``ep_mesh``."""
  src = operand.detach().contiguous()
  if ep_mesh is None:
    return src
  ep_size = ep_mesh.size()
  if ep_size <= 1:
    return src
  if src.device.type == "tpu":
    if pg is None or not hasattr(pg, "group_name"):
      raise RuntimeError(
          "ring_of_experts on TPU needs an EP process group with a"
          f" group_name; got pg={pg!r}"
      )
    return torch.tpu.ops.reduce_scatter_dim(src, 0, group=pg, reduce_op="sum")
  if pg is not None and not _is_tracing(src):
    return _wait(
        reduce_scatter_single(src, reduceOp="sum", scatter_dim=0, group=ep_mesh)
    )
  raise NotImplementedError(
      "Ring-of-Experts EP reduce_scatter needs a TPU process group with"
      " `group_name` when traced; off TPU it only runs eagerly with an EP mesh"
      f" (device={src.device.type}, pg={pg!r}, ep_mesh={ep_mesh!r})."
  )


def ep_all_gather_fp8_rows(
    x: torch.Tensor,
    ep_mesh,
    pg,
    *,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    rows_3d: bool = False,
    pad_rows_to: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Quantizes each row of ``x [T, D]`` to FP8 and all-gathers it over EP.

  Returns ``(q_all, scale_all)``: ``q_all`` is ``[ep * T, D]`` in
  ``fp8_dtype``, or ``[ep * T, D // 128, 128]`` with ``rows_3d`` (the
  Ring-of-Experts gather kernels' 3D token layout), and ``scale_all`` is FP32
  ``[ep * T]``, with ``x[i] ~= q[i] * scale[i]`` (``quantize_tokens_rowwise``).
  Half the bytes of a BF16 all-gather.

  When ``rows_3d`` is True and ``pad_rows_to`` is set, dim 1 (``D // 128``) is
  zero-padded up to a multiple of ``pad_rows_to`` before the all-gather (e.g.
  ``56 -> 64`` for ``D = 7168``). Padding happens on ``x`` before quantization
  so it stays free of FP8 zero-constant ops on TPU while leaving the per-row
  absmax scale and unpadded elements bit-identical.

  ``fp8_dtype`` is ``torch.float8_e4m3fn`` for tokens (the FP8 token
  all-gather of ``ep_quantize_token_all_gather``) or ``torch.float8_e5m2``
  for gradients, e.g. an EP all-gather of the combine's ``dY``. The rows stay
  in their FP8 dtype end to end, so a kernel reading them needs no
  ``s8 -> f8`` bitcast, which on TPU is a real copy. The scales travel as a
  1D vector so their gather has no ``1 -> 128`` lane padding.

  Not differentiable: runs under ``torch.no_grad`` and returns tensors that
  do not require grad. A caller that needs a gradient for ``x`` routes it
  separately (``_EpGradReduceScatterCarrier``).
  """
  # pylint: disable=g-import-not-at-top
  from torchtitan.experiments.tpu.kernels.fp8_expert_segment_matmul import (
      quantize_tokens_rowwise,
  )
  # pylint: enable=g-import-not-at-top

  if pad_rows_to is not None:
    if isinstance(pad_rows_to, bool) or pad_rows_to <= 0:
      raise ValueError(
          f"pad_rows_to must be a positive int or None, got {pad_rows_to!r}"
      )
    if not rows_3d:
      raise ValueError("pad_rows_to requires rows_3d=True")

  num_tokens, hidden_dim = x.shape
  with torch.no_grad():
    x_q_in = x
    padded_blocks = hidden_dim // 128
    if rows_3d and pad_rows_to is not None:
      rem = padded_blocks % pad_rows_to
      if rem:
        pad_blocks = pad_rows_to - rem
        x_q_in = F.pad(x, (0, pad_blocks * 128))
        padded_blocks += pad_blocks
    q, scale = quantize_tokens_rowwise(x_q_in, fp8_dtype)
    if rows_3d:
      q = q.reshape(num_tokens, padded_blocks, 128)
    q_all = _ep_all_gather_impl(q, ep_mesh, pg)
    scale_all = _ep_all_gather_impl(scale, ep_mesh, pg)
  return q_all, scale_all


class RoEGatherBwdArgs(NamedTuple):
  """Everything the FP8 token gather's backward has besides the gradient.

  The window's routing tables (``roe_compute_routing``) and sizes that
  ``ragged_gather_tc._roe_gather_bwd`` takes, in its argument order:
  ``start_count_2`` (window start, routed count), the gather-reduce tables
  ``src_rows`` / ``tokens`` / ``blocks``, ``num_indices`` (``cap``),
  ``num_out_tokens`` (``G = ep * T``), ``top_k``, ``reduce_block_size``,
  and ``out_3d`` (return ``[G, D // 128, 128]`` rather than ``[G, D]``).
  """

  start_count_2: torch.Tensor
  src_rows: torch.Tensor
  tokens: torch.Tensor
  blocks: torch.Tensor
  num_indices: int
  num_out_tokens: int
  top_k: int
  reduce_block_size: int
  out_3d: bool


class RoEFp8TokenGather:
  """How ``ep_quantize_token_all_gather`` moves FP8 tokens to the experts.

  The FP8 Ring-of-Experts dispatch has two token steps, one per pipeline
  stage, plus the backward of the second; each is a method here, so a
  different wire format, gather kernel or custom backward can replace it
  without editing the dispatcher: subclass, override, and pass an instance
  via ``TpuAllToAllTokenDispatcher.Config.fp8_token_gather`` (or assign to
  ``TpuAllToAllTokenDispatcher.fp8_token_gather``).

  * ``all_gather`` (``dispatch_roe_ag``, collectives only) quantizes this
    rank's tokens to e4m3 and all-gathers the wire rows and their scales.
  * ``gather_rows`` (``dispatch_roe_gather``, TensorCore) gathers this rank's
    routed rows out of the wire rows into the e4m3 rows the W1/W3 FP8 GEMM
    reads, undoing any packing of the wire format on the way.
  * ``gather_bwd`` (backward of that gather) turns the BF16 gradient of the
    routed rows into the gathered token layout, which the EP reduce-scatter
    then returns to each rank's tokens.

  The default sends ``float8_e4m3fn`` rows (``ep_all_gather_fp8_rows``),
  gathers them with ``ragged_gather_tc._roe_gather_fwd`` (still
  ``float8_e4m3fn``) and reduces the gradient with ``_roe_gather_bwd``. A
  wire that carries the e4m3 bytes packed into BF16 overrides ``all_gather``
  to pack and ``gather_rows`` to gather and unpack (for example in one
  kernel). The forward steps are not differentiable: the BF16 gradient
  travels separately, through the carriers (``_EpGradReduceScatterCarrier``,
  ``_RoEQuantizedSortGather``), and ``gather_bwd`` runs inside the latter's
  backward.

  Hand the GEMM ``float8_e4m3fn`` rows. int8-bitcast e4m3 still works (the
  GEMM's ``_from_i8`` converts it), but on TPU that ``s8 -> f8``
  bitcast-convert is a real copy of the rows. A custom autograd Function
  that returns FP8 rows as non-differentiable outputs (as
  ``_RoEQuantizedSortGather`` does) needs ``ctx.set_materialize_grads(False)``:
  otherwise autograd builds FP8 zero gradients for them in backward, which
  torch_tpu cannot.
  """

  def all_gather(
      self,
      x_TD: torch.Tensor,
      ep_mesh,
      pg,
      *,
      rows_3d: bool,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(wire_all, scale_all_G)``: the gathered wire rows, any dtype
    and shape with ``ep * T`` rows (by default ``float8_e4m3fn``), and FP32
    ``[ep * T]`` per-token scales.

    ``rows_3d`` is the dispatcher's token layout for 1-byte rows: send
    ``[T, D // 128, 128]`` bytes rather than ``[T, D]``. Any wire format with
    one byte per element can follow it (a BF16-packed wire as
    ``[T, D // 256, 128]``): the 3D view tiles without padding for the same
    ``D`` either way.
    """
    return ep_all_gather_fp8_rows(x_TD, ep_mesh, pg, rows_3d=rows_3d)

  def gather_rows(
      self,
      wire_all: torch.Tensor,
      token_ids_sorted_cap: torch.Tensor,
      start_count_2: torch.Tensor,
      *,
      cap: int,
      hidden_dim: int,
      gather_block_size: int,
      zero_pad_tail: bool,
  ) -> torch.Tensor:
    """Gathers ``all_gather``'s wire rows into ``[cap, hidden_dim]`` e4m3 rows.

    Row ``i < start_count_2[1]`` is token ``token_ids_sorted_cap[i]``; later
    rows are undefined unless ``zero_pad_tail`` (then zero). Returns
    ``float8_e4m3fn`` rows, which the pre-quantized-LHS GEMM reads as they
    are and the experts row-pad with ``pad_fp8_rows``. ``gather_block_size``
    is the dispatcher's requested row block (``roe_gather_block_size``);
    clamp it to what the kernel's VMEM allows for this wire format.
    """
    # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
        _roe_gather_fwd,
        roe_gather_out_2d,
        safe_gather_block_size,
    )
    # pylint: enable=g-import-not-at-top

    block = min(
        safe_gather_block_size(
            hidden_dim=hidden_dim,
            itemsize=1,
            requested_block_size=gather_block_size,
            out_2d=roe_gather_out_2d(cap, 1, zero_pad_tail),
        ),
        cap,
    )
    return _roe_gather_fwd(
        wire_all.contiguous(),
        token_ids_sorted_cap,
        start_count_2,
        cap,
        block,
        zero_pad_tail,
    )

  def gather_bwd(
      self,
      grad_routed_RD: torch.Tensor,
      args: RoEGatherBwdArgs,
  ) -> torch.Tensor:
    """Reduces the routed rows' gradient into the gathered token layout.

    ``grad_routed_RD`` is the contiguous BF16 ``[cap, D]`` gradient of the
    routed rows. It is not called when nothing downstream produced one (the
    gather does not materialize zero gradients). Returns the
    ``[G, D]`` (or ``[G, D // 128, 128]``) gradient of the all-gathered
    tokens, reshaped to the carrier's shape and EP reduce-scattered.

    Replace it to swap in a different gather-reduce kernel. A fused
    token-order dX path that skips this reduce altogether would also need to
    pass the token carrier to the experts and allow ``None`` here once that
    wiring lands.
    """
    # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
        _roe_gather_bwd,
    )
    # pylint: enable=g-import-not-at-top

    return _roe_gather_bwd(
        grad_routed_RD,
        args.start_count_2,
        args.src_rows,
        args.tokens,
        args.blocks,
        args.num_indices,
        args.num_out_tokens,
        args.top_k,
        args.reduce_block_size,
        args.out_3d,
    )


class _RoEQuantizedSortGather(torch.autograd.Function):
  """FP8 RoE token gather in forward; BF16 gather-reduce in backward.

  ``x_all_q`` (the wire rows of ``token_gather.all_gather``, by default
  ``float8_e4m3fn``) and ``x_all_scale_G`` (FP32) are non-differentiable;
  ``token_gather.gather_rows`` turns them into the routed rows, which stay
  ``float8_e4m3fn``. The routed ``lhs_carrier`` (BF16 ``[cap, D]``) is a
  zero-stride expanded scalar, like ``x_grad_carrier``: the
  pre-quantized-LHS FP8 grouped matmul never reads it, so it needs no
  storage, and it carries BF16 ``dInput`` back into
  ``token_gather.gather_bwd`` (by default ``_roe_gather_bwd``). The
  resulting gathered-layout gradient goes to ``x_grad_carrier`` (from
  ``_EpGradReduceScatterCarrier``), whose backward runs the EP reduce-scatter.
  """

  @staticmethod
  def forward(
      ctx,
      x_grad_carrier: torch.Tensor,
      x_all_q: torch.Tensor,
      x_all_scale_G: torch.Tensor,
      token_ids_sorted_cap: torch.Tensor,
      start_count_2: torch.Tensor,
      src_rows: torch.Tensor,
      tokens: torch.Tensor,
      blocks: torch.Tensor,
      token_gather: RoEFp8TokenGather,
      cap: int,
      top_k: int,
      gather_block_size: int,
      reduce_block_size: int,
      zero_pad_tail: bool,
      bwd_out_3d: bool,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden_dim = math.prod(x_grad_carrier.shape[1:])
    routed_q = token_gather.gather_rows(
        x_all_q,
        token_ids_sorted_cap,
        start_count_2,
        cap=cap,
        hidden_dim=hidden_dim,
        gather_block_size=gather_block_size,
        zero_pad_tail=zero_pad_tail,
    )
    routed_scale = _gather_roe_token_scales(
        x_all_scale_G, token_ids_sorted_cap, start_count_2
    )
    lhs_carrier = x_grad_carrier.new_zeros(()).expand(cap, hidden_dim)
    ctx.mark_non_differentiable(routed_q, routed_scale)
    # Autograd would otherwise hand backward zero gradients for the
    # non-differentiable FP8 rows, and torch_tpu cannot build FP8 zeros.
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(start_count_2, src_rows, tokens, blocks)
    ctx.num_indices = token_ids_sorted_cap.shape[0]
    ctx.num_out_tokens = x_all_q.shape[0]
    ctx.top_k = top_k
    ctx.reduce_block_size = reduce_block_size
    ctx.bwd_out_3d = bwd_out_3d
    ctx.carrier_shape = x_grad_carrier.shape
    ctx.token_gather = token_gather
    return lhs_carrier, routed_q, routed_scale

  @staticmethod
  @once_differentiable
  def backward(ctx, grad_routed_RD, _unused_q, _unused_scale):
    if grad_routed_RD is None or not ctx.needs_input_grad[0]:
      return (None,) * 15
    start_count_2, src_rows, tokens, blocks = ctx.saved_tensors
    grad_x_all = ctx.token_gather.gather_bwd(
        grad_routed_RD.contiguous(),
        RoEGatherBwdArgs(
            start_count_2=start_count_2,
            src_rows=src_rows,
            tokens=tokens,
            blocks=blocks,
            num_indices=ctx.num_indices,
            num_out_tokens=ctx.num_out_tokens,
            top_k=ctx.top_k,
            reduce_block_size=ctx.reduce_block_size,
            out_3d=ctx.bwd_out_3d,
        ),
    )
    return (grad_x_all.reshape(ctx.carrier_shape),) + (None,) * 14


class _EpGradReduceScatterCarrier(torch.autograd.Function):
  """Storage-free ``[ep * T, ...]`` stand-in whose backward reduce-scatters.

  Forward returns a zero-stride expanded scalar with the all-gathered shape:
  nothing is gathered or materialized, since the FP8 tokens travel separately.
  Its gradient, the gathered-layout BF16 ``dInput``, is reduce-scattered back
  to ``operand``'s rank-local rows. The reduce-scatter therefore runs where the
  carrier's gradient is tied (the MoE pipeline's backward barrier for the
  dispatch stage) rather than inside the gather kernel's backward.
  """

  @staticmethod
  def forward(ctx, operand: torch.Tensor, ep_mesh, pg) -> torch.Tensor:
    ctx.set_materialize_grads(False)
    ctx.ep_mesh = ep_mesh
    ctx.pg = pg
    ep_size = ep_mesh.size() if ep_mesh is not None else 1
    shape = (ep_size * operand.shape[0], *operand.shape[1:])
    return operand.new_zeros(()).expand(shape)

  @staticmethod
  @once_differentiable
  def backward(ctx, grad_out: torch.Tensor | None):
    if grad_out is None or not ctx.needs_input_grad[0]:
      return None, None, None
    grad_in = _ep_reduce_scatter_sum_impl(grad_out, ctx.ep_mesh, ctx.pg)
    return grad_in, None, None


def _gather_roe_token_scales(
    x_all_scale_G: torch.Tensor,
    token_ids_sorted_cap: torch.Tensor,
    start_count_2: torch.Tensor,
) -> torch.Tensor:
  """Gathers per-token FP32 scales ``[G]`` into ``[cap, 1]``, zero past count."""
  cap = token_ids_sorted_cap.shape[0]
  g = x_all_scale_G.shape[0]
  if cap == 0 or g == 0:
    return x_all_scale_G.new_zeros((cap, 1), dtype=torch.float32)
  with torch.no_grad():
    valid = (
        torch.arange(cap, dtype=torch.int32, device=x_all_scale_G.device)
        < start_count_2[1]
    )
    safe_ids = token_ids_sorted_cap.clamp(0, g - 1)
    scales = x_all_scale_G.float()[safe_ids]
    return torch.where(valid, scales, scales.new_zeros(())).unsqueeze(-1)


class _EpAllGather(torch.autograd.Function):
  """Differentiable EP ``all_gather(dim=0)`` with ``reduce_scatter(sum, dim=0)`` VJP."""

  @staticmethod
  def forward(ctx, operand: torch.Tensor, ep_mesh, pg) -> torch.Tensor:
    ctx.set_materialize_grads(False)
    ctx.ep_mesh = ep_mesh
    ctx.pg = pg
    return _ep_all_gather_impl(operand, ep_mesh, pg)

  @staticmethod
  @once_differentiable
  def backward(ctx, grad_out: torch.Tensor | None):
    if grad_out is None or not ctx.needs_input_grad[0]:
      return None, None, None
    grad_in = _ep_reduce_scatter_sum_impl(grad_out, ctx.ep_mesh, ctx.pg)
    return grad_in, None, None


# `roe_fuse_routing_into_token_ag`: each rank's tokens plus its routing rows
# are a multiple of this many rows (the BF16 `(16, 128)` tile of 2D tokens).
_ROUTING_ROWS_ALIGN = 16
# Bits of routing data per 16-bit word of the routing rows. Each word is
# written as a normal BF16 number in +-[2**-15, 2): sign = bit 11, exponent
# field = 112 + bits 10..7, mantissa = bits 6..0. A word is therefore never a
# subnormal, zero, infinity or NaN, so it survives anything that treats the
# BF16 token buffer as floating point (a BF16 -> FP32 -> BF16 round trip,
# flush-to-zero, NaN canonicalization), not only pure data movement.
_ROUTING_WORD_BITS = 12
_ROUTING_WORD_BASE = 0x3800  # Exponent field 112: 2**-15.


def _routing_score_fields(scores_dtype: torch.dtype) -> int:
  """12-bit fields per routing score: 3 for 32-bit scores, 2 for 16-bit."""
  itemsize = torch.empty((), dtype=scores_dtype).element_size()
  if itemsize not in (2, 4):
    raise ValueError(
        f"routing rows hold 16-bit or 32-bit scores, got {scores_dtype}"
    )
  return -(-itemsize * 8 // _ROUTING_WORD_BITS)


def _routing_slab_rows(num_tokens: int, top_k: int, row_elems: int) -> int:
  """Token-shaped rows of one field's slab: ``T * K`` words, rounded up."""
  return -(-num_tokens * top_k // row_elems)


def roe_routing_pad_rows(
    num_tokens: int, row_elems: int, top_k: int, scores_dtype: torch.dtype
) -> int:
  """Token-shaped rows that ``pack_routing_rows`` needs for ``num_tokens``.

  One slab of ``_routing_slab_rows`` rows per 12-bit field (the score's
  fields and the id), rounded up so the tokens plus these rows are a
  multiple of ``_ROUTING_ROWS_ALIGN`` rows.
  """
  num_fields = _routing_score_fields(scores_dtype) + 1
  rows = num_fields * _routing_slab_rows(num_tokens, top_k, row_elems)
  return rows + (-(num_tokens + rows)) % _ROUTING_ROWS_ALIGN


def _encode_routing_words(v: torch.Tensor) -> torch.Tensor:
  """12-bit values -> int16 bits of normal BF16 numbers (see above)."""
  # Bit 11 becomes the sign: two's complement for the int16 conversion.
  words = ((v & 0x7FF) | _ROUTING_WORD_BASE) - (v & 0x800) * 16
  return words.to(torch.int16)


def _decode_routing_words(w: torch.Tensor) -> torch.Tensor:
  """Inverts ``_encode_routing_words`` (int16 words -> int32 12-bit values)."""
  u = w.to(torch.int32)
  # Bits 10..0 are the low bits; the BF16 sign (bit 15) is bit 11.
  return (u & 0x7FF) | ((u >> 4) & 0x800)


def pack_routing_rows(
    scores_TK: torch.Tensor,
    ids_TK: torch.Tensor,
    num_rows: int,
    row_shape: tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
  """Packs ``[T, K]`` scores and expert ids exactly into token-shaped rows.

  Returns ``[num_rows, *row_shape]`` rows of the 16-bit token ``dtype``,
  field-major: one slab of ``_routing_slab_rows`` rows per 12-bit field (the
  score bits low to high, then the expert id), each slab the ``[T * K]``
  route-major words zero-padded to whole rows, then zero rows. Each word is
  one normal BF16 number (see ``_ROUTING_WORD_BITS``). Every field is a
  lane-dense slab, so neither side builds a small minor dimension of fields.
  Integer ops and same-width bitcasts only; ``unpack_routing_rows`` recovers
  both bit for bit. Expert ids must be below ``2**12``.
  """
  if torch.empty((), dtype=dtype).element_size() != 2:
    raise ValueError(f"routing rows need a 16-bit token dtype, got {dtype}")
  num_tokens, top_k = scores_TK.shape
  scores_M = scores_TK.contiguous().reshape(-1)
  if scores_M.element_size() == 4:
    bits = scores_M.view(torch.int32)
    fields = [bits & 0xFFF, (bits >> 12) & 0xFFF, (bits >> 24) & 0xFF]
  elif scores_M.element_size() == 2:
    bits = scores_M.view(torch.int16).to(torch.int32) & 0xFFFF
    fields = [bits & 0xFFF, bits >> 12]
  else:
    raise ValueError(
        f"routing rows hold 16-bit or 32-bit scores, got {scores_M.dtype}"
    )
  fields.append(ids_TK.reshape(-1).to(torch.int32))
  row_elems = math.prod(row_shape)
  slab_rows = _routing_slab_rows(num_tokens, top_k, row_elems)
  used_rows = len(fields) * slab_rows
  if used_rows > num_rows:
    raise ValueError(
        f"{len(fields)} routing slabs of {slab_rows} rows do not fit"
        f" {num_rows} rows"
    )
  words = _encode_routing_words(torch.stack(fields))  # [fields, T * K]
  words = F.pad(words, (0, slab_rows * row_elems - num_tokens * top_k))
  words = F.pad(words.reshape(-1), (0, (num_rows - used_rows) * row_elems))
  return words.view(dtype).reshape(num_rows, *row_shape)


def unpack_routing_rows(
    rows: torch.Tensor,
    *,
    num_tokens: int,
    top_k: int,
    scores_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Inverts ``pack_routing_rows`` for every rank's rows.

  ``rows`` is ``[ep_size, num_rows, *row_shape]``: rank ``r``'s routing rows
  for its ``num_tokens`` tokens. Returns the ``[ep_size * num_tokens, top_k]``
  scores in ``scores_dtype`` and int32 expert ids, rank-major like an EP
  all-gather. Each field's slab is sliced off ``rows`` and decoded in the
  rows' own lane-dense shape; only the decoded scores and ids are reshaped
  to ``[G, K]``. The ids are computed in the ``moe.routing`` region, as the
  ids all-gather they replace.
  """
  ep_size = rows.shape[0]
  row_elems = math.prod(rows.shape[2:])
  num_fields = _routing_score_fields(scores_dtype) + 1
  slab_rows = _routing_slab_rows(num_tokens, top_k, row_elems)
  words = rows.view(torch.int16)

  def field(f: int) -> torch.Tensor:
    return _decode_routing_words(words[:, f * slab_rows : (f + 1) * slab_rows])

  def to_GK(t: torch.Tensor) -> torch.Tensor:
    t = t.reshape(ep_size, slab_rows * row_elems)
    if slab_rows * row_elems != num_tokens * top_k:
      t = t[:, : num_tokens * top_k]
    return t.reshape(ep_size * num_tokens, top_k)

  if num_fields == 4:
    # The top field is the score's sign and exponent byte; as a signed byte,
    # the sum below stays inside int32.
    top = field(2)
    top = top - ((top & 0x80) << 1)
    bits = field(0) + field(1) * 0x1000 + top * 0x1000000
    scores = to_GK(bits.view(scores_dtype))
  else:
    top = field(1)
    top = top - ((top & 0x8) << 1)
    bits = (field(0) + top * 0x1000).to(torch.int16)
    scores = to_GK(bits.view(scores_dtype))
  with annotate_region(MOE_ROUTING):
    ids = to_GK(field(num_fields - 1))
  return scores, ids


class _EpAllGatherWithRouting(torch.autograd.Function):
  """One EP ``all_gather(dim=0)`` of tokens plus their routing scores and ids.

  Appends ``num_pad_rows`` routing rows (``pack_routing_rows`` of
  ``scores_TK`` and ``ids_TK``) to the 16-bit tokens ``operand``
  (``[T, *row]``) and all-gathers the ``[T + num_pad_rows, *row]`` result
  once. Returns:

  - the gathered ``[ep_size * (T + num_pad_rows), *row]`` buffer: rank ``r``'s
    tokens are rows ``r * (T + num_pad_rows) + [0, T)``, followed by its
    routing rows;
  - the gathered ``[G, K]`` scores and int32 ``[G, K]`` ids, bit-identical to
    separate all-gathers of ``scores_TK`` and ``ids_TK``.

  Backward reduce-scatters the buffer's gradient and keeps this rank's token
  rows, and reduce-scatters the scores' gradient on its own (in the scores'
  dtype), as the separate all-gathers' backward did.
  """

  @staticmethod
  def forward(
      ctx,
      operand: torch.Tensor,
      scores_TK: torch.Tensor,
      ids_TK: torch.Tensor,
      num_pad_rows: int,
      ep_mesh,
      pg,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ctx.set_materialize_grads(False)
    ctx.ep_mesh = ep_mesh
    ctx.pg = pg
    num_tokens = operand.shape[0]
    ctx.num_tokens = num_tokens
    row_shape = tuple(operand.shape[1:])
    routing_rows = pack_routing_rows(
        scores_TK.detach(), ids_TK.detach(), num_pad_rows, row_shape,
        operand.dtype,
    )
    payload = torch.cat([operand.detach(), routing_rows], dim=0)
    gathered = _ep_all_gather_impl(payload, ep_mesh, pg)
    rows_per_rank = num_tokens + num_pad_rows
    ep_size = gathered.shape[0] // rows_per_rank
    # Splitting the major dim is free; only the routing rows are copied.
    scores_all, ids_all = unpack_routing_rows(
        gathered.view(ep_size, rows_per_rank, *row_shape)[:, num_tokens:],
        num_tokens=num_tokens,
        top_k=scores_TK.shape[-1],
        scores_dtype=scores_TK.dtype,
    )
    ctx.mark_non_differentiable(ids_all)
    return gathered, scores_all, ids_all

  @staticmethod
  @once_differentiable
  def backward(
      ctx,
      grad_gathered: torch.Tensor | None,
      grad_scores_all: torch.Tensor | None,
      _grad_ids_all: torch.Tensor | None,
  ):
    grad_x = None
    grad_scores = None
    if grad_gathered is not None and ctx.needs_input_grad[0]:
      grad_x = _ep_reduce_scatter_sum_impl(grad_gathered, ctx.ep_mesh, ctx.pg)
      grad_x = grad_x[: ctx.num_tokens]
    if grad_scores_all is not None and ctx.needs_input_grad[1]:
      grad_scores = _ep_reduce_scatter_sum_impl(
          grad_scores_all, ctx.ep_mesh, ctx.pg
      )
    return grad_x, grad_scores, None, None, None, None


_PRESORT_ALIGN = 256


def roe_presort_routing_pad_rows(
    num_tokens: int,
    row_elems: int,
    top_k: int,
    ep_size: int,
    scores_dtype: torch.dtype,
) -> int:
  """Token-shaped rows needed by ``pack_presorted_routing_rows``."""
  scores_itemsize = torch.empty((), dtype=scores_dtype).element_size()
  if scores_itemsize not in (2, 4):
    raise ValueError(
        f"presort routing holds 16-bit or 32-bit scores, got {scores_dtype}"
    )
  n_local = num_tokens * top_k
  if n_local >= (1 << 24):
    raise ValueError(
        f"presort routing supports < 2**24 local slots per rank, got {n_local}"
    )
  extra_pos_slab = n_local > (1 << 16)
  score_slabs = 3 if scores_itemsize == 4 else 2
  num_slabs = score_slabs + (2 if extra_pos_slab else 1) + 1
  slab_rows = max(1, -(-n_local // row_elems))
  if (slab_rows * row_elems) % _PRESORT_ALIGN != 0:
    row_mult = _PRESORT_ALIGN // math.gcd(row_elems, _PRESORT_ALIGN)
    slab_rows = -(-slab_rows // row_mult) * row_mult
  off_rows = -(-(2 * (ep_size + 1)) // row_elems)
  used_rows = num_slabs * slab_rows + off_rows
  return used_rows + (-(num_tokens + used_rows)) % _ROUTING_ROWS_ALIGN


def pack_presorted_routing_rows(
    scores_TK: torch.Tensor,
    ids_TK: torch.Tensor,
    num_rows: int,
    row_shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    num_experts: int,
    ep_size: int,
) -> torch.Tensor:
  """Pure-PyTorch pre-AG local sort + 12-bit normal-BF16 pack (CPU reference).

  Matches ``ragged_gather_tc.roe_presort_and_pack_routing`` bit for bit.
  """
  if torch.empty((), dtype=dtype).element_size() != 2:
    raise ValueError(f"routing rows need a 16-bit token dtype, got {dtype}")
  num_tokens, top_k = scores_TK.shape
  n_local = num_tokens * top_k
  row_elems = math.prod(row_shape)
  e_local = num_experts // ep_size
  scores_itemsize = scores_TK.element_size()
  extra_pos_slab = n_local > (1 << 16)
  score_slabs = 3 if scores_itemsize == 4 else 2
  num_slabs = score_slabs + (2 if extra_pos_slab else 1) + 1
  slab_rows = max(1, -(-n_local // row_elems))
  if (slab_rows * row_elems) % _PRESORT_ALIGN != 0:
    row_mult = _PRESORT_ALIGN // math.gcd(row_elems, _PRESORT_ALIGN)
    slab_rows = -(-slab_rows // row_mult) * row_mult
  slab_elems = slab_rows * row_elems
  off_rows = -(-(2 * (ep_size + 1)) // row_elems)
  used_rows = num_slabs * slab_rows + off_rows
  if used_rows > num_rows:
    raise ValueError(
        f"presort routing needs {used_rows} rows, got {num_rows}"
    )

  ids_N = ids_TK.reshape(-1).to(torch.int32).clamp(max=num_experts)
  scores_N = scores_TK.contiguous().reshape(-1)
  sorted_pos_N = torch.argsort(ids_N, stable=True).to(torch.int32)
  sorted_ids_N = ids_N[sorted_pos_N.long()]
  sorted_scores_N = scores_N[sorted_pos_N.long()]

  buckets = torch.div(sorted_ids_N, e_local, rounding_mode="floor")
  queries = torch.arange(ep_size + 1, device=ids_N.device, dtype=torch.int32)
  ep_offsets = torch.searchsorted(buckets, queries, side="left").to(torch.int32)

  if scores_itemsize == 4:
    bits = sorted_scores_N.view(torch.int32)
    f0 = bits & 0xFFF
    f1 = (bits >> 12) & 0xFFF
    if extra_pos_slab:
      fields = [
          f0,
          f1,
          (bits >> 24) & 0xFF,
          sorted_pos_N & 0xFFF,
          (sorted_pos_N >> 12) & 0xFFF,
          sorted_ids_N & 0xFFF,
      ]
    else:
      fields = [
          f0,
          f1,
          ((bits >> 24) & 0xFF) | (((sorted_pos_N >> 12) & 0xF) << 8),
          sorted_pos_N & 0xFFF,
          sorted_ids_N & 0xFFF,
      ]
  elif scores_itemsize == 2:
    bits = sorted_scores_N.view(torch.int16).to(torch.int32) & 0xFFFF
    f0 = bits & 0xFFF
    if extra_pos_slab:
      fields = [
          f0,
          (bits >> 12) & 0xF,
          sorted_pos_N & 0xFFF,
          (sorted_pos_N >> 12) & 0xFFF,
          sorted_ids_N & 0xFFF,
      ]
    else:
      fields = [
          f0,
          ((bits >> 12) & 0xF) | (((sorted_pos_N >> 12) & 0xF) << 4),
          sorted_pos_N & 0xFFF,
          sorted_ids_N & 0xFFF,
      ]
  else:
    raise ValueError(
        f"presort routing holds 16-bit or 32-bit scores, got {scores_N.dtype}"
    )

  words = _encode_routing_words(torch.stack(fields))
  if slab_elems != n_local:
    words = F.pad(words, (0, slab_elems - n_local))
  words_flat = words.reshape(-1)
  off_words = _encode_routing_words(
      torch.stack(
          [ep_offsets & 0xFFF, (ep_offsets >> 12) & 0xFFF], dim=1
      ).reshape(-1)
  )
  off_padded = F.pad(off_words, (0, off_rows * row_elems - off_words.numel()))
  tail_elems = (num_rows - used_rows) * row_elems
  if tail_elems > 0:
    all_words = torch.cat(
        [words_flat, off_padded, words_flat.new_zeros(tail_elems)]
    )
  else:
    all_words = torch.cat([words_flat, off_padded])
  return all_words.view(dtype).reshape(num_rows, *row_shape)


class _EpAllGatherWithPresortedRouting(torch.autograd.Function):
  """One EP ``all_gather(dim=0)`` of tokens plus rank-locally pre-sorted routing.

  Before the all-gather, each rank sorts its own ``T * K`` slots by expert id
  and packs ``(sorted_scores, sorted_pos, sorted_ids, ep_offsets)`` into
  ``num_pad_rows`` normal-BF16 rows appended to ``operand``. Returns:

  - ``gathered``: ``[ep_size * (T + num_pad_rows), *row_shape]`` buffer.
  - ``scores_all_carrier``: storage-free ``[ep_size * T, K]`` expanded zero
    carrier carrying ``grad_scores_all`` back to ``scores_TK`` via EP
    reduce-scatter (``roe_compute_routing_presorted`` decodes only this rank's
    local scores directly into ``window_scores_cap``).
  - ``routing_rows_all``: non-differentiable ``[ep_size, num_pad_rows, *row]``
    slice of ``gathered`` passed straight to ``roe_compute_routing_presorted``.
  """

  @staticmethod
  def forward(
      ctx,
      operand: torch.Tensor,
      scores_TK: torch.Tensor,
      ids_TK: torch.Tensor,
      num_pad_rows: int,
      num_experts: int,
      ep_size: int,
      ep_mesh,
      pg,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ctx.set_materialize_grads(False)
    ctx.ep_mesh = ep_mesh
    ctx.pg = pg
    num_tokens = operand.shape[0]
    ctx.num_tokens = num_tokens
    row_shape = tuple(operand.shape[1:])
    # Annotate the rank-local presort+pack as `moe.routing` (matching
    # `unpack_routing_rows` in `_EpAllGatherWithRouting`) so scan remat
    # configs requesting `save_regions=("moe.routing", ...)` match cleanly.
    with annotate_region(MOE_ROUTING):
      if operand.device.type == "tpu":
        # pylint: disable=g-import-not-at-top
        from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
            roe_presort_and_pack_routing,
        )
        # pylint: enable=g-import-not-at-top

        routing_rows = roe_presort_and_pack_routing(
            ids_TK.detach(),
            scores_TK.detach(),
            num_experts=num_experts,
            ep_size=ep_size,
            num_pad_rows=num_pad_rows,
            row_shape=row_shape,
            dtype=operand.dtype,
        )
      else:
        routing_rows = pack_presorted_routing_rows(
            scores_TK.detach(),
            ids_TK.detach(),
            num_pad_rows,
            row_shape,
            operand.dtype,
            num_experts=num_experts,
            ep_size=ep_size,
        )
    payload = torch.cat([operand.detach(), routing_rows], dim=0)
    gathered = _ep_all_gather_impl(payload, ep_mesh, pg)
    rows_per_rank = num_tokens + num_pad_rows
    gathered_ep = gathered.shape[0] // rows_per_rank
    # Materialize a fresh contiguous copy (non-aliasing with `gathered`) so
    # `mark_non_differentiable` holds on this floating-point slice and
    # `roe_compute_routing_presorted` receives contiguous routing rows.
    routing_rows_all = (
        gathered.view(gathered_ep, rows_per_rank, *row_shape)[:, num_tokens:]
        .detach()
        .clone(memory_format=torch.contiguous_format)
    )
    scores_all_carrier = scores_TK.new_zeros(()).expand(
        gathered_ep * num_tokens, scores_TK.shape[-1]
    )
    ctx.mark_non_differentiable(routing_rows_all)
    return gathered, scores_all_carrier, routing_rows_all

  @staticmethod
  @once_differentiable
  def backward(
      ctx,
      grad_gathered: torch.Tensor | None,
      grad_scores_all: torch.Tensor | None,
      _grad_routing_rows: torch.Tensor | None,
  ):
    grad_x = None
    grad_scores = None
    if grad_gathered is not None and ctx.needs_input_grad[0]:
      grad_x = _ep_reduce_scatter_sum_impl(grad_gathered, ctx.ep_mesh, ctx.pg)
      grad_x = grad_x[: ctx.num_tokens]
    if grad_scores_all is not None and ctx.needs_input_grad[1]:
      grad_scores = _ep_reduce_scatter_sum_impl(
          grad_scores_all, ctx.ep_mesh, ctx.pg
      )
    return grad_x, grad_scores, None, None, None, None, None, None


class _EpReduceScatter(torch.autograd.Function):
  """Differentiable EP ``reduce_scatter(sum, dim=0)`` with ``all_gather(dim=0)`` VJP."""

  @staticmethod
  def forward(ctx, operand: torch.Tensor, ep_mesh, pg) -> torch.Tensor:
    ctx.set_materialize_grads(False)
    ctx.ep_mesh = ep_mesh
    ctx.pg = pg
    return _ep_reduce_scatter_sum_impl(operand, ep_mesh, pg)

  @staticmethod
  @once_differentiable
  def backward(ctx, grad_out: torch.Tensor | None):
    if grad_out is None or not ctx.needs_input_grad[0]:
      return None, None, None
    grad_in = _ep_all_gather_impl(grad_out, ctx.ep_mesh, ctx.pg)
    return grad_in, None, None


def _receive_buffer(
    src: torch.Tensor, output_rows: int, uninitialized: bool
) -> torch.Tensor:
  """The ragged all-to-all's output buffer; rows nobody sends keep its values.

  ``uninitialized`` is for buffers whose unwritten rows no consumer reads. On
  TPU it skips the full-buffer fill: ``new_zeros`` and torch_tpu's
  ``new_empty`` (a NaN fill) both write every row of what is, for the dropless
  dispatch, an ``ep_size`` times oversized buffer. Off TPU the eager reference
  keeps zeros.
  """
  shape = (output_rows, *src.shape[1:])
  if not uninitialized:
    return src.new_zeros(shape)
  if src.device.type == "tpu" and output_rows > 0:
    # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels.empty_rows import empty_rows

    return empty_rows(src, output_rows)
  return src.new_zeros(shape)


def _ragged_all_to_all_impl(
    operand: torch.Tensor,
    output_rows: int,
    input_offsets: torch.Tensor,
    send_sizes: torch.Tensor,
    output_offsets: torch.Tensor,
    recv_sizes: torch.Tensor,
    ep_mesh,
    pg,
    uninitialized_output: bool = False,
) -> torch.Tensor:
  """Executes a functional ragged all-to-all without built-in autograd syncs.

  ``torch.tpu.ops.ragged_all_to_all``'s C++ autograd kernel checks
  ``operand.requires_grad()`` and issues eager ``pg->alltoall_base`` calls on
  the offset vectors, which cannot be traced by ``TpuGraphTrainer``'s
  ``make_fx`` + ``FakeTensorMode`` path. Passing ``operand.detach()`` inside our
  custom ``_RaggedAllToAll`` ``autograd.Function`` bypasses that branch while
  preserving exact precomputed backward offsets.

  Rows of the output that no rank sends are zero, or undefined with
  ``uninitialized_output`` (see ``_receive_buffer``).
  """
  src = operand.detach().contiguous()
  output = _receive_buffer(src, output_rows, uninitialized_output)
  if src.shape[0] == 0 or output_rows == 0:
    return output

  if src.device.type == "tpu":
    if pg is None or not hasattr(pg, "group_name"):
      raise RuntimeError(
          "ragged_all_to_all on TPU needs an EP process group with a"
          f" group_name; got pg={pg!r}"
      )
    return torch.tpu.ops.ragged_all_to_all(
        src,
        output,
        input_offsets,
        send_sizes,
        output_offsets,
        recv_sizes,
        pg.group_name,
    )

  # Off TPU: a slow eager reference built from all-gathers, for CPU/gloo tests.
  if ep_mesh is not None and not _is_tracing(src):
    ep_size = ep_mesh.size()
    if ep_size <= 1:
      num_updates = input_offsets.numel()
      for k in range(num_updates):
        sz = int(send_sizes[k].item())
        if sz > 0:
          in_off = int(input_offsets[k].item())
          out_off = int(output_offsets[k].item())
          output[out_off : out_off + sz] = src[in_off : in_off + sz]
      return output
    if pg is not None:
      in_rows_t = torch.tensor(
          [src.shape[0]], dtype=torch.int64, device=src.device
      )
      all_in_rows = _wait(
          all_gather_single(in_rows_t, gather_dim=0, group=ep_mesh)
      )
      max_in_rows = int(all_in_rows.max().item())
      if src.shape[0] < max_in_rows:
        pad_src = src.new_zeros((max_in_rows, *src.shape[1:]))
        pad_src[: src.shape[0]] = src
      else:
        pad_src = src
      gathered_src = _wait(
          all_gather_single(pad_src, gather_dim=0, group=ep_mesh)
      ).view(ep_size, max_in_rows, *src.shape[1:])

      meta_local = torch.stack(
          [
              input_offsets.to(torch.int64),
              send_sizes.to(torch.int64),
              output_offsets.to(torch.int64),
          ],
          dim=0,
      ).contiguous()
      gathered_meta = _wait(
          all_gather_single(meta_local, gather_dim=0, group=ep_mesh)
      ).view(ep_size, 3, -1)

      num_blocks = input_offsets.numel()
      updates_per_peer = num_blocks // ep_size
      local_rank = ep_mesh.get_local_rank()
      for src_rank in range(ep_size):
        for k in range(updates_per_peer):
          b = local_rank * updates_per_peer + k
          sz = int(gathered_meta[src_rank, 1, b].item())
          if sz > 0:
            in_off = int(gathered_meta[src_rank, 0, b].item())
            out_off = int(gathered_meta[src_rank, 2, b].item())
            output[out_off : out_off + sz] = gathered_src[
                src_rank, in_off : in_off + sz
            ]
      return output

  # Tracing (make_fx / Dynamo) off TPU, or no process group: there is no
  # traceable exchange here, and returning the zero-initialized buffer would
  # silently zero the MoE output and gradients.
  raise NotImplementedError(
      "Dropless EP ragged_all_to_all needs a TPU process group with"
      " `group_name` when traced; off TPU it only runs eagerly with an EP mesh"
      f" (device={src.device.type}, pg={pg!r}, ep_mesh={ep_mesh!r})."
  )


class _RaggedAllToAll(torch.autograd.Function):
  """Differentiable ragged all-to-all with precomputed adjoint offsets."""

  @staticmethod
  def forward(
      ctx,
      operand: torch.Tensor,
      output_rows: int,
      fwd_input_offsets: torch.Tensor,
      fwd_send_sizes: torch.Tensor,
      fwd_output_offsets: torch.Tensor,
      fwd_recv_sizes: torch.Tensor,
      bwd_input_offsets: torch.Tensor,
      bwd_send_sizes: torch.Tensor,
      bwd_output_offsets: torch.Tensor,
      bwd_recv_sizes: torch.Tensor,
      ep_mesh,
      pg,
      fwd_uninitialized_output: bool = False,
      bwd_uninitialized_output: bool = False,
  ) -> torch.Tensor:
    ctx.set_materialize_grads(False)
    ctx.operand_rows = operand.shape[0]
    ctx.ep_mesh = ep_mesh
    ctx.pg = pg
    ctx.bwd_uninitialized_output = bwd_uninitialized_output
    ctx.save_for_backward(
        bwd_input_offsets,
        bwd_send_sizes,
        bwd_output_offsets,
        bwd_recv_sizes,
    )
    return _ragged_all_to_all_impl(
        operand,
        output_rows,
        fwd_input_offsets,
        fwd_send_sizes,
        fwd_output_offsets,
        fwd_recv_sizes,
        ep_mesh,
        pg,
        fwd_uninitialized_output,
    )

  @staticmethod
  @once_differentiable
  def backward(ctx, grad_out: torch.Tensor | None):
    if grad_out is None or not ctx.needs_input_grad[0]:
      return (None,) * 14
    (
        bwd_input_offsets,
        bwd_send_sizes,
        bwd_output_offsets,
        bwd_recv_sizes,
    ) = ctx.saved_tensors
    grad_operand = _ragged_all_to_all_impl(
        grad_out,
        ctx.operand_rows,
        bwd_input_offsets,
        bwd_send_sizes,
        bwd_output_offsets,
        bwd_recv_sizes,
        ctx.ep_mesh,
        ctx.pg,
        ctx.bwd_uninitialized_output,
    )
    return (grad_operand,) + (None,) * 13


# Rows of one TPU `(8, 128)` memory tile of a `[rows, D]` BF16 or FP32 tensor:
# the all-to-all unit of `ragged_3d_tokens`.
_RAGGED_TILE_ROWS = 8


def _tile_padded_rows(num_rows: int, num_experts: int, tile: int) -> int:
  """Static rows of the padded copy: every expert segment may grow by ``tile - 1``."""
  return -(-(num_rows + (tile - 1) * num_experts) // tile) * tile


# Automatic `ragged_3d_tokens` turns on only while the worst-case padding,
# `(tile - 1) * num_experts` rows, is at most this fraction of the routed rows.
# The send, receive and expert buffers and the grouped matmuls all grow by that
# fraction. DeepSeek-V3 (256 experts, 16384 routed rows per chunk) pads 10.9%;
# Qwen3.5-397B (512 experts, 10240 routed rows per chunk) would pad 35% and
# its compiled program no longer fits in HBM.
_RAGGED_3D_AUTO_MAX_PADDING = 0.125


def _ragged_3d_padding_fits(num_rows: int, num_experts: int) -> bool:
  """Whether automatic ``ragged_3d_tokens`` accepts this buffer's padding."""
  worst_case_padding = (_RAGGED_TILE_ROWS - 1) * num_experts
  return worst_case_padding <= _RAGGED_3D_AUTO_MAX_PADDING * num_rows


def _tile_padding_maps(
    counts_E: torch.Tensor, num_rows: int, padded_rows: int, tile: int
) -> tuple[torch.Tensor, torch.Tensor]:
  """Index maps between expert-sorted rows and their tile-aligned copy.

  In the copy, expert ``e``'s ``counts_E[e]`` rows start on a multiple of
  ``tile`` and are followed by zero rows up to the next multiple. Returns
  ``pos_N`` (each row's position in the copy) and ``src_P`` (each copy row's
  source row, or ``num_rows`` for a zero row). Both directions are gathers,
  so neither pass scatters. Sums over ``[rows, E]`` comparisons instead of
  ``searchsorted`` keep the lowering to plain elementwise ops.
  """
  num_experts = counts_E.numel()
  counts = counts_E.reshape(-1).to(torch.int64)
  padded = (counts + (tile - 1)) // tile * tile
  ends = int_cumsum(counts, -1, dtype=torch.int64)
  starts = ends - counts
  padded_ends = int_cumsum(padded, -1, dtype=torch.int64)
  padded_starts = padded_ends - padded
  rows_N = torch.arange(num_rows, device=counts.device, dtype=torch.int64)
  expert_N = (rows_N[:, None] >= ends[None, :]).sum(-1).clamp(max=num_experts - 1)
  pos_N = rows_N - starts[expert_N] + padded_starts[expert_N]
  rows_P = torch.arange(padded_rows, device=counts.device, dtype=torch.int64)
  expert_P = (
      (rows_P[:, None] >= padded_ends[None, :]).sum(-1).clamp(max=num_experts - 1)
  )
  within_P = rows_P - padded_starts[expert_P]
  src_P = torch.where(
      within_P < counts[expert_P],
      starts[expert_P] + within_P,
      torch.full_like(within_P, num_rows),
  )
  return pos_N, src_P


def _gather_rows_or_zero(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
  """``x[index]`` where ``index == x.shape[0]`` selects a zero row."""
  zero_row = x.new_zeros((1, *x.shape[1:]))
  return torch.index_select(torch.cat([x, zero_row], dim=0), 0, index)


class _PadRows(torch.autograd.Function):
  """Copies expert-sorted rows into their tile-aligned layout (zero padding).

  The backward gathers each row's gradient back from its padded position.
  """

  @staticmethod
  def forward(ctx, x, src_P, pos_N):
    ctx.save_for_backward(pos_N)
    return _gather_rows_or_zero(x, src_P)

  @staticmethod
  @once_differentiable
  def backward(ctx, grad_P):
    (pos_N,) = ctx.saved_tensors
    return torch.index_select(grad_P, 0, pos_N), None, None


class _UnpadRows(torch.autograd.Function):
  """Inverse of ``_PadRows``: drops the padding rows."""

  @staticmethod
  def forward(ctx, x_P, pos_N, src_P):
    ctx.save_for_backward(src_P)
    return torch.index_select(x_P, 0, pos_N)

  @staticmethod
  @once_differentiable
  def backward(ctx, grad_N):
    (src_P,) = ctx.saved_tensors
    return _gather_rows_or_zero(grad_N, src_P), None, None


def _in_tiles(sizes: torch.Tensor, tile: int) -> torch.Tensor:
  """Row offsets or sizes (all multiples of ``tile``) in units of ``tile``."""
  if tile == 1:
    return sizes
  return torch.div(sizes, tile, rounding_mode="floor")


@dataclass(frozen=True, kw_only=True)
class TpuLocalDispatchMetadata(LocalDispatchMetadata):
  """EP=1 dispatch metadata carrying the cached inverse route permutation."""

  inverse_permutation_N: torch.Tensor | None = None


@dataclass(frozen=True, kw_only=True)
class TpuEpDispatchMetadata:
  """Dispatch metadata shared by the static-shape TPU EP transports.

  ``valid_count`` is the number of routed rows this rank kept in its expert
  buffer and ``dropped_count`` the number ``ep_capacity_factor`` dropped (zero
  when dropless). ``row_scale_R`` carries the routing weight of each buffer
  row for ``scale_before_down_proj``; ``row_scale_applied`` tells combine that
  the experts already applied it.
  """

  token_indices_experts_sorted_N: torch.Tensor
  valid_count: torch.Tensor
  dropped_count: torch.Tensor
  row_scale_R: torch.Tensor | None = None
  row_scale_applied: bool = False
  # ``ep_overflow_mode="chunked"`` only: routing of the routes past the
  # capacity, and the expert weights (with their activation) that combine
  # runs them through before the reduce-scatter (``ep_overflow.py``).
  overflow: EpOverflowRouting | None = None
  overflow_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = (
      None
  )
  overflow_activation: str = "silu"
  # FP32 views (shaped like ``overflow_weights``) of the EP chunk loop's
  # weight gradient accumulators: the TPU tail adds its FP32 weight gradients
  # to them directly instead of rounding them to the weights' dtype first.
  overflow_weight_grad_sinks: (
      tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
  ) = None
  # ``ep_quantize_token_all_gather=True`` only: pre-quantized routed tokens
  # (``float8_e4m3fn [cap, D]``) and their per-row FP32 scales ``[cap, 1]``
  # gathered alongside the FP8 Ring-of-Experts dispatch.
  lhs_q_RD: torch.Tensor | None = None
  lhs_scale_R: torch.Tensor | None = None


@dataclass(frozen=True, kw_only=True)
class TpuRaggedDispatchMetadata(TpuEpDispatchMetadata):
  """Static-shape EP dispatch metadata for ``ragged_all_to_all``."""

  topk_scores_experts_sorted_N: torch.Tensor
  routed_rows: int
  disp_input_offsets: torch.Tensor
  disp_send_sizes: torch.Tensor
  disp_output_offsets: torch.Tensor
  disp_recv_sizes: torch.Tensor
  comb_input_offsets: torch.Tensor
  comb_send_sizes: torch.Tensor
  comb_output_offsets: torch.Tensor
  comb_recv_sizes: torch.Tensor
  # `ep_capacity_factor` cut this rank's expert buffer below the dropless
  # worst case, so routes can be dropped (see `_uninitialized_receive_rows`).
  is_capped: bool = False
  # `ragged_3d_tokens`: rows per all-to-all unit (8, one `(8, 128)` tile of
  # rows) or 1. With 8, every (rank, expert) segment is padded to a multiple
  # of 8 rows: `routed_rows` and the size tensors count padded rows, and
  # `tile_pos_N` / `tile_src_P` map between the `T * top_k` expert-sorted
  # routes and their padded copy (see `_tile_padding_maps`).
  ragged_tile_rows: int = 1
  tile_pos_N: torch.Tensor | None = None
  tile_src_P: torch.Tensor | None = None


@dataclass(frozen=True, kw_only=True)
class TpuRoEDispatchMetadata(TpuEpDispatchMetadata):
  """Ring-of-Experts metadata for the Pallas TensorCore gather/reduce kernels.

  ``token_indices_experts_sorted_N`` holds the global token of each local
  route in expert order, ``scores_flat_M`` the all-gathered routing scores,
  and the remaining tensors the routing tables from ``roe_compute_routing``.
  ``num_global_tokens`` is the all-gathered token buffer's row count:
  ``ep_size * T``, plus each rank's routing rows with
  ``roe_fuse_routing_into_token_ag`` (then the token indices skip those
  rows).
  """

  num_global_tokens: int
  scores_flat_M: torch.Tensor
  window_slot_order_cap: torch.Tensor
  start_count_2: torch.Tensor
  src_rows: torch.Tensor
  tokens: torch.Tensor
  blocks: torch.Tensor
  gather_block_size: int
  reduce_block_size: int
  zero_pad_tail: bool
  # Token layout that dispatch resolved from `roe_3d_tokens`: the all-gathered
  # tokens (and the overflow tail's `x_all_G`) are `[G, D // 128, 128]` when
  # True and `[G, D]` when False. Combine and the overflow tail use the same
  # layout for the partial sum they reduce-scatter. Required (no default) so
  # every constructor states the layout, like the other kernel-layout fields.
  tokens_3d: bool


def _ring_of_experts_unavailable_message(reason: str) -> str:
  return (
      f"ep_transport='ring_of_experts' cannot run: {reason}. Ring-of-Experts"
      " has only the Pallas TensorCore implementation; use"
      " ep_transport='ragged_all_to_all', or 'auto', which picks ragged"
      " all-to-all when Ring-of-Experts cannot run."
  )


class _ScaleRouteWeights(torch.autograd.Function):
  """Scale expert outputs and fuse the FP32 route-score gradient reduction.

  Routes with a zero score (padding under ``MoE.Config.skip_padding_tokens``)
  produce exact zeros and get zero gradients even if their expert rows are
  uninitialized (the grouped matmuls skip the padded tail tiles).
  """

  @staticmethod
  def forward(ctx, routed_output_ND, scores_N):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(routed_output_ND, scores_N)
    nz = scores_N.reshape(-1, 1) != 0
    return torch.where(
        nz, routed_output_ND.float() * scores_N.reshape(-1, 1), 0.0
    ).to(routed_output_ND.dtype)

  @staticmethod
  @once_differentiable
  def backward(ctx, grad_output_ND):
    if grad_output_ND is None:
      return None, None

    routed_output_ND, scores_N = ctx.saved_tensors
    nz = scores_N.reshape(-1, 1) != 0
    grad_routed_output_ND = None
    if ctx.needs_input_grad[0]:
      grad_routed_output_ND = torch.where(
          nz, grad_output_ND.float() * scores_N.reshape(-1, 1), 0.0
      ).to(routed_output_ND.dtype)

    grad_scores_N = None
    if ctx.needs_input_grad[1]:
      # Rows with a zero score give zero score gradients (a real fp32 score
      # that underflows to exactly 0 is treated the same way).
      grad_scores_N = route_score_grad(
          grad_output_ND, torch.where(nz, routed_output_ND, 0.0)
      )
    return grad_routed_output_ND, grad_scores_N


def scale_route_weights(
    routed_output_ND: torch.Tensor,
    scores_N: torch.Tensor,
) -> torch.Tensor:
  """Weight expert outputs while optimizing the supported TPU backward."""
  if routed_output_ND.ndim != 2 or scores_N.ndim != 1:
    raise ValueError("route weighting expects routed[N, D] and scores[N]")
  if routed_output_ND.shape[0] != scores_N.shape[0]:
    raise ValueError(
        "route weighting row count must match score count: "
        f"{routed_output_ND.shape[0]} != {scores_N.shape[0]}"
    )

  # For Qwen's BF16 expert outputs and FP32 normalized scores, save the expert
  # output in BF16 and fuse its conversion, multiplication, and hidden-dimension
  # reduction in dScore. This avoids native autograd's saved FP32 [N, D] tensor
  # and matches the gradient implied by MaxText's FP32 route-weighted combine:
  # https://github.com/AI-Hypercomputer/maxtext/blob/263b8c18e32ed1da4dbb4eb1476c5e3d87b4d9eb/src/maxtext/layers/moe.py#L1044-L1063
  # XLA may reassociate the FP32 reduction, so numerical equivalence is expected,
  # but bitwise identity is not guaranteed. Other dtypes retain native autograd.
  if (
      routed_output_ND.dtype != torch.bfloat16
      or scores_N.dtype != torch.float32
      or routed_output_ND.device.type not in ("cpu", "tpu")
  ):
    return (
        routed_output_ND.float() * scores_N.reshape(-1, 1)
    ).to(routed_output_ND.dtype)
  return _ScaleRouteWeights.apply(routed_output_ND, scores_N)


class _StableGroupedReduce(torch.autograd.Function):
  """Combine a dropless EP=1 route set without collision scatter autograd.

  Local dispatch produces exactly ``top_k`` rows per input token, but those
  rows are in expert-major order. A stable sort by the original token row makes
  them contiguous, after which the forward is a reshape to ``(T, K, D)`` and
  an FP32 sum over ``K``. Stability keeps each token's routes in their original
  expert-major order before the reduction, avoiding another gratuitous change
  in deterministic accumulation order. The derivative is simply
  ``grad_output[index_N]``, so backward saves the one-dimensional row index.

  The upstream deterministic scatter is more general, but its generated VJP
  expanded the row index across the hidden dimension and materialized a
  768-MiB index per layer at the production shape. The native forward had
  already learned a row-scatter lowering; that did not fix this backward
  gather. Saving only ``index_N`` makes the VJP a row gather with no collision.

  We also tried reusing dispatch's inverse permutation, fusing score scaling
  into this function, replacing the gather/reduce with an opaque Pallas op,
  and replacing stable sorts with exact composite keys. Some won isolated
  microbenchmarks, but none produced a material whole-model improvement after
  accounting for metadata, scheduling, or changed accumulation order. This is
  therefore the best measured whole-graph implementation, not a proof that no
  faster formulation exists.
  """

  @staticmethod
  def forward(
      ctx, src_ND, index_N, top_k, inverse_N=None, bf16_combine=False
  ):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(index_N)
    # Opt-in dispatcher options (`reuse_inverse_perm`, `bf16_combine` on
    # `TpuAllToAllTokenDispatcher.Config`) used by the DeepSWE RL recipe: reuse
    # dispatch's inverse permutation (passed as `inverse_N` only when enabled)
    # instead of a second argsort, and sum the top-k routes in BF16. Both
    # change the accumulation order/precision, so they stay off by default.
    if inverse_N is not None:
      permutation_N = inverse_N
    else:
      permutation_N = torch.argsort(index_N, stable=True)
    grouped_TKD = torch.index_select(src_ND, 0, permutation_N).reshape(
        -1, top_k, src_ND.shape[1]
    )
    if bf16_combine and src_ND.dtype == torch.bfloat16:
      return grouped_TKD.sum(dim=1)
    return grouped_TKD.float().sum(dim=1).to(src_ND.dtype)

  @staticmethod
  def backward(ctx, grad_output_TD):
    (index_N,) = ctx.saved_tensors
    grad_src_ND = None
    if grad_output_TD is not None:
      grad_src_ND = torch.index_select(grad_output_TD, 0, index_N)
    return grad_src_ND, None, None, None, None


def stable_grouped_reduce(
    src_ND: torch.Tensor,
    index_N: torch.Tensor,
    top_k: int,
    inverse_N: torch.Tensor | None = None,
    *,
    bf16_combine: bool = False,
) -> torch.Tensor:
  """Reduce fixed-K routes by token with FP32 or BF16 accumulation.

  ``inverse_N``, when given, is used as the token sort instead of an argsort
  of ``index_N``. ``bf16_combine`` sums BF16 routes in BF16 instead of FP32.
  """
  return _StableGroupedReduce.apply(
      src_ND, index_N, top_k, inverse_N, bf16_combine
  )


class _LocalReorder(torch.autograd.Function):
  """Invert the expert permutation instead of scattering repeated rows.

  Forward sorts the flattened ``T * K`` routes by expert and gathers tokens
  and scores into expert-major order. Native autograd sees repeated token rows
  and emits a collision scatter for the token gradient. At the route level,
  however, the expert sort is a permutation: invert it once, gather gradients
  back to token-major order, reshape to ``(T, K, D)``, and sum the fixed ``K``
  copies in FP32. This restores original top-k-slot order rather than the
  expert-major collision order used by the generated backward. Both are
  deterministic, but their different FP32 association explains the observed
  short-prefix gradient drift. Score gradients use the same inverse gather
  without a sum.

  The generated backward and native ``index_add`` both express a collision
  reduction over repeated token rows. We tested those paths in BF16 and FP32,
  inverse permutation by generic scatter, inverse argsort plus row gathers,
  unstable expert sorting, and exact composite-key stable sorting. FP32
  ``index_add`` removed the visible row gather but regressed two full-model
  brackets; generic inverse scatter was substantially worse on TPU. Composite
  keys improved isolated sorts but not the full step. Inverse argsort plus row
  gathers is therefore retained. The forward sort remains stable because
  changing equal-expert route order changes BF16 expert dWeight accumulation
  and produced an unacceptable training-trajectory shift.
  """

  @staticmethod
  def forward(
      ctx,
      x_TD,
      scores_TK,
      permutation_N,
      top_k,
      inverse_N=None,
      bf16_combine=False,
  ):
    ctx.set_materialize_grads(False)
    if inverse_N is None:
      inverse_N = torch.argsort(permutation_N)
    token_indices_N = permutation_N // top_k
    ctx.save_for_backward(inverse_N)
    ctx.input_shape = x_TD.shape
    ctx.score_shape = scores_TK.shape
    ctx.top_k = top_k
    ctx.bf16_combine = bf16_combine
    ctx.mark_non_differentiable(token_indices_N)
    return (
        torch.index_select(x_TD, 0, token_indices_N),
        token_indices_N,
        torch.index_select(scores_TK.reshape(-1), 0, permutation_N),
    )

  @staticmethod
  def backward(ctx, grad_routed_ND, _grad_token_indices_N, grad_scores_N):
    (inverse_N,) = ctx.saved_tensors
    grad_x_TD = None
    if grad_routed_ND is not None:
      grad_x_TD = torch.index_select(grad_routed_ND, 0, inverse_N)
      if ctx.bf16_combine and grad_routed_ND.dtype == torch.bfloat16:
        grad_x_TD = grad_x_TD.reshape(
            ctx.input_shape[0], ctx.top_k, ctx.input_shape[1]
        ).sum(dim=1)
      else:
        grad_x_TD = (
            grad_x_TD.float()
            .reshape(ctx.input_shape[0], ctx.top_k, ctx.input_shape[1])
            .sum(dim=1)
            .to(grad_routed_ND.dtype)
        )
    grad_scores_TK = None
    if grad_scores_N is not None:
      grad_scores_TK = torch.index_select(
          grad_scores_N, 0, inverse_N
      ).reshape(ctx.score_shape)
    return grad_x_TD, grad_scores_TK, None, None, None, None


def local_reorder(
    x_TD: torch.Tensor,
    scores_TK: torch.Tensor,
    expert_ids_TK: torch.Tensor,
    top_k: int,
    *,
    return_inverse: bool = False,
    bf16_combine: bool = False,
) -> tuple[torch.Tensor, ...]:
  """Sort routes by expert while keeping all gathers row-indexed.

  With ``return_inverse``, also returns the inverse route permutation (used by
  ``TpuAllToAllTokenDispatcher.Config.reuse_inverse_perm``); otherwise
  ``_LocalReorder`` computes it. ``bf16_combine`` sums the token gradient's
  top-k copies in BF16 instead of FP32.
  """
  # Marked so that a selective memory policy can save the sort order. The
  # inverse stays outside the region, so the policy never saves it.
  with annotate_region(MOE_ROUTING):
    permutation_N = torch.argsort(expert_ids_TK.reshape(-1), stable=True)
  inverse_N = torch.argsort(permutation_N) if return_inverse else None
  out = _LocalReorder.apply(
      x_TD, scores_TK, permutation_N, top_k, inverse_N, bf16_combine
  )
  if return_inverse:
    return (*out, inverse_N)
  return out


class TpuAllToAllTokenDispatcher(AllToAllTokenDispatcher):
  """Standard dispatcher with TPU-local permutation VJPs and static-shape EP transports.

  ``_local_reorder`` is shared by EP=1 and EP>1 and is optimized in both
  cases. Under EP > 1, ``ep_transport`` selects between upstream's host-syncing
  ``"all_to_all"``, the static-shape ``"ragged_all_to_all"``,
  ``"ring_of_experts"`` (all-gather + Pallas TensorCore ragged gather/reduce +
  reduce-scatter, TPU only), or ``"auto"`` (Ring-of-Experts when
  ``ep_size <= top_k`` and it can run, otherwise ragged all-to-all).
  ``ep_capacity_factor`` defaults to ``None`` (dropless worst-case buffer);
  see ``Config`` for what it bounds on each transport.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(AllToAllTokenDispatcher.Config):
    fuse_route_score_backward: bool = False
    # EP > 1 transport. EP = 1 ignores it.
    # - None (unset): `use_expert_parallel` sets "auto"; a dispatcher never
    #   passed through it runs upstream's "all_to_all". An explicit value,
    #   including "all_to_all", is always kept.
    # - "all_to_all": upstream's variable-size all-to-all (host sync).
    # - "ragged_all_to_all": static-shape ragged_all_to_all.
    # - "ring_of_experts": all-gather + Pallas TensorCore ragged
    #   gather/reduce + reduce-scatter. Needs a TPU and hidden_dim % 128 == 0,
    #   and raises otherwise.
    # - "auto": "ring_of_experts" when ep_size <= top_k and it can run, else
    #   "ragged_all_to_all" (see `_resolve_ep_transport`).
    ep_transport: EpTransport | None = None
    # Optional per-rank capacity factor, in multiples of this rank's balanced
    # routed rows `T * top_k` (MaxText's `ragged_buffer_factor`). None keeps
    # the dropless worst case `ep_size * T * top_k` rows. Routes past the cap
    # are dropped and counted in the metadata's `dropped_count`. It bounds:
    # - "ragged_all_to_all": the dispatch receive buffer, which is also the
    #   expert (grouped matmul) row count: `int(T * top_k * factor)` rows.
    # - "ring_of_experts": only the expert rows gathered locally from the
    #   all-gathered tokens. The all-gather and reduce-scatter always move all
    #   `ep_size * T` tokens. The row count is rounded up to a multiple of
    #   1024 (the Pallas combine backward's block) and never exceeds the worst
    #   case.
    ep_capacity_factor: float | None = None
    # What happens to the routes past `ep_capacity_factor`'s capacity:
    # - "drop": dropped and counted in `dropped_count` (the default).
    # - "chunked": no route is dropped. The capped buffer runs as chunk 0 and
    #   an overflow tail runs the rest in further windows of `cap` sorted
    #   slots, in a while loop that runs zero iterations without overflow
    #   (`ep_overflow.py`). Ring-of-Experts only.
    ep_overflow_mode: EpOverflowMode = "drop"
    roe_gather_block_size: int = 1024
    roe_reduce_block_size: int = 896
    roe_zero_pad_tail: bool = False
    # "ring_of_experts" only: run the EP token all-gather and the combine
    # reduce-scatter on the TensorCore kernels' 3D `[T, D // 128, 128]` view
    # (one contiguous slab per token). With the 2D `[T, D]` view, XLA
    # relayouts the all-gathered `[EP * T, D]` buffer before the dispatch
    # gather and the combine's output before the reduce-scatter (and both
    # again in backward); with the 3D view only the rank-local `[T, D]`
    # tokens are relayouted. Pure layout change: values are identical.
    # - None (the default): automatic. Each dispatch picks the 3D view iff
    #   `(D // 128) % packed_row_tile == 0` (16 for BF16, 8 for FP32;
    #   `ragged_gather_tc.roe_3d_tokens_unpadded`), so the 3D view tiles
    #   without padding and collectives move no extra ICI bytes. E.g. BF16
    #   D = 4096 (Qwen3.5-397B-A17B, where the 2D path's extra `[EP * T, D]`
    #   relayout temporaries pushed an EP = 8 step out of HBM and cost time)
    #   runs 3D; BF16 D = 3072 runs 2D. This is a tile-padding rule, not a
    #   general performance rule: models where 3D pads (e.g. BF16 D = 7168)
    #   may still prefer forcing `roe_3d_tokens=True` if the relayout savings
    #   outweigh the padding.
    # - True / False: always the 3D / 2D view.
    roe_3d_tokens: bool | None = None
    # "ring_of_experts" with `scale_before_down_proj` only: carry the routes'
    # scores through the routing's expert sort instead of gathering the
    # window's `[cap]` scores from the `[EP * T * K]` all-gathered scores.
    # XLA lowers that 1-D index gather to a SparseCore offload, queued with
    # the EP collectives, or a TensorCore loop (4.9-5.8 ms each, 4 per MoE
    # layer, at 32k tokens per rank in a 256-chip TPU7x DeepSeek-V3 trace).
    # Same values and gradients. `ep_overflow_mode="chunked"` keeps the
    # gather.
    # Off by default (the gather) until measured on smaller EP and v6e.
    roe_sorted_row_scales: bool = False
    # "ring_of_experts" only: send each token's top-k routing scores and expert
    # ids in the token all-gather instead of two separate EP all-gathers. The
    # dispatch appends `roe_routing_pad_rows` token-shaped rows to the rank's
    # 16-bit tokens that hold the scores' and ids' bits, 12 bits per word, each
    # word a normal BF16 number (`pack_routing_rows`), all-gathers them in one
    # collective, and unpacks the scores and ids from the gathered buffer:
    # same bits, same gradients, even if XLA handles the buffer as floats.
    # The routing tables index the gathered buffer's token rows around the
    # routing rows (`roe_compute_routing(rank_pad_rows=...)`), so neither the
    # gathered tokens nor the combine output are copied; the combine
    # reduce-scatter moves the routing rows as zeros and drops them. About
    # 4 * top_k * 2 bytes more per token (FP32 scores), e.g. 48 rows per 4096
    # tokens at D = 4096 and top_k = 10 (+1.2%). The small routing all-gathers
    # are not SparseCore-offloaded by the dual-SparseCore pass (FP32 / int32,
    # under `min_bytes`) and wait synchronously on the TensorCore; this moves
    # them into the token all-gather. The routing then waits for the token
    # all-gather, so it does not pay off for routers whose ids do not depend
    # on the input (e.g. the round-robin router): keep it off for them. Needs
    # 16-bit tokens and expert ids below 2**12;
    # FP8 token all-gathers (`ep_quantize_token_all_gather`) and
    # `ep_overflow_mode="chunked"` are not supported. Dispatches with
    # pre-gathered routing (`TpuRoutedExperts.pack_routing_all_gather`) and
    # other token dtypes keep the separate all-gathers. Off by default.
    roe_fuse_routing_into_token_ag: bool = False
    # "ring_of_experts" with `roe_fuse_routing_into_token_ag=True` and
    # `scale_before_down_proj=True` only: sort each rank's local `T * K`
    # routed slots by expert id before packing them into the fused token
    # all-gather along with `ep_offsets[0..ep_size]`. Post-AG, each rank
    # decodes only `ep_offsets` and uses a 1-D Pallas DMA kernel to read and
    # decode only its own ~1/ep_size local slices into a `cap`-scale sort
    # (with an exact `lax.cond` fallback to full-M sorting under extreme skew).
    # 100% bit-identical to full-M routing and eliminates both the M-element
    # dispatch sort and the full-M routing unpack. Off by default.
    roe_presort_routing: bool = False
    # EP = 1 only: carry local dispatch's inverse route permutation to combine
    # (`TpuLocalDispatchMetadata`) instead of a second stable argsort. Same
    # values up to FP32 summation order: combine's argsort orders each token's
    # routes by expert id, the inverse by top-k slot, so the FP32 sum order
    # differs for top_k > 2. Off by default because it changes the scheduled
    # graph.
    reuse_inverse_perm: bool = False
    # Sum each token's top-k BF16 routes in BF16 instead of FP32, in the
    # combine forward and in the local reorder's token-gradient backward.
    # Changes accumulation precision, so off by default.
    # Neither option applies to `ep_transport="ring_of_experts"`, whose
    # combine is the RoE reduce kernel, so the `ep_overflow_mode="chunked"`
    # tail ignores both.
    bf16_combine: bool = False
    # "ragged_all_to_all" only: skip the zero fill of the receive buffers
    # whose unwritten rows nothing reads. The dropless dispatch buffer is
    # `ep_size` times the routed rows (worst case), so on TPU its fill costs
    # a full write per all-to-all; on TPU the skipped buffers come from
    # `jax.lax.empty` (`kernels/empty_rows.py`), as torch_tpu's `new_empty`
    # is a NaN fill. `_uninitialized_receive_rows` lists the buffers and why
    # each is safe. Values are unchanged. `TpuRoutedExperts` turns it off for
    # experts that may read the unwritten rows (non-Pallas or FP8 grouped
    # matmuls). False zero-fills every buffer.
    ragged_uninitialized_buffers: bool = True
    # "ragged_all_to_all" only: exchange tokens as `[rows / 8, 8, D]`, so the
    # all-to-all unit is 8 tokens, one `(8, 128)` tile of the experts' `[rows,
    # D]` layout. XLA's TPU ragged all-to-all needs its ragged dimension
    # untiled; on a 2D `[rows, D]` operand it reshapes to `[rows, 2, D / 2]`
    # (bf16) and relayouts the operand before and the result after every
    # all-to-all (about 1.2 s of a 4.35 s DeepSeek-V3 EP 16 scan step, all on
    # the `ep_size` times oversized receive buffer). The 3D view is a bitcast
    # of the grouped matmuls' layout, so neither copy happens. The price: each
    # (rank, expert) segment is padded with zero rows to a multiple of 8, so
    # the buffers grow by up to `7 * num_experts` rows per rank and the
    # grouped matmuls run those (zero) rows too. Outputs and token gradients
    # are unchanged; expert weight gradients change only in FP32 summation
    # order (the zero rows shift the row tiles).
    # - None (the default): automatic, on for a dropless buffer on TPU with
    #   `D % 128 == 0`, BF16 or FP32 tokens, and worst-case padding of at
    #   most 1/8 of the routed rows (`_RAGGED_3D_AUTO_MAX_PADDING`), so
    #   models with many experts per routed row (Qwen3.5) keep the 2D path.
    # - True / False: always / never (True rejects a capped buffer).
    ragged_3d_tokens: bool | None = None
    # "ring_of_experts" + FP8 grouped experts only: quantize tokens row-wise to
    # e4m3 + 1D FP32 scale before the EP all-gather, gather in e4m3, and pass
    # pre-quantized LHS straight into W1/W3. Backward stays BF16. The rows
    # stay `float8_e4m3fn` from the quantization to the GEMM. Only the
    # Ring-of-Experts all-gather is quantized, so an explicit
    # "all_to_all" / "ragged_all_to_all" transport raises, and "auto" warns
    # once when it resolves to one of them. With `fp8_w13_fused_lhs_quant` on
    # the experts, W1/W3 take these per-row scales instead of the in-kernel
    # per-512-K-block ones (see `use_expert_parallel`).
    # The wire format, row gather and its backward are configured via
    # `fp8_token_gather` (`RoEFp8TokenGather`), replaceable without editing
    # the dispatch.
    ep_quantize_token_all_gather: bool = False
    # Optional override for the FP8 Ring-of-Experts token all-gather, row
    # gather and gather backward (see `RoEFp8TokenGather`). None uses the
    # default `RoEFp8TokenGather()`.
    fp8_token_gather: RoEFp8TokenGather | None = None

  def __init__(self, config: Config):
    super().__init__(config)
    self.fuse_route_score_backward = config.fuse_route_score_backward
    if (
        config.ep_transport is not None
        and config.ep_transport not in get_args(EpTransport)
    ):
      raise ValueError(
          f"ep_transport must be one of {get_args(EpTransport)} or None, got"
          f" {config.ep_transport!r}"
      )
    # Unset means upstream's transport at runtime; `use_expert_parallel`
    # replaces an unset value with "auto" before the dispatcher is built.
    self.ep_transport: str = (
        config.ep_transport if config.ep_transport is not None else "all_to_all"
    )
    self.ep_capacity_factor = config.ep_capacity_factor
    if self.ep_capacity_factor is not None:
      if (
          isinstance(self.ep_capacity_factor, bool)
          or not math.isfinite(self.ep_capacity_factor)
          or self.ep_capacity_factor <= 0.0
      ):
        raise ValueError(
            "ep_capacity_factor must be a finite positive float or None"
            f" (dropless), got {self.ep_capacity_factor!r}"
        )
    if config.ep_overflow_mode not in get_args(EpOverflowMode):
      raise ValueError(
          f"ep_overflow_mode must be one of {get_args(EpOverflowMode)}, got"
          f" {config.ep_overflow_mode!r}"
      )
    self.ep_overflow_mode = config.ep_overflow_mode
    self.roe_gather_block_size = config.roe_gather_block_size
    self.roe_reduce_block_size = config.roe_reduce_block_size
    self.roe_zero_pad_tail = config.roe_zero_pad_tail
    self.roe_3d_tokens = config.roe_3d_tokens
    self.roe_sorted_row_scales = config.roe_sorted_row_scales
    self.roe_fuse_routing_into_token_ag = config.roe_fuse_routing_into_token_ag
    self.roe_presort_routing = config.roe_presort_routing
    if self.roe_presort_routing and not self.roe_fuse_routing_into_token_ag:
      raise ValueError(
          "roe_presort_routing requires roe_fuse_routing_into_token_ag=True"
      )
    if self.roe_fuse_routing_into_token_ag:
      if config.ep_quantize_token_all_gather:
        raise ValueError(
            "roe_fuse_routing_into_token_ag does not support"
            " ep_quantize_token_all_gather"
        )
      if config.ep_overflow_mode == "chunked":
        raise ValueError(
            "roe_fuse_routing_into_token_ag does not support"
            " ep_overflow_mode='chunked'"
        )
      # Expert ids, and the padding-route id `num_experts + 1`, fit 12 bits.
      if config.num_experts + 1 >= 2**12:
        raise ValueError(
            "roe_fuse_routing_into_token_ag packs expert ids in 12 bits; got"
            f" num_experts={config.num_experts}"
        )
    self.reuse_inverse_perm = config.reuse_inverse_perm
    self.bf16_combine = config.bf16_combine
    self.ragged_uninitialized_buffers = config.ragged_uninitialized_buffers
    self.ragged_3d_tokens = config.ragged_3d_tokens
    self.ep_quantize_token_all_gather = config.ep_quantize_token_all_gather
    if self.ep_quantize_token_all_gather and config.ep_transport in (
        "all_to_all",
        "ragged_all_to_all",
    ):
      raise ValueError(
          "ep_quantize_token_all_gather quantizes the Ring-of-Experts token"
          f" all-gather, which ep_transport={config.ep_transport!r} does not"
          " run; use ep_transport='ring_of_experts' or 'auto'"
      )
    self._warned_unquantized_transport = False
    # The FP8 token wire format, row gather and gather backward of
    # `ep_quantize_token_all_gather`; replaceable (see `RoEFp8TokenGather`).
    self.fp8_token_gather: RoEFp8TokenGather = (
        config.fp8_token_gather
        if config.fp8_token_gather is not None
        else RoEFp8TokenGather()
    )
    self._scale_before_down_proj = False
    self._ep_rank_holder_ref: weakref.ReferenceType | None = None
    self._ep_local_rank_buf: torch.Tensor | None = None
    self.last_dropped_count: torch.Tensor | None = None
    # `ep_overflow_mode="chunked"` only: this rank's local routes past the
    # capacity that the overflow tail ran (its `dropped_count` is 0).
    self.last_overflow_count: torch.Tensor | None = None

  # Set through the ``ep_mesh`` setter; ``None`` uses the SPMD runtime's mesh.
  _pinned_ep_mesh: DeviceMesh | None = None

  @property
  def ep_mesh(self) -> DeviceMesh | None:
    """The EP mesh: upstream's ambient SPMD sparse mesh, unless one was set.

    Upstream resolves the EP mesh from the SPMD runtime that the trainers
    register (``get_spmd_context``). Assigning ``ep_mesh`` pins a mesh instead,
    for code that drives a dispatcher without that runtime (unit tests).
    """
    if self._pinned_ep_mesh is not None:
      return self._pinned_ep_mesh
    # Upstream's `BaseEPTokenDispatcher.ep_mesh`, inlined: Dynamo resolves
    # `super().ep_mesh` to the property object instead of calling it.
    mesh = spmd_sparse_mesh()
    return None if mesh is None else mesh["ep"]

  @ep_mesh.setter
  def ep_mesh(self, ep_mesh: DeviceMesh | None) -> None:
    self._pinned_ep_mesh = ep_mesh

  def init_buffer(self) -> None:
    super().init_buffer()
    self._ep_local_rank_buf = None
    self.last_dropped_count = None
    self.last_overflow_count = None

  def _ep_buffer_capacity(
      self, num_routed: int, ep_size: int, align_rows: int = 1
  ) -> int:
    """Computes the static expert-buffer rows ``cap`` for one EP rank.

    ``num_routed`` is this rank's ``T * top_k`` routes. Without
    ``ep_capacity_factor`` this is the dropless worst case
    ``ep_size * num_routed``. With it, ``int(num_routed * factor)`` rounded up
    to a multiple of ``align_rows`` and never above the worst case.
    """
    worst_case = ep_size * max(num_routed, 1)
    if self.ep_capacity_factor is None:
      return worst_case
    if num_routed <= 0:
      return 1
    cap = max(int(num_routed * self.ep_capacity_factor), 1)
    cap = -(-cap // align_rows) * align_rows
    return min(cap, worst_case)

  def _record_dropped_count(
      self,
      x: torch.Tensor,
      dropped_count: torch.Tensor,
      overflow_count: torch.Tensor | None = None,
  ) -> None:
    # Eager runs always keep the latest count. A traced count is kept only when
    # the owning TpuRoutedExperts returns drop stats as a step output
    # (``configure_ep_drop_stats``) and is not inside a scan sink body;
    # otherwise a traced tensor would outlive its trace.
    # ``overflow_count`` is the routes the chunked overflow tail ran (None
    # outside ``ep_overflow_mode="chunked"``).
    holder = (
        self._ep_rank_holder_ref()
        if self._ep_rank_holder_ref is not None
        else None
    )
    if getattr(holder, "_ep_drop_stats_out_4", None) is not None:
      return
    if getattr(holder, "collect_ep_drop_stats", False) or not _is_tracing(x):
      self.last_dropped_count = dropped_count
      self.last_overflow_count = overflow_count

  def _overflow_routing(
      self,
      tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
      x_all_G: torch.Tensor,
      scores_all_GK: torch.Tensor,
      cap: int,
      start_offset: torch.Tensor | None = None,
  ) -> EpOverflowRouting | None:
    """Overflow tail routing under ``ep_overflow_mode="chunked"``, else None."""
    if tables is None:
      return None
    slot_order_M, group_sizes_e, count_total = tables
    return EpOverflowRouting(
        x_all_G=x_all_G,
        scores_flat_M=scores_all_GK.reshape(-1),
        slot_order_M=slot_order_M,
        group_sizes_e=group_sizes_e,
        count_total=count_total,
        cap=cap,
        top_k=self.top_k,
        start_offset=start_offset,
    )

  def _apply_overflow_tail(
      self, partial_G: torch.Tensor, metadata: TpuEpDispatchMetadata
  ) -> torch.Tensor:
    """Adds the routes past the capacity to a Ring-of-Experts partial sum."""
    if metadata.overflow is None:
      return partial_G
    if metadata.overflow_weights is None:
      raise RuntimeError(
          "ep_overflow_mode='chunked' dispatch metadata reached combine"
          " without expert weights; TpuRoutedExperts attaches them"
          " (_attach_overflow_weights)."
      )
    return overflow_tail(
        partial_G,
        metadata.overflow,
        metadata.overflow_weights,
        metadata.overflow_activation,
        metadata.overflow_weight_grad_sinks,
    )

  def _resolve_roe_3d_tokens(self, hidden_dim: int, itemsize: int) -> bool:
    """The Ring-of-Experts token layout for this dispatch (see ``Config``)."""
    if self.roe_3d_tokens is not None:
      return self.roe_3d_tokens
    # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
        roe_3d_tokens_unpadded,
    )
    # pylint: enable=g-import-not-at-top

    return roe_3d_tokens_unpadded(hidden_dim, itemsize)

  def enable_row_scale_dispatch(self) -> None:
    """Requests per-row routing weights in EP dispatch metadata for ``scale_before_down_proj``."""
    self._scale_before_down_proj = True

  def bind_ep_rank_holder(self, holder: torch.nn.Module) -> None:
    """Binds the root module holding the non-persistent ``_ep_local_rank`` buffer."""
    self._ep_rank_holder_ref = weakref.ref(holder)

  def ring_of_experts_unsupported_reason(
      self, device_type: str, hidden_dim: int | None = None
  ) -> str | None:
    """Returns why ``ring_of_experts`` cannot run, or ``None`` if it can.

    Ring-of-Experts runs only on its Pallas TensorCore kernels, which need a
    TPU and a hidden size that is a multiple of the 128-wide lane dimension.
    """
    if device_type != "tpu":
      return f"it needs a TPU, got device type {device_type!r}"
    if hidden_dim is not None and hidden_dim % 128 != 0:
      return f"its Pallas kernels need hidden_dim % 128 == 0, got {hidden_dim}"
    return None

  def accepts_padding_sentinel(self, x_TD: torch.Tensor) -> bool:
    """True if this dispatch handles ``padding_mask_T`` padding-sentinel routes.

    Hook called by ``MoE.forward`` under EP when ``padding_mask_T`` is given
    and ``MoE.Config.skip_padding_tokens`` is set.
    Padded tokens route to expert id ``num_experts + 1``. Local dispatch
    (EP = 1) skips them via the grouped matmuls' tail tiles. The
    Ring-of-Experts transport sorts the sentinel after every real expert
    (``_sort_slots_by_expert``), so padded routes take no window slot, no
    capacity and no overflow-tail slot; padded tokens are still all-gathered
    and reduce-scattered, so only expert compute and overflow work is skipped.
    The all-to-all transports assume every routed row belongs to a real expert
    (``sum(counts) == T * top_k``) and do not support the padding sentinel.

    Raises ``ValueError`` (matching ``dispatch``) if ``ep_transport`` is
    explicitly ``"ring_of_experts"`` but cannot run for ``x_TD`` (e.g. non-TPU
    device or hidden size not divisible by 128).
    """
    return self.resolve_ep_transport(x_TD) in ("local", "ring_of_experts")

  def padding_sentinel_unsupported_hint(self, x_TD: torch.Tensor) -> str:
    """Returns a TPU hint when ``accepts_padding_sentinel`` is False."""
    transport = self.resolve_ep_transport(x_TD)
    return (
        f"Resolved EP transport is {transport!r}; skipping padding_mask_T "
        "padding under EP requires Ring-of-Experts. Set "
        "tpu_config.ep_transport='ring_of_experts' (or 'auto' with "
        "EP <= top_k on TPU with hidden_dim % 128 == 0), or unset "
        "MoE.Config.skip_padding_tokens."
    )

  def resolve_ep_transport(self, x_TD: torch.Tensor) -> str:
    """Returns the transport ``dispatch`` would use for ``x_TD``.

    ``"local"`` without EP, else one of ``"ring_of_experts"``,
    ``"ragged_all_to_all"`` or ``"all_to_all"``. Raises like ``dispatch`` if
    an explicit ``"ring_of_experts"`` cannot run for ``x_TD``.
    """
    if self.ep_mesh is None:
      return "local"
    return self._resolve_ep_transport(self.ep_mesh.size(), x_TD)

  def _resolve_ep_transport(self, ep_size: int, x_TD: torch.Tensor) -> str:
    """Returns the transport for this dispatch; raises if it cannot run."""
    reason = self.ring_of_experts_unsupported_reason(
        x_TD.device.type, x_TD.shape[-1]
    )
    if self.ep_transport == "auto":
      # Per rank, with T tokens of width D: Ring-of-Experts all-gathers the
      # tokens and reduce-scatters the partial outputs, (EP - 1) * T * D
      # elements in each direction whatever the routing. Ragged all-to-all
      # sends each of the T * top_k routes to its expert's rank and back; with
      # uniform routing (EP - 1) / EP of them leave the rank, about
      # T * top_k * (EP - 1) / EP * D elements each way, and more on hot ranks
      # under skew. Ring-of-Experts thus moves no more data iff
      # EP - 1 <= top_k * (EP - 1) / EP, i.e. EP <= top_k. Both also exchange
      # small routing data: ids and scores for Ring-of-Experts, per-expert
      # counts for ragged all-to-all.
      if ep_size <= self.top_k and reason is None:
        return "ring_of_experts"
      return "ragged_all_to_all"
    if self.ep_transport == "ring_of_experts" and reason is not None:
      raise ValueError(_ring_of_experts_unavailable_message(reason))
    return self.ep_transport

  def _get_ep_local_rank_tensor(self, x: torch.Tensor) -> torch.Tensor:
    assert self.ep_mesh is not None
    holder = (
        self._ep_rank_holder_ref()
        if self._ep_rank_holder_ref is not None
        else None
    )
    rank_buf = None
    if holder is not None:
      rank_buf = getattr(holder, "_ep_local_rank", None)
      # Inside Dynamo (e.g. scan's _hop_compile_and_call under make_fx), x is
      # a TensorVariable while rank_buf is an outer FakeTensor buffer on holder;
      # Dynamo lifts the closed-over buffer as a scan input (minimal_fx_tracer
      # callers must still pass module=, as TpuGraphTrainer does, matching
      # module_cp_rank in cp_attention.py), and splitting device.type /
      # device.index avoids Dynamo `device ==` quirks.
      if (
          isinstance(rank_buf, torch.Tensor)
          and rank_buf.device.type == x.device.type
          and rank_buf.device.index == x.device.index
          and (
              torch.compiler.is_compiling()
              or isinstance(rank_buf, torch._subclasses.FakeTensor)
              == isinstance(x, torch._subclasses.FakeTensor)
          )
      ):
        return rank_buf

    if _is_tracing(x):
      # A traced graph must read the rank from the owner's buffer, a graph
      # input, so that every rank traces the same program. A constant would
      # bake this rank's index into the graph, so fail instead under EP > 1.
      ep_size = self.ep_mesh.size()
      if ep_size > 1:
        found = (
            f"{type(rank_buf).__name__} on {rank_buf.device}"
            if isinstance(rank_buf, torch.Tensor)
            else "missing"
        )
        raise RuntimeError(
            f"Tracing EP dispatch at ep_size={ep_size} needs the bound"
            " TpuRoutedExperts' `_ep_local_rank` buffer as a graph input on"
            f" the input's device (buffer: {found}; input:"
            f" {type(x).__name__} on {x.device}). A constant would bake this"
            " rank's index into the graph. TpuRoutedExperts._parallelize"
            " registers the buffer; trace with module buffers as graph"
            " inputs, as TpuGraphTrainer does."
        )
      # A single EP rank has index 0 everywhere.
      return torch.zeros((1,), dtype=torch.long, device=x.device)

    local_rank = int(self.ep_mesh.get_local_rank())
    buf = self._ep_local_rank_buf
    if buf is None or buf.device != x.device:
      buf = torch.tensor([local_rank], dtype=torch.long).to(device=x.device)
      self._ep_local_rank_buf = buf
    return buf

  def _gather_expert_counts(
      self,
      local_counts_E: torch.Tensor,
      pg,
      ep_size: int,
  ) -> torch.Tensor:
    if (
        local_counts_E.device.type == "tpu"
        and pg is not None
        and hasattr(pg, "group_name")
    ):
      return torch.tpu.ops.all_gather_dim(local_counts_E, 0, group=pg)
    if (
        self.ep_mesh is not None
        and pg is not None
        and not _is_tracing(local_counts_E)
    ):
      return _wait(
          all_gather_single(local_counts_E, gather_dim=0, group=self.ep_mesh)
      )
    if ep_size == 1:
      return local_counts_E
    raise NotImplementedError(
        f"Gathering expert counts over {ep_size} EP ranks needs a TPU process"
        " group when traced or a live EP mesh eagerly."
    )

  def _ragged_all_to_all(
      self,
      operand: torch.Tensor,
      output_rows: int,
      fwd_input_offsets: torch.Tensor,
      fwd_send_sizes: torch.Tensor,
      fwd_output_offsets: torch.Tensor,
      fwd_recv_sizes: torch.Tensor,
      bwd_input_offsets: torch.Tensor,
      bwd_send_sizes: torch.Tensor,
      bwd_output_offsets: torch.Tensor,
      bwd_recv_sizes: torch.Tensor,
      pg,
      *,
      fwd_uninitialized_output: bool = False,
      bwd_uninitialized_output: bool = False,
  ) -> torch.Tensor:
    # Combine sizes reuse dispatch tensors (e.g. comb_recv_sizes is
    # disp_send_sizes), and torch.compile rejects an autograd.Function that
    # receives the same tensor twice ("duplicate tensor input").
    size_args = _clone_repeated_tensors(
        operand,
        [
            fwd_input_offsets,
            fwd_send_sizes,
            fwd_output_offsets,
            fwd_recv_sizes,
            bwd_input_offsets,
            bwd_send_sizes,
            bwd_output_offsets,
            bwd_recv_sizes,
        ],
    )
    return _RaggedAllToAll.apply(
        operand,
        output_rows,
        *size_args,
        self.ep_mesh,
        pg,
        fwd_uninitialized_output,
        bwd_uninitialized_output,
    )

  def _uninitialized_receive_rows(self, is_capped: bool) -> tuple[bool, bool]:
    """Which ragged all-to-all outputs may skip their zero fill.

    Returns ``(expert_rows, routed_rows)``:
    - ``expert_rows``: the ``r_static``-row expert buffer (dispatch output,
      combine gradient). Its valid rows are ``[0, valid_count)``. The Pallas
      grouped matmuls skip the rows past ``sum(group_sizes)`` (dWeight masks
      them with ``select``), the combine sends only counted rows back, and
      the SwiGLU and routing-weight products are row-wise.
    - ``routed_rows``: the ``T * top_k``-row source buffer (combine output,
      dispatch gradient), which the fixed-K combine reads in full. Only
      dropless returns every one of its rows; a capped buffer's dropped
      routes must stay zero.
    """
    enabled = self.ragged_uninitialized_buffers
    return enabled, enabled and not is_capped

  def _ragged_tile_rows(
      self, x_TD: torch.Tensor, is_capped: bool, num_routed: int
  ) -> int:
    """Resolves ``ragged_3d_tokens`` for one dispatch: rows per A2A unit."""
    use_3d = self.ragged_3d_tokens
    if use_3d is None:
      use_3d = (
          x_TD.device.type == "tpu"
          and not is_capped
          and x_TD.shape[-1] % 128 == 0
          and x_TD.dtype in (torch.bfloat16, torch.float32)
          and _ragged_3d_padding_fits(num_routed, self.num_experts)
      )
    if not use_3d:
      return 1
    if is_capped:
      raise NotImplementedError(
          "ragged_3d_tokens=True supports the dropless ragged_all_to_all"
          " buffer only; unset ep_capacity_factor or ragged_3d_tokens."
      )
    return _RAGGED_TILE_ROWS

  def _local_reorder(
      self,
      x_TD: torch.Tensor,
      topk_scores_TK: torch.Tensor,
      topk_expert_ids_TK: torch.Tensor,
      *,
      return_inverse: bool = False,
  ) -> tuple[torch.Tensor, ...]:
    return local_reorder(
        x_TD,
        topk_scores_TK,
        topk_expert_ids_TK,
        self.top_k,
        return_inverse=return_inverse,
        bf16_combine=self.bf16_combine,
    )

  def _empty_ring_of_experts_dispatch(
      self,
      x_TD: torch.Tensor,
      topk_scores_TK: torch.Tensor,
      cap: int,
      num_local_experts: int,
      *,
      tokens_3d: bool,
  ) -> tuple[torch.Tensor, torch.Tensor, TpuRoEDispatchMetadata]:
    """Zero-token Ring-of-Experts dispatch: no collectives and no kernels.

    Every EP rank has the same static token count, so all ranks take this
    path together; combine returns zeros for it.
    """
    device = x_TD.device
    empty_i32 = torch.zeros((0,), dtype=torch.int32, device=device)
    zero_i32 = torch.zeros((), dtype=torch.int32, device=device)
    self._record_dropped_count(
        x_TD,
        zero_i32,
        zero_i32 if self.ep_overflow_mode == "chunked" else None,
    )
    metadata = TpuRoEDispatchMetadata(
        token_indices_experts_sorted_N=empty_i32,
        valid_count=zero_i32,
        dropped_count=zero_i32,
        row_scale_R=(
            topk_scores_TK.new_zeros((cap,))
            if self._scale_before_down_proj
            else None
        ),
        num_global_tokens=0,
        scores_flat_M=topk_scores_TK.reshape(-1),
        window_slot_order_cap=torch.zeros(
            (cap,), dtype=torch.int32, device=device
        ),
        start_count_2=torch.zeros((2,), dtype=torch.int32, device=device),
        src_rows=empty_i32,
        tokens=empty_i32,
        blocks=empty_i32,
        gather_block_size=self.roe_gather_block_size,
        reduce_block_size=self.roe_reduce_block_size,
        zero_pad_tail=self.roe_zero_pad_tail,
        tokens_3d=tokens_3d,
    )
    return (
        x_TD.new_zeros((cap, x_TD.shape[1])),
        torch.zeros((num_local_experts,), dtype=torch.int32, device=device),
        metadata,
    )

  def dispatch_roe_ag(
      self,
      x_TD: torch.Tensor,
      topk_scores_TK: torch.Tensor,
      topk_expert_ids_TK: torch.Tensor,
      *,
      pre_gathered_ids_GK: torch.Tensor | None = None,
      pre_gathered_scores_GK: torch.Tensor | None = None,
  ) -> tuple[
      torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
      torch.Tensor,
      torch.Tensor,
  ]:
    """Pure-collective RoE dispatch stage: all-gather tokens, scores, and ids.

    With ``ep_quantize_token_all_gather`` the tokens are quantized row-wise
    and gathered as ``(x_all_q, x_all_scale_G, x_grad_carrier)``:
    ``float8_e4m3fn`` rows, their FP32 scales, and a storage-free ``[G, ...]``
    BF16 stand-in whose gradient is reduce-scattered back to ``x_TD``. The
    carrier keeps the backward reduce-scatter in this stage, where the
    2-microbatch MoE pipeline ties it, instead of inside the gather kernel's
    backward.

    With ``roe_fuse_routing_into_token_ag`` (and no pre-gathered routing) the
    scores and ids travel in the token all-gather, and the returned tokens are
    the gathered ``[ep_size * (T + pad), ...]`` buffer with each rank's
    routing rows after its tokens (``_EpAllGatherWithRouting``);
    ``dispatch_roe_gather`` reads the padding from the buffer's row count.
    """
    assert self.ep_mesh is not None
    num_tokens, hidden_dim = x_TD.shape
    if num_tokens == 0:
      return x_TD, topk_scores_TK, topk_expert_ids_TK
    tokens_3d = self._resolve_roe_3d_tokens(hidden_dim, x_TD.element_size())
    fuse_routing = (
        self.roe_fuse_routing_into_token_ag
        and pre_gathered_ids_GK is None
        and pre_gathered_scores_GK is None
        and x_TD.element_size() == 2
        and topk_scores_TK.element_size() in (2, 4)
    )
    with maybe_set_sparse_mesh():
      pg = self.ep_mesh.get_group()
      with annotate_region(MOE_EP_DISPATCH):
        # With the 3D layout, all-gather the `[T, D // 128, 128]` view: the
        # result is `[G, D // 128, 128]`, the gather kernel's input layout.
        if (
            tokens_3d
            and not self.ep_quantize_token_all_gather
            and os.environ.get("TT_BF16_PRE_AG_3D_LAYOUT", "0") == "1"
            and num_tokens >= 128
            and num_tokens % 128 == 0
        ):
          from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
              roe_repack_tokens_2d_to_3d,
          )

          x_ep = roe_repack_tokens_2d_to_3d(x_TD)
        else:
          x_ep = (
              x_TD.reshape(num_tokens, hidden_dim // 128, 128)
              if tokens_3d
              else x_TD
          )
        if self.ep_quantize_token_all_gather:
          x_all_q, x_all_scale_G = self.fp8_token_gather.all_gather(
              x_TD,
              self.ep_mesh,
              pg,
              rows_3d=self._resolve_roe_3d_tokens(hidden_dim, 1),
          )
          x_grad_carrier = _EpGradReduceScatterCarrier.apply(
              x_ep, self.ep_mesh, pg
          )
          x_all_GD = (x_all_q, x_all_scale_G, x_grad_carrier)
        elif fuse_routing and self.roe_presort_routing and self._scale_before_down_proj:
          ep_size = self.ep_mesh.size()
          num_pad_rows = roe_presort_routing_pad_rows(
              num_tokens,
              hidden_dim,
              topk_scores_TK.shape[-1],
              ep_size,
              topk_scores_TK.dtype,
          )
          return _EpAllGatherWithPresortedRouting.apply(
              x_ep,
              topk_scores_TK,
              topk_expert_ids_TK,
              num_pad_rows,
              self.num_experts,
              ep_size,
              self.ep_mesh,
              pg,
          )
        elif fuse_routing:
          num_pad_rows = roe_routing_pad_rows(
              num_tokens,
              hidden_dim,
              topk_scores_TK.shape[-1],
              topk_scores_TK.dtype,
          )
          return _EpAllGatherWithRouting.apply(
              x_ep,
              topk_scores_TK,
              topk_expert_ids_TK,
              num_pad_rows,
              self.ep_mesh,
              pg,
          )
        else:
          x_all_GD = _EpAllGather.apply(x_ep, self.ep_mesh, pg)
        if pre_gathered_scores_GK is not None:
          scores_all_GK = pre_gathered_scores_GK
        else:
          scores_all_GK = _EpAllGather.apply(topk_scores_TK, self.ep_mesh, pg)
      if pre_gathered_ids_GK is not None:
        ids_all_GK = pre_gathered_ids_GK
      else:
        with torch.no_grad():
          ids_i32_TK = topk_expert_ids_TK.to(torch.int32).contiguous()
          with annotate_region(MOE_ROUTING):
            ids_all_GK = _ep_all_gather_impl(ids_i32_TK, self.ep_mesh, pg)
    return x_all_GD, scores_all_GK, ids_all_GK

  def dispatch_roe_gather(
      self,
      x_all_GD: torch.Tensor,
      scores_all_GK: torch.Tensor,
      ids_all_GK: torch.Tensor,
      x_TD: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, TpuRoEDispatchMetadata]:
    """Pure-TC RoE dispatch stage: routing table + Pallas ragged gather."""
    assert self.ep_mesh is not None
    # Lazy import so CPU-only environments never import JAX/Pallas.
    # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
        roe_compute_routing,
        roe_compute_routing_presorted,
        roe_compute_routing_with_overflow,
        roe_gather_out_2d,
        roe_gather_row_scales,
        roe_row_scales_from_window,
        roe_sort_gather,
        safe_gather_block_size,
        safe_reduce_block_size,
        SCALE_DSCORE_BLOCK_ROWS,
    )
    # pylint: enable=g-import-not-at-top

    ep_size = self.ep_mesh.size()
    e = self.num_experts // ep_size
    num_tokens, hidden_dim = x_TD.shape
    g_tokens = ep_size * num_tokens
    # `roe_fuse_routing_into_token_ag`: the gathered buffer holds `pad`
    # routing rows after each rank's tokens. The routing tables index its
    # rows, and the combine reduces into (and reduce-scatters) the same rows.
    rank_pad_rows = 0
    if not isinstance(x_all_GD, tuple) and num_tokens > 0:
      num_rows = x_all_GD.shape[0]
      if num_rows != g_tokens:
        rank_pad_rows = num_rows // ep_size - num_tokens
        if num_rows % ep_size or rank_pad_rows <= 0:
          raise ValueError(
              f"all-gathered tokens have {num_rows} rows, expected"
              f" ep_size * T = {g_tokens} or ep_size * (T + routing rows)"
          )
    num_out_rows = g_tokens + ep_size * rank_pad_rows
    num_routed = num_tokens * self.top_k
    worst_case_cap = ep_size * max(num_routed, 1)
    # The combine backward (`_ragged_scale_and_dscore_tc`) runs its Pallas
    # kernel only for a multiple of SCALE_DSCORE_BLOCK_ROWS rows and an XLA
    # fallback otherwise, so a capped buffer is rounded up to that multiple:
    # capping never moves the step off the kernel. A multiple of 1024 rows
    # also needs no row padding in the Pallas grouped matmuls.
    cap = self._ep_buffer_capacity(
        num_routed, ep_size, align_rows=SCALE_DSCORE_BLOCK_ROWS
    )
    is_capped = cap < worst_case_cap

    # Resolved identically to `dispatch_roe_ag` and carried on the metadata, so
    # combine and the overflow tail use the layout dispatch all-gathered.
    tokens_3d = self._resolve_roe_3d_tokens(hidden_dim, x_TD.element_size())

    if num_tokens == 0:
      return self._empty_ring_of_experts_dispatch(
          x_TD, scores_all_GK, cap, e, tokens_3d=tokens_3d
      )

    with maybe_set_sparse_mesh():
      reduce_block = safe_reduce_block_size(
          hidden_dim=hidden_dim,
          itemsize=x_TD.element_size(),
          top_k=self.top_k,
          requested_block_size=self.roe_reduce_block_size,
      )
      # The 2D gather stages each block in a second VMEM buffer, so it fits
      # half as many rows per block.
      gather_block = min(
          safe_gather_block_size(
              hidden_dim=hidden_dim,
              itemsize=x_TD.element_size(),
              requested_block_size=self.roe_gather_block_size,
              out_2d=roe_gather_out_2d(
                  cap, x_TD.element_size(), self.roe_zero_pad_tail
              ),
          ),
          cap,
      )

      with torch.no_grad():
        rank_idx_i32 = self._get_ep_local_rank_tensor(x_TD).to(torch.int32)
        # `ep_overflow_mode="chunked"`: the same expert sort also yields the
        # full sorted slot order and the unclamped local counts, so the
        # overflow tail can run the routes past `cap` and none is dropped.
        use_overflow = is_capped and self.ep_overflow_mode == "chunked"
        overflow_tables = None
        overflow_start = None
        window_scores = ()
        routing_kwargs = dict(
            num_experts=self.num_experts,
            ep_size=ep_size,
            top_k=self.top_k,
            num_out_tokens=num_out_rows,
            cap=cap,
            reduce_block_size=reduce_block,
        )
        if rank_pad_rows:
          if use_overflow:
            raise NotImplementedError(
                "roe_fuse_routing_into_token_ag does not support"
                " ep_overflow_mode='chunked'"
            )
          routing_kwargs["rank_pad_rows"] = rank_pad_rows
        # Routing tables form the `moe.roe_routing` save region; inert unless
        # `compile.save_regions` lists it.
        use_presort = (
            self.roe_presort_routing
            and self._scale_before_down_proj
            and rank_pad_rows > 0
            and ids_all_GK.element_size() == 2
        )
        presort_unclamped_count = None
        with annotate_region(MOE_ROE_ROUTING):
          if use_overflow:
            (
                num_global_tokens_per_local_expert_e,
                token_ids_sorted_cap,
                window_slot_order_cap,
                start_count_2,
                src_rows,
                tokens,
                blocks,
                slot_order_M,
                unclamped_group_sizes_e,
                overflow_start_count_2,
            ) = roe_compute_routing_with_overflow(
                ids_all_GK.reshape(-1), rank_idx_i32, **routing_kwargs
            )
            # Chunk 0 is window-relative (`start_count_2[0] == 0`); the tail
            # indexes `slot_order_M` from the absolute window start.
            overflow_tables = (
                slot_order_M,
                unclamped_group_sizes_e,
                overflow_start_count_2[1],
            )
            overflow_start = overflow_start_count_2[0]
          elif use_presort:
            (
                num_global_tokens_per_local_expert_e,
                token_ids_sorted_cap,
                window_slot_order_cap,
                start_count_2,
                src_rows,
                tokens,
                blocks,
                window_scores_cap,
                presort_unclamped_count,
            ) = roe_compute_routing_presorted(
                ids_all_GK,
                rank_idx_i32,
                num_experts=self.num_experts,
                ep_size=ep_size,
                num_tokens_per_rank=num_tokens,
                top_k=self.top_k,
                num_out_tokens=num_out_rows,
                cap=cap,
                reduce_block_size=reduce_block,
                rank_pad_rows=rank_pad_rows,
                scores_dtype=scores_all_GK.dtype,
            )
            window_scores = (window_scores_cap,)
          else:
            if self.roe_sorted_row_scales and self._scale_before_down_proj:
              routing_kwargs["scores_flat_M"] = scores_all_GK.reshape(-1)
            (
                num_global_tokens_per_local_expert_e,
                token_ids_sorted_cap,
                window_slot_order_cap,
                start_count_2,
                src_rows,
                tokens,
                blocks,
                *window_scores,
            ) = roe_compute_routing(
                ids_all_GK.reshape(-1), rank_idx_i32, **routing_kwargs
            )
        valid_count = start_count_2[1]
        overflow_count = None
        if use_overflow:
          dropped_count = valid_count.new_zeros(())
          # Chunk 0 keeps `min(count, cap)` routes; the tail runs the rest.
          overflow_count = overflow_start_count_2[1] - valid_count
        elif is_capped:
          if presort_unclamped_count is not None:
            unclamped_count = presort_unclamped_count
          else:
            rel_ids_GK = ids_all_GK - rank_idx_i32 * e
            unclamped_count = (
                (rel_ids_GK >= 0) & (rel_ids_GK < e)
            ).sum(dtype=torch.int32)
          dropped_count = unclamped_count - valid_count
        else:
          dropped_count = valid_count.new_zeros(())
        if overflow_count is None and self.ep_overflow_mode == "chunked":
          overflow_count = valid_count.new_zeros(())  # Uncapped: no tail.
        self._record_dropped_count(x_TD, dropped_count, overflow_count)

      lhs_q_RD = None
      lhs_scale_R = None
      if self.ep_quantize_token_all_gather:
        if use_overflow:
          raise NotImplementedError(
              "ep_quantize_token_all_gather does not yet support"
              " ep_overflow_mode='chunked'"
          )
        x_all_q, x_all_scale_G, x_grad_carrier = x_all_GD
        routed_input_RD, lhs_q_RD, lhs_scale_R = _RoEQuantizedSortGather.apply(
            x_grad_carrier,
            x_all_q,
            x_all_scale_G,
            token_ids_sorted_cap,
            start_count_2,
            src_rows,
            tokens,
            blocks,
            self.fp8_token_gather,
            cap,
            self.top_k,
            self.roe_gather_block_size,
            reduce_block,
            self.roe_zero_pad_tail,
            tokens_3d,
        )
        x_all_GD = None
      else:
        routed_input_RD = roe_sort_gather(
            x_all_GD,
            token_ids_sorted_cap,
            start_count_2,
            src_rows,
            tokens,
            blocks,
            cap=cap,
            top_k=self.top_k,
            gather_block_size=gather_block,
            reduce_block_size=reduce_block,
            zero_pad_tail=self.roe_zero_pad_tail,
        )
      row_scale_R = None
      if self._scale_before_down_proj and window_scores:
        row_scale_R = roe_row_scales_from_window(
            scores_all_GK.reshape(-1),
            window_scores[0],
            window_slot_order_cap,
            start_count_2,
        )
      elif self._scale_before_down_proj:
        row_scale_R = roe_gather_row_scales(
            scores_all_GK.reshape(-1),
            window_slot_order_cap,
            start_count_2,
        )
      metadata = TpuRoEDispatchMetadata(
          token_indices_experts_sorted_N=token_ids_sorted_cap,
          valid_count=valid_count,
          dropped_count=dropped_count,
          row_scale_R=row_scale_R,
          lhs_q_RD=lhs_q_RD,
          lhs_scale_R=lhs_scale_R,
          num_global_tokens=num_out_rows,
          scores_flat_M=scores_all_GK.reshape(-1),
          window_slot_order_cap=window_slot_order_cap,
          start_count_2=start_count_2,
          src_rows=src_rows,
          tokens=tokens,
          blocks=blocks,
          gather_block_size=gather_block,
          reduce_block_size=reduce_block,
          zero_pad_tail=self.roe_zero_pad_tail,
          tokens_3d=tokens_3d,
          overflow=self._overflow_routing(
              overflow_tables,
              x_all_GD,
              scores_all_GK,
              cap,
              start_offset=overflow_start,
          ),
      )
      return routed_input_RD, num_global_tokens_per_local_expert_e, metadata

  def _dispatch_ring_of_experts(
      self,
      x_TD: torch.Tensor,
      topk_scores_TK: torch.Tensor,
      topk_expert_ids_TK: torch.Tensor,
      *,
      pre_gathered_ids_GK: torch.Tensor | None = None,
      pre_gathered_scores_GK: torch.Tensor | None = None,
  ) -> tuple[
      torch.Tensor,
      torch.Tensor,
      TpuRoEDispatchMetadata,
  ]:
    """Ring-of-Experts dispatch on the Pallas TensorCore kernels.

    All-gathers every EP rank's tokens, scores, and expert ids, then gathers
    the routes to this rank's local experts into a static ``[cap, D]``
    buffer. ``_resolve_ep_transport`` has already checked that these kernels
    can run (TPU, ``hidden_dim % 128 == 0``); there is no other production
    implementation. ``torchtitan/experiments/tpu/testing/roe_reference.py``
    holds a pure-PyTorch reference for tests.
    """
    x_all_GD, scores_all_GK, ids_all_GK = self.dispatch_roe_ag(
        x_TD,
        topk_scores_TK,
        topk_expert_ids_TK,
        pre_gathered_ids_GK=pre_gathered_ids_GK,
        pre_gathered_scores_GK=pre_gathered_scores_GK,
    )
    return self.dispatch_roe_gather(x_all_GD, scores_all_GK, ids_all_GK, x_TD)

  def _roe_unsort_only(
      self,
      routed_output_RD: torch.Tensor,
      metadata: TpuEpDispatchMetadata,
      x_TD: torch.Tensor,
  ) -> torch.Tensor | None:
    """Pure-TC RoE combine stage: weight, unsort, and reduce to `[G, D]`."""
    del x_TD
    if not isinstance(metadata, TpuRoEDispatchMetadata):
      raise TypeError(
          "Ring-of-Experts combine expects TpuRoEDispatchMetadata, got"
          f" {type(metadata).__name__}"
      )
    if metadata.num_global_tokens == 0:
      return None

    # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
        roe_unsort_combine,
        roe_unsort_reduce,
    )
    # pylint: enable=g-import-not-at-top

    with maybe_set_sparse_mesh():
      if metadata.row_scale_applied:
        partial_GD = roe_unsort_reduce(
            routed_output_RD,
            metadata.token_indices_experts_sorted_N,
            metadata.start_count_2,
            metadata.src_rows,
            metadata.tokens,
            metadata.blocks,
            num_out_tokens=metadata.num_global_tokens,
            top_k=self.top_k,
            gather_block_size=metadata.gather_block_size,
            reduce_block_size=metadata.reduce_block_size,
            out_3d=metadata.tokens_3d,
        )
      else:
        partial_GD = roe_unsort_combine(
            routed_output_RD,
            metadata.scores_flat_M,
            metadata.token_indices_experts_sorted_N,
            metadata.window_slot_order_cap,
            metadata.start_count_2,
            metadata.src_rows,
            metadata.tokens,
            metadata.blocks,
            num_out_tokens=metadata.num_global_tokens,
            top_k=self.top_k,
            gather_block_size=metadata.gather_block_size,
            reduce_block_size=metadata.reduce_block_size,
            zero_pad_tail=metadata.zero_pad_tail,
            out_3d=metadata.tokens_3d,
        )
      return self._apply_overflow_tail(partial_GD, metadata)

  def combine_roe_rs(
      self,
      partial_GD: torch.Tensor | None,
      x_TD: torch.Tensor,
  ) -> torch.Tensor:
    """Pure-collective RoE combine stage: reduce-scatter pre-reduced `[G, D]`."""
    if partial_GD is None:
      return x_TD.new_zeros(x_TD.shape)
    assert self.ep_mesh is not None
    # With the 3D layout (`metadata.tokens_3d`), `partial_GD` (and the
    # overflow tail's sum) is `[G, D // 128, 128]`: reduce-scatter it in
    # that layout and reshape only this rank's tokens back.
    with maybe_set_sparse_mesh():
      pg = self.ep_mesh.get_group()
      out_TD = _EpReduceScatter.apply(partial_GD, self.ep_mesh, pg)
      if out_TD.shape[0] != x_TD.shape[0]:
        # `roe_fuse_routing_into_token_ag`: drop the (zero) routing rows that
        # follow this rank's tokens.
        out_TD = out_TD[: x_TD.shape[0]]
      return out_TD.reshape(x_TD.shape)

  def _combine_ring_of_experts(
      self,
      routed_output_RD: torch.Tensor,
      metadata: TpuEpDispatchMetadata,
      x_TD: torch.Tensor,
  ) -> torch.Tensor:
    """Weights, unsorts, and reduces expert outputs, then reduce-scatters them."""
    assert self.ep_mesh is not None
    partial_GD = self._roe_unsort_only(routed_output_RD, metadata, x_TD)
    return self.combine_roe_rs(partial_GD, x_TD)

  def _warn_unquantized_token_transport(self, transport: str) -> None:
    """Warns once that ``transport`` leaves the tokens unquantized.

    ``ep_quantize_token_all_gather`` quantizes only the Ring-of-Experts token
    all-gather. An explicit non-RoE transport raises at construction, but
    "auto" picks per shape (RoE needs ``ep_size <= top_k``, a TPU and
    ``hidden_dim % 128 == 0``), and an unset transport runs upstream's
    all-to-all, so those dispatch BF16 tokens with only this warning.
    """
    if not self.ep_quantize_token_all_gather or (
        self._warned_unquantized_transport
    ):
      return
    # Dynamo cannot trace the attribute write or the logger call; make_fx and
    # eager run them as Python.
    if torch.compiler.is_compiling():
      return
    self._warned_unquantized_transport = True
    logger.warning(
        "ep_quantize_token_all_gather has no effect: ep_transport=%r resolved"
        " to %r, which dispatches BF16 tokens; only the Ring-of-Experts token"
        " all-gather is quantized.",
        self.ep_transport,
        transport,
    )

  @annotate_fn({"EP": "dispatch"})
  def dispatch(
      self,
      x_TD: torch.Tensor,
      topk_scores_TK: torch.Tensor,
      topk_expert_ids_TK: torch.Tensor,
      num_local_tokens_per_expert_E: torch.Tensor,
      *,
      pre_gathered_ids_GK: torch.Tensor | None = None,
      pre_gathered_scores_GK: torch.Tensor | None = None,
  ) -> tuple[
      torch.Tensor,
      torch.Tensor,
      (
          AllToAllDispatchMetadata
          | LocalDispatchMetadata
          | TpuEpDispatchMetadata
      ),
  ]:
    if self.ep_mesh is None and self.reuse_inverse_perm:
      # `reuse_inverse_perm`: carry the inverse permutation to combine.
      (
          routed_input_RD,
          token_indices_experts_sorted_N,
          topk_scores_experts_sorted_N,
          inverse_N,
      ) = self._local_reorder(
          x_TD, topk_scores_TK, topk_expert_ids_TK, return_inverse=True
      )
      metadata = TpuLocalDispatchMetadata(
          token_indices_experts_sorted_N=token_indices_experts_sorted_N,
          topk_scores_experts_sorted_N=topk_scores_experts_sorted_N,
          inverse_permutation_N=inverse_N,
      )
      return routed_input_RD, num_local_tokens_per_expert_E, metadata
    if self.ep_mesh is None or self.ep_transport == "all_to_all":
      if self.ep_mesh is not None:
        self._warn_unquantized_token_transport("all_to_all")
      return super().dispatch(
          x_TD,
          topk_scores_TK,
          topk_expert_ids_TK,
          num_local_tokens_per_expert_E,
      )

    if self._ep_rank_holder_ref is None or self._ep_rank_holder_ref() is None:
      raise RuntimeError(
          f"ep_transport={self.ep_transport!r} requires"
          " TpuAllToAllTokenDispatcher to be bound to a TpuRoutedExperts owner"
          " via bind_ep_rank_holder under EP > 1."
      )
    ep_size = self.ep_mesh.size()
    resolved_transport = self._resolve_ep_transport(ep_size, x_TD)
    if resolved_transport != "ring_of_experts":
      self._warn_unquantized_token_transport(resolved_transport)

    if resolved_transport == "ring_of_experts":
      roe_kwargs = {}
      if pre_gathered_ids_GK is not None:
        roe_kwargs["pre_gathered_ids_GK"] = pre_gathered_ids_GK
      if pre_gathered_scores_GK is not None:
        roe_kwargs["pre_gathered_scores_GK"] = pre_gathered_scores_GK
      return self._dispatch_ring_of_experts(
          x_TD,
          topk_scores_TK,
          topk_expert_ids_TK,
          **roe_kwargs,
      )

    e = self.num_experts // ep_size
    (
        routed_input_ND,
        token_indices_experts_sorted_N,
        topk_scores_experts_sorted_N,
    ) = self._local_reorder(x_TD, topk_scores_TK, topk_expert_ids_TK)

    num_routed = routed_input_ND.shape[0]
    worst_case_rows = ep_size * max(num_routed, 1)
    r_static = self._ep_buffer_capacity(num_routed, ep_size)
    is_capped = r_static < worst_case_rows
    if is_capped and self.ep_overflow_mode == "chunked":
      raise NotImplementedError(
          "ep_overflow_mode='chunked' supports ep_transport='ring_of_experts'"
          " only; ragged_all_to_all would need a dynamic number of overflow"
          " all-to-alls. Use ring_of_experts, or 'drop'."
      )
    # `ragged_3d_tokens`: send tile-aligned (rank, expert) segments of
    # `send_rows` padded rows, in units of `tile` rows (dropless only).
    tile = self._ragged_tile_rows(x_TD, is_capped, num_routed)
    send_rows = num_routed
    if tile > 1:
      send_rows = _tile_padded_rows(num_routed, self.num_experts, tile)
      r_static = ep_size * send_rows

    with maybe_set_sparse_mesh():
      pg = self.ep_mesh.get_group()
      with torch.no_grad():
        with annotate_region(MOE_ROUTING):
          # Integer on purpose: TpuGraphTrainer's Splash and FSDP passes skip
          # integer gathers, so they never take this one for a weight gather.
          local_counts_E = num_local_tokens_per_expert_E.to(
              torch.int32
          ).reshape(-1)
          all_sizes_SE = (
              self._gather_expert_counts(local_counts_E, pg, ep_size)
              .to(torch.int32)
              .reshape(ep_size, self.num_experts)
          )
        real_sizes_SE = all_sizes_SE
        tile_pos_N = tile_src_P = None
        if tile > 1:
          # From here on every size and offset counts padded rows.
          all_sizes_SE = (all_sizes_SE + (tile - 1)) // tile * tile
          tile_pos_N, tile_src_P = _tile_padding_maps(
              local_counts_E, num_routed, send_rows, tile
          )
        counts_SDE = all_sizes_SE.view(ep_size, ep_size, e)
        all_send_offsets_SE = (
            int_cumsum(all_sizes_SE, -1) - all_sizes_SE
        )

        recv_flat_D_eS = counts_SDE.permute(1, 2, 0).reshape(
            ep_size, e * ep_size
        )
        rank_idx = self._get_ep_local_rank_tensor(x_TD)
        if is_capped:
          untrunc_recv_sizes = (
              torch.index_select(counts_SDE, 1, rank_idx)
              .reshape(-1)
              .contiguous()
          )
          recv_cum_D_eS = int_cumsum(recv_flat_D_eS, -1)
          clamped_recv_cum_D_eS = torch.clamp(recv_cum_D_eS, max=r_static)
          prev_clamped_D_eS = F.pad(clamped_recv_cum_D_eS[:, :-1], (1, 0))
          eff_recv_flat_D_eS = clamped_recv_cum_D_eS - prev_clamped_D_eS
          eff_counts_SDE = (
              eff_recv_flat_D_eS.view(ep_size, e, ep_size)
              .permute(2, 0, 1)
              .contiguous()
          )
          eff_sizes_SE = eff_counts_SDE.reshape(ep_size, self.num_experts)
        else:
          eff_recv_flat_D_eS = recv_flat_D_eS
          eff_counts_SDE = counts_SDE
          eff_sizes_SE = all_sizes_SE

        write_off_DES = (
            int_cumsum(eff_recv_flat_D_eS, -1)
            - eff_recv_flat_D_eS
        ).view(ep_size, e, ep_size)

        disp_input_offsets = (
            torch.index_select(all_send_offsets_SE, 0, rank_idx)
            .reshape(-1)
            .contiguous()
        )
        disp_send_sizes = (
            torch.index_select(eff_sizes_SE, 0, rank_idx)
            .reshape(-1)
            .contiguous()
        )
        disp_output_offsets = (
            torch.index_select(write_off_DES, 2, rank_idx)
            .reshape(-1)
            .contiguous()
        )
        disp_recv_sizes = (
            torch.index_select(eff_counts_SDE, 1, rank_idx)
            .reshape(-1)
            .contiguous()
        )

        comb_input_offsets = (
            torch.index_select(write_off_DES, 0, rank_idx)
            .squeeze(0)
            .transpose(0, 1)
            .reshape(-1)
            .contiguous()
        )
        comb_send_sizes = disp_recv_sizes
        comb_output_offsets = (
            torch.index_select(
                all_send_offsets_SE.view(ep_size, ep_size, e), 1, rank_idx
            )
            .reshape(-1)
            .contiguous()
        )
        comb_recv_sizes = disp_send_sizes

        num_global_tokens_per_local_expert_e = disp_recv_sizes.view(
            ep_size, e
        ).sum(dim=0, dtype=torch.int32)
        valid_count = num_global_tokens_per_local_expert_e.sum(
            dtype=torch.int32
        )
        if tile > 1:
          # Routed rows, not counting the padding (the group sizes do).
          valid_count = torch.index_select(
              real_sizes_SE.view(ep_size, ep_size, e), 1, rank_idx
          ).sum(dtype=torch.int32)
        if is_capped:
          dropped_count = untrunc_recv_sizes.sum(dtype=torch.int32) - valid_count
        else:
          dropped_count = valid_count.new_zeros(())
        # Chunked overflow rejects a capped ragged buffer, so nothing overflows.
        self._record_dropped_count(
            x_TD,
            dropped_count,
            (
                valid_count.new_zeros(())
                if self.ep_overflow_mode == "chunked"
                else None
            ),
        )

      # Marked so the tpu_selective policy can save the received rows
      # (``--compile.save_regions moe.ep_dispatch``) instead of repeating the
      # dispatch all-to-all when backward recomputes the layer.
      uninit_expert_rows, uninit_routed_rows = (
          self._uninitialized_receive_rows(is_capped)
      )
      dim = routed_input_ND.shape[-1]
      scores_N = topk_scores_experts_sorted_N
      if tile > 1:
        routed_input_ND = _PadRows.apply(routed_input_ND, tile_src_P, tile_pos_N)
        scores_N = _PadRows.apply(scores_N, tile_src_P, tile_pos_N)
      a2a_sizes = [
          _in_tiles(t, tile)
          for t in (
              disp_input_offsets,
              disp_send_sizes,
              disp_output_offsets,
              disp_recv_sizes,
              comb_input_offsets,
              comb_send_sizes,
              comb_output_offsets,
              comb_recv_sizes,
          )
      ]
      with annotate_region(MOE_EP_DISPATCH):
        routed_input_RD = self._ragged_all_to_all(
            routed_input_ND.reshape(-1, tile, dim)
            if tile > 1
            else routed_input_ND,
            r_static // tile,
            *a2a_sizes,
            pg,
            fwd_uninitialized_output=uninit_expert_rows,
            bwd_uninitialized_output=uninit_routed_rows,
        ).reshape(r_static, dim)
        row_scale_R = None
        if self._scale_before_down_proj:
          row_scale_R = self._ragged_all_to_all(
              scores_N.reshape(-1, tile),
              r_static // tile,
              *a2a_sizes,
              pg,
              fwd_uninitialized_output=uninit_expert_rows,
              bwd_uninitialized_output=uninit_routed_rows,
          ).reshape(r_static)

    metadata = TpuRaggedDispatchMetadata(
        token_indices_experts_sorted_N=token_indices_experts_sorted_N,
        topk_scores_experts_sorted_N=topk_scores_experts_sorted_N,
        routed_rows=send_rows,
        disp_input_offsets=disp_input_offsets,
        disp_send_sizes=disp_send_sizes,
        disp_output_offsets=disp_output_offsets,
        disp_recv_sizes=disp_recv_sizes,
        comb_input_offsets=comb_input_offsets,
        comb_send_sizes=comb_send_sizes,
        comb_output_offsets=comb_output_offsets,
        comb_recv_sizes=comb_recv_sizes,
        valid_count=valid_count,
        dropped_count=dropped_count,
        row_scale_R=row_scale_R,
        is_capped=is_capped,
        ragged_tile_rows=tile,
        tile_pos_N=tile_pos_N,
        tile_src_P=tile_src_P,
    )
    return routed_input_RD, num_global_tokens_per_local_expert_e, metadata

  @annotate_fn({"EP": "combine"})
  def combine(
      self,
      routed_output_RD: torch.Tensor,
      metadata: (
          AllToAllDispatchMetadata
          | LocalDispatchMetadata
          | TpuEpDispatchMetadata
      ),
      x_TD: torch.Tensor,
  ) -> torch.Tensor:
    if self.ep_mesh is not None and self.ep_transport == "all_to_all":
      return super().combine(routed_output_RD, metadata, x_TD)

    if self.ep_mesh is None:
      # EP=1: the rows are already this rank's own routes.
      assert isinstance(metadata, LocalDispatchMetadata)
      routed_output_ND = routed_output_RD
      row_scale_applied = False
    elif not isinstance(metadata, TpuRaggedDispatchMetadata):
      # Ring-of-Experts weights and reduces inside its own combine.
      assert isinstance(metadata, TpuEpDispatchMetadata), type(metadata)
      return self._combine_ring_of_experts(routed_output_RD, metadata, x_TD)
    else:
      # Ragged EP: return each route's row to its source rank first. The
      # returned rows are in the same expert-sorted order as local dispatch,
      # so the same fixed-K reduction applies.
      row_scale_applied = metadata.row_scale_applied
      uninit_expert_rows, uninit_routed_rows = (
          self._uninitialized_receive_rows(metadata.is_capped)
      )
      tile = metadata.ragged_tile_rows
      dim = routed_output_RD.shape[-1]
      with maybe_set_sparse_mesh():
        pg = self.ep_mesh.get_group()
        routed_output_ND = self._ragged_all_to_all(
            routed_output_RD.reshape(-1, tile, dim)
            if tile > 1
            else routed_output_RD,
            metadata.routed_rows // tile,
            *(
                _in_tiles(t, tile)
                for t in (
                    metadata.comb_input_offsets,
                    metadata.comb_send_sizes,
                    metadata.comb_output_offsets,
                    metadata.comb_recv_sizes,
                    metadata.disp_input_offsets,
                    metadata.disp_send_sizes,
                    metadata.disp_output_offsets,
                    metadata.disp_recv_sizes,
                )
            ),
            pg,
            fwd_uninitialized_output=uninit_routed_rows,
            bwd_uninitialized_output=uninit_expert_rows,
        ).reshape(metadata.routed_rows, dim)
        if tile > 1:
          routed_output_ND = _UnpadRows.apply(
              routed_output_ND, metadata.tile_pos_N, metadata.tile_src_P
          )

    if not row_scale_applied:
      if self.fuse_route_score_backward:
        routed_output_ND = scale_route_weights(
            routed_output_ND,
            metadata.topk_scores_experts_sorted_N,
        )
      else:
        routed_output_ND = (
            routed_output_ND.float()
            * metadata.topk_scores_experts_sorted_N.reshape(-1, 1)
        ).to(routed_output_ND.dtype)
    return stable_grouped_reduce(
        routed_output_ND,
        metadata.token_indices_experts_sorted_N,
        self.top_k,
        inverse_N=getattr(metadata, "inverse_permutation_N", None),
        bf16_combine=self.bf16_combine,
    )


# Custom FX node metadata on each EP chunk's `_ChunkWeight` node; read by
# `insert_ep_chunk_barriers`, which keeps the shared expert weight it reads out
# of the chunk barriers.
_EP_CHUNK_WEIGHT_KEY = "ep_chunk_weight"


class _Fp32GradAccumulator(torch.autograd.Function):
  """An FP32 sum point for the gradients ``_ChunkWeight`` sends to ``weight``.

  The forward returns a storage-free FP32 tensor with the weight's shape (a
  scalar zero expanded with zero strides). Each EP chunk's ``_ChunkWeight``
  returns its weight gradient, widened to FP32, as this tensor's gradient, so
  autograd sums the chunks' gradients in FP32. The backward rounds the sum to
  the weight's dtype once.
  """

  @staticmethod
  def forward(ctx, weight: torch.Tensor) -> torch.Tensor:
    ctx.set_materialize_grads(False)
    ctx.weight_dtype = weight.dtype
    return weight.new_zeros((), dtype=torch.float32).expand(weight.shape)

  @staticmethod
  def spmd_typecheck(result, *, weight):
    spmd.rules.output(result, weight)

  @staticmethod
  @once_differentiable
  def backward(ctx, grad_fp32: torch.Tensor | None):
    if grad_fp32 is None:
      return None
    return grad_fp32.to(ctx.weight_dtype)


class _ChunkWeight(torch.autograd.Function):
  """Returns ``weight`` and sends its gradient to ``accumulator`` in FP32.

  Every chunk's matmul reads the same ``weight`` tensor, so backward saves one
  copy of it however many chunks there are.
  """

  @staticmethod
  def forward(
      ctx, weight: torch.Tensor, accumulator: torch.Tensor
  ) -> torch.Tensor:
    del accumulator  # Only routes the gradient.
    ctx.set_materialize_grads(False)
    return weight

  @staticmethod
  def spmd_typecheck(result, *, weight, accumulator):
    spmd.rules.ignore(accumulator)
    spmd.rules.output(result, weight)

  @staticmethod
  @once_differentiable
  def backward(ctx, grad_weight: torch.Tensor | None):
    if grad_weight is None:
      return None, None
    return None, grad_weight.float()


# Trace-time capture slot ``[target, payload, calls]`` used by LayerStack's
# model-agnostic 2-microbatch MoE pipeline. Set and restored symmetrically
# inside a single traced forward call so no side effect escapes.
_ACTIVE_ROUTED_CAPTURE: list[Any] | None = None


def begin_routed_experts_capture(
    target: "TpuRoutedExperts",
) -> tuple[list[Any], list[Any] | None]:
  """Start intercepting ``target.forward(...)`` calls; returns ``(slot, prev)``."""
  global _ACTIVE_ROUTED_CAPTURE
  prev = _ACTIVE_ROUTED_CAPTURE
  slot: list[Any] = [target, None, 0]
  _ACTIVE_ROUTED_CAPTURE = slot
  return slot, prev


def end_routed_experts_capture(prev: list[Any] | None) -> None:
  """Restore the previous routed-experts capture slot."""
  global _ACTIVE_ROUTED_CAPTURE
  _ACTIVE_ROUTED_CAPTURE = prev


class TpuRoutedExperts(RoutedExperts):
  """Routed experts that can apply the routing scores before W2.

  W2 is linear, so scaling its input rows gives the same result as scaling its
  output rows. Scaling the input makes the score gradient
  ``rowsum(hidden * dHidden)``, which does not read the W2 output, so a
  rematerializing backward no longer recomputes the W2 forward. Only rounding
  changes: each BF16 hidden row is scaled in FP32 and rounded before W2,
  instead of each W2 output row after it. Under EP > 1, the TPU transports
  (``ring_of_experts``, ``ragged_all_to_all``, ``auto``) carry per-row routing
  weights to the expert rank and skip the post-W2 weight multiply in combine.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(RoutedExperts.Config):
    scale_before_down_proj: bool = False
    num_token_chunks: int = 1
    max_inflight_chunks: int = 2
    accumulate_chunk_weight_grads_fp32: bool = True
    pack_routing_all_gather: bool = False
    roe_bf16_fused_bwd_gather: bool = False

  def __init__(self, config: Config):
    super().__init__(config)
    # Capacity-bounded EP only, enabled by ``configure_ep_drop_stats``: each
    # forward's ``[dropped, total]`` route counts. A plain attribute, not a
    # buffer, because TpuGraphTrainer does not write buffer updates made inside
    # a traced step back to the module; the step returns these as an output.
    self.collect_ep_drop_stats = False
    self._last_ep_drop_stats_2: torch.Tensor | None = None
    # With ``ep_overflow_mode="chunked"`` (dropped is always 0): the int32
    # count of this rank's routes the overflow tail ran, i.e. its depth.
    self._last_ep_overflow_count: torch.Tensor | None = None
    # Total routes targeting this rank's experts (valid + dropped + overflow),
    # for computing bounded per-rank drop rates (dropped / received).
    self._last_ep_received_count: torch.Tensor | None = None
    # EP load stats, enabled by ``configure_ep_load_stats`` (dropless too):
    # each forward's most-loaded token chunk on this rank, as int32
    # ``[routed_rows, balanced_rows]``. ``routed_rows`` counts the routes to
    # this rank's experts before any capacity cap, and ``balanced_rows`` is
    # the chunk's even share, its tokens times top_k. A plain attribute for
    # the same reason as the drop stats.
    self.collect_ep_load_stats = False
    self._last_ep_load_stats_2: torch.Tensor | None = None
    # Optional sink buffers injected via ``functional_call`` inside a
    # ``LayerStack`` scan/loop body so the body writes into a fresh local
    # tensor and returns it as a scan output without mutating ``self``.
    # ``None`` by default (omitted by ``named_buffers()`` and ``state_dict()``).
    self.register_buffer("_ep_load_stats_out_2", None, persistent=False)
    self.register_buffer("_ep_drop_stats_out_4", None, persistent=False)
    if config.num_token_chunks < 1:
      raise ValueError(
          f"num_token_chunks must be >= 1, got {config.num_token_chunks}"
      )
    if config.max_inflight_chunks < 1:
      raise ValueError(
          f"max_inflight_chunks must be >= 1, got {config.max_inflight_chunks}"
      )
    self.num_token_chunks = config.num_token_chunks
    self.max_inflight_chunks = config.max_inflight_chunks
    self.accumulate_chunk_weight_grads_fp32 = (
        config.accumulate_chunk_weight_grads_fp32
    )
    self.pack_routing_all_gather = config.pack_routing_all_gather
    self.roe_bf16_fused_bwd_gather = config.roe_bf16_fused_bwd_gather
    self._warned_chunk_snap: set[tuple[int, int]] = set()
    self.scale_before_down_proj = config.scale_before_down_proj
    if self.roe_bf16_fused_bwd_gather and not self.scale_before_down_proj:
      raise ValueError(
          "roe_bf16_fused_bwd_gather requires scale_before_down_proj=True"
      )
    if not self.scale_before_down_proj:
      return
    if not isinstance(self.token_dispatcher, TpuAllToAllTokenDispatcher):
      raise ValueError(
          "scale_before_down_proj requires TpuAllToAllTokenDispatcher"
      )
    if self.token_dispatcher.fuse_route_score_backward:
      raise ValueError(
          "fuse_route_score_backward fuses the score multiply after W2, which"
          " scale_before_down_proj removes; enable only one"
      )
    self.token_dispatcher.enable_row_scale_dispatch()

  def _init_self_buffers(
      self, *, buffer_device: torch.device | None = None
  ) -> None:
    super()._init_self_buffers(buffer_device=buffer_device)
    ep_mesh = getattr(self, "_ep_mesh", None)
    if ep_mesh is not None and "_ep_local_rank" in self._buffers:
      target_dev = (
          buffer_device
          if buffer_device is not None
          else self._ep_local_rank.device
      )
      self._ep_local_rank = torch.tensor(
          [int(ep_mesh.get_local_rank())], dtype=torch.long
      ).to(device=target_dev)

  def _parallelize(self, parallelism_context) -> None:
    # Upstream's `all_to_all` transport keeps routing scores on the source rank
    # while W2 runs on the expert's rank after dispatch. The TPU EP transports
    # (`ring_of_experts`, `ragged_all_to_all`, `auto`) move per-row scores to
    # the expert rank, so only `all_to_all` must be refused here.
    dispatcher = getattr(self, "token_dispatcher", None)
    ep_transport = getattr(dispatcher, "ep_transport", "all_to_all")
    if (
        self.scale_before_down_proj
        and parallelism_context.get_optional_mesh("ep") is not None
        and ep_transport == "all_to_all"
    ):
      raise ValueError(
          "scale_before_down_proj with ep_transport='all_to_all' requires"
          " expert_parallel_degree=1; use ep_transport in ('ring_of_experts',"
          " 'ragged_all_to_all', 'auto') or disable it to run expert"
          " parallelism"
      )
    ep_mesh = parallelism_context.get_optional_mesh("ep")
    # An explicit Ring-of-Experts transport that cannot run fails here rather
    # than in the first forward when the mesh says so; dispatch checks again
    # with the real hidden size.
    mesh_device_type = getattr(ep_mesh, "device_type", None)
    if (
        isinstance(dispatcher, TpuAllToAllTokenDispatcher)
        and ep_transport == "ring_of_experts"
        and isinstance(mesh_device_type, str)
    ):
      reason = dispatcher.ring_of_experts_unsupported_reason(mesh_device_type)
      if reason is not None:
        raise ValueError(_ring_of_experts_unavailable_message(reason))
    # The chunked overflow tail runs the BF16 overflow weights, not the FP8
    # path, so the two halves of one layer would disagree on precision.
    if (
        ep_mesh is not None
        and isinstance(dispatcher, TpuAllToAllTokenDispatcher)
        and dispatcher.ep_overflow_mode == "chunked"
        and getattr(self.inner_experts, "use_fp8_grouped_mm", False)
    ):
      raise NotImplementedError(
          "use_fp8_grouped_mm with ep_overflow_mode='chunked' is not supported"
          " under expert parallelism yet; use ep_overflow_mode='drop' or"
          " ep_capacity_factor=None (dropless)"
      )
    super()._parallelize(parallelism_context)
    if ep_mesh is not None and isinstance(dispatcher, TpuAllToAllTokenDispatcher):
      dispatcher.ep_mesh = ep_mesh
    if ep_mesh is not None and callable(getattr(ep_mesh, "get_local_rank", None)):
      if ep_transport in ("ragged_all_to_all", "ring_of_experts", "auto"):
        self._ep_mesh = ep_mesh
        param = next(self.parameters(), None)
        param_dev = param.device if param is not None else torch.device("cpu")
        rank_buf = (
            torch.empty((1,), dtype=torch.long, device="meta")
            if param_dev.type == "meta"
            else torch.tensor(
                [int(ep_mesh.get_local_rank())], dtype=torch.long
            ).to(device=param_dev)
        )
        self.register_buffer("_ep_local_rank", rank_buf, persistent=False)
        dispatcher.bind_ep_rank_holder(self)
        if isinstance(dispatcher, TpuAllToAllTokenDispatcher) and not getattr(
            self.inner_experts, "use_pallas_grouped_mm", False
        ):
          dispatcher.roe_zero_pad_tail = True
        if isinstance(dispatcher, TpuAllToAllTokenDispatcher) and (
            not getattr(self.inner_experts, "use_pallas_grouped_mm", False)
            or getattr(self.inner_experts, "use_fp8_grouped_mm", False)
        ):
          # Only the Pallas BF16 grouped matmuls are known to stay inside
          # `sum(group_sizes)`; FP8's dynamic absmax reads every row.
          dispatcher.ragged_uninitialized_buffers = False

  @property
  def ep_capacity_bounded(self) -> bool:
    """Whether this layer runs a TPU EP transport with a capped expert buffer."""
    return (
        getattr(self, "_ep_mesh", None) is not None
        and getattr(self.token_dispatcher, "ep_capacity_factor", None)
        is not None
    )

  @property
  def ep_load_stats_supported(self) -> bool:
    """Whether this layer's TPU EP transport can record load stats."""
    return getattr(self, "_ep_mesh", None) is not None

  def _update_ep_drop_stats(
      self, dropped_count: torch.Tensor, num_tokens: int
  ) -> None:
    """Records this forward's ``[dropped, total]`` local routes, int32 ``[2]``.

    ``total`` is ``num_tokens * top_k`` and includes ``padding_mask_T``
    padding routes, which are never dropped.
    """
    with torch.no_grad():
      dropped = dropped_count.to(torch.int32).reshape(())
      total = torch.full_like(dropped, num_tokens * self.token_dispatcher.top_k)
      self._last_ep_drop_stats_2 = torch.stack([dropped, total])

  def ep_drop_stats_from_metadata(
      self,
      chunk_metadata: list[TpuEpDispatchMetadata],
      chunk_tokens: int,
  ) -> torch.Tensor:
    """Returns int32 ``[dropped, total, overflow, received]`` summed over chunks.

    ``dropped``, ``overflow`` and ``received`` (``valid + dropped + overflow``)
    count routes targeting this rank's experts; ``total`` counts the
    ``len(chunk_metadata) * chunk_tokens * top_k`` routes this rank sent.
    Note: when returned through ``scan`` as ``float32`` ``ys``, all four
    counts are bit-exact up to ``2**24`` (16,777,216); for larger
    ``EP * T * top_k`` per-rank ``received`` loses <1e-7 relative precision.
    Public because ``LayerStack._run_moe_pipelined_layers`` calls it directly.
    """
    with torch.no_grad():
      dropped_chunks = []
      overflow_chunks = []
      received_chunks = []
      for metadata in chunk_metadata:
        dropped = metadata.dropped_count.to(torch.int32).reshape(())
        valid = metadata.valid_count.to(torch.int32).reshape(())
        overflow = (
            overflow_route_count(metadata.overflow).to(torch.int32).reshape(())
            if metadata.overflow is not None
            else dropped.new_zeros(())
        )
        dropped_chunks.append(dropped)
        overflow_chunks.append(overflow)
        received_chunks.append(valid + dropped + overflow)
      dropped_sum = torch.stack(dropped_chunks).sum(dtype=torch.int32)
      overflow_sum = torch.stack(overflow_chunks).sum(dtype=torch.int32)
      received_sum = torch.stack(received_chunks).sum(dtype=torch.int32)
      total = torch.full_like(
          dropped_sum,
          len(chunk_metadata) * chunk_tokens * self.token_dispatcher.top_k,
      )
      return torch.stack([dropped_sum, total, overflow_sum, received_sum])

  def _update_ep_drop_stats_from_metadata(
      self,
      chunk_metadata: list[TpuEpDispatchMetadata],
      chunk_tokens: int,
  ) -> None:
    """Records ``[dropped, total, overflow, received]`` from chunk metadata."""
    stats_4 = self.ep_drop_stats_from_metadata(chunk_metadata, chunk_tokens)
    if self._ep_drop_stats_out_4 is not None:
      with torch.no_grad():
        self._ep_drop_stats_out_4.copy_(
            stats_4.to(self._ep_drop_stats_out_4.dtype)
        )
    else:
      self._last_ep_drop_stats_2 = stats_4[:2]
      self._last_ep_overflow_count = (
          stats_4[2]
          if getattr(self.token_dispatcher, "ep_overflow_mode", "drop")
          == "chunked"
          else None
      )
      self._last_ep_received_count = stats_4[3]

  def _attach_overflow_weights(
      self,
      metadata,
      pre_unsharded_weights: tuple[torch.Tensor, ...] | None = None,
      weight_grad_accumulators: tuple[torch.Tensor | None, ...] | None = None,
  ):
    """Gives ``ep_overflow_mode="chunked"`` metadata the expert weights.

    Combine runs the routes past the capacity through these weights (the
    chunk's weights when chunking, so their gradients reach the same
    accumulators); metadata without overflow routing is returned unchanged.
    With ``weight_grad_accumulators`` (the EP chunk loop's FP32 accumulators,
    one per unsharded weight), the same layout transform turns them into
    FP32 gradient sinks for the tail, so its weight gradients are summed in
    FP32 without a round trip through the weights' dtype.
    """
    if (
        not isinstance(metadata, TpuEpDispatchMetadata)
        or metadata.overflow is None
    ):
      return metadata
    weights, activation = overflow_tail_weights(
        self.inner_experts, pre_unsharded_weights
    )
    sinks = None
    if weight_grad_accumulators is not None and all(
        acc is not None for acc in weight_grad_accumulators
    ):
      sinks, _ = overflow_tail_weights(
          self.inner_experts, tuple(weight_grad_accumulators)
      )
    return replace(
        metadata,
        overflow_weights=weights,
        overflow_activation=activation,
        overflow_weight_grad_sinks=sinks,
    )

  def ep_load_stats_from_metadata(
      self,
      chunk_metadata: list[TpuEpDispatchMetadata],
      chunk_tokens: int,
  ) -> torch.Tensor:
    """Returns int32 ``[routed_rows, balanced_rows]`` for the worst chunk.

    ``valid_count + dropped_count`` (plus ``overflow_route_count`` when
    ``ep_overflow_mode="chunked"`` routes overflow through the tail) is the
    routes this rank's experts received from a chunk before any capacity cap,
    on both static-shape transports and whether or not the buffer is capped.
    The chunks have equal sizes, so they share one balanced share,
    ``chunk_tokens * top_k``. Public because
    ``LayerStack._run_moe_pipelined_layers`` calls it directly.
    """
    with torch.no_grad():
      chunk_routed = []
      for metadata in chunk_metadata:
        routed = (metadata.valid_count + metadata.dropped_count).to(
            torch.int32
        ).reshape(())
        if metadata.overflow is not None:
          routed = routed + overflow_route_count(metadata.overflow)
        chunk_routed.append(routed)
      routed_rows = torch.stack(chunk_routed).amax()
      balanced_rows = torch.full_like(
          routed_rows, chunk_tokens * self.token_dispatcher.top_k
      )
      return torch.stack([routed_rows, balanced_rows])

  def _update_ep_load_stats(
      self,
      chunk_metadata: list[TpuEpDispatchMetadata],
      chunk_tokens: int,
  ) -> None:
    """Records the most-loaded chunk's ``[routed_rows, balanced_rows]``."""
    stats_2 = self.ep_load_stats_from_metadata(chunk_metadata, chunk_tokens)
    if self._ep_load_stats_out_2 is not None:
      with torch.no_grad():
        self._ep_load_stats_out_2.copy_(
            stats_2.to(self._ep_load_stats_out_2.dtype)
        )
    else:
      self._last_ep_load_stats_2 = stats_2

  def _ep_num_chunks(self, num_tokens: int, ep_size: int) -> int:
    """Returns the token chunks for a TPU EP forward of ``num_tokens`` tokens.

    That is ``num_token_chunks``, or the largest divisor of ``num_tokens``
    below it when it does not divide ``num_tokens``. A one-rank EP mesh or an
    empty batch runs one chunk.
    """
    if ep_size <= 1 or num_tokens == 0 or self.num_token_chunks == 1:
      return 1
    num_chunks = self.num_token_chunks
    if num_tokens % num_chunks != 0:
      num_chunks = next(
          d
          for d in range(min(num_chunks, num_tokens), 0, -1)
          if num_tokens % d == 0
      )
      # Dynamo cannot trace the set mutation or the logger call; make_fx
      # and eager run them as Python.
      if (
          not torch.compiler.is_compiling()
          and (num_tokens, num_chunks) not in self._warned_chunk_snap
      ):
        self._warned_chunk_snap.add((num_tokens, num_chunks))
        logger.warning(
            "%d tokens are not divisible by num_token_chunks=%d; using %d"
            " chunks (fewer chunks keep more EP buffers live).",
            num_tokens,
            self.num_token_chunks,
            num_chunks,
        )
    return num_chunks

  def ep_dispatch_stage(
      self,
      x_TD: torch.Tensor,
      topk_scores_TK: torch.Tensor,
      topk_expert_ids_TK: torch.Tensor,
      num_local_tokens_per_expert_E: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Runs only the EP dispatch stage (RoE/A2A all-gather + token sort)."""
    return self.token_dispatcher.dispatch(
        x_TD,
        topk_scores_TK,
        topk_expert_ids_TK,
        num_local_tokens_per_expert_E,
    )

  def ep_experts_stage(
      self,
      routed_input_RD: torch.Tensor,
      num_tokens_per_expert_e: torch.Tensor,
      metadata: Any,
      *,
      pre_unsharded_weights: tuple[torch.Tensor, ...] | None = None,
      experts_params: dict[str, torch.Tensor] | None = None,
      bf16_combine: Any | None = None,
  ) -> torch.Tensor:
    """Runs only the EP grouped-experts stage on already-dispatched tokens."""
    expert_kwargs = {}
    if pre_unsharded_weights is not None:
      expert_kwargs["pre_unsharded_weights"] = pre_unsharded_weights
    if bf16_combine is not None:
      expert_kwargs["bf16_combine"] = bf16_combine
    if self.scale_before_down_proj:
      if not isinstance(metadata, TpuEpDispatchMetadata):
        raise ValueError(
            "EP scale_before_down_proj requires TPU EP dispatch metadata, got"
            f" {type(metadata).__name__}"
        )
      if metadata.row_scale_R is None:
        raise ValueError(
            "scale_before_down_proj expected EP dispatch metadata with"
            " row_scale_R populated"
        )
      expert_kwargs["row_scale_R"] = metadata.row_scale_R
    if (
        isinstance(metadata, TpuEpDispatchMetadata)
        and metadata.lhs_q_RD is not None
    ):
      expert_kwargs["lhs_q_RD"] = metadata.lhs_q_RD
      expert_kwargs["lhs_scale_R"] = metadata.lhs_scale_R
    with maybe_set_sparse_mesh():
      if experts_params is not None:
        return functional_call(
            self.inner_experts,
            experts_params,
            (routed_input_RD, num_tokens_per_expert_e),
            expert_kwargs,
        )
      return self.inner_experts(
          routed_input_RD, num_tokens_per_expert_e, **expert_kwargs
      )

  def ep_combine_stage(
      self,
      routed_output_RD: torch.Tensor,
      metadata: Any,
      x_TD: torch.Tensor,
  ) -> torch.Tensor:
    """Runs only the EP combine stage (unpermute + RoE/A2A reduce-scatter)."""
    combine_metadata = (
        replace(metadata, row_scale_applied=True)
        if self.scale_before_down_proj
        else metadata
    )
    return self.token_dispatcher.combine(
        routed_output_RD, combine_metadata, x_TD
    )

  def ep_dispatch_ag_stage(
      self,
      x_TD: torch.Tensor,
      topk_scores_TK: torch.Tensor,
      topk_expert_ids_TK: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-SC RoE dispatch AG stage (no TC gather kernel)."""
    return self.token_dispatcher.dispatch_roe_ag(
        x_TD, topk_scores_TK, topk_expert_ids_TK
    )

  def ep_gather_experts_reduce_stage(
      self,
      x_all_GD: torch.Tensor,
      scores_all_GK: torch.Tensor,
      ids_all_GK: torch.Tensor,
      x_TD: torch.Tensor,
      *,
      experts_params: dict[str, torch.Tensor] | None = None,
      metadata_out: list[Any] | None = None,
  ) -> torch.Tensor | None:
    """Pure-TC RoE stage: routing + gather + grouped-experts GMM + unsort-reduce."""
    routed_input_RD, num_tokens_per_expert_e, metadata = (
        self.token_dispatcher.dispatch_roe_gather(
            x_all_GD, scores_all_GK, ids_all_GK, x_TD
        )
    )
    if metadata_out is not None:
      metadata_out.append(metadata)
    bf16_combine = None
    if (
        self.roe_bf16_fused_bwd_gather
        and getattr(self.inner_experts, "use_gmm_v2", False)
        and self.scale_before_down_proj
        and metadata.tokens_3d
        and metadata.overflow is None
        and metadata.num_global_tokens > 0
        and routed_input_RD.shape[0] % 32 == 0
        and (
            routed_input_RD.shape[1] % 1024 == 0
            or routed_input_RD.shape[1] in (256, 512)
        )
    ):
      from torchtitan.experiments.tpu.components.grouped_experts import (
          RoeFusedCombine,
      )

      use_direct_3d = (
          os.environ.get("TT_BF16_DIRECT_3D_GMM", "0") == "1"
          and routed_input_RD.shape[1] >= 1024
          and routed_input_RD.shape[1] % 1024 == 0
          and not metadata.zero_pad_tail
      )
      bf16_combine = RoeFusedCombine(
          token_indices=metadata.token_indices_experts_sorted_N,
          start_count=metadata.start_count_2,
          sorted_tokens=metadata.tokens,
          num_out_tokens=metadata.num_global_tokens,
          gather_block_size=metadata.gather_block_size,
          dx_tokens=x_all_GD if use_direct_3d else None,
          fused_bwd_gather=True,
          src_rows=metadata.src_rows,
          blocks=metadata.blocks,
          reduce_block_size=metadata.reduce_block_size,
          top_k=self.token_dispatcher.top_k,
      )
    routed_output_RD = self.ep_experts_stage(
        routed_input_RD,
        num_tokens_per_expert_e,
        metadata,
        experts_params=experts_params,
        bf16_combine=bf16_combine,
    )
    if bf16_combine is not None:
      return routed_output_RD
    combine_metadata = (
        replace(metadata, row_scale_applied=True)
        if self.scale_before_down_proj
        else metadata
    )
    return self.token_dispatcher._roe_unsort_only(
        routed_output_RD, combine_metadata, x_TD
    )

  def ep_combine_rs_stage(
      self,
      partial_GD: torch.Tensor | None,
      x_TD: torch.Tensor,
  ) -> torch.Tensor:
    """Pure-SC RoE combine RS stage (no TC unsort-reduce kernel)."""
    return self.token_dispatcher.combine_roe_rs(partial_GD, x_TD)

  def _ep_dispatch_experts_combine(
      self,
      x_TD: torch.Tensor,
      topk_scores_TK: torch.Tensor,
      topk_expert_ids_TK: torch.Tensor,
      num_local_tokens_per_expert_E: torch.Tensor,
      *,
      pre_unsharded_weights: tuple[torch.Tensor, ...] | None = None,
      weight_grad_accumulators: tuple[torch.Tensor | None, ...] | None = None,
      pre_gathered_ids_GK: torch.Tensor | None = None,
      pre_gathered_scores_GK: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, TpuEpDispatchMetadata]:
    """Runs one TPU EP dispatch, the experts and the combine.

    With ``scale_before_down_proj``, the experts apply the dispatched per-row
    routing weights before W2 and the combine skips the weight multiply.
    Returns the combined output and the dispatch metadata.
    """
    dispatch_kwargs = {}
    if pre_gathered_ids_GK is not None:
      dispatch_kwargs["pre_gathered_ids_GK"] = pre_gathered_ids_GK
    if pre_gathered_scores_GK is not None:
      dispatch_kwargs["pre_gathered_scores_GK"] = pre_gathered_scores_GK
    routed_input_RD, num_tokens_per_expert_e, metadata = (
        self.token_dispatcher.dispatch(
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            num_local_tokens_per_expert_E,
            **dispatch_kwargs,
        )
    )
    has_overflow = (
        isinstance(metadata, TpuEpDispatchMetadata)
        and metadata.overflow is not None
    )
    with maybe_set_sparse_mesh():
      if has_overflow and pre_unsharded_weights is None:
        # Unshard once for both chunk 0 and the overflow tail; FSDP2 would
        # reshard on return (and hand the tail sharded weights), so chunked
        # overflow with FSDP2 is rejected whether or not the experts define
        # `unshard_weights`.
        if isinstance(self.inner_experts, FSDPModule):
          raise NotImplementedError(
              "ep_overflow_mode='chunked' needs SimpleFSDP"
              " (--parallelism.use_simple_fsdp) so chunk 0 and the overflow"
              " tail share one expert weight all-gather."
          )
        if hasattr(self.inner_experts, "unshard_weights"):
          pre_unsharded_weights = self.inner_experts.unshard_weights()
      expert_kwargs = {}
      if pre_unsharded_weights is not None:
        expert_kwargs["pre_unsharded_weights"] = pre_unsharded_weights
      if self.scale_before_down_proj:
        if not isinstance(metadata, TpuEpDispatchMetadata):
          raise ValueError(
              "EP scale_before_down_proj requires TPU EP dispatch metadata, got"
              f" {type(metadata).__name__}"
          )
        if metadata.row_scale_R is None:
          raise ValueError(
              "scale_before_down_proj expected EP dispatch metadata with"
              " row_scale_R populated"
          )
        expert_kwargs["row_scale_R"] = metadata.row_scale_R
      if isinstance(metadata, TpuEpDispatchMetadata) and (
          metadata.lhs_q_RD is not None
      ):
        expert_kwargs["lhs_q_RD"] = metadata.lhs_q_RD
        expert_kwargs["lhs_scale_R"] = metadata.lhs_scale_R
      routed_output_RD = self.inner_experts(
          routed_input_RD, num_tokens_per_expert_e, **expert_kwargs
      )
      combine_metadata = (
          replace(metadata, row_scale_applied=True)
          if self.scale_before_down_proj
          else metadata
      )
      combine_metadata = self._attach_overflow_weights(
          combine_metadata, pre_unsharded_weights, weight_grad_accumulators
      )
    out_TD = self.token_dispatcher.combine(
        routed_output_RD, combine_metadata, x_TD
    )
    return out_TD, metadata

  def _forward_ep(
      self,
      x_TD: torch.Tensor,
      topk_scores_TK: torch.Tensor,
      topk_expert_ids_TK: torch.Tensor,
      num_local_tokens_per_expert_E: torch.Tensor,
      *,
      num_chunks: int,
  ) -> torch.Tensor:
    """The TPU EP forward over ``num_chunks`` token chunks.

    One chunk is a single dispatch, expert call and combine: the experts
    unshard their own weights, and the dispatcher records the dropped routes.
    Only ``num_chunks > 1`` unshards the expert weights once for all chunks,
    sums the chunks' weight gradients in FP32, tags each chunk for
    ``insert_ep_chunk_barriers``, counts each chunk's tokens per expert and
    records the dropped routes summed over the chunks. With load stats on,
    either path also records the most-loaded chunk's routed rows.
    """
    if num_chunks == 1:
      out_TD, metadata = self._ep_dispatch_experts_combine(
          x_TD,
          topk_scores_TK,
          topk_expert_ids_TK,
          num_local_tokens_per_expert_E,
      )
      if self.collect_ep_drop_stats and isinstance(
          metadata, TpuEpDispatchMetadata
      ):
        self._update_ep_drop_stats_from_metadata([metadata], x_TD.shape[0])
      if self.collect_ep_load_stats and isinstance(
          metadata, TpuEpDispatchMetadata
      ):
        self._update_ep_load_stats([metadata], x_TD.shape[0])
      return out_TD

    if isinstance(self.inner_experts, FSDPModule):
      raise NotImplementedError(
          "EP token chunking unshards the expert weights once per layer and"
          " needs SimpleFSDP (--parallelism.use_simple_fsdp); FSDP2 reshards"
          " them when the unshard call returns. Use num_token_chunks=1."
      )
    is_roe = (
        isinstance(self.token_dispatcher, TpuAllToAllTokenDispatcher)
        and self.token_dispatcher.resolve_ep_transport(x_TD)
        == "ring_of_experts"
    )
    needs_chunk_counts = not is_roe

    unsharded_weights = None
    weight_grad_accumulators = None
    if hasattr(self.inner_experts, "unshard_weights"):
      # Unshard the SimpleFSDP expert parameters once, outside the chunk loop
      # (`TpuGroupedExperts.unshard_weights` explains how its all-gathers keep
      # the experts' `module_fqn` for SimpleFSDP bucketing).
      with maybe_set_sparse_mesh():
        unsharded_weights = self.inner_experts.unshard_weights()
        # Sum the chunks' weight gradients in FP32 without an FP32 copy of
        # the weights: every chunk reads the unsharded weight itself (so
        # backward saves it once) through a `_ChunkWeight` that routes its
        # gradient, widened to FP32, to a storage-free accumulator.
        if self.accumulate_chunk_weight_grads_fp32 and torch.is_grad_enabled():
          weight_grad_accumulators = tuple(
              _Fp32GradAccumulator.apply(w)
              if w.requires_grad and w.dtype != torch.float32
              else None
              for w in unsharded_weights
          )

    x_chunks = x_TD.chunk(num_chunks, dim=0)
    score_chunks = topk_scores_TK.chunk(num_chunks, dim=0)
    id_chunks = topk_expert_ids_TK.chunk(num_chunks, dim=0)
    num_experts = num_local_tokens_per_expert_E.numel()

    # When ``pack_routing_all_gather`` is enabled, all-gather top-k expert ids
    # and routing scores ONCE per layer across EP instead of once per chunk
    # (cutting 2*num_chunks small routing AGs to 2, and num_chunks router-score
    # RSs to 1).
    ids_all_full = None
    scores_all_full = None
    t_chunk = x_TD.shape[0] // num_chunks
    ep_mesh = getattr(self.token_dispatcher, "ep_mesh", None)
    ep_size = ep_mesh.size() if ep_mesh is not None else 1
    if (
        is_roe
        and self.pack_routing_all_gather
        and ep_mesh is not None
        and x_TD.shape[0] % num_chunks == 0
        and x_TD.shape[0] > 0
    ):
      with maybe_set_sparse_mesh():
        pg = ep_mesh.get_group()
        with torch.no_grad(), annotate_region(MOE_ROUTING):
          ids_all_full = _ep_all_gather_impl(
              topk_expert_ids_TK.to(torch.int32).contiguous(),
              ep_mesh,
              pg,
          ).reshape(ep_size, num_chunks, t_chunk, -1)
        with annotate_region(MOE_EP_DISPATCH):
          scores_all_full = _EpAllGather.apply(
              topk_scores_TK, ep_mesh, pg
          ).reshape(ep_size, num_chunks, t_chunk, -1)

    out_chunks: list[torch.Tensor] = []
    dropped_chunks: list[torch.Tensor] = []
    overflow_chunks: list[torch.Tensor] = []
    drop_meta_chunks: list[TpuEpDispatchMetadata] = []
    load_chunks: list[TpuEpDispatchMetadata] = []
    # Sum the chunks' dropped routes eagerly, and when tracing only if this
    # layer returns drop stats from the step (dropless graphs are unchanged).
    record_eager_drops = isinstance(
        self.token_dispatcher, TpuAllToAllTokenDispatcher
    ) and (self.collect_ep_drop_stats or not _is_tracing(x_TD))
    for chunk_idx, (x_c, scores_c, ids_c) in enumerate(
        zip(x_chunks, score_chunks, id_chunks)
    ):
      with annotate({
          "ep_chunk_idx": chunk_idx,
          "ep_max_inflight_chunks": self.max_inflight_chunks,
      }):
        chunk_weights = unsharded_weights
        if weight_grad_accumulators is not None:
          with annotate({_EP_CHUNK_WEIGHT_KEY: True}):
            chunk_weights = tuple(
                w if acc is None else _ChunkWeight.apply(w, acc)
                for w, acc in zip(unsharded_weights, weight_grad_accumulators)
            )
        counts_c = (
            _tokens_per_expert(ids_c, num_experts)
            if needs_chunk_counts
            else num_local_tokens_per_expert_E
        )
        pre_ids_c = (
            ids_all_full[:, chunk_idx].reshape(ep_size * t_chunk, -1)
            if ids_all_full is not None
            else None
        )
        pre_scores_c = (
            scores_all_full[:, chunk_idx].reshape(ep_size * t_chunk, -1)
            if scores_all_full is not None
            else None
        )
        out_c, metadata_c = self._ep_dispatch_experts_combine(
            x_c,
            scores_c,
            ids_c,
            counts_c,
            pre_unsharded_weights=chunk_weights,
            weight_grad_accumulators=weight_grad_accumulators,
            pre_gathered_ids_GK=pre_ids_c,
            pre_gathered_scores_GK=pre_scores_c,
        )
        if (
            record_eager_drops
            and isinstance(metadata_c, TpuEpDispatchMetadata)
        ):
          dropped_chunks.append(metadata_c.dropped_count)
          if metadata_c.overflow is not None:
            overflow_chunks.append(overflow_route_count(metadata_c.overflow))
        if self.collect_ep_drop_stats and isinstance(
            metadata_c, TpuEpDispatchMetadata
        ):
          drop_meta_chunks.append(metadata_c)
        if self.collect_ep_load_stats and isinstance(
            metadata_c, TpuEpDispatchMetadata
        ):
          load_chunks.append(metadata_c)
        out_chunks.append(out_c)
    if drop_meta_chunks:
      self._update_ep_drop_stats_from_metadata(
          drop_meta_chunks, x_chunks[0].shape[0]
      )
    if dropped_chunks and isinstance(
        self.token_dispatcher, TpuAllToAllTokenDispatcher
    ):
      dropped_sum = torch.stack(dropped_chunks).sum(dtype=torch.int32)
      if overflow_chunks:
        overflow_sum = torch.stack(overflow_chunks).sum(dtype=torch.int32)
      elif self.token_dispatcher.ep_overflow_mode == "chunked":
        # Every chunk was uncapped (no tail): record 0, as `dispatch` does,
        # so overflow stat collection still sees a count.
        overflow_sum = dropped_sum.new_zeros(())
      else:
        overflow_sum = None
      self.token_dispatcher._record_dropped_count(
          x_TD, dropped_sum, overflow_sum
      )
    if load_chunks:
      self._update_ep_load_stats(load_chunks, x_chunks[0].shape[0])
    return torch.cat(out_chunks, dim=0)

  def forward(
      self,
      x_TD: torch.Tensor,
      topk_scores_TK: torch.Tensor,
      topk_expert_ids_TK: torch.Tensor,
      num_local_tokens_per_expert_E: torch.Tensor,
  ) -> torch.Tensor:
    capture = _ACTIVE_ROUTED_CAPTURE
    if capture is not None and capture[0] is self:
      capture[2] += 1
      if capture[2] > 1:
        raise RuntimeError(
            "begin_routed_experts_capture intercepted more than one "
            "TpuRoutedExperts.forward call in a single transformer block."
        )
      capture[1] = (
          x_TD,
          topk_scores_TK,
          topk_expert_ids_TK,
          num_local_tokens_per_expert_E,
      )
      return torch.zeros_like(x_TD)
    if self.collect_ep_load_stats and self._ep_load_stats_out_2 is None:
      # Cleared first, like the drop stats below, so a path that doesn't
      # record makes collect_ep_load_stat_tensors raise instead of reporting
      # a stale count. Skipped inside a LayerStack scan/loop body, where
      # ``_ep_load_stats_out_2`` receives the counts without mutating ``self``.
      self._last_ep_load_stats_2 = None
    if not self.collect_ep_drop_stats:
      return self._forward_impl(
          x_TD, topk_scores_TK, topk_expert_ids_TK, num_local_tokens_per_expert_E
      )
    # Every TPU EP dispatch path records its count in the dispatcher's
    # last_dropped_count (or via metadata in `_forward_ep`). Clear first so a
    # path that doesn't record makes collect_ep_drop_stat_tensors raise instead
    # of reporting stale counts. Skipped on ``self`` inside a LayerStack
    # scan/loop body, where ``_ep_drop_stats_out_4`` receives the counts
    # without mutating ``self``.
    if self._ep_drop_stats_out_4 is None:
      self._last_ep_drop_stats_2 = None
      self._last_ep_overflow_count = None
      self._last_ep_received_count = None
    self.token_dispatcher.last_dropped_count = None
    self.token_dispatcher.last_overflow_count = None
    out = self._forward_impl(
        x_TD, topk_scores_TK, topk_expert_ids_TK, num_local_tokens_per_expert_E
    )
    if self._ep_drop_stats_out_4 is not None:
      # Clear dispatcher refs so traced tensors never outlive the scan body.
      self.token_dispatcher.last_dropped_count = None
      self.token_dispatcher.last_overflow_count = None
      return out
    if self._last_ep_drop_stats_2 is None:
      dropped_count = self.token_dispatcher.last_dropped_count
      if dropped_count is not None:
        self._update_ep_drop_stats(dropped_count, x_TD.shape[0])
      overflow_count = getattr(
          self.token_dispatcher, "last_overflow_count", None
      )
      if overflow_count is not None:
        with torch.no_grad():
          self._last_ep_overflow_count = overflow_count.to(torch.int32).reshape(
              ()
          )
    return out

  def _forward_impl(
      self,
      x_TD: torch.Tensor,
      topk_scores_TK: torch.Tensor,
      topk_expert_ids_TK: torch.Tensor,
      num_local_tokens_per_expert_E: torch.Tensor,
  ) -> torch.Tensor:
    ep_mesh = getattr(self.token_dispatcher, "ep_mesh", None)
    if ep_mesh is not None and getattr(
        self.token_dispatcher, "ep_transport", "all_to_all"
    ) in ("ring_of_experts", "ragged_all_to_all", "auto"):
      ep_size = ep_mesh.size()
      return self._forward_ep(
          x_TD,
          topk_scores_TK,
          topk_expert_ids_TK,
          num_local_tokens_per_expert_E,
          num_chunks=self._ep_num_chunks(x_TD.shape[0], ep_size),
      )

    # EP = 1, or upstream's `all_to_all` EP transport.
    if not self.scale_before_down_proj:
      return super().forward(
          x_TD, topk_scores_TK, topk_expert_ids_TK, num_local_tokens_per_expert_E
      )
    routed_input_RD, num_tokens_per_expert_e, metadata = (
        self.token_dispatcher.dispatch(
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            num_local_tokens_per_expert_E,
        )
    )
    # AllToAllDispatchMetadata subclasses LocalDispatchMetadata, so check for
    # it explicitly: the local reduce below has no return all-to-all.
    if not isinstance(metadata, LocalDispatchMetadata) or isinstance(
        metadata, AllToAllDispatchMetadata
    ):
      raise ValueError(
          "scale_before_down_proj requires EP=1 local dispatch or TPU EP"
          " dispatch metadata"
      )
    with maybe_set_sparse_mesh():
      routed_output_RD = self.inner_experts(
          routed_input_RD,
          num_tokens_per_expert_e,
          row_scale_R=metadata.topk_scores_experts_sorted_N,
      )
    return stable_grouped_reduce(
        routed_output_RD,
        metadata.token_indices_experts_sorted_N,
        self.token_dispatcher.top_k,
        inverse_N=getattr(metadata, "inverse_permutation_N", None),
        bf16_combine=getattr(self.token_dispatcher, "bf16_combine", False),
    )


def _ep_capacity_bounded_modules(
    model_parts: list[torch.nn.Module],
) -> list[TpuRoutedExperts]:
  return [
      module
      for part in model_parts
      for module in part.modules()
      if isinstance(module, TpuRoutedExperts) and module.ep_capacity_bounded
  ]


def ep_capacity_bounded(model_parts: list[torch.nn.Module]) -> bool:
  """Whether any MoE layer runs EP with a capacity-capped expert buffer."""
  return bool(_ep_capacity_bounded_modules(model_parts))


def configure_ep_drop_stats(
    model_parts: list[torch.nn.Module], enabled: bool
) -> bool:
  """Turns per-layer dropped-route counts on or off for capacity-bounded EP.

  Off by default. Works for both unstacked and stacked/scanned layers. A
  trainer that reads them turns them on before its first step, and a traced
  step must then return ``collect_ep_drop_stat_tensors`` as an output.
  Returns whether any layer now records them.
  """
  from torchtitan.experiments.tpu.graph_trainer.layer_stack import (  # pylint: disable=g-import-not-at-top
      StackedLayers,
  )

  modules = _ep_capacity_bounded_modules(model_parts)
  for module in modules:
    module.collect_ep_drop_stats = enabled
    module._last_ep_drop_stats_2 = None  # pylint: disable=protected-access
    module._last_ep_overflow_count = None  # pylint: disable=protected-access
    module._last_ep_received_count = None  # pylint: disable=protected-access
  for part in model_parts:
    for module in part.modules():
      if isinstance(module, StackedLayers):
        for stack in module.stacks:
          stack._last_ep_drop_stats_L2 = None  # pylint: disable=protected-access
          stack._last_ep_overflow_L = None  # pylint: disable=protected-access
          stack._last_ep_received_L = None  # pylint: disable=protected-access
  return enabled and bool(modules)


def collect_ep_drop_stat_tensors(
    model_parts: list[torch.nn.Module],
) -> list[torch.Tensor]:
  """Returns ``[stats_L2]``, each recording layer's ``[dropped, total]`` routes.

  Int32 counts of this rank's routes from the latest forward, one row per
  layer in module order (including stacked/scanned segments and periodic
  blocks), or ``[]`` when no layer records them. The dropped count is taken on
  the rank that receives the routes and the total on the rank that sends them,
  so only sums over the EP group are meaningful. Inside a traced step, call it
  after the forward and return the result as a graph output: attributes set
  inside the trace are not written back, the same reason the MoE routing
  metrics are returned as outputs.
  """
  from torchtitan.experiments.tpu.graph_trainer.layer_stack import (  # pylint: disable=g-import-not-at-top
      StackedLayers,
  )

  chunks: list[torch.Tensor] = []
  seen: set[int] = set()
  for part in model_parts:
    for source in _walk_ep_stat_sources(part, StackedLayers, seen):
      if isinstance(source, StackedLayers):
        for stack in source.stacks:
          if not stack.has_recording_ep_drop_stats():
            continue
          seg_stats = stack._last_ep_drop_stats_L2  # pylint: disable=protected-access
          if seg_stats is None:
            raise RuntimeError(
                "EP drop stats are enabled, but a stacked EP MoE segment's"
                " latest forward did not record them"
            )
          chunks.append(seg_stats)
      elif source.ep_capacity_bounded and source.collect_ep_drop_stats:
        layer_stats = source._last_ep_drop_stats_2  # pylint: disable=protected-access
        if layer_stats is None:
          raise RuntimeError(
              "EP drop stats are enabled, but a capacity-bounded MoE layer's"
              " latest forward did not record them"
          )
        chunks.append(layer_stats.unsqueeze(0))
  return [torch.cat(chunks, dim=0)] if chunks else []


def collect_ep_overflow_stat_tensors(
    model_parts: list[torch.nn.Module],
) -> list[torch.Tensor]:
  """Returns ``[overflow_L]``: routes each chunked layer's overflow tail ran.

  Int32 counts of this rank's local routes past the capacity from the latest
  forward, one entry per layer with ``ep_overflow_mode="chunked"`` in module
  order (including stacked/scanned segments), or ``[]`` when no such layer
  records drop stats. Chunked layers report 0 dropped routes, so this is their
  tail depth (overflow windows ``= ceil(overflow / cap)``). Taken on the
  receiving rank like the dropped count; return it as a traced step output the
  same way (``collect_ep_drop_stat_tensors``).
  """
  from torchtitan.experiments.tpu.graph_trainer.layer_stack import (  # pylint: disable=g-import-not-at-top
      StackedLayers,
  )

  chunks: list[torch.Tensor] = []
  seen: set[int] = set()
  for part in model_parts:
    for source in _walk_ep_stat_sources(part, StackedLayers, seen):
      if isinstance(source, StackedLayers):
        for stack in source.stacks:
          if not stack.has_recording_ep_overflow_stats():
            continue
          seg_ov = stack._last_ep_overflow_L  # pylint: disable=protected-access
          if seg_ov is None:
            raise RuntimeError(
                "EP drop stats are enabled, but a stacked chunked-overflow MoE"
                " segment's latest forward did not record its overflow counts"
            )
          chunks.append(seg_ov)
      elif (
          source.ep_capacity_bounded
          and source.collect_ep_drop_stats
          and getattr(source.token_dispatcher, "ep_overflow_mode", "drop")
          == "chunked"
      ):
        count = source._last_ep_overflow_count  # pylint: disable=protected-access
        if count is None:
          raise RuntimeError(
              "EP drop stats are enabled, but a chunked-overflow MoE layer's"
              " latest forward did not record its overflow route count"
          )
        chunks.append(count.unsqueeze(0))
  return [torch.cat(chunks, dim=0)] if chunks else []


def collect_ep_received_stat_tensors(
    model_parts: list[torch.nn.Module],
) -> list[torch.Tensor]:
  """Returns ``[received_L]``: routes targeting this rank's experts per layer.

  Int32 ``valid + dropped + overflow`` counts matching the exact layer order of
  ``collect_ep_drop_stat_tensors``, or ``[]`` if no layer records them (or if a
  custom test dispatcher did not populate received counts).
  """
  from torchtitan.experiments.tpu.graph_trainer.layer_stack import (  # pylint: disable=g-import-not-at-top
      StackedLayers,
  )

  chunks: list[torch.Tensor] = []
  seen: set[int] = set()
  for part in model_parts:
    for source in _walk_ep_stat_sources(part, StackedLayers, seen):
      if isinstance(source, StackedLayers):
        for stack in source.stacks:
          if not stack.has_recording_ep_drop_stats():
            continue
          seg_recv = stack._last_ep_received_L  # pylint: disable=protected-access
          if seg_recv is None:
            return []
          chunks.append(seg_recv)
      elif source.ep_capacity_bounded and source.collect_ep_drop_stats:
        count = source._last_ep_received_count  # pylint: disable=protected-access
        if count is None:
          return []
        chunks.append(count.unsqueeze(0))
  return [torch.cat(chunks, dim=0)] if chunks else []


def _ep_load_stat_modules(
    model_parts: list[torch.nn.Module],
) -> list[TpuRoutedExperts]:
  return [
      module
      for part in model_parts
      for module in part.modules()
      if isinstance(module, TpuRoutedExperts) and module.ep_load_stats_supported
  ]


def _walk_ep_stat_sources(
    module: torch.nn.Module,
    stacked_layers_cls: type,
    seen: set[int],
):
  """Yields ``StackedLayers`` or standalone ``TpuRoutedExperts`` in order.

  Stops at ``StackedLayers`` because its child layers do not run individually;
  each ``LayerStack`` records its segment's stats on itself instead.
  """
  mod_id = id(module)
  if mod_id in seen:
    return
  seen.add(mod_id)
  if isinstance(module, stacked_layers_cls):
    yield module
    return
  if isinstance(module, TpuRoutedExperts):
    yield module
    return
  for child in module.children():
    yield from _walk_ep_stat_sources(child, stacked_layers_cls, seen)


_walk_ep_load_stat_sources = _walk_ep_stat_sources


def configure_ep_load_stats(
    model_parts: list[torch.nn.Module], enabled: bool
) -> bool:
  """Turns per-layer EP load stats on or off for TPU EP transports.

  Off by default, and independent of the capacity factor: dropless layers
  record them too. Works for both unstacked and stacked/scanned layers. A
  trainer that reads them turns them on before its first step, and a traced
  step must then return ``collect_ep_load_stat_tensors`` as an output.
  Returns whether any layer now records them.
  """
  from torchtitan.experiments.tpu.graph_trainer.layer_stack import (  # pylint: disable=g-import-not-at-top
      StackedLayers,
  )

  modules = _ep_load_stat_modules(model_parts)
  for module in modules:
    module.collect_ep_load_stats = enabled
    module._last_ep_load_stats_2 = None  # pylint: disable=protected-access
  for part in model_parts:
    for module in part.modules():
      if isinstance(module, StackedLayers):
        for stack in module.stacks:
          stack._last_ep_load_stats_L2 = None  # pylint: disable=protected-access
  return enabled and bool(modules)


def collect_ep_load_stat_tensors(
    model_parts: list[torch.nn.Module],
) -> list[torch.Tensor]:
  """Returns ``[stats_L2]``, each recording layer's ``[routed, balanced]`` rows.

  Int32 counts from this rank's latest forward, one row per layer in module
  order (including stacked/scanned segments and periodic blocks), or ``[]``
  when no layer records them: the routes its experts received in its
  most-loaded token chunk before any capacity cap, and that chunk's balanced
  share (its tokens times top_k). ``routed / balanced`` is the smallest
  ``ep_capacity_factor`` that would have dropped none of them, so the layer's
  factor is the max over the ranks holding distinct tokens. Inside a traced
  step, return the result as a graph output, as for
  ``collect_ep_drop_stat_tensors``.
  """
  from torchtitan.experiments.tpu.graph_trainer.layer_stack import (  # pylint: disable=g-import-not-at-top
      StackedLayers,
  )

  chunks: list[torch.Tensor] = []
  seen: set[int] = set()
  for part in model_parts:
    for source in _walk_ep_load_stat_sources(part, StackedLayers, seen):
      if isinstance(source, StackedLayers):
        for stack in source.stacks:
          if not stack.has_recording_ep_load_stats():
            continue
          seg_stats = stack._last_ep_load_stats_L2  # pylint: disable=protected-access
          if seg_stats is None:
            raise RuntimeError(
                "EP load stats are enabled, but a stacked EP MoE segment's"
                " latest forward did not record them"
            )
          chunks.append(seg_stats)
      elif source.ep_load_stats_supported and source.collect_ep_load_stats:
        layer_stats = source._last_ep_load_stats_2  # pylint: disable=protected-access
        if layer_stats is None:
          raise RuntimeError(
              "EP load stats are enabled, but an EP MoE layer's latest forward"
              " did not record them"
          )
        chunks.append(layer_stats.unsqueeze(0))
  return [torch.cat(chunks, dim=0)] if chunks else []


class TpuRoutedExpertsConverter(ModelConfigConverter):
  """Select ``TpuRoutedExperts`` for the standard routed-experts block."""

  @dataclass(kw_only=True, slots=True)
  class Config(ModelConfigConverter.Config):
    pass

  def __init__(self, config: Config):
    pass

  def convert(self, model_config):
    matches = list(model_config.traverse(RoutedExperts.Config))
    for _, config, parent, field_name in matches:
      if type(config) is not RoutedExperts.Config:
        continue
      replacement = derive(config, TpuRoutedExperts.Config)
      if parent is None:
        model_config = replacement
      elif isinstance(parent, list):
        assert isinstance(field_name, int)
        parent[field_name] = replacement
      else:
        assert isinstance(field_name, str)
        setattr(parent, field_name, replacement)
    return model_config


class TpuTokenDispatcherConverter(ModelConfigConverter):
  """Select TPU local reorder and combine VJPs for the standard dispatcher."""

  @dataclass(kw_only=True, slots=True)
  class Config(ModelConfigConverter.Config):
    pass

  def __init__(self, config: Config):
    pass

  def convert(self, model_config):
    matches = list(model_config.traverse(AllToAllTokenDispatcher.Config))
    for _, config, parent, field_name in matches:
      if type(config) is not AllToAllTokenDispatcher.Config:
        continue
      replacement = derive(config, TpuAllToAllTokenDispatcher.Config)
      if parent is None:
        model_config = replacement
      elif isinstance(parent, list):
        assert isinstance(field_name, int)
        parent[field_name] = replacement
      else:
        assert isinstance(field_name, str)
        setattr(parent, field_name, replacement)
    return model_config


@override(
    target=TpuAllToAllTokenDispatcher.Config,
    description="Set the TPU MoE dispatcher's opt-in EP=1 combine options.",
)
def tpu_moe_dispatch_options(
    cfg: TpuAllToAllTokenDispatcher.Config,
    *,
    reuse_inverse_perm: bool = False,
    bf16_combine: bool = False,
) -> TpuAllToAllTokenDispatcher.Config:
  """Sets the opt-in fields on ``TpuAllToAllTokenDispatcher.Config``.

  For example ``(TPU_MOE_DISPATCH_OPTIONS_OVERRIDE, {"bf16_combine": True})``
  in ``override.imports`` sums the top-k routes in BF16 on every MoE layer.

  Args:
    cfg: The dispatcher config to update.
    reuse_inverse_perm: See ``TpuAllToAllTokenDispatcher.Config``.
    bf16_combine: See ``TpuAllToAllTokenDispatcher.Config``.

  Returns:
    A copy of ``cfg`` with the given fields.
  """
  return replace(
      cfg, reuse_inverse_perm=reuse_inverse_perm, bf16_combine=bf16_combine
  )


@override(
    target=TokenChoiceTopKRouter.Config,
    description="Use the scatter-free VPU backward for the router's gather.",
)
def tpu_moe_router_vpu_gather_bwd(
    cfg: TokenChoiceTopKRouter.Config, *, enabled: bool = True
) -> TokenChoiceTopKRouter.Config:
  """Sets ``vpu_gather_bwd`` on the TPU router config.

  An upstream ``TokenChoiceTopKRouter.Config`` (a recipe without
  ``TpuRouterConverter``) is replaced by the TPU router config.

  Args:
    cfg: The router config to update.
    enabled: See ``TpuTokenChoiceTopKRouter.Config.vpu_gather_bwd``.

  Returns:
    The TPU router config: a copy of ``cfg`` with the field set.
  """
  return to_tpu_router_config(cfg, vpu_gather_bwd=enabled)


# `override.imports` targets for the two overrides above.
TPU_MOE_DISPATCH_OPTIONS_OVERRIDE = (
    f"{__name__}.{tpu_moe_dispatch_options.__name__}"
)
TPU_MOE_ROUTER_VPU_GATHER_BWD_OVERRIDE = (
    f"{__name__}.{tpu_moe_router_vpu_gather_bwd.__name__}"
)


__all__ = [
    "EpTransport",
    "RoEFp8TokenGather",
    "RoEGatherBwdArgs",
    "TPU_MOE_DISPATCH_OPTIONS_OVERRIDE",
    "TPU_MOE_ROUTER_VPU_GATHER_BWD_OVERRIDE",
    "TpuAllToAllTokenDispatcher",
    "TpuEpDispatchMetadata",
    "TpuRaggedDispatchMetadata",
    "TpuRoEDispatchMetadata",
    "TpuRoutedExperts",
    "TpuRoutedExpertsConverter",
    "TpuTokenDispatcherConverter",
    "collect_ep_drop_stat_tensors",
    "collect_ep_load_stat_tensors",
    "collect_ep_overflow_stat_tensors",
    "configure_ep_drop_stats",
    "configure_ep_load_stats",
    "ep_all_gather_fp8_rows",
    "ep_capacity_bounded",
    "local_reorder",
    "scale_route_weights",
    "stable_grouped_reduce",
]
