# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TPU no-drop overflow tail for capacity-bounded Ring-of-Experts EP.

``components/ep_overflow.py`` describes the scheme. Chunk 0 (sorted local
slots ``[0, cap)``) runs on the regular Ring-of-Experts kernels; these ops add
sorted slots ``[cap, count_total)`` in windows of ``cap`` slots inside one
``lax.while_loop`` per direction, the PyTorch counterpart of the JAX MoE
recipe's grouped-matmul overflow loop (``chunk_num_tokens`` /
``chunk_group_sizes``). Without overflow both loops run zero iterations.

- Forward (``tt_moe::roe_overflow_fwd``): takes chunk 0's partial combine as
  the loop carry and scatter-adds each window's
  ``W2((act(x W1) * (x W3)) * w)`` rows into it.
- Backward (``tt_moe::roe_overflow_bwd``): recomputes each window, takes the
  VJP of the window with respect to its rows, routing weights, and the expert
  weights, and scatter-adds the row, score and weight gradients (accumulated
  across windows in FP32). It saves nothing per window.

On TPU the expert matmuls are the Pallas megablox grouped matmuls (``gmm``
with its ``tgmm`` custom VJP) on BF16 operands, like chunk 0's, which visit
only the tiles of the window's groups. torch_tpu cannot lower XLA
``ragged_dot`` (``mhlo.ragged_dot`` is illegal there); the ``ragged_dot`` path
is the CPU/reference fallback. Rows past ``sum(group_sizes)`` are masked with
``where`` after every matmul, so whatever a kernel leaves there never reaches
the outputs or gradients.

Memory cost, paid even when nothing overflows (the buffers are static):

- ``_RoEOverflowTail`` saves the all-gathered tokens ``x_all [G, D]`` (``G =
  ep_size * T``) for the backward. Drop mode frees them after the chunk-0
  gather, whose backward needs only indices. They must be kept because the
  overflow rows are arbitrary tokens in a data-dependent number of windows:
  the alternatives are saving the window rows (dynamic size, not expressible
  as a static jax_op output) or re-all-gathering ``x`` in the backward (one
  more ``[G, D]`` all-gather per layer).
- The backward allocates FP32 accumulators: ``dx [G, D]``, plus ``dW1``,
  ``dW3`` and ``dW2`` (``3 * e * D * F``), all zero-initialized.

For example, Qwen3.5-397B (``D = 4096``, ``F = 1024``) at EP 16 with
1,024-token EP chunks (``G = 16,384``) and ``e = 32`` local experts: ``x_all``
is 128 MiB BF16 per chunk per layer (kept until the backward unless the layer
is rematerialized), and each chunk's backward allocates 256 MiB of FP32 ``dx``
and 1.5 GiB of FP32 ``dW`` transiently.

``fori``, ``max_windows``, ``tiles`` and ``interpret`` of ``overflow_fwd_impl``
and ``overflow_bwd_impl`` are test-only: the production jax_ops always use the
``while_loop``, automatic tiles and compiled (non-interpret) kernels.
"""

import math

import jax
from jax import lax
from jax.experimental.pallas.ops.tpu.megablox import ops as megablox_ops
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

_F32 = jnp.float32


def _act(x: jax.Array, activation: str) -> jax.Array:
  if activation == "gelu_tanh":
    return jax.nn.gelu(x, approximate=True)
  if activation != "silu":
    raise ValueError(f"unsupported overflow activation {activation!r}")
  return jax.nn.silu(x)


def chunk_group_sizes(
    group_sizes_e: jax.Array, start: jax.Array, num_tokens: jax.Array
) -> jax.Array:
  """Per-local-expert sizes of sorted slots ``[start, start + num_tokens)``."""
  ends = jnp.cumsum(group_sizes_e)
  begins = ends - group_sizes_e
  stop = start + num_tokens
  return (jnp.clip(ends, start, stop) - jnp.clip(begins, start, stop)).astype(
      jnp.int32
  )


def _window_tables(
    slot_pad, group_sizes_e, count, start, *, start_offset, cap, top_k
):
  """Slots, validity, tokens, and group sizes of one ``cap``-slot window."""
  slots = lax.dynamic_slice_in_dim(slot_pad, start_offset + start, cap, axis=0)
  iota = jnp.arange(cap, dtype=jnp.int32)
  valid = start + iota < count
  n = jnp.clip(count - start, 0, cap).astype(jnp.int32)
  gs = chunk_group_sizes(group_sizes_e, start, n)
  tok = jnp.where(valid, slots // top_k, 0)
  return slots, valid, tok, gs


def _tile(dim: int, prefs=(512, 256, 128)) -> int:
  for t in prefs:
    if dim % t == 0:
      return t
  return dim


def _tiling(m: int, k: int, n: int, tiles: tuple[int, int, int]):
  """Megablox ``(tm, tk, tn)`` for an ``[m, k] @ [g, k, n]`` grouped matmul.

  The custom VJP reuses the tiling for the transposed dInput matmul, where K
  and N swap roles, so ``tk`` and ``tn`` must divide both. A requested tile
  that does not fit falls back to the automatic choice. ``tiles`` is
  test-only; the production jax_ops pass ``(0, 0, 0)`` (automatic).

  Raises:
    ValueError: if ``k`` or ``n`` (the hidden dims ``D`` and ``F``) is not a
      multiple of 128, the smallest megablox lane tile.
  """
  if k % 128 or n % 128:
    raise ValueError(
        "The Pallas overflow tail needs expert dims that are multiples of"
        f" 128, got an [m, {k}] @ [g, {k}, {n}] grouped matmul (D and F)."
    )
  tm_req, tk_req, tn_req = tiles
  kn = math.gcd(k, n)
  tm = tm_req if tm_req > 0 and m % tm_req == 0 else _tile(m)
  tk = tk_req if tk_req > 0 and kn % tk_req == 0 else _tile(kn)
  tn = tn_req if tn_req > 0 and kn % tn_req == 0 else _tile(kn)
  return tm, tk, tn


def _grouped_mm(lhs, rhs, gs, *, use_pallas, interpret, tiles):
  """Grouped ``lhs @ rhs[group]`` in f32; rows past ``sum(gs)`` undefined.

  The Pallas path runs on BF16 operands, as chunk 0's grouped matmuls do
  (``TpuGroupedExperts`` casts its inputs and weights with ``.bfloat16()``),
  whatever the dtype of the expert weights. The cast's VJP returns the weight
  gradients in the weights' dtype.
  """
  if not use_pallas:
    return lax.ragged_dot(lhs, rhs, gs, preferred_element_type=_F32)
  m, k = lhs.shape
  n = rhs.shape[2]
  return megablox_ops.gmm(
      lhs.astype(jnp.bfloat16),
      rhs.astype(jnp.bfloat16),
      gs,
      _F32,
      _tiling(m, k, n, tiles),
      None,
      None,
      False,
      interpret,
  )


def _window_core(rows, w_rows, w1, w3, w2, gs, valid, opts):
  """Expert output rows ``[cap, D]`` (f32) of a window, zero where invalid."""
  mm = lambda a, b: _grouped_mm(
      a,
      b,
      gs,
      use_pallas=opts["use_pallas"],
      interpret=opts["interpret"],
      tiles=opts["tiles"],
  )
  keep = lambda t: jnp.where(valid[:, None], t, 0.0)
  gate = keep(mm(rows, w1))
  up = keep(mm(rows, w3))
  h = (_act(gate, opts["activation"]) * up * w_rows[:, None]).astype(rows.dtype)
  return keep(mm(h, w2))


def _gather_rows(x_all, tok, valid, cap):
  rows = jnp.take(x_all, tok, axis=0).reshape(cap, -1)
  return jnp.where(valid[:, None], rows, jnp.zeros((), rows.dtype))


def _pallas_gather_rows(src, tok_pad, start, num, valid, cap):
  """``src[tok_pad[start + i]]`` for ``i < num`` as ``[cap, D]`` rows.

  The Pallas ``ragged_gather_tc`` DMA row gather (chunk 0's dispatch gather)
  copies only the ``num`` valid rows of the window. XLA lowers
  ``_gather_rows``'s ``jnp.take`` of the whole ``cap``-row window to a
  SparseCore-offloaded gather that the TensorCore waits on. Same values as
  ``_gather_rows``: a pure row copy, and rows past ``num`` are zeroed.
  """
  # pylint: disable-next=g-import-not-at-top
  from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
      ragged_gather_tc,
      safe_gather_block_size,
  )

  g = src.shape[0]
  # The kernel gathers `[D // 128, 128]` token slabs (the 3D token view).
  src3 = src if src.ndim == 3 else src.reshape(g, -1, 128)
  d = src3.shape[1] * src3.shape[2]
  block = min(
      safe_gather_block_size(
          hidden_dim=d,
          itemsize=jnp.dtype(src3.dtype).itemsize,
          requested_block_size=1024,
          out_2d=True,
      ),
      cap,
  )
  rows = ragged_gather_tc(src3, tok_pad, start, num, cap, block, out_2d=True)
  rows = rows.reshape(cap, d)
  return jnp.where(valid[:, None], rows, jnp.zeros((), rows.dtype))


def _run_windows(body, init, count, *, cap, fori, max_windows):
  """Folds ``body(start, carry)`` over windows ``start = cap, 2 cap, ...``.

  ``fori=False`` (production): a ``lax.while_loop`` while ``start < count``
  (dynamic trip count). ``fori=True`` (test-only): a ``lax.fori_loop`` over
  ``max_windows`` windows, each a ``lax.cond`` that skips windows starting at
  or past ``count``.
  """
  if not fori:
    _, out = lax.while_loop(
        lambda c: c[0] < count,
        lambda c: (c[0] + cap, body(c[0], c[1])),
        (jnp.int32(cap), init),
    )
    return out

  def fbody(i, carry):
    start = (i + 1) * cap
    return lax.cond(start < count, lambda c: body(start, c), lambda c: c, carry)

  return lax.fori_loop(0, max_windows, fbody, init)


def _opts(activation, use_pallas, interpret, tiles):
  return dict(
      activation=activation,
      use_pallas=use_pallas,
      interpret=interpret,
      tiles=tuple(tiles),
  )


def overflow_fwd_impl(
    partial,
    x_all,
    scores_flat_M,
    w1,
    w3,
    w2,
    slot_order_M,
    group_sizes_e,
    count,
    *,
    cap: int,
    top_k: int,
    activation: str,
    start_offset=0,
    use_pallas: bool = False,
    interpret: bool = False,
    fori: bool = False,
    max_windows: int = 0,
    tiles: tuple[int, int, int] = (0, 0, 0),
    pallas_gather: bool = False,
):
  """``partial`` plus the expert outputs of sorted slots ``[cap, count)``.

  ``pallas_gather`` gathers each window's token rows with the Pallas
  ``ragged_gather_tc`` kernel (TPU only; see ``_pallas_gather_rows``)
  instead of an XLA gather. It changes no values.

  ``interpret``, ``fori``, ``max_windows`` and ``tiles`` are test-only (the
  jax_op passes none of them).
  """
  opts = _opts(activation, use_pallas, interpret, tiles)
  num_rows = partial.shape[0]
  slot_pad = jnp.pad(slot_order_M.astype(jnp.int32), (0, cap))
  tok_pad = slot_pad // top_k  # Token of every sorted slot (Pallas gather).
  count = count.reshape(()).astype(jnp.int32)
  start_offset = jnp.asarray(start_offset, dtype=jnp.int32).reshape(())
  scores_f32 = scores_flat_M.astype(_F32)

  def body(start, acc):
    slots, valid, tok, gs = _window_tables(
        slot_pad,
        group_sizes_e,
        count,
        start,
        start_offset=start_offset,
        cap=cap,
        top_k=top_k,
    )
    if pallas_gather:
      num = jnp.clip(count - start, 0, cap).astype(jnp.int32)
      rows = _pallas_gather_rows(
          x_all, tok_pad, start_offset + start, num, valid, cap
      )
    else:
      rows = _gather_rows(x_all, tok, valid, cap)
    w_rows = jnp.where(valid, scores_f32[jnp.where(valid, slots, 0)], 0.0)
    y = _window_core(rows, w_rows, w1, w3, w2, gs, valid, opts)
    y = jnp.where(valid[:, None], y, 0.0).astype(acc.dtype)
    dst = jnp.where(valid, tok, num_rows)  # Out of range: dropped.
    return acc.at[dst].add(y.reshape((cap,) + acc.shape[1:]), mode="drop")

  return _run_windows(
      body, partial, count, cap=cap, fori=fori, max_windows=max_windows
  )


def overflow_bwd_impl(
    grad_out,
    x_all,
    scores_flat_M,
    w1,
    w3,
    w2,
    slot_order_M,
    group_sizes_e,
    count,
    *,
    cap: int,
    top_k: int,
    activation: str,
    start_offset=0,
    use_pallas: bool = False,
    interpret: bool = False,
    fori: bool = False,
    max_windows: int = 0,
    tiles: tuple[int, int, int] = (0, 0, 0),
    fp32_weight_grads: bool = False,
    pallas_gather: bool = False,
):
  """``(d x_all, d scores_flat_M, d w1, d w3, d w2)`` of the overflow tail.

  With ``fp32_weight_grads`` the weight gradients are returned in FP32 (the
  window sum, not rounded), for a caller that adds them straight into an FP32
  accumulator; otherwise in the weights' dtype. ``pallas_gather`` gathers the
  window's token and output-gradient rows as in ``overflow_fwd_impl``.

  ``interpret``, ``fori``, ``max_windows`` and ``tiles`` are test-only (the
  jax_op passes none of them).
  """
  opts = _opts(activation, use_pallas, interpret, tiles)
  num_rows = x_all.shape[0]
  m = scores_flat_M.shape[0]
  slot_pad = jnp.pad(slot_order_M.astype(jnp.int32), (0, cap))
  tok_pad = slot_pad // top_k  # Token of every sorted slot (Pallas gather).
  count = count.reshape(()).astype(jnp.int32)
  start_offset = jnp.asarray(start_offset, dtype=jnp.int32).reshape(())
  scores_f32 = scores_flat_M.astype(_F32)

  def body(start, carry):
    dx, ds, dw1, dw3, dw2 = carry
    slots, valid, tok, gs = _window_tables(
        slot_pad,
        group_sizes_e,
        count,
        start,
        start_offset=start_offset,
        cap=cap,
        top_k=top_k,
    )
    if pallas_gather:
      num = jnp.clip(count - start, 0, cap).astype(jnp.int32)
      rows = _pallas_gather_rows(
          x_all, tok_pad, start_offset + start, num, valid, cap
      )
      gy = _pallas_gather_rows(
          grad_out, tok_pad, start_offset + start, num, valid, cap
      ).astype(_F32)
    else:
      rows = _gather_rows(x_all, tok, valid, cap)
      gy = jnp.take(grad_out, tok, axis=0).reshape(cap, -1).astype(_F32)
      gy = jnp.where(valid[:, None], gy, 0.0)
    w_rows = jnp.where(valid, scores_f32[jnp.where(valid, slots, 0)], 0.0)
    _, vjp = jax.vjp(
        lambda r, w, a, b, c: _window_core(r, w, a, b, c, gs, valid, opts),
        rows,
        w_rows,
        w1,
        w3,
        w2,
    )
    d_rows, d_w_rows, d1, d3, d2 = vjp(gy)
    d_rows = jnp.where(valid[:, None], d_rows, 0.0).astype(_F32)
    dst = jnp.where(valid, tok, num_rows)
    dx = dx.at[dst].add(d_rows.reshape((cap,) + dx.shape[1:]), mode="drop")
    ds = ds.at[jnp.where(valid, slots, m)].add(
        jnp.where(valid, d_w_rows, 0.0), mode="drop"
    )
    return (
        dx,
        ds,
        dw1 + d1.astype(_F32),
        dw3 + d3.astype(_F32),
        dw2 + d2.astype(_F32),
    )

  # Row, score and weight gradients accumulate across windows in FP32 and
  # are cast once at the end.
  init = (
      jnp.zeros(x_all.shape, _F32),
      jnp.zeros((m,), _F32),
      jnp.zeros(w1.shape, _F32),
      jnp.zeros(w3.shape, _F32),
      jnp.zeros(w2.shape, _F32),
  )
  dx, ds, dw1, dw3, dw2 = _run_windows(
      body, init, count, cap=cap, fori=fori, max_windows=max_windows
  )
  if not fp32_weight_grads:
    dw1 = dw1.astype(w1.dtype)
    dw3 = dw3.astype(w3.dtype)
    dw2 = dw2.astype(w2.dtype)
  return dx.astype(x_all.dtype), ds.astype(scores_flat_M.dtype), dw1, dw3, dw2


def _roe_overflow_fwd_jax(
    partial: jax.Array,
    x_all: jax.Array,
    scores_flat_M: jax.Array,
    w1: jax.Array,
    w3: jax.Array,
    w2: jax.Array,
    slot_order_M: jax.Array,
    group_sizes_e: jax.Array,
    count_1: jax.Array,
    start_offset_1: jax.Array,
    cap: int,
    top_k: int,
    gelu_tanh: bool,
    use_pallas: bool,
    pallas_gather: bool,
) -> jax.Array:
  return overflow_fwd_impl(
      partial,
      x_all,
      scores_flat_M,
      w1,
      w3,
      w2,
      slot_order_M,
      group_sizes_e,
      count_1,
      cap=cap,
      top_k=top_k,
      activation="gelu_tanh" if gelu_tanh else "silu",
      start_offset=start_offset_1,
      use_pallas=use_pallas,
      pallas_gather=pallas_gather and use_pallas,
  )


def _roe_overflow_bwd_jax(
    grad_out: jax.Array,
    x_all: jax.Array,
    scores_flat_M: jax.Array,
    w1: jax.Array,
    w3: jax.Array,
    w2: jax.Array,
    slot_order_M: jax.Array,
    group_sizes_e: jax.Array,
    count_1: jax.Array,
    start_offset_1: jax.Array,
    cap: int,
    top_k: int,
    gelu_tanh: bool,
    use_pallas: bool,
    pallas_gather: bool,
    fp32_weight_grads: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  return overflow_bwd_impl(
      grad_out,
      x_all,
      scores_flat_M,
      w1,
      w3,
      w2,
      slot_order_M,
      group_sizes_e,
      count_1,
      cap=cap,
      top_k=top_k,
      activation="gelu_tanh" if gelu_tanh else "silu",
      start_offset=start_offset_1,
      use_pallas=use_pallas,
      fp32_weight_grads=fp32_weight_grads,
      pallas_gather=pallas_gather and use_pallas,
  )


# The undecorated functions stay importable so tests can register them under
# the schema jax_op derives from their annotations (Tensor/int/bool).
_roe_overflow_fwd = pallas.jax_op(
    "tt_moe::roe_overflow_fwd", _roe_overflow_fwd_jax
)
_roe_overflow_bwd = pallas.jax_op(
    "tt_moe::roe_overflow_bwd", _roe_overflow_bwd_jax
)


class _RoEOverflowTail(torch.autograd.Function):
  """Overflow tail; backward recomputes every overflow window.

  With ``w1_sink``/``w3_sink``/``w2_sink`` (FP32 tensors shaped like the
  weights, e.g. views of the EP chunk loop's ``_Fp32GradAccumulator``s), the
  weight gradients go to the sinks in FP32 (the jax_op's FP32 window sum,
  never rounded to the weights' dtype) and the weights get none. Autograd
  casts a gradient to its input's dtype, so returning FP32 gradients for BF16
  weights would round them anyway.

  Saves ``x_all`` ``[G, D]`` (see the module docstring for why and what it
  costs) plus the small routing tables; no per-window residuals. ``partial``
  is not donated to the forward jax_op (``pallas.jax_op(donate_argnums=...)``
  exists): donation invalidates the input tensor, which is only safe once
  it is verified on TPU that no other user (chunk 0's autograd graph, a
  ``.contiguous()`` alias, the traced graph's aliasing) still reads it.
  Without it XLA copies ``partial`` into the loop carry once (``[G, D]``).
  """

  @staticmethod
  def forward(
      ctx,
      partial,
      x_all,
      scores_flat_M,
      w1,
      w3,
      w2,
      slot_order_M,
      group_sizes_e,
      count_1,
      start_offset_1,
      cap,
      top_k,
      activation,
      pallas_gather=False,
      w1_sink=None,
      w3_sink=None,
      w2_sink=None,
  ):
    if activation not in ("silu", "gelu_tanh"):
      raise ValueError(f"unsupported overflow activation {activation!r}")
    num_sinks = sum(s is not None for s in (w1_sink, w3_sink, w2_sink))
    if num_sinks not in (0, 3):
      raise ValueError("pass all three overflow weight gradient sinks or none")
    partial = partial.contiguous()
    x_all = x_all.contiguous()
    scores_flat_M = scores_flat_M.contiguous()
    static = (
        cap,
        top_k,
        activation == "gelu_tanh",
        partial.device.type == "tpu",
        bool(pallas_gather),
    )
    out = _roe_overflow_fwd(
        partial,
        x_all,
        scores_flat_M,
        w1,
        w3,
        w2,
        slot_order_M,
        group_sizes_e,
        count_1,
        start_offset_1,
        *static,
    )
    ctx.save_for_backward(
        x_all,
        scores_flat_M,
        w1,
        w3,
        w2,
        slot_order_M,
        group_sizes_e,
        count_1,
        start_offset_1,
    )
    ctx.cfg = static
    ctx.to_sinks = num_sinks == 3
    return out

  @staticmethod
  def backward(ctx, grad_out):
    dx, ds, dw1, dw3, dw2 = _roe_overflow_bwd(
        grad_out.contiguous(), *ctx.saved_tensors, *ctx.cfg, ctx.to_sinks
    )
    if ctx.to_sinks:
      return (grad_out, dx, ds) + (None,) * 11 + (dw1, dw3, dw2)
    return (grad_out, dx, ds, dw1, dw3, dw2) + (None,) * 11


def roe_overflow_tail(
    partial, routing, weights, activation="silu", weight_grad_sinks=None
):
  """TPU overflow tail; see ``components/ep_overflow.overflow_tail``."""
  w1, w3, w2 = weights
  sinks = (
      (None, None, None) if weight_grad_sinks is None else weight_grad_sinks
  )
  start_offset_1 = (
      routing.start_offset.reshape(1).to(torch.int32)
      if routing.start_offset is not None
      else routing.count_total.new_zeros((1,), dtype=torch.int32)
  )
  return _RoEOverflowTail.apply(
      partial,
      routing.x_all_G,
      routing.scores_flat_M,
      w1,
      w3,
      w2,
      routing.slot_order_M,
      routing.group_sizes_e,
      routing.count_total.reshape(1).to(torch.int32),
      start_offset_1,
      routing.cap,
      routing.top_k,
      activation,
      routing.pallas_gather,
      *sinks,
  )
