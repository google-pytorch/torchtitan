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


def _run_windows(
    body, init, count, *, cap, fori, max_windows, skip_without_overflow=False
):
  """Folds ``body(start, carry)`` over windows ``start = cap, 2 cap, ...``.

  ``fori=False`` (production): a ``lax.while_loop`` while ``start < count``
  (dynamic trip count). ``fori=True`` (test-only): a ``lax.fori_loop`` over
  ``max_windows`` windows, each a ``lax.cond`` that skips windows starting at
  or past ``count``.

  ``skip_without_overflow`` puts the ``while_loop`` under a ``lax.cond`` on
  ``count > cap``. Same result (the loop runs zero iterations otherwise), but
  anything XLA hoists out of the loop body as loop-invariant -- such as the
  pre-quantized path's FP8 dequantization -- lands in the taken branch, so a
  step without overflow does not pay for it.
  """
  if not fori:

    def loop(carry):
      _, out = lax.while_loop(
          lambda c: c[0] < count,
          lambda c: (c[0] + cap, body(c[0], c[1])),
          (jnp.int32(cap), carry),
      )
      return out

    if skip_without_overflow:
      return lax.cond(count > cap, loop, lambda c: c, init)
    return loop(init)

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


def _overflow_fwd(
    partial,
    x_all,
    scores_flat_M,
    weights_fn,
    slot_order_M,
    group_sizes_e,
    count,
    *,
    cap,
    top_k,
    activation,
    start_offset,
    use_pallas,
    interpret,
    fori,
    max_windows,
    tiles,
    skip_without_overflow=False,
):
  """Shared body of ``overflow_fwd_impl`` and ``overflow_fwd_pre_impl``.

  ``weights_fn()`` returns ``(w1, w3, w2)`` and is called inside each window.
  """
  opts = _opts(activation, use_pallas, interpret, tiles)
  num_rows = partial.shape[0]
  slot_pad = jnp.pad(slot_order_M.astype(jnp.int32), (0, cap))
  count = count.reshape(()).astype(jnp.int32)
  start_offset = jnp.asarray(start_offset, dtype=jnp.int32).reshape(())
  scores_f32 = scores_flat_M.astype(_F32)

  def body(start, acc):
    w1, w3, w2 = weights_fn()
    slots, valid, tok, gs = _window_tables(
        slot_pad,
        group_sizes_e,
        count,
        start,
        start_offset=start_offset,
        cap=cap,
        top_k=top_k,
    )
    rows = _gather_rows(x_all, tok, valid, cap)
    w_rows = jnp.where(valid, scores_f32[jnp.where(valid, slots, 0)], 0.0)
    y = _window_core(rows, w_rows, w1, w3, w2, gs, valid, opts)
    y = jnp.where(valid[:, None], y, 0.0).astype(acc.dtype)
    dst = jnp.where(valid, tok, num_rows)  # Out of range: dropped.
    return acc.at[dst].add(y.reshape((cap,) + acc.shape[1:]), mode="drop")

  return _run_windows(
      body,
      partial,
      count,
      cap=cap,
      fori=fori,
      max_windows=max_windows,
      skip_without_overflow=skip_without_overflow,
  )


def _overflow_bwd(
    grad_out,
    x_all,
    scores_flat_M,
    weights_fn,
    weight_shapes,
    weight_dtypes,
    slot_order_M,
    group_sizes_e,
    count,
    *,
    cap,
    top_k,
    activation,
    start_offset,
    use_pallas,
    interpret,
    fori,
    max_windows,
    tiles,
    fp32_weight_grads,
    skip_without_overflow=False,
):
  """Shared body of ``overflow_bwd_impl`` and ``overflow_bwd_pre_impl``.

  ``weights_fn()`` returns ``(w1, w3, w2)`` and is called inside each window.
  The weight gradients have ``weight_shapes`` and, unless
  ``fp32_weight_grads``, ``weight_dtypes``.
  """
  opts = _opts(activation, use_pallas, interpret, tiles)
  num_rows = x_all.shape[0]
  m = scores_flat_M.shape[0]
  slot_pad = jnp.pad(slot_order_M.astype(jnp.int32), (0, cap))
  count = count.reshape(()).astype(jnp.int32)
  start_offset = jnp.asarray(start_offset, dtype=jnp.int32).reshape(())
  scores_f32 = scores_flat_M.astype(_F32)

  def body(start, carry):
    dx, ds, dw1, dw3, dw2 = carry
    w1, w3, w2 = weights_fn()
    slots, valid, tok, gs = _window_tables(
        slot_pad,
        group_sizes_e,
        count,
        start,
        start_offset=start_offset,
        cap=cap,
        top_k=top_k,
    )
    rows = _gather_rows(x_all, tok, valid, cap)
    w_rows = jnp.where(valid, scores_f32[jnp.where(valid, slots, 0)], 0.0)
    gy = jnp.take(grad_out, tok, axis=0).reshape(cap, -1).astype(_F32)
    gy = jnp.where(valid[:, None], gy, 0.0)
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
  w1_shape, w3_shape, w2_shape = weight_shapes
  init = (
      jnp.zeros(x_all.shape, _F32),
      jnp.zeros((m,), _F32),
      jnp.zeros(w1_shape, _F32),
      jnp.zeros(w3_shape, _F32),
      jnp.zeros(w2_shape, _F32),
  )
  dx, ds, dw1, dw3, dw2 = _run_windows(
      body,
      init,
      count,
      cap=cap,
      fori=fori,
      max_windows=max_windows,
      skip_without_overflow=skip_without_overflow,
  )
  if not fp32_weight_grads:
    w1_dtype, w3_dtype, w2_dtype = weight_dtypes
    dw1 = dw1.astype(w1_dtype)
    dw3 = dw3.astype(w3_dtype)
    dw2 = dw2.astype(w2_dtype)
  return dx.astype(x_all.dtype), ds.astype(scores_flat_M.dtype), dw1, dw3, dw2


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
):
  """``partial`` plus the expert outputs of sorted slots ``[cap, count)``.

  ``interpret``, ``fori``, ``max_windows`` and ``tiles`` are test-only (the
  jax_op passes none of them).
  """
  return _overflow_fwd(
      partial,
      x_all,
      scores_flat_M,
      lambda: (w1, w3, w2),
      slot_order_M,
      group_sizes_e,
      count,
      cap=cap,
      top_k=top_k,
      activation=activation,
      start_offset=start_offset,
      use_pallas=use_pallas,
      interpret=interpret,
      fori=fori,
      max_windows=max_windows,
      tiles=tiles,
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
):
  """``(d x_all, d scores_flat_M, d w1, d w3, d w2)`` of the overflow tail.

  With ``fp32_weight_grads`` the weight gradients are returned in FP32 (the
  window sum, not rounded), for a caller that adds them straight into an FP32
  accumulator; otherwise in the weights' dtype.

  ``interpret``, ``fori``, ``max_windows`` and ``tiles`` are test-only (the
  jax_op passes none of them).
  """
  return _overflow_bwd(
      grad_out,
      x_all,
      scores_flat_M,
      lambda: (w1, w3, w2),
      (w1.shape, w3.shape, w2.shape),
      (w1.dtype, w3.dtype, w2.dtype),
      slot_order_M,
      group_sizes_e,
      count,
      cap=cap,
      top_k=top_k,
      activation=activation,
      start_offset=start_offset,
      use_pallas=use_pallas,
      interpret=interpret,
      fori=fori,
      max_windows=max_windows,
      tiles=tiles,
      fp32_weight_grads=fp32_weight_grads,
  )


def _dequantize_fp8_weights(w13_q, w13_scale, w2_q, w2_scale):
  """Dequantize pre-quantized e4m3 expert weights to BF16."""
  w13 = (
      w13_q.astype(_F32) * w13_scale.astype(_F32).reshape(1, 1, -1)
  ).astype(jnp.bfloat16)
  w1, w3 = jnp.split(w13, 2, axis=-1)
  w2 = (
      w2_q.astype(_F32) * w2_scale.astype(_F32).reshape(1, 1, -1)
  ).astype(jnp.bfloat16)
  return w1, w3, w2


def overflow_fwd_pre_impl(
    partial,
    x_all,
    scores_flat_M,
    w13_q,
    w13_scale,
    w2_q,
    w2_scale,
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
):
  """``overflow_fwd_impl`` on pre-quantized FP8 weights, dequantized in-loop.

  Each window dequantizes the weights itself, and the loop sits under a
  ``lax.cond`` on overflow (see ``_run_windows``), so a step without overflow
  never dequantizes and the BF16 forward weights stay unused (dead for DCE).
  """
  return _overflow_fwd(
      partial,
      x_all,
      scores_flat_M,
      lambda: _dequantize_fp8_weights(w13_q, w13_scale, w2_q, w2_scale),
      slot_order_M,
      group_sizes_e,
      count,
      cap=cap,
      top_k=top_k,
      activation=activation,
      start_offset=start_offset,
      use_pallas=use_pallas,
      interpret=interpret,
      fori=fori,
      max_windows=max_windows,
      tiles=tiles,
      skip_without_overflow=True,
  )


def overflow_bwd_pre_impl(
    grad_out,
    x_all,
    scores_flat_M,
    w13_q,
    w13_scale,
    w2_q,
    w2_scale,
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
):
  """``overflow_bwd_impl`` on pre-quantized FP8 weights, dequantized in-loop.

  The weight gradients are BF16 (the dequantized weights' dtype) unless
  ``fp32_weight_grads``.
  """
  num_experts, dim, two_f = w13_q.shape
  hidden_dim = two_f // 2
  return _overflow_bwd(
      grad_out,
      x_all,
      scores_flat_M,
      lambda: _dequantize_fp8_weights(w13_q, w13_scale, w2_q, w2_scale),
      (
          (num_experts, dim, hidden_dim),
          (num_experts, dim, hidden_dim),
          (num_experts, hidden_dim, dim),
      ),
      (jnp.bfloat16,) * 3,
      slot_order_M,
      group_sizes_e,
      count,
      cap=cap,
      top_k=top_k,
      activation=activation,
      start_offset=start_offset,
      use_pallas=use_pallas,
      interpret=interpret,
      fori=fori,
      max_windows=max_windows,
      tiles=tiles,
      fp32_weight_grads=fp32_weight_grads,
      skip_without_overflow=True,
  )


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
  )


def _roe_overflow_fwd_pre_jax(
    partial: jax.Array,
    x_all: jax.Array,
    scores_flat_M: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    slot_order_M: jax.Array,
    group_sizes_e: jax.Array,
    count_1: jax.Array,
    start_offset_1: jax.Array,
    cap: int,
    top_k: int,
    gelu_tanh: bool,
    use_pallas: bool,
) -> jax.Array:
  return overflow_fwd_pre_impl(
      partial,
      x_all,
      scores_flat_M,
      w13_q,
      w13_scale,
      w2_q,
      w2_scale,
      slot_order_M,
      group_sizes_e,
      count_1,
      cap=cap,
      top_k=top_k,
      activation="gelu_tanh" if gelu_tanh else "silu",
      start_offset=start_offset_1,
      use_pallas=use_pallas,
  )


def _roe_overflow_bwd_pre_jax(
    grad_out: jax.Array,
    x_all: jax.Array,
    scores_flat_M: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    slot_order_M: jax.Array,
    group_sizes_e: jax.Array,
    count_1: jax.Array,
    start_offset_1: jax.Array,
    cap: int,
    top_k: int,
    gelu_tanh: bool,
    use_pallas: bool,
    fp32_weight_grads: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  return overflow_bwd_pre_impl(
      grad_out,
      x_all,
      scores_flat_M,
      w13_q,
      w13_scale,
      w2_q,
      w2_scale,
      slot_order_M,
      group_sizes_e,
      count_1,
      cap=cap,
      top_k=top_k,
      activation="gelu_tanh" if gelu_tanh else "silu",
      start_offset=start_offset_1,
      use_pallas=use_pallas,
      fp32_weight_grads=fp32_weight_grads,
  )


# The undecorated functions stay importable so tests can register them under
# the schema jax_op derives from their annotations (Tensor/int/bool).
_roe_overflow_fwd = pallas.jax_op(
    "tt_moe::roe_overflow_fwd", _roe_overflow_fwd_jax
)
_roe_overflow_bwd = pallas.jax_op(
    "tt_moe::roe_overflow_bwd", _roe_overflow_bwd_jax
)
_roe_overflow_fwd_pre = pallas.jax_op(
    "tt_moe::roe_overflow_fwd_pre", _roe_overflow_fwd_pre_jax
)
_roe_overflow_bwd_pre = pallas.jax_op(
    "tt_moe::roe_overflow_bwd_pre", _roe_overflow_bwd_pre_jax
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
      return (grad_out, dx, ds) + (None,) * 10 + (dw1, dw3, dw2)
    return (grad_out, dx, ds, dw1, dw3, dw2) + (None,) * 10


class _RoEOverflowTailPre(torch.autograd.Function):
  """Overflow tail on pre-quantized FP8 weights; BF16 weights route grads only.

  ``w1``, ``w3``, ``w2`` are neither passed to ``_roe_overflow_fwd_pre`` nor
  saved for backward, so XLA DCE drops their BF16 forward all-gathers under
  ``fp8_gather_quantized_weights=True``.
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
      w13_q,
      w13_scale,
      w2_q,
      w2_scale,
      slot_order_M,
      group_sizes_e,
      count_1,
      start_offset_1,
      cap,
      top_k,
      activation,
      w1_sink=None,
      w3_sink=None,
      w2_sink=None,
  ):
    if activation not in ("silu", "gelu_tanh"):
      raise ValueError(f"unsupported overflow activation {activation!r}")
    num_sinks = sum(s is not None for s in (w1_sink, w3_sink, w2_sink))
    if num_sinks not in (0, 3):
      raise ValueError("pass all three overflow weight gradient sinks or none")
    del w3, w2  # Used only by autograd to route backward gradients.
    partial = partial.contiguous()
    x_all = x_all.contiguous()
    scores_flat_M = scores_flat_M.contiguous()
    static = (
        cap,
        top_k,
        activation == "gelu_tanh",
        partial.device.type == "tpu",
    )
    out = _roe_overflow_fwd_pre(
        partial,
        x_all,
        scores_flat_M,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        slot_order_M,
        group_sizes_e,
        count_1,
        start_offset_1,
        *static,
    )
    ctx.save_for_backward(
        x_all,
        scores_flat_M,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        slot_order_M,
        group_sizes_e,
        count_1,
        start_offset_1,
    )
    ctx.cfg = static
    ctx.to_sinks = num_sinks == 3
    ctx.weight_dtype = w1.dtype
    return out

  @staticmethod
  def backward(ctx, grad_out):
    fp32_grads = ctx.to_sinks or ctx.weight_dtype == torch.float32
    dx, ds, dw1, dw3, dw2 = _roe_overflow_bwd_pre(
        grad_out.contiguous(), *ctx.saved_tensors, *ctx.cfg, fp32_grads
    )
    if ctx.to_sinks:
      return (grad_out, dx, ds) + (None,) * 14 + (dw1, dw3, dw2)
    return (
        grad_out,
        dx,
        ds,
        dw1.to(ctx.weight_dtype),
        dw3.to(ctx.weight_dtype),
        dw2.to(ctx.weight_dtype),
    ) + (None,) * 14


def roe_overflow_tail(
    partial,
    routing,
    weights,
    activation="silu",
    weight_grad_sinks=None,
    *,
    prequantized_weights=None,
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
  if prequantized_weights is not None:
    w13_q, w13_scale, w2_q, w2_scale = prequantized_weights
    return _RoEOverflowTailPre.apply(
        partial,
        routing.x_all_G,
        routing.scores_flat_M,
        w1,
        w3,
        w2,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        routing.slot_order_M,
        routing.group_sizes_e,
        routing.count_total.reshape(1).to(torch.int32),
        start_offset_1,
        routing.cap,
        routing.top_k,
        activation,
        *sinks,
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
      *sinks,
  )
