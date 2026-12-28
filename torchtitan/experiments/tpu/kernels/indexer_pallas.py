"""Streaming Pallas Mosaic TPU forward kernel for DeepSeek-V3.2 Lightning Indexer.

Supports both standard causal training (``T == S``) and Context-Parallel /
document-packed training (``T != S`` with arbitrary ``q_positions`` /
``k_positions`` and separate ``k_segment_ids``), as well as BF16 (default) and
optional TPU7x FP8 (``float8_e4m3fn`` + dynamic per-token quantization).

Forward paths:
  1. **Hybrid TC Causal Score + 32-Subcore SparseCore Top-K**
     (``indexer_topk_fwd_chunked_pallas``, auto-selected on TPU7x when eligible):
     streams queries in bounded chunks (``<= 128 MiB`` per chunk, ``<= 256 MiB``
     with 1-step pipelining even at ``S = 1M``) through a double-buffered
     Pallas causal/segment-skipping MXU score kernel (zero-DMA dead-tile
     skipping), software-pipelined 1 step ahead with ``tokamax`` 32-subcore
     SparseCore radix Top-K, followed by exact ascending key order and fp32
     ``lse_q``.
  2. **Pure-TC VMEM Radix + Butterfly Compaction**
     (``_indexer_topk_fwd_tc_pallas``, fallback for CPU ``interpret=True``,
     non-SC devices, non-16-aligned ``K``, or ``K > S``): exact lowest-index
     tie-breaking entirely in VMEM without materializing ``[B, T, S]`` in HBM.

Outputs:
  - ``topk_indices [B, T, K]`` int32: distinct valid keys per query, strictly
    ascending, ``-1`` suffix-padded when fewer than ``K`` causal same-document
    keys exist.
  - ``lse_q [B, T]`` fp32: exact ``logsumexp`` over each query's selected valid
    top-k scores (``-inf`` if a row has zero valid keys).
  - optional ``topk_scores [B, T, K]`` fp32 (``-inf`` in ``-1`` slots).
"""

from __future__ import annotations

import functools
import inspect
import math
from typing import Any

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
# pyformat: disable
# With torch_tpu, torch must be imported before spmd_types to avoid a circular
# import when torch autoloads torch_tpu -> torch.distributed.fsdp -> spmd_types.
import torch  # isort: skip
import spmd_types as spmd
# pyformat: enable
from torch_tpu._internal import pallas

LANES = 128
# Signed int32 sentinel strictly smaller than ord(-inf) == -0x7F800001.
EMPTY_ORD = -0x80000000  # int32(-2147483648)
_SIGN_FLIP_MASK = 0x7FFFFFFF
_FP8_E4M3_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
# Per-chunk transient score HBM cap (128 MiB -> 32M fp32 elements).
_DEFAULT_SCORE_CHUNK_ELEMS = 32 * 1024 * 1024


def _align_up(x: int, multiple: int) -> int:
  return ((x + multiple - 1) // multiple) * multiple


def _f32_to_ord_i32(score: jax.Array, valid: jax.Array) -> jax.Array:
  """Order-preserving bijection f32 -> signed int32, with invalid -> EMPTY_ORD.

  Normalizes ``-0.0`` to ``+0.0`` via ``score + 0.0`` so signed zeros tie
  identically to PyTorch/XLA ``top_k``. Invalid entries map strictly to
  ``EMPTY_ORD = -2^31 < ord(-inf)``.
  """
  bits = lax.bitcast_convert_type(
      score.astype(jnp.float32) + jnp.float32(0.0), jnp.int32
  )
  sign = lax.shift_right_arithmetic(bits, jnp.int32(31))
  ord_key = lax.bitwise_xor(
      bits, lax.bitwise_and(sign, jnp.int32(_SIGN_FLIP_MASK))
  )
  return jnp.where(valid, ord_key, jnp.int32(EMPTY_ORD))


def _ord_i32_to_f32(ord_key: jax.Array) -> jax.Array:
  """Inverse of ``_f32_to_ord_i32``; maps ``EMPTY_ORD`` to ``-inf``."""
  valid = ord_key > jnp.int32(EMPTY_ORD)
  sign = lax.shift_right_arithmetic(ord_key, jnp.int32(31))
  bits = lax.bitwise_xor(
      ord_key, lax.bitwise_and(sign, jnp.int32(_SIGN_FLIP_MASK))
  )
  f32 = lax.bitcast_convert_type(bits, jnp.float32)
  return jnp.where(valid, f32, jnp.float32(-jnp.inf))


def _intra_tile_cumsum(x: jax.Array, lane_iota: jax.Array) -> jax.Array:
  """Inclusive prefix sum along the 128-lane minor axis using 7 pltpu.roll ops."""
  acc = x
  for shift in (1, 2, 4, 8, 16, 32, 64):
    rolled = pltpu.roll(acc, shift, 1)
    acc = acc + jnp.where(lane_iota >= shift, rolled, jnp.int32(0))
  return acc


def _shl_pair(
    cur: jax.Array, nxt: jax.Array, shift: int, lane_iota: jax.Array
) -> jax.Array:
  """Shifts concatenated ``[cur | nxt]`` left by ``shift`` (1 <= shift < 128)."""
  cur_l = pltpu.roll(cur, LANES - shift, 1)
  nxt_l = pltpu.roll(nxt, LANES - shift, 1)
  return jnp.where(lane_iota < (LANES - shift), cur_l, nxt_l)


def _quantize_qk_fp8(
    q: jax.Array,
    k: jax.Array,
    w: jax.Array,
    k_scale: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Dynamic per-token/head FP8 E4M3 quantization for Lightning Indexer.

  Exploits positive homogeneity of ReLU:
    ``w * ReLU((s_q * q_f8) . (s_k * k_f8)) = s_k * (w * s_q) * ReLU(q_f8 . k_f8)``
  folding ``s_q`` into ``w`` for zero inner-loop overhead and applying ``s_k``
  once per ``[bq, bkv]`` score tile after the head reduction.

  Computes ``amax`` directly in the input dtype (avoiding a full-tensor float32
  copy of ``q`` in HBM) and scales by reciprocal ``inv_scale``.
  """
  inv_max = jnp.float32(1.0 / _FP8_E4M3_MAX)
  q_amax = jnp.max(jnp.abs(q), axis=-1, keepdims=True).astype(jnp.float32)
  q_sc = jnp.maximum(q_amax * inv_max, jnp.float32(1e-12))
  q_inv_sc = (jnp.float32(1.0) / q_sc).astype(q.dtype)
  q_fp8 = (q * q_inv_sc).astype(jnp.float8_e4m3fn)
  w_eff = w.astype(jnp.float32) * q_sc[..., 0]

  k_amax = jnp.max(jnp.abs(k), axis=-1, keepdims=True).astype(jnp.float32)
  k_sc = jnp.maximum(k_amax * inv_max, jnp.float32(1e-12))
  k_inv_sc = (jnp.float32(1.0) / k_sc).astype(k.dtype)
  k_fp8 = (k * k_inv_sc).astype(jnp.float8_e4m3fn)
  k_sc_2d = k_sc[..., 0]
  if k_scale is not None:
    k_sc_2d = k_sc_2d * k_scale.astype(jnp.float32)
  return q_fp8, k_fp8, w_eff, k_sc_2d


def _validate_and_normalize_fwd_inputs(
    q: jax.Array,
    k: jax.Array,
    w: jax.Array,
    segment_ids: jax.Array,
    *,
    topk: int,
    k_segment_ids: jax.Array | None,
    q_segment_ids_hi: jax.Array | None = None,
    q_positions: jax.Array | None,
    k_positions: jax.Array | None,
    k_scale: jax.Array | None,
    use_fp8: bool,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array | None,
    jax.Array,
    jax.Array,
    jax.Array | None,
    bool,
]:
  """Validates forward inputs and applies optional dynamic FP8 quantization."""
  if topk <= 0:
    raise ValueError(f"topk must be positive, got {topk}.")
  if q.ndim != 4:
    raise ValueError(f"Expected 4D q [B, T, H, D], got {q.shape}.")
  b, t, h_idx, d_idx = q.shape
  if k.ndim != 3 or k.shape[0] != b or k.shape[2] != d_idx:
    raise ValueError(f"Expected k shape {(b, 'S', d_idx)}, got {k.shape}.")
  s = k.shape[1]
  if w.shape != (b, t, h_idx):
    raise ValueError(f"Expected w shape {(b, t, h_idx)}, got {w.shape}.")
  if segment_ids.shape != (b, t):
    raise ValueError(
        f"Expected segment_ids shape {(b, t)}, got {segment_ids.shape}."
    )
  if k_segment_ids is None:
    if t != s:
      raise ValueError(
          f"k_segment_ids is required when T ({t}) != S ({s})."
      )
    k_seg = segment_ids
  else:
    if k_segment_ids.shape != (b, s):
      raise ValueError(
          f"Expected k_segment_ids shape {(b, s)}, got {k_segment_ids.shape}."
      )
    k_seg = k_segment_ids
  if q_segment_ids_hi is None:
    q_seg_hi = None
  else:
    if q_segment_ids_hi.shape != (b, t):
      raise ValueError(
          f"Expected q_segment_ids_hi shape {(b, t)}, got "
          f"{q_segment_ids_hi.shape}."
      )
    q_seg_hi = q_segment_ids_hi.astype(jnp.int32)

  has_custom_pos = (q_positions is not None) or (k_positions is not None)
  if q_positions is None:
    q_pos = jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32)[None, :], (b, t))
  else:
    if q_positions.shape != (b, t):
      raise ValueError(
          f"Expected q_positions shape {(b, t)}, got {q_positions.shape}."
      )
    q_pos = q_positions.astype(jnp.int32)

  if k_positions is None:
    k_pos = jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
  else:
    if k_positions.shape != (b, s):
      raise ValueError(
          f"Expected k_positions shape {(b, s)}, got {k_positions.shape}."
      )
    k_pos = k_positions.astype(jnp.int32)

  if k_scale is not None and k_scale.shape != (b, s):
    raise ValueError(
        f"Expected k_scale shape {(b, s)}, got {k_scale.shape}."
    )
  if s % LANES != 0:
    raise ValueError(f"Key sequence length S ({s}) must be a multiple of 128.")
  if d_idx % LANES != 0:
    raise ValueError(f"Indexer head_dim ({d_idx}) must be a multiple of 128.")

  q_in, k_in, w_in, k_sc_in = q, k, w.astype(jnp.float32), k_scale
  if use_fp8 and q_in.dtype != jnp.float8_e4m3fn:
    q_in, k_in, w_in, k_sc_in = _quantize_qk_fp8(q_in, k_in, w_in, k_sc_in)
  elif k_sc_in is not None:
    k_sc_in = k_sc_in.astype(jnp.float32)

  if q_in.dtype != k_in.dtype:
    raise ValueError(
        f"q and k must have matching dtypes, got {q_in.dtype} vs {k_in.dtype}."
    )
  return (
      q_in,
      k_in,
      w_in,
      segment_ids.astype(jnp.int32),
      k_seg.astype(jnp.int32),
      q_seg_hi,
      q_pos,
      k_pos,
      k_sc_in,
      has_custom_pos,
  )


def _select_valid_bq(
    requested_bq: int, t: int, *, h_idx: int, is_fp8: bool
) -> int:
  """Selects a valid query tile size dividing ``t`` (multiple of 8)."""
  bq = min(requested_bq, t)
  while bq >= 8:
    if t % bq == 0 and bq % 8 == 0:
      if (not is_fp8) or ((h_idx * bq) % 32 == 0):
        return bq
    bq -= 8
  raise ValueError(
      f"No valid block_q <= {requested_bq} divides T={t} (h_idx={h_idx}, "
      f"fp8={is_fp8})."
  )


def _select_valid_h_chunk(
    requested_hc: int, h_idx: int, *, bq: int, is_fp8: bool
) -> int:
  """Selects a divisor of ``h_idx`` respecting 8-bit 32-row sublane packing."""
  min_hc = 1
  if is_fp8 and bq % 32 != 0:
    # Need (hc * bq) % 32 == 0 for 8-bit VMEM slicing on TPU.
    while (min_hc * bq) % 32 != 0:
      min_hc += 1
  hc = min(requested_hc, h_idx)
  while hc >= min_hc:
    if h_idx % hc == 0 and ((not is_fp8) or ((hc * bq) % 32 == 0)):
      return hc
    hc -= 1
  # Fallback upward if requested_hc was smaller than min_hc.
  for cand in range(min_hc, h_idx + 1):
    if h_idx % cand == 0 and ((not is_fp8) or ((cand * bq) % 32 == 0)):
      return cand
  raise ValueError(
      f"No valid h_chunk divides H_idx={h_idx} with bq={bq}, fp8={is_fp8}."
  )


def _select_q_chunk_size(
    t: int, s: int, bq: int, q_chunk_size: int | None
) -> int:
  """Selects query chunk size dividing ``t`` and ``bq`` within 128 MiB HBM."""
  if q_chunk_size is not None:
    qc = min(q_chunk_size, t)
    if qc < bq or qc % bq != 0 or t % qc != 0:
      raise ValueError(
          f"q_chunk_size ({qc}) must be a multiple of block_q ({bq}) dividing "
          f"T ({t})."
      )
    return qc
  max_rows = max(bq, _DEFAULT_SCORE_CHUNK_ELEMS // s)
  max_rows = min(t, max_rows)
  # Pick largest divisor of t that is a multiple of bq and <= max_rows.
  best = bq
  nb = t // bq
  max_nb = max_rows // bq
  for d in range(min(nb, max_nb), 0, -1):
    if nb % d == 0:
      best = d * bq
      break
  return best


def _can_use_sc_topk(
    s: int,
    topk: int,
    *,
    interpret: bool,
    use_sparse_core: bool | None,
) -> bool:
  """Returns True when Tokamax 32-subcore SparseCore top_k is usable."""
  if interpret or use_sparse_core is False:
    return False
  if topk % 16 != 0 or not (0 < topk <= 4096) or topk > s:
    return False
  if s % 16 != 0 or s > 1048576:
    return False
  try:
    info = pltpu.get_tpu_info()
    if info.generation < 7 or info.sparse_core is None:
      return False
  except (AttributeError, RuntimeError, ValueError):
    return False
  try:
    from tokamax._src.ops.topk import pallas_mosaic_tpu_kernel  # pylint: disable=g-import-not-at-top

    return hasattr(pallas_mosaic_tpu_kernel, "sparsecore_topk")
  except ImportError:
    return False


# -----------------------------------------------------------------------------
# Fast Hybrid Direction C Forward:
#   1. Zero-DMA dead-tile skipping score kernel (bq=256, bkv=512, [B, T, H*D]).
#   2. 32-subcore SparseCore radix Top-K with zero-sort ascending output.
#   Stage 1: Zero-copy [B, T, H*D] + zero-DMA dead-tile skipping Pallas score
#            kernel with bq=256, bkv=512 full MXU tiles and [B, T, H] weights
#   Stage 2: Software-pipelined 32-subcore SparseCore radix Top-K (already
#            strictly ascending with lowest-index tie-breaking -> ZERO TC sort!)
#   Stage 3: Exact fp32 lse_q over selected valid top-k scores
# -----------------------------------------------------------------------------

# Fields of the per-query-tile and per-key-tile SMEM scalar-prefetch tables.
_Q_MAX_POS, _Q_MIN_SEG, _Q_MAX_SEG, _Q_LO_KV, _Q_HI_KV = range(5)
_Q_FIELDS = 5
_KV_MIN_SEG, _KV_MAX_SEG, _KV_MIN_POS = range(3)
_KV_FIELDS = 3
_ALWAYS_LIVE_POS = 2**31 - 1
_LOG2E = 1.4426950408889634


def _first_last_live(live: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Returns `(first_live, last_live)` along the last axis (0 when none)."""
  n = live.shape[-1]
  any_live = jnp.any(live, axis=-1)
  first = jnp.argmax(live, axis=-1)
  last = n - 1 - jnp.argmax(live[..., ::-1], axis=-1)
  return (
      jnp.where(any_live, first, 0).astype(jnp.int32),
      jnp.where(any_live, last, 0).astype(jnp.int32),
  )


def _column(x: jax.Array, h: int, iota: jax.Array) -> jax.Array:
  """Extracts column ``h`` of ``x [rows, H]`` as ``[rows, 1]`` lane-safely."""
  return jnp.sum(
      jnp.where(iota == h, x, jnp.float32(0.0)), axis=1, keepdims=True
  )


def _score_tile_live(
    qt_ref, kt_ref, qi, kj, *, causal: bool
) -> jax.Array:
  """Whether tile ``(qi, kj)`` may contain at least one visible pair."""
  q_off = qi * _Q_FIELDS
  k_off = kj * _KV_FIELDS
  seg_ok = (kt_ref[k_off + _KV_MAX_SEG] >= qt_ref[q_off + _Q_MIN_SEG]) & (
      kt_ref[k_off + _KV_MIN_SEG] <= qt_ref[q_off + _Q_MAX_SEG]
  )
  if causal:
    return seg_ok & (kt_ref[k_off + _KV_MIN_POS] <= qt_ref[q_off + _Q_MAX_POS])
  return seg_ok


def _indexer_score_chunk_kernel(
    # Scalar-prefetched SMEM block tables.
    qt_ref,         # [n_q * _Q_FIELDS] i32
    kt_ref,         # [n_kv * _KV_FIELDS] i32
    # VMEM inputs (zero-copy [bq, H*D] q, [bq, H] w; clamped zero-DMA KV).
    q_ref,          # [bq, H * D] bf16 / f8_e4m3fn / f32
    w_ref,          # [bq, H] f32
    seg_q_ref,      # [bq, 1] i32
    pos_q_ref,      # [bq, 1] i32
    k_ref,          # [bkv, D] matching q.dtype
    seg_k_ref,      # [1, bkv] i32
    pos_k_ref,      # [1, bkv] i32
    *tail_refs,     # optional seg_q_hi_ref [bq, 1] i32, optional k_scale_ref [1, bkv] f32, then out_score_ref [bq, bkv] f32
    h_idx: int,
    d_idx: int,
    bq: int,
    bkv: int,
    causal: bool,
    has_k_scale: bool,
    use_transposed_w: bool,
    has_seg_q_hi: bool = False,
) -> None:
  """Computes one ``[bq, bkv]`` causal+doc masked Lightning Indexer score tile."""
  idx_tail = 0
  if has_seg_q_hi:
    seg_q_hi_ref = tail_refs[idx_tail]
    idx_tail += 1
  else:
    seg_q_hi_ref = None
  if has_k_scale:
    k_scale_ref = tail_refs[idx_tail]
    idx_tail += 1
  else:
    k_scale_ref = None
  out_score_ref = tail_refs[idx_tail]

  qi = pl.program_id(0)
  kj = pl.program_id(1)
  active = _score_tile_live(qt_ref, kt_ref, qi, kj, causal=causal)

  @pl.when(active)
  def _compute():
    k_tile = k_ref[...]
    prec = lax.Precision.HIGHEST if k_tile.dtype == jnp.float32 else None

    if use_transposed_w:
      # Compute transposed [bkv, bq] scores so w_ref[h] ([1, bq]) is directly
      # lane-aligned (eliminating H cross-lane _column reductions) and pay only
      # one [bkv, bq] -> [bq, bkv] transpose after accumulating all H heads.
      acc0 = jnp.zeros((bkv, bq), dtype=jnp.float32)
      acc1 = jnp.zeros((bkv, bq), dtype=jnp.float32)
      for h in range(h_idx):
        q_h = q_ref[:, h * d_idx : (h + 1) * d_idx]
        logits_t = lax.dot_general(
            k_tile,
            q_h,
            (((1,), (1,)), ((), ())),
            precision=prec,
            preferred_element_type=jnp.float32,
        )  # [bkv, bq]
        term = w_ref[h] * jnp.maximum(logits_t, jnp.float32(0.0))
        if (h & 1) == 0:
          acc0 = acc0 + term
        else:
          acc1 = acc1 + term
      score_tile = (acc0 + acc1).T  # [bq, bkv]
    else:
      w_tile = w_ref[...].astype(jnp.float32)
      w_iota = lax.broadcasted_iota(jnp.int32, w_tile.shape, 1)
      # Dual accumulators let Mosaic overlap both TPU7x MXUs across heads.
      acc0 = jnp.zeros((bq, bkv), dtype=jnp.float32)
      acc1 = jnp.zeros((bq, bkv), dtype=jnp.float32)
      for h in range(h_idx):
        q_h = q_ref[:, h * d_idx : (h + 1) * d_idx]
        logits_h = lax.dot_general(
            q_h,
            k_tile,
            (((1,), (1,)), ((), ())),
            precision=prec,
            preferred_element_type=jnp.float32,
        )  # [bq, bkv]
        term = _column(w_tile, h, w_iota) * jnp.maximum(
            logits_h, jnp.float32(0.0)
        )
        if (h & 1) == 0:
          acc0 = acc0 + term
        else:
          acc1 = acc1 + term
      score_tile = acc0 + acc1

    if has_k_scale:
      assert k_scale_ref is not None
      score_tile = score_tile * k_scale_ref[...]

    seg_q_lo = seg_q_ref[...]
    seg_k_v = seg_k_ref[...]
    if has_seg_q_hi:
      assert seg_q_hi_ref is not None
      seg_q_hi = seg_q_hi_ref[...]
      valid = (seg_k_v >= seg_q_lo) & (seg_k_v <= seg_q_hi)
    else:
      seg_q_hi = seg_q_lo
      valid = seg_q_lo == seg_k_v
    if causal:
      valid = valid & (pos_q_ref[...] >= pos_k_ref[...])
    # Canonicalize -0.0 -> +0.0 so bitwise SparseCore top-k treats +/-0.0 identically.
    score_canon = jnp.where(
        score_tile == jnp.float32(0.0), jnp.float32(0.0), score_tile
    )
    if has_seg_q_hi:
      # On a multi-doc boundary block (seg_q_hi > seg_q_lo), force-select the
      # <= (block_size - 1) new-document intra-block keys so every token in the
      # newer document retains its causal self-key without starving the older doc.
      boost = valid & (seg_q_hi > seg_q_lo) & (seg_k_v > seg_q_lo)
      score_canon = jnp.where(
          boost, jnp.float32(jnp.finfo(jnp.float32).max), score_canon
      )
    out_score_ref[...] = jnp.where(valid, score_canon, jnp.float32(-jnp.inf))

  @pl.when(~active)
  def _skip():
    out_score_ref[...] = jnp.full(
        (bq, bkv), jnp.float32(-jnp.inf), dtype=jnp.float32
    )


def _select_score_bq(
    requested_bq: int,
    t: int,
    *,
    h_idx: int,
    d_idx: int,
    bkv: int,
    q_dtype: Any,
    vmem_limit_bytes: int,
) -> int:
  """Selects largest valid ``bq <= requested_bq`` dividing ``t`` and fitting VMEM."""
  itemsize = jnp.dtype(q_dtype).itemsize
  min_sublanes = 8 * max(1, 4 // itemsize)
  bq = min(requested_bq, t)
  bq = (bq // min_sublanes) * min_sublanes
  while bq >= min_sublanes:
    if t % bq == 0:
      use_transposed_w = (bq % LANES == 0) and (bkv % LANES == 0)
      # (h_idx, 1, bq) VMEM pads the singleton sublane dim to 8 sublanes.
      w_bytes = (2 * h_idx * 8 * bq * 4) if use_transposed_w else (2 * bq * h_idx * 4)
      tile_mult = 6 if use_transposed_w else 5
      vmem_est = (
          2 * bq * h_idx * d_idx * itemsize
          + w_bytes
          + 2 * bkv * d_idx * itemsize
          + tile_mult * bq * bkv * 4
      )
      if vmem_est <= vmem_limit_bytes:
        return bq
    bq -= min_sublanes
  for align in (min_sublanes, 8):
    for cand in range(min(requested_bq, t), 0, -1):
      if t % cand == 0 and cand % align == 0:
        return cand
  raise ValueError(
      f"No valid block_q <= {requested_bq} divides T={t} "
      f"(h_idx={h_idx}, d_idx={d_idx}, dtype={q_dtype})."
  )


def indexer_score_chunk_pallas(
    q_chunk_2d: jax.Array,  # [q_chunk, H * D] (zero-copy view of [B, T, H, D])
    w_chunk_2d: jax.Array,  # [q_chunk, H] f32
    seg_q_col: jax.Array,   # [q_chunk, 1] i32
    pos_q_col: jax.Array,   # [q_chunk, 1] i32
    k_seq: jax.Array,       # [S, D]
    seg_k_row: jax.Array,   # [1, S] i32
    pos_k_row: jax.Array,   # [1, S] i32
    k_seg_min: jax.Array,   # [n_kv] i32
    k_seg_max: jax.Array,   # [n_kv] i32
    k_pos_min: jax.Array,   # [n_kv] i32
    *,
    h_idx: int,
    bq: int,
    bkv: int,
    causal: bool = True,
    seg_q_hi_col: jax.Array | None = None,  # [q_chunk, 1] i32
    k_scale_row: jax.Array | None = None,  # [1, S] f32
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> jax.Array:
  """Computes masked ``[q_chunk, S]`` fp32 scores with zero-DMA tile skipping."""
  q_chunk = q_chunk_2d.shape[0]
  n_q = q_chunk // bq
  s, d_idx = k_seq.shape
  n_kv = s // bkv
  has_seg_q_hi = seg_q_hi_col is not None
  has_k_scale = k_scale_row is not None

  q_seg_lo_blks = seg_q_col.reshape(n_q, bq)
  q_seg_min = jnp.min(q_seg_lo_blks, axis=-1)
  q_seg_hi_blks = (
      seg_q_hi_col.reshape(n_q, bq) if has_seg_q_hi else q_seg_lo_blks
  )
  q_seg_max = jnp.max(q_seg_hi_blks, axis=-1)
  if causal:
    q_pos_max = jnp.max(pos_q_col.reshape(n_q, bq), axis=-1)
  else:
    q_pos_max = jnp.full((n_q,), _ALWAYS_LIVE_POS, dtype=jnp.int32)

  live_mat = (k_seg_max[None, :] >= q_seg_min[:, None]) & (
      k_seg_min[None, :] <= q_seg_max[:, None]
  )
  if causal:
    live_mat = live_mat & (k_pos_min[None, :] <= q_pos_max[:, None])
  lo_kv, hi_kv = _first_last_live(live_mat)
  q_table = jnp.stack(
      [q_pos_max, q_seg_min, q_seg_max, lo_kv, hi_kv], axis=-1
  ).astype(jnp.int32).reshape(-1)
  kv_table = jnp.stack(
      [k_seg_min, k_seg_max, k_pos_min], axis=-1
  ).astype(jnp.int32).reshape(-1)

  def _kv_idx(qi, kj, qt, kt):
    live = _score_tile_live(qt, kt, qi, kj, causal=causal)
    lo = qt[qi * _Q_FIELDS + _Q_LO_KV]
    hi = qt[qi * _Q_FIELDS + _Q_HI_KV]
    return jnp.where(live, kj, jnp.where(kj > hi, hi, lo))

  use_transposed_w = (bq % LANES == 0) and (bkv % LANES == 0)
  if use_transposed_w:
    w_in = jnp.swapaxes(w_chunk_2d.astype(jnp.float32), 0, 1)[:, None, :]
    w_spec = pl.BlockSpec((h_idx, 1, bq), lambda qi, kj, *_: (0, 0, qi))
  else:
    w_in = w_chunk_2d.astype(jnp.float32)
    w_spec = pl.BlockSpec((bq, h_idx), lambda qi, kj, *_: (qi, 0))

  in_specs: list[Any] = [
      pl.BlockSpec((bq, h_idx * d_idx), lambda qi, kj, *_: (qi, 0)),
      w_spec,
      pl.BlockSpec((bq, 1), lambda qi, kj, *_: (qi, 0)),
      pl.BlockSpec((bq, 1), lambda qi, kj, *_: (qi, 0)),
      pl.BlockSpec((bkv, d_idx), lambda qi, kj, qt, kt: (_kv_idx(qi, kj, qt, kt), 0)),
      pl.BlockSpec((1, bkv), lambda qi, kj, qt, kt: (0, _kv_idx(qi, kj, qt, kt))),
      pl.BlockSpec((1, bkv), lambda qi, kj, qt, kt: (0, _kv_idx(qi, kj, qt, kt))),
  ]
  extra_inputs: list[jax.Array] = []
  if has_seg_q_hi:
    assert seg_q_hi_col is not None
    in_specs.append(pl.BlockSpec((bq, 1), lambda qi, kj, *_: (qi, 0)))
    extra_inputs.append(seg_q_hi_col)
  if has_k_scale:
    assert k_scale_row is not None
    in_specs.append(
        pl.BlockSpec(
            (1, bkv), lambda qi, kj, qt, kt: (0, _kv_idx(qi, kj, qt, kt))
        )
    )
    extra_inputs.append(k_scale_row)

  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=2,
      grid=(n_q, n_kv),
      in_specs=in_specs,
      out_specs=pl.BlockSpec((bq, bkv), lambda qi, kj, *_: (qi, kj)),
  )
  kern = functools.partial(
      _indexer_score_chunk_kernel,
      h_idx=h_idx,
      d_idx=d_idx,
      bq=bq,
      bkv=bkv,
      causal=causal,
      has_k_scale=has_k_scale,
      use_transposed_w=use_transposed_w,
      has_seg_q_hi=has_seg_q_hi,
  )

  if vmem_limit_bytes is None:
    try:
      vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)
    except (AttributeError, RuntimeError, ValueError):
      vmem_limit_bytes = 56 * 2**20

  return pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      out_shape=jax.ShapeDtypeStruct((q_chunk, s), jnp.float32),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.PARALLEL, pltpu.ARBITRARY),
          vmem_limit_bytes=vmem_limit_bytes,
      ),
      interpret=interpret,
      name="lightning_indexer_score_chunk",
  )(
      q_table,
      kv_table,
      q_chunk_2d,
      w_in,
      seg_q_col,
      pos_q_col,
      k_seq,
      seg_k_row,
      pos_k_row,
      *extra_inputs,
  )


def _sc_topk_raw(
    scores_2d: jax.Array,  # [q_chunk, S] f32
    topk: int,
    *,
    row_lengths: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
  """Pure SparseCore top-k returning raw `(idx, f32_bits)` for TC/SC overlap."""
  from tokamax._src.ops.topk import pallas_mosaic_tpu_kernel  # pylint: disable=g-import-not-at-top

  # Pass `ordered=True` when supported by the installed tokamax build; on
  # builds predating the `ordered` kwarg, `sparsecore_topk` still emits
  # scan-order strictly ascending valid indices with lowest-index tie-breaking
  # once `-0.0` is canonicalized to `+0.0` by the score kernel (verified on
  # TPU7x across p=1 and p>1 S=128K).
  sc_topk_fn = pallas_mosaic_tpu_kernel.sparsecore_topk
  sc_kwargs: dict[str, Any] = {
      "k": topk,
      "row_lengths": row_lengths,
      "return_scores": True,
  }
  if "ordered" in inspect.signature(sc_topk_fn).parameters:
    sc_kwargs["ordered"] = True
  return sc_topk_fn(scores_2d, **sc_kwargs)


def _finalize_topk_and_lse(
    raw_idx: jax.Array,  # [..., K] int32
    raw_sc: jax.Array,   # [..., K] f32
    s: int,
    *,
    return_scores: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Masks invalid slots and computes exact fp32 `lse_q` via native `exp2`."""
  is_valid = (raw_idx >= jnp.int32(0)) & (raw_idx < jnp.int32(s))
  out_idx = jnp.where(is_valid, raw_idx, jnp.int32(-1))
  out_sc = jnp.where(is_valid, raw_sc, jnp.float32(-jnp.inf))

  has_any = jnp.any(is_valid, axis=-1)
  row_max = jnp.max(out_sc, axis=-1, keepdims=True)
  row_max_safe = jnp.where(has_any[..., None], row_max, jnp.float32(0.0))
  diff = jnp.where(is_valid, out_sc - row_max_safe, jnp.float32(0.0))
  exp_vals = jnp.where(
      is_valid,
      jnp.exp2(diff * jnp.float32(_LOG2E)),
      jnp.float32(0.0),
  )
  exp_sum = jnp.sum(exp_vals, axis=-1)
  lse_q = jnp.where(
      has_any,
      row_max_safe[..., 0]
      + jnp.log(jnp.where(has_any, exp_sum, jnp.float32(1.0))),
      jnp.float32(-jnp.inf),
  )
  if not return_scores:
    out_sc = jnp.zeros(raw_idx.shape[:-1] + (1,), dtype=jnp.float32)
  return out_idx, lse_q, out_sc


def _topk_sort_and_lse(
    scores_2d: jax.Array,  # [q_chunk, S] f32
    topk: int,
    *,
    row_lengths: jax.Array | None,
    use_sc_topk: bool,
    return_scores: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Selects top-k per row (SparseCore or XLA), sorts ascending if needed, computes lse."""
  _, s = scores_2d.shape
  if use_sc_topk:
    raw_idx, raw_bits = _sc_topk_raw(scores_2d, topk, row_lengths=row_lengths)
    raw_sc = lax.bitcast_convert_type(raw_bits, jnp.float32)
    return _finalize_topk_and_lse(
        raw_idx, raw_sc, s, return_scores=return_scores
    )

  sc_in = scores_2d
  if row_lengths is not None:
    cols = jnp.arange(s, dtype=jnp.int32)[None, :]
    sc_in = jnp.where(cols < row_lengths[:, None], sc_in, jnp.float32(-jnp.inf))
  if topk > s:
    sc_in = jnp.pad(
        sc_in, ((0, 0), (0, topk - s)), constant_values=jnp.float32(-jnp.inf)
    )
  top_vals, top_idx = lax.top_k(sc_in, topk)
  valid_top = (top_vals > jnp.float32(-jnp.inf)) & (top_idx < jnp.int32(s))
  raw_idx = jnp.where(valid_top, top_idx.astype(jnp.int32), jnp.int32(-1))
  raw_sc = jnp.where(valid_top, top_vals, jnp.float32(-jnp.inf))

  # XLA top_k returns score-descending order; sort K entries ascending by key.
  valid_slot = (raw_idx >= jnp.int32(0)) & (raw_idx < jnp.int32(s))
  sort_key = jnp.where(valid_slot, raw_idx, jnp.int32(s))
  sorted_key, sorted_sc = lax.sort(
      (sort_key, raw_sc), dimension=-1, num_keys=1
  )
  return _finalize_topk_and_lse(
      sorted_key, sorted_sc, s, return_scores=return_scores
  )


def indexer_topk_fwd_chunked_pallas(
    q: jax.Array,
    k: jax.Array,
    w: jax.Array,
    segment_ids: jax.Array,
    *,
    topk: int,
    k_segment_ids: jax.Array | None = None,
    q_segment_ids_hi: jax.Array | None = None,
    q_positions: jax.Array | None = None,
    k_positions: jax.Array | None = None,
    k_scale: jax.Array | None = None,
    use_fp8: bool = False,
    causal: bool = True,
    q_chunk_size: int | None = None,
    block_q: int = 256,
    block_kv: int | None = None,
    h_chunk: int = 8,
    return_scores: bool = False,
    use_sc_topk: bool | None = None,
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
  """Hybrid TensorCore chunked causal score + SparseCore Top-K forward.

  Uses a zero-copy ``[B, T, H*D]`` query layout, SMEM zero-DMA dead-tile
  skipping, tight per-row ``row_lengths`` (covering CP head-tail shards and
  packed multi-document sequences), and pure TC/SC software pipelining inside
  a single ``lax.scan``, bounding transient score HBM to ``<= 128 MiB``.
  """
  del h_chunk  # Retained in signature for caller compatibility.
  (
      q_in,
      k_in,
      w_in,
      q_seg,
      k_seg,
      q_seg_hi,
      q_pos,
      k_pos,
      k_sc_in,
      _,
  ) = _validate_and_normalize_fwd_inputs(
      q,
      k,
      w,
      segment_ids,
      topk=topk,
      k_segment_ids=k_segment_ids,
      q_segment_ids_hi=q_segment_ids_hi,
      q_positions=q_positions,
      k_positions=k_positions,
      k_scale=k_scale,
      use_fp8=use_fp8,
  )
  b, t, h_idx, d_idx = q_in.shape
  s = k_in.shape[1]

  if vmem_limit_bytes is None:
    try:
      eff_vmem = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)
    except (AttributeError, RuntimeError, ValueError):
      eff_vmem = 56 * 2**20
  else:
    eff_vmem = vmem_limit_bytes

  if block_kv is None:
    bkv = 1024 if (s >= 8192 and s % 1024 == 0) else min(512, s)
  else:
    bkv = min(block_kv, s)
  if bkv % LANES != 0 or s % bkv != 0:
    raise ValueError(
        f"block_kv ({bkv}) must be a multiple of 128 dividing S ({s})."
    )
  bq_req = block_q if q_chunk_size is None else min(block_q, q_chunk_size)
  bq = _select_score_bq(
      bq_req,
      t,
      h_idx=h_idx,
      d_idx=d_idx,
      bkv=bkv,
      q_dtype=q_in.dtype,
      vmem_limit_bytes=eff_vmem,
  )
  qc = _select_q_chunk_size(t, s, bq, q_chunk_size)
  n_qc = t // qc
  n_q = qc // bq
  n_kv = s // bkv

  if use_sc_topk is None:
    sc_flag = _can_use_sc_topk(s, topk, interpret=interpret, use_sparse_core=True)
  else:
    sc_flag = bool(use_sc_topk)
    if sc_flag and not _can_use_sc_topk(
        s, topk, interpret=interpret, use_sparse_core=True
    ):
      raise ValueError(
          f"SparseCore top_k requested but unsupported for S={s}, K={topk}, "
          f"interpret={interpret}."
      )

  # Zero-copy reshape views (no HBM transpose copy of q or w).
  q_chunks = q_in.reshape(b * n_qc, qc, h_idx * d_idx)
  w_chunks = w_in.reshape(b * n_qc, qc, h_idx)
  seg_q_chunks = q_seg.reshape(b * n_qc, qc, 1)
  seg_q_hi_chunks = (
      None
      if q_seg_hi is None
      else q_seg_hi.reshape(b * n_qc, qc, 1)
  )
  pos_q_chunks = q_pos.reshape(b * n_qc, qc, 1)

  k_seg_blks = k_seg.reshape(b, n_kv, bkv)
  k_pos_blks = k_pos.reshape(b, n_kv, bkv)
  k_seg_min_all = jnp.min(k_seg_blks, axis=-1)  # [B, n_kv]
  k_seg_max_all = jnp.max(k_seg_blks, axis=-1)  # [B, n_kv]
  k_pos_min_all = jnp.min(k_pos_blks, axis=-1)  # [B, n_kv]

  # Detect canonical `k_pos == [0..S-1]` (standard causal & CP head-tail shards)
  # so tight per-row `q_pos + 1` bounds cut SparseCore Top-K work ~2x on CP.
  k_is_iota = (
      jnp.asarray(True)
      if k_positions is None
      else jnp.all(k_pos == jnp.arange(s, dtype=jnp.int32)[None, :])
  )
  total_chunks = b * n_qc

  def _row_lens_for_chunk(ci: jax.Array | int) -> jax.Array:
    bi = ci // n_qc
    q_seg_blks = seg_q_chunks[ci].reshape(n_q, bq)
    q_seg_min = jnp.min(q_seg_blks, axis=-1)
    q_seg_hi_blks = (
        q_seg_blks
        if seg_q_hi_chunks is None
        else seg_q_hi_chunks[ci].reshape(n_q, bq)
    )
    q_seg_max = jnp.max(q_seg_hi_blks, axis=-1)
    live_mat = (k_seg_max_all[bi][None, :] >= q_seg_min[:, None]) & (
        k_seg_min_all[bi][None, :] <= q_seg_max[:, None]
    )
    if causal:
      q_pos_max = jnp.max(pos_q_chunks[ci].reshape(n_q, bq), axis=-1)
      live_mat = live_mat & (k_pos_min_all[bi][None, :] <= q_pos_max[:, None])
    _, hi_kv = _first_last_live(live_mat)
    any_live = jnp.any(live_mat, axis=-1)
    tile_rl = jnp.where(
        any_live, (hi_kv + jnp.int32(1)) * jnp.int32(bkv), jnp.int32(0)
    )
    rl = jnp.repeat(tile_rl, bq)
    if causal:
      q_causal_rl = jnp.maximum(
          pos_q_chunks[ci, :, 0] + jnp.int32(1), jnp.int32(0)
      )
      rl = jnp.where(k_is_iota, jnp.minimum(q_causal_rl, rl), rl)
    return jnp.minimum(rl, jnp.int32(s))

  def _score_chunk(ci: jax.Array | int) -> jax.Array:
    bi = ci // n_qc
    k_sc_row = None if k_sc_in is None else k_sc_in[bi][None, :]
    seg_q_hi_c = None if seg_q_hi_chunks is None else seg_q_hi_chunks[ci]
    return indexer_score_chunk_pallas(
        q_chunks[ci],
        w_chunks[ci],
        seg_q_chunks[ci],
        pos_q_chunks[ci],
        k_in[bi],
        k_seg[bi][None, :],
        k_pos[bi][None, :],
        k_seg_min_all[bi],
        k_seg_max_all[bi],
        k_pos_min_all[bi],
        h_idx=h_idx,
        bq=bq,
        bkv=bkv,
        causal=causal,
        seg_q_hi_col=seg_q_hi_c,
        k_scale_row=k_sc_row,
        vmem_limit_bytes=eff_vmem,
        interpret=interpret,
    )

  if total_chunks == 1:
    sc0 = _score_chunk(0)
    idx0, lse0, top_sc0 = _topk_sort_and_lse(
        sc0,
        topk,
        row_lengths=_row_lens_for_chunk(0),
        use_sc_topk=sc_flag,
        return_scores=return_scores,
    )
    out_idx = idx0.reshape(b, t, topk)
    out_lse = lse0.reshape(b, t)
    if return_scores:
      return out_idx, out_lse, top_sc0.reshape(b, t, topk)
    return out_idx, out_lse

  # 1-step software-pipelined scan: overlaps TensorCore _score_chunk(i + 1)
  # concurrently with SparseCore Top-K(i) with O(1) score HBM (2 chunks).
  scores_0 = _score_chunk(jnp.int32(0))

  if sc_flag:
    # Keep ONLY pure SparseCore top-k + TC score inside the scan body (deferring
    # TC lse_q to one vectorized pass after scan) for maximum TC/SC overlap.
    def _pipe_step_sc(prev_scores, ci):
      raw_prev = _sc_topk_raw(
          prev_scores, topk, row_lengths=_row_lens_for_chunk(ci)
      )
      next_scores = _score_chunk(ci + jnp.int32(1))
      return next_scores, raw_prev

    last_scores, (idx_head, bits_head) = lax.scan(
        _pipe_step_sc,
        scores_0,
        jnp.arange(total_chunks - 1, dtype=jnp.int32),
    )
    idx_last, bits_last = _sc_topk_raw(
        last_scores,
        topk,
        row_lengths=_row_lens_for_chunk(jnp.int32(total_chunks - 1)),
    )
    raw_idx_all = jnp.concatenate([idx_head, idx_last[None]], axis=0).reshape(
        b, t, topk
    )
    raw_bits_all = jnp.concatenate(
        [bits_head, bits_last[None]], axis=0
    ).reshape(b, t, topk)
    raw_sc_all = lax.bitcast_convert_type(raw_bits_all, jnp.float32)
    all_idx, all_lse, all_sc = _finalize_topk_and_lse(
        raw_idx_all, raw_sc_all, s, return_scores=return_scores
    )
    if return_scores:
      return all_idx, all_lse, all_sc
    return all_idx, all_lse

  def _pipe_step(prev_scores, ci):
    out_prev = _topk_sort_and_lse(
        prev_scores,
        topk,
        row_lengths=_row_lens_for_chunk(ci),
        use_sc_topk=False,
        return_scores=return_scores,
    )
    next_scores = _score_chunk(ci + jnp.int32(1))
    return next_scores, out_prev

  last_scores, (idx_head, lse_head, sc_head) = lax.scan(
      _pipe_step,
      scores_0,
      jnp.arange(total_chunks - 1, dtype=jnp.int32),
  )
  idx_last, lse_last, sc_last = _topk_sort_and_lse(
      last_scores,
      topk,
      row_lengths=_row_lens_for_chunk(jnp.int32(total_chunks - 1)),
      use_sc_topk=False,
      return_scores=return_scores,
  )
  all_idx = jnp.concatenate([idx_head, idx_last[None]], axis=0).reshape(
      b, t, topk
  )
  all_lse = jnp.concatenate([lse_head, lse_last[None]], axis=0).reshape(b, t)
  if return_scores:
    all_sc = jnp.concatenate([sc_head, sc_last[None]], axis=0).reshape(
        b, t, topk
    )
    return all_idx, all_lse, all_sc
  return all_idx, all_lse


# -----------------------------------------------------------------------------
# Pure-TC VMEM Radix + Compaction Fallback (exact lowest-index tie-breaking,
# CPU interpret=True, non-SC devices, non-16-aligned K, or K > S).
# -----------------------------------------------------------------------------


def _indexer_topk_fwd_kernel(
    # VMEM inputs (per grid step (b, qi)).
    q_ref,          # [H * bq, D] bf16/f8/f32 (h-major: row = h * bq + q)
    w_ref,          # [H * bq, 1] f32
    seg_q_ref,      # [bq, 1] i32
    pos_q_ref,      # [bq, 1] i32
    # HBM refs (pl.ANY) streamed inside the KV loop.
    k_hbm_ref,      # [B, S, D]
    seg_k_hbm_ref,  # [B, S // bkv, 1, bkv] i32
    pos_k_hbm_ref,  # [B, S // bkv, 1, bkv] i32
    k_scale_hbm_ref,  # [B, S // bkv, 1, bkv] f32 (dummy if not has_k_scale)
    # SMEM refs.
    k_seg_min_ref,  # [B, S // bkv] i32
    k_seg_max_ref,  # [B, S // bkv] i32
    k_pos_min_ref,  # [B, S // bkv] i32
    # VMEM outputs.
    out_idx_ref,    # [bq, K_store] i32
    out_lse_ref,    # [bq, 1] f32
    out_score_ref,  # [bq, K_store] f32 (dummy [bq, 128] when not returning scores)
    # VMEM scratch.
    k_vmem_ref,     # [bkv, D] k.dtype
    seg_k_vmem_ref, # [1, bkv] i32
    pos_k_vmem_ref, # [1, bkv] i32
    k_scale_vmem_ref,  # [1, bkv] f32
    ord_vmem_ref,   # [max_tiles, bq, 128] i32
    idx_vmem_ref,   # [max_tiles, bq, 128] i32
    d_vmem_ref,     # [max_tiles, bq, 128] i32
    *,
    seg_q_hi_ref=None,  # optional [bq, 1] i32 (block-shared multi-doc upper seg)
    seq_len_k: int,
    h_idx: int,
    h_chunk: int,
    bq: int,
    bkv: int,
    topk: int,
    k_store: int,
    causal: bool,
    has_custom_pos: bool,
    has_k_scale: bool,
    has_seg_q_hi: bool = False,
    return_scores: bool,
) -> None:
  """Computes causal+doc scores in VMEM, exact radix top-k, and ascending compact."""
  b_i = pl.program_id(0)
  qi = pl.program_id(1)
  tiles_per_kv = bkv // LANES
  max_tiles = seq_len_k // LANES
  max_kv_blocks = seq_len_k // bkv
  k_store_tiles = k_store // LANES

  if causal and not has_custom_pos:
    q_end = jnp.minimum((qi + 1) * bq, seq_len_k)
    n_kv_blocks = (q_end + bkv - 1) // bkv
    n_active_tiles = (q_end + LANES - 1) // LANES
  else:
    n_kv_blocks = max_kv_blocks
    n_active_tiles = max_tiles

  q_blk = q_ref[...]          # [h_idx * bq, d]
  w_blk = w_ref[...]          # [h_idx * bq, 1]
  seg_q = seg_q_ref[...]      # [bq, 1]
  pos_q = pos_q_ref[...]      # [bq, 1]
  seg_q_hi = seg_q_hi_ref[...] if has_seg_q_hi else seg_q
  seg_q_min = jnp.min(seg_q)
  seg_q_max = jnp.max(seg_q_hi)
  pos_q_max = jnp.max(pos_q)

  lane_iota = lax.broadcasted_iota(jnp.int32, (bq, LANES), 1)
  empty_tile = jnp.full((bq, LANES), jnp.int32(EMPTY_ORD), dtype=jnp.int32)
  neg_one_tile = jnp.full((bq, LANES), jnp.int32(-1), dtype=jnp.int32)

  # -------------------------------------------------------------------------
  # Phase 1: Causal + segment-skipping score accumulation into ord_vmem.
  # -------------------------------------------------------------------------
  def _kv_block_body(kj, _):
    kv_start = kj * bkv
    kmin = k_seg_min_ref[b_i, kj]
    kmax = k_seg_max_ref[b_i, kj]
    has_overlap = (kmin <= seg_q_max) & (kmax >= seg_q_min)
    if causal:
      has_overlap = has_overlap & (pos_q_max >= k_pos_min_ref[b_i, kj])

    def _compute_kv():
      pltpu.sync_copy(
          k_hbm_ref.at[b_i, pl.ds(kv_start, bkv), :], k_vmem_ref
      )
      pltpu.sync_copy(seg_k_hbm_ref.at[b_i, kj, :, :], seg_k_vmem_ref)
      pltpu.sync_copy(pos_k_hbm_ref.at[b_i, kj, :, :], pos_k_vmem_ref)
      k_tile = k_vmem_ref[...]      # [bkv, d]
      seg_k = seg_k_vmem_ref[...]   # [1, bkv]
      pos_k = pos_k_vmem_ref[...]   # [1, bkv]

      score_tile = jnp.zeros((bq, bkv), dtype=jnp.float32)
      prec = lax.Precision.HIGHEST if q_blk.dtype == jnp.float32 else None
      for h0 in range(0, h_idx, h_chunk):
        q_c = q_blk[h0 * bq : (h0 + h_chunk) * bq, :]
        w_c = w_blk[h0 * bq : (h0 + h_chunk) * bq, :]
        logits_c = lax.dot_general(
            q_c,
            k_tile,
            (((1,), (1,)), ((), ())),
            precision=prec,
            preferred_element_type=jnp.float32,
        )  # [h_chunk * bq, bkv]
        weighted = jnp.maximum(logits_c, jnp.float32(0.0)) * w_c
        for dh in range(h_chunk):
          score_tile = score_tile + weighted[dh * bq : (dh + 1) * bq, :]

      if has_k_scale:
        pltpu.sync_copy(k_scale_hbm_ref.at[b_i, kj, :, :], k_scale_vmem_ref)
        score_tile = score_tile * k_scale_vmem_ref[...]

      if has_seg_q_hi:
        valid = (seg_k >= seg_q) & (seg_k <= seg_q_hi)
      else:
        valid = seg_q == seg_k
      if causal:
        valid = valid & (pos_q >= pos_k)
      if has_seg_q_hi:
        boost = valid & (seg_q_hi > seg_q) & (seg_k > seg_q)
        score_tile = jnp.where(
            boost, jnp.float32(jnp.finfo(jnp.float32).max), score_tile
        )
      ord_kv = _f32_to_ord_i32(score_tile, valid)
      for sub_t in range(tiles_per_kv):
        ord_vmem_ref[kj * tiles_per_kv + sub_t] = ord_kv[
            :, sub_t * LANES : (sub_t + 1) * LANES
        ]

    def _skip_kv():
      for sub_t in range(tiles_per_kv):
        ord_vmem_ref[kj * tiles_per_kv + sub_t] = empty_tile

    lax.cond(has_overlap, _compute_kv, _skip_kv)
    return None

  lax.fori_loop(0, n_kv_blocks, _kv_block_body, None)

  # -------------------------------------------------------------------------
  # Phase 2a: Exact valid count nnz and k_eff = min(topk, nnz) per query row.
  # -------------------------------------------------------------------------
  def _nnz_body(ti, acc):
    return acc + (ord_vmem_ref[ti] > jnp.int32(EMPTY_ORD)).astype(jnp.int32)

  nnz_v = lax.fori_loop(
      0, n_active_tiles, _nnz_body, jnp.zeros((bq, LANES), dtype=jnp.int32)
  )
  nnz = jnp.sum(nnz_v, axis=1, keepdims=True)  # [bq, 1]
  k_eff = jnp.minimum(jnp.int32(topk), nnz)    # [bq, 1]

  # -------------------------------------------------------------------------
  # Phase 2b: Exact signed-int32 MSB radix threshold search (17 passes total).
  # -------------------------------------------------------------------------
  def _sign_body(ti, acc):
    return acc + (ord_vmem_ref[ti] >= jnp.int32(0)).astype(jnp.int32)

  cnt_nonneg = jnp.sum(
      lax.fori_loop(
          0,
          n_active_tiles,
          _sign_body,
          jnp.zeros((bq, LANES), dtype=jnp.int32),
      ),
      axis=1,
      keepdims=True,
  )
  thresh = jnp.where(
      cnt_nonneg >= k_eff, jnp.int32(0), jnp.int32(EMPTY_ORD)
  )

  for bit_lo in range(29, 0, -2):
    c1 = lax.bitwise_or(thresh, jnp.int32(1 << bit_lo))
    c2 = lax.bitwise_or(thresh, jnp.int32(2 << bit_lo))
    c3 = lax.bitwise_or(thresh, jnp.int32(3 << bit_lo))

    def _cnt3_body(ti, carry, c1=c1, c2=c2, c3=c3):
      a1, a2, a3 = carry
      tile = ord_vmem_ref[ti]
      a1 = a1 + (tile >= c1).astype(jnp.int32)
      a2 = a2 + (tile >= c2).astype(jnp.int32)
      a3 = a3 + (tile >= c3).astype(jnp.int32)
      return (a1, a2, a3)

    z = jnp.zeros((bq, LANES), dtype=jnp.int32)
    a1, a2, a3 = lax.fori_loop(0, n_active_tiles, _cnt3_body, (z, z, z))
    n1 = jnp.sum(a1, axis=1, keepdims=True)
    n2 = jnp.sum(a2, axis=1, keepdims=True)
    n3 = jnp.sum(a3, axis=1, keepdims=True)
    thresh = jnp.where(
        n3 >= k_eff,
        c3,
        jnp.where(n2 >= k_eff, c2, jnp.where(n1 >= k_eff, c1, thresh)),
    )

  c0 = lax.bitwise_or(thresh, jnp.int32(1))

  def _cnt0_body(ti, acc, c0=c0):
    return acc + (ord_vmem_ref[ti] >= c0).astype(jnp.int32)

  n0 = jnp.sum(
      lax.fori_loop(
          0,
          n_active_tiles,
          _cnt0_body,
          jnp.zeros((bq, LANES), dtype=jnp.int32),
      ),
      axis=1,
      keepdims=True,
  )
  thresh = jnp.where(n0 >= k_eff, c0, thresh)

  # -------------------------------------------------------------------------
  # Phase 2c: Exact lowest-index tie-broken keep mask & shift distances.
  # -------------------------------------------------------------------------
  def _gt_body(ti, acc):
    tile = ord_vmem_ref[ti]
    return acc + ((tile > thresh) & (tile > jnp.int32(EMPTY_ORD))).astype(
        jnp.int32
    )

  cnt_gt = jnp.sum(
      lax.fori_loop(
          0, n_active_tiles, _gt_body, jnp.zeros((bq, LANES), dtype=jnp.int32)
      ),
      axis=1,
      keepdims=True,
  )
  rem_ties = k_eff - cnt_gt

  def _init_compact_body(ti, carry):
    eq_carry, hole_carry = carry
    tile = ord_vmem_ref[ti]
    valid_t = tile > jnp.int32(EMPTY_ORD)
    gt_t = (tile > thresh) & valid_t
    eq_t = (tile == thresh) & valid_t
    eq_pref = _intra_tile_cumsum(eq_t.astype(jnp.int32), lane_iota)
    keep_t = gt_t | (eq_t & ((eq_carry + eq_pref) <= rem_ties))
    eq_carry_next = eq_carry + eq_pref[:, LANES - 1 : LANES]

    hole_t = jnp.int32(1) - keep_t.astype(jnp.int32)
    hole_pref = _intra_tile_cumsum(hole_t, lane_iota)
    d_t = jnp.where(
        keep_t, hole_carry + hole_pref - hole_t, jnp.int32(-1)
    )
    hole_carry_next = hole_carry + hole_pref[:, LANES - 1 : LANES]

    ord_vmem_ref[ti] = jnp.where(keep_t, tile, jnp.int32(EMPTY_ORD))
    idx_vmem_ref[ti] = jnp.where(
        keep_t, ti * jnp.int32(LANES) + lane_iota, jnp.int32(-1)
    )
    d_vmem_ref[ti] = d_t
    return (eq_carry_next, hole_carry_next)

  z1 = jnp.zeros((bq, 1), dtype=jnp.int32)
  lax.fori_loop(0, n_active_tiles, _init_compact_body, (z1, z1))

  # -------------------------------------------------------------------------
  # Phase 2d: In-place lane-tiled butterfly compaction (order-preserving).
  # -------------------------------------------------------------------------
  for bit in range(7):
    shift = 1 << bit
    bit_mask = jnp.int32(shift)

    def _intra_stage_body(ti, _, shift=shift, bit_mask=bit_mask):
      ord_cur = ord_vmem_ref[ti]
      idx_cur = idx_vmem_ref[ti]
      d_cur = d_vmem_ref[ti]
      has_nxt = (ti + 1) < n_active_tiles
      ti_nxt = jnp.minimum(ti + 1, n_active_tiles - 1)
      ord_nxt = jnp.where(has_nxt, ord_vmem_ref[ti_nxt], empty_tile)
      idx_nxt = jnp.where(has_nxt, idx_vmem_ref[ti_nxt], neg_one_tile)
      d_nxt = jnp.where(has_nxt, d_vmem_ref[ti_nxt], neg_one_tile)

      ord_r = _shl_pair(ord_cur, ord_nxt, shift, lane_iota)
      idx_r = _shl_pair(idx_cur, idx_nxt, shift, lane_iota)
      d_r = _shl_pair(d_cur, d_nxt, shift, lane_iota)

      occ_cur = d_cur >= jnp.int32(0)
      mv_cur = occ_cur & (lax.bitwise_and(d_cur, bit_mask) != jnp.int32(0))
      stay = occ_cur & ~mv_cur

      inc = (d_r >= jnp.int32(0)) & (
          lax.bitwise_and(d_r, bit_mask) != jnp.int32(0)
      )
      ord_vmem_ref[ti] = jnp.where(
          inc, ord_r, jnp.where(stay, ord_cur, empty_tile)
      )
      idx_vmem_ref[ti] = jnp.where(
          inc, idx_r, jnp.where(stay, idx_cur, neg_one_tile)
      )
      d_vmem_ref[ti] = jnp.where(
          inc, d_r, jnp.where(stay, d_cur, neg_one_tile)
      )
      return None

    lax.fori_loop(0, n_active_tiles, _intra_stage_body, None)

  max_inter_stages = max(0, (max_tiles - 1).bit_length())
  for stage in range(max_inter_stages):
    ds = 1 << stage
    bit_mask = jnp.int32(ds * LANES)

    @pl.when(ds < n_active_tiles)
    def _(ds=ds, bit_mask=bit_mask):
      def _inter_stage_body(ti, _):
        ord_cur = ord_vmem_ref[ti]
        idx_cur = idx_vmem_ref[ti]
        d_cur = d_vmem_ref[ti]
        has_r = (ti + ds) < n_active_tiles
        ti_r = jnp.minimum(ti + ds, n_active_tiles - 1)
        ord_r = jnp.where(has_r, ord_vmem_ref[ti_r], empty_tile)
        idx_r = jnp.where(has_r, idx_vmem_ref[ti_r], neg_one_tile)
        d_r = jnp.where(has_r, d_vmem_ref[ti_r], neg_one_tile)

        occ_cur = d_cur >= jnp.int32(0)
        mv_cur = occ_cur & (lax.bitwise_and(d_cur, bit_mask) != jnp.int32(0))
        stay = occ_cur & ~mv_cur
        inc = (d_r >= jnp.int32(0)) & (
            lax.bitwise_and(d_r, bit_mask) != jnp.int32(0)
        )
        ord_vmem_ref[ti] = jnp.where(
            inc, ord_r, jnp.where(stay, ord_cur, empty_tile)
        )
        idx_vmem_ref[ti] = jnp.where(
            inc, idx_r, jnp.where(stay, idx_cur, neg_one_tile)
        )
        d_vmem_ref[ti] = jnp.where(
            inc, d_r, jnp.where(stay, d_cur, neg_one_tile)
        )
        return None

      lax.fori_loop(0, n_active_tiles, _inter_stage_body, None)

  # -------------------------------------------------------------------------
  # Phase 2e: Wrap cleanup (pos < k_eff), exact lse_q, and store outputs.
  # -------------------------------------------------------------------------
  row_max = jnp.full((bq, 1), jnp.float32(-jnp.inf), dtype=jnp.float32)

  def _max_body(ti, cur_max):
    in_active = ti < n_active_tiles
    ti_safe = jnp.minimum(ti, n_active_tiles - 1)
    ord_t = jnp.where(in_active, ord_vmem_ref[ti_safe], empty_tile)
    pos_valid = (ti * jnp.int32(LANES) + lane_iota) < k_eff
    ord_clean = jnp.where(pos_valid, ord_t, empty_tile)
    scores_t = _ord_i32_to_f32(ord_clean)
    return jnp.maximum(cur_max, jnp.max(scores_t, axis=1, keepdims=True))

  row_max = lax.fori_loop(0, k_store_tiles, _max_body, row_max)
  has_any = k_eff > jnp.int32(0)
  row_max_safe = jnp.where(has_any, row_max, jnp.float32(0.0))

  def _store_and_sum_body(ti, exp_acc):
    in_active = ti < n_active_tiles
    ti_safe = jnp.minimum(ti, n_active_tiles - 1)
    ord_t = jnp.where(in_active, ord_vmem_ref[ti_safe], empty_tile)
    idx_t = jnp.where(in_active, idx_vmem_ref[ti_safe], neg_one_tile)
    pos_valid = (ti * jnp.int32(LANES) + lane_iota) < k_eff
    ord_clean = jnp.where(pos_valid, ord_t, empty_tile)
    valid_clean = ord_clean > jnp.int32(EMPTY_ORD)
    idx_clean = jnp.where(valid_clean, idx_t, neg_one_tile)
    scores_t = _ord_i32_to_f32(ord_clean)

    out_idx_ref[:, pl.ds(ti * LANES, LANES)] = idx_clean
    if return_scores:
      out_score_ref[:, pl.ds(ti * LANES, LANES)] = scores_t

    exp_t = jnp.where(
        valid_clean,
        jnp.exp(jnp.where(valid_clean, scores_t - row_max_safe, 0.0)),
        0.0,
    )
    return exp_acc + exp_t

  exp_sum_v = lax.fori_loop(
      0,
      k_store_tiles,
      _store_and_sum_body,
      jnp.zeros((bq, LANES), dtype=jnp.float32),
  )
  exp_sum = jnp.sum(exp_sum_v, axis=1, keepdims=True)
  lse_q = jnp.where(
      has_any,
      row_max_safe + jnp.log(jnp.where(has_any, exp_sum, jnp.float32(1.0))),
      jnp.float32(-jnp.inf),
  )
  out_lse_ref[...] = lse_q


def _indexer_topk_fwd_tc_pallas(
    q_in: jax.Array,
    k_in: jax.Array,
    w_in: jax.Array,
    q_seg: jax.Array,
    k_seg: jax.Array,
    q_seg_hi: jax.Array | None,
    q_pos: jax.Array,
    k_pos: jax.Array,
    k_sc_in: jax.Array | None,
    has_custom_pos: bool,
    *,
    topk: int,
    causal: bool,
    block_q: int,
    block_kv: int,
    h_chunk: int,
    return_scores: bool,
    vmem_limit_bytes: int | None,
    interpret: bool,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
  """Pure-TC VMEM radix + compaction forward (exact lowest-index ties)."""
  b, t, h_idx, d_idx = q_in.shape
  s = k_in.shape[1]
  is_fp8 = q_in.dtype == jnp.float8_e4m3fn

  # Keep pure-TC VMEM scratch (3 * bq * S * 4B) bounded within TPU VMEM.
  max_tc_bq = max(8, ((24 * 1024 * 1024) // max(1, 12 * s)) // 8 * 8)
  bq = _select_valid_bq(min(block_q, max_tc_bq), t, h_idx=h_idx, is_fp8=is_fp8)
  bkv = min(block_kv, s)
  if bkv % LANES != 0 or s % bkv != 0:
    raise ValueError(
        f"block_kv ({bkv}) must be a multiple of 128 dividing S ({s})."
    )
  hc = _select_valid_h_chunk(h_chunk, h_idx, bq=bq, is_fp8=is_fp8)

  n_q_blocks = t // bq
  n_kv_blocks = s // bkv
  max_tiles = s // LANES
  k_store = _align_up(topk, LANES)
  has_k_scale = k_sc_in is not None

  q_hm = (
      q_in.reshape(b, n_q_blocks, bq, h_idx, d_idx)
      .transpose(0, 1, 3, 2, 4)
      .reshape(b, n_q_blocks, h_idx * bq, d_idx)
  )
  w_hm = (
      w_in.reshape(b, n_q_blocks, bq, h_idx)
      .transpose(0, 1, 3, 2)
      .reshape(b, n_q_blocks, h_idx * bq, 1)
  )
  seg_q_blk = q_seg.reshape(b, n_q_blocks, bq, 1)
  pos_q_blk = q_pos.reshape(b, n_q_blocks, bq, 1)
  seg_k_blk = k_seg.reshape(b, n_kv_blocks, 1, bkv)
  pos_k_blk = k_pos.reshape(b, n_kv_blocks, 1, bkv)
  k_seg_min = jnp.min(seg_k_blk, axis=-1).reshape(b, n_kv_blocks)
  k_seg_max = jnp.max(seg_k_blk, axis=-1).reshape(b, n_kv_blocks)
  k_pos_min = jnp.min(pos_k_blk, axis=-1).reshape(b, n_kv_blocks)
  if has_k_scale:
    assert k_sc_in is not None
    k_sc_blk = k_sc_in.reshape(b, n_kv_blocks, 1, bkv)
  else:
    k_sc_blk = jnp.ones((b, n_kv_blocks, 1, bkv), dtype=jnp.float32)

  has_seg_q_hi = q_seg_hi is not None
  score_out_width = k_store if return_scores else LANES
  in_specs: list[Any] = [
      pl.BlockSpec(
          (None, None, h_idx * bq, d_idx), lambda bi, qi, *_: (bi, qi, 0, 0)
      ),
      pl.BlockSpec(
          (None, None, h_idx * bq, 1), lambda bi, qi, *_: (bi, qi, 0, 0)
      ),
      pl.BlockSpec((None, None, bq, 1), lambda bi, qi, *_: (bi, qi, 0, 0)),
      pl.BlockSpec((None, None, bq, 1), lambda bi, qi, *_: (bi, qi, 0, 0)),
      pl.BlockSpec(memory_space=pl.ANY),
      pl.BlockSpec(memory_space=pl.ANY),
      pl.BlockSpec(memory_space=pl.ANY),
      pl.BlockSpec(memory_space=pl.ANY),
  ]
  extra_inputs: list[jax.Array] = []
  if has_seg_q_hi:
    assert q_seg_hi is not None
    in_specs.append(
        pl.BlockSpec((None, None, bq, 1), lambda bi, qi, *_: (bi, qi, 0, 0))
    )
    extra_inputs.append(q_seg_hi.reshape(b, n_q_blocks, bq, 1))
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=3,
      grid=(b, n_q_blocks),
      in_specs=in_specs,
      out_specs=[
          pl.BlockSpec(
              (None, None, bq, k_store), lambda bi, qi, *_: (bi, qi, 0, 0)
          ),
          pl.BlockSpec((None, None, bq, 1), lambda bi, qi, *_: (bi, qi, 0, 0)),
          pl.BlockSpec(
              (None, None, bq, score_out_width),
              lambda bi, qi, *_: (bi, qi, 0, 0),
          ),
      ],
      scratch_shapes=[
          pltpu.VMEM((bkv, d_idx), k_in.dtype),
          pltpu.VMEM((1, bkv), jnp.int32),
          pltpu.VMEM((1, bkv), jnp.int32),
          pltpu.VMEM((1, bkv), jnp.float32),
          pltpu.VMEM((max_tiles, bq, LANES), jnp.int32),
          pltpu.VMEM((max_tiles, bq, LANES), jnp.int32),
          pltpu.VMEM((max_tiles, bq, LANES), jnp.int32),
      ],
  )

  def _kern(*refs) -> None:
    (
        k_seg_min_ref,
        k_seg_max_ref,
        k_pos_min_ref,
        q_ref,
        w_ref,
        seg_q_ref,
        pos_q_ref,
        k_hbm_ref,
        seg_k_hbm_ref,
        pos_k_hbm_ref,
        k_scale_hbm_ref,
        *rest_refs,
    ) = refs
    if has_seg_q_hi:
      seg_q_hi_ref, *tail_refs = rest_refs
    else:
      seg_q_hi_ref = None
      tail_refs = rest_refs
    (
        out_idx_ref,
        out_lse_ref,
        out_score_ref,
        k_vmem_ref,
        seg_k_vmem_ref,
        pos_k_vmem_ref,
        k_scale_vmem_ref,
        ord_vmem_ref,
        idx_vmem_ref,
        d_vmem_ref,
    ) = tail_refs
    _indexer_topk_fwd_kernel(
        q_ref,
        w_ref,
        seg_q_ref,
        pos_q_ref,
        k_hbm_ref,
        seg_k_hbm_ref,
        pos_k_hbm_ref,
        k_scale_hbm_ref,
        k_seg_min_ref,
        k_seg_max_ref,
        k_pos_min_ref,
        out_idx_ref,
        out_lse_ref,
        out_score_ref,
        k_vmem_ref,
        seg_k_vmem_ref,
        pos_k_vmem_ref,
        k_scale_vmem_ref,
        ord_vmem_ref,
        idx_vmem_ref,
        d_vmem_ref,
        seg_q_hi_ref=seg_q_hi_ref,
        seq_len_k=s,
        h_idx=h_idx,
        h_chunk=hc,
        bq=bq,
        bkv=bkv,
        topk=topk,
        k_store=k_store,
        causal=causal,
        has_custom_pos=has_custom_pos,
        has_k_scale=has_k_scale,
        has_seg_q_hi=has_seg_q_hi,
        return_scores=return_scores,
    )

  if vmem_limit_bytes is None:
    try:
      vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)
    except (AttributeError, RuntimeError, ValueError):
      vmem_limit_bytes = 56 * 2**20

  out_idx, out_lse, out_score = pl.pallas_call(
      _kern,
      grid_spec=grid_spec,
      out_shape=[
          jax.ShapeDtypeStruct((b, n_q_blocks, bq, k_store), jnp.int32),
          jax.ShapeDtypeStruct((b, n_q_blocks, bq, 1), jnp.float32),
          jax.ShapeDtypeStruct(
              (b, n_q_blocks, bq, score_out_width), jnp.float32
          ),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
          vmem_limit_bytes=vmem_limit_bytes,
      ),
      interpret=interpret,
      name="lightning_indexer_topk_fwd",
  )(
      k_seg_min,
      k_seg_max,
      k_pos_min,
      q_hm,
      w_hm,
      seg_q_blk,
      pos_q_blk,
      k_in,
      seg_k_blk,
      pos_k_blk,
      k_sc_blk,
      *extra_inputs,
  )

  topk_indices = out_idx.reshape(b, t, k_store)[:, :, :topk]
  lse_q = out_lse.reshape(b, t)
  if return_scores:
    topk_scores = out_score.reshape(b, t, k_store)[:, :, :topk]
    return topk_indices, lse_q, topk_scores
  return topk_indices, lse_q


def indexer_topk_fwd_pallas(
    q: jax.Array,
    k: jax.Array,
    w: jax.Array,
    segment_ids: jax.Array,
    *,
    topk: int,
    k_segment_ids: jax.Array | None = None,
    q_segment_ids_hi: jax.Array | None = None,
    q_positions: jax.Array | None = None,
    k_positions: jax.Array | None = None,
    k_scale: jax.Array | None = None,
    use_fp8: bool = False,
    causal: bool = True,
    q_chunk_size: int | None = None,
    block_q: int = 256,
    block_kv: int | None = None,
    h_chunk: int = 8,
    return_scores: bool = False,
    use_sparse_core: bool | None = None,
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
  """Fused Pallas TPU Lightning Indexer forward returning sorted top-k + lse_q.

  Auto-dispatches to the software-pipelined TensorCore causal score +
  32-subcore SparseCore radix Top-K hybrid on TPU7x when eligible, and falls
  back to the exact pure-TC VMEM radix kernel on CPU ``interpret=True``,
  non-SC hardware, non-16-aligned ``K``, or ``K > S``.
  """
  s = k.shape[1]
  if _can_use_sc_topk(
      s, topk, interpret=interpret, use_sparse_core=use_sparse_core
  ):
    return indexer_topk_fwd_chunked_pallas(
        q,
        k,
        w,
        segment_ids,
        topk=topk,
        k_segment_ids=k_segment_ids,
        q_segment_ids_hi=q_segment_ids_hi,
        q_positions=q_positions,
        k_positions=k_positions,
        k_scale=k_scale,
        use_fp8=use_fp8,
        causal=causal,
        q_chunk_size=q_chunk_size,
        block_q=block_q,
        block_kv=block_kv,
        h_chunk=h_chunk,
        return_scores=return_scores,
        use_sc_topk=True,
        vmem_limit_bytes=vmem_limit_bytes,
        interpret=interpret,
    )

  (
      q_in,
      k_in,
      w_in,
      q_seg,
      k_seg,
      q_seg_hi,
      q_pos,
      k_pos,
      k_sc_in,
      has_custom_pos,
  ) = _validate_and_normalize_fwd_inputs(
      q,
      k,
      w,
      segment_ids,
      topk=topk,
      k_segment_ids=k_segment_ids,
      q_segment_ids_hi=q_segment_ids_hi,
      q_positions=q_positions,
      k_positions=k_positions,
      k_scale=k_scale,
      use_fp8=use_fp8,
  )
  return _indexer_topk_fwd_tc_pallas(
      q_in,
      k_in,
      w_in,
      q_seg,
      k_seg,
      q_seg_hi,
      q_pos,
      k_pos,
      k_sc_in,
      has_custom_pos,
      topk=topk,
      causal=causal,
      block_q=block_q,
      block_kv=512 if block_kv is None else block_kv,
      h_chunk=h_chunk,
      return_scores=return_scores,
      vmem_limit_bytes=vmem_limit_bytes,
      interpret=interpret,
  )


def indexer_block_shared_topk_fwd_pallas(
    q: jax.Array,             # [B, T, H_idx, D_idx]
    k: jax.Array,             # [B, S, D_idx]
    w: jax.Array,             # [B, T, H_idx]
    segment_ids: jax.Array,   # [B, T] int32
    *,
    topk: int,
    block_size: int,
    k_segment_ids: jax.Array | None = None,
    q_positions: jax.Array | None = None,
    k_positions: jax.Array | None = None,
    use_fp8: bool = False,
    causal: bool = True,
    q_chunk_size: int | None = None,
    block_q: int = 256,
    block_kv: int | None = None,
    use_sc_topk: bool | None = None,
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> jax.Array:
  """Pooled-query Block-Shared Lightning Indexer returning ``[B, T//block_size, K]``.

  Pools ``(q, w)`` across every contiguous ``block_size`` query group before
  computing relevance scores and SparseCore Top-K (cutting TC score ops and SC
  Top-K rows by ``block_size``x). On multi-document boundary blocks
  (``qs_hi > qs_lo``), keys from newer documents in the block are
  force-prioritized during top-k selection so every token in the newer document
  retains its causal self-key; per-query causal/doc masking inside downstream
  attention prevents any cross-document leakage.
  """
  if block_size < 2 or block_size > 32 or (block_size & (block_size - 1)) != 0:
    raise ValueError(
        f"block_size must be a power of 2 in [2, 32], got {block_size}."
    )
  if q.ndim != 4:
    raise ValueError(f"Expected 4D q [B, T, H, D], got {q.shape}.")
  b, t, h_idx, d_idx = q.shape
  s = k.shape[1]
  if t % block_size != 0:
    raise ValueError(
        f"Query length T ({t}) must be divisible by block_size ({block_size})."
    )
  nb = t // block_size
  q_pos = (
      jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32)[None, :], (b, t))
      if q_positions is None
      else q_positions.astype(jnp.int32)
  )
  k_pos = (
      jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
      if k_positions is None
      else k_positions.astype(jnp.int32)
  )
  q_seg = segment_ids.astype(jnp.int32)
  k_seg = q_seg if k_segment_ids is None else k_segment_ids.astype(jnp.int32)

  q_pool = jnp.mean(
      q.reshape(b, nb, block_size, h_idx, d_idx).astype(jnp.float32), axis=2
  ).astype(q.dtype)
  w_pool = jnp.mean(
      w.reshape(b, nb, block_size, h_idx).astype(jnp.float32), axis=2
  )
  qp_max = jnp.max(q_pos.reshape(b, nb, block_size), axis=2)
  qs_blk = q_seg.reshape(b, nb, block_size)
  qs_lo = jnp.min(qs_blk, axis=2)
  qs_hi = jnp.max(qs_blk, axis=2)

  # Pad pooled rows up to a valid Mosaic sublane multiple (8 for bf16/f32, 32
  # for fp8) on tiny unit-test shapes where T // block_size < min_sublanes.
  min_sublanes = 32 if use_fp8 else 8
  pad_nb = ((nb + min_sublanes - 1) // min_sublanes) * min_sublanes
  if pad_nb > nb:
    p = pad_nb - nb
    q_pool = jnp.pad(q_pool, ((0, 0), (0, p), (0, 0), (0, 0)))
    w_pool = jnp.pad(w_pool, ((0, 0), (0, p), (0, 0)))
    qp_max = jnp.pad(qp_max, ((0, 0), (0, p)), constant_values=jnp.int32(-1))
    qs_lo = jnp.pad(qs_lo, ((0, 0), (0, p)), constant_values=jnp.int32(-2))
    qs_hi = jnp.pad(qs_hi, ((0, 0), (0, p)), constant_values=jnp.int32(-2))

  eff_sc = (
      _can_use_sc_topk(s, topk, interpret=interpret, use_sparse_core=True)
      if use_sc_topk is None
      else use_sc_topk
  )
  topk_block, _ = indexer_topk_fwd_chunked_pallas(
      q_pool,
      k,
      w_pool,
      qs_lo,
      topk=topk,
      k_segment_ids=k_seg,
      q_segment_ids_hi=qs_hi,
      q_positions=qp_max,
      k_positions=k_pos,
      use_fp8=use_fp8,
      causal=causal,
      q_chunk_size=q_chunk_size,
      block_q=min(block_q, pad_nb),
      block_kv=block_kv,
      return_scores=False,
      use_sc_topk=eff_sc,
      vmem_limit_bytes=vmem_limit_bytes,
      interpret=interpret,
  )
  return topk_block[:, :nb, :]


# -----------------------------------------------------------------------------
# PyTorch jax_op registration & detached forward wrapper.
# -----------------------------------------------------------------------------


def _jax_indexer_topk_detached(
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    segment_ids: jax.Array,
    topk: int,
    block_q: int,
    block_kv: int,
    h_chunk: int,
) -> tuple[jax.Array, jax.Array]:
  return indexer_topk_fwd_pallas(
      q_idx,
      k_idx,
      w_idx,
      segment_ids,
      topk=topk,
      block_q=block_q,
      block_kv=block_kv,
      h_chunk=h_chunk,
      return_scores=False,
  )


def _jax_indexer_topk_cp_detached(
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    q_segment_ids: jax.Array,
    k_segment_ids: jax.Array,
    q_positions: jax.Array,
    k_positions: jax.Array,
    topk: int,
    block_q: int,
    block_kv: int,
    h_chunk: int,
    use_fp8: bool,
) -> tuple[jax.Array, jax.Array]:
  return indexer_topk_fwd_pallas(
      q_idx,
      k_idx,
      w_idx,
      q_segment_ids,
      topk=topk,
      k_segment_ids=k_segment_ids,
      q_positions=q_positions,
      k_positions=k_positions,
      use_fp8=use_fp8,
      block_q=block_q,
      block_kv=block_kv,
      h_chunk=h_chunk,
      return_scores=False,
  )


def _jax_indexer_block_shared_topk(
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    q_segment_ids: jax.Array,
    k_segment_ids: jax.Array,
    q_positions: jax.Array,
    k_positions: jax.Array,
    topk: int,
    block_size: int,
    block_q: int,
    block_kv: int,
    use_fp8: bool,
) -> jax.Array:
  return indexer_block_shared_topk_fwd_pallas(
      q_idx,
      k_idx,
      w_idx,
      q_segment_ids,
      topk=topk,
      block_size=block_size,
      k_segment_ids=k_segment_ids,
      q_positions=q_positions,
      k_positions=k_positions,
      use_fp8=use_fp8,
      block_q=block_q,
      block_kv=block_kv,
  )


indexer_topk_detached_op: torch._library.custom_ops.CustomOpDef = pallas.jax_op(
    "pallas::lightning_indexer_topk_detached", _jax_indexer_topk_detached
)
indexer_topk_cp_detached_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::lightning_indexer_topk_cp_detached",
        _jax_indexer_topk_cp_detached,
    )
)
indexer_block_shared_topk_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::lightning_indexer_block_shared_topk",
        _jax_indexer_block_shared_topk,
    )
)


def tpu_indexer_topk_detached(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor,
    segment_ids: torch.Tensor,
    *,
    topk: int,
    k_segment_ids: torch.Tensor | None = None,
    q_positions: torch.Tensor | None = None,
    k_positions: torch.Tensor | None = None,
    use_fp8: bool = False,
    block_q: int = 256,
    block_kv: int | None = None,
    h_chunk: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Detached streaming Lightning Indexer forward returning ``(topk_indices, lse_q)``."""
  t_len = q_idx.shape[1]
  s_len = k_idx.shape[1]
  bq = min(block_q, t_len)
  bkv = (
      (1024 if s_len >= 8192 and s_len % 1024 == 0 else min(512, s_len))
      if block_kv is None
      else min(block_kv, s_len)
  )
  needs_cp_op = (
      t_len != s_len
      or k_segment_ids is not None
      or q_positions is not None
      or k_positions is not None
      or use_fp8
  )
  with torch.no_grad(), spmd.no_typecheck():
    if not needs_cp_op:
      return indexer_topk_detached_op(
          q_idx.detach().contiguous(),
          k_idx.detach().contiguous(),
          w_idx.detach().float().contiguous(),
          segment_ids.detach().to(torch.int32).contiguous(),
          int(topk),
          int(bq),
          int(bkv),
          int(h_chunk),
      )
    k_seg = segment_ids if k_segment_ids is None else k_segment_ids
    b = q_idx.shape[0]
    q_pos = (
        torch.arange(t_len, device=q_idx.device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(b, t_len)
        if q_positions is None
        else q_positions
    )
    k_pos = (
        torch.arange(s_len, device=k_idx.device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(b, s_len)
        if k_positions is None
        else k_positions
    )
    return indexer_topk_cp_detached_op(
        q_idx.detach().contiguous(),
        k_idx.detach().contiguous(),
        w_idx.detach().float().contiguous(),
        segment_ids.detach().to(torch.int32).contiguous(),
        k_seg.detach().to(torch.int32).contiguous(),
        q_pos.detach().to(torch.int32).contiguous(),
        k_pos.detach().to(torch.int32).contiguous(),
        int(topk),
        int(bq),
        int(bkv),
        int(h_chunk),
        bool(use_fp8),
    )


def tpu_indexer_block_shared_topk_detached(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor,
    segment_ids: torch.Tensor,
    *,
    topk: int,
    block_size: int,
    k_segment_ids: torch.Tensor | None = None,
    q_positions: torch.Tensor | None = None,
    k_positions: torch.Tensor | None = None,
    use_fp8: bool = False,
    block_q: int = 256,
    block_kv: int | None = None,
) -> torch.Tensor:
  """Detached pooled-query Block-Shared Indexer returning ``topk_block``."""
  b, t_len = q_idx.shape[0], q_idx.shape[1]
  s_len = k_idx.shape[1]
  nb = t_len // block_size
  bq = min(block_q, max(8, nb))
  eff_bkv = (
      (1024 if s_len >= 8192 and s_len % 1024 == 0 else min(512, s_len))
      if block_kv is None
      else min(block_kv, s_len)
  )
  k_seg = segment_ids if k_segment_ids is None else k_segment_ids
  q_pos = (
      torch.arange(t_len, device=q_idx.device, dtype=torch.int32)
      .unsqueeze(0)
      .expand(b, t_len)
      if q_positions is None
      else q_positions
  )
  k_pos = (
      torch.arange(s_len, device=k_idx.device, dtype=torch.int32)
      .unsqueeze(0)
      .expand(b, s_len)
      if k_positions is None
      else k_positions
  )
  with torch.no_grad(), spmd.no_typecheck():
    return indexer_block_shared_topk_op(
        q_idx.detach().contiguous(),
        k_idx.detach().contiguous(),
        w_idx.detach().float().contiguous(),
        segment_ids.detach().to(torch.int32).contiguous(),
        k_seg.detach().to(torch.int32).contiguous(),
        q_pos.detach().to(torch.int32).contiguous(),
        k_pos.detach().to(torch.int32).contiguous(),
        int(topk),
        int(block_size),
        int(bq),
        int(eff_bkv),
        bool(use_fp8),
    )


__all__ = [
    "indexer_block_shared_topk_fwd_pallas",
    "indexer_block_shared_topk_op",
    "indexer_score_chunk_pallas",
    "indexer_topk_cp_detached_op",
    "indexer_topk_detached_op",
    "indexer_topk_fwd_chunked_pallas",
    "indexer_topk_fwd_pallas",
    "tpu_indexer_block_shared_topk_detached",
    "tpu_indexer_topk_detached",
]

