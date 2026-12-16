"""Pure-TensorCore fused Lightning Indexer Pallas kernel emitting ``mla_splash`` ``mask_bits`` and ``lse_q``.

Replaces the XLA ``index_scores`` -> ``topk_mask`` -> ``pack_mask_bits`` -> ``lse_q``
chain for short-to-medium sequences (``S <= 16384``, ``S % 128 == 0``) without
materializing ``[B, S, S, 64]`` logits or ``[B, S, S]`` scores in HBM:

1. Streams causal, same-document KV blocks via double-buffered async DMA while
   skipping upper-triangular and cross-document blocks completely.
2. Uses transposed ``w_t [B, H, 1, S]`` with ``k_tile @ q_h.T`` so each head
   multiplies directly by ``w_t_ref[h]`` with zero masking/reduction and only a
   single transpose per KV block.
3. Finds the exact fp32 k-th largest score per query in VMEM via a 2-bit MSB
   radix search on order-preserving signed-int32 keys (skipping the search
   entirely whenever ``q_end <= topk`` or ``max(nnz) <= topk`` on short packed
   documents), with exact lowest-index tie-breaking.
4. Packs the keep mask directly into ``mla_splash``'s 1:1 lane-aligned
   ``mask_bits`` layout (``[B, S, 128 * ceil(S / 4096)]`` int32) and computes
   exact fp32 ``lse_q [B, S]`` in the same VMEM pass.
"""

from __future__ import annotations

import functools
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

from torchtitan.experiments.tpu.kernels import mla_splash

LANES = 128
# Signed int32 sentinel strictly smaller than ord(-inf) == -0x7F800001.
EMPTY_ORD = -0x80000000  # int32(-2147483648)
_SIGN_FLIP_MASK = 0x7FFFFFFF
_LOG2E = 1.4426950408889634
MAX_SUPPORTED_SEQ_LEN = 16384


def _f32_to_ord_i32(score: jax.Array, valid: jax.Array) -> jax.Array:
  """Order-preserving bijection f32 -> signed int32, invalid -> ``EMPTY_ORD``."""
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
  """Inclusive prefix sum along the 128-lane minor axis using 7 rolls."""
  acc = x
  for shift in (1, 2, 4, 8, 16, 32, 64):
    rolled = pltpu.roll(acc, shift, 1)
    acc = acc + jnp.where(lane_iota >= shift, rolled, jnp.int32(0))
  return acc


def _select_bkv(seq_len: int, requested_bkv: int | None) -> int:
  if requested_bkv is not None:
    if requested_bkv % LANES != 0 or seq_len % requested_bkv != 0:
      raise ValueError(
          f"block_kv ({requested_bkv}) must be a multiple of 128 dividing S ({seq_len})."
      )
    return requested_bkv
  for cand in (512, 256, 128):
    if cand <= seq_len and seq_len % cand == 0:
      return cand
  raise ValueError(f"S ({seq_len}) must be a positive multiple of 128.")


def _select_bq(
    seq_len: int,
    *,
    h_idx: int,
    d_idx: int,
    bkv: int,
    q_itemsize: int,
    vmem_limit_bytes: int,
    requested_bq: int | None,
) -> int:
  max_tiles = seq_len // LANES
  n_groups = (seq_len + 4096 - 1) // 4096
  candidates = (requested_bq,) if requested_bq is not None else (256, 128)
  for cand in candidates:
    if cand % LANES != 0 or cand <= 0 or seq_len % cand != 0:
      continue
    vmem_est = (
        max_tiles * cand * LANES * 4
        + 2 * cand * h_idx * d_idx * q_itemsize
        + 2 * h_idx * 8 * cand * 4
        + 2 * bkv * d_idx * q_itemsize
        + 2 * cand * LANES * n_groups * 4
        + 3 * cand * bkv * 4
    )
    if vmem_est <= vmem_limit_bytes:
      return cand
  raise ValueError(
      f"No valid block_q (multiple of 128 dividing S={seq_len}) fits within "
      f"vmem_limit_bytes={vmem_limit_bytes} for H={h_idx}, D={d_idx}, bkv={bkv}."
  )


def _indexer_mask_bits_kernel(
    # SMEM scalar-prefetched per-KV-block segment bounds.
    k_seg_min_ref,    # [B, max_kv_blocks] i32
    k_seg_max_ref,    # [B, max_kv_blocks] i32
    # VMEM inputs per (b, qi).
    q_ref,            # [bq, H * D]
    w_t_ref,          # [H, 1, bq] f32
    seg_q_ref,        # [bq, 1] i32
    # HBM refs streamed with double-buffered async DMA.
    k_hbm_ref,        # [B, S, D]
    seg_k_hbm_ref,    # [B, max_kv_blocks, 1, bkv] i32
    # VMEM outputs.
    out_mask_ref,     # [bq, 128 * G] i32
    out_lse_ref,      # [bq, 1] f32
    # VMEM scratch & DMA semaphores.
    k_vmem_ref,       # [2, bkv, D]
    seg_k_vmem_ref,   # [2, 1, bkv] i32
    ord_vmem_ref,     # [max_tiles, bq, 128] i32
    dma_sems,         # [2, 2] DMA semaphores
    *,
    seq_len: int,
    h_idx: int,
    d_idx: int,
    bq: int,
    bkv: int,
    topk: int,
) -> None:
  """Computes causal+doc scores, exact fp32 radix top-k, packed mask_bits, and lse_q."""
  b_i = pl.program_id(0)
  qi = pl.program_id(1)
  tiles_per_kv = bkv // LANES
  n_groups = (seq_len + 4096 - 1) // 4096

  q_start = qi * bq
  q_end = jnp.minimum(q_start + bq, seq_len)
  n_kv_blocks = (q_end + bkv - 1) // bkv
  n_active_tiles = (q_end + LANES - 1) // LANES

  seg_q = seg_q_ref[...]
  seg_q_min = jnp.min(seg_q)
  seg_q_max = jnp.max(seg_q)
  pos_q = q_start + lax.broadcasted_iota(jnp.int32, (bq, 1), 0)
  lane_iota = lax.broadcasted_iota(jnp.int32, (bq, LANES), 1)
  empty_val = jnp.int32(EMPTY_ORD)
  empty_tile = jnp.full((bq, LANES), empty_val, dtype=jnp.int32)
  prec = lax.Precision.HIGHEST if k_vmem_ref.dtype == jnp.float32 else None

  def _is_live(kj):
    return (k_seg_min_ref[b_i, kj] <= seg_q_max) & (
        k_seg_max_ref[b_i, kj] >= seg_q_min
    )

  def _start_dma(kj, slot):
    kv_start = kj * bkv
    c_k = pltpu.make_async_copy(
        k_hbm_ref.at[b_i, pl.ds(kv_start, bkv), :],
        k_vmem_ref.at[slot],
        dma_sems.at[slot, 0],
    )
    c_s = pltpu.make_async_copy(
        seg_k_hbm_ref.at[b_i, kj, :, :],
        seg_k_vmem_ref.at[slot],
        dma_sems.at[slot, 1],
    )
    c_k.start()
    c_s.start()

  def _wait_dma(kj, slot):
    kv_start = kj * bkv
    c_k = pltpu.make_async_copy(
        k_hbm_ref.at[b_i, pl.ds(kv_start, bkv), :],
        k_vmem_ref.at[slot],
        dma_sems.at[slot, 0],
    )
    c_s = pltpu.make_async_copy(
        seg_k_hbm_ref.at[b_i, kj, :, :],
        seg_k_vmem_ref.at[slot],
        dma_sems.at[slot, 1],
    )
    c_k.wait()
    c_s.wait()

  live0 = _is_live(jnp.int32(0))

  @pl.when(live0)
  def _pre0():
    _start_dma(jnp.int32(0), jnp.int32(0))

  def _kv_body(kj, _):
    slot = kj & jnp.int32(1)
    nxt = kj + jnp.int32(1)
    nxt_slot = nxt & jnp.int32(1)
    has_nxt = nxt < n_kv_blocks
    nxt_live = has_nxt & _is_live(jnp.minimum(nxt, n_kv_blocks - jnp.int32(1)))

    @pl.when(nxt_live)
    def _pre_nxt():
      _start_dma(nxt, nxt_slot)

    cur_live = _is_live(kj)

    def _compute():
      _wait_dma(kj, slot)
      k_tile = k_vmem_ref[slot]     # [bkv, D]
      seg_k = seg_k_vmem_ref[slot]  # [1, bkv]
      kv_start = kj * bkv
      pos_k = kv_start + lax.broadcasted_iota(jnp.int32, (1, bkv), 1)

      # Compute score_t [bkv, bq] so w_t_ref[h] ([1, bq]) multiplies directly.
      acc0 = jnp.zeros((bkv, bq), dtype=jnp.float32)
      acc1 = jnp.zeros((bkv, bq), dtype=jnp.float32)
      for h in range(h_idx):
        q_h = q_ref[:, h * d_idx : (h + 1) * d_idx]  # [bq, D]
        logits_h = lax.dot_general(
            k_tile,
            q_h,
            (((1,), (1,)), ((), ())),
            precision=prec,
            preferred_element_type=jnp.float32,
        )  # [bkv, bq]
        term = w_t_ref[h] * jnp.maximum(logits_h, jnp.float32(0.0))
        if (h & 1) == 0:
          acc0 = acc0 + term
        else:
          acc1 = acc1 + term
      score_tile = (acc0 + acc1).T  # [bq, bkv]
      valid = (seg_q == seg_k) & (pos_q >= pos_k)
      ord_kv = _f32_to_ord_i32(score_tile, valid)
      for sub_t in range(tiles_per_kv):
        ord_vmem_ref[kj * tiles_per_kv + sub_t] = ord_kv[
            :, sub_t * LANES : (sub_t + 1) * LANES
        ]

    def _skip():
      for sub_t in range(tiles_per_kv):
        ord_vmem_ref[kj * tiles_per_kv + sub_t] = empty_tile

    lax.cond(cur_live, _compute, _skip)
    return None

  lax.fori_loop(0, n_kv_blocks, _kv_body, None)

  def _pack_all_valid():
    m_acc = jnp.full((bq, 1), jnp.float32(-jnp.inf), dtype=jnp.float32)
    l_acc = jnp.zeros((bq, 1), dtype=jnp.float32)
    for g in range(n_groups):
      word_g = jnp.zeros((bq, LANES), dtype=jnp.uint32)
      base_ti = g * 32

      def _p_body(p, carry, base_ti=base_ti):
        wg, ma, la = carry
        ti = base_ti + p

        def _active():
          tile = ord_vmem_ref[ti]
          keep = tile > empty_val
          wg_n = lax.bitwise_or(
              wg,
              jnp.where(
                  keep,
                  lax.shift_left(jnp.uint32(1), p.astype(jnp.uint32)),
                  jnp.uint32(0),
              ),
          )
          sc = _ord_i32_to_f32(tile)
          sc_k = jnp.where(keep, sc, jnp.float32(-jnp.inf))
          t_max = jnp.max(sc_k, axis=1, keepdims=True)
          m_new = jnp.maximum(ma, t_max)
          m_safe = jnp.where(jnp.isfinite(m_new), m_new, jnp.float32(0.0))
          scale_old = jnp.where(
              jnp.isfinite(ma),
              jnp.exp2((ma - m_safe) * jnp.float32(_LOG2E)),
              jnp.float32(0.0),
          )
          exp_t = jnp.where(
              keep,
              jnp.exp2((sc_k - m_safe) * jnp.float32(_LOG2E)),
              jnp.float32(0.0),
          )
          l_new = la * scale_old + jnp.sum(exp_t, axis=1, keepdims=True)
          return (wg_n, m_new, l_new)

        return lax.cond(ti < n_active_tiles, _active, lambda: (wg, ma, la))

      word_g, m_acc, l_acc = lax.fori_loop(
          0, 32, _p_body, (word_g, m_acc, l_acc)
      )
      out_mask_ref[:, g * LANES : (g + 1) * LANES] = lax.bitcast_convert_type(
          word_g, jnp.int32
      )
    out_lse_ref[...] = jnp.where(
        jnp.isfinite(m_acc),
        m_acc + jnp.log(jnp.maximum(l_acc, jnp.float32(1e-38))),
        jnp.float32(-jnp.inf),
    )

  def _search_and_pack():
    nnz = jnp.sum(
        lax.fori_loop(
            0,
            n_active_tiles,
            lambda ti, acc: acc + (ord_vmem_ref[ti] > empty_val).astype(jnp.int32),
            jnp.zeros((bq, LANES), dtype=jnp.int32),
        ),
        axis=1,
        keepdims=True,
    )

    def _do_radix():
      k_eff = jnp.minimum(jnp.int32(topk), nnz)
      cnt_nn = jnp.sum(
          lax.fori_loop(
              0,
              n_active_tiles,
              lambda ti, acc: acc + (ord_vmem_ref[ti] >= jnp.int32(0)).astype(jnp.int32),
              jnp.zeros((bq, LANES), dtype=jnp.int32),
          ),
          axis=1,
          keepdims=True,
      )
      thresh = jnp.where(cnt_nn >= k_eff, jnp.int32(0), empty_val)
      for bit_lo in range(29, 0, -2):
        c1 = lax.bitwise_or(thresh, jnp.int32(1 << bit_lo))
        c2 = lax.bitwise_or(thresh, jnp.int32(2 << bit_lo))
        c3 = lax.bitwise_or(thresh, jnp.int32(3 << bit_lo))

        def _c3(ti, carry, c1=c1, c2=c2, c3=c3):
          a1, a2, a3 = carry
          t = ord_vmem_ref[ti]
          return (
              a1 + (t >= c1).astype(jnp.int32),
              a2 + (t >= c2).astype(jnp.int32),
              a3 + (t >= c3).astype(jnp.int32),
          )

        z = jnp.zeros((bq, LANES), dtype=jnp.int32)
        a1, a2, a3 = lax.fori_loop(0, n_active_tiles, _c3, (z, z, z))
        n1 = jnp.sum(a1, axis=1, keepdims=True)
        n2 = jnp.sum(a2, axis=1, keepdims=True)
        n3 = jnp.sum(a3, axis=1, keepdims=True)
        thresh = jnp.where(
            n3 >= k_eff,
            c3,
            jnp.where(n2 >= k_eff, c2, jnp.where(n1 >= k_eff, c1, thresh)),
        )
      c0 = lax.bitwise_or(thresh, jnp.int32(1))
      n0 = jnp.sum(
          lax.fori_loop(
              0,
              n_active_tiles,
              lambda ti, acc, c0=c0: acc + (ord_vmem_ref[ti] >= c0).astype(jnp.int32),
              jnp.zeros((bq, LANES), dtype=jnp.int32),
          ),
          axis=1,
          keepdims=True,
      )
      thresh = jnp.where(n0 >= k_eff, c0, thresh)

      cnt_gt = jnp.sum(
          lax.fori_loop(
              0,
              n_active_tiles,
              lambda ti, acc: acc
              + ((ord_vmem_ref[ti] > thresh) & (ord_vmem_ref[ti] > empty_val)).astype(
                  jnp.int32
              ),
              jnp.zeros((bq, LANES), dtype=jnp.int32),
          ),
          axis=1,
          keepdims=True,
      )
      rem_ties = k_eff - cnt_gt

      eq_carry = jnp.zeros((bq, 1), dtype=jnp.int32)
      m_acc = jnp.full((bq, 1), jnp.float32(-jnp.inf), dtype=jnp.float32)
      l_acc = jnp.zeros((bq, 1), dtype=jnp.float32)
      for g in range(n_groups):
        word_g = jnp.zeros((bq, LANES), dtype=jnp.uint32)
        base_ti = g * 32

        def _p_body(p, carry, base_ti=base_ti):
          wg, eqc, ma, la = carry
          ti = base_ti + p

          def _active():
            tile = ord_vmem_ref[ti]
            valid_t = tile > empty_val
            gt_t = (tile > thresh) & valid_t
            eq_t = (tile == thresh) & valid_t
            eq_pref = _intra_tile_cumsum(eq_t.astype(jnp.int32), lane_iota)
            keep = gt_t | (eq_t & ((eqc + eq_pref) <= rem_ties))
            eqc_n = eqc + eq_pref[:, LANES - 1 : LANES]
            wg_n = lax.bitwise_or(
                wg,
                jnp.where(
                    keep,
                    lax.shift_left(jnp.uint32(1), p.astype(jnp.uint32)),
                    jnp.uint32(0),
                ),
            )
            sc = _ord_i32_to_f32(tile)
            sc_k = jnp.where(keep, sc, jnp.float32(-jnp.inf))
            t_max = jnp.max(sc_k, axis=1, keepdims=True)
            m_new = jnp.maximum(ma, t_max)
            m_safe = jnp.where(jnp.isfinite(m_new), m_new, jnp.float32(0.0))
            scale_old = jnp.where(
                jnp.isfinite(ma),
                jnp.exp2((ma - m_safe) * jnp.float32(_LOG2E)),
                jnp.float32(0.0),
            )
            exp_t = jnp.where(
                keep,
                jnp.exp2((sc_k - m_safe) * jnp.float32(_LOG2E)),
                jnp.float32(0.0),
            )
            l_new = la * scale_old + jnp.sum(exp_t, axis=1, keepdims=True)
            return (wg_n, eqc_n, m_new, l_new)

          return lax.cond(
              ti < n_active_tiles, _active, lambda: (wg, eqc, ma, la)
          )

        word_g, eq_carry, m_acc, l_acc = lax.fori_loop(
            0, 32, _p_body, (word_g, eq_carry, m_acc, l_acc)
        )
        out_mask_ref[:, g * LANES : (g + 1) * LANES] = lax.bitcast_convert_type(
            word_g, jnp.int32
        )
      out_lse_ref[...] = jnp.where(
          jnp.isfinite(m_acc),
          m_acc + jnp.log(jnp.maximum(l_acc, jnp.float32(1e-38))),
          jnp.float32(-jnp.inf),
      )

    lax.cond(jnp.max(nnz) <= jnp.int32(topk), _pack_all_valid, _do_radix)

  lax.cond(q_end <= jnp.int32(topk), _pack_all_valid, _search_and_pack)


def indexer_mask_bits_fwd_pallas(
    q: jax.Array,                       # [B, S, H, D]
    k: jax.Array,                       # [B, S, D]
    w: jax.Array,                       # [B, S, H]
    segment_ids: jax.Array | None = None,  # [B, S] int32 (None -> all zeros)
    *,
    topk: int = 2048,
    block_q: int | None = None,
    block_kv: int | None = None,
    vmem_limit_bytes: int | None = None,
    interpret: bool | Any = False,
) -> tuple[jax.Array, jax.Array]:
  """Fused pure-TC Lightning Indexer returning ``(mask_bits, lse_q)``.

  Args:
    q: Indexer queries ``[B, S, H, D]`` (``S % 128 == 0``, ``D % 128 == 0``).
    k: Indexer keys ``[B, S, D]`` matching ``q.dtype``.
    w: Per-head weights ``[B, S, H]`` (signed; cast to fp32).
    segment_ids: Optional ``[B, S]`` int32 packed document IDs (``None`` treats
      each row as one document).
    topk: Number of causal same-document keys retained per query.
    block_q: Optional query tile size (multiple of 128 dividing ``S``).
    block_kv: Optional KV tile size (multiple of 128 dividing ``S``).
    vmem_limit_bytes: Optional VMEM budget override.
    interpret: ``True`` (uses ``pltpu.InterpretParams(detect_races=True)``) or
      an explicit ``pltpu.InterpretParams`` for CPU execution.

  Returns:
    ``(mask_bits, lse_q)`` where ``mask_bits`` has shape
    ``[B, S, 128 * ceil(S / 4096)]`` (int32, ``mla_splash`` layout) and
    ``lse_q`` has shape ``[B, S]`` (float32).
  """
  if topk <= 0:
    raise ValueError(f"topk must be positive, got {topk}.")
  if q.ndim != 4:
    raise ValueError(f"Expected 4D q [B, S, H, D], got {q.shape}.")
  b, s, h_idx, d_idx = q.shape
  if k.shape != (b, s, d_idx):
    raise ValueError(f"Expected k shape {(b, s, d_idx)}, got {k.shape}.")
  if w.shape != (b, s, h_idx):
    raise ValueError(f"Expected w shape {(b, s, h_idx)}, got {w.shape}.")
  if q.dtype != k.dtype:
    raise ValueError(f"q and k dtypes must match, got {q.dtype} vs {k.dtype}.")
  if s % LANES != 0:
    raise ValueError(f"Sequence length S ({s}) must be a multiple of 128.")
  if d_idx % LANES != 0:
    raise ValueError(f"Indexer head_dim ({d_idx}) must be a multiple of 128.")
  if s > MAX_SUPPORTED_SEQ_LEN:
    raise ValueError(
        f"S ({s}) exceeds MAX_SUPPORTED_SEQ_LEN ({MAX_SUPPORTED_SEQ_LEN})."
    )
  if segment_ids is None:
    seg_i32 = jnp.zeros((b, s), dtype=jnp.int32)
  else:
    if segment_ids.shape != (b, s):
      raise ValueError(
          f"Expected segment_ids shape {(b, s)}, got {segment_ids.shape}."
      )
    seg_i32 = segment_ids.astype(jnp.int32)

  cap = (
      vmem_limit_bytes
      if vmem_limit_bytes is not None
      else int(0.9 * (mla_splash._vmem_capacity_bytes() or (64 << 20)))
  )
  bkv = _select_bkv(s, block_kv)
  bq = _select_bq(
      s,
      h_idx=h_idx,
      d_idx=d_idx,
      bkv=bkv,
      q_itemsize=jnp.dtype(q.dtype).itemsize,
      vmem_limit_bytes=cap,
      requested_bq=block_q,
  )

  n_groups = (s + 4096 - 1) // 4096
  max_tiles = s // LANES
  max_kv_blocks = s // bkv

  seg_k_blk = seg_i32.reshape(b, max_kv_blocks, 1, bkv)
  k_seg_min = jnp.min(seg_k_blk, axis=(2, 3))
  k_seg_max = jnp.max(seg_k_blk, axis=(2, 3))

  q_flat = q.reshape(b, s, h_idx * d_idx)
  w_t = jnp.swapaxes(w.astype(jnp.float32), 1, 2)[:, :, None, :]  # [B, H, 1, S]
  seg_q = seg_i32[:, :, None]

  scratch = [
      pltpu.VMEM((2, bkv, d_idx), k.dtype),
      pltpu.VMEM((2, 1, bkv), jnp.int32),
      pltpu.VMEM((max_tiles, bq, LANES), jnp.int32),
      pltpu.SemaphoreType.DMA((2, 2)),
  ]
  eff_interpret: bool | Any = interpret
  if interpret is True and hasattr(pltpu, "InterpretParams"):
    eff_interpret = pltpu.InterpretParams(detect_races=True)

  mask_bits, lse_q = pl.pallas_call(
      functools.partial(
          _indexer_mask_bits_kernel,
          seq_len=s,
          h_idx=h_idx,
          d_idx=d_idx,
          bq=bq,
          bkv=bkv,
          topk=topk,
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=(b, s // bq),
          in_specs=[
              pl.BlockSpec(
                  (None, bq, h_idx * d_idx), lambda bi, qi, *_: (bi, qi, 0)
              ),
              pl.BlockSpec(
                  (None, h_idx, 1, bq), lambda bi, qi, *_: (bi, 0, 0, qi)
              ),
              pl.BlockSpec((None, bq, 1), lambda bi, qi, *_: (bi, qi, 0)),
              pl.BlockSpec(memory_space=pl.ANY),
              pl.BlockSpec(memory_space=pl.ANY),
          ],
          out_specs=[
              pl.BlockSpec(
                  (None, bq, LANES * n_groups), lambda bi, qi, *_: (bi, qi, 0)
              ),
              pl.BlockSpec((None, bq, 1), lambda bi, qi, *_: (bi, qi, 0)),
          ],
          scratch_shapes=scratch,
      ),
      out_shape=[
          jax.ShapeDtypeStruct((b, s, LANES * n_groups), jnp.int32),
          jax.ShapeDtypeStruct((b, s, 1), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
          vmem_limit_bytes=cap,
      ),
      interpret=eff_interpret,
      name="lightning_indexer_mask_bits_tc",
  )(k_seg_min, k_seg_max, q_flat, w_t, seg_q, k, seg_k_blk)
  return mask_bits, lse_q[:, :, 0]


def _jax_indexer_mask_bits_detached(
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    segment_ids: jax.Array,
    topk: int,
) -> tuple[jax.Array, jax.Array]:
  return indexer_mask_bits_fwd_pallas(
      q_idx, k_idx, w_idx, segment_ids, topk=topk
  )


indexer_mask_bits_detached_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::lightning_indexer_mask_bits_detached",
        _jax_indexer_mask_bits_detached,
    )
)


def tpu_indexer_mask_bits_detached(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor,
    segment_ids: torch.Tensor | None = None,
    *,
    topk: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Detached pure-TC Lightning Indexer returning ``(mask_bits, lse_q)``."""
  if segment_ids is None:
    seg = torch.zeros(
        (q_idx.shape[0], q_idx.shape[1]),
        dtype=torch.int32,
        device=q_idx.device,
    )
  else:
    seg = segment_ids.detach().to(torch.int32).contiguous()
  with torch.no_grad(), spmd.no_typecheck():
    return indexer_mask_bits_detached_op(
        q_idx.detach().contiguous(),
        k_idx.detach().contiguous(),
        w_idx.detach().float().contiguous(),
        seg,
        int(topk),
    )


__all__ = [
    "MAX_SUPPORTED_SEQ_LEN",
    "indexer_mask_bits_detached_op",
    "indexer_mask_bits_fwd_pallas",
    "tpu_indexer_mask_bits_detached",
]
