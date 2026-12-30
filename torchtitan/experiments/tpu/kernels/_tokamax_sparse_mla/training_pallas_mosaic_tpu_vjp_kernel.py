# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Pallas Mosaic TPU backward and deterministic dKV scatter kernels."""

# Dimensions.
#   T       queries per sequence
#   S       keys per sequence
#   S_pad   S rounded up to a multiple of (key_tile * ncores)
#   H       attention heads
#   D_nope  latent KV / value head dimension (multiple of 256 on TPU)
#   D_rope  RoPE key head dimension (0 or multiple of 64 on TPU)
#   D_tot   D_nope + D_rope
#   DLW     D_tot rounded up to a 128-lane multiple for partial dL rows
#   W_pad   (D_nope + D_rope) // 2 rounded up to a 128-lane multiple
#   QB      queries per block (<= 32)
#   NB      query blocks: T // QB
#   M       rows per query block: QB * H
#   SEG     union slots per segment (multiple of 128)
#   cap     static segment capacity per query chunk
#   E       SparseCore key sub-tiles: S_pad // (key_tile // nsub)

from collections.abc import Sequence
import dataclasses
import functools
import math
from typing import Any, Literal

import jax
from jax.experimental import checkify
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp
from torchtitan.experiments.tpu.kernels._tokamax_sparse_mla import training_meta
from torchtitan.experiments.tpu.kernels._tokamax_sparse_mla import training_pallas_mosaic_tpu_kernel as fwd_kernel

NEG_INF = fwd_kernel.NEG_INF
M_FLOOR = fwd_kernel.M_FLOOR
_LOG2E = math.log2(math.e)
LANES = fwd_kernel.LANES
_NUM_SCALAR_PREFETCH = 2
DEFAULT_BWD_US_PER_SEG = 55.0
_F8_E4M3_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)  # 448.0
_F8_MIN_SCALE = 1e-30  # Safely above TPU subnormal flush (~1.175e-38)
_F8_P_SCALE = 256.0
_F8_P_INV_SCALE = 1.0 / 256.0


def _q_fp8_e4m3_scalar(x: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Per-tile scalar absmax FP8 e4m3fn quantization in VMEM."""
  xf = x.astype(jnp.float32)
  amax = jnp.max(jnp.abs(xf))
  sc = jnp.maximum(
      amax * jnp.float32(1.0 / _F8_E4M3_MAX), jnp.float32(_F8_MIN_SCALE)
  )
  inv_sc = jnp.float32(1.0) / sc
  return (xf * inv_sc).astype(jnp.float8_e4m3fn), sc


def _require(cond: bool, msg: str) -> None:
  if not cond:
    raise ValueError(msg)


def dl_row_width(d_nope: int, d_rope: int = 0) -> int:
  """Returns 128-lane-aligned float32 partial-dL width for `(D_nope, D_rope)`."""
  _require(
      d_nope > 0 and d_rope >= 0,
      f"Expected positive d_nope and non-negative d_rope, got"
      f" {(d_nope, d_rope)}.",
  )
  return fwd_kernel.align_up(d_nope + d_rope, LANES)


def safe_lse(lse: jax.Array) -> jax.Array:
  """Clamps non-finite or `M_FLOOR` LSE so `lse * _LOG2E` stays finite."""
  floor = jnp.float32(-1e30)
  return jnp.where(jnp.isfinite(lse), jnp.maximum(lse, floor), floor)


def sink_grad(
    attention_sinks: jax.Array, lse: jax.Array, delta: jax.Array
) -> jax.Array:
  """Computes float32 gradient `[H]` for `attention_sinks` (NaN-safe)."""
  sinks_f32 = attention_sinks[None, :].astype(jnp.float32)
  lse_f32 = lse.astype(jnp.float32)
  valid = jnp.isfinite(sinks_f32) & jnp.isfinite(lse_f32)
  diff = jnp.where(valid, sinks_f32 - lse_f32, NEG_INF)
  return -jnp.sum(
      jnp.where(valid, jnp.exp(diff) * delta.astype(jnp.float32), 0.0),
      axis=0,
  )


def _dot_tn(a: jax.Array, b: jax.Array) -> jax.Array:
  return jax.lax.dot_general(
      a, b, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
  )


# -----------------------------------------------------------------------------
# Dependency barrier for aliased rotating gather/scatter buffers.
# -----------------------------------------------------------------------------

after = fwd_kernel.after


# -----------------------------------------------------------------------------
# Backward scatter metadata helpers (x_keys, fine_ranges, touched_subtiles).
# -----------------------------------------------------------------------------


def _sc_geometry(num_sc_cores: int | None = None) -> tuple[int, int, int]:
  """Returns `(lanes, ncores, nsub)` from TPU info or TPU7x defaults off-TPU."""
  sc_info = None
  if pltpu.is_tpu_device():
    try:
      sc_info = pltpu.get_tpu_info().sparse_core
    except ValueError:
      sc_info = None
  lanes = sc_info.num_lanes if sc_info is not None else 16
  total_cores = sc_info.num_cores if sc_info is not None else 2
  nsub = sc_info.num_subcores if sc_info is not None else 16
  if num_sc_cores is not None:
    _require(
        num_sc_cores > 0,
        f"num_sc_cores must be positive, got {num_sc_cores}.",
    )
    ncores = min(total_cores, num_sc_cores)
  else:
    ncores = total_cores
  return lanes, ncores, nsub


def _sc_scatter_alignment() -> tuple[int, int]:
  """Returns `(row_align, fence_rows)` derived from the active TPU."""
  tpu_info = pltpu.get_tpu_info()
  sc = tpu_info.sparse_core
  if sc is None:
    raise NotImplementedError("SparseCore scatter requires a SparseCore TPU.")
  num_sublanes = int(tpu_info.num_sublanes)
  dma_elems = max(1, int(sc.dma_granule_size_bytes) // 4)
  row_align = max(num_sublanes, dma_elems)
  return row_align, num_sublanes


def default_scatter_load_slots(
    dlw: int,
    *,
    key_tile: int = 2048,
    rows_per_desc: int = 16,
) -> int:
  """Returns default fenced scatter load slots (`4` or `2`) fitting SPMEM."""
  tpu_info = None
  if pltpu.is_tpu_device():
    try:
      tpu_info = pltpu.get_tpu_info()
    except ValueError:
      tpu_info = None
  sc_info = None if tpu_info is None else tpu_info.sparse_core
  if tpu_info is None or sc_info is None:
    return 4 if dlw <= 640 else 2
  spmem_bytes = sc_info.num_subcores * sc_info.vmem_capacity_bytes
  shared_bytes = (
      fwd_kernel.align_up(key_tile + sc_info.num_lanes, tpu_info.num_sublanes)
      * dlw
      * 4
  )
  buf4_bytes = sc_info.num_subcores * 4 * rows_per_desc * dlw * 4
  return 4 if shared_bytes + buf4_bytes <= spmem_bytes - 256 * 1024 else 2


def scatter_rows(meta: training_meta.UnionMeta, num_keys: int) -> jax.Array:
  """Returns `[cap * SEG]` int32 keys per staged slot (`BIG` for pad slots)."""
  if meta.x_keys is not None:
    return meta.x_keys
  seg, nb = meta.seg, meta.nb
  nc = meta.ukey.shape[1]
  rows = jnp.take(
      meta.ukey.reshape(nb * nc, seg),
      meta.seg_group * nc + meta.seg_start // seg,
      axis=0,
  )
  live = (jnp.arange(meta.num_seg_cap, dtype=jnp.int32) < meta.num_seg)[:, None]
  valid = live & (rows >= 0) & (rows < num_keys)
  return jnp.where(valid, rows, training_meta.BIG).reshape(-1)


def _sorted_edge_positions(
    flat_ukey: jax.Array,  # [N, U] int32 sorted ascending, keys >= 0 or BIG
    s_pad: int,
    sub: int,
) -> jax.Array:
  """Computes `searchsorted(flat_ukey, arange(E + 1) * sub, side='left')`."""
  edges = jnp.arange(0, s_pad + 1, sub, dtype=jnp.int32)
  if flat_ukey.shape[0] == 0:
    return jnp.zeros((0, edges.shape[0]), dtype=jnp.int32)
  return jax.vmap(
      lambda row: jnp.searchsorted(
          row, edges, side="left", method="scan_unrolled"
      )
  )(flat_ukey).astype(jnp.int32)


def fine_ranges(
    ukey: jax.Array,
    first_b: jax.Array,
    lo_seg: jax.Array,
    nseg_b: jax.Array,
    n_c: jax.Array,
    cap: int,
    seg: int,
    num_keys: int,
    *,
    key_tile: int = 2048,
    num_sc_cores: int | None = None,
) -> jax.Array:
  """Returns `[E + 1, NB_c]` staged-row bounds per block at sub-tile edges."""
  _, ncores, nsub = _sc_geometry(num_sc_cores)
  _require(
      key_tile > 0 and key_tile % nsub == 0,
      f"key_tile ({key_tile}) must be a positive multiple of nsub ({nsub}).",
  )
  sub = key_tile // nsub
  s_pad = fwd_kernel.align_up(num_keys, key_tile * ncores)
  # Drop the 2 trailing BIG-padded spare segments from _pad_union_outputs.
  ukey_trim = ukey[:, :-2, :] if ukey.shape[1] > 2 else ukey
  flat_ukey = ukey_trim.reshape(ukey.shape[0], -1)
  pos = _sorted_edge_positions(flat_ukey, s_pad, sub)
  # Clamp each block's positions to its staged segment count so capacity
  # overflow never bleeds a block's range into the next block's rows.
  pos = jnp.minimum(pos, (nseg_b * seg)[:, None])
  fb = first_b - lo_seg
  rng = (fb * seg)[:, None] + pos
  cap_rows = jnp.minimum(n_c, cap) * seg
  return jnp.where((fb < cap)[:, None], jnp.minimum(rng, cap_rows), 0).T


def attach_bwd_meta(
    metas: Sequence[training_meta.UnionMeta],
    num_keys: int,
    *,
    key_tile: int = 2048,
    num_sc_cores: int | None = None,
) -> tuple[training_meta.UnionMeta, ...]:
  """Populates `x_keys` and `x_ranges_fine` on each chunk `UnionMeta`."""
  if not metas:
    return ()
  _, ncores, nsub = _sc_geometry(num_sc_cores)
  _require(
      key_tile > 0 and key_tile % nsub == 0,
      f"key_tile ({key_tile}) must be a positive multiple of nsub ({nsub}).",
  )
  sub = key_tile // nsub
  s_pad = fwd_kernel.align_up(num_keys, key_tile * ncores)

  # Compute edge counts across all chunks in one fused vectorized searchsorted.
  all_ukey = jnp.concatenate([m.ukey for m in metas], axis=0)
  ukey_trim = all_ukey[:, :-2, :] if all_ukey.shape[1] > 2 else all_ukey
  flat_ukey = ukey_trim.reshape(all_ukey.shape[0], -1)
  all_pos = _sorted_edge_positions(flat_ukey, s_pad, sub)

  uniform = len({(m.nb, m.num_seg_cap, m.seg) for m in metas}) == 1
  if uniform:
    n_chunks = len(metas)
    nb_c = metas[0].nb
    cap = metas[0].num_seg_cap
    seg = metas[0].seg
    seg_grp_all = jnp.stack([m.seg_group for m in metas], axis=0)
    num_seg_all = jnp.stack([m.num_seg for m in metas], axis=0)
    pos_all = all_pos.reshape(n_chunks, nb_c, -1)
    c_ids = jnp.arange(cap, dtype=jnp.int32)

    def _chunk_ranges(seg_grp, num_seg, pos_c):
      live = c_ids < num_seg
      nseg_b = jnp.zeros((nb_c,), dtype=jnp.int32).at[seg_grp].add(
          live.astype(jnp.int32)
      )
      cum_b = jnp.cumsum(nseg_b)
      first_b = (cum_b - nseg_b).astype(jnp.int32)
      pos_clamped = jnp.minimum(pos_c, (nseg_b * seg)[:, None])
      rng_c = (first_b * seg)[:, None] + pos_clamped
      cap_rows = jnp.minimum(num_seg, cap) * seg
      return jnp.where(
          (first_b < cap)[:, None], jnp.minimum(rng_c, cap_rows), 0
      ).T

    ranges_all = jax.vmap(_chunk_ranges)(seg_grp_all, num_seg_all, pos_all)
    return tuple(
        dataclasses.replace(
            meta,
            x_keys=scatter_rows(meta, num_keys),
            x_ranges_fine=ranges_all[ci],
            x_key_tile=key_tile,
        )
        for ci, meta in enumerate(metas)
    )

  out = []
  b_off = 0
  for meta in metas:
    nb_c = meta.nb
    cap = meta.num_seg_cap
    seg = meta.seg
    live = jnp.arange(cap, dtype=jnp.int32) < meta.num_seg
    nseg_b = jnp.zeros((nb_c,), dtype=jnp.int32).at[meta.seg_group].add(
        live.astype(jnp.int32)
    )
    cum_b = jnp.cumsum(nseg_b)
    first_b = (cum_b - nseg_b).astype(jnp.int32)
    x_keys = scatter_rows(meta, num_keys)
    pos_c = jnp.minimum(all_pos[b_off : b_off + nb_c], (nseg_b * seg)[:, None])
    rng_c = (first_b * seg)[:, None] + pos_c
    cap_rows = jnp.minimum(meta.num_seg, cap) * seg
    x_ranges_fine = jnp.where(
        (first_b < cap)[:, None], jnp.minimum(rng_c, cap_rows), 0
    ).T
    b_off += nb_c
    out.append(
        dataclasses.replace(
            meta,
            x_keys=x_keys,
            x_ranges_fine=x_ranges_fine,
            x_key_tile=key_tile,
        )
    )
  return tuple(out)


def touched_subtiles(
    rngs: Sequence[jax.Array], lanes: int
) -> jax.Array:
  """Returns `[E, lanes]` int32 mask of key sub-tiles receiving >= 1 row."""
  _require(bool(rngs), "touched_subtiles requires at least one range table.")
  hit_any: jax.Array | None = None
  for r in rngs:
    hit = jnp.any(r[1:] > r[:-1], axis=1)
    hit_any = hit if hit_any is None else (hit_any | hit)
  assert hit_any is not None
  return jnp.broadcast_to(
      hit_any.astype(jnp.int32)[:, None], (hit_any.shape[0], lanes)
  )


# -----------------------------------------------------------------------------
# TensorCore streaming backward kernel (+ optional in-bwd KD teacher / KL).
# -----------------------------------------------------------------------------


def _bwd_staged_kernel(
    # Scalar-prefetched SMEM inputs.
    ns_smem_ref,     # [1] i32              SMEM active segment count
    grp_smem_ref,    # [cap] i32            SMEM segment -> block index
    # VMEM inputs.
    rows_vmem_ref,   # [SEG, W_pad] u32     VMEM staged latent tile
    mem_vmem_ref,    # [1, SEG] i32         VMEM membership bits
    qc_vmem_ref,     # [1, M, D_q] bf16/f32 VMEM unified q or split q_nope
    qpe_vmem_ref,    # [1, M, D_rope] or dummy [1, 8, 128] VMEM
    do_vmem_ref,     # [1, M, D_nope] bf16  VMEM output cotangent
    lse_vmem_ref,    # [1, M, 1] f32        VMEM saved LSE (with sink)
    delta_vmem_ref,  # [1, M, 1] f32        VMEM rowsum(dO * O)
    # VMEM outputs.
    dq_vmem_ref,     # [1, M, D_q] q.dtype VMEM unified dQ or split dQ_nope
    dl_vmem_ref,     # [SEG, DLW] f32       VMEM partial dL rows
    # Scratch.
    dqc_scratch,     # [M, D_tot] f32       VMEM running dQ accumulator
    *,
    seg: int,
    heads: int,
    d_nope: int,
    d_rope: int,
    cap: int,
    sm_scale: float,
    subt: int,
    qsplit: bool,
    aligned_split: bool = False,
    use_unpack_elem: bool = False,
    bwd_mxu_fp8: bool = False,
    dqpe_vmem_ref: Any = None,
) -> None:
  """Computes streaming SparseMLA backward `dQ` and partial `dL` rows."""
  s_i = pl.program_id(0)
  ns = ns_smem_ref[0]
  block_id = grp_smem_ref[s_i]
  first = jnp.logical_or(
      s_i == 0, grp_smem_ref[jnp.maximum(s_i - 1, 0)] != block_id
  )
  last = jnp.logical_or(
      s_i == ns - 1, grp_smem_ref[jnp.minimum(s_i + 1, cap - 1)] != block_id
  )
  m_rows = qc_vmem_ref.shape[1]
  qb = m_rows // heads
  d_tot = d_nope + d_rope
  dlw = dl_vmem_ref.shape[1]
  sub = seg // subt
  hn = d_nope // 2

  @pl.when(first)
  def _():
    dqc_scratch[...] = jnp.zeros_like(dqc_scratch)

  if qsplit:
    qc_bf16 = qc_vmem_ref[0].astype(jnp.bfloat16)
    qpe_bf16 = qpe_vmem_ref[0].astype(jnp.bfloat16)
    qf = None
  else:
    qf = qc_vmem_ref[0].astype(jnp.bfloat16)
    qc_bf16 = None
    qpe_bf16 = None
  do = do_vmem_ref[0]
  lse_log2 = safe_lse(lse_vmem_ref[0]) * jnp.float32(_LOG2E)
  delta = delta_vmem_ref[0]
  bits_all = mem_vmem_ref[...]
  dq_acc = dqc_scratch[...]
  sm_scale_log2 = jnp.float32(sm_scale * _LOG2E)

  if aligned_split:
    assert qc_bf16 is not None and qpe_bf16 is not None
    q_lo_r = jnp.concatenate([qc_bf16[:, :hn], qpe_bf16], axis=1)
    q_hi = qc_bf16[:, hn:d_nope]
    do_lo = do[:, :hn]
    do_hi = do[:, hn:d_nope]
  else:
    q_lo_r = q_hi = do_lo = do_hi = None

  if bwd_mxu_fp8:
    q_nope_for_f8 = (
        qc_bf16 if qsplit else (qf if d_rope == 0 else qf[:, :d_nope])
    )
    assert q_nope_for_f8 is not None
    q_c_f8, s_q_c = _q_fp8_e4m3_scalar(q_nope_for_f8)
    do_f8, s_do = _q_fp8_e4m3_scalar(do)
  else:
    q_c_f8 = s_q_c = do_f8 = s_do = None

  for j in range(subt):
    if subt == 1:
      rows_tile = rows_vmem_ref[...]
      bits_sub = bits_all
    else:
      rows_tile = rows_vmem_ref[j * sub : (j + 1) * sub, :]
      bits_sub = bits_all[:, j * sub : (j + 1) * sub]
    if aligned_split:
      assert q_lo_r is not None and q_hi is not None
      lo_all, hi_all = fwd_kernel.unpack_u32_pair_vmem(
          rows_tile, use_unpack_elem=use_unpack_elem
      )
      lo_lr = lo_all[:, : hn + d_rope]
      c_lo = lo_all[:, :hn]
      c_hi = hi_all[:, :hn]
      z = fwd_kernel.dot_nt(q_lo_r, lo_lr) + fwd_kernel.dot_nt(q_hi, c_hi)
      lat = lat_nope = lat_rope = None
    elif qsplit:
      assert qc_bf16 is not None and qpe_bf16 is not None
      lat_nope, lat_rope = fwd_kernel.unpack_latent_split_tile(
          rows_tile, d_nope, d_rope
      )
      z = fwd_kernel.dot_nt(qc_bf16, lat_nope) + fwd_kernel.dot_nt(
          qpe_bf16, lat_rope
      )
      lat = lo_lr = c_lo = c_hi = None
    else:
      assert qf is not None
      lat = fwd_kernel.unpack_latent_tile(rows_tile, d_nope, d_rope)
      lat_nope = lat if d_rope == 0 else lat[:, :d_nope]
      lat_rope = None if d_rope == 0 else lat[:, d_nope:]
      z = fwd_kernel.dot_nt(qf, lat)
      lo_lr = c_lo = c_hi = None
    bias = fwd_kernel.mask_bias(bits_sub, qb, sub)
    p = jnp.exp2(
        fwd_kernel.add_bias(z * sm_scale_log2, bias, heads) - lse_log2
    )

    if bwd_mxu_fp8:
      assert (
          q_c_f8 is not None
          and s_q_c is not None
          and do_f8 is not None
          and s_do is not None
      )
      if aligned_split:
        assert c_lo is not None and c_hi is not None and lo_lr is not None
        lat_nope = jnp.concatenate([c_lo, c_hi], axis=1)
        lat_rope = lo_lr[:, hn : hn + d_rope]
      assert lat_nope is not None
      c_f8, s_c = _q_fp8_e4m3_scalar(lat_nope)
      dp = fwd_kernel.dot_nt(do_f8, c_f8) * (s_do * s_c)
      ds = p * (dp - delta)
      if sm_scale != 1.0:
        ds = ds * jnp.float32(sm_scale)
      p_f8 = (p * jnp.float32(_F8_P_SCALE)).astype(jnp.float8_e4m3fn)
      inv_f8 = jnp.float32(_F8_P_INV_SCALE)
      ds_f8, s_ds = _q_fp8_e4m3_scalar(ds)
      dq_nope_inc = fwd_kernel.dot_nn(ds_f8, c_f8) * (s_ds * s_c)
      dl_nope = (
          _dot_tn(ds_f8, q_c_f8) * (s_ds * s_q_c)
          + _dot_tn(p_f8, do_f8) * (s_do * inv_f8)
      )
      if d_rope > 0:
        assert lat_rope is not None
        dsb = ds.astype(jnp.bfloat16)
        dq_rope_inc = fwd_kernel.dot_nn(dsb, lat_rope)
        dq_acc = dq_acc + jnp.concatenate([dq_nope_inc, dq_rope_inc], axis=1)
        qpe_for_dl = qpe_bf16 if qsplit else qf[:, d_nope:]
        assert qpe_for_dl is not None
        dl_rope = _dot_tn(dsb, qpe_for_dl)
        parts = [dl_nope, dl_rope]
      else:
        dq_acc = dq_acc + dq_nope_inc
        parts = [dl_nope]
    elif aligned_split:
      assert (
          q_lo_r is not None
          and q_hi is not None
          and do_lo is not None
          and do_hi is not None
          and lo_lr is not None
          and c_lo is not None
          and c_hi is not None
      )
      dp = fwd_kernel.dot_nt(do_lo, c_lo) + fwd_kernel.dot_nt(do_hi, c_hi)
      ds = p * (dp - delta)
      if sm_scale != 1.0:
        ds = ds * jnp.float32(sm_scale)
      dsb = ds.astype(jnp.bfloat16)
      pb = p.astype(jnp.bfloat16)
      dq_lo_r = fwd_kernel.dot_nn(dsb, lo_lr)
      dq_hi_inc = fwd_kernel.dot_nn(dsb, c_hi)
      dq_acc = dq_acc + jnp.concatenate(
          [dq_lo_r[:, :hn], dq_hi_inc, dq_lo_r[:, hn : hn + d_rope]], axis=1
      )
      dl_lo_r = _dot_tn(dsb, q_lo_r)
      dl_nope = jnp.concatenate(
          [
              dl_lo_r[:, :hn] + _dot_tn(pb, do_lo),
              _dot_tn(dsb, q_hi) + _dot_tn(pb, do_hi),
          ],
          axis=1,
      )
      dl_rope = dl_lo_r[:, hn : hn + d_rope]
      parts = [dl_nope, dl_rope]
    else:
      assert lat_nope is not None
      dp = fwd_kernel.dot_nt(do, lat_nope)
      ds = p * (dp - delta)
      if sm_scale != 1.0:
        ds = ds * jnp.float32(sm_scale)
      dsb = ds.astype(jnp.bfloat16)
      pb = p.astype(jnp.bfloat16)
      if qsplit:
        assert qc_bf16 is not None and qpe_bf16 is not None
        assert lat_rope is not None
        dq_nope_inc = fwd_kernel.dot_nn(dsb, lat_nope)
        dq_rope_inc = fwd_kernel.dot_nn(dsb, lat_rope)
        dq_acc = dq_acc + jnp.concatenate([dq_nope_inc, dq_rope_inc], axis=1)
        dl_nope = _dot_tn(dsb, qc_bf16) + _dot_tn(pb, do)
        dl_rope = _dot_tn(dsb, qpe_bf16)
        parts = [dl_nope, dl_rope]
      else:
        assert qf is not None and lat is not None
        dq_acc = dq_acc + fwd_kernel.dot_nn(dsb, lat)
        dlq = _dot_tn(dsb, qf)
        dlq_nope = dlq if d_rope == 0 else dlq[:, :d_nope]
        dl_nope = dlq_nope + _dot_tn(pb, do)
        parts = [dl_nope, dlq[:, d_nope:]] if d_rope > 0 else [dl_nope]
    if dlw > d_tot:
      parts.append(jnp.zeros((sub, dlw - d_tot), jnp.float32))
    dl_full = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)
    if subt == 1:
      dl_vmem_ref[...] = dl_full
    else:
      dl_vmem_ref[j * sub : (j + 1) * sub, :] = dl_full

  dqc_scratch[...] = dq_acc

  @pl.when(last)
  def _():
    if dqpe_vmem_ref is None:
      dq_vmem_ref[0] = dqc_scratch[...].astype(dq_vmem_ref.dtype)
    else:
      dq_vmem_ref[0] = dqc_scratch[:, :d_nope].astype(dq_vmem_ref.dtype)
      dqpe_vmem_ref[0] = dqc_scratch[:, d_nope:].astype(dqpe_vmem_ref.dtype)


def bwd_staged(
    q: jax.Array,
    staged: jax.Array,
    meta: training_meta.UnionMeta,
    lse: jax.Array,
    delta: jax.Array,
    do: jax.Array,
    *,
    d_nope: int,
    d_rope: int = 0,
    q_rope: jax.Array | None = None,
    sm_scale: float = 1.0,
    subt: int = 2,
    blocked: bool = False,
    blk_off: int = 0,
    prev: jax.Array | tuple[jax.Array, jax.Array] | None = None,
    dep: jax.Array | None = None,
    pass_staged: bool = False,
    aligned_split: bool = False,
    bwd_mxu_fp8: bool = False,
    vmem_limit_bytes: int | None = None,
    cost_estimate: pl.CostEstimate | None = None,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[Any, ...]:
  """Runs TensorCore streaming SparseMLA backward on staged latent rows.

  Args:
    q: `[T, H, D_tot]` (unified) or `[T, H, D_nope]` (with `q_rope` or
      `d_rope=0`), or blocked `[NB, QB * H, ...]` when `blocked=True`.
    staged: `[cap * SEG, W_pad]` uint32 packed latent rows in segment order.
    meta: `UnionMeta` for this query chunk.
    lse: Saved log-sum-exp `[T, H]` or blocked `[NB, QB * H, 1]`.
    delta: `rowsum(dO * O) - dLSE` `[T, H]` or blocked `[NB, QB * H, 1]`.
    do: Output cotangent `[T, H, D_nope]` or blocked `[NB, QB * H, D_nope]`.
    d_nope: Latent KV / output head dimension.
    d_rope: RoPE key head dimension (`0` when `k_rope` is omitted).
    q_rope: Optional split RoPE query `[T, H, D_rope]` or blocked.
    sm_scale: Logit scale factor.
    subt: Sub-tiles per segment (`1` or divisor of `seg // 128`).
    blocked: Inputs/outputs use block layout `[NB, QB * H, ...]`.
    blk_off: Block index offset inside `prev` when accumulating chunks.
    prev: Optional whole-layer `dQ` buffer aliased in place across chunks.
    dep: Optional unread HBM dependency token ordering in-place updates.
    pass_staged: If True (`blocked=True`), aliases `staged` back last.
    vmem_limit_bytes: Optional VMEM limit override.
    cost_estimate: Optional scheduling `CostEstimate` (defaults to `>= 3 ms`).
    debug_checks: Enables Mosaic bounds checks when True.
    interpret: Runs `pallas_call` in HLO interpret mode off-TPU.

  Returns:
    `(dq, dl)` plus optional final aliased `staged`. When `q_rope` is provided,
    `dq` is a `(dq_nope, dq_rope)` tuple. Trailing slices past `meta.num_seg`
    in `dl` are uninitialized.
  """
  _require(
      d_rope > 0 or q_rope is None,
      "bwd_staged: q_rope requires d_rope > 0.",
  )
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  d_tot = d_nope + d_rope
  dlw = dl_row_width(d_nope, d_rope)
  split = q_rope is not None
  if aligned_split:
    _require(
        split and d_rope > 0,
        "bwd_staged: aligned_split=True requires split q_rope and d_rope > 0.",
    )
    _, w_pad = fwd_kernel.aligned_split_row_width(d_nope, d_rope, 0)
  else:
    _, w_pad = fwd_kernel.packed_row_width(d_nope, d_rope)
  _require(
      staged.shape == (cap * seg, w_pad),
      f"Expected staged shape ({cap * seg}, {w_pad}), got {staged.shape}.",
  )
  # Shrink subt when seg // subt would not be 128-lane aligned.
  eff_subt = subt if (subt >= 1 and seg % (subt * LANES) == 0) else 1
  if blocked:
    nb, m_rows, _ = q.shape
    h = m_rows // qb
    t = nb * qb
    qa = q
    if split:
      qb_in = q_rope
    else:
      qb_in = jnp.zeros((1, 8, LANES), q.dtype)
  else:
    t, h, _ = q.shape
    _require(t % qb == 0, f"T ({t}) must be divisible by qb ({qb}).")
    nb, m_rows = t // qb, qb * h
    qa = q.reshape(nb, m_rows, q.shape[-1])
    if split:
      assert q_rope is not None
      qb_in = q_rope.reshape(nb, m_rows, d_rope)
    else:
      qb_in = jnp.zeros((1, 8, LANES), q.dtype)
  _require(
      0 <= blk_off and blk_off + meta.nb <= nb,
      f"blk_off ({blk_off}) + meta.nb ({meta.nb}) out of bounds for nb ({nb}).",
  )
  _require(
      m_rows % 8 == 0,
      f"qb * heads ({m_rows}) must be a multiple of 8.",
  )

  blk = lambda s, ns, g: (g[s] + blk_off, 0, 0)
  stage_spec = pl.BlockSpec((seg, w_pad), lambda s, ns, g: (s, 0))
  q_width = d_nope if split else d_tot
  if split:
    qpe_spec = pl.BlockSpec((1, m_rows, d_rope), blk)
  else:
    qpe_spec = pl.BlockSpec((1, 8, LANES), lambda *_: (0, 0, 0))

  in_specs: list[Any] = [
      stage_spec,
      pl.BlockSpec((None, 1, seg), lambda s, ns, g: (s, 0, 0)),
      pl.BlockSpec((1, m_rows, q_width), blk),
      qpe_spec,
      pl.BlockSpec((1, m_rows, d_nope), blk),
      pl.BlockSpec((1, m_rows, 1), blk),
      pl.BlockSpec((1, m_rows, 1), blk),
  ]
  out_specs: list[Any] = [
      pl.BlockSpec((1, m_rows, q_width), blk),
      pl.BlockSpec((seg, dlw), lambda s, ns, g: (s, 0)),
  ]
  out_shape: list[jax.ShapeDtypeStruct] = [
      jax.ShapeDtypeStruct((nb, m_rows, q_width), q.dtype),
      jax.ShapeDtypeStruct((cap * seg, dlw), jnp.float32),
  ]

  n_in = _NUM_SCALAR_PREFETCH + 7
  extra: list[jax.Array] = []
  aliases: dict[int, int] = {}

  if split:
    out_specs.append(pl.BlockSpec((1, m_rows, d_rope), blk))
    out_shape.append(jax.ShapeDtypeStruct((nb, m_rows, d_rope), q.dtype))
  n_out = len(out_specs)

  if prev is not None:
    if split:
      assert isinstance(prev, tuple)
      in_specs.extend([pl.BlockSpec(memory_space=pl.ANY)] * 2)
      aliases[n_in + len(extra)] = 0
      aliases[n_in + len(extra) + 1] = n_out - 1
      if blocked:
        extra.extend([prev[0], prev[1]])
      else:
        extra.extend([
            prev[0].reshape(nb, m_rows, d_nope),
            prev[1].reshape(nb, m_rows, d_rope),
        ])
    else:
      assert not isinstance(prev, tuple)
      in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
      aliases[n_in + len(extra)] = 0
      extra.append(prev if blocked else prev.reshape(nb, m_rows, d_tot))

  if dep is not None:
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    extra.append(dep)

  if pass_staged:
    _require(blocked, "bwd_staged: pass_staged requires blocked=True.")
    out_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    out_shape.append(jax.ShapeDtypeStruct(staged.shape, staged.dtype))
    aliases[_NUM_SCALAR_PREFETCH] = len(out_specs) - 1

  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NUM_SCALAR_PREFETCH,
      grid=(meta.num_seg,),
      in_specs=in_specs,
      out_specs=out_specs,
      scratch_shapes=[pltpu.VMEM((m_rows, d_tot), jnp.float32)],
  )
  kern0: Any = functools.partial(
      _bwd_staged_kernel,
      seg=seg,
      heads=h,
      d_nope=d_nope,
      d_rope=d_rope,
      cap=cap,
      sm_scale=sm_scale,
      subt=eff_subt,
      qsplit=split,
      aligned_split=aligned_split,
      use_unpack_elem=not interpret,
      bwd_mxu_fp8=bwd_mxu_fp8,
  )
  n_x = len(extra)
  n_p = 1 if pass_staged else 0

  def kern(*refs: Any) -> None:
    outs_ = refs[n_in + n_x : n_in + n_x + n_out]
    scratch = refs[n_in + n_x + n_out + n_p :]
    kw: dict[str, Any] = {}
    if split:
      kw["dqpe_vmem_ref"] = outs_[-1]
    kern0(*refs[:n_in], outs_[0], outs_[1], *scratch, **kw)

  vmem_limit = (
      fwd_kernel.default_vmem_limit_bytes()
      if vmem_limit_bytes is None
      else vmem_limit_bytes
  )
  eff_cost = (
      fwd_kernel.estimate_tc_cost(cap, us_per_seg=DEFAULT_BWD_US_PER_SEG)
      if cost_estimate is None
      else cost_estimate
  )
  outs = pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      out_shape=out_shape,
      input_output_aliases=aliases,
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,),
          vmem_limit_bytes=vmem_limit,
          disable_bounds_checks=not debug_checks,
      ),
      interpret=interpret,
      name="sparse_mla_bwd_staged"
      + ("_aligned" if aligned_split else "")
      + ("_fp8" if bwd_mxu_fp8 else ""),
      cost_estimate=eff_cost,
  )(
      meta.num_seg.reshape(1),
      meta.seg_group,
      staged,
      meta.x_mem,
      qa,
      qb_in,
      do.reshape(nb, m_rows, d_nope).astype(jnp.bfloat16),
      lse.reshape(nb, m_rows, 1).astype(jnp.float32),
      delta.reshape(nb, m_rows, 1).astype(jnp.float32),
      *extra,
  )
  passed: tuple[jax.Array, ...] = ()
  if pass_staged:
    outs, passed = list(outs[:-1]), (outs[-1],)
  else:
    outs = list(outs)
  if split:
    outs = [(outs[0], outs[-1])] + outs[1:-1]
  if passed:
    return tuple(outs) + passed
  dq_out, dl_out = outs[0], outs[1]
  if blocked:
    return dq_out, dl_out
  if split:
    return (
        dq_out[0].reshape(t, h, d_nope),
        dq_out[1].reshape(t, h, d_rope),
    ), dl_out
  assert isinstance(dq_out, jax.Array)
  return dq_out.reshape(t, h, d_tot), dl_out



# -----------------------------------------------------------------------------
# Fused SparseMLA + Lightning Indexer KL Backward Kernel (Single Gather, Zero
# Teacher HBM Materialization, Single TC Streaming Pass).
# -----------------------------------------------------------------------------


def _bwd_staged_joint_kl_kernel(
    *refs: Any,
    seg: int,
    heads: int,
    d_nope: int,
    d_rope: int,
    h_idx: int,
    d_idx: int,
    cap: int,
    sm_scale: float,
    subt: int,
    with_kl: bool = True,
    return_o: bool = False,
    has_q_rope_cs: bool = False,
    aligned_split: bool = False,
    use_unpack_elem: bool = False,
    bwd_mxu_fp8: bool = False,
) -> None:
  """Fuses SparseMLA backward and optional Sparse-K KL backward in one TC pass.

  Uses zero-copy q-major `[NB, QB * H_idx, D_idx]` layout for `q_idx`/`w_idx`
  (8-sublane aligned `H_idx` reductions) while keeping `dl [SEG, DLW]` separate
  from `dki [SEG, D_idx]` so SparseCore scatter keeps `load_slots=4` on `DLW=640`
  and batches `dki` across chunks. When `with_kl=False`, drops all Indexer refs
  and scratch buffers (zero dead DMAs). When `return_o=True`, also recomputes
  chunk-local `o_latent = P @ C_kv` in VMEM for fused `w_uv` zero-remat.
  """
  it = iter(refs)
  ns_smem_ref = next(it)
  grp_smem_ref = next(it)
  rows_vmem_ref = next(it)
  mem_vmem_ref = next(it)
  qc_vmem_ref = next(it)
  qpe_vmem_ref = next(it)
  do_vmem_ref = next(it)
  lse_vmem_ref = next(it)
  delta_vmem_ref = next(it)
  if with_kl:
    qi_vmem_ref = next(it)
    wi_vmem_ref = next(it)
    lseq_vmem_ref = next(it)
    klsc_vmem_ref = next(it)
  else:
    qi_vmem_ref = wi_vmem_ref = lseq_vmem_ref = klsc_vmem_ref = None
  cs_vmem_ref = next(it) if has_q_rope_cs else None
  dqn_vmem_ref = next(it)
  dqr_vmem_ref = next(it)
  dl_vmem_ref = next(it)
  if with_kl:
    dqi_vmem_ref = next(it)
    dwi_vmem_ref = next(it)
    dki_vmem_ref = next(it)
  else:
    dqi_vmem_ref = dwi_vmem_ref = dki_vmem_ref = None
  o_vmem_ref = next(it) if return_o else None
  dqn_scratch = next(it)
  dqr_scratch = next(it)
  if with_kl:
    dqi_scratch = next(it)
    dwi_scratch = next(it)
  else:
    dqi_scratch = dwi_scratch = None
  o_scratch = next(it) if return_o else None

  s_i = pl.program_id(0)
  ns = ns_smem_ref[0]
  block_id = grp_smem_ref[s_i]
  first = jnp.logical_or(
      s_i == 0, grp_smem_ref[jnp.maximum(s_i - 1, 0)] != block_id
  )
  last = jnp.logical_or(
      s_i == ns - 1, grp_smem_ref[jnp.minimum(s_i + 1, cap - 1)] != block_id
  )
  m_rows = qc_vmem_ref.shape[1]
  qb = m_rows // heads
  m_idx_rows = qb * h_idx
  d_tot = d_nope + d_rope
  dlw = dl_vmem_ref.shape[1]
  sub = seg // subt
  hn = d_nope // 2

  @pl.when(first)
  def _():
    dqn_scratch[...] = jnp.zeros_like(dqn_scratch)
    dqr_scratch[...] = jnp.zeros_like(dqr_scratch)
    if with_kl:
      assert dqi_scratch is not None and dwi_scratch is not None
      dqi_scratch[...] = jnp.zeros_like(dqi_scratch)
      dwi_scratch[...] = jnp.zeros_like(dwi_scratch)
    if return_o:
      assert o_scratch is not None
      o_scratch[...] = jnp.zeros_like(o_scratch)

  qc_bf16 = qc_vmem_ref[0].astype(jnp.bfloat16)
  if has_q_rope_cs:
    assert cs_vmem_ref is not None
    qpe_bf16 = fwd_kernel.apply_complex_rope_vmem(
        qpe_vmem_ref[0], cs_vmem_ref[0], qb, heads, inverse=False
    ).astype(jnp.bfloat16)
  else:
    qpe_bf16 = qpe_vmem_ref[0].astype(jnp.bfloat16)
  do = do_vmem_ref[0]
  if aligned_split:
    q_all = None
    q_lo_r = jnp.concatenate([qc_bf16[:, :hn], qpe_bf16], axis=1)
    q_hi = qc_bf16[:, hn:d_nope]
    do_lo = do[:, :hn]
    do_hi = do[:, hn:d_nope]
  else:
    q_all = jnp.concatenate([qc_bf16, qpe_bf16], axis=1)
    q_lo_r = q_hi = do_lo = do_hi = None
  if bwd_mxu_fp8:
    q_c_f8, s_q_c = _q_fp8_e4m3_scalar(qc_bf16)
    do_f8, s_do = _q_fp8_e4m3_scalar(do)
  else:
    q_c_f8 = s_q_c = do_f8 = s_do = None
  lse_log2 = safe_lse(lse_vmem_ref[0]) * jnp.float32(_LOG2E)
  delta = delta_vmem_ref[0]

  if with_kl:
    assert qi_vmem_ref is not None and wi_vmem_ref is not None
    assert lseq_vmem_ref is not None and klsc_vmem_ref is not None
    qi_f = qi_vmem_ref[0]
    wi_f = wi_vmem_ref[0]
    qi_prec = (
        jax.lax.Precision.HIGHEST if qi_f.dtype == jnp.float32 else None
    )
    lseq_col = lseq_vmem_ref[0][:, :1]
    lseq_log2 = jnp.where(
        jnp.isfinite(lseq_col), lseq_col * jnp.float32(_LOG2E), jnp.float32(0.0)
    )
    kl_scale = klsc_vmem_ref[0:1, 0:1]
  else:
    qi_f = wi_f = qi_prec = lseq_log2 = kl_scale = None

  bits_all = mem_vmem_ref[...]
  dq_acc = jnp.concatenate([dqn_scratch[...], dqr_scratch[...]], axis=1)
  dqi_acc = dqi_scratch[...] if with_kl else None
  dwi_acc = dwi_scratch[...] if with_kl else None
  o_acc = o_scratch[...] if return_o else None
  sm_scale_log2 = jnp.float32(sm_scale * _LOG2E)
  inv_heads = jnp.float32(1.0 / float(heads))
  r_iota = jax.lax.broadcasted_iota(jnp.int32, (qb, sub), 0)

  for j in range(subt):
    if subt == 1:
      rows_tile = rows_vmem_ref[...]
      bits_sub = bits_all
    else:
      sl = slice(j * sub, (j + 1) * sub)
      rows_tile = rows_vmem_ref[sl, :]
      bits_sub = bits_all[:, sl]

    # Unpack membership bitmask ONCE for both SparseMLA and Indexer KL.
    shifted = jnp.right_shift(jnp.broadcast_to(bits_sub, (qb, sub)), r_iota)
    sel_sub = jnp.bitwise_and(shifted, jnp.int32(1)) == jnp.int32(1)
    bias = jnp.where(sel_sub, jnp.float32(0.0), jnp.float32(NEG_INF))

    # --- SparseMLA backward (BF16 z for exact P & KL teacher) ---
    if aligned_split:
      assert q_lo_r is not None and q_hi is not None
      lo_all, hi_all = fwd_kernel.unpack_u32_pair_vmem(
          rows_tile, use_unpack_elem=use_unpack_elem
      )
      lo_lr = lo_all[:, : hn + d_rope]
      c_lo = lo_all[:, :hn]
      c_hi = hi_all[:, :hn]
      k_idx_bf16 = hi_all[:, hn : hn + d_idx] if with_kl else None
      z = fwd_kernel.dot_nt(q_lo_r, lo_lr) + fwd_kernel.dot_nt(q_hi, c_hi)
      lat_nope = lat_rope = lat_all = None
    else:
      assert q_all is not None
      if with_kl:
        lat_nope, lat_rope, k_idx_bf16 = (
            fwd_kernel.unpack_latent_with_indexer_tile(
                rows_tile, d_nope, d_rope, d_idx
            )
        )
      else:
        lat_nope, lat_rope = fwd_kernel.unpack_latent_split_tile(
            rows_tile, d_nope, d_rope
        )
        k_idx_bf16 = None
      lat_all = jnp.concatenate([lat_nope, lat_rope], axis=1)
      z = fwd_kernel.dot_nt(q_all, lat_all)
      lo_lr = c_lo = c_hi = None

    p = jnp.exp2(
        fwd_kernel.add_bias(z * sm_scale_log2, bias, heads) - lse_log2
    )

    if bwd_mxu_fp8:
      assert (
          q_c_f8 is not None
          and s_q_c is not None
          and do_f8 is not None
          and s_do is not None
      )
      if aligned_split:
        assert c_lo is not None and c_hi is not None and lo_lr is not None
        lat_nope = jnp.concatenate([c_lo, c_hi], axis=1)
        lat_rope = lo_lr[:, hn : hn + d_rope]
      assert lat_nope is not None and lat_rope is not None
      c_f8, s_c = _q_fp8_e4m3_scalar(lat_nope)
      dp = fwd_kernel.dot_nt(do_f8, c_f8) * (s_do * s_c)
      ds = p * (dp - delta)
      if sm_scale != 1.0:
        ds = ds * jnp.float32(sm_scale)
      p_f8 = (p * jnp.float32(_F8_P_SCALE)).astype(jnp.float8_e4m3fn)
      inv_f8 = jnp.float32(_F8_P_INV_SCALE)
      ds_f8, s_ds = _q_fp8_e4m3_scalar(ds)
      dsb = ds.astype(jnp.bfloat16)
      if return_o:
        o_acc = o_acc + fwd_kernel.dot_nn(p_f8, c_f8) * (s_c * inv_f8)
      dq_nope_inc = fwd_kernel.dot_nn(ds_f8, c_f8) * (s_ds * s_c)
      dq_rope_inc = fwd_kernel.dot_nn(dsb, lat_rope)
      dq_acc = dq_acc + jnp.concatenate([dq_nope_inc, dq_rope_inc], axis=1)
      dl_nope = (
          _dot_tn(ds_f8, q_c_f8) * (s_ds * s_q_c)
          + _dot_tn(p_f8, do_f8) * (s_do * inv_f8)
      )
      dl_rope = _dot_tn(dsb, qpe_bf16)
    elif aligned_split:
      assert (
          q_lo_r is not None
          and q_hi is not None
          and do_lo is not None
          and do_hi is not None
          and lo_lr is not None
          and c_lo is not None
          and c_hi is not None
      )
      dp = fwd_kernel.dot_nt(do_lo, c_lo) + fwd_kernel.dot_nt(do_hi, c_hi)
      ds = p * (dp - delta)
      if sm_scale != 1.0:
        ds = ds * jnp.float32(sm_scale)
      dsb = ds.astype(jnp.bfloat16)
      pb = p.astype(jnp.bfloat16)
      if return_o:
        o_acc = o_acc + jnp.concatenate(
            [fwd_kernel.dot_nn(pb, c_lo), fwd_kernel.dot_nn(pb, c_hi)], axis=1
        )
      dq_lo_r = fwd_kernel.dot_nn(dsb, lo_lr)
      dq_hi_inc = fwd_kernel.dot_nn(dsb, c_hi)
      dq_acc = dq_acc + jnp.concatenate(
          [dq_lo_r[:, :hn], dq_hi_inc, dq_lo_r[:, hn : hn + d_rope]], axis=1
      )
      dl_lo_r = _dot_tn(dsb, q_lo_r)
      dl_nope = jnp.concatenate(
          [
              dl_lo_r[:, :hn] + _dot_tn(pb, do_lo),
              _dot_tn(dsb, q_hi) + _dot_tn(pb, do_hi),
          ],
          axis=1,
      )
      dl_rope = dl_lo_r[:, hn : hn + d_rope]
    else:
      assert q_all is not None and lat_nope is not None and lat_all is not None
      dp = fwd_kernel.dot_nt(do, lat_nope)
      ds = p * (dp - delta)
      if sm_scale != 1.0:
        ds = ds * jnp.float32(sm_scale)
      dsb = ds.astype(jnp.bfloat16)
      pb = p.astype(jnp.bfloat16)
      if return_o:
        o_acc = o_acc + fwd_kernel.dot_nn(pb, lat_nope)
      dq_acc = dq_acc + fwd_kernel.dot_nn(dsb, lat_all)
      dl_q = _dot_tn(dsb, q_all)
      dl_nope = dl_q[:, :d_nope] + _dot_tn(pb, do)
      dl_rope = dl_q[:, d_nope:d_tot]
    parts = [dl_nope, dl_rope]
    if dlw > d_tot:
      parts.append(jnp.zeros((sub, dlw - d_tot), jnp.float32))
    dl_sub = jnp.concatenate(parts, axis=1)
    if subt == 1:
      dl_vmem_ref[...] = dl_sub
    else:
      dl_vmem_ref[j * sub : (j + 1) * sub, :] = dl_sub

    # --- Fused Indexer KL backward in VMEM (q-major, zero HBM transpose) ---
    if with_kl:
      assert k_idx_bf16 is not None and dki_vmem_ref is not None
      teacher_sub = jnp.sum(p.reshape(qb, heads, sub), axis=1) * inv_heads
      k_idx_sub = k_idx_bf16.astype(qi_f.dtype)
      idx_logits = jax.lax.dot_general(
          qi_f,
          k_idx_sub,
          (((1,), (1,)), ((), ())),
          precision=qi_prec,
          preferred_element_type=jnp.float32,
      )  # [qb * h_idx, sub]
      pos = idx_logits > jnp.float32(0.0)
      relu = jnp.where(pos, idx_logits, jnp.float32(0.0))
      score_sub = jnp.sum(
          (relu * wi_f).reshape(qb, h_idx, sub), axis=1
      )  # [qb, sub]
      q_prob_sub = jnp.where(
          sel_sub,
          jnp.exp2(
              jnp.where(
                  sel_sub,
                  score_sub * jnp.float32(_LOG2E) - lseq_log2,
                  jnp.float32(0.0),
              )
          ),
          jnp.float32(0.0),
      )
      gs_sub = jnp.where(
          sel_sub, kl_scale * (q_prob_sub - teacher_sub), jnp.float32(0.0)
      )
      gs_qm = jnp.broadcast_to(gs_sub[:, None, :], (qb, h_idx, sub)).reshape(
          m_idx_rows, sub
      )
      dwi_acc = dwi_acc + jnp.sum(relu * gs_qm, axis=1, keepdims=True)
      dlogits = jnp.where(pos, gs_qm * wi_f, jnp.float32(0.0)).astype(
          qi_f.dtype
      )
      dqi_acc = dqi_acc + jax.lax.dot_general(
          dlogits,
          k_idx_sub,
          (((1,), (0,)), ((), ())),
          precision=qi_prec,
          preferred_element_type=jnp.float32,
      )
      dki_sub = jax.lax.dot_general(
          dlogits,
          qi_f,
          (((0,), (0,)), ((), ())),
          precision=qi_prec,
          preferred_element_type=jnp.float32,
      )  # [sub, d_idx] f32
      if subt == 1:
        dki_vmem_ref[...] = dki_sub
      else:
        dki_vmem_ref[j * sub : (j + 1) * sub, :] = dki_sub

  dqn_scratch[...] = dq_acc[:, :d_nope]
  dqr_scratch[...] = dq_acc[:, d_nope:d_tot]
  if with_kl:
    assert dqi_scratch is not None and dwi_scratch is not None
    dqi_scratch[...] = dqi_acc
    dwi_scratch[...] = dwi_acc
  if return_o:
    assert o_scratch is not None
    o_scratch[...] = o_acc

  @pl.when(last)
  def _():
    dqn_vmem_ref[0] = dqn_scratch[...].astype(dqn_vmem_ref.dtype)
    if has_q_rope_cs:
      assert cs_vmem_ref is not None
      dqr_roped = dqr_scratch[...].astype(dqr_vmem_ref.dtype)
      dqr_vmem_ref[0] = fwd_kernel.apply_complex_rope_vmem(
          dqr_roped, cs_vmem_ref[0], qb, heads, inverse=True
      ).astype(dqr_vmem_ref.dtype)
    else:
      dqr_vmem_ref[0] = dqr_scratch[...].astype(dqr_vmem_ref.dtype)
    if with_kl:
      assert dqi_vmem_ref is not None and dwi_vmem_ref is not None
      assert dqi_scratch is not None and dwi_scratch is not None
      dqi_vmem_ref[0] = dqi_scratch[...].astype(dqi_vmem_ref.dtype)
      dwi_vmem_ref[0] = dwi_scratch[...]
    if return_o:
      assert o_vmem_ref is not None and o_scratch is not None
      o_vmem_ref[0] = o_scratch[...].astype(o_vmem_ref.dtype)


def bwd_staged_joint_kl(
    q_nope_blk: jax.Array,       # [NB, QB * H, D_nope]
    q_rope_blk: jax.Array,       # [NB, QB * H, D_rope]
    staged_joint: jax.Array,     # [cap * SEG, W_pad] u32
    meta: training_meta.UnionMeta,
    lse_blk: jax.Array,          # [NB, QB * H, 1] f32
    delta_blk: jax.Array,        # [NB, QB * H, 1] f32
    do_blk: jax.Array,           # [NB or nb_c, QB * H, D_nope] bf16
    q_idx_qm: jax.Array | None,  # [NB, QB * H_idx, D_idx] (None when with_kl=False)
    w_idx_qm: jax.Array | None,  # [NB, QB * H_idx, 1] f32 (None when with_kl=False)
    lse_q_blk: jax.Array | None, # [NB, QB, 128] f32 (None when with_kl=False)
    *,
    d_nope: int,
    d_rope: int,
    h_idx: int,
    d_idx: int,
    sm_scale: float,
    kl_scale: float,
    subt: int = 1,
    blk_off: int = 0,
    prev: tuple[jax.Array, ...] | None = None,
    dep: jax.Array | None = None,
    pass_staged: bool = False,
    with_kl: bool = True,
    return_o: bool = False,
    local_do: bool = False,
    q_rope_cs_blk: jax.Array | None = None,
    aligned_split: bool = False,
    bwd_mxu_fp8: bool = False,
    vmem_limit_bytes: int | None = None,
    cost_estimate: pl.CostEstimate | None = None,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[Any, ...]:
  """Runs fused SparseMLA + optional Indexer KL backward on one staged chunk."""
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  nb_c = meta.nb
  nb, m_rows, _ = q_nope_blk.shape
  h = m_rows // qb
  m_idx_rows = qb * h_idx
  dlw = dl_row_width(d_nope, d_rope)
  if aligned_split:
    _require(
        d_rope > 0,
        "bwd_staged_joint_kl: aligned_split=True requires d_rope > 0.",
    )
    _, w_pad = fwd_kernel.aligned_split_row_width(
        d_nope, d_rope, d_idx if with_kl else 0
    )
  else:
    _, w_pad = fwd_kernel.packed_row_width(
        d_nope, d_rope + (d_idx if with_kl else 0)
    )
  _require(
      staged_joint.shape == (cap * seg, w_pad),
      f"Expected staged_joint shape ({cap * seg}, {w_pad}), got {staged_joint.shape}.",
  )
  _require(
      m_rows % 8 == 0 and (not with_kl or m_idx_rows % 8 == 0),
      f"m_rows ({m_rows}) and m_idx_rows ({m_idx_rows}) must be multiples of 8.",
  )
  if local_do:
    _require(
        do_blk.shape == (nb_c, m_rows, d_nope),
        f"local_do=True expects do_blk ({nb_c}, {m_rows}, {d_nope}), got {do_blk.shape}.",
    )
  eff_subt = subt if (subt >= 1 and seg % (subt * LANES) == 0) else 1

  blk = lambda s, ns, g: (g[s] + blk_off, 0, 0)
  blk_local = lambda s, ns, g: (g[s], 0, 0)
  do_map = blk_local if local_do else blk

  in_specs: list[Any] = [
      pl.BlockSpec((seg, w_pad), lambda s, ns, g: (s, 0)),
      pl.BlockSpec((None, 1, seg), lambda s, ns, g: (s, 0, 0)),
      pl.BlockSpec((1, m_rows, d_nope), blk),
      pl.BlockSpec((1, m_rows, d_rope), blk),
      pl.BlockSpec((1, m_rows, d_nope), do_map),
      pl.BlockSpec((1, m_rows, 1), blk),
      pl.BlockSpec((1, m_rows, 1), blk),
  ]
  call_args: list[jax.Array] = [
      meta.num_seg.reshape(1),
      meta.seg_group,
      staged_joint,
      meta.x_mem,
      q_nope_blk,
      q_rope_blk,
      do_blk,
      lse_blk,
      delta_blk,
  ]
  if with_kl:
    assert q_idx_qm is not None and w_idx_qm is not None and lse_q_blk is not None
    kl_scale_arr = jnp.full((8, LANES), kl_scale, dtype=jnp.float32)
    in_specs.extend([
        pl.BlockSpec((1, m_idx_rows, d_idx), blk),
        pl.BlockSpec((1, m_idx_rows, 1), blk),
        pl.BlockSpec((1, qb, LANES), blk),
        pl.BlockSpec((8, LANES), lambda *_: (0, 0)),
    ])
    call_args.extend([
        q_idx_qm,
        w_idx_qm,
        lse_q_blk.astype(jnp.float32),
        kl_scale_arr,
    ])
  has_q_rope_cs = q_rope_cs_blk is not None
  if has_q_rope_cs:
    assert q_rope_cs_blk is not None
    _require(
        d_rope > 0 and (2 * d_rope) % LANES == 0,
        f"bwd_staged_joint_kl: q_rope_cs_blk requires (2 * d_rope) % {LANES}"
        f" == 0, got d_rope={d_rope}.",
    )
    in_specs.append(pl.BlockSpec((1, qb, 2 * d_rope), blk))
    call_args.append(q_rope_cs_blk)

  out_specs: list[Any] = [
      pl.BlockSpec((1, m_rows, d_nope), blk),
      pl.BlockSpec((1, m_rows, d_rope), blk),
      pl.BlockSpec((seg, dlw), lambda s, ns, g: (s, 0)),
  ]
  out_shape: list[jax.ShapeDtypeStruct] = [
      jax.ShapeDtypeStruct((nb, m_rows, d_nope), q_nope_blk.dtype),
      jax.ShapeDtypeStruct((nb, m_rows, d_rope), q_rope_blk.dtype),
      jax.ShapeDtypeStruct((cap * seg, dlw), jnp.float32),
  ]
  if with_kl:
    assert q_idx_qm is not None
    out_specs.extend([
        pl.BlockSpec((1, m_idx_rows, d_idx), blk),
        pl.BlockSpec((1, m_idx_rows, 1), blk),
        pl.BlockSpec((seg, d_idx), lambda s, ns, g: (s, 0)),
    ])
    out_shape.extend([
        jax.ShapeDtypeStruct((nb, m_idx_rows, d_idx), q_idx_qm.dtype),
        jax.ShapeDtypeStruct((nb, m_idx_rows, 1), jnp.float32),
        jax.ShapeDtypeStruct((cap * seg, d_idx), jnp.float32),
    ])
  o_out_idx = len(out_shape) if return_o else -1
  if return_o:
    out_specs.append(pl.BlockSpec((1, m_rows, d_nope), blk_local))
    out_shape.append(
        jax.ShapeDtypeStruct((nb_c, m_rows, d_nope), q_nope_blk.dtype)
    )

  n_in = _NUM_SCALAR_PREFETCH + len(in_specs)
  n_out = len(out_shape)
  extra: list[jax.Array] = []
  aliases: dict[int, int] = {}
  if prev is not None:
    if with_kl:
      _require(len(prev) == 4, f"Expected 4-tuple prev with with_kl=True, got {len(prev)}.")
      in_specs.extend([pl.BlockSpec(memory_space=pl.ANY)] * 4)
      aliases[n_in + 0] = 0
      aliases[n_in + 1] = 1
      aliases[n_in + 2] = 3
      aliases[n_in + 3] = 4
    else:
      _require(len(prev) == 2, f"Expected 2-tuple prev with with_kl=False, got {len(prev)}.")
      in_specs.extend([pl.BlockSpec(memory_space=pl.ANY)] * 2)
      aliases[n_in + 0] = 0
      aliases[n_in + 1] = 1
    extra.extend(list(prev))
  if dep is not None:
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    extra.append(dep)
  if pass_staged:
    out_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    out_shape.append(
        jax.ShapeDtypeStruct(staged_joint.shape, staged_joint.dtype)
    )
    aliases[_NUM_SCALAR_PREFETCH] = n_out

  scratch_shapes: list[Any] = [
      pltpu.VMEM((m_rows, d_nope), jnp.float32),
      pltpu.VMEM((m_rows, d_rope), jnp.float32),
  ]
  if with_kl:
    scratch_shapes.extend([
        pltpu.VMEM((m_idx_rows, d_idx), jnp.float32),
        pltpu.VMEM((m_idx_rows, 1), jnp.float32),
    ])
  if return_o:
    scratch_shapes.append(pltpu.VMEM((m_rows, d_nope), jnp.float32))

  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NUM_SCALAR_PREFETCH,
      grid=(meta.num_seg,),
      in_specs=in_specs,
      out_specs=out_specs,
      scratch_shapes=scratch_shapes,
  )
  n_x = len(extra)
  n_p = 1 if pass_staged else 0
  kern0 = functools.partial(
      _bwd_staged_joint_kl_kernel,
      seg=seg,
      heads=h,
      d_nope=d_nope,
      d_rope=d_rope,
      h_idx=h_idx,
      d_idx=d_idx,
      cap=cap,
      sm_scale=sm_scale,
      subt=eff_subt,
      with_kl=with_kl,
      return_o=return_o,
      has_q_rope_cs=has_q_rope_cs,
      aligned_split=aligned_split,
      use_unpack_elem=not interpret,
      bwd_mxu_fp8=bwd_mxu_fp8,
  )

  def _kern(*refs: Any) -> None:
    outs_ = refs[n_in + n_x : n_in + n_x + n_out]
    scratch = refs[n_in + n_x + n_out + n_p :]
    kern0(*refs[:n_in], *outs_, *scratch)

  vmem_limit = (
      fwd_kernel.default_vmem_limit_bytes()
      if vmem_limit_bytes is None
      else vmem_limit_bytes
  )
  eff_cost = (
      fwd_kernel.estimate_tc_cost(
          cap, us_per_seg=DEFAULT_BWD_US_PER_SEG + (10.0 if with_kl else 0.0)
      )
      if cost_estimate is None
      else cost_estimate
  )
  outs = pl.pallas_call(
      _kern,
      grid_spec=grid_spec,
      out_shape=out_shape,
      input_output_aliases=aliases,
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,),
          vmem_limit_bytes=vmem_limit,
          disable_bounds_checks=not debug_checks,
      ),
      interpret=interpret,
      name=(
          "sparse_mla_bwd_staged_joint_kl"
          if with_kl
          else "sparse_mla_bwd_staged_nokl"
      )
      + ("_aligned" if aligned_split else "")
      + ("_fp8" if bwd_mxu_fp8 else ""),
      cost_estimate=eff_cost,
  )(*call_args, *extra)
  dq_pair = (outs[0], outs[1])
  dl_out = outs[2]
  if with_kl:
    dqi_out, dwi_out, dki_out = outs[3], outs[4], outs[5]
  else:
    dqi_out = dwi_out = dki_out = None
  if return_o:
    o_out = outs[o_out_idx]
    if pass_staged:
      return dq_pair, dl_out, dqi_out, dwi_out, dki_out, o_out, outs[n_out]
    return dq_pair, dl_out, dqi_out, dwi_out, dki_out, o_out
  if pass_staged:
    return dq_pair, dl_out, dqi_out, dwi_out, dki_out, outs[n_out]
  return dq_pair, dl_out, dqi_out, dwi_out, dki_out



# -----------------------------------------------------------------------------
# Block-Shared 2-Pass In-VMEM Joint SparseMLA + Indexer KL Backward Kernel
# (Computes exact per-token lse_q in VMEM over static K keys with ZERO forward
# lse_q overhead, ZERO extra SparseCore gather, and ZERO Pass-2 logit recompute).
# -----------------------------------------------------------------------------


def _bwd_staged_block_shared_joint_kl_kernel(
    *refs: Any,
    n_sub: int,
    sub: int,
    heads: int,
    qb: int,
    qb_pad: int,
    d_nope: int,
    d_rope: int,
    h_idx: int,
    d_idx: int,
    sm_scale: float,
    py_unroll: bool = True,
    with_kl: bool = True,
    return_o: bool = False,
    has_q_rope_cs: bool = False,
    bwd_mxu_fp8: bool = False,
) -> None:
  """Two-pass in-VMEM Block-Shared SparseMLA + optional per-token KL backward."""
  it = iter(refs)
  rows_vmem_ref = next(it)
  mem_vmem_ref = next(it)
  qc_vmem_ref = next(it)
  qpe_vmem_ref = next(it)
  do_vmem_ref = next(it)
  lse_vmem_ref = next(it)
  delta_vmem_ref = next(it)
  if with_kl:
    qi_vmem_ref = next(it)
    wi_vmem_ref = next(it)
    klsc_vmem_ref = next(it)
  else:
    qi_vmem_ref = wi_vmem_ref = klsc_vmem_ref = None
  cs_vmem_ref = next(it) if has_q_rope_cs else None
  dqn_vmem_ref = next(it)
  dqr_vmem_ref = next(it)
  dl_vmem_ref = next(it)
  if with_kl:
    dqi_vmem_ref = next(it)
    dwi_vmem_ref = next(it)
    dki_vmem_ref = next(it)
  else:
    dqi_vmem_ref = dwi_vmem_ref = dki_vmem_ref = None
  o_vmem_ref = next(it) if return_o else None
  dq_scratch = next(it)
  if with_kl:
    dqi_scratch = next(it)
    dwi_scratch = next(it)
    teacher_scratch = next(it)
    score_scratch = next(it)
    logits_scratch = next(it)
    mq_scratch = next(it)
    lq_scratch = next(it)
  else:
    dqi_scratch = dwi_scratch = teacher_scratch = score_scratch = None
    logits_scratch = mq_scratch = lq_scratch = None
  o_scratch = next(it) if return_o else None

  m_idx_rows = qb * h_idx
  d_tot = d_nope + d_rope
  dlw = dl_vmem_ref.shape[2]
  hnr = (d_nope + d_rope) // 2
  hi_idx = d_idx // 2

  qc_bf16 = qc_vmem_ref[0].astype(jnp.bfloat16)
  if has_q_rope_cs:
    assert cs_vmem_ref is not None
    qpe_bf16 = fwd_kernel.apply_complex_rope_vmem(
        qpe_vmem_ref[0], cs_vmem_ref[0], qb, heads, inverse=False
    ).astype(jnp.bfloat16)
  else:
    qpe_bf16 = qpe_vmem_ref[0].astype(jnp.bfloat16)
  q_all = jnp.concatenate([qc_bf16, qpe_bf16], axis=1)
  do = do_vmem_ref[0]
  if bwd_mxu_fp8:
    q_c_f8, s_q_c = _q_fp8_e4m3_scalar(qc_bf16)
    do_f8, s_do = _q_fp8_e4m3_scalar(do)
  else:
    q_c_f8 = s_q_c = do_f8 = s_do = None
  lse_log2 = safe_lse(lse_vmem_ref[0]) * jnp.float32(_LOG2E)
  delta = delta_vmem_ref[0]
  if with_kl:
    assert qi_vmem_ref is not None and wi_vmem_ref is not None and klsc_vmem_ref is not None
    qi_f = qi_vmem_ref[0]
    wi_f = wi_vmem_ref[0]
    qi_prec = (
        jax.lax.Precision.HIGHEST if qi_f.dtype == jnp.float32 else None
    )
    kl_scale = klsc_vmem_ref[0:1, 0:1]
  else:
    qi_f = wi_f = qi_prec = kl_scale = None

  sm_scale_log2 = jnp.float32(sm_scale * _LOG2E)
  inv_heads = jnp.float32(1.0 / float(heads))
  r_iota = jax.lax.broadcasted_iota(jnp.int32, (qb, sub), 0)

  dq_scratch[...] = jnp.zeros_like(dq_scratch)
  if return_o:
    assert o_scratch is not None
    o_scratch[...] = jnp.zeros_like(o_scratch)
  if with_kl:
    assert dqi_scratch is not None and dwi_scratch is not None
    assert mq_scratch is not None and lq_scratch is not None
    dqi_scratch[...] = jnp.zeros_like(dqi_scratch)
    dwi_scratch[...] = jnp.zeros_like(dwi_scratch)
    mq_scratch[...] = jnp.full((qb_pad, LANES), jnp.float32(NEG_INF), jnp.float32)
    lq_scratch[...] = jnp.zeros((qb_pad, LANES), jnp.float32)

  # --- Pass 1: SparseMLA bwd (fused 576-dim MXU) + optional Indexer logits/score + online lse_q ---
  def _pass1_body(j, _):
    rows_tile = rows_vmem_ref[j]
    bits_sub = mem_vmem_ref[j]
    if with_kl:
      lat_nope, lat_rope, k_idx_bf16 = (
          fwd_kernel.unpack_latent_with_indexer_tile(
              rows_tile, d_nope, d_rope, d_idx
          )
      )
    else:
      lat_nope, lat_rope = fwd_kernel.unpack_latent_split_tile(
          rows_tile, d_nope, d_rope
      )
      k_idx_bf16 = None
    lat_all = jnp.concatenate([lat_nope, lat_rope], axis=1)
    shifted = jnp.right_shift(jnp.broadcast_to(bits_sub, (qb, sub)), r_iota)
    sel_sub = jnp.bitwise_and(shifted, jnp.int32(1)) == jnp.int32(1)
    bias = jnp.where(sel_sub, jnp.float32(0.0), jnp.float32(NEG_INF))

    z = fwd_kernel.dot_nt(q_all, lat_all)
    p = jnp.exp2(
        fwd_kernel.add_bias(z * sm_scale_log2, bias, heads) - lse_log2
    )

    if bwd_mxu_fp8:
      assert (
          q_c_f8 is not None
          and s_q_c is not None
          and do_f8 is not None
          and s_do is not None
      )
      c_f8, s_c = _q_fp8_e4m3_scalar(lat_nope)
      dp = fwd_kernel.dot_nt(do_f8, c_f8) * (s_do * s_c)
      ds = p * (dp - delta)
      if sm_scale != 1.0:
        ds = ds * jnp.float32(sm_scale)
      p_f8 = (p * jnp.float32(_F8_P_SCALE)).astype(jnp.float8_e4m3fn)
      inv_f8 = jnp.float32(_F8_P_INV_SCALE)
      ds_f8, s_ds = _q_fp8_e4m3_scalar(ds)
      dsb = ds.astype(jnp.bfloat16)
      if return_o:
        assert o_scratch is not None
        o_scratch[...] = o_scratch[...] + fwd_kernel.dot_nn(p_f8, c_f8) * (
            s_c * inv_f8
        )
      dq_nope_inc = fwd_kernel.dot_nn(ds_f8, c_f8) * (s_ds * s_c)
      dq_rope_inc = fwd_kernel.dot_nn(dsb, lat_rope)
      dq_scratch[...] = dq_scratch[...] + jnp.concatenate(
          [dq_nope_inc, dq_rope_inc], axis=1
      )
      dl_nope = (
          _dot_tn(ds_f8, q_c_f8) * (s_ds * s_q_c)
          + _dot_tn(p_f8, do_f8) * (s_do * inv_f8)
      )
      dl_rope = _dot_tn(dsb, qpe_bf16)
    else:
      dp = fwd_kernel.dot_nt(do, lat_nope)
      ds = p * (dp - delta)
      if sm_scale != 1.0:
        ds = ds * jnp.float32(sm_scale)
      dsb = ds.astype(jnp.bfloat16)
      pb = p.astype(jnp.bfloat16)
      if return_o:
        assert o_scratch is not None
        o_scratch[...] = o_scratch[...] + fwd_kernel.dot_nn(pb, lat_nope)
      dq_scratch[...] = dq_scratch[...] + fwd_kernel.dot_nn(dsb, lat_all)
      dl_q = _dot_tn(dsb, q_all)
      dl_nope = dl_q[:, :d_nope] + _dot_tn(pb, do)
      dl_rope = dl_q[:, d_nope:d_tot]
    parts = [dl_nope, dl_rope]
    if dlw > d_tot:
      parts.append(jnp.zeros((sub, dlw - d_tot), jnp.float32))
    dl_vmem_ref[j] = jnp.concatenate(parts, axis=1)

    if with_kl:
      assert k_idx_bf16 is not None
      assert teacher_scratch is not None and score_scratch is not None
      assert logits_scratch is not None and mq_scratch is not None and lq_scratch is not None
      teacher_sub = jnp.sum(p.reshape(qb, heads, sub), axis=1) * inv_heads
      # Indexer logits & score (saved in VMEM so Pass 2 avoids recomputing them).
      k_idx_sub = k_idx_bf16.astype(qi_f.dtype)
      idx_logits = jax.lax.dot_general(
          qi_f,
          k_idx_sub,
          (((1,), (1,)), ((), ())),
          precision=qi_prec,
          preferred_element_type=jnp.float32,
      )  # [m_idx_rows, sub]
      logits_scratch[j] = idx_logits
      relu = jnp.maximum(idx_logits, jnp.float32(0.0))
      score_sub = jnp.sum(
          (relu * wi_f).reshape(qb, h_idx, sub), axis=1
      )  # [qb, sub]

      if qb_pad > qb:
        t_pad = jnp.pad(teacher_sub, ((0, qb_pad - qb), (0, 0)))
        s_pad = jnp.pad(
            score_sub,
            ((0, qb_pad - qb), (0, 0)),
            constant_values=jnp.float32(NEG_INF),
        )
      else:
        t_pad = teacher_sub
        s_pad = score_sub
      teacher_scratch[j] = t_pad
      score_scratch[j] = s_pad

      # Exact online logsumexp across valid keys in this sub-tile.
      sc_m = jnp.where(sel_sub, score_sub, jnp.float32(NEG_INF))
      rmax = jnp.max(sc_m, axis=1, keepdims=True)  # [qb, 1]
      if qb_pad > qb:
        rmax_p = jnp.pad(
            rmax, ((0, qb_pad - qb), (0, 0)), constant_values=jnp.float32(NEG_INF)
        )
      else:
        rmax_p = rmax
      m_prev = mq_scratch[...][:, :1]
      m_new = jnp.maximum(m_prev, rmax_p)
      m_safe = jnp.where(
          m_new > jnp.float32(NEG_INF), m_new, jnp.float32(0.0)
      )
      alpha = jnp.where(
          m_prev > jnp.float32(NEG_INF),
          jnp.exp2((m_prev - m_safe) * jnp.float32(_LOG2E)),
          jnp.float32(0.0),
      )
      ex = jnp.where(
          sel_sub,
          jnp.exp2(
              jnp.where(
                  sel_sub,
                  (score_sub - m_safe[:qb, :]) * jnp.float32(_LOG2E),
                  jnp.float32(0.0),
              )
          ),
          jnp.float32(0.0),
      )
      esum = jnp.sum(ex, axis=1, keepdims=True)
      esum_p = (
          jnp.pad(esum, ((0, qb_pad - qb), (0, 0))) if qb_pad > qb else esum
      )
      l_new = alpha * lq_scratch[...][:, :1] + esum_p
      mq_scratch[...] = jnp.broadcast_to(m_new, (qb_pad, LANES))
      lq_scratch[...] = jnp.broadcast_to(l_new, (qb_pad, LANES))
    return None

  if py_unroll:
    for j in range(n_sub):
      _pass1_body(j, None)
  else:
    jax.lax.fori_loop(0, n_sub, _pass1_body, None)

  if with_kl:
    assert mq_scratch is not None and lq_scratch is not None
    assert teacher_scratch is not None and score_scratch is not None and logits_scratch is not None
    assert dqi_scratch is not None and dwi_scratch is not None
    assert dqi_vmem_ref is not None and dwi_vmem_ref is not None and dki_vmem_ref is not None
    # Finalize exact per-token lse_q [qb, 1] with isfinite guard.
    m_fin = mq_scratch[...][:qb, :1]
    l_fin = lq_scratch[...][:qb, :1]
    has_any = (l_fin > jnp.float32(0.0)) & (m_fin > jnp.float32(NEG_INF))
    lse_q = jnp.where(
        has_any,
        m_fin + jnp.log(jnp.where(has_any, l_fin, jnp.float32(1.0))),
        jnp.float32(-jnp.inf),
    )
    lseq_log2 = jnp.where(
        jnp.isfinite(lse_q), lse_q * jnp.float32(_LOG2E), jnp.float32(0.0)
    )

    # --- Pass 2: Fused Indexer KL bwd (unpacks ONLY k_idx, 5.5x less unpack VPU) ---
    def _pass2_body(j, _):
      rows_tile = rows_vmem_ref[j]
      bits_sub = mem_vmem_ref[j]
      w_idx = rows_tile[:, hnr : hnr + hi_idx]
      lo_i = jax.lax.bitcast_convert_type(
          jnp.left_shift(w_idx, jnp.uint32(16)), jnp.float32
      ).astype(jnp.bfloat16)
      hi_i = jax.lax.bitcast_convert_type(
          jnp.bitwise_and(w_idx, jnp.uint32(0xFFFF0000)), jnp.float32
      ).astype(jnp.bfloat16)
      k_idx_bf16 = jnp.concatenate([lo_i, hi_i], axis=1)
      k_idx_sub = k_idx_bf16.astype(qi_f.dtype)
      shifted = jnp.right_shift(jnp.broadcast_to(bits_sub, (qb, sub)), r_iota)
      sel_sub = jnp.bitwise_and(shifted, jnp.int32(1)) == jnp.int32(1)

      teacher_sub = teacher_scratch[j][:qb, :]
      score_sub = score_scratch[j][:qb, :]
      idx_logits = logits_scratch[j]
      pos = idx_logits > jnp.float32(0.0)
      relu = jnp.where(pos, idx_logits, jnp.float32(0.0))

      q_prob_sub = jnp.where(
          sel_sub,
          jnp.exp2(
              jnp.where(
                  sel_sub,
                  score_sub * jnp.float32(_LOG2E) - lseq_log2,
                  jnp.float32(0.0),
              )
          ),
          jnp.float32(0.0),
      )
      gs_sub = jnp.where(
          sel_sub, kl_scale * (q_prob_sub - teacher_sub), jnp.float32(0.0)
      )
      gs_qm = jnp.broadcast_to(gs_sub[:, None, :], (qb, h_idx, sub)).reshape(
          m_idx_rows, sub
      )
      dwi_scratch[...] = dwi_scratch[...] + jnp.sum(
          relu * gs_qm, axis=1, keepdims=True
      )
      dlogits = jnp.where(pos, gs_qm * wi_f, jnp.float32(0.0)).astype(
          qi_f.dtype
      )
      dqi_scratch[...] = dqi_scratch[...] + jax.lax.dot_general(
          dlogits,
          k_idx_sub,
          (((1,), (0,)), ((), ())),
          precision=qi_prec,
          preferred_element_type=jnp.float32,
      )
      dki_vmem_ref[j] = jax.lax.dot_general(
          dlogits,
          qi_f,
          (((0,), (0,)), ((), ())),
          precision=qi_prec,
          preferred_element_type=jnp.float32,
      )
      return None

    if py_unroll:
      for j in range(n_sub):
        _pass2_body(j, None)
    else:
      jax.lax.fori_loop(0, n_sub, _pass2_body, None)

    dqi_vmem_ref[0] = dqi_scratch[...].astype(dqi_vmem_ref.dtype)
    dwi_vmem_ref[0] = dwi_scratch[...]

  dq_fin = dq_scratch[...]
  dqn_vmem_ref[0] = dq_fin[:, :d_nope].astype(dqn_vmem_ref.dtype)
  if has_q_rope_cs:
    assert cs_vmem_ref is not None
    dqr_roped = dq_fin[:, d_nope:d_tot].astype(dqr_vmem_ref.dtype)
    dqr_vmem_ref[0] = fwd_kernel.apply_complex_rope_vmem(
        dqr_roped, cs_vmem_ref[0], qb, heads, inverse=True
    ).astype(dqr_vmem_ref.dtype)
  else:
    dqr_vmem_ref[0] = dq_fin[:, d_nope:d_tot].astype(dqr_vmem_ref.dtype)
  if return_o:
    assert o_vmem_ref is not None and o_scratch is not None
    o_vmem_ref[0] = o_scratch[...].astype(o_vmem_ref.dtype)


def bwd_staged_block_shared_joint_kl(
    q_nope_blk: jax.Array,       # [NB, QB * H, D_nope]
    q_rope_blk: jax.Array,       # [NB, QB * H, D_rope]
    staged_joint: jax.Array,     # [cap * SEG, W_pad] u32
    meta: training_meta.UnionMeta,
    lse_blk: jax.Array,          # [NB, QB * H, 1] f32
    delta_blk: jax.Array,        # [NB, QB * H, 1] f32
    do_blk: jax.Array,           # [NB or nb_c, QB * H, D_nope] bf16
    q_idx_qm: jax.Array | None,  # [NB, QB * H_idx, D_idx] (None when with_kl=False)
    w_idx_qm: jax.Array | None,  # [NB, QB * H_idx, 1] f32 (None when with_kl=False)
    *,
    d_nope: int,
    d_rope: int,
    h_idx: int,
    d_idx: int,
    sm_scale: float,
    kl_scale: float,
    subt: int = 2,
    blk_off: int = 0,
    prev: tuple[jax.Array, ...] | None = None,
    dep: jax.Array | None = None,
    pass_staged: bool = False,
    with_kl: bool = True,
    return_o: bool = False,
    local_do: bool = False,
    q_rope_cs_blk: jax.Array | None = None,
    bwd_mxu_fp8: bool = False,
    vmem_limit_bytes: int | None = None,
    cost_estimate: pl.CostEstimate | None = None,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[Any, ...]:
  """Runs 2-pass in-VMEM Block-Shared SparseMLA + optional Indexer KL backward."""
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  nb_c = meta.nb
  _require(
      cap % nb_c == 0,
      f"bwd_staged_block_shared_joint_kl requires static cap ({cap}) divisible"
      f" by nb_c ({nb_c}).",
  )
  segs_per_blk = cap // nb_c
  k_pad = segs_per_blk * seg
  nb, m_rows, _ = q_nope_blk.shape
  h = m_rows // qb
  m_idx_rows = qb * h_idx
  qb_pad = max(8, qb)
  dlw = dl_row_width(d_nope, d_rope)
  _, w_pad = fwd_kernel.packed_row_width(
      d_nope, d_rope + (d_idx if with_kl else 0)
  )
  _require(
      staged_joint.shape == (cap * seg, w_pad),
      f"Expected staged_joint shape ({cap * seg}, {w_pad}), got"
      f" {staged_joint.shape}.",
  )
  _require(
      m_rows % 8 == 0 and (not with_kl or m_idx_rows % 8 == 0),
      f"m_rows ({m_rows}) and m_idx_rows ({m_idx_rows}) must be multiples of 8.",
  )
  if local_do:
    _require(
        do_blk.shape == (nb_c, m_rows, d_nope),
        f"local_do=True expects do_blk ({nb_c}, {m_rows}, {d_nope}), got {do_blk.shape}.",
    )
  eff_subt = subt if (subt >= 1 and seg % (subt * LANES) == 0) else 1
  if not interpret and eff_subt == 1 and k_pad % 1024 == 0 and m_rows <= 512:
    sub = 1024
  else:
    sub = seg // eff_subt
  n_sub = k_pad // sub
  py_unroll = (not interpret) and (n_sub <= 4)

  # Zero-copy major-dim views: [nb_c, n_sub, sub, ...] and [nb_c, n_sub, 1, sub].
  staged_4d = staged_joint.reshape(nb_c, n_sub, sub, w_pad)
  mem_4d = meta.x_mem.reshape(nb_c, n_sub, 1, sub)

  blk = lambda b: (b + blk_off, 0, 0)
  blk_local = lambda b: (b, 0, 0)
  do_map = blk_local if local_do else blk

  in_specs: list[Any] = [
      pl.BlockSpec((None, n_sub, sub, w_pad), lambda b: (b, 0, 0, 0)),
      pl.BlockSpec((None, n_sub, 1, sub), lambda b: (b, 0, 0, 0)),
      pl.BlockSpec((1, m_rows, d_nope), blk),
      pl.BlockSpec((1, m_rows, d_rope), blk),
      pl.BlockSpec((1, m_rows, d_nope), do_map),
      pl.BlockSpec((1, m_rows, 1), blk),
      pl.BlockSpec((1, m_rows, 1), blk),
  ]
  call_args: list[jax.Array] = [
      staged_4d,
      mem_4d,
      q_nope_blk,
      q_rope_blk,
      do_blk,
      lse_blk,
      delta_blk,
  ]
  if with_kl:
    assert q_idx_qm is not None and w_idx_qm is not None
    kl_scale_arr = jnp.full((8, LANES), kl_scale, dtype=jnp.float32)
    in_specs.extend([
        pl.BlockSpec((1, m_idx_rows, d_idx), blk),
        pl.BlockSpec((1, m_idx_rows, 1), blk),
        pl.BlockSpec((8, LANES), lambda _: (0, 0)),
    ])
    call_args.extend([q_idx_qm, w_idx_qm, kl_scale_arr])
  has_q_rope_cs = q_rope_cs_blk is not None
  if has_q_rope_cs:
    assert q_rope_cs_blk is not None
    _require(
        d_rope > 0 and (2 * d_rope) % LANES == 0,
        f"bwd_staged_block_shared_joint_kl: q_rope_cs_blk requires (2 * d_rope)"
        f" % {LANES} == 0, got d_rope={d_rope}.",
    )
    in_specs.append(pl.BlockSpec((1, qb, 2 * d_rope), blk))
    call_args.append(q_rope_cs_blk)

  out_specs: list[Any] = [
      pl.BlockSpec((1, m_rows, d_nope), blk),
      pl.BlockSpec((1, m_rows, d_rope), blk),
      pl.BlockSpec((None, n_sub, sub, dlw), lambda b: (b, 0, 0, 0)),
  ]
  out_shape: list[jax.ShapeDtypeStruct] = [
      jax.ShapeDtypeStruct((nb, m_rows, d_nope), q_nope_blk.dtype),
      jax.ShapeDtypeStruct((nb, m_rows, d_rope), q_rope_blk.dtype),
      jax.ShapeDtypeStruct((nb_c, n_sub, sub, dlw), jnp.float32),
  ]
  if with_kl:
    assert q_idx_qm is not None
    out_specs.extend([
        pl.BlockSpec((1, m_idx_rows, d_idx), blk),
        pl.BlockSpec((1, m_idx_rows, 1), blk),
        pl.BlockSpec((None, n_sub, sub, d_idx), lambda b: (b, 0, 0, 0)),
    ])
    out_shape.extend([
        jax.ShapeDtypeStruct((nb, m_idx_rows, d_idx), q_idx_qm.dtype),
        jax.ShapeDtypeStruct((nb, m_idx_rows, 1), jnp.float32),
        jax.ShapeDtypeStruct((nb_c, n_sub, sub, d_idx), jnp.float32),
    ])
  o_out_idx = len(out_shape) if return_o else -1
  if return_o:
    out_specs.append(pl.BlockSpec((1, m_rows, d_nope), blk_local))
    out_shape.append(
        jax.ShapeDtypeStruct((nb_c, m_rows, d_nope), q_nope_blk.dtype)
    )

  n_in = len(in_specs)
  n_out = len(out_shape)
  extra: list[jax.Array] = []
  aliases: dict[int, int] = {}
  if prev is not None:
    if with_kl:
      _require(len(prev) == 4, f"Expected 4-tuple prev with with_kl=True, got {len(prev)}.")
      in_specs.extend([pl.BlockSpec(memory_space=pl.ANY)] * 4)
      aliases[n_in + 0] = 0
      aliases[n_in + 1] = 1
      aliases[n_in + 2] = 3
      aliases[n_in + 3] = 4
    else:
      _require(len(prev) == 2, f"Expected 2-tuple prev with with_kl=False, got {len(prev)}.")
      in_specs.extend([pl.BlockSpec(memory_space=pl.ANY)] * 2)
      aliases[n_in + 0] = 0
      aliases[n_in + 1] = 1
    extra.extend(list(prev))
  if dep is not None:
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    extra.append(dep)
  if pass_staged:
    out_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    out_shape.append(
        jax.ShapeDtypeStruct(staged_4d.shape, staged_4d.dtype)
    )
    aliases[0] = n_out

  scratch_shapes: list[Any] = [
      pltpu.VMEM((m_rows, d_nope + d_rope), jnp.float32),
  ]
  if with_kl:
    scratch_shapes.extend([
        pltpu.VMEM((m_idx_rows, d_idx), jnp.float32),
        pltpu.VMEM((m_idx_rows, 1), jnp.float32),
        pltpu.VMEM((n_sub, qb_pad, sub), jnp.float32),
        pltpu.VMEM((n_sub, qb_pad, sub), jnp.float32),
        pltpu.VMEM((n_sub, m_idx_rows, sub), jnp.float32),
        pltpu.VMEM((qb_pad, LANES), jnp.float32),
        pltpu.VMEM((qb_pad, LANES), jnp.float32),
    ])
  if return_o:
    scratch_shapes.append(pltpu.VMEM((m_rows, d_nope), jnp.float32))

  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=0,
      grid=(nb_c,),
      in_specs=in_specs,
      out_specs=out_specs,
      scratch_shapes=scratch_shapes,
  )
  n_x = len(extra)
  n_p = 1 if pass_staged else 0
  kern0 = functools.partial(
      _bwd_staged_block_shared_joint_kl_kernel,
      n_sub=n_sub,
      sub=sub,
      heads=h,
      qb=qb,
      qb_pad=qb_pad,
      d_nope=d_nope,
      d_rope=d_rope,
      h_idx=h_idx,
      d_idx=d_idx,
      sm_scale=sm_scale,
      py_unroll=py_unroll,
      with_kl=with_kl,
      return_o=return_o,
      has_q_rope_cs=has_q_rope_cs,
      bwd_mxu_fp8=bwd_mxu_fp8,
  )

  def _kern(*refs: Any) -> None:
    outs_ = refs[n_in + n_x : n_in + n_x + n_out]
    scratch = refs[n_in + n_x + n_out + n_p :]
    kern0(*refs[:n_in], *outs_, *scratch)

  vmem_limit = (
      fwd_kernel.default_vmem_limit_bytes()
      if vmem_limit_bytes is None
      else vmem_limit_bytes
  )
  eff_cost = (
      fwd_kernel.estimate_tc_cost(
          cap, us_per_seg=DEFAULT_BWD_US_PER_SEG + (12.0 if with_kl else 0.0)
      )
      if cost_estimate is None
      else cost_estimate
  )
  outs = pl.pallas_call(
      _kern,
      grid_spec=grid_spec,
      out_shape=out_shape,
      input_output_aliases=aliases,
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.PARALLEL,),
          vmem_limit_bytes=vmem_limit,
          disable_bounds_checks=not debug_checks,
      ),
      interpret=interpret,
      name=(
          "sparse_mla_bwd_staged_block_shared_joint_kl"
          if with_kl
          else "sparse_mla_bwd_staged_block_shared_nokl"
      )
      + ("_fp8" if bwd_mxu_fp8 else ""),
      cost_estimate=eff_cost,
  )(*call_args, *extra)
  dq_pair = (outs[0], outs[1])
  dl_flat = outs[2].reshape(cap * seg, dlw)
  if with_kl:
    dqi_out, dwi_out = outs[3], outs[4]
    dki_flat = outs[5].reshape(cap * seg, d_idx)
  else:
    dqi_out = dwi_out = dki_flat = None
  if return_o:
    o_out = outs[o_out_idx]
    if pass_staged:
      return (
          dq_pair,
          dl_flat,
          dqi_out,
          dwi_out,
          dki_flat,
          o_out,
          outs[n_out].reshape(cap * seg, w_pad),
      )
    return dq_pair, dl_flat, dqi_out, dwi_out, dki_flat, o_out
  if pass_staged:
    return (
        dq_pair,
        dl_flat,
        dqi_out,
        dwi_out,
        dki_flat,
        outs[n_out].reshape(cap * seg, w_pad),
    )
  return dq_pair, dl_flat, dqi_out, dwi_out, dki_flat



# -----------------------------------------------------------------------------
# Deterministic dKV scatter-add (XLA fallback + SparseCore fenced / vec).
# -----------------------------------------------------------------------------


def reduce_dl_xla(
    dl: jax.Array,
    rows_idx: jax.Array,
    meta: training_meta.UnionMeta,
    num_keys: int,
    d_tot: int,
) -> jax.Array:
  """Deterministic float32 XLA `segment_sum` fallback for partial `dL` rows."""
  n_live = meta.num_seg * meta.seg
  valid = (jnp.arange(dl.shape[0], dtype=jnp.int32) < n_live) & (
      rows_idx < num_keys
  )
  safe_idx = jnp.where(valid, rows_idx, 0)
  vals = jnp.where(valid[:, None], dl[:, :d_tot], 0.0)
  return jax.ops.segment_sum(vals, safe_idx, num_segments=num_keys)


@dataclasses.dataclass(frozen=True)
class _ScScatterSetup:
  """Validated geometry and host-prepared buffers for SparseCore scatter."""

  row_align: int
  fence_rows: int
  n_in: int
  d: int
  lanes: int
  ncores: int
  nsub: int
  sub_keys: int
  num_tiles: int
  r_pad: int
  r_buf: int
  bnd: jax.Array
  flags: jax.Array
  mesh: Any
  inp_rows: tuple[int, ...]


def _prepare_sc_scatter(
    name: str,
    dls: Sequence[jax.Array],
    keyss: Sequence[jax.Array],
    rngs: Sequence[jax.Array],
    acc: jax.Array,
    *,
    key_tile: int,
    rows_per_desc: int,
    num_sc_cores: int | None,
    extra_lanes: int = 1,
) -> _ScScatterSetup:
  """Validates inputs and prepares shared metadata for SparseCore scatter."""
  sc = pltpu.get_tpu_info().sparse_core
  if sc is None:
    raise NotImplementedError(f"{name} requires a TPU with SparseCore.")
  row_align, fence_rows = _sc_scatter_alignment()
  _require(bool(dls), f"{name}: dls must be non-empty.")
  fwd_kernel.require_scatter_rows(
      name, dls, keyss, rows_per_desc, align=row_align
  )
  n_in = len(dls)
  _require(
      len(rngs) == n_in,
      f"{name}: len(rngs) ({len(rngs)}) != len(dls) ({n_in}).",
  )
  d = dls[0].shape[1]
  _require(
      d > 0 and d % LANES == 0,
      f"{name}: width ({d}) must be a positive multiple of {LANES}.",
  )
  lanes, ncores, nsub = _sc_geometry(num_sc_cores)
  _require(
      key_tile > 0 and key_tile % nsub == 0,
      f"{name}: key_tile ({key_tile}) must be a positive multiple of nsub"
      f" ({nsub}).",
  )
  _require(
      rows_per_desc % lanes == 0,
      f"{name}: rows_per_desc ({rows_per_desc}) must be a multiple of"
      f" {lanes}.",
  )
  sub_keys = key_tile // nsub
  s_pad = acc.shape[0]
  _require(
      s_pad % (key_tile * ncores) == 0
      and acc.shape[1] == d
      and acc.dtype == jnp.float32,
      f"{name}: acc {acc.shape} {acc.dtype} must be f32"
      f" [k * {key_tile * ncores}, {d}].",
  )
  expected_edges = s_pad // sub_keys + 1
  _require(
      all(
          r.ndim == 2 and r.shape[0] == expected_edges and r.shape[1] > 0
          for r in rngs
      ),
      f"{name}: expected 2D rngs with shape ({expected_edges}, NB_c > 0).",
  )
  num_tiles = s_pad // key_tile
  r_pad = fwd_kernel.align_up(max(r.shape[1] for r in rngs), lanes)
  r_buf = r_pad + extra_lanes * lanes
  bnd = jnp.stack(
      [jnp.pad(r, ((0, 0), (0, r_buf - r.shape[1]))) for r in rngs]
  ).reshape(n_in, rngs[0].shape[0], 1, r_buf)
  flags = touched_subtiles(rngs, lanes)
  mesh = plsc.VectorSubcoreMesh(
      num_cores=ncores,
      num_subcores=nsub,
      core_axis_name="core",
      subcore_axis_name="subcore",
  )
  return _ScScatterSetup(
      row_align=row_align,
      fence_rows=fence_rows,
      n_in=n_in,
      d=d,
      lanes=lanes,
      ncores=ncores,
      nsub=nsub,
      sub_keys=sub_keys,
      num_tiles=num_tiles,
      r_pad=r_pad,
      r_buf=r_buf,
      bnd=bnd,
      flags=flags,
      mesh=mesh,
      inp_rows=tuple(dl.shape[0] for dl in dls),
  )


def sc_scatter_add_det_inplace(
    dls: Sequence[jax.Array],
    keyss: Sequence[jax.Array],
    rngs: Sequence[jax.Array],
    acc: jax.Array,
    *,
    key_tile: int = 2048,
    rows_per_desc: int = 16,
    load_slots: int = 4,
    deps: Sequence[jax.Array] = (),
    fence: bool = True,
    num_sc_cores: int | None = None,
    debug_checks: bool = False,
) -> jax.Array:
  """Updates `acc [S_pad, DLW]` in place via deterministic SparseCore add-DMAs.

  With `fence=True` (default), issues a synchronous push-stream fence copy into
  discard rows after each non-empty query block's add-DMA drain so each key's
  partial rows land in exact `(input, block)` order across runs. Pipelines
  partial-row loads up to `load_slots - 1` descriptors ahead across block drains
  and fences while preserving bitwise-identical add order.

  Args:
    dls: Sequence of `[cap * SEG, DLW]` float32 partial `dL` buffers.
    keyss: Sequence of `[cap * SEG]` int32 key indices per partial row.
    rngs: Sequence of `[E + 1, NB_c]` int32 sub-tile range tables.
    acc: `[S_pad, DLW]` float32 accumulator updated in place.
    key_tile: Keys per SparseCore tile (multiple of subcores).
    rows_per_desc: Partial rows loaded per DMA descriptor (multiple of lanes).
    load_slots: Number of partial-row load slots (`>= 2`).
    deps: Optional unread HBM dependency tokens ordering aliased phases.
    fence: Enables per-block push-stream fence for strict determinism.
    num_sc_cores: Optional cap on SparseCores used (`None` uses all cores).
    debug_checks: Enables Mosaic bounds checks when True.

  Returns:
    Updated `acc [S_pad, DLW]` float32 array.
  """
  nbuf = int(load_slots)
  _require(
      nbuf >= 2,
      f"sc_scatter_add_det_inplace: load_slots ({nbuf}) must be >= 2.",
  )
  setup = _prepare_sc_scatter(
      "sc_scatter_add_det_inplace",
      dls,
      keyss,
      rngs,
      acc,
      key_tile=key_tile,
      rows_per_desc=rows_per_desc,
      num_sc_cores=num_sc_cores,
      extra_lanes=1,
  )
  rpd = rows_per_desc
  ahead = nbuf - 1
  n_in = setup.n_in
  n_dep = len(deps)
  lanes = setup.lanes
  ncores = setup.ncores
  nsub = setup.nsub
  sub_keys = setup.sub_keys
  row_align = setup.row_align
  fence_rows = setup.fence_rows
  r_pad = setup.r_pad
  inp_rows = setup.inp_rows

  def kernel(
      # Inputs.
      bnd_hbm_ref,   # [n_in, E+1, 1, r_buf] i32  HBM sub-tile block ranges
      flag_hbm_ref,  # [E, lanes] i32             HBM active sub-tile flags
      *rest,         # keyss, dls, deps, acc_hbm_ref, scratch...
  ) -> None:
    idx_refs = rest[:n_in]
    x_refs = rest[n_in : 2 * n_in]
    tail = rest[2 * n_in + n_dep :]
    acc_hbm, bnd_s, fl_v, buf, iv, lv, shared, lsem, ssem, *fz = tail
    core = jax.lax.axis_index("core")
    sub = jax.lax.axis_index("subcore")

    def sc_add(slot_b: Any) -> Any:
      return pltpu.make_async_copy(
          buf.at[slot_b], shared.at[lv.at[slot_b]], ssem.at[slot_b]
      )

    # Stream state: (lb, lk, lloa, lnch, nl, na, nw) tracking the next load
    # descriptor (block, index, aligned start, block desc count) and cumulative
    # loads issued, adds issued, and adds waited.
    def wait_add(st):
      sc_add(st[6] % nbuf).wait()
      return st[:6] + (st[6] + 1,)

    def bounds(b: jax.Array) -> tuple[jax.Array, jax.Array]:
      return (
          bnd_s[0, 0, pl.ds(b, lanes)][0],
          bnd_s[1, 0, pl.ds(b, lanes)][0],
      )

    def blk(b: jax.Array) -> tuple[jax.Array, jax.Array]:
      lo, hi = bounds(b)
      loa = (lo // row_align) * row_align
      return loa, jnp.where(
          hi > lo, (hi - loa + rpd - 1) // rpd, jnp.int32(0)
      )

    def next_nonempty(b: jax.Array) -> jax.Array:
      return jax.lax.while_loop(
          lambda bb: (bb < r_pad) & (blk(jnp.minimum(bb, r_pad - 1))[1] == 0),
          lambda bb: bb + 1,
          b,
      )

    @pl.loop(0, setup.num_tiles // ncores)
    def _(ti):
      tile = ti * ncores + core
      k0 = tile * key_tile
      my0 = sub * sub_keys
      e = tile * nsub + sub
      pltpu.sync_copy(flag_hbm_ref.at[e], fl_v)

      @pl.when(fl_v[...][0] != 0)
      def _():
        pltpu.sync_copy(
            acc_hbm.at[pl.ds(k0 + my0, sub_keys)],
            shared.at[pl.ds(my0, sub_keys)],
        )
        for inp in range(n_in):
          x_cur, i_cur = x_refs[inp], idx_refs[inp]
          n_rows_i = inp_rows[inp]

          def ld(r0, slot_b, x_cur=x_cur, i_cur=i_cur):
            return (
                pltpu.make_async_copy(
                    x_cur.at[pl.ds(r0, rpd)], buf.at[slot_b], lsem.at[slot_b]
                ),
                pltpu.make_async_copy(
                    i_cur.at[pl.ds(r0, rpd)], iv.at[slot_b], lsem.at[slot_b]
                ),
            )

          pltpu.sync_copy(bnd_hbm_ref.at[inp, e], bnd_s.at[0])
          pltpu.sync_copy(bnd_hbm_ref.at[inp, e + 1], bnd_s.at[1])

          def issue_load(st, ld=ld, n_rows_i=n_rows_i):
            st = jax.lax.while_loop(
                lambda s_: s_[6] <= s_[4] - nbuf, wait_add, st
            )
            lb, lk, lloa, lnch, nl, na, nw = st
            r0_ld, _ = fwd_kernel.desc_rows(
                lloa, lk, rpd, n_rows_i, align=row_align
            )
            for c_ in ld(r0_ld, nl % nbuf):
              c_.start()
            lk = lk + 1
            done_blk = lk >= lnch

            def _advance(_):
              lb_n = next_nonempty(lb + 1)
              loa_n, nch_n = blk(jnp.minimum(lb_n, r_pad - 1))
              return lb_n, jnp.int32(0), loa_n, nch_n

            lb2, lk2, loa2, nch2 = jax.lax.cond(
                done_blk, _advance, lambda _: (lb, lk, lloa, lnch), None
            )
            return (lb2, lk2, loa2, nch2, nl + 1, na, nw)

          def topup(st, issue_load=issue_load):
            return jax.lax.while_loop(
                lambda s_: (s_[4] < s_[5] + ahead) & (s_[0] < r_pad),
                issue_load,
                st,
            )

          lb0 = next_nonempty(jnp.int32(0))
          loa0, nch0 = blk(jnp.minimum(lb0, r_pad - 1))
          z = jnp.int32(0)

          def blk_body(b, st, ld=ld, topup=topup, n_rows_i=n_rows_i):
            lo, hi = bounds(b)
            loa = (lo // row_align) * row_align
            nch = jnp.where(
                hi > lo, (hi - loa + rpd - 1) // rpd, jnp.int32(0)
            )

            def k_body(k, st):
              st = topup(st)
              slot_b = st[5] % nbuf
              r0, logical_start = fwd_kernel.desc_rows(
                  loa, k, rpd, n_rows_i, align=row_align
              )
              for c_ in ld(r0, slot_b):
                c_.wait()
              win_lo = jnp.maximum(lo, logical_start)
              win_hi = jnp.minimum(hi, logical_start + rpd)
              sub_k0 = k0 + my0
              for q_i in range(rpd // lanes):
                rid = r0 + q_i * lanes + jax.lax.iota(jnp.int32, lanes)
                live_r = (rid >= win_lo) & (rid < win_hi)
                key = iv[slot_b, q_i * lanes : (q_i + 1) * lanes]
                in_tile = live_r & (key >= sub_k0) & (key < sub_k0 + sub_keys)
                lv[slot_b, q_i * lanes : (q_i + 1) * lanes] = jnp.where(
                    in_tile,
                    key - k0,
                    key_tile + jax.lax.iota(jnp.int32, lanes),
                )
              sc_add(slot_b).start(add=True)
              return st[:5] + (st[5] + 1, st[6])

            st = jax.lax.fori_loop(0, nch, k_body, st)
            st = topup(st)
            st = jax.lax.while_loop(lambda s_: s_[6] < s_[5], wait_add, st)
            if fence:

              @pl.when(nch > 0)
              def _():
                pltpu.sync_copy(
                    fz[0],
                    shared.at[key_tile : key_tile + fence_rows, :LANES],
                )

            return st

          jax.lax.fori_loop(
              0, r_pad, blk_body, (lb0, z, loa0, nch0, z, z, z)
          )

        pltpu.sync_copy(
            shared.at[pl.ds(my0, sub_keys)],
            acc_hbm.at[pl.ds(k0 + my0, sub_keys)],
        )

  acc_ref = jax.new_ref(acc)
  scratch: list[Any] = [
      pltpu.VMEM((2, 1, setup.r_buf), jnp.int32),
      pltpu.VMEM((lanes,), jnp.int32),
      pltpu.VMEM((nbuf, rpd, setup.d), jnp.float32),
      pltpu.VMEM((nbuf, rpd), jnp.int32),
      pltpu.VMEM((nbuf, rpd), jnp.int32),
      pltpu.VMEM_SHARED((key_tile + lanes, setup.d), jnp.float32),
      pltpu.SemaphoreType.DMA((nbuf,)),
      pltpu.SemaphoreType.DMA((nbuf,)),
  ]
  if fence:
    scratch.append(pltpu.VMEM((fence_rows, LANES), jnp.float32))
  pl.kernel(
      kernel,
      out_type=(),
      mesh=setup.mesh,
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=True,
          disable_bounds_checks=not debug_checks,
      ),
      scratch_types=scratch,
      name="sparse_mla_sc_scatter_add_det_inplace",
  )(setup.bnd, setup.flags, *keyss, *dls, *deps, acc_ref)
  return jax.freeze(acc_ref)


def sc_scatter_add_det_vec(
    dls: Sequence[jax.Array],
    keyss: Sequence[jax.Array],
    rngs: Sequence[jax.Array],
    acc: jax.Array,
    *,
    key_tile: int = 2048,
    rows_per_desc: int = 16,
    deps: Sequence[jax.Array] = (),
    num_sc_cores: int | None = None,
    debug_checks: bool = False,
) -> jax.Array:
  """Updates `acc [S_pad, DLW]` in place via deterministic vector adds."""
  setup = _prepare_sc_scatter(
      "sc_scatter_add_det_vec",
      dls,
      keyss,
      rngs,
      acc,
      key_tile=key_tile,
      rows_per_desc=rows_per_desc,
      num_sc_cores=num_sc_cores,
      extra_lanes=2,
  )
  band = LANES
  rpd = rows_per_desc
  n_in = setup.n_in
  n_dep = len(deps)
  lanes = setup.lanes
  ncores = setup.ncores
  nsub = setup.nsub
  sub_keys = setup.sub_keys
  row_align = setup.row_align
  r_pad = setup.r_pad
  inp_rows = setup.inp_rows
  n_pass = setup.d // band

  def kernel(
      # Inputs.
      bnd_hbm_ref,   # [n_in, E+1, 1, r_buf] i32  HBM sub-tile block ranges
      flag_hbm_ref,  # [E, lanes] i32             HBM active sub-tile flags
      *rest,         # keyss, dls, deps, acc_hbm_ref, scratch...
  ) -> None:
    idx_refs = rest[:n_in]
    x_refs = rest[n_in : 2 * n_in]
    acc_hbm, bnd_s, fl_v, accv, buf, iv, lsem = rest[2 * n_in + n_dep :]
    core = jax.lax.axis_index("core")
    sub = jax.lax.axis_index("subcore")

    @pl.loop(0, setup.num_tiles // ncores)
    def _(ti):
      tile = ti * ncores + core
      k0 = tile * key_tile
      my0 = sub * sub_keys
      e = tile * nsub + sub
      pltpu.sync_copy(flag_hbm_ref.at[e], fl_v)

      @pl.when(fl_v[...][0] != 0)
      def _():
        @pl.loop(0, n_pass)
        def _(ps):
          c0 = pl.multiple_of(ps * band, band)
          pltpu.sync_copy(
              acc_hbm.at[pl.ds(k0 + my0, sub_keys), pl.ds(c0, band)], accv
          )
          for inp in range(n_in):
            x_cur, i_cur = x_refs[inp], idx_refs[inp]
            n_rows_i = inp_rows[inp]

            def ld(r0, slot_b, x_cur=x_cur, i_cur=i_cur, c0=c0):
              return (
                  pltpu.make_async_copy(
                      x_cur.at[pl.ds(r0, rpd), pl.ds(c0, band)],
                      buf.at[slot_b],
                      lsem.at[slot_b, 0],
                  ),
                  pltpu.make_async_copy(
                      i_cur.at[pl.ds(r0, rpd)],
                      iv.at[slot_b, :rpd],
                      lsem.at[slot_b, 1],
                  ),
              )

            pltpu.sync_copy(bnd_hbm_ref.at[inp, e], bnd_s.at[0])
            pltpu.sync_copy(bnd_hbm_ref.at[inp, e + 1], bnd_s.at[1])

            def add_desc(slot_b, r0, logical_start, lo, hi):
              win_lo = jnp.maximum(lo, logical_start)
              win_hi = jnp.minimum(hi, logical_start + rpd)
              q0 = jnp.maximum(win_lo - r0, 0)
              q1 = jnp.minimum(win_hi - r0, rpd)

              def row_body(row, carry):
                sub_k0 = k0 + my0
                key = iv[slot_b, pl.ds(row, lanes)][0]

                @pl.when((key >= sub_k0) & (key < sub_k0 + sub_keys))
                def _():
                  kk = key - sub_k0
                  for c_off in range(0, band, lanes):
                    accv[kk, c_off : c_off + lanes] = (
                        accv[kk, c_off : c_off + lanes]
                        + buf[slot_b, row, c_off : c_off + lanes]
                    )

                return carry

              jax.lax.fori_loop(q0, q1, row_body, 0)

            def range_body(
                lo, hi, lo_n, hi_n, g, pend, ld=ld, add_desc=add_desc,
                n_rows_i=n_rows_i,
            ):
              loa = (lo // row_align) * row_align
              nch = jnp.where(hi > lo, (hi - loa + rpd - 1) // rpd, 0)
              loa_n = (lo_n // row_align) * row_align
              nxt = hi_n > lo_n

              @pl.when((nch > 0) & (pend == 0))
              def _():
                r0_0, _ = fwd_kernel.desc_rows(
                    loa, 0, rpd, n_rows_i, align=row_align
                )
                for c_ in ld(r0_0, g % 2):
                  c_.start()

              def ch_body(k, carry):
                slot_b = (g + k) % 2
                r0, logical_start = fwd_kernel.desc_rows(
                    loa, k, rpd, n_rows_i, align=row_align
                )
                for c_ in ld(r0, slot_b):
                  c_.wait()

                @pl.when(k + 1 < nch)
                def _():
                  r0_n, _ = fwd_kernel.desc_rows(
                      loa, k + 1, rpd, n_rows_i, align=row_align
                  )
                  for c_ in ld(r0_n, (g + k + 1) % 2):
                    c_.start()

                @pl.when((k + 1 == nch) & nxt)
                def _():
                  r0_nxt, _ = fwd_kernel.desc_rows(
                      loa_n, 0, rpd, n_rows_i, align=row_align
                  )
                  for c_ in ld(r0_nxt, (g + k + 1) % 2):
                    c_.start()

                add_desc(slot_b, r0, logical_start, lo, hi)
                return carry

              jax.lax.fori_loop(0, nch, ch_body, 0)
              return g + nch, (nxt & (nch > 0)).astype(jnp.int32)

            def blk_body(bb, carry, range_body=range_body):
              g, pend = carry
              lo = bnd_s[0, 0, pl.ds(bb, lanes)][0]
              hi = bnd_s[1, 0, pl.ds(bb, lanes)][0]
              lo_n = bnd_s[0, 0, pl.ds(bb + 1, lanes)][0]
              hi_n = bnd_s[1, 0, pl.ds(bb + 1, lanes)][0]
              return range_body(lo, hi, lo_n, hi_n, g, pend)

            jax.lax.fori_loop(
                0, r_pad, blk_body, (jnp.int32(0), jnp.int32(0))
            )
          pltpu.sync_copy(
              accv, acc_hbm.at[pl.ds(k0 + my0, sub_keys), pl.ds(c0, band)]
          )

  acc_ref = jax.new_ref(acc)
  pl.kernel(
      kernel,
      out_type=(),
      mesh=setup.mesh,
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=True,
          disable_bounds_checks=not debug_checks,
      ),
      scratch_types=[
          pltpu.VMEM((2, 1, setup.r_buf), jnp.int32),
          pltpu.VMEM((lanes,), jnp.int32),
          pltpu.VMEM((sub_keys, band), jnp.float32),
          pltpu.VMEM((2, rpd, band), jnp.float32),
          pltpu.VMEM((2, rpd + lanes), jnp.int32),
          pltpu.SemaphoreType.DMA((2, 2)),
      ],
      name="sparse_mla_sc_scatter_add_det_vec",
  )(setup.bnd, setup.flags, *keyss, *dls, *deps, acc_ref)
  return jax.freeze(acc_ref)


# -----------------------------------------------------------------------------
# End-to-end single-sequence backward orchestrator.
# -----------------------------------------------------------------------------


def sparse_mla_bwd_single(
    q: jax.Array,
    k_nope: jax.Array,
    k_rope: jax.Array | None,
    topk_indices: jax.Array,
    out: jax.Array,
    lse: jax.Array,
    do: jax.Array,
    *,
    q_rope: jax.Array | None = None,
    attention_sinks: jax.Array | None = None,
    dlse: jax.Array | None = None,
    sm_scale: float = 1.0,
    qb: int,
    seg: int,
    num_chunks: int = 1,
    cap: int | None = None,
    subt_bwd: int = 2,
    gather_chunk: int = 2048,
    gather_streams: int = 4,
    scatter_mode: Literal["fence", "vec"] = "fence",
    scatter_key_tile: int = 2048,
    scatter_rows_per_desc: int = 16,
    scatter_load_slots: int | None = None,
    inflight: int = 2,
    use_gather_slots: bool = True,
    use_bitonic_meta: bool = False,
    use_sc_compact: bool = False,
    use_sparse_core: bool | None = None,
    aligned_split_bwd: bool = False,
    bwd_mxu_fp8: bool = False,
    vmem_limit_bytes: int | None = None,
    meta: fwd_kernel.TrainingMeta | None = None,
    max_unique_keys: int | None = None,
    check_overflow: bool = True,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[
    jax.Array,
    jax.Array | None,
    jax.Array,
    jax.Array | None,
    jax.Array | None,
]:
  """Computes SparseMLA backward gradients (float32 dsinks) for one sequence.

  Args:
    q: `[T, H, D_tot]` unified query or `[T, H, D_nope]` with split `q_rope` or
      `k_rope=None`.
    k_nope: `[S, D_nope]` latent KV (also values).
    k_rope: Optional `[S, D_rope]` RoPE keys (`None` sets `D_rope = 0`).
    topk_indices: `[T, K]` int32 selected key indices.
    out: Forward attention output `[T, H, D_nope]`.
    lse: Saved forward log-sum-exp `[T, H]`.
    do: Output cotangent `[T, H, D_nope]`.
    q_rope: Optional `[T, H, D_rope]` split RoPE query.
    attention_sinks: Optional `[H]` per-head sink logits.
    dlse: Optional `[T, H]` cotangent on `lse` (folded into
      `delta = rowsum(dO * O) - dLSE` for SWA / online-softmax merging).
    sm_scale: Logit scale factor.
    qb: Queries per block (`<= 32`).
    seg: Union slots per segment (multiple of 128).
    num_chunks: Number of query chunks dividing `T // qb`.
    cap: Optional static segment capacity per chunk (`None` uses worst-case).
    subt_bwd: Backward sub-tiles per segment (`1` or divisor of `seg // 128`).
    gather_chunk: Rows gathered per SparseCore subcore chunk.
    gather_streams: Number of concurrent indirect gather streams (`1..4`).
    scatter_mode: Deterministic SparseCore scatter kernel (`"fence"` or
      `"vec"`).
    scatter_key_tile: Keys per SparseCore scatter tile.
    scatter_rows_per_desc: Partial rows per scatter DMA descriptor.
    scatter_load_slots: Partial-row load slots for `"fence"` scatter (`>= 2`;
      `None` selects `4` when it fits SparseCore tile memory, else `2`).
    inflight: Maximum in-flight gather buffers (`0` disables gating).
    use_gather_slots: Aliases rotating gather buffers when
      `num_chunks > inflight > 0`.
    use_bitonic_meta: Uses Pallas bitonic merge when eligible (requires
      pre-sorted ascending rows with invalid tail).
    use_sparse_core: Optional SparseCore override (`None` auto-detects).
    vmem_limit_bytes: Optional VMEM cap override.
    meta: Optional precomputed `TrainingMeta` to reuse across forward/backward
      or inspect overflow without `checkify`.
    check_overflow: Emits `checkify.debug_check` when `meta.cap is not None`.
    debug_checks: Enables Mosaic bounds checks when True.
    interpret: Runs Pallas kernels in HLO interpret mode off-TPU.

  Returns:
    `(dq, dq_rope, dk_nope, dk_rope, dsinks)` where `dsinks` is kept in float32
    (or `None`) for batched float32 accumulation and `dk_rope` is `None` when
    `k_rope` is `None`.
  """
  _require(
      scatter_mode in ("fence", "vec"),
      f"Unsupported scatter_mode: {scatter_mode!r}. Expected 'fence' or 'vec'.",
  )
  t, h, _ = q.shape
  s, d_nope = k_nope.shape
  d_rope = 0 if k_rope is None else k_rope.shape[1]
  _require(
      d_rope > 0 or q_rope is None,
      "sparse_mla_bwd_single: q_rope requires k_rope.",
  )
  d_tot = d_nope + d_rope
  dlw = dl_row_width(d_nope, d_rope)
  if scatter_load_slots is None:
    eff_load_slots = default_scatter_load_slots(
        dlw,
        key_tile=scatter_key_tile,
        rows_per_desc=scatter_rows_per_desc,
    )
  else:
    eff_load_slots = scatter_load_slots
  _require(
      eff_load_slots >= 2,
      f"scatter_load_slots ({eff_load_slots}) must be >= 2.",
  )
  use_sc = (
      fwd_kernel.has_sparse_core()
      if use_sparse_core is None
      else use_sparse_core
  )
  if meta is None:
    meta = fwd_kernel.build_training_meta(
        topk_indices,
        s,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        cap=cap,
        use_bitonic=use_bitonic_meta,
        build_x_keys=use_sc,
        max_unique_keys=max_unique_keys,
        use_sc_compact=use_sc_compact,
        interpret=interpret,
    )
  else:
    fwd_kernel.validate_training_meta(
        meta, t=t, num_keys=s, qb=qb, seg=seg, num_chunks=num_chunks, cap=cap
    )
  if check_overflow and meta.cap is not None:
    checkify.debug_check(
        ~jnp.any(meta.overflow),
        f"sparse_mla_bwd_single segment capacity overflow: cap={meta.cap},"
        " max_needed={}",
        meta.max_needed,
    )
  metas = meta.metas
  dkv_acc: jax.Array | None = None
  if use_sc:
    _, ncores, nsub = _sc_geometry()
    _require(
        scatter_key_tile > 0 and scatter_key_tile % nsub == 0,
        f"scatter_key_tile ({scatter_key_tile}) must be a positive multiple"
        f" of nsub ({nsub}).",
    )
    sub_keys = scatter_key_tile // nsub
    s_pad = fwd_kernel.align_up(s, scatter_key_tile * ncores)
    expected_edges = s_pad // sub_keys + 1
    if any(
        m.x_keys is None
        or m.x_ranges_fine is None
        or m.x_key_tile != scatter_key_tile
        or m.x_ranges_fine.shape != (expected_edges, m.nb)
        for m in metas
    ):
      metas = attach_bwd_meta(metas, s, key_tile=scatter_key_tile)
    dkv_acc = jnp.zeros((s_pad, dlw), dtype=jnp.float32)

  use_aligned_split = bool(
      aligned_split_bwd and k_rope is not None and q_rope is not None
  )
  if use_aligned_split:
    assert k_rope is not None
    packed_lat = fwd_kernel.pack_aligned_split_padded(k_nope, k_rope)
  else:
    packed_lat = fwd_kernel.pack_latent_padded(k_nope, k_rope)
  nb = t // qb
  nb_c = nb // len(metas)
  m_rows = qb * h
  split = q_rope is not None
  q_blk = q.reshape(nb, m_rows, q.shape[-1])
  q_rope_blk = (
      q_rope.reshape(nb, m_rows, d_rope) if q_rope is not None else None
  )
  do_blk = do.reshape(nb, m_rows, d_nope).astype(jnp.bfloat16)
  lse_blk = lse.reshape(nb, m_rows, 1).astype(jnp.float32)
  delta = jnp.sum(
      do.astype(jnp.float32) * out.astype(jnp.float32), axis=-1
  )
  if dlse is not None:
    _require(
        dlse.shape == (t, h),
        f"Expected dlse shape ({t}, {h}), got {dlse.shape}.",
    )
    delta = delta - dlse.astype(jnp.float32)
  delta_blk = delta.reshape(nb, m_rows, 1)

  # Rotating gather slots are valid when inflight > 0 and chunks reuse slots.
  stage_slots = bool(
      use_gather_slots and inflight > 0 and len(metas) > inflight
  )
  free_stage: dict[int, jax.Array] = {}

  dq_full: jax.Array | tuple[jax.Array, jax.Array] | None = None
  dq_tok: jax.Array | None = None
  dq_hist: list[jax.Array] = []
  dkv_tok: jax.Array | None = None
  dkv_hist: list[jax.Array] = []

  for ci, chunk_meta in enumerate(metas):
    rows_idx = chunk_meta.x_rows
    if not stage_slots and inflight > 0 and ci >= inflight:
      rows_idx = after(rows_idx, dq_hist[ci - inflight])
    if inflight > 0 and ci >= inflight + 1:
      rows_idx = after(rows_idx, dkv_hist[ci - inflight - 1])
    slot = (
        free_stage.pop(ci - inflight)
        if stage_slots and ci >= inflight
        else None
    )
    staged = fwd_kernel.stage_latent_rows(
        packed_lat,
        rows_idx,
        chunk_meta.num_seg * seg,
        gather_chunk=gather_chunk,
        gather_streams=gather_streams,
        out=slot,
        use_sparse_core=use_sparse_core,
        debug_checks=debug_checks,
    )
    bwd_res = bwd_staged(
        q_blk,
        staged,
        chunk_meta,
        lse_blk,
        delta_blk,
        do_blk,
        d_nope=d_nope,
        d_rope=d_rope,
        q_rope=q_rope_blk,
        sm_scale=sm_scale,
        subt=subt_bwd,
        blocked=True,
        blk_off=ci * nb_c,
        prev=dq_full,
        dep=dq_tok,
        pass_staged=stage_slots,
        aligned_split=use_aligned_split,
        bwd_mxu_fp8=bwd_mxu_fp8,
        vmem_limit_bytes=vmem_limit_bytes,
        debug_checks=debug_checks,
        interpret=interpret,
    )
    if stage_slots:
      dq_full, dl_i, free_stage[ci] = bwd_res[0], bwd_res[1], bwd_res[2]
    else:
      dq_full, dl_i = bwd_res[0], bwd_res[1]
    dq_lead = dq_full[0] if isinstance(dq_full, tuple) else dq_full
    blk0 = ci * nb_c
    dq_tok_i = dq_lead[blk0 : blk0 + 1, :1, :1]
    dq_tok = dq_tok_i
    if not stage_slots and inflight > 0:
      dq_hist.append(dq_tok_i)

    keys_i = scatter_rows(chunk_meta, s)
    if use_sc:
      assert dkv_acc is not None and chunk_meta.x_ranges_fine is not None
      deps = () if dkv_tok is None else (dkv_tok,)
      if scatter_mode == "vec":
        dkv_acc = sc_scatter_add_det_vec(
            [dl_i],
            [keys_i],
            [chunk_meta.x_ranges_fine],
            dkv_acc,
            key_tile=scatter_key_tile,
            rows_per_desc=scatter_rows_per_desc,
            deps=deps,
            debug_checks=debug_checks,
        )
      else:
        dkv_acc = sc_scatter_add_det_inplace(
            [dl_i],
            [keys_i],
            [chunk_meta.x_ranges_fine],
            dkv_acc,
            key_tile=scatter_key_tile,
            rows_per_desc=scatter_rows_per_desc,
            load_slots=eff_load_slots,
            deps=deps,
            fence=True,
            debug_checks=debug_checks,
        )
      dkv_tok = dkv_acc[:1, :1]
      if inflight > 0:
        dkv_hist.append(dkv_tok)
    else:
      dkv_chunk = reduce_dl_xla(dl_i, keys_i, chunk_meta, s, d_tot)
      dkv_acc = dkv_chunk if dkv_acc is None else (dkv_acc + dkv_chunk)
      if inflight > 0:
        dkv_hist.append(dkv_acc[:1, :1])

  assert dq_full is not None and dkv_acc is not None
  if split:
    assert isinstance(dq_full, tuple)
    dq_out = dq_full[0].reshape(t, h, d_nope)
    dq_rope_out = dq_full[1].reshape(t, h, d_rope)
  else:
    assert not isinstance(dq_full, tuple)
    dq_out = dq_full.reshape(t, h, d_tot)
    dq_rope_out = None
  dk_nope = dkv_acc[:s, :d_nope].astype(k_nope.dtype)
  dk_rope = (
      None
      if k_rope is None
      else dkv_acc[:s, d_nope:d_tot].astype(k_rope.dtype)
  )
  dsinks = (
      sink_grad(attention_sinks, lse, delta)
      if attention_sinks is not None
      else None
  )
  return dq_out, dq_rope_out, dk_nope, dk_rope, dsinks
