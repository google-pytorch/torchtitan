# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused BF16 gathered W2 dgrad + FP32 SwiGLU * row_scale backward on Pallas TPU.

Replaces five separate BF16 ops / HBM round-trips in the MoE expert backward:
  1. `dy_ag[indices[start : start + M]]` token gather (`[N, D//128, 128] -> [M, D]`),
  2. 3D -> 2D lineage relayout of gathered `dY` (also emitted as `dy_out [M, D]`
     for `tgmm_v2` `dW2 = hidden^T @ dy_out`),
  3. Grouped `d_hidden = dy_out @ W2^T` (`[M, D] @ [E, F, D]^T -> [M, F]`, FP32 acc),
  4. FP32 SwiGLU * `row_scale` backward producing `d_gate_up [M, 2F]` (BF16) and
     `d_row_scale [M, 1]` (FP32), and
  5. SwiGLU recomputation inside `tgmm_v2` for `dW2` (by also emitting
     `hidden = bf16(silu(gate) * up * row_scale)` `[M, F]`).

TPU7x 1-buffer `vmem_2d` panel-streamed schedule
(`tile_rows=512, bucket_rows=256, tile_n=1024, tile_k=7168, prefetch_p=0`):
  - Single-buffers 3D gather `gbuf [1, 512, 56, 128]` (`7.0 MiB`) and 2D
    relayout `x2d_buf [512, 7168]` (`7.0 MiB`), streaming `dy_out` immediately
    after relayout and prefetching visit `gm + 1`'s scattered 3D rows at panel
    `p = 0` across 100% (`2/2` panels) of visit `gm`'s MXU compute.
  - Panel-loops `@pl.loop(0, F // tile_n)` with double-buffered panel outputs
    (`ggo_buf`, `hid_buf`) and `128`-row strip-mined FP32 SwiGLU backward,
    doubling `512`-row `W2` MXU reuse while fitting `~56.9 MiB << 63.94 MiB` VMEM.

All arithmetic matches `_gmm_v2_swiglu_bwd_impl` (BF16 GEMM with FP32
accumulation and FP32 SwiGLU + row_scale backward, zero FP8 quantization).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from torchtitan.experiments.tpu.kernels import lineage_relayout as relayout

LANES = 128
_SUBLANE = 32  # Row alignment of the 2D outputs.
_IDX_ALIGN = 128  # Alignment of dynamic 1D int32 HBM slices.
_ISSUE_UNROLL = 16  # Row gather DMAs issued per loop iteration.
_MXU_COLS = 256  # TPU7x MXU column width.


def _cdiv(a, b):
  return (a + b - 1) // b


def _floor_align(x: jax.Array) -> jax.Array:
  return (x // _SUBLANE) * _SUBLANE


def _load_3d_chunk_as_2d(ref: Any, m0: int, tm: int, tile_d0: int) -> jax.Array:
  """Loads tokens `[m0, m0 + tm)` from VMEM `[tile_rows, tile_d0, 128]` as 2D."""
  pack = relayout.packing(ref.dtype)
  rows_per_tok = tile_d0 // pack
  x2d = ref.bitcast(jnp.uint32).reshape(-1, LANES)
  stride = pack * rows_per_tok
  base_row = m0 * rows_per_tok
  cols: list[jax.Array] = []
  for c in range(0, tile_d0, pack):
    words = [
        x2d[
            pl.ds(
                base_row + r * rows_per_tok + c // pack,
                tm // pack,
                stride=stride,
            ),
            :,
        ]
        for r in range(pack)
    ]
    for out in relayout._transpose_words(words):  # pylint: disable=protected-access
      cols.append(pltpu.bitcast(out, ref.dtype))
  return jnp.concatenate(cols, axis=-1)


def max_tiles(num_experts: int, size_m: int, tile_rows: int) -> int:
  """Upper bound of the number of expert-aligned tiles of size_m rows."""
  return num_experts + _cdiv(size_m, tile_rows)


def num_tiles(group_sizes: jax.Array, tile_rows: int) -> jax.Array:
  """Number of expert-aligned tiles, matching `_fill_tiles`."""
  gs = group_sizes.astype(jnp.int32)
  m_off = jnp.cumsum(gs) - gs
  n = jnp.where(
      gs > 0, (gs + m_off % _SUBLANE + tile_rows - 1) // tile_rows, 0
  )
  return jnp.sum(n)


def _fill_tiles(
    gs_ref: Any,
    *,
    num_experts: int,
    tile_rows: int,
    gm_to_m: Any,
    gm_to_expert: Any = None,
    gm_to_wload: Any = None,
    wload_to_expert: Any = None,
    gm_to_j: Any = None,
    expert_first: Any = None,
    expert_count: Any = None,
) -> tuple[jax.Array, jax.Array]:
  """Fills SMEM tables of the expert-aligned row tiles (`_floor_align(cur) + tile_rows`)."""
  gm_to_m[0] = 0

  def fill_expert(e, carry):
    gm, wload, m_off = carry
    size = gs_ref[e]
    end = m_off + size
    n = jnp.where(
        size > 0, (size + m_off % _SUBLANE + tile_rows - 1) // tile_rows, 0
    )
    if expert_first is not None:
      expert_first[e] = gm
      expert_count[e] = n
    if wload_to_expert is not None:

      @pl.when(size > 0)
      def _():
        wload_to_expert[wload] = e

    def fill_tile(i, cur):
      t = gm + i
      nxt = jnp.minimum(_floor_align(cur) + tile_rows, end)
      gm_to_m[t + 1] = nxt
      if gm_to_expert is not None:
        gm_to_expert[t] = e
      if gm_to_wload is not None:
        gm_to_wload[t] = wload
      if gm_to_j is not None:
        gm_to_j[t] = i
      return nxt

    lax.fori_loop(0, n, fill_tile, m_off)
    return gm + n, wload + jnp.where(size > 0, 1, 0), end

  num_gm, num_wload, _ = lax.fori_loop(
      0,
      num_experts,
      fill_expert,
      (jnp.int32(0), jnp.int32(0), jnp.int32(0)),
  )
  return num_gm, num_wload


@dataclasses.dataclass(frozen=True)
class Bf16DgradTiles:
  """Tile sizes of `linear_bwd_dgrad_bf16`."""

  tile_rows: int = 512
  bucket_rows: int = 256
  tile_n: int = 1024
  tile_k: int = 7168
  dot_k: int = 0
  stream_w: bool = True
  prefetch_p: int = 0
  relayout_step: int = 256
  swiglu_step: int = 128


DEFAULT_BF16_DGRAD_TILES = Bf16DgradTiles()
_VMEM_BUDGET_FRACTION = 0.98


def _default_vmem_limit_bytes() -> int | None:
  try:
    return int(pltpu.get_tpu_info().vmem_capacity_bytes * _VMEM_BUDGET_FRACTION)
  except Exception:  # pylint: disable=broad-exception-caught
    return None


def estimate_bf16_dgrad_vmem_bytes(
    size_f: int,
    size_d: int,
    tiles: Bf16DgradTiles,
) -> int:
  """Estimates VMEM scratch bytes allocated by 1-buffer panel-streamed ``linear_bwd_dgrad_bf16``."""
  tile_rows = tiles.tile_rows
  tile_n = (
      math.gcd(min(tiles.tile_n, size_f), size_f)
      if tiles.tile_n > 0
      else size_f
  )
  num_w_bufs = 1 if tiles.stream_w else 2
  bf16_bytes = 2
  f32_bytes = 4
  gbuf = tile_rows * size_d * bf16_bytes
  w_buf = num_w_bufs * size_f * size_d * bf16_bytes
  bank_buf = 2 * tile_rows * (2 * size_f) * bf16_bytes
  coef_buf = 2 * tile_rows * LANES * f32_bytes
  ggo_buf = 2 * 2 * tile_rows * tile_n * bf16_bytes
  partial_ggo = 2 * _SUBLANE * size_f * bf16_bytes
  hid_buf = 2 * tile_rows * tile_n * bf16_bytes
  partial_hid = _SUBLANE * size_f * bf16_bytes
  gc_buf = 2 * tile_rows * LANES * f32_bytes
  partial_gc = _SUBLANE * LANES * f32_bytes
  x2d_buf = tile_rows * size_d * bf16_bytes
  partial_dy = _SUBLANE * size_d * bf16_bytes
  return (
      gbuf
      + w_buf
      + bank_buf
      + coef_buf
      + ggo_buf
      + partial_ggo
      + hid_buf
      + partial_hid
      + gc_buf
      + partial_gc
      + x2d_buf
      + partial_dy
  )


def _is_valid_tile_k(tile_k: int, size_d: int) -> bool:
  if tile_k <= 0 or tile_k % LANES != 0 or size_d % tile_k != 0:
    return False
  tile_d0 = tile_k // LANES
  rows_per_tok = tile_d0 // 2
  return (
      tile_d0 % 2 == 0
      and rows_per_tok > 0
      and (
          tile_d0 % 8 == 0
          or (tile_k == size_d and 8 % rows_per_tok == 0)
      )
  )


def resolve_bf16_dgrad_tiles(
    size_m: int,
    size_f: int,
    size_d: int,
    *,
    tiles: Bf16DgradTiles | None = None,
    vmem_limit_bytes: int | None = None,
) -> Bf16DgradTiles | None:
  """Resolves valid ``Bf16DgradTiles`` for ``(M, F, D)``, or ``None`` if unsupported.

  Single source of truth for ``linear_bwd_dgrad_bf16`` shape, relayout, and
  VMEM capacity constraints. When ``tiles`` is ``None``, automatically halves
  ``tile_rows`` down to ``_SUBLANE`` if needed to fit within
  ``vmem_limit_bytes`` (queried from ``pltpu.get_tpu_info()`` when running on a
  TPU or abstract TPU mesh).
  """
  if (
      size_m <= 0
      or size_m % _SUBLANE != 0
      or size_f <= 0
      or size_d <= 0
      or size_d % LANES != 0
  ):
    return None

  auto_tiles = tiles is None
  base = DEFAULT_BF16_DGRAD_TILES if auto_tiles else tiles
  if base.tile_rows <= 0 or base.bucket_rows <= 0:
    return None

  tile_rows = min(base.tile_rows, size_m)
  bucket_rows = math.gcd(tile_rows, base.bucket_rows)
  if (
      tile_rows % _SUBLANE != 0
      or bucket_rows % _SUBLANE != 0
      or tile_rows % bucket_rows != 0
  ):
    return None

  tile_k = min(base.tile_k, size_d)
  if auto_tiles and not _is_valid_tile_k(tile_k, size_d):
    for cand_k in (size_d, 1024):
      if _is_valid_tile_k(cand_k, size_d):
        tile_k = cand_k
        break
  if not _is_valid_tile_k(tile_k, size_d):
    return None

  tile_n = math.gcd(min(base.tile_n, size_f), size_f)
  if tile_n <= 0 or size_f % tile_n != 0 or tile_n % LANES != 0:
    return None

  dot_k = base.dot_k
  if dot_k != 0 and (dot_k < 0 or size_d % dot_k != 0 or dot_k % LANES != 0):
    return None

  limit = (
      vmem_limit_bytes
      if vmem_limit_bytes is not None
      else _default_vmem_limit_bytes()
  )
  resolved = dataclasses.replace(
      base,
      tile_rows=tile_rows,
      bucket_rows=bucket_rows,
      tile_n=tile_n,
      tile_k=tile_k,
      dot_k=dot_k,
  )
  if limit is None:
    return resolved

  while estimate_bf16_dgrad_vmem_bytes(size_f, size_d, resolved) > limit:
    if not auto_tiles or resolved.tile_rows <= _SUBLANE:
      return None
    next_rows = (resolved.tile_rows // 2 // _SUBLANE) * _SUBLANE
    if next_rows < _SUBLANE or next_rows >= resolved.tile_rows:
      return None
    resolved = dataclasses.replace(
        resolved,
        tile_rows=next_rows,
        bucket_rows=math.gcd(next_rows, resolved.bucket_rows),
    )
  return resolved


def supports_bf16_bwd_gather(
    size_m: int,
    size_f: int,
    size_d: int,
    *,
    tiles: Bf16DgradTiles | None = None,
    vmem_limit_bytes: int | None = None,
) -> bool:
  """Returns whether ``linear_bwd_dgrad_bf16`` supports ``(M, F, D)``."""
  return (
      resolve_bf16_dgrad_tiles(
          size_m,
          size_f,
          size_d,
          tiles=tiles,
          vmem_limit_bytes=vmem_limit_bytes,
      )
      is not None
  )


@dataclasses.dataclass(frozen=True)
class _Bf16DgradStatic:
  num_experts: int
  size_f: int
  size_d: int
  tile_rows: int
  bucket_rows: int
  tile_n: int
  tile_k: int
  num_k: int
  dot_k: int
  idx_window: int
  max_win_start: int
  row_blocks: int
  block_d0: int
  stream_w: bool
  prefetch_p: int
  relayout_step: int
  swiglu_step: int


def _bf16_dgrad_kernel(*refs, st: _Bf16DgradStatic):
  """1-buffer `vmem_2d` panel-streamed kernel body over `(max(num_tiles, 1),)`."""
  (
      gs_ref,
      start_ref,
      idx_hbm,
      dy_hbm,
      w_hbm,
      bank_hbm,
      coef_hbm,
      ggo_hbm,
      gc_hbm,
      hidden_hbm,
      dy_out_hbm,
      meta_ref,
      gm_to_m,
      gm_to_expert,
      gm_to_wload,
      wload_to_expert,
      idx_smem,
      idx_sem,
      gbuf,
      row_sem,
      w_buf,
      w_sem,
      bank_buf,
      coef_buf,
      in_sem,
      ggo_buf,
      ggo_sem,
      partial_ggo,
      hid_buf,
      hid_sem,
      partial_hid,
      gc_buf,
      gc_sem,
      partial_gc,
      x2d_buf,
      dy_sem,
      partial_dy,
  ) = refs

  gm = pl.program_id(0)
  tile_rows = st.tile_rows
  num_k = st.num_k
  tile_k = st.tile_k
  tile_d0 = tile_k // LANES
  size_f = st.size_f
  num_panels = size_f // st.tile_n
  relayout_m = math.gcd(st.relayout_step, st.bucket_rows)
  swiglu_m = math.gcd(st.swiglu_step, st.bucket_rows)
  col_step = min(_MXU_COLS, st.tile_n)

  num_gm_i = 0
  num_wl_i = 1
  ppend_i = 2
  dypend_i = 4
  gcpend_i = 5

  def _window(g):
    row = start_ref[0] + gm_to_m[g]
    win = jnp.minimum(row // _IDX_ALIGN * _IDX_ALIGN, st.max_win_start)
    return win, row - win

  def _idx_copy(g, islot):
    win, _ = _window(g)
    return pltpu.make_async_copy(
        idx_hbm.at[pl.ds(pl.multiple_of(win, _IDX_ALIGN), st.idx_window)],
        idx_smem.at[pl.ds(islot * st.idx_window, st.idx_window)],
        idx_sem.at[islot],
    )

  def _start_rows(g):
    """Starts 16-way unrolled 3D row gather DMAs of visit `g` into `gbuf`."""
    m_s = gm_to_m[g]
    n = gm_to_m[g + 1] - m_s
    _, win_off = _window(g)
    base = (g % 2) * st.idx_window + win_off
    dst0 = m_s % _SUBLANE

    def _copy(src, dst):
      pltpu.make_async_copy(
          dy_hbm.at[pl.ds(src * st.row_blocks, st.row_blocks)],
          gbuf.at[pl.ds(0, st.row_blocks), pl.ds(dst, 1)],
          row_sem.at[0],
      ).start()

    unroll = _ISSUE_UNROLL
    num_full = n // unroll

    @pl.loop(0, num_full)
    def _(i):
      b = i * unroll
      srcs = [idx_smem[base + b + u] for u in range(unroll)]
      for u in range(unroll):
        _copy(srcs[u], dst0 + b + u)

    @pl.loop(num_full * unroll, n)
    def _(i):
      _copy(idx_smem[base + i], dst0 + i)

  def _wait_rows(g):
    """Single dynamic-descriptor wait for visit `g`'s gathered 3D rows."""
    n = gm_to_m[g + 1] - gm_to_m[g]

    @pl.when(n > 0)
    def _():
      rows = gbuf.at[pl.ds(0, st.row_blocks), pl.ds(0, n)]
      pltpu.make_async_copy(rows, rows, row_sem.at[0]).wait()

  in_pairs = ((bank_hbm, bank_buf), (coef_hbm, coef_buf))

  def _in_copies(g, slot):
    m_s = gm_to_m[g]
    a_s = pl.multiple_of(_floor_align(m_s), _SUBLANE)
    fetch = pl.multiple_of(
        _cdiv(gm_to_m[g + 1] - a_s, _SUBLANE) * _SUBLANE, _SUBLANE
    )
    return tuple(
        pltpu.make_async_copy(
            hbm.at[pl.ds(a_s, fetch)],
            buf.at[slot, pl.ds(0, fetch)],
            in_sem.at[slot, j],
        )
        for j, (hbm, buf) in enumerate(in_pairs)
    )

  def _w_copy(e, wslot):
    row = pl.multiple_of(e * size_f, size_f)
    return pltpu.make_async_copy(
        w_hbm.at[pl.ds(row, size_f)],
        w_buf.at[wslot],
        w_sem.at[wslot],
    )

  def _w_block_copy(e, p):
    row = pl.multiple_of(e * size_f + p * st.tile_n, st.tile_n)
    return pltpu.make_async_copy(
        w_hbm.at[pl.ds(row, st.tile_n)],
        w_buf.at[0, pl.ds(p * st.tile_n, st.tile_n)],
        w_sem.at[p],
    )

  def _wait_panel_out(oslot):
    n = pl.multiple_of(meta_ref[ppend_i + oslot], _SUBLANE)

    @pl.when(n > 0)
    def _():
      g0 = ggo_buf.at[oslot, 0, pl.ds(0, n)]
      g1 = ggo_buf.at[oslot, 1, pl.ds(0, n)]
      hb = hid_buf.at[oslot, pl.ds(0, n)]
      pltpu.make_async_copy(g0, g0, ggo_sem.at[oslot, 0]).wait()
      pltpu.make_async_copy(g1, g1, ggo_sem.at[oslot, 1]).wait()
      pltpu.make_async_copy(hb, hb, hid_sem.at[oslot]).wait()
      meta_ref[ppend_i + oslot] = jnp.int32(0)

  def _wait_dy_out():
    n = pl.multiple_of(meta_ref[dypend_i], _SUBLANE)

    @pl.when(n > 0)
    def _():
      xb = x2d_buf.at[pl.ds(0, n), :]
      pltpu.make_async_copy(xb, xb, dy_sem.at[0]).wait()
      meta_ref[dypend_i] = jnp.int32(0)

  def _wait_gc_out(gslot):
    ng = pl.multiple_of(meta_ref[gcpend_i + gslot], _SUBLANE)

    @pl.when(ng > 0)
    def _():
      gb = gc_buf.at[gslot, pl.ds(0, ng), :]
      pltpu.make_async_copy(gb, gb, gc_sem.at[gslot]).wait()
      meta_ref[gcpend_i + gslot] = jnp.int32(0)

  @pl.when(gm == 0)
  @jax.named_scope("prologue")
  def _prologue():
    num_gm0, num_wload0 = _fill_tiles(
        gs_ref,
        num_experts=st.num_experts,
        tile_rows=tile_rows,
        gm_to_m=gm_to_m,
        gm_to_expert=gm_to_expert,
        gm_to_wload=gm_to_wload,
        wload_to_expert=wload_to_expert,
    )
    meta_ref[num_gm_i] = num_gm0
    meta_ref[num_wl_i] = num_wload0
    for k in range(2, 8):
      meta_ref[k] = jnp.int32(0)

    @pl.when(num_gm0 > 0)
    def _():
      e0 = wload_to_expert[0]
      if st.stream_w:
        for p in range(num_panels):
          _w_block_copy(e0, p).start()
      else:
        _w_copy(e0, 0).start()
      idx_c = _idx_copy(0, 0)
      idx_c.start()
      idx_c.wait()
      _start_rows(0)
      for c in _in_copies(0, 0):
        c.start()

      @pl.when(num_gm0 > 1)
      def _():
        _idx_copy(1, 1).start()

  num_gm = meta_ref[num_gm_i]
  num_wload = meta_ref[num_wl_i]

  @pl.when(gm < num_gm)
  @jax.named_scope("visit")
  def _step():
    slot = gm % 2
    m_s = gm_to_m[gm]
    m_e = gm_to_m[gm + 1]
    e = gm_to_expert[gm]
    wload = gm_to_wload[gm]
    wslot = 0 if st.stream_w else (wload % 2)
    prev_gm = jnp.maximum(gm - 1, 0)
    is_new_expert = jnp.logical_or(gm == 0, e != gm_to_expert[prev_gm])
    has_next = gm + 1 < num_gm
    stream_next_w = jnp.logical_and(
        jnp.logical_or(jnp.logical_not(has_next), gm_to_wload[gm + 1] != wload),
        wload + 1 < num_wload,
    )

    a_s = _floor_align(m_s)
    lo = m_s - a_s
    hi = m_e - a_s
    is_last_visit = gm == num_gm - 1
    end_aligned = jnp.where(
        is_last_visit, _cdiv(m_e, _SUBLANE) * _SUBLANE, _floor_align(m_e)
    )
    write_rows = end_aligned - a_s
    has_lo = lo > 0
    has_tail_partial = (hi % _SUBLANE) != 0
    last_blk = pl.multiple_of((hi // _SUBLANE) * _SUBLANE, _SUBLANE)
    has_write = write_rows > 0
    n_write = pl.multiple_of(write_rows, _SUBLANE)
    out_row0 = pl.multiple_of(a_s, _SUBLANE)

    with jax.named_scope("wait_in"):
      _wait_rows(gm)
      for c in _in_copies(gm, slot):
        c.wait()
      if not st.stream_w:

        @pl.when(is_new_expert)
        def _():
          _w_copy(e, wslot).wait()

          @pl.when(wload + 1 < num_wload)
          def _():
            _w_copy(wload_to_expert[wload + 1], 1 - wslot).start()

    @pl.when(has_next)
    @jax.named_scope("prefetch_in")
    def _():
      _idx_copy(gm + 1, 1 - slot).wait()
      for c in _in_copies(gm + 1, 1 - slot):
        c.start()

      @pl.when(gm + 2 < num_gm)
      def _():
        _idx_copy(gm + 2, slot).start()

    _wait_dy_out()
    _wait_gc_out(slot)

    with jax.named_scope("relayout"):
      for m0 in range(0, tile_rows, relayout_m):

        @pl.when(hi > m0)
        def _(m0=m0):
          r_iota = m0 + lax.broadcasted_iota(jnp.int32, (relayout_m, 1), 0)
          valid_r = (
              jnp.logical_and(lo <= r_iota, r_iota < hi)
              if m0 == 0
              else (r_iota < hi)
          )
          for k in range(num_k):
            cols = slice(k * tile_k, (k + 1) * tile_k)
            chunk_2d = _load_3d_chunk_as_2d(gbuf.at[k], m0, relayout_m, tile_d0)
            x2d_buf[m0 : m0 + relayout_m, cols] = jnp.where(
                valid_r, chunk_2d, jnp.zeros_like(chunk_2d)
            )

    keep_prev_dy = lax.broadcasted_iota(jnp.int32, (_SUBLANE, tile_k), 0) < lo

    @pl.when(has_lo)
    def _():
      for k in range(num_k):
        ks = slice(k * tile_k, (k + 1) * tile_k)
        x2d_buf[:_SUBLANE, ks] = jnp.where(
            keep_prev_dy, partial_dy[:, ks], x2d_buf[:_SUBLANE, ks]
        )

    @pl.when(has_tail_partial)
    def _():
      for k in range(num_k):
        ks = slice(k * tile_k, (k + 1) * tile_k)
        partial_dy[:, ks] = x2d_buf[pl.ds(last_blk, _SUBLANE), ks]

    @pl.when(has_write)
    def _():
      pltpu.make_async_copy(
          x2d_buf.at[pl.ds(0, n_write), :],
          dy_out_hbm.at[pl.ds(out_row0, n_write), :],
          dy_sem.at[0],
      ).start()
      meta_ref[dypend_i] = n_write

    gc_buf[slot, :, :] = jnp.zeros((tile_rows, 1), jnp.float32)
    num_buckets = tile_rows // st.bucket_rows
    bucket_idx = jnp.maximum(0, (hi - 1) // st.bucket_rows)
    keep_prev_pn = (
        lax.broadcasted_iota(jnp.int32, (_SUBLANE, st.tile_n), 0) < lo
    )
    pf_p = min(st.prefetch_p, max(0, num_panels - 1))

    @pl.loop(0, num_panels)
    @jax.named_scope("panel")
    def _(p):
      oslot = (gm * num_panels + p) % 2
      c0 = pl.multiple_of(p * st.tile_n, st.tile_n)
      c1 = pl.multiple_of(size_f + p * st.tile_n, st.tile_n)

      @pl.when(jnp.logical_and(p == pf_p, has_next))
      @jax.named_scope("prefetch_rows")
      def _():
        _start_rows(gm + 1)

      if st.stream_w:

        @pl.when(is_new_expert)
        def _wait_w_blk():
          _w_block_copy(e, p).wait()

      _wait_panel_out(oslot)

      def _compute_bucket(bucket_m: int):
        lhs_m = x2d_buf[:bucket_m, :]
        for sub in range(0, st.tile_n, col_step):
          cs_sub = slice(sub, sub + col_step)
          w_sub_col = pl.multiple_of(c0 + sub, col_step)
          with jax.named_scope("dact"):
            if st.dot_k == 0 or st.dot_k >= st.size_d:
              dh_sub = lax.dot_general(
                  lhs_m,
                  w_buf[wslot, pl.ds(w_sub_col, col_step), :],
                  (((1,), (1,)), ((), ())),
                  preferred_element_type=jnp.float32,
              )
            else:
              dh_sub = jnp.zeros((bucket_m, col_step), jnp.float32)
              for k0 in range(0, st.size_d, st.dot_k):
                k1 = k0 + st.dot_k
                dh_sub = dh_sub + lax.dot_general(
                    lhs_m[:, k0:k1],
                    w_buf[wslot, pl.ds(w_sub_col, col_step), k0:k1],
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

          with jax.named_scope("swiglu_bwd"):
            for sm0 in range(0, bucket_m, swiglu_m):
              rs_m = slice(sm0, sm0 + swiglu_m)
              r_iota = sm0 + lax.broadcasted_iota(jnp.int32, (swiglu_m, 1), 0)
              valid_m = (
                  jnp.logical_and(lo <= r_iota, r_iota < hi)
                  if sm0 == 0
                  else (r_iota < hi)
              )
              dh_s = jnp.where(valid_m, dh_sub[rs_m, :], 0.0)
              cf = jnp.where(valid_m, coef_buf[slot, rs_m, :], 0.0)
              gate = jnp.where(
                  valid_m,
                  bank_buf[slot, rs_m, pl.ds(c0 + sub, col_step)].astype(
                      jnp.float32
                  ),
                  0.0,
              )
              up = jnp.where(
                  valid_m,
                  bank_buf[slot, rs_m, pl.ds(c1 + sub, col_step)].astype(
                      jnp.float32
                  ),
                  0.0,
              )
              sig = jax.lax.logistic(gate)
              silu = gate * sig
              act = silu * up
              gc_buf[slot, rs_m, :] = gc_buf[slot, rs_m, :] + jnp.sum(
                  act * dh_s, axis=1, keepdims=True
              )
              dhs = dh_s * cf
              ggo_buf[oslot, 0, rs_m, cs_sub] = (
                  dhs * up * sig * (1.0 + gate * (1.0 - sig))
              ).astype(jnp.bfloat16)
              ggo_buf[oslot, 1, rs_m, cs_sub] = (dhs * silu).astype(
                  jnp.bfloat16
              )
              hid_buf[oslot, rs_m, cs_sub] = (act * cf).astype(jnp.bfloat16)

      if num_buckets == 1:
        _compute_bucket(tile_rows)
      else:
        lax.switch(
            bucket_idx,
            [
                functools.partial(
                    _compute_bucket, bucket_m=st.bucket_rows * (i + 1)
                )
                for i in range(num_buckets)
            ],
        )

      if st.stream_w:

        @pl.when(stream_next_w)
        def _start_w_blk():
          _w_block_copy(wload_to_expert[wload + 1], p).start()

      @pl.when(has_lo)
      def _():
        ggo_buf[oslot, 0, :_SUBLANE, :] = jnp.where(
            keep_prev_pn, partial_ggo[p, 0], ggo_buf[oslot, 0, :_SUBLANE, :]
        )
        ggo_buf[oslot, 1, :_SUBLANE, :] = jnp.where(
            keep_prev_pn, partial_ggo[p, 1], ggo_buf[oslot, 1, :_SUBLANE, :]
        )
        hid_buf[oslot, :_SUBLANE, :] = jnp.where(
            keep_prev_pn, partial_hid[p], hid_buf[oslot, :_SUBLANE, :]
        )

      @pl.when(has_tail_partial)
      def _():
        partial_ggo[p, 0] = ggo_buf[oslot, 0, pl.ds(last_blk, _SUBLANE), :]
        partial_ggo[p, 1] = ggo_buf[oslot, 1, pl.ds(last_blk, _SUBLANE), :]
        partial_hid[p] = hid_buf[oslot, pl.ds(last_blk, _SUBLANE), :]

      @pl.when(has_write)
      def _():
        pltpu.make_async_copy(
            ggo_buf.at[oslot, 0, pl.ds(0, n_write), :],
            ggo_hbm.at[pl.ds(out_row0, n_write), pl.ds(c0, st.tile_n)],
            ggo_sem.at[oslot, 0],
        ).start()
        pltpu.make_async_copy(
            ggo_buf.at[oslot, 1, pl.ds(0, n_write), :],
            ggo_hbm.at[pl.ds(out_row0, n_write), pl.ds(c1, st.tile_n)],
            ggo_sem.at[oslot, 1],
        ).start()
        pltpu.make_async_copy(
            hid_buf.at[oslot, pl.ds(0, n_write), :],
            hidden_hbm.at[pl.ds(out_row0, n_write), pl.ds(c0, st.tile_n)],
            hid_sem.at[oslot],
        ).start()
        meta_ref[ppend_i + oslot] = n_write

    keep_prev_gc = lax.broadcasted_iota(jnp.int32, (_SUBLANE, 1), 0) < lo

    @pl.when(has_lo)
    def _():
      gc_buf[slot, :_SUBLANE, :] = jnp.where(
          keep_prev_gc, partial_gc[:, :], gc_buf[slot, :_SUBLANE, :]
      )

    @pl.when(has_tail_partial)
    def _():
      partial_gc[:, :] = gc_buf[slot, pl.ds(last_blk, _SUBLANE), :]

    @pl.when(has_write)
    def _():
      pltpu.make_async_copy(
          gc_buf.at[slot, pl.ds(0, n_write), :],
          gc_hbm.at[pl.ds(out_row0, n_write), :],
          gc_sem.at[slot],
      ).start()
      meta_ref[gcpend_i + slot] = n_write

  @pl.when(gm == pl.num_programs(0) - 1)
  @jax.named_scope("epilogue")
  def _epilogue():
    _wait_panel_out(0)
    _wait_panel_out(1)
    _wait_dy_out()
    _wait_gc_out(0)
    _wait_gc_out(1)


def linear_bwd_dgrad_bf16(
    dy_ag: jax.Array,
    indices: jax.Array,
    start: jax.Array | int,
    w2: jax.Array,
    group_sizes: jax.Array,
    gate_up: jax.Array,
    row_scale: jax.Array,
    *,
    tiles: Bf16DgradTiles | None = None,
    vmem_limit_bytes: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Fused BF16 gathered W2 dgrad + FP32 SwiGLU * row_scale backward."""
  num_experts, size_f, size_d = w2.shape
  size_m = gate_up.shape[0]
  if tiles is None:
    resolved_default = resolve_bf16_dgrad_tiles(
        size_m, size_f, size_d, vmem_limit_bytes=vmem_limit_bytes
    )
    tiles = (
        resolved_default
        if resolved_default is not None
        else DEFAULT_BF16_DGRAD_TILES
    )
  if w2.dtype != jnp.bfloat16:
    raise ValueError(f"w2 must be bfloat16; got {w2.dtype}.")
  if (
      dy_ag.ndim != 3
      or dy_ag.shape[1] * LANES != size_d
      or dy_ag.shape[2] != LANES
      or dy_ag.dtype != jnp.bfloat16
  ):
    raise ValueError(
        f"dy_ag must be bf16 [N, {size_d // LANES}, {LANES}]; got"
        f" {dy_ag.shape}/{dy_ag.dtype}."
    )
  if (
      gate_up.shape != (size_m, 2 * size_f)
      or gate_up.dtype != jnp.bfloat16
      or size_m <= 0
      or size_m % _SUBLANE
  ):
    raise ValueError(
        f"gate_up must be bf16 [M, {2 * size_f}], M > 0 and M % {_SUBLANE} == 0;"
        f" got {gate_up.shape}/{gate_up.dtype}."
    )
  if tiles.tile_rows <= 0 or tiles.bucket_rows <= 0:
    raise ValueError(
        f"tile_rows ({tiles.tile_rows}) and bucket_rows ({tiles.bucket_rows})"
        " must be positive."
    )
  tile_rows = min(tiles.tile_rows, size_m)
  bucket_rows = math.gcd(tile_rows, tiles.bucket_rows)
  if tile_rows % _SUBLANE or bucket_rows % _SUBLANE or tile_rows % bucket_rows:
    raise ValueError(
        f"tile_rows ({tile_rows}) and bucket_rows ({bucket_rows}) must be "
        f"multiples of {_SUBLANE}, with tile_rows a multiple of bucket_rows."
    )
  tile_k = min(tiles.tile_k, size_d)
  tile_d0 = tile_k // LANES
  if not _is_valid_tile_k(tile_k, size_d):
    raise ValueError(f"Unsupported tile_k {tile_k} for D {size_d}.")
  num_k = size_d // tile_k
  block_d0 = tile_d0
  row_blocks = dy_ag.shape[1] // block_d0
  tile_n = math.gcd(min(tiles.tile_n, size_f), size_f)
  if size_f % tile_n or tile_n % LANES:
    raise ValueError(f"Unsupported tile_n {tile_n} for F {size_f}.")
  num_panels = size_f // tile_n
  dot_k = tiles.dot_k
  if dot_k != 0 and (size_d % dot_k or dot_k % LANES):
    raise ValueError(f"Unsupported dot_k {dot_k} for D {size_d}.")
  max_gm = max_tiles(num_experts, size_m, tile_rows)
  idx_window = _cdiv(tile_rows, _IDX_ALIGN) * _IDX_ALIGN + _IDX_ALIGN
  if vmem_limit_bytes is None:
    vmem_limit_bytes = int(
        pltpu.get_tpu_info().vmem_capacity_bytes * _VMEM_BUDGET_FRACTION
    )
  resolved_tiles = dataclasses.replace(
      tiles,
      tile_rows=tile_rows,
      bucket_rows=bucket_rows,
      tile_n=tile_n,
      tile_k=tile_k,
      dot_k=dot_k,
  )
  est_vmem = estimate_bf16_dgrad_vmem_bytes(size_f, size_d, resolved_tiles)
  if est_vmem > vmem_limit_bytes:
    raise ValueError(
        f"linear_bwd_dgrad_bf16 scratch VMEM ({est_vmem / 1024**2:.2f} MiB)"
        f" exceeds limit ({vmem_limit_bytes / 1024**2:.2f} MiB) for"
        f" F={size_f}, D={size_d}, tiles={resolved_tiles}."
    )

  indices = indices.astype(jnp.int32)
  num_indices = indices.shape[0]
  indices = jnp.pad(
      indices, (0, max(-num_indices % _IDX_ALIGN, idx_window - num_indices))
  )
  max_win_start = indices.shape[0] - idx_window
  dy_view = dy_ag.reshape(-1, 1, block_d0, LANES)
  w_flat = w2.reshape(num_experts * size_f, size_d)
  gs = group_sizes.astype(jnp.int32)
  scalars = (gs, jnp.asarray(start, jnp.int32).reshape(1))
  grid_gm = jnp.maximum(num_tiles(gs, tile_rows), 1)
  mat = getattr(jax.typeof(dy_ag), "manual_axis_type", None)
  out_shape = (
      jax.ShapeDtypeStruct(
          (size_m, 2 * size_f), jnp.bfloat16, manual_axis_type=mat
      ),
      jax.ShapeDtypeStruct((size_m, 1), jnp.float32, manual_axis_type=mat),
      jax.ShapeDtypeStruct(
          (size_m, size_f), jnp.bfloat16, manual_axis_type=mat
      ),
      jax.ShapeDtypeStruct(
          (size_m, size_d), jnp.bfloat16, manual_axis_type=mat
      ),
  )
  hbm = pl.BlockSpec(memory_space=pltpu.HBM)
  dma = pltpu.SemaphoreType.DMA
  num_w_bufs = 1 if tiles.stream_w else 2
  num_w_sems = num_panels if tiles.stream_w else 2
  scratch_shapes = [
      pltpu.SMEM((8,), jnp.int32),  # meta_ref
      pltpu.SMEM((max_gm + 1,), jnp.int32),  # gm_to_m
      pltpu.SMEM((max_gm,), jnp.int32),  # gm_to_expert
      pltpu.SMEM((max_gm,), jnp.int32),  # gm_to_wload
      pltpu.SMEM((num_experts,), jnp.int32),  # wload_to_expert
      pltpu.SMEM((2 * idx_window,), jnp.int32),  # idx_smem
      dma((2,)),  # idx_sem
      pltpu.VMEM((row_blocks, tile_rows, block_d0, LANES), jnp.bfloat16),  # gbuf
      dma((1,)),  # row_sem
      pltpu.VMEM((num_w_bufs, size_f, size_d), jnp.bfloat16),  # w_buf
      dma((num_w_sems,)),  # w_sem
      pltpu.VMEM((2, tile_rows, 2 * size_f), jnp.bfloat16),  # bank_buf
      pltpu.VMEM((2, tile_rows, 1), jnp.float32),  # coef_buf
      dma((2, 2)),  # in_sem
      pltpu.VMEM((2, 2, tile_rows, tile_n), jnp.bfloat16),  # ggo_buf
      dma((2, 2)),  # ggo_sem
      pltpu.VMEM((num_panels, 2, _SUBLANE, tile_n), jnp.bfloat16),  # partial_ggo
      pltpu.VMEM((2, tile_rows, tile_n), jnp.bfloat16),  # hid_buf
      dma((2,)),  # hid_sem
      pltpu.VMEM((num_panels, _SUBLANE, tile_n), jnp.bfloat16),  # partial_hid
      pltpu.VMEM((2, tile_rows, 1), jnp.float32),  # gc_buf
      dma((2,)),  # gc_sem
      pltpu.VMEM((_SUBLANE, 1), jnp.float32),  # partial_gc
      pltpu.VMEM((tile_rows, size_d), jnp.bfloat16),  # x2d_buf
      dma((1,)),  # dy_sem
      pltpu.VMEM((_SUBLANE, size_d), jnp.bfloat16),  # partial_dy
  ]
  inputs = [
      indices,
      dy_view,
      w_flat,
      gate_up,
      row_scale.reshape(size_m, 1).astype(jnp.float32),
  ]
  st = _Bf16DgradStatic(
      num_experts=num_experts,
      size_f=size_f,
      size_d=size_d,
      tile_rows=tile_rows,
      bucket_rows=bucket_rows,
      tile_n=tile_n,
      tile_k=tile_k,
      num_k=num_k,
      dot_k=dot_k,
      idx_window=idx_window,
      max_win_start=max_win_start,
      row_blocks=row_blocks,
      block_d0=block_d0,
      stream_w=tiles.stream_w,
      prefetch_p=tiles.prefetch_p,
      relayout_step=tiles.relayout_step,
      swiglu_step=tiles.swiglu_step,
  )
  flops = 2 * size_m * size_d * size_f
  bytes_accessed = (
      size_m * size_d * 4
      + num_experts * size_f * size_d * 2
      + size_m * 5 * size_f * 2
  )
  dk_tag = f"-dk_{dot_k}" if dot_k else ""
  sw_tag = "-sw" if tiles.stream_w else ""
  return pl.pallas_call(
      functools.partial(_bf16_dgrad_kernel, st=st),
      out_shape=out_shape,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=len(scalars),
          grid=(grid_gm,),
          in_specs=[hbm] * len(inputs),
          out_specs=(hbm, hbm, hbm, hbm),
          scratch_shapes=scratch_shapes,
      ),
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=vmem_limit_bytes,
          disable_bounds_checks=True,
          dimension_semantics=("arbitrary",),
      ),
      cost_estimate=pl.CostEstimate(
          flops=flops,
          bytes_accessed=bytes_accessed,
          transcendentals=size_m * size_f,
      ),
      name=(
          f"linear_bwd_dgrad_bf16-g_{num_experts}-m_{size_m}-d_{size_d}-f_{size_f}"
          f"-tr_{tile_rows}-tb_{bucket_rows}-tn_{tile_n}-tk_{tile_k}{dk_tag}{sw_tag}"
      ),
  )(*scalars, *inputs)


__all__ = [
    "Bf16DgradTiles",
    "DEFAULT_BF16_DGRAD_TILES",
    "estimate_bf16_dgrad_vmem_bytes",
    "linear_bwd_dgrad_bf16",
    "resolve_bf16_dgrad_tiles",
    "supports_bf16_bwd_gather",
]
