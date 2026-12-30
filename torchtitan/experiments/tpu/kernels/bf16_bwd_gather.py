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
"""Fused BF16 W2 backward: dY row gather + W2 dgrad + FP32 SwiGLU backward.

Replaces five separate BF16 ops / HBM round-trips in the MoE expert backward:
  1. `ragged_gather_tc_2d(grad_y)` -> `[M, D]` bf16
  2. `pre_act[:, :F]` and `pre_act[:, F:]` HBM slices
  3. `gmm_v2(dout, w2^T)` + SwiGLU backward -> `(d_gate, d_up, d_row_scale)`
  4. `jnp.concatenate([d_gate, d_up], axis=-1)` -> `[M, 2F]` bf16
  5. SwiGLU recomputation inside `tgmm_v2` for `dW2` (by also emitting
     `hidden = bf16(silu(gate) * up * row_scale)` `[M, F]`).

Because a BF16 `[F, D]` expert weight (28 MiB for F=2048, D=7168) cannot be
double-buffered in TPU7x's 64 MiB VMEM alongside the activation tiles,
`stream_w=True` keeps one `[F, D]` weight buffer in VMEM and streams the next
expert's `[tile_n, D]` row blocks in asynchronously as the current expert's
last tile finishes each block.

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


def _cdiv(a, b):
  return (a + b - 1) // b


def _floor_align(x: jax.Array) -> jax.Array:
  return (x // _SUBLANE) * _SUBLANE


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
  """Fills SMEM tables of the expert-aligned row tiles.

  Tile j of expert e (rows [o, o + n)) covers rows [max(o, a + j * tile_rows),
  min(o + n, a + (j + 1) * tile_rows)) with a = o rounded down to 32, so tiles
  only start unaligned at expert boundaries.
  """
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
  """Tile sizes of `linear_bwd_dgrad_bf16`.

  Attributes:
    tile_rows: Rows per tile (multiple of 32 and of `bucket_rows`).
    bucket_rows: Granularity of partial-tile compute buckets.
    tile_n: Output columns of `d_hidden` (out of F) per matmul, SwiGLU bwd, and
      weight-streaming block. Must divide F and be a multiple of 128.
    tile_k: Gathered columns (out of D) per relayout block; `tile_k // 128` must
      be a multiple of 8, or `tile_k == D`.
    dot_k: Optional K-blocking inside the `dot_general` loop (0 = full D).
    stream_w: Keep one `[F, D]` weight buffer in VMEM and stream the next
      expert's `[tile_n, D]` blocks asynchronously on the expert's last tile.
  """

  tile_rows: int = 256
  bucket_rows: int = 256
  tile_n: int = 1024
  tile_k: int = 1024
  dot_k: int = 0
  stream_w: bool = True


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
  """Estimates VMEM scratch bytes allocated by ``linear_bwd_dgrad_bf16``."""
  tile_rows = tiles.tile_rows
  num_w_bufs = 1 if tiles.stream_w else 2
  bf16_bytes = 2
  f32_bytes = 4
  gbuf = 2 * tile_rows * size_d * bf16_bytes
  w_buf = num_w_bufs * size_f * size_d * bf16_bytes
  bank_buf = 2 * tile_rows * (2 * size_f) * bf16_bytes
  coef_buf = 2 * tile_rows * LANES * f32_bytes
  ggo_buf = 2 * tile_rows * (2 * size_f) * bf16_bytes
  gc_buf = 2 * tile_rows * LANES * f32_bytes
  hidden_buf = 2 * tile_rows * size_f * bf16_bytes
  x2d_buf = 2 * tile_rows * size_d * bf16_bytes
  return (
      gbuf
      + w_buf
      + bank_buf
      + coef_buf
      + ggo_buf
      + gc_buf
      + hidden_buf
      + x2d_buf
  )


def _is_valid_tile_k(tile_k: int, size_d: int) -> bool:
  if tile_k <= 0 or tile_k % LANES != 0 or size_d % tile_k != 0:
    return False
  tile_d0 = tile_k // LANES
  rows_per_tok = tile_d0 // 2
  return (
      tile_d0 % 2 == 0
      and (tile_d0 % 8 == 0 or tile_k == size_d)
      and rows_per_tok > 0
      and (rows_per_tok % 8 == 0 or 8 % rows_per_tok == 0)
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


def _bf16_dgrad_kernel(*refs, st: _Bf16DgradStatic):
  """Kernel body over grid `(max(num_tiles, 1),)`."""
  (
      # Scalar prefetch.
      gs_ref,
      start_ref,
      # Inputs.
      idx_hbm,
      dy_hbm,
      w_hbm,
      bank_hbm,
      coef_hbm,
      # Outputs.
      ggo_hbm,
      gc_hbm,
      hidden_hbm,
      dy_out_hbm,
      # Scratch.
      num_ref,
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
      gc_buf,
      hidden_buf,
      x2d_buf,
      out_sem,
  ) = refs

  gm = pl.program_id(0)
  tile_rows = st.tile_rows
  num_k = st.num_k
  tile_k = st.tile_k
  tile_d0 = tile_k // LANES
  size_f = st.size_f
  num_w_blocks = size_f // st.tile_n

  def _window(g):
    row = start_ref[0] + gm_to_m[g]
    win = jnp.minimum(row // _IDX_ALIGN * _IDX_ALIGN, st.max_win_start)
    return win, row - win

  def _idx_copy(g, wslot):
    win, _ = _window(g)
    return pltpu.make_async_copy(
        idx_hbm.at[pl.ds(pl.multiple_of(win, _IDX_ALIGN), st.idx_window)],
        idx_smem.at[pl.ds(wslot * st.idx_window, st.idx_window)],
        idx_sem.at[wslot],
    )

  def _start_rows(g, slot):
    """Starts the row DMAs of tile g into gbuf slot, from index window g % 2."""
    m_s = gm_to_m[g]
    n = gm_to_m[g + 1] - m_s
    _, win_off = _window(g)
    base = (g % 2) * st.idx_window + win_off
    dst0 = m_s % _SUBLANE

    def _copy(src, dst):
      pltpu.make_async_copy(
          dy_hbm.at[pl.ds(src * st.row_blocks, st.row_blocks)],
          gbuf.at[pl.ds(slot * st.row_blocks, st.row_blocks), pl.ds(dst, 1)],
          row_sem.at[slot],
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

  def _wait_rows(g, slot):
    """Waits for the row DMAs of tile g into gbuf slot."""
    n = gm_to_m[g + 1] - gm_to_m[g]
    for b in reversed(range(tile_rows.bit_length())):
      size = 1 << b

      @pl.when((n & size) != 0)
      def _(size=size):
        rows = gbuf.at[pl.ds(slot * st.row_blocks, st.row_blocks), pl.ds(0, size)]
        pltpu.make_async_copy(rows, rows, row_sem.at[slot]).wait()

  in_pairs = ((bank_hbm, bank_buf), (coef_hbm, coef_buf))

  def _in_copies(g, slot):
    m_s = gm_to_m[g]
    a_s = pl.multiple_of(_floor_align(m_s), _SUBLANE)
    fetch = pl.multiple_of(_cdiv(gm_to_m[g + 1] - a_s, _SUBLANE) * _SUBLANE, _SUBLANE)
    return tuple(
        pltpu.make_async_copy(
            hbm.at[pl.ds(a_s, fetch)],
            buf.at[slot, pl.ds(0, fetch)],
            in_sem.at[slot, j],
        )
        for j, (hbm, buf) in enumerate(in_pairs)
    )

  def _w_copy(e, wslot):
    return pltpu.make_async_copy(
        w_hbm.at[pl.ds(pl.multiple_of(e * size_f, size_f), size_f)],
        w_buf.at[wslot],
        w_sem.at[wslot],
    )

  def _w_block_copy(e, b):
    row = pl.multiple_of(e * size_f + b * st.tile_n, st.tile_n)
    return pltpu.make_async_copy(
        w_hbm.at[pl.ds(row, st.tile_n)],
        w_buf.at[0, pl.ds(b * st.tile_n, st.tile_n)],
        w_sem.at[b],
    )

  out_pairs = (
      (ggo_buf, ggo_hbm),
      (gc_buf, gc_hbm),
      (hidden_buf, hidden_hbm),
      (x2d_buf, dy_out_hbm),
  )

  def _out_copies(g, slot):
    m_s = gm_to_m[g]
    m_e = gm_to_m[g + 1]
    a_s = pl.multiple_of(_floor_align(m_s), _SUBLANE)
    is_last = g == num_ref[0] - 1
    end = jnp.where(is_last, _cdiv(m_e, _SUBLANE) * _SUBLANE, _floor_align(m_e))
    n = pl.multiple_of(end - a_s, _SUBLANE)
    copies = [
        pltpu.make_async_copy(
            buf.at[slot, pl.ds(0, n)],
            hbm.at[pl.ds(a_s, n)],
            out_sem.at[slot, j],
        )
        for j, (buf, hbm) in enumerate(out_pairs)
    ]
    return copies, n

  def _start_outs(g, slot):
    copies, n = _out_copies(g, slot)

    @pl.when(n > 0)
    def _():
      for c in copies:
        c.start()

  def _wait_outs(g, slot):
    copies, n = _out_copies(g, slot)

    @pl.when(n > 0)
    def _():
      for c in copies:
        c.wait()

  @pl.when(gm == 0)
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
    num_ref[0] = num_gm0
    num_ref[1] = num_wload0

    @pl.when(num_gm0 > 0)
    def _():
      e0 = wload_to_expert[0]
      if st.stream_w:
        for b in range(num_w_blocks):
          _w_block_copy(e0, b).start()
      else:
        _w_copy(e0, 0).start()
      idx_c = _idx_copy(0, 0)
      idx_c.start()
      idx_c.wait()
      _start_rows(0, 0)
      for c in _in_copies(0, 0):
        c.start()

      @pl.when(num_gm0 > 1)
      def _():
        _idx_copy(1, 1).start()

  num_gm = num_ref[0]
  num_wload = num_ref[1]

  @pl.when(gm < num_gm)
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
    next_gm = jnp.minimum(gm + 1, num_gm - 1)
    stream_next_w = jnp.logical_and(
        jnp.logical_and(has_next, gm_to_expert[next_gm] != e),
        wload + 1 < num_wload,
    )

    with jax.named_scope("wait_in"):
      _wait_rows(gm, slot)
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
    @jax.named_scope("prefetch")
    def _():
      _idx_copy(gm + 1, 1 - slot).wait()
      _start_rows(gm + 1, 1 - slot)
      for c in _in_copies(gm + 1, 1 - slot):
        c.start()

      @pl.when(gm + 2 < num_gm)
      def _():
        _idx_copy(gm + 2, slot).start()

    @pl.when(gm >= 2)
    def _():
      _wait_outs(gm - 2, slot)

    a_s = _floor_align(m_s)
    lo = m_s - a_s
    hi = m_e - a_s

    def _compute(bucket_m: int):
      # 1. Relayout gathered 3D bf16 rows into x2d_buf[slot] (also DMAed out
      #    as dy_out_hbm for tgmm_w2).
      with jax.named_scope("relayout"):
        for k in range(num_k):
          cols = slice(k * tile_k, (k + 1) * tile_k)
          x2d_buf[slot, :bucket_m, cols] = relayout.load_3d_as_2d(
              gbuf.at[slot * num_k + k], bucket_m, tile_d0
          )

      # 2. BF16 W2 dgrad (FP32 accum) + FP32 SwiGLU * row_scale backward +
      #    emit hidden_bf16, tile_n columns at a time.
      coef = coef_buf[slot, :bucket_m, :]
      dcoef = jnp.zeros((bucket_m, 1), jnp.float32)
      for b in range(num_w_blocks):
        n0 = b * st.tile_n
        n1 = n0 + st.tile_n
        if st.stream_w:

          @pl.when(is_new_expert)
          def _wait_w_blk():
            _w_block_copy(e, b).wait()

        with jax.named_scope("dact"):
          if st.dot_k == 0 or st.dot_k >= st.size_d:
            d_hidden = lax.dot_general(
                x2d_buf[slot, :bucket_m, :],
                w_buf[wslot, n0:n1, :],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
          else:
            d_hidden = jnp.zeros((bucket_m, st.tile_n), jnp.float32)
            for k0 in range(0, st.size_d, st.dot_k):
              k1 = k0 + st.dot_k
              d_hidden = d_hidden + lax.dot_general(
                  x2d_buf[slot, :bucket_m, k0:k1],
                  w_buf[wslot, n0:n1, k0:k1],
                  (((1,), (1,)), ((), ())),
                  preferred_element_type=jnp.float32,
              )

        if st.stream_w:

          @pl.when(stream_next_w)
          def _start_w_blk():
            _w_block_copy(wload_to_expert[wload + 1], b).start()

        with jax.named_scope("swiglu_bwd"):
          gate = bank_buf[slot, :bucket_m, n0:n1].astype(jnp.float32)
          up = bank_buf[slot, :bucket_m, size_f + n0 : size_f + n1].astype(jnp.float32)
          sig = jax.lax.logistic(gate)
          silu = gate * sig
          act = silu * up
          dcoef = dcoef + jnp.sum(act * d_hidden, axis=1, keepdims=True)
          dhs = d_hidden * coef
          ggo_buf[slot, :bucket_m, n0:n1] = (
              dhs * up * sig * (1.0 + gate * (1.0 - sig))
          ).astype(jnp.bfloat16)
          ggo_buf[slot, :bucket_m, size_f + n0 : size_f + n1] = (
              dhs * silu
          ).astype(jnp.bfloat16)
          hidden_buf[slot, :bucket_m, n0:n1] = (act * coef).astype(jnp.bfloat16)

      gc_buf[slot, :bucket_m, :] = dcoef

    num_buckets = tile_rows // st.bucket_rows
    bucket_idx = jnp.maximum(0, (hi - 1) // st.bucket_rows)
    lax.switch(
        bucket_idx,
        [functools.partial(_compute, bucket_m=st.bucket_rows * (i + 1)) for i in range(num_buckets)],
    )

    @pl.when(jnp.logical_and(gm > 0, lo > 0))
    @jax.named_scope("merge")
    def _():
      blk = pl.multiple_of(a_s - _floor_align(gm_to_m[prev_gm]), _SUBLANE)
      for buf, _ in out_pairs:
        cur = buf[slot, :_SUBLANE, :]
        prev = buf[1 - slot, pl.ds(blk, _SUBLANE), :]
        r = lax.broadcasted_iota(jnp.int32, cur.shape, 0)
        buf[slot, :_SUBLANE, :] = jnp.where(r < lo, prev, cur)

    _start_outs(gm, slot)

  @pl.when(gm == pl.num_programs(0) - 1)
  def _epilogue():
    @pl.when(num_gm > 0)
    def _():
      _wait_outs(num_gm - 1, (num_gm - 1) % 2)

      @pl.when(num_gm > 1)
      def _():
        _wait_outs(num_gm - 2, num_gm % 2)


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
  """Fused BF16 gathered W2 dgrad + FP32 SwiGLU * row_scale backward.

  Args:
    dy_ag: `[N, D // 128, 128]` bf16 cotangent of the top-k combined output.
    indices: `[num_indices]` int32 token id of each sorted slot.
    start: Sorted slot offset of row 0.
    w2: `[E, F, D]` bf16 W2 weights.
    group_sizes: `[E]` int32 routed rows per expert.
    gate_up: `[M, 2F]` bf16 W1/W3 pre-activation `[gate | up]`.
    row_scale: `[M]` or `[M, 1]` f32 routing weights.
    tiles: Optional tile sizes (`DEFAULT_BF16_DGRAD_TILES` by default).
    vmem_limit_bytes: Optional Pallas VMEM limit.

  Returns:
    `(d_gate_up [M, 2F] bf16, d_row_scale [M, 1] f32, hidden [M, F] bf16,
      dy_out [M, D] bf16)`. Rows past `sum(group_sizes)` are undefined.
  """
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
  indices = jnp.pad(indices, (0, max(-num_indices % _IDX_ALIGN, idx_window - num_indices)))
  max_win_start = indices.shape[0] - idx_window
  dy_view = dy_ag.reshape(-1, 1, block_d0, LANES)
  w_flat = w2.reshape(num_experts * size_f, size_d)
  gs = group_sizes.astype(jnp.int32)
  scalars = (gs, jnp.asarray(start, jnp.int32).reshape(1))
  grid_gm = jnp.maximum(num_tiles(gs, tile_rows), 1)
  mat = jax.typeof(dy_ag).manual_axis_type
  out_shape = (
      jax.ShapeDtypeStruct((size_m, 2 * size_f), jnp.bfloat16, manual_axis_type=mat),
      jax.ShapeDtypeStruct((size_m, 1), jnp.float32, manual_axis_type=mat),
      jax.ShapeDtypeStruct((size_m, size_f), jnp.bfloat16, manual_axis_type=mat),
      jax.ShapeDtypeStruct((size_m, size_d), jnp.bfloat16, manual_axis_type=mat),
  )
  hbm = pl.BlockSpec(memory_space=pltpu.HBM)
  num_w_bufs = 1 if tiles.stream_w else 2
  num_w_sems = (size_f // tile_n) if tiles.stream_w else 2
  scratch_shapes = [
      pltpu.SMEM((2,), jnp.int32),  # num_ref
      pltpu.SMEM((max_gm + 1,), jnp.int32),  # gm_to_m
      pltpu.SMEM((max_gm,), jnp.int32),  # gm_to_expert
      pltpu.SMEM((max_gm,), jnp.int32),  # gm_to_wload
      pltpu.SMEM((num_experts,), jnp.int32),  # wload_to_expert
      pltpu.SMEM((2 * idx_window,), jnp.int32),  # idx_smem
      pltpu.SemaphoreType.DMA((2,)),  # idx_sem
      pltpu.VMEM((2 * row_blocks, tile_rows, block_d0, LANES), jnp.bfloat16),  # gbuf
      pltpu.SemaphoreType.DMA((2,)),  # row_sem
      pltpu.VMEM((num_w_bufs, size_f, size_d), jnp.bfloat16),  # w_buf
      pltpu.SemaphoreType.DMA((num_w_sems,)),  # w_sem
      pltpu.VMEM((2, tile_rows, 2 * size_f), jnp.bfloat16),  # bank_buf
      pltpu.VMEM((2, tile_rows, 1), jnp.float32),  # coef_buf
      pltpu.SemaphoreType.DMA((2, 2)),  # in_sem
      pltpu.VMEM((2, tile_rows, 2 * size_f), jnp.bfloat16),  # ggo_buf
      pltpu.VMEM((2, tile_rows, 1), jnp.float32),  # gc_buf
      pltpu.VMEM((2, tile_rows, size_f), jnp.bfloat16),  # hidden_buf
      pltpu.VMEM((2, tile_rows, size_d), jnp.bfloat16),  # x2d_buf
      pltpu.SemaphoreType.DMA((2, 4)),  # out_sem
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
