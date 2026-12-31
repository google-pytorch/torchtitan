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
"""Expert-visit x full-K panel Pallas TPU7x BF16 gather + W13 gate/up GMM.

Eliminates `ragged_gather_tc_2d` before both `w13_fwd` (Forward) and
`w13_remat` (Backward) in DeepSeek-V3 BF16 Ring-of-Experts (`gmm_v2_swiglu.py`),
while avoiding the 4x BF16 weight re-read trap of K-innermost `tk=1024, num_n=1`
(`gmmv2_kernel.py::gather_gate_gmm`).

Schedule (adapted from `gmm_ws_gate.py` for pure BF16 + optional `x_0_2d` write):
  1. 1D grid over expert-aligned visits of up to `max_rows` (default 1024)
     routed slots. At `EP=16` (`~2,048` rows/expert), each expert spans ~2
     visits instead of 4 `tm=512` tiles, reading `W13` (`0.94 GB`) only ~2x
     while reading `x` (`0.47 GB`) only 1x directly from 3D `[N, D // 128, 128]`.
  2. In `vmem_2d` mode (`x_buffers=1`), gathered 3D slabs `gbuf [7, 1024, 8, 128]`
     (`14.0 MiB`) are relayouted once per visit into `x2d_buf [1024, 7168]`
     (`14.0 MiB`), freeing `gbuf` at panel `p = 1` to prefetch visit `v + 1`'s
     3D token rows across panels `1 .. num_panels - 1`.
  3. Loops `p` over `F // panel_n` full-K column panels (`panel_n=256`,
     `num_panels=8`), double-buffering `W_gate[:, p*pn:(p+1)*pn]` and
     `W_up[:, F+p*pn:F+(p+1)*pn]` (`w_buf = 14.0 MiB`) with cross-expert
     lookahead.
  4. Two entrypoints:
     - `bf16_gather_gate_swiglu_fwd`: computes FP32 `silu(gate) * up * row_scale`
       and writes `hidden_0 [size_m, F]` BF16 (`~44.25 MiB` named VMEM).
     - `bf16_gather_gate_remat_and_x`: writes `pre_act [size_m, 2F]` BF16 for
       `linear_bwd_dgrad_bf16` AND streams out `x_0_2d [size_m, D]` BF16 directly
       from `x2d_buf` for `tgmm_w13` (`~44.94 MiB` named VMEM, zero extra 14 MiB
       output buffer).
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

try:
  from torchtitan.experiments.tpu.kernels import lineage_relayout as relayout
except ImportError:
  import lineage_relayout as relayout  # type: ignore[no-redef]

LANES = 128
_SUBLANE = 32  # Safe multiple of 16-row BF16 2D HBM sublane tiling.
_IDX_ALIGN = 128  # Alignment of dynamic 1D int32 HBM slices.
_ISSUE_UNROLL = 16  # Row gather DMAs issued per loop iteration.
_MXU_COLS = 256  # TPU7x MXU column width.


@dataclasses.dataclass(frozen=True)
class Bf16GatherGateConfig:
  """Configuration for BF16 `bf16_gather_gate_swiglu_fwd` & `remat_and_x`.

  Attributes:
    panel_n: Gate/Up columns per panel (each panel computes `panel_n` gate +
      `panel_n` up columns). Must divide `F` and be a multiple of 128.
    max_rows: Maximum routed slot rows per visit (multiple of 32).
    w_buffers: Number of weight panel buffers in VMEM (2 or 3).
    x_buffers: Number of 3D token-gather (`gbuf`) buffers in VMEM (1 or 2).
    row_bucket: Row bucket granularity for `lax.switch` (multiple of 32, <=4
      buckets recommended to avoid Mosaic register spill cliffs).
    dot_m_step: M-tile step per `lax.dot_general` call (default 256).
    tile_k: Contracting-dim slab width for 3D->2D VMEM relayout (`tile_k // 128`
      must be a multiple of 8 dividing `D`).
    split: Visit-splitting policy within each expert (`"greedy"`, `"even"`, or
      `"min_tail"`).
    min_tail: Minimum tail visit size for `split="min_tail"` before falling back
      to `"even"` split.
    relayout_mode: `"vmem_2d"` (relayout once per visit into `x2d_buf`, required
      when emitting `x_0_2d`) or `"direct_concat"` (relayout into VREGs per
      panel without allocating `x2d_buf`).
    vmem_limit_bytes: Optional Pallas VMEM limit (defaults to `0.98 * 64 MiB`).
  """

  panel_n: int = 256
  max_rows: int = 1024
  w_buffers: int = 2
  x_buffers: int = 1
  out_buffers: int = 2
  row_bucket: int = 256
  dot_m_step: int = 256
  tile_k: int = 1024
  dot_k: int = 0
  split: str = "min_tail"
  min_tail: int = 512
  relayout_mode: str = "vmem_2d"
  use_1desc_wait: bool = True
  xb1_prefetch_p: int = 0
  vmem_limit_bytes: int | None = None


DEFAULT_BF16_GATHER_GATE_CONFIG = Bf16GatherGateConfig()


def _cdiv(a, b):
  return (a + b - 1) // b


def _align_to(x: int, a: int) -> int:
  return ((x + a - 1) // a) * a


def _floor_align(x: jax.Array) -> jax.Array:
  return (x // _SUBLANE) * _SUBLANE


def _append_3d_chunk_cols(
    cols: list[jax.Array], ref: Any, m0: int, tm: int, tile_d0: int
) -> None:
  """Appends 2D column slices for tokens `[m0, m0 + tm)` from `ref`."""
  pack = relayout.packing(ref.dtype)
  rows_per_tok = tile_d0 // pack
  x2d = ref.bitcast(jnp.uint32).reshape(-1, LANES)
  stride = pack * rows_per_tok
  base_row = m0 * rows_per_tok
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


def _load_3d_chunk_as_2d(ref: Any, m0: int, tm: int, tile_d0: int) -> jax.Array:
  """Loads tokens `[m0, m0 + tm)` from VMEM `[max_rows, tile_d0, 128]` as 2D."""
  cols: list[jax.Array] = []
  _append_3d_chunk_cols(cols, ref, m0, tm, tile_d0)
  return jnp.concatenate(cols, axis=-1)


def _load_3d_all_k_as_2d(
    gbuf: Any, base_k_slot: Any, num_k: int, m0: int, tm: int, tile_d0: int
) -> jax.Array:
  """Loads tokens `[m0, m0 + tm)` across all `num_k` K-slabs as a 2D array."""
  cols: list[jax.Array] = []
  for k in range(num_k):
    _append_3d_chunk_cols(cols, gbuf.at[base_k_slot + k], m0, tm, tile_d0)
  return jnp.concatenate(cols, axis=-1)


def count_visits(group_sizes: jax.Array, max_rows: int) -> jax.Array:
  """Returns the dynamic number of visits, matching `_fill_visits`."""
  gs = group_sizes.astype(jnp.int32)
  m_off = jnp.cumsum(gs) - gs
  n_tiles = jnp.where(
      gs > 0, (gs + (m_off % _SUBLANE) + max_rows - 1) // max_rows, 0
  )
  return jnp.sum(n_tiles, dtype=jnp.int32)


def max_visits_bound(num_experts: int, size_m: int, max_rows: int) -> int:
  """Static upper bound on the number of visits."""
  return num_experts + _cdiv(size_m, max_rows) + 1


def _fill_visits(
    gs_ref: Any,
    v2m_ref: Any,
    v2e_ref: Any,
    *,
    num_experts: int,
    max_rows: int,
    split: str = "min_tail",
    min_tail: int = 512,
) -> jax.Array:
  """Populates `v2m_ref` and `v2e_ref` in SMEM and returns `num_visits`."""
  v2m_ref[0] = jnp.int32(0)

  def fill_expert(e, carry):
    v_idx, m_off = carry
    size = gs_ref[e]
    end_m = m_off + size
    eff_rows = size + (m_off % _SUBLANE)
    n_tiles = jnp.where(size > 0, (eff_rows + max_rows - 1) // max_rows, 0)
    if split in ("min_tail", "policy"):
      rem = eff_rows - (n_tiles - 1) * max_rows
      use_even = jnp.logical_and(n_tiles > 1, rem < min_tail)
    else:
      use_even = jnp.bool_(split == "even")

    def fill_tile(i, cur):
      t = v_idx + i
      aligned_cur = _floor_align(cur)
      greedy_nxt = jnp.minimum(aligned_cur + max_rows, end_m)
      if split == "greedy":
        nxt = greedy_nxt
      else:
        rem_tiles = n_tiles - i
        rem_rows = end_m - aligned_cur
        even_blocks = (_cdiv(rem_rows, _SUBLANE) + rem_tiles - 1) // rem_tiles
        step = jnp.minimum(even_blocks * _SUBLANE, max_rows)
        even_nxt = jnp.where(
            rem_tiles <= 1, end_m, jnp.minimum(aligned_cur + step, end_m)
        )
        nxt = (
            even_nxt
            if split == "even"
            else jnp.where(use_even, even_nxt, greedy_nxt)
        )
      v2m_ref[t] = cur
      v2m_ref[t + 1] = nxt
      v2e_ref[t] = e
      return nxt

    lax.fori_loop(0, n_tiles, fill_tile, m_off)
    return v_idx + n_tiles, end_m

  num_visits, _ = lax.fori_loop(
      0, num_experts, fill_expert, (jnp.int32(0), jnp.int32(0))
  )
  v2e_ref[num_visits] = jnp.int32(0)
  return num_visits


@dataclasses.dataclass(frozen=True)
class _StaticConfig:
  """Static compile-time parameters for `_bf16_ws_gate_kernel`."""

  mode: str  # "fwd_swiglu" | "remat_only" | "remat_and_x"
  num_experts: int
  size_k: int
  size_n: int
  half_n: int
  panel_n: int
  num_panels: int
  max_rows: int
  row_bucket: int
  dot_m_step: int
  buckets: tuple[int, ...]
  tail_buckets_1024: tuple[int, ...]
  w_buffers: int
  x_buffers: int
  out_buffers: int
  tile_k: int
  tile_d0: int
  num_k: int
  dot_k: int
  idx_window: int
  max_win_start: int
  split: str
  min_tail: int
  relayout_mode: str
  use_1desc_wait: bool = True
  xb1_prefetch_p: int = 0


def _bf16_ws_gate_kernel(*refs, st: _StaticConfig):
  """1D expert-visit x full-K panel BF16 gather + gate/up GMM kernel."""
  is_fwd = st.mode == "fwd_swiglu"
  emit_bank = not is_fwd
  emit_x2d = st.mode == "remat_and_x"
  use_vmem_2d = st.relayout_mode == "vmem_2d"

  it = iter(refs)
  # Scalar prefetch.
  gs_ref = next(it)
  start_ref = next(it)
  # HBM inputs.
  idx_hbm = next(it)
  x_hbm = next(it)
  w_hbm = next(it)
  coef_hbm = next(it) if is_fwd else None
  # HBM outputs.
  act_hbm = next(it) if is_fwd else None
  bank_hbm = next(it) if emit_bank else None
  x_out_hbm = next(it) if emit_x2d else None
  # Common SMEM + gather + weight scratch.
  meta_ref = next(it)
  v2m_ref = next(it)
  v2e_ref = next(it)
  idx_smem = next(it)
  idx_sem = next(it)
  gbuf = next(it)
  row_sem = next(it)
  x2d_buf = next(it) if use_vmem_2d else None
  w_buf = next(it)
  w_sem = next(it)
  # Mode-specific scratch.
  coef_buf = next(it) if is_fwd else None
  coef_sem = next(it) if is_fwd else None
  act_buf = next(it) if is_fwd else None
  act_sem = next(it) if is_fwd else None
  partial_act_buf = next(it) if is_fwd else None
  bank_buf = next(it) if emit_bank else None
  bank_sem = next(it) if emit_bank else None
  partial_bank_buf = next(it) if emit_bank else None
  partial_x_buf = next(it) if emit_x2d else None
  x_out_sem = next(it) if emit_x2d else None

  v = pl.program_id(0)
  max_rows = st.max_rows
  size_k = st.size_k
  half_n = st.half_n
  pn = st.panel_n
  num_panels = st.num_panels
  num_k = st.num_k
  tile_k = st.tile_k
  tile_d0 = st.tile_d0
  w_buffers = st.w_buffers
  out_buffers = st.out_buffers

  # meta_ref layout:
  # [0]: num_visits
  # [1]: wslot_base (starting w_buf slot for current visit when num_panels % wb != 0)
  # [2]: x_out_pending (rows in flight from x2d_buf -> x_out_hbm)
  # [3]: oslot_base (starting out slot for current visit when num_panels % ob != 0)
  # [4 .. 4 + out_buffers - 1]: out_pending (rows in flight per panel oslot)
  num_visits_i = 0
  wbase_i = 1
  xpending_i = 2
  obase_i = 3
  opending_i = 4

  def _window(g):
    row = start_ref[0] + v2m_ref[g]
    win = jnp.minimum(row // _IDX_ALIGN * _IDX_ALIGN, st.max_win_start)
    return win, row - win

  def _idx_copy(g, islot):
    win, _ = _window(g)
    return pltpu.make_async_copy(
        idx_hbm.at[pl.ds(pl.multiple_of(win, _IDX_ALIGN), st.idx_window)],
        idx_smem.at[pl.ds(islot * st.idx_window, st.idx_window)],
        idx_sem.at[islot],
    )

  def _start_rows(g, slot):
    """Issues 16-way unrolled 3D row gather DMAs for visit `g` into `gbuf`."""
    m_s = v2m_ref[g]
    n = v2m_ref[g + 1] - m_s
    _, win_off = _window(g)
    base = (g % 2) * st.idx_window + win_off
    dst0 = m_s % _SUBLANE

    def _copy(src, dst):
      pltpu.make_async_copy(
          x_hbm.at[pl.ds(src * num_k, num_k)],
          gbuf.at[pl.ds(slot * num_k, num_k), pl.ds(dst, 1)],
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
    """Waits for visit `g`'s gathered rows in `gbuf` slot `slot`."""
    n = v2m_ref[g + 1] - v2m_ref[g]
    if st.use_1desc_wait:

      @pl.when(n > 0)
      def _():
        rows = gbuf.at[pl.ds(slot * num_k, num_k), pl.ds(0, n)]
        pltpu.make_async_copy(rows, rows, row_sem.at[slot]).wait()
    else:
      for b in reversed(range(max_rows.bit_length())):
        size = 1 << b

        @pl.when((n & size) != 0)
        def _(size=size):
          rows = gbuf.at[pl.ds(slot * num_k, num_k), pl.ds(0, size)]
          pltpu.make_async_copy(rows, rows, row_sem.at[slot]).wait()

  def _coef_copy(g, slot):
    assert coef_hbm is not None and coef_buf is not None and coef_sem is not None
    m_s = v2m_ref[g]
    a_s = pl.multiple_of(_floor_align(m_s), _SUBLANE)
    fetch = pl.multiple_of(
        _cdiv(v2m_ref[g + 1] - a_s, _SUBLANE) * _SUBLANE, _SUBLANE
    )
    return pltpu.make_async_copy(
        coef_hbm.at[pl.ds(a_s, fetch)],
        coef_buf.at[slot, pl.ds(0, fetch)],
        coef_sem.at[slot],
    )

  def _start_w(e, p_idx, wslot):
    """Starts full-K gate and up weight panel DMAs into `w_buf[wslot]`."""
    p_i32 = jnp.asarray(p_idx, jnp.int32)
    row = pl.multiple_of(e * size_k, size_k)
    col0 = pl.multiple_of(p_i32 * pn, pn)
    col1 = pl.multiple_of(half_n + p_i32 * pn, pn)
    pltpu.make_async_copy(
        w_hbm.at[pl.ds(row, size_k), pl.ds(col0, pn)],
        w_buf.at[wslot, 0],
        w_sem.at[wslot],
    ).start()
    pltpu.make_async_copy(
        w_hbm.at[pl.ds(row, size_k), pl.ds(col1, pn)],
        w_buf.at[wslot, 1],
        w_sem.at[wslot],
    ).start()

  def _wait_w(wslot):
    w_all = w_buf.at[wslot]
    pltpu.make_async_copy(w_all, w_all, w_sem.at[wslot]).wait()

  def _wait_panel_out(oslot):
    n = pl.multiple_of(meta_ref[opending_i + oslot], _SUBLANE)

    @pl.when(n > 0)
    def _():
      if is_fwd:
        assert act_buf is not None and act_sem is not None
        ac = act_buf.at[oslot, pl.ds(0, n)]
        pltpu.make_async_copy(ac, ac, act_sem.at[oslot]).wait()
      else:
        assert bank_buf is not None and bank_sem is not None
        b0 = bank_buf.at[oslot, 0, pl.ds(0, n)]
        b1 = bank_buf.at[oslot, 1, pl.ds(0, n)]
        pltpu.make_async_copy(b0, b0, bank_sem.at[oslot, 0]).wait()
        pltpu.make_async_copy(b1, b1, bank_sem.at[oslot, 1]).wait()
      meta_ref[opending_i + oslot] = jnp.int32(0)

  def _wait_x_out():
    if emit_x2d:
      assert x2d_buf is not None and x_out_sem is not None
      n_xp = pl.multiple_of(meta_ref[xpending_i], _SUBLANE)

      @pl.when(n_xp > 0)
      def _():
        xb = x2d_buf.at[pl.ds(0, n_xp), :]
        pltpu.make_async_copy(xb, xb, x_out_sem.at[0]).wait()
        meta_ref[xpending_i] = jnp.int32(0)

  @pl.when(v == 0)
  @jax.named_scope("prologue")
  def _prologue():
    v2m_ref[0] = jnp.int32(0)
    _idx_copy(0, 0).start()
    num_v0 = _fill_visits(
        gs_ref,
        v2m_ref,
        v2e_ref,
        num_experts=st.num_experts,
        max_rows=max_rows,
        split=st.split,
        min_tail=st.min_tail,
    )
    meta_ref[num_visits_i] = num_v0
    meta_ref[wbase_i] = jnp.int32(0)
    meta_ref[xpending_i] = jnp.int32(0)
    meta_ref[obase_i] = jnp.int32(0)
    for ob_i in range(out_buffers):
      meta_ref[opending_i + ob_i] = jnp.int32(0)
    # Always await visit-0 index prefetch even when `num_v0 == 0` (all experts empty).
    _idx_copy(0, 0).wait()

    @pl.when(num_v0 > 0)
    def _():
      e0 = v2e_ref[0]
      _start_w(e0, 0, 0)
      _start_rows(0, 0)
      if is_fwd:
        _coef_copy(0, 0).start()
      for b in range(1, w_buffers - 1):
        _start_w(e0, b, b)

      @pl.when(num_v0 > 1)
      def _():
        _idx_copy(1, 1).start()

  num_visits = meta_ref[num_visits_i]

  @pl.when(v < num_visits)
  @jax.named_scope("visit")
  def _step():
    slot = v % 2
    x_slot = jnp.int32(0) if st.x_buffers == 1 else slot
    m_s = v2m_ref[v]
    m_e = v2m_ref[v + 1]
    e = v2e_ref[v]
    a_s = _floor_align(m_s)
    lo = m_s - a_s
    hi = m_e - a_s
    is_last_visit = v == num_visits - 1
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

    # 1. Wait for current visit's gathered rows (and row_scale in fwd).
    with jax.named_scope("wait_x"):
      _wait_rows(v, x_slot)
      if is_fwd:
        _coef_copy(v, slot).wait()

    # 2. Prefetch next visit's indices/coef (and rows if x_buffers == 2).
    @pl.when(v + 1 < num_visits)
    @jax.named_scope("prefetch_x")
    def _():
      _idx_copy(v + 1, 1 - slot).wait()
      if st.x_buffers > 1:
        _start_rows(v + 1, 1 - slot)
      if is_fwd:
        _coef_copy(v + 1, 1 - slot).start()

      @pl.when(v + 2 < num_visits)
      def _():
        _idx_copy(v + 2, slot).start()

    # 3. In `vmem_2d` mode, wait for prior `x_out_hbm` DMA, relayout 3D -> 2D
    #    once per visit (zeroing rows outside `[lo, hi)` to prevent NaN/stale
    #    bleed), and immediately stream `x2d_buf` out to `x_out_hbm` if requested.
    if use_vmem_2d:
      assert x2d_buf is not None
      _wait_x_out()
      with jax.named_scope("relayout_x"):
        for m0 in range(0, max_rows, _MXU_COLS):
          ms = min(_MXU_COLS, max_rows - m0)

          @pl.when(hi > m0)
          def _(m0=m0, ms=ms):
            r_iota = m0 + lax.broadcasted_iota(jnp.int32, (ms, 1), 0)
            valid_r = (
                jnp.logical_and(lo <= r_iota, r_iota < hi)
                if m0 == 0
                else (r_iota < hi)
            )
            for k in range(num_k):
              chunk_2d = _load_3d_chunk_as_2d(
                  gbuf.at[x_slot * num_k + k], m0, ms, tile_d0
              )
              x2d_buf[m0 : m0 + ms, k * tile_k : (k + 1) * tile_k] = jnp.where(
                  valid_r, chunk_2d, jnp.zeros_like(chunk_2d)
              )

      if emit_x2d:
        assert partial_x_buf is not None and x_out_hbm is not None and x_out_sem is not None
        keep_prev_xk = (
            lax.broadcasted_iota(jnp.int32, (_SUBLANE, tile_k), 0) < lo
        )

        @pl.when(has_lo)
        def _():
          for k in range(num_k):
            ks = slice(k * tile_k, (k + 1) * tile_k)
            x2d_buf[:_SUBLANE, ks] = jnp.where(
                keep_prev_xk, partial_x_buf[:, ks], x2d_buf[:_SUBLANE, ks]
            )

        @pl.when(has_tail_partial)
        def _():
          for k in range(num_k):
            ks = slice(k * tile_k, (k + 1) * tile_k)
            partial_x_buf[:, ks] = x2d_buf[pl.ds(last_blk, _SUBLANE), ks]

        @pl.when(has_write)
        def _():
          pltpu.make_async_copy(
              x2d_buf.at[pl.ds(0, n_write), :],
              x_out_hbm.at[pl.ds(out_row0, n_write), :],
              x_out_sem.at[0],
          ).start()
          meta_ref[xpending_i] = n_write

    # 4. Panel loop across `num_panels = F // panel_n` full-K weight panels.
    wbase = meta_ref[wbase_i]
    obase = meta_ref[obase_i]
    col_step = min(pn, _MXU_COLS)
    keep_prev = lax.broadcasted_iota(jnp.int32, (_SUBLANE, pn), 0) < lo
    base_k_slot = x_slot * num_k

    bucket_idx = jnp.int32(0)
    for b in st.buckets[:-1]:
      bucket_idx = bucket_idx + jnp.where(hi > b, jnp.int32(1), jnp.int32(0))
    bucket_idx_1024 = jnp.int32(0)
    for b in st.tail_buckets_1024[:-1]:
      bucket_idx_1024 = bucket_idx_1024 + jnp.where(
          hi > 1024 + b, jnp.int32(1), jnp.int32(0)
      )

    @pl.loop(0, num_panels)
    @jax.named_scope("panel")
    def _(p):
      orem = p % out_buffers
      if num_panels % out_buffers == 0:
        oslot = orem
      else:
        oslot = jnp.where(
            obase + orem >= out_buffers,
            obase + orem - out_buffers,
            obase + orem,
        )
      rem = p % w_buffers
      pf_rem = (p + w_buffers - 1) % w_buffers
      if num_panels % w_buffers == 0:
        cur_wslot = rem
        pf_wslot = pf_rem
      else:
        cur_wslot = jnp.where(
            wbase + rem >= w_buffers, wbase + rem - w_buffers, wbase + rem
        )
        pf_wslot = jnp.where(
            wbase + pf_rem >= w_buffers,
            wbase + pf_rem - w_buffers,
            wbase + pf_rem,
        )

      _wait_w(cur_wslot)
      pf_in_visit = p + w_buffers - 1 < num_panels
      pf_e = jnp.where(pf_in_visit, e, v2e_ref[v + 1])
      pf_p = jnp.where(
          pf_in_visit,
          p + w_buffers - 1,
          p + w_buffers - 1 - num_panels,
      )

      @pl.when(jnp.logical_or(pf_in_visit, v + 1 < num_visits))
      def _():
        _start_w(pf_e, pf_p, pf_wslot)

      if st.x_buffers == 1 and use_vmem_2d:
        pf_p = min(st.xb1_prefetch_p, max(0, num_panels - 1))

        @pl.when(jnp.logical_and(p == pf_p, v + 1 < num_visits))
        @jax.named_scope("prefetch_x_xb1")
        def _():
          _start_rows(v + 1, jnp.int32(0))

      _wait_panel_out(oslot)

      def _compute_range(base_m: int, span_m: int):
        with jax.named_scope(f"compute_m{base_m}_{span_m}"):
          m_step = min(span_m, st.dot_m_step)
          for off_m in range(0, span_m, m_step):
            m0 = base_m + off_m
            ms = min(m_step, span_m - off_m)
            rs = slice(m0, m0 + ms)
            if use_vmem_2d:
              assert x2d_buf is not None
              lhs_m = x2d_buf[rs, :]
            else:
              lhs_m = _load_3d_all_k_as_2d(
                  gbuf, base_k_slot, num_k, m0, ms, tile_d0
              )
            r_iota = m0 + lax.broadcasted_iota(jnp.int32, (ms, 1), 0)
            mask = (
                jnp.logical_and(lo <= r_iota, r_iota < hi)
                if m0 == 0
                else (r_iota < hi)
            )
            if is_fwd:
              assert coef_buf is not None
              c_tile = jnp.where(mask, coef_buf[slot, rs, :], 0.0)
            else:
              c_tile = None

            for c0 in range(0, pn, col_step):
              cs = slice(c0, c0 + col_step)
              if st.dot_k == 0 or st.dot_k >= size_k:
                acc0 = lax.dot_general(
                    lhs_m,
                    w_buf[cur_wslot, 0, :, cs],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                acc1 = lax.dot_general(
                    lhs_m,
                    w_buf[cur_wslot, 1, :, cs],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
              else:
                acc0 = jnp.zeros((ms, col_step), jnp.float32)
                acc1 = jnp.zeros((ms, col_step), jnp.float32)
                for k0 in range(0, size_k, st.dot_k):
                  ks_dot = slice(k0, k0 + st.dot_k)
                  acc0 = acc0 + lax.dot_general(
                      lhs_m[:, ks_dot],
                      w_buf[cur_wslot, 0, ks_dot, cs],
                      (((1,), (0,)), ((), ())),
                      preferred_element_type=jnp.float32,
                  )
                  acc1 = acc1 + lax.dot_general(
                      lhs_m[:, ks_dot],
                      w_buf[cur_wslot, 1, ks_dot, cs],
                      (((1,), (0,)), ((), ())),
                      preferred_element_type=jnp.float32,
                  )
              if is_fwd:
                assert act_buf is not None and c_tile is not None
                # Match tokamax gmm_v2_fusible(fuse_act="silu", f32) * row_scale:
                # pure FP32 silu(gate) * up * row_scale, single round to bf16.
                act_f32 = jax.nn.silu(acc0) * acc1 * c_tile
                act_buf[oslot, rs, cs] = jnp.where(mask, act_f32, 0.0).astype(
                    jnp.bfloat16
                )
              else:
                assert bank_buf is not None
                bank_buf[oslot, 0, rs, cs] = jnp.where(mask, acc0, 0.0).astype(
                    jnp.bfloat16
                )
                bank_buf[oslot, 1, rs, cs] = jnp.where(mask, acc1, 0.0).astype(
                    jnp.bfloat16
                )

      lax.switch(
          bucket_idx,
          [
              functools.partial(_compute_range, base_m=0, span_m=b)
              for b in st.buckets
          ],
      )
      if st.tail_buckets_1024:

        @pl.when(hi > 1024)
        def _():
          lax.switch(
              bucket_idx_1024,
              [
                  functools.partial(_compute_range, base_m=1024, span_m=b)
                  for b in st.tail_buckets_1024
              ],
          )

      if st.x_buffers == 1 and not use_vmem_2d:

        @pl.when(jnp.logical_and(p == num_panels - 1, v + 1 < num_visits))
        @jax.named_scope("prefetch_x_xb1_dc")
        def _():
          _start_rows(v + 1, jnp.int32(0))

      # Merge shared 32-row boundary sublane tile from previous visit and save
      # trailing partial 32-row sublane tile for next visit.
      if is_fwd:
        assert act_buf is not None and partial_act_buf is not None and act_hbm is not None and act_sem is not None

        @pl.when(has_lo)
        def _():
          act_buf[oslot, :_SUBLANE, :] = jnp.where(
              keep_prev,
              partial_act_buf[p],
              act_buf[oslot, :_SUBLANE, :],
          )

        @pl.when(has_tail_partial)
        def _():
          partial_act_buf[p] = act_buf[oslot, pl.ds(last_blk, _SUBLANE), :]

        @pl.when(has_write)
        def _():
          col0 = pl.multiple_of(p * pn, pn)
          pltpu.make_async_copy(
              act_buf.at[oslot, pl.ds(0, n_write), :],
              act_hbm.at[pl.ds(out_row0, n_write), pl.ds(col0, pn)],
              act_sem.at[oslot],
          ).start()
          meta_ref[opending_i + oslot] = n_write
      else:
        assert bank_buf is not None and partial_bank_buf is not None and bank_hbm is not None and bank_sem is not None

        @pl.when(has_lo)
        def _():
          bank_buf[oslot, 0, :_SUBLANE, :] = jnp.where(
              keep_prev,
              partial_bank_buf[p, 0],
              bank_buf[oslot, 0, :_SUBLANE, :],
          )
          bank_buf[oslot, 1, :_SUBLANE, :] = jnp.where(
              keep_prev,
              partial_bank_buf[p, 1],
              bank_buf[oslot, 1, :_SUBLANE, :],
          )

        @pl.when(has_tail_partial)
        def _():
          partial_bank_buf[p, 0] = bank_buf[
              oslot, 0, pl.ds(last_blk, _SUBLANE), :
          ]
          partial_bank_buf[p, 1] = bank_buf[
              oslot, 1, pl.ds(last_blk, _SUBLANE), :
          ]

        @pl.when(has_write)
        def _():
          col0 = pl.multiple_of(p * pn, pn)
          col1 = pl.multiple_of(half_n + p * pn, pn)
          pltpu.make_async_copy(
              bank_buf.at[oslot, 0, pl.ds(0, n_write), :],
              bank_hbm.at[pl.ds(out_row0, n_write), pl.ds(col0, pn)],
              bank_sem.at[oslot, 0],
          ).start()
          pltpu.make_async_copy(
              bank_buf.at[oslot, 1, pl.ds(0, n_write), :],
              bank_hbm.at[pl.ds(out_row0, n_write), pl.ds(col1, pn)],
              bank_sem.at[oslot, 1],
          ).start()
          meta_ref[opending_i + oslot] = n_write

    if num_panels % w_buffers != 0:
      step_rem = num_panels % w_buffers
      meta_ref[wbase_i] = jnp.where(
          wbase + step_rem >= w_buffers,
          wbase + step_rem - w_buffers,
          wbase + step_rem,
      )
    if num_panels % out_buffers != 0:
      ostep_rem = num_panels % out_buffers
      meta_ref[obase_i] = jnp.where(
          obase + ostep_rem >= out_buffers,
          obase + ostep_rem - out_buffers,
          obase + ostep_rem,
      )

  @pl.when(v == pl.num_programs(0) - 1)
  @jax.named_scope("epilogue")
  def _epilogue():
    for ob_i in range(out_buffers):
      _wait_panel_out(ob_i)
    _wait_x_out()


def _launch_bf16_gather_gate(
    mode: str,
    x_all_3d: jax.Array,
    token_ids: jax.Array,
    start: jax.Array | int,
    w13: jax.Array,
    group_sizes: jax.Array,
    *,
    size_m: int,
    row_scale: jax.Array | None = None,
    cfg: Bf16GatherGateConfig | None = None,
) -> Any:
  """Shared validator and `pl.pallas_call` launcher for BF16 gather+gate GMM."""
  if cfg is None:
    cfg = DEFAULT_BF16_GATHER_GATE_CONFIG
  if mode not in ("fwd_swiglu", "remat_only", "remat_and_x"):
    raise ValueError(f"Unsupported mode {mode!r}.")
  is_fwd = mode == "fwd_swiglu"
  emit_bank = not is_fwd
  emit_x2d = mode == "remat_and_x"

  if x_all_3d.ndim != 3 or x_all_3d.shape[-1] != LANES or x_all_3d.dtype != jnp.bfloat16:
    raise ValueError(
        f"x_all_3d must be bf16 [N, D // 128, 128]; got {x_all_3d.shape}/{x_all_3d.dtype}."
    )
  if w13.ndim != 3 or w13.dtype != jnp.bfloat16:
    raise ValueError(f"w13 must be bf16 [E, D, 2F]; got {w13.shape}/{w13.dtype}.")
  num_experts, size_k, size_n = w13.shape
  if x_all_3d.shape[1] * LANES != size_k:
    raise ValueError(
        f"x_all_3d shape {x_all_3d.shape} does not match w13 K={size_k}."
    )
  if size_n % (2 * LANES) != 0:
    raise ValueError(f"size_n ({size_n}) must be divisible by {2 * LANES}.")
  half_n = size_n // 2
  panel_n = cfg.panel_n
  if half_n % panel_n != 0 or panel_n % LANES != 0:
    raise ValueError(
        f"panel_n ({panel_n}) must divide F={half_n} and be a multiple of {LANES}."
    )
  num_panels = half_n // panel_n
  if cfg.w_buffers < 2 or cfg.w_buffers > num_panels:
    raise ValueError(
        f"w_buffers ({cfg.w_buffers}) must be in [2, {num_panels}]."
    )
  if cfg.x_buffers not in (1, 2):
    raise ValueError(f"x_buffers ({cfg.x_buffers}) must be 1 or 2.")
  if cfg.out_buffers < 2 or cfg.out_buffers > min(4, num_panels):
    raise ValueError(
        f"out_buffers ({cfg.out_buffers}) must be in [2, {min(4, num_panels)}]."
    )
  if cfg.split not in ("greedy", "even", "min_tail", "policy"):
    raise ValueError(f"Unsupported split {cfg.split!r}.")
  if cfg.relayout_mode not in ("vmem_2d", "direct_concat"):
    raise ValueError(f"Unsupported relayout_mode {cfg.relayout_mode!r}.")
  if emit_x2d and cfg.relayout_mode != "vmem_2d":
    raise ValueError("remat_and_x requires relayout_mode='vmem_2d'.")
  if size_m <= 0:
    raise ValueError(f"size_m ({size_m}) must be positive.")

  max_rows = min(cfg.max_rows, _align_to(size_m, _SUBLANE))
  if max_rows > 2048:
    raise ValueError(f"max_rows ({max_rows}) must be <= 2048 in BF16.")
  row_bucket = math.gcd(max_rows, cfg.row_bucket)
  if max_rows % _SUBLANE != 0 or row_bucket % _SUBLANE != 0:
    raise ValueError(
        f"max_rows ({max_rows}) and row_bucket ({row_bucket}) must be multiples"
        f" of {_SUBLANE}."
    )
  primary_max = min(max_rows, 1024)
  buckets = tuple(range(row_bucket, primary_max + 1, row_bucket))
  tail_buckets_1024 = (
      tuple(range(row_bucket, max_rows - 1024 + 1, row_bucket))
      if max_rows > 1024
      else ()
  )

  tile_k = min(cfg.tile_k, size_k)
  tile_d0 = tile_k // LANES
  if size_k % tile_k != 0:
    raise ValueError(f"tile_k ({tile_k}) must divide size_k ({size_k}).")
  relayout.check_tile_d0(
      tile_d0, full_d0=size_k // LANES, pack=relayout.packing(x_all_3d.dtype)
  )
  num_k = size_k // tile_k
  dot_k = cfg.dot_k
  if dot_k != 0 and (size_k % dot_k != 0 or dot_k % LANES != 0):
    raise ValueError(f"dot_k ({dot_k}) must divide size_k ({size_k}) and be a multiple of {LANES}.")
  use_vmem_2d = cfg.relayout_mode == "vmem_2d"

  padded_size_m = _align_to(size_m, _SUBLANE)
  if is_fwd:
    if row_scale is None:
      raise ValueError("row_scale is required for fwd_swiglu.")
    coef = row_scale.astype(jnp.float32).reshape(size_m, 1)
    if padded_size_m != size_m:
      coef = jnp.pad(coef, ((0, padded_size_m - size_m), (0, 0)))

  idx_window = _cdiv(max_rows, _IDX_ALIGN) * _IDX_ALIGN + _IDX_ALIGN
  indices = token_ids.astype(jnp.int32)
  num_indices = indices.shape[0]
  indices = jnp.pad(
      indices,
      (0, max(-num_indices % _IDX_ALIGN, idx_window - num_indices)),
  )
  max_win_start = indices.shape[0] - idx_window

  x_view = x_all_3d.reshape(-1, 1, tile_d0, LANES)
  w_flat = w13.reshape(num_experts * size_k, size_n)
  gs = group_sizes.astype(jnp.int32)
  scalars = (gs, jnp.asarray(start, jnp.int32).reshape(1))

  max_v = max_visits_bound(num_experts, padded_size_m, max_rows)
  num_v = count_visits(gs, max_rows)
  grid = (jnp.maximum(num_v, 1),)

  vmem_limit_bytes = cfg.vmem_limit_bytes
  if vmem_limit_bytes is None:
    vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.98)

  st = _StaticConfig(
      mode=mode,
      num_experts=num_experts,
      size_k=size_k,
      size_n=size_n,
      half_n=half_n,
      panel_n=panel_n,
      num_panels=num_panels,
      max_rows=max_rows,
      row_bucket=row_bucket,
      dot_m_step=cfg.dot_m_step,
      buckets=buckets,
      tail_buckets_1024=tail_buckets_1024,
      w_buffers=cfg.w_buffers,
      x_buffers=cfg.x_buffers,
      out_buffers=cfg.out_buffers,
      tile_k=tile_k,
      tile_d0=tile_d0,
      num_k=num_k,
      dot_k=dot_k,
      idx_window=idx_window,
      max_win_start=max_win_start,
      split=cfg.split,
      min_tail=cfg.min_tail,
      relayout_mode=cfg.relayout_mode,
      use_1desc_wait=cfg.use_1desc_wait,
      xb1_prefetch_p=cfg.xb1_prefetch_p,
  )

  dma = pltpu.SemaphoreType.DMA
  scratch_shapes: list[Any] = [
      pltpu.SMEM((16,), jnp.int32),  # meta_ref
      pltpu.SMEM((max_v + 1,), jnp.int32),  # v2m_ref
      pltpu.SMEM((max_v + 1,), jnp.int32),  # v2e_ref
      pltpu.SMEM((2 * idx_window,), jnp.int32),  # idx_smem
      dma((2,)),  # idx_sem
      pltpu.VMEM(
          (cfg.x_buffers * num_k, max_rows, tile_d0, LANES), jnp.bfloat16
      ),  # gbuf
      dma((cfg.x_buffers,)),  # row_sem
  ]
  if use_vmem_2d:
    scratch_shapes.append(pltpu.VMEM((max_rows, size_k), jnp.bfloat16))  # x2d_buf
  scratch_shapes.extend([
      pltpu.VMEM((cfg.w_buffers, 2, size_k, panel_n), jnp.bfloat16),  # w_buf
      dma((cfg.w_buffers,)),  # w_sem
  ])
  if is_fwd:
    scratch_shapes.extend([
        pltpu.VMEM((2, max_rows, 1), jnp.float32),  # coef_buf
        dma((2,)),  # coef_sem
        pltpu.VMEM((cfg.out_buffers, max_rows, panel_n), jnp.bfloat16),  # act_buf
        dma((cfg.out_buffers,)),  # act_sem
        pltpu.VMEM((num_panels, _SUBLANE, panel_n), jnp.bfloat16),  # partial_act
    ])
  if emit_bank:
    scratch_shapes.extend([
        pltpu.VMEM((cfg.out_buffers, 2, max_rows, panel_n), jnp.bfloat16),  # bank_buf
        dma((cfg.out_buffers, 2)),  # bank_sem
        pltpu.VMEM(
            (num_panels, 2, _SUBLANE, panel_n), jnp.bfloat16
        ),  # partial_bank
    ])
  if emit_x2d:
    scratch_shapes.extend([
        pltpu.VMEM((_SUBLANE, size_k), jnp.bfloat16),  # partial_x_buf
        dma((1,)),  # x_out_sem
    ])

  hbm = pl.BlockSpec(memory_space=pltpu.HBM)
  inputs: tuple[jax.Array, ...] = (
      (indices, x_view, w_flat, coef) if is_fwd else (indices, x_view, w_flat)
  )
  mat = getattr(jax.typeof(x_all_3d), "manual_axis_type", None)
  if is_fwd:
    out_shape: Any = jax.ShapeDtypeStruct(
        (padded_size_m, half_n), jnp.bfloat16, manual_axis_type=mat
    )
    out_specs: Any = hbm
    out_bytes = size_m * half_n * 2
  elif emit_x2d:
    out_shape = (
        jax.ShapeDtypeStruct(
            (padded_size_m, size_n), jnp.bfloat16, manual_axis_type=mat
        ),
        jax.ShapeDtypeStruct(
            (padded_size_m, size_k), jnp.bfloat16, manual_axis_type=mat
        ),
    )
    out_specs = (hbm, hbm)
    out_bytes = size_m * (size_n + size_k) * 2
  else:
    out_shape = jax.ShapeDtypeStruct(
        (padded_size_m, size_n), jnp.bfloat16, manual_axis_type=mat
    )
    out_specs = hbm
    out_bytes = size_m * size_n * 2

  flops = 2 * size_m * size_k * size_n
  bytes_accessed = (
      num_experts * size_k * size_n * 2
      + size_m * size_k * 2
      + out_bytes
  )
  name = (
      f"bf16_gather_gate_{mode}-g_{num_experts}-m_{size_m}-k_{size_k}-n_{size_n}"
      f"-mr_{max_rows}-pn_{panel_n}-wb_{cfg.w_buffers}-xb_{cfg.x_buffers}"
      f"-sp_{cfg.split}-rm_{cfg.relayout_mode}"
  )
  res = pl.pallas_call(
      functools.partial(_bf16_ws_gate_kernel, st=st),
      out_shape=out_shape,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=len(scalars),
          grid=grid,
          in_specs=[hbm] * len(inputs),
          out_specs=out_specs,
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
          transcendentals=(size_m * half_n if is_fwd else 0),
      ),
      name=name,
  )(*scalars, *inputs)

  if padded_size_m != size_m:
    if emit_x2d:
      return res[0][:size_m], res[1][:size_m]
    return res[:size_m]
  return res


def bf16_gather_gate_swiglu_fwd(
    x_all_3d: jax.Array,
    token_ids: jax.Array,
    start: jax.Array | int,
    w13: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    *,
    size_m: int | None = None,
    cfg: Bf16GatherGateConfig | None = None,
) -> jax.Array:
  """Fused 3D row gather + BF16 `W13` GMM + FP32 `silu(gate) * up * row_scale`.

  Args:
    x_all_3d: `bf16[N_out, D // 128, 128]` unpermuted RoE all-gathered tokens.
    token_ids: `int32[num_indices]` token index in `[0, N_out)` per sorted slot.
    start: Starting offset into `token_ids` for slot 0.
    w13: `bf16[E, D, 2F]` routed expert gate+up weights (`[gate | up]`).
    group_sizes: `int32[E]` routed tokens per local expert (`sum <= size_m`).
    row_scale: `f32[size_m]` or `f32[size_m, 1]` per-slot routing weights.
    size_m: Output row capacity (defaults to `row_scale.shape[0]`).
    cfg: Optional `Bf16GatherGateConfig` (`DEFAULT_BF16_GATHER_GATE_CONFIG`).

  Returns:
    `hidden_0`: `bf16[size_m, F]`. Rows `[0, sum(group_sizes))` match
    `ragged_gather_tc_2d + _call_w13_silu_scaled_fused`.
  """
  cap = row_scale.shape[0] if size_m is None else size_m
  return _launch_bf16_gather_gate(
      "fwd_swiglu",
      x_all_3d,
      token_ids,
      start,
      w13,
      group_sizes,
      size_m=cap,
      row_scale=row_scale,
      cfg=cfg,
  )


def bf16_gather_gate_remat_and_x(
    x_all_3d: jax.Array,
    token_ids: jax.Array,
    start: jax.Array | int,
    w13: jax.Array,
    group_sizes: jax.Array,
    *,
    size_m: int,
    return_x2d: bool = True,
    cfg: Bf16GatherGateConfig | None = None,
) -> tuple[jax.Array, jax.Array] | jax.Array:
  """Fused 3D row gather + BF16 `w13_remat` GMM (+ optional 2D `x_0` stream-out).

  Eliminates Backward `ragged_gather_tc_2d` while feeding BOTH:
    - `pre_act [size_m, 2F]` (`bf16`) to `linear_bwd_dgrad_bf16`, and
    - `x_0_2d [size_m, D]` (`bf16`) to `tgmm_w13` (`_call_tgmm_v2`),
  with zero `tgmm_w13` changes and clean `0.0` padding up to
  `round_up(sum(group_sizes), 32)`.
  """
  return _launch_bf16_gather_gate(
      "remat_and_x" if return_x2d else "remat_only",
      x_all_3d,
      token_ids,
      start,
      w13,
      group_sizes,
      size_m=size_m,
      cfg=cfg,
  )


__all__ = [
    "Bf16GatherGateConfig",
    "DEFAULT_BF16_GATHER_GATE_CONFIG",
    "bf16_gather_gate_remat_and_x",
    "bf16_gather_gate_swiglu_fwd",
    "count_visits",
]
