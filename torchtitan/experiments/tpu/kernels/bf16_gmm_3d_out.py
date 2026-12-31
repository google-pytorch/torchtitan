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
"""Direct-3D BF16 grouped matmul writing `[M, D // 128, 128]` straight to HBM.

Replaces `gmm_v2(...) -> [M, D]` + `_repack_2d_to_3d_valid_tc(...) -> [M, D//128, 128]`
in the Ring-of-Experts MoE forward (`W2`) and backward (`W13 dgrad`), eliminating
the 2D output HBM round-trip and repack kernel.

Because each row of `[M, D // 128, 128]` is a whole number of `(8, 128)` TPU
tiles (when `(D // 128) % 8 == 0`, i.e. `D % 1024 == 0`), the outer-N grid
writes exact unaligned expert row ranges `[m_s : m_e, d0_start : d0_end, :]`
directly to HBM without cross-row sublane masking or partial-row accumulation.
"""

from __future__ import annotations

import math

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from torchtitan.experiments.tpu.kernels.bf16_bwd_gather import (
    _cdiv,
    _fill_tiles,
    LANES,
    max_tiles,
)

_SUBLANE_BF16 = 16


def _floor16(x: jax.Array) -> jax.Array:
  return (x // _SUBLANE_BF16) * _SUBLANE_BF16


def _resolve_3d_tiles(
    size_m: int,
    size_k: int,
    size_d: int,
    transpose_rhs: bool,
) -> tuple[int, int, int, int]:
  """Selects `(tile_rows, tile_n, bucket_rows, w_bufs)` within TPU VMEM."""
  vmem_cap = pltpu.get_tpu_info().vmem_capacity_bytes
  # Empirically tuned on TPU7x under full 61L LIBTPU_INIT_ARGS (D=7168, F=2048):
  # Keep explicit scratch + accumulator well below 64 MiB VMEM (<= 49 MiB) and
  # switch bucket count small (<= 5) so Mosaic never spills to HBM inside the
  # 61-layer scan graph (adding 64/128 buckets or pushing VMEM to 56.5 MiB
  # caused a 3.1-3.4x Mosaic VMEM spill cliff: 7.3 -> 25.7 ms on W13 dgrad and
  # 3.8 -> 12.0 ms on 61L W2 fwd).
  # - W2 fwd (K=2048, transpose_rhs=False): tm=1024, tn=2048, wb=2 (40.4 MiB
  #   VMEM, 5 buckets) -> 3.76-3.93 ms vs 5.16-5.35 ms gmm_v2+repack.
  # - W13 dgrad (K=4096, transpose_rhs=True): tm=512, tn=2048, wb=2 (48.5 MiB
  #   VMEM, 3 buckets) -> 7.32-7.57 ms vs 8.53-9.08 ms gmm_v2+repack.
  if size_d == 7168 and size_m >= 1024 and vmem_cap >= 60 * 1024 * 1024:
    if not transpose_rhs and size_k == 2048:
      return 768, 3072, 256, 2
    if transpose_rhs and size_k == 4096:
      return 512, 2048, 256, 2

  # Generic VMEM-safe heuristic for other D % 1024 == 0 shapes (proxies/tests).
  budget = int(vmem_cap * 0.85)
  for tm in (768, 512, 256, 128):
    if tm > size_m:
      continue
    padded = tm + _SUBLANE_BF16
    for tn in (2048, 1024):
      if tn > size_d:
        continue
      tail_n = size_d - (_cdiv(size_d, tn) - 1) * tn
      if tail_n % 1024 != 0:
        continue
      for wb in (2, 1):
        vmem_bytes = (
            2 * padded * size_k * 2  # lhs_buf (bf16)
            + wb * size_k * tn * 2  # w_buf (bf16)
            + 2 * padded * tn * 2  # out_buf (bf16)
            + padded * tn * 4  # f32 matmul acc
        )
        if vmem_bytes <= budget:
          br = min(256, tm)
          return tm, tn, br, wb
  tm = min(128, size_m)
  return tm, 1024, tm, 1


def bf16_gmm_3d_out(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    transpose_rhs: bool = False,
    tile_rows: int | None = None,
    tile_n: int | None = None,
    bucket_rows: int | None = None,
    w_bufs: int | None = None,
) -> jax.Array:
  """Grouped BF16 matmul with FP32 accumulation writing 3D `[M, D//128, 128]`.

  Args:
    lhs: `[M, K]` bfloat16 activations (`M % 16 == 0`).
    rhs: `[G, K, D]` (if `transpose_rhs=False`) or `[G, D, K]` (if
      `transpose_rhs=True`) bfloat16 expert weights, with `D % 1024 == 0`.
    group_sizes: `[G]` int32 token counts per expert.
    transpose_rhs: Whether `rhs` is `[G, D, K]` transposed on the last two axes.
    tile_rows: Optional M-tile height override (multiple of 16).
    tile_n: Optional N-tile width override (multiple of 1024).
    bucket_rows: Optional partial-tile compute bucket size (divides `tile_rows`).
    w_bufs: Optional weight VMEM ring buffer count (`1`, `2`, or `3`).

  Returns:
    `[M, D // 128, 128]` bfloat16 array whose valid rows `[0 : sum(group_sizes))`
    contain the grouped matmul outputs packed directly in 3D token-tile layout.
  """
  if lhs.ndim != 2 or lhs.dtype != jnp.bfloat16:
    raise ValueError(f"lhs must be 2D bfloat16; got {lhs.shape}/{lhs.dtype}.")
  if rhs.ndim != 3 or rhs.dtype != jnp.bfloat16:
    raise ValueError(f"rhs must be 3D bfloat16; got {rhs.shape}/{rhs.dtype}.")
  size_m, size_k = lhs.shape
  num_experts = rhs.shape[0]
  if transpose_rhs:
    size_d, rhs_k = rhs.shape[1], rhs.shape[2]
  else:
    rhs_k, size_d = rhs.shape[1], rhs.shape[2]
  if rhs_k != size_k:
    raise ValueError(
        f"K mismatch between lhs {lhs.shape} and rhs {rhs.shape}"
        f" (transpose_rhs={transpose_rhs})."
    )
  if size_m % _SUBLANE_BF16 != 0:
    raise ValueError(
        f"size_m ({size_m}) must be a multiple of {_SUBLANE_BF16}."
    )
  if size_k % LANES != 0:
    raise ValueError(f"size_k ({size_k}) must be a multiple of {LANES}.")
  if size_d < 1024 or size_d % 1024 != 0:
    raise ValueError(
        f"size_d ({size_d}) must be a positive multiple of 1024 for 3D layout."
    )

  def_tm, def_tn, def_br, def_wb = _resolve_3d_tiles(
      size_m, size_k, size_d, transpose_rhs
  )
  tm = min(tile_rows if tile_rows is not None else def_tm, size_m)
  tn = min(tile_n if tile_n is not None else def_tn, size_d)
  br = math.gcd(tm, bucket_rows if bucket_rows is not None else def_br)
  wb = w_bufs if w_bufs is not None else def_wb

  num_n = _cdiv(size_d, tn)
  tail_n = size_d - (num_n - 1) * tn
  if (
      tm % _SUBLANE_BF16 != 0
      or br % _SUBLANE_BF16 != 0
      or tn % 1024 != 0
      or tail_n % 1024 != 0
      or wb < 1
  ):
    raise ValueError(
        f"Invalid tiling (tm={tm}, tn={tn}, br={br}, wb={wb}) for"
        f" (M={size_m}, K={size_k}, D={size_d})."
    )

  size_d0 = size_d // LANES
  block_d0 = tn // LANES
  tail_d0 = tail_n // LANES
  has_tail = tail_n != tn
  padded_rows = tm + _SUBLANE_BF16
  m_tiles = max_tiles(num_experts, size_m, tm)
  # Keep linear bucket_rows steps (<= 5 switch arms for tm=1024, br=256 and
  # <= 3 for tm=512, br=256); adding 64/128 switch arms pushes Mosaic over its
  # VMEM spill cliff on large K=4096 tiles (3.4x regression on TPU7x).
  buckets = list(range(br, tm + 1, br)) + [padded_rows]

  def _kernel(
      gs_ref,
      lhs_hbm,
      w_hbm,
      out3d_hbm,
      num_ref,
      gm_to_m,
      gm_to_e,
      gm_to_wl,
      wl_to_e,
      lhs_buf,
      in_sem,
      w_buf,
      w_sem,
      out_buf,
      out_sem,
  ):
    nid = pl.program_id(0)
    gm = pl.program_id(1)

    def _lhs_copy(g, slot):
      m_s = gm_to_m[g]
      a_s = pl.multiple_of(_floor16(m_s), _SUBLANE_BF16)
      fetch = pl.multiple_of(
          _cdiv(gm_to_m[g + 1] - a_s, _SUBLANE_BF16) * _SUBLANE_BF16,
          _SUBLANE_BF16,
      )
      return pltpu.make_async_copy(
          lhs_hbm.at[pl.ds(a_s, fetch)],
          lhs_buf.at[slot, pl.ds(0, fetch)],
          in_sem.at[slot],
      )

    def _w_copy(n_idx, e, wslot):
      col_start = n_idx * tn
      col_sz = jnp.minimum(tn, size_d - col_start)
      if transpose_rhs:
        row = pl.multiple_of(e * size_d + col_start, 1024)
        sz = pl.multiple_of(col_sz, 1024)
        return pltpu.make_async_copy(
            w_hbm.at[pl.ds(row, sz)],
            w_buf.at[wslot, pl.ds(0, sz)],
            w_sem.at[wslot],
        )
      row = pl.multiple_of(e * size_k, size_k)
      c0 = pl.multiple_of(col_start, 1024)
      sz = pl.multiple_of(col_sz, 1024)
      return pltpu.make_async_copy(
          w_hbm.at[pl.ds(row, size_k), pl.ds(c0, sz)],
          w_buf.at[wslot, :, pl.ds(0, sz)],
          w_sem.at[wslot],
      )

    def _out_copy(n_idx, g, slot):
      m_s = gm_to_m[g]
      n = gm_to_m[g + 1] - m_s
      off = m_s % _SUBLANE_BF16
      d0_start = pl.multiple_of(n_idx * block_d0, 8)
      d0_sz = pl.multiple_of(
          jnp.minimum(block_d0, size_d0 - n_idx * block_d0), 8
      )
      return (
          pltpu.make_async_copy(
              out_buf.at[slot, pl.ds(off, n), pl.ds(0, d0_sz)],
              out3d_hbm.at[pl.ds(m_s, n), pl.ds(d0_start, d0_sz)],
              out_sem.at[slot],
          ),
          n,
      )

    @pl.when(jnp.logical_and(nid == 0, gm == 0))
    def _init_meta():
      n_gm, n_wl = _fill_tiles(
          gs_ref,
          num_experts=num_experts,
          tile_rows=tm,
          gm_to_m=gm_to_m,
          gm_to_expert=gm_to_e,
          gm_to_wload=gm_to_wl,
          wload_to_expert=wl_to_e,
      )
      num_ref[0] = n_gm
      num_ref[1] = n_wl

    num_gm = num_ref[0]
    num_wl = num_ref[1]

    @pl.when(jnp.logical_and(gm == 0, num_gm > 0))
    def _n_prologue():
      _lhs_copy(0, 0).start()
      for k in range(wb):

        @pl.when(num_wl > k)
        def _(k=k):
          _w_copy(nid, wl_to_e[k], k).start()

    @pl.when(gm < num_gm)
    def _step():
      slot = gm % 2
      e = gm_to_e[gm]
      wl = gm_to_wl[gm]
      wslot = wl % wb
      prev_gm = jnp.maximum(gm - 1, 0)
      is_new_e = jnp.logical_or(gm == 0, e != gm_to_e[prev_gm])
      is_last_e = jnp.logical_or(
          gm == num_gm - 1,
          gm_to_e[jnp.minimum(gm + 1, num_gm - 1)] != e,
      )

      @pl.when(gm >= 2)
      def _wait_prev_out():
        c, n = _out_copy(nid, gm - 2, slot)

        @pl.when(n > 0)
        def _():
          c.wait()

      _lhs_copy(gm, slot).wait()

      @pl.when(gm + 1 < num_gm)
      def _pf_lhs():
        _lhs_copy(gm + 1, 1 - slot).start()

      @pl.when(is_new_e)
      def _wait_w():
        _w_copy(nid, e, wslot).wait()

      m_s = gm_to_m[gm]
      m_e = gm_to_m[gm + 1]
      a_s = _floor16(m_s)
      fetch = _cdiv(m_e - a_s, _SUBLANE_BF16) * _SUBLANE_BF16

      def _compute(b_rows, is_tail):
        lhs_tile = lhs_buf[slot, :b_rows, :]
        cur_n = tail_n if is_tail else tn
        cur_d0 = tail_d0 if is_tail else block_d0
        if transpose_rhs:
          w_tile = w_buf[wslot, :cur_n, :]
          acc = lax.dot_general(
              lhs_tile,
              w_tile,
              dimension_numbers=(((1,), (1,)), ((), ())),
              preferred_element_type=jnp.float32,
          ).astype(jnp.bfloat16)
        else:
          w_tile = w_buf[wslot, :, :cur_n]
          acc = lax.dot_general(
              lhs_tile,
              w_tile,
              dimension_numbers=(((1,), (0,)), ((), ())),
              preferred_element_type=jnp.float32,
          ).astype(jnp.bfloat16)
        out_buf[slot, :b_rows, :cur_d0, :] = acc.reshape(b_rows, cur_d0, LANES)

      b_idx = jnp.int32(len(buckets) - 1)
      for bi in reversed(range(len(buckets) - 1)):
        b_idx = jnp.where(fetch <= buckets[bi], jnp.int32(bi), b_idx)

      if has_tail:
        lax.cond(
            nid == num_n - 1,
            lambda: lax.switch(
                b_idx, [lambda br=br: _compute(br, True) for br in buckets]
            ),
            lambda: lax.switch(
                b_idx, [lambda br=br: _compute(br, False) for br in buckets]
            ),
        )
      else:
        lax.switch(
            b_idx, [lambda br=br: _compute(br, False) for br in buckets]
        )

      @pl.when(jnp.logical_and(is_last_e, wl + wb < num_wl))
      def _pf_w():
        _w_copy(nid, wl_to_e[jnp.minimum(wl + wb, num_wl - 1)], wslot).start()

      c, n = _out_copy(nid, gm, slot)

      @pl.when(n > 0)
      def _():
        c.start()

      @pl.when(gm == num_gm - 1)
      def _n_epilogue():
        c, n = _out_copy(nid, gm, slot)

        @pl.when(n > 0)
        def _():
          c.wait()

        @pl.when(gm >= 1)
        def _():
          c1, n1 = _out_copy(nid, gm - 1, 1 - slot)

          @pl.when(n1 > 0)
          def _():
            c1.wait()

  w_vmem_shape = (wb, tn, size_k) if transpose_rhs else (wb, size_k, tn)
  w_flat = (
      rhs.reshape(num_experts * size_d, size_k)
      if transpose_rhs
      else rhs.reshape(num_experts * size_k, size_d)
  )
  gs = group_sizes.astype(jnp.int32)
  mat = getattr(jax.typeof(lhs), "manual_axis_type", None)
  vmem_limit = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.90)
  flops = 2 * size_m * size_k * size_d
  bytes_accessed = (
      size_m * (size_k + size_d) * 2 + num_experts * size_k * size_d * 2
  )

  return pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct(
          (size_m, size_d0, LANES), jnp.bfloat16, manual_axis_type=mat
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(num_n, m_tiles),
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.HBM),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          scratch_shapes=[
              pltpu.SMEM((2,), jnp.int32),
              pltpu.SMEM((m_tiles + 1,), jnp.int32),
              pltpu.SMEM((m_tiles,), jnp.int32),
              pltpu.SMEM((m_tiles,), jnp.int32),
              pltpu.SMEM((num_experts,), jnp.int32),
              pltpu.VMEM((2, padded_rows, size_k), jnp.bfloat16),
              pltpu.SemaphoreType.DMA((2,)),
              pltpu.VMEM(w_vmem_shape, jnp.bfloat16),
              pltpu.SemaphoreType.DMA((wb,)),
              pltpu.VMEM((2, padded_rows, block_d0, LANES), jnp.bfloat16),
              pltpu.SemaphoreType.DMA((2,)),
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary", "arbitrary"),
          vmem_limit_bytes=vmem_limit,
          disable_bounds_checks=True,
      ),
      cost_estimate=pl.CostEstimate(
          flops=flops,
          bytes_accessed=bytes_accessed,
          transcendentals=0,
      ),
      name=(
          f"bf16_gmm_3d_out-g_{num_experts}-m_{size_m}-k_{size_k}-d_{size_d}"
          f"-tr_{int(transpose_rhs)}-tm_{tm}-tn_{tn}-wb_{wb}"
      ),
  )(gs, lhs, w_flat)


__all__ = ["bf16_gmm_3d_out"]
