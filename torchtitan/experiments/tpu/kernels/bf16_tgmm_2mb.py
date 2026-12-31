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
"""Single-launch 2-microbatch BF16 transposed grouped matmul with FP32 output.

TPU7x-tuned 2-microbatch FP32 TGMM:
  - Accumulates consecutive `(mb=0, mb=1)` `gm` tiles per local expert `e` in a
    single VMEM `f32[tile_k, tile_n]` accumulator `acc_ref` and streams FP32
    outputs to HBM via an async `out_buf` staging buffer (`use_out_buf=True`)
    while keeping total VMEM `<= 48.8 MiB` and switch bucket arms `<= 3` (`2`
    arms on `dW13` `K=7168, N=4096` so Mosaic never crosses its `~50 MiB` VMEM
    spill cliff under `--xla_tpu_scoped_vmem_limit_kib=131072`).
  - Uses a compact `lax.fori_loop` empty-expert zero-fill (`1` DMA instruction
    instead of `448` unrolled descriptors).
"""

from __future__ import annotations

import math

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

_SUBLANE_BF16 = 16
_SUBLANE_F32 = 8
_LANES = 128


def _cdiv(a: int | jax.Array, b: int) -> int | jax.Array:
  return (a + b - 1) // b


def _floor16(x: jax.Array) -> jax.Array:
  return (x // _SUBLANE_BF16) * _SUBLANE_BF16


def resolve_bf16_tgmm_2mb_tiles(
    size_m: int,
    size_k: int,
    size_n: int,
) -> tuple[int, int, int, int]:
  """Returns `(tile_m, tile_k, tile_n, bucket_m)` fitting safely below 49 MiB VMEM."""
  # Tuned on live 2x2x1 TPU7x silicon under --xla_tpu_scoped_vmem_limit_kib=131072:
  # - dW13 (K=7168, N=4096): 2-bucket tm=512, bm=256 (or tm=640, bm=320) avoids
  #   tm=768's 55.3 MiB Mosaic VMEM spill cliff (21.34 ms -> < 5.0 ms).
  # - dW2  (K=2048, N=7168): tm=768, tk=1024, tn=3584, bm=256 (48.8 MiB -> 2.38 ms,
  #   beating 2x tokamax + convert_add_f32 2.92 ms by -31.35 ms/step).
  if size_m >= 768 and size_k == 7168 and size_n == 4096:
    return 512, 1024, 4096, 256
  if size_m >= 768 and size_k == 2048 and size_n == 7168:
    return 768, 1024, 3584, 256

  budget = 48 * 1024 * 1024
  for tk in (1024, 512, 256, 128):
    if size_k < tk or size_k % tk != 0:
      continue
    for tn in (4096, 3584, 2048, 1792, 1024, 512, 256, 128):
      if size_n < tn or size_n % tn != 0:
        continue
      for tm in (768, 512, 256, 128, 64, 32, 16):
        if tm > size_m:
          continue
        vmem = 2 * tm * tk * 2 + 2 * tm * tn * 2 + 2 * tk * tn * 4 + 262144
        if vmem <= budget:
          bm = 256 if (tm >= 256 and tm % 256 == 0) else tm
          return tm, tk, tn, bm

  tm = min(64, (size_m // _SUBLANE_BF16) * _SUBLANE_BF16)
  tk = math.gcd(size_k, 128)
  tn = math.gcd(size_n, 128)
  return tm, tk, tn, tm


def _fill_tgmm_2mb_metadata(
    gs0_ref,
    gs1_ref,
    *,
    num_experts: int,
    tile_m: int,
    gm_to_mb,
    gm_to_group,
    gm_to_m_start,
    gm_to_m_end,
) -> jax.Array:
  """Populates consecutive `(mb=0, mb=1)` `gm` tiles per expert `e` in SMEM."""

  def _append_mb_group(gm_idx, start_m, gs, mb_val, e_val):
    end_m = start_m + gs
    local_off = start_m % _SUBLANE_BF16
    n_tiles = jnp.where(gs > 0, _cdiv(gs + local_off, tile_m), 0)
    next_gm = gm_idx + n_tiles

    def _tm_body(tid, curr_m):
      loff = curr_m % _SUBLANE_BF16
      tsz = jnp.minimum(tile_m - loff, end_m - curr_m)
      nxt_m = curr_m + tsz
      gm_to_mb[tid] = mb_val
      gm_to_group[tid] = e_val
      gm_to_m_start[tid] = curr_m
      gm_to_m_end[tid] = nxt_m
      return nxt_m

    lax.fori_loop(gm_idx, next_gm, _tm_body, start_m)
    return next_gm, end_m

  def _expert_body(e, carry):
    num_gm, off0, off1 = carry
    num_gm, off0 = _append_mb_group(
        num_gm, off0, gs0_ref[e], jnp.int32(0), e
    )
    num_gm, off1 = _append_mb_group(
        num_gm, off1, gs1_ref[e], jnp.int32(1), e
    )
    return num_gm, off0, off1

  num_gm, _, _ = lax.fori_loop(
      0, num_experts, _expert_body, (jnp.int32(0), jnp.int32(0), jnp.int32(0))
  )
  return num_gm


def bf16_tgmm_2mb_f32(
    lhs_0: jax.Array,
    rhs_0: jax.Array,
    group_sizes_0: jax.Array,
    lhs_1: jax.Array,
    rhs_1: jax.Array,
    group_sizes_1: jax.Array,
    *,
    tile_m: int | None = None,
    tile_k: int | None = None,
    tile_n: int | None = None,
    bucket_m: int | None = None,
    use_out_buf: bool = True,
    sub_k_cap: int = 1024,
    sub_n_splits: int = 2,
    dynamic_grid_loop: bool = True,
    rhs_buffers: int = 2,
    interpret: bool = False,
) -> jax.Array:
  """Single-launch 2-microbatch BF16 TGMM outputting `f32[E, K, N]`."""
  if lhs_0.ndim != 2 or rhs_0.ndim != 2:
    raise ValueError(f"Expected 2D lhs_0/rhs_0; got {lhs_0.shape}, {rhs_0.shape}.")
  if lhs_0.shape != lhs_1.shape or rhs_0.shape != rhs_1.shape:
    raise ValueError(
        f"Microbatch shape mismatch: ({lhs_0.shape}, {rhs_0.shape}) vs"
        f" ({lhs_1.shape}, {rhs_1.shape})."
    )
  if (
      lhs_0.dtype != jnp.bfloat16
      or rhs_0.dtype != jnp.bfloat16
      or lhs_1.dtype != jnp.bfloat16
      or rhs_1.dtype != jnp.bfloat16
  ):
    raise ValueError("bf16_tgmm_2mb_f32 requires bfloat16 lhs/rhs inputs.")
  size_m, size_k = lhs_0.shape
  rhs_m, size_n = rhs_0.shape
  if rhs_m != size_m:
    raise ValueError(f"M mismatch: {size_m} vs {rhs_m}.")
  if group_sizes_0.ndim != 1 or group_sizes_0.shape != group_sizes_1.shape:
    raise ValueError(
        f"group_sizes shape mismatch: {group_sizes_0.shape} vs {group_sizes_1.shape}."
    )
  num_experts = group_sizes_0.shape[0]
  if size_m % _SUBLANE_BF16 != 0:
    raise ValueError(f"size_m ({size_m}) must be divisible by {_SUBLANE_BF16}.")
  if size_k % _LANES != 0 or size_n % _LANES != 0:
    raise ValueError(
        f"size_k ({size_k}) and size_n ({size_n}) must be divisible by {_LANES}."
    )

  def_tm, def_tk, def_tn, def_bm = resolve_bf16_tgmm_2mb_tiles(
      size_m, size_k, size_n
  )
  tm = min(tile_m if tile_m is not None else def_tm, size_m)
  tk = tile_k if tile_k is not None else def_tk
  tn = tile_n if tile_n is not None else def_tn
  bm = math.gcd(tm, bucket_m if bucket_m is not None else def_bm)

  if (
      tm % _SUBLANE_BF16 != 0
      or bm % _SUBLANE_BF16 != 0
      or tk % _LANES != 0
      or tn % _LANES != 0
      or size_k % tk != 0
      or size_n % tn != 0
  ):
    raise ValueError(
        f"Invalid tiling (tm={tm}, tk={tk}, tn={tn}, bm={bm}) for"
        f" (M={size_m}, K={size_k}, N={size_n})."
    )

  num_n = size_n // tn
  num_k = size_k // tk
  num_outer = num_n * num_k
  max_gm_1mb = num_experts + int(
      _cdiv(size_m + (_SUBLANE_BF16 - 1) * num_experts, tm)
  )
  max_gm = 2 * max_gm_1mb
  buckets = list(range(bm, tm + 1, bm))
  tile_zero_k = min(512, size_k)
  assert size_k % tile_zero_k == 0 and tile_zero_k % _SUBLANE_F32 == 0
  num_zero_k = size_k // tile_zero_k
  num_zero_n = size_n // _LANES

  if use_out_buf:
    sub_k = math.gcd(tk, sub_k_cap)
    if sub_n_splits > 1 and tn % sub_n_splits == 0 and (tn // sub_n_splits) % _LANES == 0:
      sub_n = tn // sub_n_splits
    else:
      sub_n = math.gcd(tn, 1024)
  else:
    sub_k = tk
    sub_n = tn
  assert tk % sub_k == 0 and tn % sub_n == 0

  def _kernel(*refs):
    if use_out_buf:
      (
          gs0_ref,
          gs1_ref,
          lhs0_hbm,
          rhs0_hbm,
          lhs1_hbm,
          rhs1_hbm,
          out3d_hbm,
          meta_ctrl_ref,
          pend_ref,
          gm_to_mb,
          gm_to_group,
          gm_to_m_start,
          gm_to_m_end,
          lhs_buf,
          lhs_sem,
          rhs_buf,
          rhs_sem,
          acc_ref,
          out_buf,
          out_sem,
          zero_ref,
          zero_sem,
      ) = refs
    else:
      (
          gs0_ref,
          gs1_ref,
          lhs0_hbm,
          rhs0_hbm,
          lhs1_hbm,
          rhs1_hbm,
          out3d_hbm,
          meta_ctrl_ref,
          pend_ref,
          gm_to_mb,
          gm_to_group,
          gm_to_m_start,
          gm_to_m_end,
          lhs_buf,
          lhs_sem,
          rhs_buf,
          rhs_sem,
          acc_ref,
          out_sem,
          zero_ref,
          zero_sem,
      ) = refs
      out_buf = acc_ref

    def _in_copies(n_idx, k_idx, g, l_slot, r_slot):
      mb = gm_to_mb[g]
      m_s = gm_to_m_start[g]
      m_e = gm_to_m_end[g]
      a_s = pl.multiple_of(_floor16(m_s), _SUBLANE_BF16)
      fetch = pl.multiple_of(
          _cdiv(m_e - a_s, _SUBLANE_BF16) * _SUBLANE_BF16,
          _SUBLANE_BF16,
      )
      k_col = pl.multiple_of(k_idx * tk, _LANES)
      n_col = pl.multiple_of(n_idx * tn, _LANES)
      c_l0 = pltpu.make_async_copy(
          lhs0_hbm.at[pl.ds(a_s, fetch), pl.ds(k_col, tk)],
          lhs_buf.at[l_slot, pl.ds(0, fetch), :],
          lhs_sem.at[l_slot],
      )
      c_r0 = pltpu.make_async_copy(
          rhs0_hbm.at[pl.ds(a_s, fetch), pl.ds(n_col, tn)],
          rhs_buf.at[r_slot, pl.ds(0, fetch), :],
          rhs_sem.at[r_slot],
      )
      c_l1 = pltpu.make_async_copy(
          lhs1_hbm.at[pl.ds(a_s, fetch), pl.ds(k_col, tk)],
          lhs_buf.at[l_slot, pl.ds(0, fetch), :],
          lhs_sem.at[l_slot],
      )
      c_r1 = pltpu.make_async_copy(
          rhs1_hbm.at[pl.ds(a_s, fetch), pl.ds(n_col, tn)],
          rhs_buf.at[r_slot, pl.ds(0, fetch), :],
          rhs_sem.at[r_slot],
      )
      return mb, c_l0, c_r0, c_l1, c_r1

    def _start_in(n_idx, k_idx, g, step_idx):
      l_slot = step_idx % 2
      r_slot = step_idx % rhs_buffers
      mb, c_l0, c_r0, c_l1, c_r1 = _in_copies(n_idx, k_idx, g, l_slot, r_slot)

      @pl.when(mb == 0)
      def _():
        c_l0.start()
        c_r0.start()

      @pl.when(mb != 0)
      def _():
        c_l1.start()
        c_r1.start()

    def _wait_in(n_idx, k_idx, g, step_idx):
      l_slot = step_idx % 2
      r_slot = step_idx % rhs_buffers
      mb, c_l0, c_r0, c_l1, c_r1 = _in_copies(n_idx, k_idx, g, l_slot, r_slot)

      @pl.when(mb == 0)
      def _():
        c_l0.wait()
        c_r0.wait()

      @pl.when(mb != 0)
      def _():
        c_l1.wait()
        c_r1.wait()

    def _out_copy(e_idx, k_idx, n_idx):
      k_off = pl.multiple_of(k_idx * tk, _SUBLANE_F32)
      n_off = pl.multiple_of(n_idx * tn, _LANES)
      return pltpu.make_async_copy(
          out_buf.at[pl.ds(0, 1), :, :],
          out3d_hbm.at[pl.ds(e_idx, 1), pl.ds(k_off, tk), pl.ds(n_off, tn)],
          out_sem.at[0],
      )

    def _init_meta_and_zero():
      pend_ref[0] = jnp.int32(0)
      pend_ref[1] = jnp.int32(0)
      pend_ref[2] = jnp.int32(0)
      pend_ref[3] = jnp.int32(0)
      n_gm = _fill_tgmm_2mb_metadata(
          gs0_ref,
          gs1_ref,
          num_experts=num_experts,
          tile_m=tm,
          gm_to_mb=gm_to_mb,
          gm_to_group=gm_to_group,
          gm_to_m_start=gm_to_m_start,
          gm_to_m_end=gm_to_m_end,
      )
      meta_ctrl_ref[0] = n_gm
      zero_ref[...] = jnp.zeros_like(zero_ref)

      def _zero_e_body(e_id, nz):
        is_empty = (gs0_ref[e_id] + gs1_ref[e_id]) == 0
        copy_cnt = is_empty.astype(jnp.int32)

        @pl.when(is_empty)
        def _do_zero():
          def _zk_body(ki, _):
            k_off = pl.multiple_of(ki * tile_zero_k, _SUBLANE_F32)

            def _zn_body(nj, _):
              n_off = pl.multiple_of(nj * _LANES, _LANES)
              pltpu.make_async_copy(
                  zero_ref.at[pl.ds(0, 1), :, :],
                  out3d_hbm.at[
                      pl.ds(e_id, 1),
                      pl.ds(k_off, tile_zero_k),
                      pl.ds(n_off, _LANES),
                  ],
                  zero_sem.at[0],
              ).start(priority=1)
              return jnp.int32(0)

            lax.fori_loop(0, num_zero_n, _zn_body, jnp.int32(0))
            return jnp.int32(0)

          lax.fori_loop(0, num_zero_k, _zk_body, jnp.int32(0))

        return nz + copy_cnt

      nz_tot = lax.fori_loop(0, num_experts, _zero_e_body, jnp.int32(0))
      meta_ctrl_ref[1] = nz_tot
      return n_gm

    def _exec_gm_step(nid, kid, gm, step_idx, num_gm):
      l_slot = step_idx % 2
      r_slot = step_idx % rhs_buffers
      _wait_in(nid, kid, gm, step_idx)

      e = gm_to_group[gm]
      prev_gm = jnp.maximum(gm - 1, 0)
      is_new_group = jnp.logical_or(gm == 0, e != gm_to_group[prev_gm])
      is_last_gm = gm == (num_gm - 1)
      next_gm = jnp.where(is_last_gm, gm, gm + 1)
      is_group_changing = jnp.logical_or(is_last_gm, e != gm_to_group[next_gm])

      m_s = gm_to_m_start[gm]
      m_e = gm_to_m_end[gm]
      a_s = _floor16(m_s)
      m_start_local = m_s - a_s
      m_end_local = m_e - a_s

      def _matmul(is_new: bool, is_changing: bool, b_m: int):
        if use_out_buf:
          if is_changing:
            @pl.when(pend_ref[0] == 1)
            def _wait_prev_out():
              _out_copy(pend_ref[1], pend_ref[2], pend_ref[3]).wait()
              pend_ref[0] = jnp.int32(0)

          row_iota = lax.broadcasted_iota(jnp.int32, (b_m, 1), 0)
          row_mask = jnp.logical_and(
              m_start_local <= row_iota, row_iota < m_end_local
          )
          for ki in range(tk // sub_k):
            k0 = ki * sub_k
            t_lhs = jnp.where(
                row_mask, lhs_buf[l_slot, :b_m, k0 : k0 + sub_k], 0
            )
            for ni in range(tn // sub_n):
              n0 = ni * sub_n
              t_rhs = jnp.where(
                  row_mask, rhs_buf[r_slot, :b_m, n0 : n0 + sub_n], 0
              )
              acc = lax.dot_general(
                  t_lhs,
                  t_rhs,
                  (((0,), (0,)), ((), ())),
                  preferred_element_type=jnp.float32,
              )
              if not is_new:
                acc = acc + acc_ref[0, k0 : k0 + sub_k, n0 : n0 + sub_n]
              if is_changing:
                out_buf[0, k0 : k0 + sub_k, n0 : n0 + sub_n] = acc
              else:
                acc_ref[0, k0 : k0 + sub_k, n0 : n0 + sub_n] = acc
        else:
          if is_new:
            @pl.when(pend_ref[0] == 1)
            def _wait_prev_out():
              _out_copy(pend_ref[1], pend_ref[2], pend_ref[3]).wait()
              pend_ref[0] = jnp.int32(0)

          row_iota = lax.broadcasted_iota(jnp.int32, (b_m, 1), 0)
          row_mask = jnp.logical_and(
              m_start_local <= row_iota, row_iota < m_end_local
          )
          l_masked = jnp.where(row_mask, lhs_buf[l_slot, :b_m, :], 0)
          r_masked = jnp.where(row_mask, rhs_buf[r_slot, :b_m, :], 0)
          acc = lax.dot_general(
              l_masked,
              r_masked,
              (((0,), (0,)), ((), ())),
              preferred_element_type=jnp.float32,
          )
          if not is_new:
            acc = acc + acc_ref[0, :, :]
          acc_ref[0, :, :] = acc

        if is_changing:
          _out_copy(e, kid, nid).start()
          pend_ref[0] = jnp.int32(1)
          pend_ref[1] = e
          pend_ref[2] = kid
          pend_ref[3] = nid

      def _run_bucket(b_m: int):
        lax.cond(
            is_new_group,
            lambda: lax.cond(
                is_group_changing,
                lambda: _matmul(True, True, b_m),
                lambda: _matmul(True, False, b_m),
            ),
            lambda: lax.cond(
                is_group_changing,
                lambda: _matmul(False, True, b_m),
                lambda: _matmul(False, False, b_m),
            ),
        )

      b_idx = jnp.maximum(0, (m_end_local - 1) // bm)
      lax.switch(
          b_idx,
          [lambda b_m=buckets[i]: _run_bucket(b_m) for i in range(len(buckets))],
      )

    def _drain_all():
      @pl.when(pend_ref[0] == 1)
      def _drain_out():
        _out_copy(pend_ref[1], pend_ref[2], pend_ref[3]).wait()
        pend_ref[0] = jnp.int32(0)

      nz = meta_ctrl_ref[1]

      @pl.when(nz > 0)
      def _drain_zero():
        dst = out3d_hbm.at[pl.ds(0, nz), :, :]
        pltpu.make_async_copy(dst, dst, zero_sem.at[0]).wait()

    if dynamic_grid_loop:
      num_gm = _init_meta_and_zero()
      total_steps = num_outer * num_gm

      @pl.when(total_steps > 0)
      def _run_dynamic():
        _start_in(jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0))

        def _loop_body(step_idx, _):
          outer_idx = step_idx // num_gm
          gm = step_idx - outer_idx * num_gm
          nid = outer_idx // num_k
          kid = outer_idx - nid * num_k

          @pl.when(step_idx + 1 < total_steps)
          def _pf():
            nxt = step_idx + 1
            nxt_outer = nxt // num_gm
            nxt_gm = nxt - nxt_outer * num_gm
            nxt_nid = nxt_outer // num_k
            nxt_kid = nxt_outer - nxt_nid * num_k
            _start_in(nxt_nid, nxt_kid, nxt_gm, nxt)

          _exec_gm_step(nid, kid, gm, step_idx, num_gm)
          return jnp.int32(0)

        lax.fori_loop(0, total_steps, _loop_body, jnp.int32(0))

      _drain_all()
    else:
      nid = pl.program_id(0)
      kid = pl.program_id(1)
      gm = pl.program_id(2)

      @pl.when(jnp.logical_and(jnp.logical_and(nid == 0, kid == 0), gm == 0))
      def _():
        _init_meta_and_zero()

      num_gm = meta_ctrl_ref[0]

      @pl.when(jnp.logical_and(gm == 0, num_gm > 0))
      def _():
        _start_in(nid, kid, jnp.int32(0), jnp.int32(0))

      @pl.when(gm < num_gm)
      def _():
        @pl.when(gm + 1 < num_gm)
        def _():
          _start_in(nid, kid, gm + 1, gm + 1)

        _exec_gm_step(nid, kid, gm, gm, num_gm)

      @pl.when(
          jnp.logical_and(
              jnp.logical_and(nid == num_n - 1, kid == num_k - 1),
              gm == max_gm - 1,
          )
      )
      def _():
        _drain_all()

  gs0 = group_sizes_0.astype(jnp.int32)
  gs1 = group_sizes_1.astype(jnp.int32)
  mat = jax.typeof(lhs_0).manual_axis_type
  try:
    vmem_cap = pltpu.get_tpu_info().vmem_capacity_bytes
  except Exception:  # pylint: disable=broad-exception-caught
    vmem_cap = 64 * 1024 * 1024
  vmem_limit = int(vmem_cap * 0.90)

  grid = (1,) if dynamic_grid_loop else (num_n, num_k, max_gm)
  dim_sem = ("arbitrary",) if dynamic_grid_loop else ("arbitrary", "arbitrary", "arbitrary")

  scratches = [
      pltpu.SMEM((2,), jnp.int32),
      pltpu.SMEM((4,), jnp.int32),
      pltpu.SMEM((max_gm,), jnp.int32),
      pltpu.SMEM((max_gm,), jnp.int32),
      pltpu.SMEM((max_gm,), jnp.int32),
      pltpu.SMEM((max_gm,), jnp.int32),
      pltpu.VMEM((2, tm, tk), jnp.bfloat16),
      pltpu.SemaphoreType.DMA((2,)),
      pltpu.VMEM((rhs_buffers, tm, tn), jnp.bfloat16),
      pltpu.SemaphoreType.DMA((rhs_buffers,)),
      pltpu.VMEM((1, tk, tn), jnp.float32),
  ]
  if use_out_buf:
    scratches.append(pltpu.VMEM((1, tk, tn), jnp.float32))
  scratches.extend([
      pltpu.SemaphoreType.DMA((1,)),
      pltpu.VMEM((1, tile_zero_k, _LANES), jnp.float32),
      pltpu.SemaphoreType.DMA((1,)),
  ])

  return pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct(
          (num_experts, size_k, size_n), jnp.float32, manual_axis_type=mat
      ),
      interpret=pltpu.InterpretParams() if interpret else False,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=grid,
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.HBM),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          scratch_shapes=scratches,
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=dim_sem,
          vmem_limit_bytes=vmem_limit,
          disable_bounds_checks=True,
      ),
      name=(
          f"bf16_tgmm_2mb_f32-g_{num_experts}-m_{size_m}-k_{size_k}-n_{size_n}"
          f"-tm_{tm}-tk_{tk}-tn_{tn}-ob_{int(use_out_buf)}-dg_{int(dynamic_grid_loop)}-rb_{rhs_buffers}"
      ),
  )(gs0, gs1, lhs_0, rhs_0, lhs_1, rhs_1)


__all__ = ["bf16_tgmm_2mb_f32", "resolve_bf16_tgmm_2mb_tiles"]
