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
#
# Modifications: Bridged to PyTorch/TorchTPU via @pallas.jax_op and added
# weighted gather-reduce, collision-free row-scale gather/scatter,
# _ragged_scale_and_dscore_tc backward kernels, a 2D-output gather, a
# valid-prefix 2D -> 3D repack, and a counting-sort routing path with a
# stable compaction kernel (_compact_rows).

"""TensorCore DMA-driven ragged gather / gather-reduce kernels for MoE Ring-of-Experts.

Adapted from MaxText's ``kernels/ragged/ragged_gather_tc.py`` and
``kernels/ragged/ragged_sort_tc.py`` (MLPerf Training v6.1 Ironwood TPU7x MoE
submissions) and bridged to PyTorch/TorchTPU via ``@pallas.jax_op``:

- ``packed_stable_sort`` packs ``(key << pos_bits) | position`` into a single
  ``uint32`` array whenever ``pos_bits + key_bits <= 32`` so an unstable single-
  array sort yields the exact stable expert order.
- ``ragged_gather_tc`` gathers ``out[i] = x[indices[start + i]]`` for
  ``i < count`` into a static ``[cap, d0, d1]`` buffer using a dynamic Pallas
  grid ``(cdiv(count, block_size),)`` so HBM reads and writes scale strictly
  with ``count`` (~``1x`` local tokens) rather than worst-case ``cap``
  (``ep_size * N``). With ``out_2d=True`` it repacks each gathered block in
  VMEM and stores it straight into a 2D ``[cap, D]`` buffer, so the expert
  matmuls read the buffer without a full ``[cap, d0, d1] -> [cap, D]`` HBM
  layout copy.
- ``ragged_gather_reduce_tc`` compacts valid slots per output token, optionally
  multiplies each gathered row in VMEM by its FP32 routing weight, and sums in
  FP32 in deterministic buffer order without touching rows ``>= count``.
  Its 2D ``[cap, D]`` input is repacked to 3D only over the valid prefix
  (``_repack_2d_to_3d_valid_tc``), again scaling with ``count``.
- ``_ragged_scale_and_dscore_tc`` runs a dynamic-grid ``(cdiv(count, 1024),
d_chunks)``
  backward pass that simultaneously scales ``grad_routed_output`` by routing
  weights and computes the FP32 ``dScore`` dot product while bitwise-masking
  any uninitialized tail rows ``>= count``.
"""

import dataclasses
import functools
import math

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas
from torchtitan.experiments.tpu.kernels import pallas_vmem

_RAGGED_GATHER_TC_NUM_BUFFERS = 2

_RAGGED_GATHER_REDUCE_TC_NUM_BUFFERS = 4
_RAGGED_GATHER_REDUCE_TC_LOOKAHEAD = _RAGGED_GATHER_REDUCE_TC_NUM_BUFFERS - 2
_RAGGED_GATHER_REDUCE_TC_ISSUE_UNROLL = 64
_RAGGED_GATHER_REDUCE_TC_REDUCE_UNROLL = 16
_RAGGED_GATHER_REDUCE_TC_ALIGN = 128
_RAGGED_GATHER_REDUCE_TC_SEARCH_CHUNK = 64
_RAGGED_GATHER_REDUCE_TC_BLOCK_FIELDS = 4
# Row block of `_ragged_scale_and_dscore_tc` (the Ring-of-Experts combine
# backward). It runs the Pallas kernel only when the expert buffer's row count
# is a positive multiple of this block, and an XLA fallback otherwise, so the
# EP dispatcher rounds capped buffers up to it.
SCALE_DSCORE_BLOCK_ROWS = 1024
# Sublanes per native `(8, 128)` VMEM tile for 32-bit dtypes. Narrower dtypes
# pack `4 // itemsize` rows per sublane (see `_packed_row_tile`).
_SUBLANES_32BIT = 8


@dataclasses.dataclass(frozen=True)
class RaggedGatherReduceMetadata:
  """Compacted slot routing and block table for ``ragged_gather_reduce_tc``."""

  src_rows: jax.Array
  tokens: jax.Array
  blocks: jax.Array
  block_size: int
  num_indices: int


def _token_vmem_bytes(hidden_dim: int, itemsize: int) -> int:
  dim0 = hidden_dim // 128
  dim1 = 128
  sublanes = _packed_row_tile(itemsize)
  return (
      pl.cdiv(dim0, sublanes) * sublanes * pl.cdiv(dim1, 128) * 128 * itemsize
  )


def _packed_row_tile(itemsize: int) -> int:
  """Rows per native ``(sublanes, 128)`` tile: 8 (32-bit), 16 (16-bit), 32 (8-bit).

  Dynamic row offsets into 2D ``[rows, D]`` VMEM/HBM buffers must be multiples
  of this tile: Mosaic tiles bf16 2D VMEM buffers as ``(16, 128)`` on TPU7x and
  rejects bf16 row slices that are only provably 8-row aligned (``E2003``).
  """
  return _SUBLANES_32BIT * max(1, 4 // itemsize)


def safe_gather_block_size(
    hidden_dim: int,
    itemsize: int,
    requested_block_size: int = 1024,
    *,
    out_2d: bool = False,
) -> int:
  """Clamps ``gather_block_size`` so VMEM buffers fit within generation VMEM."""
  vmem_budget = int(0.875 * pallas_vmem.vmem_limit_bytes())
  token_bytes = _token_vmem_bytes(hidden_dim, itemsize)
  num_bufs = (
      2 * _RAGGED_GATHER_TC_NUM_BUFFERS
      if out_2d
      else _RAGGED_GATHER_TC_NUM_BUFFERS
  )
  max_fit = vmem_budget // (num_bufs * token_bytes)
  row_tile = _packed_row_tile(itemsize)
  if max_fit >= 128:
    max_fit = (max_fit // 128) * 128
  elif out_2d and max_fit >= row_tile:
    max_fit = (max_fit // row_tile) * row_tile
  return max(1, min(requested_block_size, max_fit))


def roe_gather_out_2d(cap: int, itemsize: int, zero_pad_tail: bool) -> bool:
  """Whether the Ring-of-Experts gathers store straight into a 2D ``[cap, D]`` buffer.

  The 2D store needs ``cap`` to be a positive multiple of the dtype's packed
  row tile. ``zero_pad_tail`` keeps the 3D gather, which is followed by a
  zero fill of the rows past ``count``.
  """
  row_tile = _packed_row_tile(itemsize)
  return not zero_pad_tail and cap >= row_tile and cap % row_tile == 0


def roe_3d_tokens_unpadded(hidden_dim: int, itemsize: int) -> bool:
  """Whether the 3D ``[T, D // 128, 128]`` token view tiles without padding.

  XLA tiles the last two dims of a 3D array in ``(packed rows, 128)`` tiles
  (8 rows for 32-bit dtypes, 16 for 16-bit; see ``_packed_row_tile``). When
  ``D // 128`` is not a multiple of that tile the second-minor dim is padded,
  so EP collectives on the 3D view would move up to ``tile / (D // 128)``
  times the bytes of the compact 2D ``[T, D]`` view. The Ring-of-Experts
  dispatcher's automatic ``roe_3d_tokens`` (``None``) picks the 3D view only
  when this holds.

  This is a tile-padding rule, not a general performance rule: it avoids
  padded ICI bytes when ``(D // 128) % packed_row_tile != 0``. Models where
  3D pads (e.g. BF16 ``D = 7168``) may still prefer forcing
  ``roe_3d_tokens=True`` if the relayout savings outweigh the padding. It is
  also a conservative heuristic based on the kernels' packed row tile rather
  than a guarantee of the HBM layout XLA picks for the 3D view: if XLA uses a
  smaller row tile, some shapes rejected here would also be unpadded and just
  keep the (correct) 2D view.
  """
  if hidden_dim <= 0 or hidden_dim % 128:
    return False
  return (hidden_dim // 128) % _packed_row_tile(itemsize) == 0


def safe_reduce_block_size(
    hidden_dim: int,
    itemsize: int,
    top_k: int,
    requested_block_size: int = 896,
) -> int:
  """Clamps ``reduce_block_size`` so 4 VMEM buffers fit within generation VMEM."""
  vmem_budget = int(0.875 * pallas_vmem.vmem_limit_bytes())
  token_bytes = _token_vmem_bytes(hidden_dim, itemsize)
  max_fit = vmem_budget // (_RAGGED_GATHER_REDUCE_TC_NUM_BUFFERS * token_bytes)
  if max_fit >= 128:
    max_fit = (max_fit // 128) * 128
  return max(top_k + 1, min(requested_block_size, max_fit))


def _ragged_gather_reduce_tc_layout(
    num_indices: int,
    top_k: int,
    block_size: int,
    num_out_tokens: int | None = None,
) -> tuple[int, int, int]:
  if block_size <= top_k:
    raise ValueError(f"block_size ({block_size}) must be > top_k ({top_k}).")
  if num_out_tokens is None:
    num_out_tokens = num_indices // top_k
  align = _RAGGED_GATHER_REDUCE_TC_ALIGN
  max_blocks = pl.cdiv(num_indices + num_out_tokens, block_size - top_k)
  window = pl.cdiv(block_size, align) * align + align
  slots_len = pl.cdiv(max(num_indices, window), align) * align
  return max_blocks, window, slots_len


def packed_stable_sort(
    key: jax.Array, max_key: int, payload: jax.Array | None = None
) -> tuple[jax.Array, ...]:
  """Stable sort of ``arange(len(key))`` by non-negative ``key <= max_key``.

  Returns ``(sorted_key, sorted_positions)``, plus ``payload[sorted_positions]``
  when ``payload`` is given: the payload rides along as a second sort operand,
  which is cheaper than gathering it afterwards (XLA lowers a 1-D index gather
  to a slow TensorCore loop or a SparseCore offload).
  """
  n = key.shape[0]
  positions = jnp.arange(n, dtype=jnp.int32)
  extra = () if payload is None else (payload,)
  if n <= 1:
    return (key.astype(jnp.int32), positions, *extra)
  pos_bits = max(1, (n - 1).bit_length())
  key_bits = max(1, int(max_key).bit_length())
  if pos_bits + key_bits > 32:
    return tuple(
        jax.lax.sort(
            (key.astype(jnp.int32), positions, *extra),
            num_keys=1,
            is_stable=True,
        )
    )
  shift = jnp.uint32(pos_bits)
  packed_key = (key.astype(jnp.uint32) << shift) | positions.astype(jnp.uint32)
  # Packed keys are unique, so an unstable sort is stable on `key`.
  sorted_packed, *sorted_extra = jax.lax.sort(
      (packed_key, *extra), num_keys=1, is_stable=False
  )
  sorted_positions = (sorted_packed & jnp.uint32((1 << pos_bits) - 1)).astype(
      jnp.int32
  )
  return (
      (sorted_packed >> shift).astype(jnp.int32),
      sorted_positions,
      *sorted_extra,
  )


def _sort_slots_by_expert(
    ids_flat_M: jax.Array, num_experts: int, payload_M: jax.Array | None = None
) -> tuple[jax.Array, ...]:
  """Stable sort of the routed slots by expert id, padding routes last.

  An MoE that skips padding tokens (``MoE.Config.skip_padding_tokens``) marks
  their routes with an id past the last expert (``num_experts + 1``). They are
  clamped to the sentinel ``num_experts`` so they sort after every real expert,
  take no slot in any rank's window and count toward no expert. The packed sort
  key must also reserve the sentinel's bits: with ``max_key = num_experts - 1``
  an id of ``num_experts + 1`` can carry past the 32-bit packed key (e.g. 512
  experts and ``2**22 < M <= 2**23`` slots), wrapping a padding route onto
  expert 1.
  Real ids (``< num_experts``) sort exactly as before. ``payload_M`` (e.g.
  the routes' scores) is returned in the same sorted order.
  """
  key_M = jnp.minimum(ids_flat_M.astype(jnp.int32), jnp.int32(num_experts))
  return packed_stable_sort(key_M, num_experts, payload_M)


def _sorted_expert_offsets(
    sorted_experts: jax.Array, num_experts: int
) -> jax.Array:
  """Finds ``searchsorted(sorted_experts, 0..E, side='left')`` in ``O(E log M)``."""
  m = sorted_experts.shape[0]
  queries = jnp.arange(num_experts + 1, dtype=jnp.int32)
  if m == 0:
    return jnp.zeros_like(queries)
  lo = jnp.zeros_like(queries)
  hi = jnp.full_like(queries, m)
  for _ in range(max(1, m.bit_length())):
    mid = (lo + hi) >> 1
    in_bounds = mid < m
    val = sorted_experts[jnp.minimum(mid, m - 1)]
    go_right = in_bounds & (val < queries)
    lo = jnp.where(go_right, mid + 1, lo)
    hi = jnp.where(go_right, hi, mid)
  return lo


def ragged_gather_tc(
    x: jax.Array,
    indices: jax.Array,
    start: jax.Array | int,
    num_tokens: jax.Array | int,
    max_out_tokens: int,
    block_size: int = 1024,
    *,
    out_2d: bool = False,
) -> jax.Array:
  """Gathers ``out[i] = x[indices[start + i]]`` for ``i < num_tokens`` on TC.

  When ``out_2d=True`` (and ``max_out_tokens`` and ``block_size`` are multiples
  of the dtype's packed row tile, 16 rows for bf16), each gathered 3D VMEM
  block ``(block_size, dim0, dim1)`` is repacked in VMEM, one row tile at a
  time, to ``(block_size, dim0 * dim1)`` (with tail rows inside the partial
  final block zeroed) and DMA-stored directly to 2D ``[max_out_tokens, D]``
  HBM, avoiding a full ``[max_out_tokens, dim0, dim1] -> [max_out_tokens, D]``
  HBM layout copy.
  """
  if max_out_tokens <= 0:
    raise ValueError(f"max_out_tokens must be positive, got {max_out_tokens}.")
  num_indices = indices.shape[0]
  _, dim0, dim1 = x.shape
  d_dim = dim0 * dim1
  block_size = min(block_size, max_out_tokens)
  row_tile = _packed_row_tile(jnp.dtype(x.dtype).itemsize)
  # The 2D store repacks 1-byte floats (the e4m3 tokens of a quantized
  # all-gather) as their int8 bits, so Mosaic runs the same reshape, select
  # and zero fill as for int8 and only loads and stores FP8. The bitcasts are
  # in-register; an XLA bitcast-convert around the kernel would copy the rows.
  x_dtype = jnp.dtype(x.dtype)
  if x_dtype.itemsize == 1 and jnp.issubdtype(x_dtype, jnp.floating):
    vec_dtype = jnp.dtype(jnp.int8)
  else:
    vec_dtype = x_dtype

  def _bits(v):
    if v.dtype == vec_dtype:
      return v
    return jax.lax.bitcast_convert_type(v, vec_dtype)

  def _unbits(v):
    if v.dtype == x_dtype:
      return v
    return jax.lax.bitcast_convert_type(v, x_dtype)

  use_2d_store = (
      out_2d
      and max_out_tokens >= row_tile
      and max_out_tokens % row_tile == 0
      and block_size >= row_tile
      and block_size % row_tile == 0
  )
  if num_indices == 0 or (isinstance(num_tokens, int) and num_tokens == 0):
    if out_2d:
      return jnp.empty((max_out_tokens, d_dim), dtype=x.dtype)
    return jnp.empty((max_out_tokens, dim0, dim1), dtype=x.dtype)

  num_buffers = _RAGGED_GATHER_TC_NUM_BUFFERS
  num_full_blocks = max_out_tokens // block_size
  rem = max_out_tokens % block_size
  num_blocks = num_full_blocks + (1 if rem > 0 else 0)

  idx_align = 128
  idx_window = pl.cdiv(block_size, idx_align) * idx_align + idx_align
  idx_pad = max((-num_indices) % idx_align, idx_window - num_indices)
  if idx_pad > 0:
    indices = jnp.pad(indices, (0, idx_pad))
  max_win_start = indices.shape[0] - idx_window

  def _ragged_gather_kernel(*kernel_args):
    if use_2d_store:
      (
          scalars_smem_ref,
          idx_hbm_ref,
          x_hbm_ref,
          o_hbm_ref,
          vmem_ref,
          out_vmem_ref,
          idx_smem_ref,
          idx_sem,
          data_recv_sem,
          data_send_sem,
      ) = kernel_args
    else:
      (
          scalars_smem_ref,
          idx_hbm_ref,
          x_hbm_ref,
          o_hbm_ref,
          vmem_ref,
          idx_smem_ref,
          idx_sem,
          data_recv_sem,
          data_send_sem,
      ) = kernel_args
      out_vmem_ref = None

    block_idx = pl.program_id(0)
    buf_idx = block_idx % num_buffers
    start_idx = scalars_smem_ref[0]
    num_valid = scalars_smem_ref[1]

    def _run_step(step_idx, b_idx, action: str):
      base = step_idx * block_size
      row0 = start_idx + base
      win_start = jnp.minimum((row0 // idx_align) * idx_align, max_win_start)
      idx_off = row0 - win_start

      def _fetch_indices():
        copy = pltpu.make_async_copy(
            idx_hbm_ref.at[
                pl.ds(pl.multiple_of(win_start, idx_align), idx_window)
            ],
            idx_smem_ref,
            idx_sem,
        )
        copy.start()
        copy.wait()

      def _chunk(off, size: int, chunk_action: str):
        if chunk_action == "data_start":
          step_unroll = math.gcd(size, 128)

          @pl.loop(0, size // step_unroll)
          def _(chunk_i):
            base_i = off + chunk_i * step_unroll
            src_indices = [
                idx_smem_ref[idx_off + base_i + u] for u in range(step_unroll)
            ]
            for u in range(step_unroll):
              pltpu.make_async_copy(
                  x_hbm_ref.at[pl.ds(src_indices[u], 1), :, :],
                  vmem_ref.at[b_idx, pl.ds(base_i + u, 1), :, :],
                  data_recv_sem.at[b_idx],
              ).start()

        elif chunk_action == "recv_wait":
          pltpu.make_async_copy(
              vmem_ref.at[b_idx, pl.ds(0, size), :, :],
              vmem_ref.at[b_idx, pl.ds(0, size), :, :],
              data_recv_sem.at[b_idx],
          ).wait()
        else:
          copy = pltpu.make_async_copy(
              vmem_ref.at[b_idx, pl.ds(off, size), :, :],
              o_hbm_ref.at[pl.ds(base + off, size), :, :],
              data_send_sem.at[b_idx],
          )
          if chunk_action == "send_start":
            copy.start()
          else:
            copy.wait()

      def _do_len(length: int):
        step_valid = jnp.minimum(jnp.maximum(num_valid - base, 0), length)

        def _over_valid_rows(chunk_action: str):
          @pl.when(step_valid == length)
          def _():
            _chunk(0, length, chunk_action)

          @pl.when(step_valid < length)
          def _():
            off = 0
            for k in reversed(range(length.bit_length())):
              size = 1 << k
              bit = step_valid & size

              def _chunk_if_bit_set(off=off, size=size):
                _chunk(off, size, chunk_action)

              pl.when(bit != 0)(_chunk_if_bit_set)
              off = off + bit

        if action == "data_start":

          @pl.when(step_valid > 0)
          def _():
            _fetch_indices()

          _over_valid_rows("data_start")
        elif action == "copy_out_start":
          _over_valid_rows("recv_wait")
          if use_2d_store:
            assert out_vmem_ref is not None

            @pl.when(step_valid > 0)
            def _repack_and_send_2d():
              @pl.when(step_valid == length)
              def _full():
                @pl.loop(0, length // row_tile)
                def _(s):
                  r = pl.multiple_of(s * row_tile, row_tile)
                  slab = _bits(vmem_ref[b_idx, pl.ds(r, row_tile), :, :])
                  out_vmem_ref[b_idx, pl.ds(r, row_tile), :] = _unbits(
                      slab.reshape(row_tile, d_dim)
                  )

              @pl.when(step_valid < length)
              def _partial():
                n_full = step_valid // row_tile

                @pl.loop(0, n_full)
                def _(s):
                  r = pl.multiple_of(s * row_tile, row_tile)
                  slab = _bits(vmem_ref[b_idx, pl.ds(r, row_tile), :, :])
                  out_vmem_ref[b_idx, pl.ds(r, row_tile), :] = _unbits(
                      slab.reshape(row_tile, d_dim)
                  )

                rem_r = step_valid - n_full * row_tile

                @pl.when(rem_r > 0)
                def _():
                  r = pl.multiple_of(n_full * row_tile, row_tile)
                  slab_2d = _bits(
                      vmem_ref[b_idx, pl.ds(r, row_tile), :, :]
                  ).reshape(row_tile, d_dim)
                  mask = (
                      jax.lax.broadcasted_iota(jnp.int32, (row_tile, d_dim), 0)
                      < rem_r
                  )
                  out_vmem_ref[b_idx, pl.ds(r, row_tile), :] = _unbits(
                      jax.lax.select(
                          mask, slab_2d, jnp.zeros((row_tile, d_dim), vec_dtype)
                      )
                  )

                @pl.loop(pl.cdiv(step_valid, row_tile), length // row_tile)
                def _(s):
                  r = pl.multiple_of(s * row_tile, row_tile)
                  out_vmem_ref[b_idx, pl.ds(r, row_tile), :] = _unbits(
                      jnp.zeros((row_tile, d_dim), vec_dtype)
                  )

              pltpu.make_async_copy(
                  out_vmem_ref.at[b_idx, pl.ds(0, length), :],
                  o_hbm_ref.at[
                      pl.ds(pl.multiple_of(base, row_tile), length), :
                  ],
                  data_send_sem.at[b_idx],
              ).start()

          else:
            _over_valid_rows("send_start")
        elif action == "copy_out_wait":
          if use_2d_store:
            assert out_vmem_ref is not None

            @pl.when(step_valid > 0)
            def _wait_send_2d():
              pltpu.make_async_copy(
                  out_vmem_ref.at[b_idx, pl.ds(0, length), :],
                  o_hbm_ref.at[
                      pl.ds(pl.multiple_of(base, row_tile), length), :
                  ],
                  data_send_sem.at[b_idx],
              ).wait()

          else:
            _over_valid_rows("send_wait")

      if rem == 0:
        _do_len(block_size)
      elif isinstance(step_idx, int):
        _do_len(rem if step_idx == num_blocks - 1 else block_size)
      else:
        jax.lax.cond(
            step_idx == num_blocks - 1,
            lambda: _do_len(rem),
            lambda: _do_len(block_size),
        )

    @pl.when(block_idx == 0)
    def _prologue():
      _run_step(0, 0, "data_start")

    _run_step(block_idx, buf_idx, "copy_out_start")

    num_steps = pl.num_programs(0)
    next_data_block = block_idx + 1

    @pl.when(next_data_block < num_steps)
    def _queue_next():
      next_data_buf = next_data_block % num_buffers

      @pl.when(block_idx >= 1)
      def _wait_prev_out():
        _run_step(block_idx - 1, next_data_buf, "copy_out_wait")

      _run_step(next_data_block, next_data_buf, "data_start")

    @pl.when(block_idx == num_steps - 1)
    def _epilogue():
      @pl.when(block_idx >= 1)
      def _wait_prev_out():
        prev_block = block_idx - 1
        _run_step(prev_block, prev_block % num_buffers, "copy_out_wait")

      _run_step(block_idx, buf_idx, "copy_out_wait")

  scalars = jnp.stack([
      jnp.asarray(start, dtype=jnp.int32),
      jnp.asarray(num_tokens, dtype=jnp.int32),
  ])
  num_steps = pl.cdiv(
      num_tokens if isinstance(num_tokens, int) else scalars[1], block_size
  )
  if use_2d_store:
    out_shape = jax.ShapeDtypeStruct((max_out_tokens, d_dim), x.dtype)
    scratch_shapes = [
        pltpu.VMEM((num_buffers, block_size, dim0, dim1), x.dtype),
        pltpu.VMEM((num_buffers, block_size, d_dim), x.dtype),
        pltpu.SMEM((idx_window,), indices.dtype),
        pltpu.SemaphoreType.DMA(()),
        pltpu.SemaphoreType.DMA((num_buffers,)),
        pltpu.SemaphoreType.DMA((num_buffers,)),
    ]
    kernel_name = "ragged_gather_tc_2d"
  else:
    out_shape = jax.ShapeDtypeStruct((max_out_tokens, dim0, dim1), x.dtype)
    scratch_shapes = [
        pltpu.VMEM((num_buffers, block_size, dim0, dim1), x.dtype),
        pltpu.SMEM((idx_window,), indices.dtype),
        pltpu.SemaphoreType.DMA(()),
        pltpu.SemaphoreType.DMA((num_buffers,)),
        pltpu.SemaphoreType.DMA((num_buffers,)),
    ]
    kernel_name = "ragged_gather_tc"

  res = pl.pallas_call(
      _ragged_gather_kernel,
      out_shape=out_shape,
      grid=(num_steps,),
      in_specs=[
          pl.BlockSpec(memory_space=pltpu.SMEM),
          pl.BlockSpec(memory_space=pltpu.HBM),
          pl.BlockSpec(memory_space=pltpu.HBM),
      ],
      out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
      scratch_shapes=scratch_shapes,
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,),
          vmem_limit_bytes=pallas_vmem.vmem_limit_bytes(),
      ),
      name=kernel_name,
  )(scalars, indices, x)
  if out_2d and not use_2d_store:
    return res.reshape(max_out_tokens, d_dim)
  return res


def ragged_gather_reduce_tc_metadata(
    indices: jax.Array,
    start: jax.Array | int,
    num_tokens: jax.Array | int,
    *,
    top_k: int,
    block_size: int = 896,
    num_out_tokens: int | None = None,
    packed_sort: bool = True,
) -> RaggedGatherReduceMetadata:
  """Derives compacted slot order and VMEM block table for ``ragged_gather_reduce_tc``."""
  num_indices = indices.shape[0]
  if num_out_tokens is None:
    num_out_tokens = num_indices // top_k
  max_blocks, _, slots_len = _ragged_gather_reduce_tc_layout(
      num_indices, top_k, block_size, num_out_tokens=num_out_tokens
  )
  if num_out_tokens == 0 or num_indices == 0:
    empty_slots = jnp.zeros((slots_len,), jnp.int32)
    return RaggedGatherReduceMetadata(
        src_rows=empty_slots,
        tokens=empty_slots,
        blocks=jnp.zeros((1 + 4 * max_blocks,), jnp.int32),
        block_size=block_size,
        num_indices=num_indices,
    )

  start = jnp.asarray(start, dtype=jnp.int32)
  num_tokens = jnp.asarray(num_tokens, dtype=jnp.int32)
  positions = jnp.arange(num_indices, dtype=jnp.int32)
  rel = positions - start
  valid = (rel >= 0) & (rel < num_tokens)
  key = jnp.where(valid, indices, num_out_tokens).astype(jnp.int32)
  if packed_sort:
    sorted_key, sorted_positions = packed_stable_sort(key, num_out_tokens)
  else:
    sorted_key, sorted_positions = jax.lax.sort(
        (key, positions), num_keys=1, is_stable=True
    )
  return _ragged_gather_reduce_tc_metadata_from_sorted(
      sorted_key,
      sorted_positions,
      start,
      top_k=top_k,
      block_size=block_size,
      num_out_tokens=num_out_tokens,
  )


def _ragged_gather_reduce_tc_metadata_from_sorted(
    sorted_key: jax.Array,
    sorted_positions: jax.Array,
    start: jax.Array,
    *,
    top_k: int,
    block_size: int,
    num_out_tokens: int,
) -> RaggedGatherReduceMetadata:
  """``ragged_gather_reduce_tc_metadata`` after its token sort.

  ``sorted_key`` / ``sorted_positions`` are the ``num_indices`` slots sorted
  by ``(token, position)``, with out-of-window slots keyed ``num_out_tokens``
  (so they come last, in position order).
  """
  num_indices = sorted_key.shape[0]
  max_blocks, _, slots_len = _ragged_gather_reduce_tc_layout(
      num_indices, top_k, block_size, num_out_tokens=num_out_tokens
  )
  positions = jnp.arange(num_indices, dtype=jnp.int32)
  pad = slots_len - num_indices
  src_rows = jnp.pad(sorted_positions - start, (0, pad))
  tokens = jnp.pad(sorted_key, (0, pad))

  is_run_start = jnp.concatenate(
      [jnp.ones((1,), bool), sorted_key[1:] != sorted_key[:-1]]
  )
  run_start = jax.lax.cummax(jnp.where(is_run_start, positions, 0))
  int_max = jnp.iinfo(jnp.int32).max
  slot_cost = jnp.where(
      sorted_key < num_out_tokens, run_start + sorted_key, int_max
  )

  chunk = _RAGGED_GATHER_REDUCE_TC_SEARCH_CHUNK
  num_chunks = pl.cdiv(num_indices, chunk)
  cost_chunks = jnp.pad(
      slot_cost,
      (0, num_chunks * chunk - num_indices),
      constant_values=int_max,
  ).reshape(num_chunks, chunk)
  threshold = jnp.arange(max_blocks + 1, dtype=jnp.int32) * (block_size - top_k)
  full_chunks = jnp.sum(
      cost_chunks[:, -1] < threshold[:, None], axis=1, dtype=jnp.int32
  )
  row = jnp.minimum(full_chunks, num_chunks - 1)
  in_chunk = jnp.sum(
      cost_chunks[row] < threshold[:, None], axis=1, dtype=jnp.int32
  )
  slot_start = row * chunk + in_chunk

  prev_key = jnp.where(
      slot_start > 0, sorted_key[jnp.maximum(slot_start - 1, 0)], -1
  )
  next_key = jnp.where(
      slot_start < num_indices,
      sorted_key[jnp.minimum(slot_start, num_indices - 1)],
      num_out_tokens,
  )
  token_start = jnp.clip(threshold - slot_start, prev_key + 1, next_key)
  table = jnp.stack(
      [
          slot_start[:-1],
          jnp.diff(slot_start),
          token_start[:-1],
          jnp.diff(token_start),
      ],
      axis=1,
  )
  num_blocks = jnp.sum(token_start[:-1] < num_out_tokens, dtype=jnp.int32)
  blocks = jnp.concatenate([num_blocks[None], table.reshape(-1)])
  return RaggedGatherReduceMetadata(
      src_rows=src_rows.astype(jnp.int32),
      tokens=tokens.astype(jnp.int32),
      blocks=blocks.astype(jnp.int32),
      block_size=block_size,
      num_indices=num_indices,
  )


def ragged_gather_reduce_tc(
    x: jax.Array,
    metadata: RaggedGatherReduceMetadata,
    *,
    num_out_tokens: int,
    top_k: int,
    weights: jax.Array | None = None,
) -> jax.Array:
  """Reduces valid rows ``< count`` back to ``[num_out_tokens, d0, d1]`` in FP32.

  If ``weights`` (``float32[slots_len]``, indexed by compacted slot) is
  provided, each gathered row is multiplied in FP32 by its routing weight and
  rounded to ``x.dtype`` in VMEM before FP32 token accumulation, matching
  ``scale_route_weights`` + ``stable_grouped_reduce`` without reading or
  writing HBM past ``count``.
  """
  max_input_tokens, dim0, dim1 = x.shape
  block_size = metadata.block_size
  num_buffers = _RAGGED_GATHER_REDUCE_TC_NUM_BUFFERS
  align = _RAGGED_GATHER_REDUCE_TC_ALIGN
  fields = _RAGGED_GATHER_REDUCE_TC_BLOCK_FIELDS
  _, window, slots_len = _ragged_gather_reduce_tc_layout(
      metadata.num_indices, top_k, block_size, num_out_tokens=num_out_tokens
  )
  if num_out_tokens == 0 or max_input_tokens == 0:
    return jnp.zeros((num_out_tokens, dim0, dim1), x.dtype)

  lookahead = _RAGGED_GATHER_REDUCE_TC_LOOKAHEAD
  ring = lookahead + 2
  has_weights = weights is not None

  def _ragged_gather_reduce_kernel(*args):
    if has_weights:
      (
          blocks_smem_ref,
          src_hbm_ref,
          tok_hbm_ref,
          w_hbm_ref,
          x_hbm_ref,
          o_hbm_ref,
          vmem_ref,
          src_smem_ref,
          tok_smem_ref,
          w_smem_ref,
          recv_sem,
          send_sem,
          slots_sem,
      ) = args
    else:
      (
          blocks_smem_ref,
          src_hbm_ref,
          tok_hbm_ref,
          x_hbm_ref,
          o_hbm_ref,
          vmem_ref,
          src_smem_ref,
          tok_smem_ref,
          recv_sem,
          send_sem,
          slots_sem,
      ) = args
      w_hbm_ref = None
      w_smem_ref = None

    num_blocks = blocks_smem_ref[0]

    def _block(blk):
      entry = 1 + fields * blk
      return tuple(blocks_smem_ref[entry + f] for f in range(fields))

    def _window_start(slot_start):
      return jnp.minimum((slot_start // align) * align, slots_len - window)

    def _slots_loads(blk):
      r = blk % ring
      window_start = pl.multiple_of(_window_start(_block(blk)[0]), align)
      pairs = [(src_hbm_ref, src_smem_ref), (tok_hbm_ref, tok_smem_ref)]
      if has_weights:
        pairs.append((w_hbm_ref, w_smem_ref))
      return [
          pltpu.make_async_copy(
              hbm_ref.at[pl.ds(window_start, window)],
              smem_ref.at[pl.ds(r * window, window)],
              slots_sem.at[r],
          )
          for hbm_ref, smem_ref in pairs
      ]

    def _slot_base(blk):
      slot_start = _block(blk)[0]
      return (blk % ring) * window + slot_start - _window_start(slot_start)

    def _pow2_chunks(n, fn):
      off = 0
      for k in reversed(range(block_size.bit_length())):
        size = 1 << k
        bit = n & size

        def _fn_if_bit_set(off=off, size=size):
          fn(off, size)

        pl.when(bit != 0)(_fn_if_bit_set)
        off = off + bit

    def _wait_rows(b, n, sem):
      def _wait(off, size):
        del off
        rows = vmem_ref.at[b, pl.ds(0, size), :, :]
        pltpu.make_async_copy(rows, rows, sem.at[b]).wait()

      _pow2_chunks(n, _wait)

    def _dynamic_fori(lo, hi, unroll, body, carry):
      def _chunk(c, carry):
        for u in range(unroll):
          carry = body(lo + c * unroll + u, carry)
        return carry

      num_full = (hi - lo) // unroll
      carry = jax.lax.fori_loop(0, num_full, _chunk, carry)
      return jax.lax.fori_loop(lo + num_full * unroll, hi, body, carry)

    def _issuer(blk):
      b = blk % num_buffers
      num_tokens = _block(blk)[3]
      base = _slot_base(blk)

      def _issue(i, carry):
        pltpu.make_async_copy(
            x_hbm_ref.at[pl.ds(src_smem_ref[base + i], 1), :, :],
            vmem_ref.at[b, pl.ds(num_tokens + i, 1), :, :],
            recv_sem.at[b],
        ).start()
        return carry

      return _issue

    def _in_start(blk):
      _dynamic_fori(
          0,
          _block(blk)[1],
          _RAGGED_GATHER_REDUCE_TC_ISSUE_UNROLL,
          _issuer(blk),
          (),
      )

    def _in_wait(blk):
      _wait_rows(blk % num_buffers, _block(blk)[1], recv_sem)

    def _reducer(blk):
      b = blk % num_buffers
      _, _, token_start, num_tokens = _block(blk)

      # A few large static-size stores instead of one loop trip per token.
      def _zero_rows(off, size):
        vmem_ref[b, pl.ds(off, size), :, :] = jnp.zeros(
            (size, dim0, dim1), x.dtype
        )

      _pow2_chunks(num_tokens, _zero_rows)

      base = _slot_base(blk)

      def _reduce(i, carry):
        prev_t, total = carry
        t = tok_smem_ref[base + i] - token_start
        row = vmem_ref[b, num_tokens + i, :, :].astype(jnp.float32)
        if has_weights:
          w = w_smem_ref[base + i]
          row = (row * w).astype(x.dtype).astype(jnp.float32)
        total = jnp.where(t == prev_t, total, 0.0) + row
        vmem_ref[b, t, :, :] = total.astype(x.dtype)
        return t, total

      return _reduce

    def _out_start(blk):
      b = blk % num_buffers
      _, _, token_start, num_tokens = _block(blk)

      def _store(off, size):
        pltpu.make_async_copy(
            vmem_ref.at[b, pl.ds(off, size), :, :],
            o_hbm_ref.at[pl.ds(token_start + off, size), :, :],
            send_sem.at[b],
        ).start()

      _pow2_chunks(num_tokens, _store)

    def _out_wait(blk):
      _wait_rows(blk % num_buffers, _block(blk)[3], send_sem)

    def _slots_wait(blk):
      for load in _slots_loads(blk):
        load.wait()

    for blk in range(ring):

      @pl.when(blk < num_blocks)
      def _load_first_slots(blk=blk):
        for load in _slots_loads(blk):
          load.start()

    for blk in range(lookahead):

      @pl.when(blk < num_blocks)
      def _start_first_rows(blk=blk):
        _slots_wait(blk)
        _in_start(blk)

    @pl.loop(0, num_blocks)
    def _step(i):
      _in_wait(i)
      nxt = i + lookahead
      has_nxt = nxt < num_blocks

      @pl.when(nxt >= num_buffers)
      def _free_buffer():
        _out_wait(nxt - num_buffers)

      @pl.when(has_nxt)
      def _wait_next_slots():
        _slots_wait(nxt)

      nxt = jnp.minimum(nxt, num_blocks - 1)
      num_reduce = _block(i)[1]
      num_issue = jnp.where(has_nxt, _block(nxt)[1], 0)
      num_both = jnp.minimum(num_reduce, num_issue)
      issue = _issuer(nxt)
      reduce = _reducer(i)

      def _issue_and_reduce(j, carry):
        issue(j, ())
        return reduce(j, carry)

      unroll = _RAGGED_GATHER_REDUCE_TC_REDUCE_UNROLL
      carry = (jnp.int32(-1), jnp.zeros((dim0, dim1), jnp.float32))
      carry = _dynamic_fori(0, num_both, unroll, _issue_and_reduce, carry)
      _dynamic_fori(num_both, num_reduce, unroll, reduce, carry)
      _dynamic_fori(
          num_both,
          num_issue,
          _RAGGED_GATHER_REDUCE_TC_ISSUE_UNROLL,
          issue,
          (),
      )
      _out_start(i)

      @pl.when(i + ring < num_blocks)
      def _load_later_slots():
        for load in _slots_loads(i + ring):
          load.start()

    for k in range(num_buffers - lookahead):

      @pl.when(num_blocks - 1 - k >= 0)
      def _wait_last_stores(k=k):
        _out_wait(num_blocks - 1 - k)

  out_shape = jax.ShapeDtypeStruct((num_out_tokens, dim0, dim1), x.dtype)
  hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
  dma_sems = pltpu.SemaphoreType.DMA((num_buffers,))
  if has_weights:
    in_specs = [
        pl.BlockSpec(memory_space=pltpu.SMEM),
        hbm_spec,
        hbm_spec,
        hbm_spec,
        hbm_spec,
    ]
    scratch_shapes = [
        pltpu.VMEM((num_buffers, block_size, dim0, dim1), x.dtype),
        pltpu.SMEM((ring * window,), jnp.int32),
        pltpu.SMEM((ring * window,), jnp.int32),
        pltpu.SMEM((ring * window,), jnp.float32),
        dma_sems,
        dma_sems,
        pltpu.SemaphoreType.DMA((ring,)),
    ]
    call_args = (
        metadata.blocks,
        metadata.src_rows,
        metadata.tokens,
        weights.astype(jnp.float32),
        x,
    )
    kernel_name = "ragged_gather_weighted_reduce_tc"
  else:
    in_specs = [
        pl.BlockSpec(memory_space=pltpu.SMEM),
        hbm_spec,
        hbm_spec,
        hbm_spec,
    ]
    scratch_shapes = [
        pltpu.VMEM((num_buffers, block_size, dim0, dim1), x.dtype),
        pltpu.SMEM((ring * window,), jnp.int32),
        pltpu.SMEM((ring * window,), jnp.int32),
        dma_sems,
        dma_sems,
        pltpu.SemaphoreType.DMA((ring,)),
    ]
    call_args = (metadata.blocks, metadata.src_rows, metadata.tokens, x)
    kernel_name = "ragged_gather_reduce_tc"

  return pl.pallas_call(
      _ragged_gather_reduce_kernel,
      out_shape=out_shape,
      in_specs=in_specs,
      out_specs=hbm_spec,
      scratch_shapes=scratch_shapes,
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=pallas_vmem.vmem_limit_bytes(),
      ),
      name=kernel_name,
  )(*call_args)


def _scale_dscore_d_chunk(
    d_dim: int, block: int, itemsize: int, vmem_limit: int
) -> int | None:
  """Largest 128-multiple divisor of ``d_dim`` whose tiles fit in VMEM.

  Per grid step: three double-buffered ``(block, d_chunk)`` windows (``g``,
  ``y`` in and ``dy`` out) plus one FP32 ``(block, d_chunk)`` temporary (Mosaic
  fuses the rest); TPU7x measured 65.16 MiB at ``(1024, 4096)`` in bf16.
  """
  budget = int(0.75 * vmem_limit)
  for num_chunks in range(1, d_dim // 128 + 1):
    if d_dim % num_chunks or (d_dim // num_chunks) % 128:
      continue
    d_chunk = d_dim // num_chunks
    if block * d_chunk * (2 * 3 * itemsize + 4) <= budget:
      return d_chunk
  return None


def _ragged_scale_and_dscore_tc(
    g_gathered_RD: jax.Array,
    routed_output_RD: jax.Array,
    w_rows_cap: jax.Array,
    count: jax.Array,
    zero_pad_tail: bool,
) -> tuple[jax.Array, jax.Array]:
  """Scales ``g_gathered_RD`` by ``w_rows_cap`` and computes FP32 ``dScore`` over ``[0, count)``.

  The grid is ``(cdiv(count, 1024), d_dim // d_chunk)``: wide hidden sizes
  (e.g. 4096) split the feature dimension so the VMEM windows fit, and the
  ``dScore`` row sums accumulate across feature chunks.
  """
  cap, d_dim = g_gathered_RD.shape
  block = SCALE_DSCORE_BLOCK_ROWS
  itemsize = jnp.dtype(g_gathered_RD.dtype).itemsize
  vmem_limit = pallas_vmem.vmem_limit_bytes()
  d_chunk = (
      _scale_dscore_d_chunk(d_dim, block, itemsize, vmem_limit)
      if d_dim % 128 == 0
      else None
  )
  can_use_pallas = (
      not zero_pad_tail
      and cap >= block
      and cap % block == 0
      and d_chunk is not None
  )
  if not can_use_pallas:
    iota = jnp.arange(cap, dtype=jnp.int32)
    valid = iota < count
    g_f32 = jnp.where(valid[:, None], g_gathered_RD.astype(jnp.float32), 0.0)
    y_f32 = jnp.where(valid[:, None], routed_output_RD.astype(jnp.float32), 0.0)
    w_f32 = jnp.where(valid, w_rows_cap.astype(jnp.float32), 0.0)
    grad_routed = (g_f32 * w_f32[:, None]).astype(routed_output_RD.dtype)
    dw_rows = jnp.sum(g_f32 * y_f32, axis=1)
    return grad_routed, dw_rows

  w_2d = w_rows_cap.astype(jnp.float32).reshape(cap // 128, 128)
  count_1 = jnp.reshape(jnp.asarray(count, jnp.int32), (1,))

  def _scale_dscore_kernel(c_ref, g_ref, y_ref, w_ref, dy_ref, dw_ref):
    start_row = pl.program_id(0) * block
    n_valid = c_ref[0]

    @pl.when(pl.program_id(1) == 0)
    def _init_dw():
      dw_ref[...] = jnp.zeros_like(dw_ref)

    @pl.when(start_row + block <= n_valid)
    def _full_block():
      g_f32 = g_ref[...].astype(jnp.float32)
      y_f32 = y_ref[...].astype(jnp.float32)
      w_col = jnp.broadcast_to(w_ref[...].reshape(block, 1), g_ref.shape)
      dy_ref[...] = (g_f32 * w_col).astype(dy_ref.dtype)
      dw_ref[...] += jnp.sum(g_f32 * y_f32, axis=1).reshape(8, 128)

    @pl.when(start_row < n_valid)
    def _maybe_partial():
      @pl.when(start_row + block > n_valid)
      def _partial_block():
        rows_2d = start_row + jax.lax.broadcasted_iota(
            jnp.int32, g_ref.shape, 0
        )
        valid_2d = rows_2d < n_valid
        g_f32 = jnp.where(valid_2d, g_ref[...].astype(jnp.float32), 0.0)
        y_f32 = jnp.where(valid_2d, y_ref[...].astype(jnp.float32), 0.0)
        w_col = jnp.broadcast_to(w_ref[...].reshape(block, 1), g_ref.shape)
        w_f32 = jnp.where(valid_2d, w_col, 0.0)
        dy_ref[...] = (g_f32 * w_f32).astype(dy_ref.dtype)
        dw_ref[...] += jnp.sum(g_f32 * y_f32, axis=1).reshape(8, 128)

  grad_routed_RD, dw_2d = pl.pallas_call(
      _scale_dscore_kernel,
      out_shape=[
          jax.ShapeDtypeStruct((cap, d_dim), routed_output_RD.dtype),
          jax.ShapeDtypeStruct((cap // 128, 128), jnp.float32),
      ],
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(pl.cdiv(count_1[0], block), d_dim // d_chunk),
          in_specs=[
              pl.BlockSpec((block, d_chunk), lambda i, j, c_ref: (i, j)),
              pl.BlockSpec((block, d_chunk), lambda i, j, c_ref: (i, j)),
              pl.BlockSpec((8, 128), lambda i, j, c_ref: (i, 0)),
          ],
          out_specs=[
              pl.BlockSpec((block, d_chunk), lambda i, j, c_ref: (i, j)),
              pl.BlockSpec((8, 128), lambda i, j, c_ref: (i, 0)),
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary"),
          vmem_limit_bytes=vmem_limit,
      ),
      name="ragged_scale_and_dscore_tc",
  )(count_1, g_gathered_RD, routed_output_RD, w_2d)
  return grad_routed_RD, dw_2d.reshape(cap)


def _repack_2d_to_3d_valid_tc(
    x_2d: jax.Array,
    count: jax.Array,
) -> jax.Array:
  """Repacks ``[0, cdiv(count, block) * block)`` of ``[cap, D]`` to ``[cap, D // 128, 128]``.

  Avoids a full-buffer ``[cap, D] -> [cap, D // 128, 128]`` HBM layout copy over
  unused padding rows past ``count``.
  """
  cap, d_dim = x_2d.shape
  dim0, dim1 = d_dim // 128, 128
  itemsize = jnp.dtype(x_2d.dtype).itemsize
  row_tile = _packed_row_tile(itemsize)
  vmem_limit = pallas_vmem.vmem_limit_bytes()
  repack_block = None
  if d_dim >= 128 and d_dim % 128 == 0:
    for candidate in (512, 256, 128):
      if (
          cap >= candidate
          and cap % candidate == 0
          and candidate % row_tile == 0
          and candidate * d_dim * itemsize * 4 <= int(0.75 * vmem_limit)
      ):
        repack_block = candidate
        break
  if repack_block is None:
    return x_2d.reshape(cap, dim0, dim1)

  count_1 = jnp.reshape(
      jnp.clip(jnp.asarray(count, jnp.int32), 0, cap),
      (1,),
  )

  def _repack_kernel(c_ref, in_2d_ref, out_3d_ref):
    del c_ref
    for r in range(0, repack_block, row_tile):
      slab = in_2d_ref[pl.ds(r, row_tile), :]
      out_3d_ref[pl.ds(r, row_tile), :, :] = slab.reshape(row_tile, dim0, dim1)

  return pl.pallas_call(
      _repack_kernel,
      out_shape=jax.ShapeDtypeStruct((cap, dim0, dim1), x_2d.dtype),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(pl.cdiv(count_1[0], repack_block),),
          in_specs=[
              pl.BlockSpec((repack_block, d_dim), lambda i, c_ref: (i, 0))
          ],
          out_specs=pl.BlockSpec(
              (repack_block, dim0, dim1), lambda i, c_ref: (i, 0, 0)
          ),
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
          vmem_limit_bytes=vmem_limit,
      ),
      name="repack_2d_to_3d_valid_tc",
  )(count_1, x_2d)


# --- PyTorch <-> JAX Custom Operators (@pallas.jax_op) ---


def _roe_window_routing_metadata(
    ids_flat_M: jax.Array,
    ep_rank_1: jax.Array,
    *,
    num_experts: int,
    ep_size: int,
    top_k: int,
    num_out_tokens: int,
    cap: int,
    reduce_block_size: int,
    with_overflow: bool = False,
    scores_flat_M: jax.Array | None = None,
    rank_pad_rows: int = 0,
    counting_sort: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
  """Ring-of-Experts routing keeping only this shard's ``[cap]`` window.

  Every table after the expert sort covers only this rank's window
  ``[start, start + cap)`` of the sorted slots (as MaxText's
  ``moe_tc_window_routing``): the token ids are ``[cap]`` and the returned
  ``start`` is 0, so the reduce metadata sorts and scans ``cap`` instead of
  ``M = G * top_k`` slots. The gather and reduce outputs are bitwise identical
  to the full-``M`` version.

  With ``with_overflow=True`` (``ep_overflow_mode="chunked"``) three more
  outputs, from the same expert sort, describe the routes past ``cap`` for
  the overflow tail (``components/ep_overflow.py``):

  - ``slot_order_M`` (int32 ``[M]``): the full expert-sorted slot order.
  - ``unclamped_group_sizes_e`` (int32 ``[e]``): this rank's per-local-expert
    route counts before the ``cap`` clamp.
  - ``overflow_start_count_2`` (int32 ``[2]``): ``[start, unclamped_count]``,
    the absolute offset of this rank's first sorted slot in ``slot_order_M``
    and its number of local routes. Tail window ``j >= 1`` covers
    ``slot_order_M[start + j * cap : start + (j + 1) * cap]``.

  The first seven outputs are identical in both modes.

  With ``scores_flat_M``, an output after the first seven holds the FP32
  scores of the window's slots (``scores_flat_M[window_slot_order_cap]``, 0
  past ``count``), carried through the expert sort instead of gathered.

  With ``rank_pad_rows > 0``, every EP rank's block of ``T`` tokens in the
  all-gathered buffer is followed by ``rank_pad_rows`` rows that are not
  tokens (``dispatch_roe_ag`` with ``roe_fuse_routing_into_token_ag`` puts
  the routing ids and scores there). Token ``t`` then sits at buffer row
  ``t + (t // T) * rank_pad_rows``, which every token index in the tables
  holds, and ``num_out_tokens`` must be the buffer's row count
  ``ep_size * (T + rank_pad_rows)``. No route points at a padding row, so the
  reduce kernels write zeros there.

  ``counting_sort=True`` builds the same tables without sorting all ``M``
  slots (``_roe_window_routing_metadata_counting``); it does not support
  ``with_overflow``. ``interpret`` runs its Pallas kernel in TPU interpret
  mode (CPU tests).
  """
  if counting_sort:
    if with_overflow:
      raise ValueError("counting_sort=True does not support with_overflow.")
    return _roe_window_routing_metadata_counting(
        ids_flat_M,
        ep_rank_1,
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=num_out_tokens,
        cap=cap,
        reduce_block_size=reduce_block_size,
        scores_flat_M=scores_flat_M,
        rank_pad_rows=rank_pad_rows,
        interpret=interpret,
    )
  if with_overflow and scores_flat_M is not None:
    # The scores output would shift the overflow outputs from [7:10] to [8:11].
    raise ValueError(
        "with_overflow=True does not support scores_flat_M; pass"
        " scores_flat_M=None and gather the row scales instead."
    )
  sorted_experts_M, slot_order_M, *sorted_scores = _sort_slots_by_expert(
      ids_flat_M,
      num_experts,
      None if scores_flat_M is None else scores_flat_M.astype(jnp.float32),
  )
  group_offsets_Ep1 = _sorted_expert_offsets(sorted_experts_M, num_experts)
  shard_idx = ep_rank_1[0].astype(jnp.int32)
  local_num_experts = num_experts // ep_size
  local_offsets_ep1 = jax.lax.dynamic_slice_in_dim(
      group_offsets_Ep1,
      shard_idx * local_num_experts,
      local_num_experts + 1,
      axis=0,
  )
  start = local_offsets_ep1[0]
  clamped_offsets_ep1 = jnp.minimum(local_offsets_ep1, start + cap)
  local_group_sizes_e = jnp.diff(clamped_offsets_ep1).astype(jnp.int32)
  count = (clamped_offsets_ep1[local_num_experts] - start).astype(jnp.int32)

  # Rows past `count` hold other shards' slots or padding; every consumer
  # masks them with `count`.
  slot_order_i32_M = slot_order_M.astype(jnp.int32)
  if ids_flat_M.shape[0] > 0:
    window_slot_order_cap = jax.lax.dynamic_slice_in_dim(
        jnp.pad(slot_order_i32_M, (0, cap)), start, cap, axis=0
    )
  else:
    window_slot_order_cap = jnp.zeros((cap,), dtype=jnp.int32)
  token_ids_sorted_cap = window_slot_order_cap // top_k
  if rank_pad_rows:
    token_ids_sorted_cap = _pad_rank_token_rows(
        token_ids_sorted_cap,
        num_slots=ids_flat_M.shape[0],
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=num_out_tokens,
        rank_pad_rows=rank_pad_rows,
        with_overflow=with_overflow,
    )
  meta = ragged_gather_reduce_tc_metadata(
      token_ids_sorted_cap,
      0,
      count,
      top_k=top_k,
      block_size=reduce_block_size,
      num_out_tokens=num_out_tokens,
      packed_sort=True,
  )
  # Tables are sliced to this shard's [cap] window, so window start is always 0.
  start_count_2 = jnp.stack([jnp.int32(0), count]).astype(jnp.int32)
  outputs = (
      local_group_sizes_e,
      token_ids_sorted_cap,
      window_slot_order_cap,
      start_count_2,
      meta.src_rows,
      meta.tokens,
      meta.blocks,
  )
  if sorted_scores:
    valid_cap = jnp.arange(cap, dtype=jnp.int32) < count
    window_scores_cap = jax.lax.dynamic_slice_in_dim(
        jnp.pad(sorted_scores[0], (0, cap)), start, cap, axis=0
    )
    outputs += (jnp.where(valid_cap, window_scores_cap, 0.0),)
  if not with_overflow:
    return outputs
  unclamped_group_sizes_e = jnp.diff(local_offsets_ep1).astype(jnp.int32)
  unclamped_count = local_offsets_ep1[local_num_experts] - start
  overflow_start_count_2 = jnp.stack([start, unclamped_count]).astype(jnp.int32)
  return outputs + (
      slot_order_i32_M,
      unclamped_group_sizes_e,
      overflow_start_count_2,
  )


def _pad_rank_token_rows(
    token_ids: jax.Array,
    *,
    num_slots: int,
    ep_size: int,
    top_k: int,
    num_out_tokens: int,
    rank_pad_rows: int,
    with_overflow: bool,
) -> jax.Array:
  """Maps global token ids to rows of a buffer with padding rows per rank.

  See ``rank_pad_rows`` in ``_roe_window_routing_metadata``.
  """
  if with_overflow:
    # The overflow tail derives its token ids from `slot_order_M` itself.
    raise ValueError("rank_pad_rows does not support with_overflow=True.")
  if rank_pad_rows < 0 or num_slots % (top_k * ep_size):
    raise ValueError(
        f"rank_pad_rows={rank_pad_rows} needs rank_pad_rows >= 0 and the"
        f" {num_slots} routed slots to split evenly over ep_size={ep_size}"
        f" ranks of top_k={top_k} slots per token."
    )
  tokens_per_rank = num_slots // (top_k * ep_size)
  if num_out_tokens != ep_size * (tokens_per_rank + rank_pad_rows):
    raise ValueError(
        f"num_out_tokens={num_out_tokens} must be the padded buffer's"
        f" ep_size * (T + rank_pad_rows) = {ep_size} *"
        f" ({tokens_per_rank} + {rank_pad_rows}) rows."
    )
  if tokens_per_rank == 0:
    return token_ids
  return token_ids + (token_ids // tokens_per_rank) * rank_pad_rows


_LANES = 128
# Rows of 128 slots per grid step of `_compact_rows`.
_COMPACT_ROWS_BLOCK = 512
# Integer-valued FP32 sums are exact below this.
_EXACT_F32_INT_LIMIT = 1 << 24


def _exclusive_cumsum_last(x: jax.Array, max_value: int) -> jax.Array:
  """Exclusive prefix sum along the last axis of int32 counts in ``[0, max_value]``.

  Lowers to matmuls with a 0/1 triangular matrix over 128-wide chunks plus a
  recursive scan of the chunk totals: XLA's TPU ``cumsum`` is a slow
  reduce-window (110 us for 655360 int32 on v6e). Counts up to 256 are exact
  in BF16 and their sums in the FP32 accumulator; larger counts use
  ``HIGHEST`` precision, exact while every sum stays below ``2**24`` (callers
  keep their totals below that).
  """
  *lead, n = x.shape
  x = x.astype(jnp.int32)
  if n == 0:
    return x
  if n <= _LANES:
    tri = (
        jnp.arange(n, dtype=jnp.int32)[:, None]
        < jnp.arange(n, dtype=jnp.int32)[None, :]
    )
    if max_value <= 256:
      dtype, precision = jnp.bfloat16, jax.lax.Precision.DEFAULT
    else:
      dtype, precision = jnp.float32, jax.lax.Precision.HIGHEST
    out = jnp.einsum(
        "...i,ij->...j",
        x.astype(dtype),
        tri.astype(dtype),
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    return out.astype(jnp.int32)
  n_pad = pl.cdiv(n, _LANES) * _LANES
  xp = jnp.pad(x, [(0, 0)] * len(lead) + [(0, n_pad - n)])
  xr = xp.reshape(*lead, n_pad // _LANES, _LANES)
  within = _exclusive_cumsum_last(xr, max_value)
  carry = _exclusive_cumsum_last(
      jnp.sum(xr, axis=-1, dtype=jnp.int32), max_value * _LANES
  )
  out = within + carry[..., None]
  return out.reshape(*lead, n_pad)[..., :n]


def _compact_rows_kernel(
    count_ref, offset_ref, shift_ref, *refs, num_payloads: int, block_rows: int
):
  """Stable compaction of ``[rows, 128]`` slots into a flat ``[out]`` buffer.

  Per row ``r``, the valid lanes (``shift >= 0``) are packed to the front of
  the row with a 7-step lane butterfly (lane ``i`` moves left by its
  ``shift``, the number of invalid lanes before it, one bit per step; the
  moves never collide), then appended at flat offset ``offset[r]``. The
  partially filled output row is carried in registers, so each row costs one
  rotate, two selects and one store per payload, and no output reads.
  """
  p = num_payloads
  in_refs = refs[:p]
  out_refs = refs[p : 2 * p]
  packed_refs = refs[2 * p : 3 * p]
  carry_ref = refs[3 * p]
  b = pl.program_id(0)

  @pl.when(b == 0)
  def _init():
    for o in out_refs:
      o[...] = jnp.zeros_like(o)
    carry_ref[...] = jnp.zeros_like(carry_ref)

  shift = shift_ref[...]
  vals = [r[...] for r in in_refs]
  valid = shift >= 0
  for s in range(7):
    d = 1 << s
    moving = valid & (((shift >> s) & 1) == 1)
    # `roll(x, 128 - d)` brings lane `i + d` to lane `i`.
    arrive = pltpu.roll(moving.astype(jnp.int32), _LANES - d, 1) != 0
    shift = jnp.where(arrive, pltpu.roll(shift, _LANES - d, 1), shift)
    vals = [
        jnp.where(arrive, pltpu.roll(v, _LANES - d, 1), v) for v in vals
    ]
    valid = arrive | (valid & jnp.logical_not(moving))
  for ref, v in zip(packed_refs, vals):
    ref[...] = v

  lane = jax.lax.broadcasted_iota(jnp.int32, (1, _LANES), 1)

  def _append(i, carry):
    r = b * block_rows + i
    n = count_ref[r]
    off = offset_ref[r]
    col = off % _LANES
    row = off // _LANES
    end = col + n
    lo_mask = (lane >= col) & (lane < end)
    hi_mask = lane < end - _LANES
    cross = end >= _LANES
    new_carry = []
    for j in range(p):
      rolled = pltpu.roll(packed_refs[j][pl.ds(i, 1), :], col, 1)
      lo = jnp.where(lo_mask, rolled, carry[j])
      out_refs[j][pl.ds(row, 1), :] = lo
      new_carry.append(
          jnp.where(cross, jnp.where(hi_mask, rolled, 0), lo)
      )
    return tuple(new_carry)

  carry = jax.lax.fori_loop(
      0,
      block_rows,
      _append,
      tuple(carry_ref[j] for j in range(p)),
      unroll=8,
  )
  for j in range(p):
    carry_ref[j] = carry[j]

  # The last row's spill into the next output row is only in the carry.
  @pl.when(b == pl.num_programs(0) - 1)
  def _flush():
    last = (b + 1) * block_rows - 1
    row = (offset_ref[last] + count_ref[last]) // _LANES
    for j in range(p):
      out_refs[j][pl.ds(row, 1), :] = carry[j]


def _compact_rows(
    shift_rows: jax.Array,
    payload_rows: list[jax.Array],
    row_count: jax.Array,
    row_offset: jax.Array,
    out_len: int,
    *,
    interpret: bool = False,
) -> list[jax.Array]:
  """Packs the valid slots of ``[rows, 128]`` int32 payloads into ``[out_len]``.

  ``shift_rows`` is, per valid slot, the number of invalid slots before it
  in its row, and -1 for invalid slots. ``row_count`` / ``row_offset`` are
  each row's valid count and its exclusive prefix sum; their total must not
  exceed ``out_len``. Entries past the total are 0.
  """
  num_rows = shift_rows.shape[0]
  block_rows = min(_COMPACT_ROWS_BLOCK, num_rows)
  if num_rows % block_rows:
    raise ValueError(f"rows ({num_rows}) must be a multiple of {block_rows}.")
  out_rows = pl.cdiv(out_len, _LANES) + 1
  p = len(payload_rows)
  in_spec = pl.BlockSpec((block_rows, _LANES), lambda b, *_: (b, 0))
  out_spec = pl.BlockSpec((out_rows, _LANES), lambda b, *_: (0, 0))
  outs = pl.pallas_call(
      functools.partial(
          _compact_rows_kernel, num_payloads=p, block_rows=block_rows
      ),
      out_shape=[jax.ShapeDtypeStruct((out_rows, _LANES), jnp.int32)] * p,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=(num_rows // block_rows,),
          in_specs=[in_spec] * (1 + p),
          out_specs=[out_spec] * p,
          scratch_shapes=[pltpu.VMEM((block_rows, _LANES), jnp.int32)] * p
          + [pltpu.VMEM((p, 1, _LANES), jnp.int32)],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary",)
      ),
      interpret=pltpu.InterpretParams() if interpret else False,
  )(row_count, row_offset, shift_rows, *payload_rows)
  return [o.reshape(-1)[:out_len] for o in outs]


def _pack_valid(
    valid: jax.Array,
    payloads: list[jax.Array],
    out_len: int,
    *,
    interpret: bool = False,
) -> list[jax.Array]:
  """Stable compaction of flat int32 ``payloads`` where ``valid``.

  ``valid.sum()`` must not exceed ``out_len``; entries past it are 0.
  """
  n = valid.shape[0]
  num_rows = pl.cdiv(n, _LANES)
  block_rows = min(_COMPACT_ROWS_BLOCK, pl.cdiv(num_rows, 8) * 8)
  num_rows = pl.cdiv(num_rows, block_rows) * block_rows

  def _rows(x):
    return jnp.pad(x, (0, num_rows * _LANES - n)).reshape(num_rows, _LANES)

  valid_rows = _rows(valid.astype(jnp.int32))
  lane = jax.lax.broadcasted_iota(jnp.int32, valid_rows.shape, 1)
  shift_rows = jnp.where(
      valid_rows > 0, lane - _exclusive_cumsum_last(valid_rows, 1), -1
  )
  row_count = jnp.sum(valid_rows, axis=1, dtype=jnp.int32)
  return _compact_rows(
      shift_rows,
      [_rows(x) for x in payloads],
      row_count,
      _exclusive_cumsum_last(row_count, _LANES),
      out_len,
      interpret=interpret,
  )


def _shift_flat(x: jax.Array, d: int, fill) -> jax.Array:
  """``y[i] = x[i + d]``, ``fill`` outside ``x``."""
  n = x.shape[0]
  if d > 0:
    return jnp.concatenate([x[d:], jnp.full((d,), fill, x.dtype)])
  return jnp.concatenate([jnp.full((-d,), fill, x.dtype), x[: n + d]])


def _roe_window_routing_metadata_counting(
    ids_flat_M: jax.Array,
    ep_rank_1: jax.Array,
    *,
    num_experts: int,
    ep_size: int,
    top_k: int,
    num_out_tokens: int,
    cap: int,
    reduce_block_size: int,
    scores_flat_M: jax.Array | None = None,
    rank_pad_rows: int = 0,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
  """``_roe_window_routing_metadata`` without sorting the ``M`` slots.

  Returns the same tables (bitwise; window rows past ``count`` are 0 instead
  of other shards' slots, and every consumer masks them). The sort-based path
  stably sorts all ``M = G * top_k`` gathered slots by expert (one
  ``sort(u32[M])``, ~300 us at ``M = 655360`` on TPU7x) and then sorts the
  ``[cap]`` window by token for the reduce tables. Only this shard's
  ``E / ep_size`` local experts matter (about ``M / ep_size`` routes), so:

  1. A Pallas kernel (``_compact_rows``) packs the local routes in slot
     order into a ``[2 * cap]`` list (flat slot, local expert, score).
  2. Counting sort on that list (dense, no sort): a one-hot over the local
     experts and its prefix sum give each route's rank within its expert,
     hence its window row, and whether it is past ``cap`` (dropped, exactly
     the sort-based path's drop rule).
  3. Each token's routes are contiguous in the list (at most ``top_k``); a
     ``top_k``-wide shuffle orders them by expert, and a second compaction
     packs the kept routes: (token, window row) order, i.e. the reduce
     tables' token sort.
  4. Window: inverting the ``<= cap`` window rows is a sort of ``[cap]``
     unique keys, as small as the sort-based path's second sort.

  More than ``2 * cap`` local routes (over twice the capacity) takes the
  sort-based path, via ``lax.cond``. ``rank_pad_rows`` remaps the token
  indices as in ``_roe_window_routing_metadata``.
  """
  m = ids_flat_M.shape[0]
  g, k = num_out_tokens, top_k
  sort_kwargs = dict(
      num_experts=num_experts,
      ep_size=ep_size,
      top_k=top_k,
      num_out_tokens=num_out_tokens,
      cap=cap,
      reduce_block_size=reduce_block_size,
      scores_flat_M=scores_flat_M,
      rank_pad_rows=rank_pad_rows,
  )
  if m == 0 or g == 0:
    return _roe_window_routing_metadata(ids_flat_M, ep_rank_1, **sort_kwargs)
  if rank_pad_rows:
    # `num_out_tokens` counts the padded buffer's rows; tokens are M / top_k.
    def _token_rows(token_ids):
      return _pad_rank_token_rows(
          token_ids,
          num_slots=m,
          ep_size=ep_size,
          top_k=k,
          num_out_tokens=num_out_tokens,
          rank_pad_rows=rank_pad_rows,
          with_overflow=False,
      )

    _token_rows(jnp.zeros((1,), jnp.int32))  # Validates the shapes.
    g = m // k
  else:
    if m != g * k:
      raise ValueError(
          f"counting_sort needs M == num_out_tokens * top_k, got {m} !="
          f" {g} * {k}."
      )

    def _token_rows(token_ids):
      return token_ids

  e = num_experts // ep_size
  if m * e >= 2**31 or m >= _EXACT_F32_INT_LIMIT:
    raise ValueError(f"counting_sort does not support M = {m}, E_local = {e}.")
  shard_idx = ep_rank_1[0].astype(jnp.int32)
  rel_M = ids_flat_M.astype(jnp.int32) - shard_idx * e
  local_M = (rel_M >= 0) & (rel_M < e)
  num_local = jnp.sum(local_M, dtype=jnp.int32)
  list_len = min(pl.cdiv(m, _LANES), pl.cdiv(2 * cap, _LANES)) * _LANES

  def _counting():
    # 1. Local routes in slot order: `slot * e + expert`, and the scores.
    payloads = [jnp.arange(m, dtype=jnp.int32) * e + rel_M]
    if scores_flat_M is not None:
      payloads.append(
          jax.lax.bitcast_convert_type(
              scores_flat_M.astype(jnp.float32), jnp.int32
          )
      )
    code_q, *score_q = _pack_valid(
        local_M, payloads, list_len, interpret=interpret
    )
    iota_q = jnp.arange(list_len, dtype=jnp.int32)
    valid_q = iota_q < num_local
    rel_q = code_q % e
    slot_q = code_q // e
    # Padding rows get unique token ids so they form no token run.
    tok_q = jnp.where(valid_q, slot_q // k, g + iota_q)

    # 2. Rank within the local expert, window row, kept.
    onehot_jq = (
        (rel_q[None, :] == jnp.arange(e, dtype=jnp.int32)[:, None])
        & valid_q[None, :]
    ).astype(jnp.int32)
    before_jq = _exclusive_cumsum_last(onehot_jq, 1)
    hist_j = before_jq[:, -1] + onehot_jq[:, -1]
    offsets_j = jnp.cumsum(hist_j) - hist_j
    group_sizes_j = jnp.clip(cap - offsets_j, 0, hist_j).astype(jnp.int32)
    count = jnp.minimum(num_local, cap).astype(jnp.int32)
    window_row_q = jnp.sum(onehot_jq * (offsets_j[:, None] + before_jq), axis=0)
    end_q = jnp.sum(onehot_jq * (offsets_j + group_sizes_j)[:, None], axis=0)
    kept_q = (valid_q & (window_row_q < end_q)).astype(jnp.int32)

    # 3. Order each token's routes by (expert, slot): new list position
    # `q - (run entries before q) + (run entries ordered before q)`.
    run_pos_q = jnp.zeros_like(iota_q)
    run_rank_q = jnp.zeros_like(iota_q)
    for d in range(1, k):
      for sign in (-1, 1):
        same = _shift_flat(tok_q, sign * d, -1) == tok_q
        other_rel = _shift_flat(rel_q, sign * d, e)
        if sign < 0:
          run_pos_q += same
          run_rank_q += same & (other_rel <= rel_q)
        else:
          run_rank_q += same & (other_rel < rel_q)
    new_pos_q = iota_q - run_pos_q + run_rank_q
    moved = []
    for x in [kept_q, window_row_q, slot_q, *score_q]:
      y = jnp.where(new_pos_q == iota_q, x, 0)
      for d in range(1, k):
        for sd in (-d, d):
          y += jnp.where(
              _shift_flat(new_pos_q, sd, -1) == iota_q,
              _shift_flat(x, sd, 0),
              0,
          )
      moved.append(y)
    kept_q, *payloads_q = moved
    window_row_c, slot_c, *score_c = _pack_valid(
        kept_q > 0, payloads_q, cap, interpret=interpret
    )

    # Reduce tables: the packed routes are in (token, window row) order;
    # rows past `count` follow in position order, as in the sort.
    iota_cap = jnp.arange(cap, dtype=jnp.int32)
    valid_cap = iota_cap < count
    sorted_key = jnp.where(valid_cap, _token_rows(slot_c // k), num_out_tokens)
    sorted_positions = jnp.where(valid_cap, window_row_c, iota_cap)
    meta = _ragged_gather_reduce_tc_metadata_from_sorted(
        sorted_key,
        sorted_positions,
        jnp.int32(0),
        top_k=k,
        block_size=reduce_block_size,
        num_out_tokens=num_out_tokens,
    )

    # 4. Window: order the packed routes by window row (unique keys).
    _, window_slot_order_cap, *window_score_bits = jax.lax.sort(
        (sorted_positions, slot_c, *score_c), num_keys=1, is_stable=False
    )
    outputs = (
        group_sizes_j,
        _token_rows(window_slot_order_cap // k),
        window_slot_order_cap,
        jnp.stack([jnp.int32(0), count]).astype(jnp.int32),
        meta.src_rows,
        meta.tokens,
        meta.blocks,
    )
    if window_score_bits:
      outputs += (
          jax.lax.bitcast_convert_type(window_score_bits[0], jnp.float32),
      )
    return outputs

  if list_len >= m:
    return _counting()

  def _sorting():
    out = _roe_window_routing_metadata(ids_flat_M, ep_rank_1, **sort_kwargs)
    # Same window-tail convention as the counting sort.
    count = out[3][1]
    valid_cap = jnp.arange(cap, dtype=jnp.int32) < count
    return (
        out[0],
        jnp.where(valid_cap, out[1], 0),
        jnp.where(valid_cap, out[2], 0),
        *out[3:],
    )

  return jax.lax.cond(num_local <= list_len, _counting, _sorting)


# @pallas.jax_op requires positional static args; _roe_window_routing_metadata
# uses keyword-only args for readability and direct unit-test calls.
@pallas.jax_op("tt_moe::roe_routing_metadata")
def _roe_routing_metadata_tpu(
    ids_flat_M: jax.Array,
    ep_rank_1: jax.Array,
    num_experts: int,
    ep_size: int,
    top_k: int,
    num_out_tokens: int,
    cap: int,
    reduce_block_size: int,
    rank_pad_rows: int,
    counting_sort: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  return _roe_window_routing_metadata(
      ids_flat_M,
      ep_rank_1,
      num_experts=num_experts,
      ep_size=ep_size,
      top_k=top_k,
      num_out_tokens=num_out_tokens,
      cap=cap,
      reduce_block_size=reduce_block_size,
      rank_pad_rows=rank_pad_rows,
      counting_sort=counting_sort,
  )


@pallas.jax_op("tt_moe::roe_routing_metadata_with_overflow")
def _roe_routing_metadata_with_overflow_tpu(
    ids_flat_M: jax.Array,
    ep_rank_1: jax.Array,
    num_experts: int,
    ep_size: int,
    top_k: int,
    num_out_tokens: int,
    cap: int,
    reduce_block_size: int,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  return _roe_window_routing_metadata(
      ids_flat_M,
      ep_rank_1,
      num_experts=num_experts,
      ep_size=ep_size,
      top_k=top_k,
      num_out_tokens=num_out_tokens,
      cap=cap,
      reduce_block_size=reduce_block_size,
      with_overflow=True,
  )


@pallas.jax_op("tt_moe::roe_routing_metadata_scores")
def _roe_routing_metadata_scores_tpu(
    ids_flat_M: jax.Array,
    ep_rank_1: jax.Array,
    scores_flat_M: jax.Array,
    num_experts: int,
    ep_size: int,
    top_k: int,
    num_out_tokens: int,
    cap: int,
    reduce_block_size: int,
    rank_pad_rows: int,
    counting_sort: bool = False,
) -> tuple[jax.Array, ...]:
  return _roe_window_routing_metadata(
      ids_flat_M,
      ep_rank_1,
      num_experts=num_experts,
      ep_size=ep_size,
      top_k=top_k,
      num_out_tokens=num_out_tokens,
      cap=cap,
      reduce_block_size=reduce_block_size,
      scores_flat_M=scores_flat_M,
      rank_pad_rows=rank_pad_rows,
      counting_sort=counting_sort,
  )


@pallas.jax_op("tt_moe::roe_gather_fwd")
def _roe_gather_fwd(
    x_all_GD: jax.Array,
    token_ids_sorted_cap: jax.Array,
    start_count_2: jax.Array,
    cap: int,
    gather_block_size: int,
    zero_pad_tail: bool,
) -> jax.Array:
  # ``x_all_GD`` is either ``[G, D]`` or already in the kernels' 3D
  # ``[G, D // 128, 128]`` layout (the EP all-gather moved the 3D view).
  if x_all_GD.ndim == 3:
    g_tokens, dim0, dim1 = x_all_GD.shape
    d_dim = dim0 * dim1
    x3d = x_all_GD
  else:
    g_tokens, d_dim = x_all_GD.shape
    x3d = x_all_GD.reshape(g_tokens, d_dim // 128, 128)
  itemsize = jnp.dtype(x_all_GD.dtype).itemsize
  if roe_gather_out_2d(cap, itemsize, zero_pad_tail):
    eff_block = min(
        gather_block_size,
        safe_gather_block_size(
            hidden_dim=d_dim,
            itemsize=itemsize,
            requested_block_size=gather_block_size,
            out_2d=True,
        ),
    )
    return ragged_gather_tc(
        x3d,
        token_ids_sorted_cap,
        start=start_count_2[0],  # Always 0 for window-sliced tables.
        num_tokens=start_count_2[1],
        max_out_tokens=cap,
        block_size=eff_block,
        out_2d=True,
    )
  out3d = ragged_gather_tc(
      x3d,
      token_ids_sorted_cap,
      start=start_count_2[0],  # Always 0 for window-sliced tables.
      num_tokens=start_count_2[1],
      max_out_tokens=cap,
      block_size=gather_block_size,
  )
  out2d = out3d.reshape(cap, d_dim)
  if zero_pad_tail:
    valid = jnp.arange(cap, dtype=jnp.int32) < start_count_2[1]
    out2d = jnp.where(valid[:, None], out2d, jnp.zeros((), out2d.dtype))
  return out2d


@pallas.jax_op("tt_moe::roe_gather_bwd")
def _roe_gather_bwd(
    grad_routed_RD: jax.Array,
    start_count_2: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    num_indices: int,
    num_out_tokens: int,
    top_k: int,
    reduce_block_size: int,
    out_3d: bool,
) -> jax.Array:
  _, d_dim = grad_routed_RD.shape
  meta = RaggedGatherReduceMetadata(
      src_rows=src_rows,
      tokens=tokens,
      blocks=blocks,
      block_size=reduce_block_size,
      num_indices=num_indices,
  )
  grad3d = _repack_2d_to_3d_valid_tc(grad_routed_RD, start_count_2[1])
  out3d = ragged_gather_reduce_tc(
      grad3d,
      meta,
      num_out_tokens=num_out_tokens,
      top_k=top_k,
      weights=None,
  )
  if out_3d:
    return out3d
  return out3d.reshape(num_out_tokens, d_dim)


@pallas.jax_op("tt_moe::roe_unsort_fwd")
def _roe_unsort_fwd(
    routed_output_RD: jax.Array,
    scores_flat_M: jax.Array,
    token_ids_sorted_cap: jax.Array,
    window_slot_order_cap: jax.Array,
    start_count_2: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    num_out_tokens: int,
    top_k: int,
    gather_block_size: int,
    reduce_block_size: int,
    zero_pad_tail: bool,
    out_3d: bool,
) -> jax.Array:
  del gather_block_size, zero_pad_tail
  cap, d_dim = routed_output_RD.shape
  count = start_count_2[1]
  iota_cap = jnp.arange(cap, dtype=jnp.int32)
  valid_cap = iota_cap < count
  w_flat = scores_flat_M.astype(jnp.float32)
  if w_flat.shape[0] > 0:
    w_rows_cap = jnp.where(valid_cap, w_flat[window_slot_order_cap], 0.0)
  else:
    w_rows_cap = jnp.zeros((cap,), dtype=jnp.float32)

  safe_src = jnp.clip(src_rows, 0, max(cap - 1, 0))
  weights_compacted_S = w_rows_cap[safe_src]

  meta = RaggedGatherReduceMetadata(
      src_rows=src_rows,
      tokens=tokens,
      blocks=blocks,
      block_size=reduce_block_size,
      num_indices=token_ids_sorted_cap.shape[0],
  )
  out3d = ragged_gather_reduce_tc(
      _repack_2d_to_3d_valid_tc(routed_output_RD, count),
      meta,
      num_out_tokens=num_out_tokens,
      top_k=top_k,
      weights=weights_compacted_S,
  )
  if out_3d:
    return out3d
  return out3d.reshape(num_out_tokens, d_dim)


@pallas.jax_op("tt_moe::roe_unsort_bwd")
def _roe_unsort_bwd(
    grad_partial_GD: jax.Array,
    routed_output_RD: jax.Array,
    scores_flat_M: jax.Array,
    token_ids_sorted_cap: jax.Array,
    window_slot_order_cap: jax.Array,
    start_count_2: jax.Array,
    gather_block_size: int,
    zero_pad_tail: bool,
) -> tuple[jax.Array, jax.Array]:
  cap, d_dim = routed_output_RD.shape
  m = scores_flat_M.shape[0]
  start = start_count_2[0]  # Always 0 for window-sliced tables.
  count = start_count_2[1]

  # ``grad_partial_GD`` is ``[G, D]`` or, with the 3D token layout,
  # ``[G, D // 128, 128]`` already.
  if grad_partial_GD.ndim == 3:
    grad_partial_3d = grad_partial_GD
  else:
    g_tokens = grad_partial_GD.shape[0]
    grad_partial_3d = grad_partial_GD.reshape(g_tokens, d_dim // 128, 128)
  itemsize = jnp.dtype(grad_partial_GD.dtype).itemsize
  if roe_gather_out_2d(cap, itemsize, zero_pad_tail):
    eff_block = min(
        gather_block_size,
        safe_gather_block_size(
            hidden_dim=d_dim,
            itemsize=itemsize,
            requested_block_size=gather_block_size,
            out_2d=True,
        ),
    )
    g_gathered_RD = ragged_gather_tc(
        grad_partial_3d,
        token_ids_sorted_cap,
        start=start,
        num_tokens=count,
        max_out_tokens=cap,
        block_size=eff_block,
        out_2d=True,
    )
  else:
    g_gathered_3d = ragged_gather_tc(
        grad_partial_3d,
        token_ids_sorted_cap,
        start=start,
        num_tokens=count,
        max_out_tokens=cap,
        block_size=gather_block_size,
    )
    g_gathered_RD = g_gathered_3d.reshape(cap, d_dim)

  iota_cap = jnp.arange(cap, dtype=jnp.int32)
  valid_cap = iota_cap < count
  w_flat = scores_flat_M.astype(jnp.float32)
  if m > 0:
    w_rows_cap = jnp.where(valid_cap, w_flat[window_slot_order_cap], 0.0)
  else:
    w_rows_cap = jnp.zeros((cap,), dtype=jnp.float32)

  grad_routed_RD, dw_rows_cap = _ragged_scale_and_dscore_tc(
      g_gathered_RD,
      routed_output_RD,
      w_rows_cap,
      count,
      zero_pad_tail,
  )

  if m > 0:
    dw_valid = jnp.where(valid_cap, dw_rows_cap, 0.0)
    scatter_idx = jnp.where(valid_cap, window_slot_order_cap, m + iota_cap)
    grad_scores_padded = (
        jnp.zeros((m + cap,), dtype=jnp.float32)
        .at[scatter_idx]
        .set(dw_valid, unique_indices=True)
    )
    grad_scores_flat_M = grad_scores_padded[:m].astype(scores_flat_M.dtype)
  else:
    grad_scores_flat_M = jnp.zeros_like(scores_flat_M)

  return grad_routed_RD, grad_scores_flat_M


def _roe_unsort_setup_context(ctx, inputs, output):
  del output
  (
      routed_output_RD,
      scores_flat_M,
      token_ids_sorted_cap,
      window_slot_order_cap,
      start_count_2,
      _src_rows,
      _tokens,
      _blocks,
      _num_out_tokens,
      _top_k,
      gather_block_size,
      _reduce_block_size,
      zero_pad_tail,
      _out_3d,
  ) = inputs
  ctx.save_for_backward(
      routed_output_RD,
      scores_flat_M,
      token_ids_sorted_cap,
      window_slot_order_cap,
      start_count_2,
  )
  ctx.gather_block_size = gather_block_size
  ctx.zero_pad_tail = zero_pad_tail


def _roe_unsort_backward(ctx, grad_partial_GD):
  (
      routed_output_RD,
      scores_flat_M,
      token_ids_sorted_cap,
      window_slot_order_cap,
      start_count_2,
  ) = ctx.saved_tensors
  grad_routed_RD, grad_scores_flat_M = _roe_unsort_bwd(
      grad_partial_GD.contiguous(),
      routed_output_RD,
      scores_flat_M,
      token_ids_sorted_cap,
      window_slot_order_cap,
      start_count_2,
      ctx.gather_block_size,
      ctx.zero_pad_tail,
  )
  return (grad_routed_RD, grad_scores_flat_M) + (None,) * 12


_roe_unsort_fwd.register_autograd(
    _roe_unsort_backward, setup_context=_roe_unsort_setup_context
)


@pallas.jax_op("tt_moe::roe_row_scale_fwd")
def _roe_row_scale_fwd(
    scores_flat_M: jax.Array,
    window_slot_order_cap: jax.Array,
    start_count_2: jax.Array,
) -> jax.Array:
  cap = window_slot_order_cap.shape[0]
  m = scores_flat_M.shape[0]
  if cap == 0 or m == 0:
    return jnp.zeros((cap,), dtype=jnp.float32)
  count = start_count_2[1]
  iota_cap = jnp.arange(cap, dtype=jnp.int32)
  valid_cap = iota_cap < count
  slot_R = jnp.clip(window_slot_order_cap, 0, m - 1)
  return jnp.where(valid_cap, scores_flat_M.astype(jnp.float32)[slot_R], 0.0)


@pallas.jax_op("tt_moe::roe_row_scale_bwd")
def _roe_row_scale_bwd(
    grad_row_scale_R: jax.Array,
    window_slot_order_cap: jax.Array,
    start_count_2: jax.Array,
    num_slots: int,
) -> jax.Array:
  cap = window_slot_order_cap.shape[0]
  if cap == 0 or num_slots == 0:
    return jnp.zeros((num_slots,), dtype=jnp.float32)
  count = start_count_2[1]
  iota_cap = jnp.arange(cap, dtype=jnp.int32)
  valid_cap = iota_cap < count
  dw_valid = jnp.where(valid_cap, grad_row_scale_R.astype(jnp.float32), 0.0)
  slot_R = jnp.clip(window_slot_order_cap, 0, num_slots - 1)
  scatter_idx = jnp.where(valid_cap, slot_R, num_slots + iota_cap)
  grad_padded = (
      jnp.zeros((num_slots + cap,), dtype=jnp.float32)
      .at[scatter_idx]
      .set(dw_valid, unique_indices=True)
  )
  return grad_padded[:num_slots]


def _roe_row_scale_setup_context(ctx, inputs, output):
  del output
  scores_flat_M, window_slot_order_cap, start_count_2 = inputs
  ctx.save_for_backward(window_slot_order_cap, start_count_2)
  ctx.num_slots = scores_flat_M.shape[0]
  ctx.scores_dtype = scores_flat_M.dtype


def _roe_row_scale_backward(ctx, grad_row_scale_R):
  window_slot_order_cap, start_count_2 = ctx.saved_tensors
  grad_scores = _roe_row_scale_bwd(
      grad_row_scale_R.contiguous(),
      window_slot_order_cap,
      start_count_2,
      ctx.num_slots,
  )
  if grad_scores.dtype != ctx.scores_dtype:
    grad_scores = grad_scores.to(ctx.scores_dtype)
  return grad_scores, None, None


_roe_row_scale_fwd.register_autograd(
    _roe_row_scale_backward, setup_context=_roe_row_scale_setup_context
)


@pallas.jax_op("tt_moe::roe_row_scale_from_window_fwd")
def _roe_row_scale_from_window_fwd(
    scores_flat_M: jax.Array,
    window_scores_cap: jax.Array,
    window_slot_order_cap: jax.Array,
    start_count_2: jax.Array,
) -> jax.Array:
  # `scores_flat_M` is an input only so autograd routes its gradient here;
  # the routing sort already permuted its values into `window_scores_cap`.
  del scores_flat_M, window_slot_order_cap, start_count_2
  return window_scores_cap.astype(jnp.float32)


def _roe_row_scale_from_window_setup_context(ctx, inputs, output):
  del output
  scores_flat_M, _, window_slot_order_cap, start_count_2 = inputs
  ctx.save_for_backward(window_slot_order_cap, start_count_2)
  ctx.num_slots = scores_flat_M.shape[0]
  ctx.scores_dtype = scores_flat_M.dtype


def _roe_row_scale_from_window_backward(ctx, grad_row_scale_R):
  grad_scores, _, _ = _roe_row_scale_backward(ctx, grad_row_scale_R)
  return grad_scores, None, None, None


_roe_row_scale_from_window_fwd.register_autograd(
    _roe_row_scale_from_window_backward,
    setup_context=_roe_row_scale_from_window_setup_context,
)


# --- Public PyTorch Entrypoints ---


def roe_compute_routing(
    ids_flat_M: torch.Tensor,
    ep_rank_1: torch.Tensor,
    *,
    num_experts: int,
    ep_size: int,
    top_k: int,
    num_out_tokens: int,
    cap: int,
    reduce_block_size: int,
    scores_flat_M: torch.Tensor | None = None,
    rank_pad_rows: int = 0,
    counting_sort: bool = False,
) -> tuple[torch.Tensor, ...]:
  """Computes Ring-of-Experts Pallas TC routing metadata on TPU.

  Returns ``int32`` tensors for this rank's ``[cap]`` window (plus one FP32
  tensor with ``scores_flat_M``, see below):
    - ``local_group_sizes_e``: ``[E_local]`` routed slots per local expert.
    - ``token_ids_sorted_cap``: ``[cap]`` global token ids in sorted slot order.
    - ``window_slot_order_cap``: ``[cap]`` flat slot indices in ``[0, M)``.
    - ``start_count_2``: ``[2]`` window ``[0, count]`` (``start`` is always 0).
    - ``src_rows``: ``[slots_len]`` compacted source row indices for reduce.
    - ``tokens``: ``[slots_len]`` compacted output token indices for reduce.
    - ``blocks``: ``[1 + 4 * max_blocks]`` VMEM block table for reduce.

  With ``scores_flat_M`` (``[M]``, no gradient), an eighth FP32 tensor holds
  the window's scores for ``roe_row_scales_from_window``.

  With ``rank_pad_rows > 0`` the token indices address an all-gathered buffer
  with that many non-token rows after each rank's tokens, and
  ``num_out_tokens`` is its row count (see ``_roe_window_routing_metadata``).

  ``counting_sort=True`` builds the same tables with a local-expert counting
  sort instead of sorting all ``M`` slots (see
  ``_roe_window_routing_metadata_counting``).
  """
  if ids_flat_M.dtype != torch.int32:
    ids_flat_M = ids_flat_M.to(torch.int32)
  if ep_rank_1.dtype != torch.int32:
    ep_rank_1 = ep_rank_1.to(torch.int32)
  if scores_flat_M is not None:
    return _roe_routing_metadata_scores_tpu(
        ids_flat_M.contiguous(),
        ep_rank_1.contiguous(),
        scores_flat_M.detach().contiguous(),
        num_experts,
        ep_size,
        top_k,
        num_out_tokens,
        cap,
        reduce_block_size,
        rank_pad_rows,
        counting_sort,
    )
  return _roe_routing_metadata_tpu(
      ids_flat_M.contiguous(),
      ep_rank_1.contiguous(),
      num_experts,
      ep_size,
      top_k,
      num_out_tokens,
      cap,
      reduce_block_size,
      rank_pad_rows,
      counting_sort,
  )


def roe_compute_routing_with_overflow(
    ids_flat_M: torch.Tensor,
    ep_rank_1: torch.Tensor,
    *,
    num_experts: int,
    ep_size: int,
    top_k: int,
    num_out_tokens: int,
    cap: int,
    reduce_block_size: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
  """``roe_compute_routing`` plus the overflow tail's tables, on TPU.

  The first seven outputs equal ``roe_compute_routing``'s (window-relative
  chunk 0). The last three are ``slot_order_M`` (int32 ``[M]``),
  ``unclamped_group_sizes_e`` (int32 ``[e]``), and
  ``overflow_start_count_2`` (int32 ``[2]``: the absolute window start in
  ``slot_order_M`` and the unclamped local route count); see
  ``_roe_window_routing_metadata``. One expert sort serves both.
  """
  if ids_flat_M.dtype != torch.int32:
    ids_flat_M = ids_flat_M.to(torch.int32)
  if ep_rank_1.dtype != torch.int32:
    ep_rank_1 = ep_rank_1.to(torch.int32)
  return _roe_routing_metadata_with_overflow_tpu(
      ids_flat_M.contiguous(),
      ep_rank_1.contiguous(),
      num_experts,
      ep_size,
      top_k,
      num_out_tokens,
      cap,
      reduce_block_size,
  )


class _RoESortGather(torch.autograd.Function):
  """Gathers ``x_all_GD`` into ``[cap, D]`` with TC gather-reduce backward.

  ``x_all_GD`` is ``[G, D]`` or ``[G, D // 128, 128]`` (the 3D token layout);
  its gradient has the same shape.
  """

  @staticmethod
  def forward(
      ctx,
      x_all_GD: torch.Tensor,
      token_ids_sorted_cap: torch.Tensor,
      start_count_2: torch.Tensor,
      src_rows: torch.Tensor,
      tokens: torch.Tensor,
      blocks: torch.Tensor,
      cap: int,
      top_k: int,
      gather_block_size: int,
      reduce_block_size: int,
      zero_pad_tail: bool,
  ) -> torch.Tensor:
    ctx.save_for_backward(start_count_2, src_rows, tokens, blocks)
    ctx.num_indices = token_ids_sorted_cap.shape[0]
    ctx.num_out_tokens = x_all_GD.shape[0]
    ctx.top_k = top_k
    ctx.reduce_block_size = reduce_block_size
    ctx.out_3d = x_all_GD.dim() == 3
    return _roe_gather_fwd(
        x_all_GD.contiguous(),
        token_ids_sorted_cap,
        start_count_2,
        cap,
        gather_block_size,
        zero_pad_tail,
    )

  @staticmethod
  def backward(ctx, grad_routed_RD: torch.Tensor):
    start_count_2, src_rows, tokens, blocks = ctx.saved_tensors
    grad_x_all_GD = _roe_gather_bwd(
        grad_routed_RD.contiguous(),
        start_count_2,
        src_rows,
        tokens,
        blocks,
        ctx.num_indices,
        ctx.num_out_tokens,
        ctx.top_k,
        ctx.reduce_block_size,
        ctx.out_3d,
    )
    return (grad_x_all_GD,) + (None,) * 10


def roe_sort_gather(
    x_all_GD: torch.Tensor,
    token_ids_sorted_cap: torch.Tensor,
    start_count_2: torch.Tensor,
    src_rows: torch.Tensor,
    tokens: torch.Tensor,
    blocks: torch.Tensor,
    *,
    cap: int,
    top_k: int,
    gather_block_size: int = 1024,
    reduce_block_size: int = 896,
    zero_pad_tail: bool = False,
) -> torch.Tensor:
  """Gathers ``x_all_GD`` into ``[cap, D]`` for this rank's local experts.

  ``x_all_GD`` may be ``[G, D]`` or already ``[G, D // 128, 128]``.
  """
  return _RoESortGather.apply(
      x_all_GD,
      token_ids_sorted_cap,
      start_count_2,
      src_rows,
      tokens,
      blocks,
      cap,
      top_k,
      gather_block_size,
      reduce_block_size,
      zero_pad_tail,
  )


def roe_unsort_combine(
    routed_output_RD: torch.Tensor,
    scores_flat_M: torch.Tensor,
    token_ids_sorted_cap: torch.Tensor,
    window_slot_order_cap: torch.Tensor,
    start_count_2: torch.Tensor,
    src_rows: torch.Tensor,
    tokens: torch.Tensor,
    blocks: torch.Tensor,
    *,
    num_out_tokens: int,
    top_k: int,
    gather_block_size: int = 1024,
    reduce_block_size: int = 896,
    zero_pad_tail: bool = False,
    out_3d: bool = False,
) -> torch.Tensor:
  """Weighted FP32 gather-reduce of ``routed_output_RD`` back to ``[G, D]``.

  With ``out_3d`` the result stays in the ``[G, D // 128, 128]`` layout.
  """
  return _roe_unsort_fwd(
      routed_output_RD.contiguous(),
      scores_flat_M.contiguous(),
      token_ids_sorted_cap,
      window_slot_order_cap,
      start_count_2,
      src_rows,
      tokens,
      blocks,
      num_out_tokens,
      top_k,
      gather_block_size,
      reduce_block_size,
      zero_pad_tail,
      out_3d,
  )


class _RoEUnsortReduce(torch.autograd.Function):
  """Unweighted gather-reduce of ``routed_output_RD`` back to ``[G, D]``.

  The transpose of ``roe_sort_gather``: forward is the TC ragged gather-reduce
  and backward is the TC ragged gather, so no routing-weight gradient is
  computed here (weights are applied on the expert activation instead).
  """

  @staticmethod
  def forward(
      ctx,
      routed_output_RD: torch.Tensor,
      token_ids_sorted_cap: torch.Tensor,
      start_count_2: torch.Tensor,
      src_rows: torch.Tensor,
      tokens: torch.Tensor,
      blocks: torch.Tensor,
      num_out_tokens: int,
      top_k: int,
      gather_block_size: int,
      reduce_block_size: int,
      out_3d: bool,
  ) -> torch.Tensor:
    ctx.save_for_backward(token_ids_sorted_cap, start_count_2)
    ctx.cap = routed_output_RD.shape[0]
    ctx.gather_block_size = gather_block_size
    # When out_3d=True, returns (G, D / 128, 128), the kernel layout, so the EP
    # reduce-scatter runs on it without a relayout copy of the gathered buffer.
    return _roe_gather_bwd(
        routed_output_RD.contiguous(),
        start_count_2,
        src_rows,
        tokens,
        blocks,
        token_ids_sorted_cap.shape[0],
        num_out_tokens,
        top_k,
        reduce_block_size,
        out_3d,
    )

  @staticmethod
  def backward(ctx, grad_partial_GD: torch.Tensor):
    token_ids_sorted_cap, start_count_2 = ctx.saved_tensors
    grad_routed_RD = _roe_gather_fwd(
        grad_partial_GD.contiguous(),
        token_ids_sorted_cap,
        start_count_2,
        ctx.cap,
        ctx.gather_block_size,
        False,
    )
    return (grad_routed_RD,) + (None,) * 10


def roe_unsort_reduce(
    routed_output_RD: torch.Tensor,
    token_ids_sorted_cap: torch.Tensor,
    start_count_2: torch.Tensor,
    src_rows: torch.Tensor,
    tokens: torch.Tensor,
    blocks: torch.Tensor,
    *,
    num_out_tokens: int,
    top_k: int,
    gather_block_size: int = 1024,
    reduce_block_size: int = 896,
    out_3d: bool = False,
) -> torch.Tensor:
  """Unweighted FP32 gather-reduce of ``routed_output_RD`` back to ``[G, D]``.

  With ``out_3d`` the result stays in the ``[G, D // 128, 128]`` layout.
  """
  return _RoEUnsortReduce.apply(
      routed_output_RD,
      token_ids_sorted_cap,
      start_count_2,
      src_rows,
      tokens,
      blocks,
      num_out_tokens,
      top_k,
      gather_block_size,
      reduce_block_size,
      out_3d,
  )


def roe_gather_row_scales(
    scores_flat_M: torch.Tensor,
    window_slot_order_cap: torch.Tensor,
    start_count_2: torch.Tensor,
) -> torch.Tensor:
  """Gathers ``[cap]`` FP32 routing weights with collision-free backward scatter."""
  return _roe_row_scale_fwd(
      scores_flat_M.contiguous(),
      window_slot_order_cap.contiguous(),
      start_count_2.contiguous(),
  )


def roe_row_scales_from_window(
    scores_flat_M: torch.Tensor,
    window_scores_cap: torch.Tensor,
    window_slot_order_cap: torch.Tensor,
    start_count_2: torch.Tensor,
) -> torch.Tensor:
  """``roe_gather_row_scales`` given the window's scores from routing.

  Same values and backward; ``window_scores_cap`` is ``roe_compute_routing``'s
  eighth output, so the forward needs no index gather.
  """
  return _roe_row_scale_from_window_fwd(
      scores_flat_M.contiguous(),
      window_scores_cap.contiguous(),
      window_slot_order_cap.contiguous(),
      start_count_2.contiguous(),
  )


@pallas.jax_op("tt_moe::roe_repack_tokens_2d_to_3d")
def _roe_repack_tokens_2d_to_3d_fwd(x_TD: jax.Array) -> jax.Array:
  """Repacks `[T, D]` tokens into `[T, D // 128, 128]` with `{2,1,0}` layout.

  Running this Pallas repack on local `[T, D]` rows BEFORE the EP all-gather
  ensures the gather dim `0` is major (`{2,1,0:T(8,128)}`) instead of XLA
  bitcasting `reshape` to `{0,2,1}`, which otherwise forces SparseCore to
  allocate `EP * T * D` scratch and emit post-AG `{0,2,1} -> {2,1,0}` copies.
  """
  t_dim = x_TD.shape[0]
  return _repack_2d_to_3d_valid_tc(x_TD, jnp.asarray(t_dim, dtype=jnp.int32))


def _roe_repack_tokens_2d_to_3d_setup(ctx, inputs, output):
  del output
  ctx.orig_shape = inputs[0].shape


def _roe_repack_tokens_2d_to_3d_bwd(ctx, grad_out):
  return (grad_out.reshape(ctx.orig_shape),)


_roe_repack_tokens_2d_to_3d_fwd.register_autograd(
    _roe_repack_tokens_2d_to_3d_bwd,
    setup_context=_roe_repack_tokens_2d_to_3d_setup,
)


def roe_repack_tokens_2d_to_3d(x_TD: torch.Tensor) -> torch.Tensor:
  """Repacks `[T, D]` tokens to `{2,1,0}` 3D `[T, D // 128, 128]` before EP AG."""
  return _roe_repack_tokens_2d_to_3d_fwd(x_TD.contiguous())


__all__ = [
    "SCALE_DSCORE_BLOCK_ROWS",
    "roe_3d_tokens_unpadded",
    "roe_compute_routing",
    "roe_gather_out_2d",
    "roe_gather_row_scales",
    "roe_repack_tokens_2d_to_3d",
    "roe_row_scales_from_window",
    "roe_sort_gather",
    "roe_unsort_combine",
    "roe_unsort_reduce",
    "safe_gather_block_size",
    "safe_reduce_block_size",
]
