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

"""Ring-of-Experts expert grouped matmuls on the 3D token layout.

The Ring-of-Experts (RoE) gather and gather-reduce kernels move whole tokens
with one DMA each, so tokens live in a ``(rows, D / 128, 128)`` layout (one
contiguous slab per token), while grouped matmuls want ``(rows, D)`` with
tokens on sublanes. The kernels here work on the 3D layout directly, so the
expert block never materializes an expert-sorted ``(rows, D)`` buffer:

Forward
  - ``w13_gather_swiglu``: the paired W1/W3 grouped matmul fetches its own
    input rows by routing index from the all-gathered 3D tokens, relayouts
    them in VMEM, and applies SwiGLU and the per-row routing weight in its
    epilogue over the routed rows only.
  - ``w2_gmm_out3d``: the W2 grouped matmul writes its output in the 3D
    layout, which the combine gather-reduce reads as is (no 2D -> 3D repack).

Backward (the combine's backward is a gather of the output gradient, and the
sort-gather's backward is a gather-reduce)
  - ``w2_dgrad_swiglu_bwd``: W2 dInput on gradient rows fetched by routing
    index, with the SwiGLU x row-weight backward in its epilogue (dgate, dup,
    the row-weight gradient, and the recomputed hidden for dW2).
  - ``w2_tgmm_gather``: dW2 on gradient rows fetched by routing index.
  - ``dinput_out3d``: the W1 + W3 dInput, written in the 3D layout for the
    gather-reduce (no repack).
  - ``w13_tgmm_gather``: the paired dW1/dW3 on token rows fetched by routing
    index, one K slab at a time.

In-VMEM relayout: a bf16 ``(T, D / 128, 128)`` tile viewed as uint32 holds
rows 2i and 2i + 1 of one token in each 32-bit word. A sublane-strided load
with a stride of two tokens (``D / 128`` rows of words) picks the same word
from every other token, so two loads (even and odd tokens) plus three
mask/shift/or ops per output column give two ``(T, 128)`` bf16 columns with
tokens on sublanes. Stores apply the inverse. This needs bf16 and
``D / 128 % 8 == 0``.

Numerics match the 2D path (expert-sorted buffers, MegaBlox grouped matmuls,
XLA's fused SwiGLU) bit for bit: the same full-K dots, M tiles, masks and
accumulation order, and the SwiGLU of ``swiglu_numerics`` (one FP32 rounding,
as XLA's fusion, and XLA's row-reduction order for the routing-weight
gradient). ``per_op_rounding`` instead matches the ops run eagerly.
"""

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu.megablox import ops as gmm_ops
import jax.numpy as jnp
from torchtitan.experiments.tpu.kernels import pallas_vmem
from torchtitan.experiments.tpu.kernels import swiglu_numerics as sn

LANES = 128
_LO_MASK = 0xFFFF
_HI_MASK = 0xFFFF0000
# Tokens relayouted per static step: 128 tokens x 2 columns = 2 output vregs
# per (64, 128) uint32 load.
_RELAYOUT_TOKENS = 128
_N_CHUNK = 512
_IDX_ALIGN = 128
_ISSUE_UNROLL = 16
# Rows per step of the SwiGLU-backward epilogue (bounds its FP32 temporaries).
_EPI_ROWS = 128

_make_group_metadata = gmm_ops.backend.make_group_metadata
_get_store_mask = gmm_ops.backend._get_store_mask  # pylint: disable=protected-access
_get_group_size = gmm_ops.backend._get_group_size  # pylint: disable=protected-access


def _metadata(
    group_sizes: jax.Array,
    *,
    m: int,
    tile_m: int,
    visit_empty_groups: bool = False,
):
  return _make_group_metadata(
      group_sizes=group_sizes,
      m=m,
      tm=tile_m,
      start_group=jnp.array(0, dtype=jnp.int32),
      num_nonzero_groups=group_sizes.shape[0],
      visit_empty_groups=visit_empty_groups,
  )


def _vmem_limit(interpret: bool, vmem_limit_bytes: int | None) -> int | None:
  if interpret:
    return None
  return vmem_limit_bytes or pallas_vmem.vmem_limit_bytes()


def _interp(interpret: bool):
  return pltpu.InterpretParams() if interpret else False


def _check_3d(d_dim: int, dtype) -> None:
  if dtype != jnp.bfloat16:
    raise ValueError(f"RoE 3D-layout GMMs support bfloat16, got {dtype}")
  if d_dim % LANES or (d_dim // LANES) % 8:
    raise ValueError(f"RoE 3D-layout GMMs need D / 128 % 8 == 0, got D={d_dim}")


def _check_rows(cap: int, tile_m: int) -> None:
  if tile_m % _RELAYOUT_TOKENS or cap % tile_m:
    raise ValueError(
        f"cap={cap} must be a multiple of tile_m={tile_m}, itself a multiple"
        f" of {_RELAYOUT_TOKENS}"
    )


def _group_rows(gm, grid_id, tile_m: int, r0: int, shape) -> jax.Array:
  """Which rows ``r0 .. r0 + shape[0]`` of this step's tile are in its group."""
  group_offsets, group_ids, m_tile_ids = gm
  group_id = group_ids[grid_id]
  row0 = m_tile_ids[grid_id] * tile_m + r0
  rows = lax.broadcasted_iota(jnp.int32, shape, 0) + row0
  return (rows >= group_offsets[group_id]) & (rows < group_offsets[group_id + 1])


def _full_tile(gm, grid_id, tile_m: int):
  group_offsets, group_ids, m_tile_ids = gm
  group_id = group_ids[grid_id]
  row0 = m_tile_ids[grid_id] * tile_m
  return jnp.logical_and(
      group_offsets[group_id] <= row0,
      row0 + tile_m <= group_offsets[group_id + 1],
  )


def _tile_visit(gm, grid_id, num_steps):
  """``(tile, first visit of the tile, last tile of the grid)`` of this step."""
  m_tile_ids = gm[2]
  tile = m_tile_ids[grid_id]
  prev_tile = m_tile_ids[jnp.maximum(grid_id - 1, 0)]
  first_visit = jnp.logical_or(grid_id == 0, tile != prev_tile)
  return tile, first_visit, m_tile_ids[num_steps - 1]


# --- In-VMEM relayout between (T, D / 128, 128) and (T, D) -----------------


def _u32_rows(ref, interpret: bool):
  """Views a bf16 ``[n, d0, 128]`` ref as uint32 ``[n * d0 // 2, 128]``.

  Interpret mode cannot bitcast refs; it returns ``(ref, None)`` and the
  column helpers fall back to plain 3D slicing.
  """
  if interpret:
    return ref, None
  d0 = ref.shape[-2]
  return ref.bitcast(jnp.uint32).reshape(-1, LANES), d0 // 2


def _swap_halves(w0, w1):
  lo = (w0 & jnp.uint32(_LO_MASK)) | (w1 << 16)
  hi = (w0 >> 16) | (w1 & jnp.uint32(_HI_MASK))
  return lo, hi


def _load_col_pair(x_u32, rows_per_tok, t0: int, c: int, sub: int):
  """Columns ``c``, ``c + 1`` (bf16 ``[sub, 128]``) of tokens ``t0 .. t0 + sub``."""
  if rows_per_tok is None:
    v = x_u32[pl.ds(t0, sub), pl.ds(c, 2), :]
    return v[:, 0, :], v[:, 1, :]
  stride = 2 * rows_per_tok
  w0 = x_u32[pl.ds(t0 * rows_per_tok + c // 2, sub // 2, stride=stride), :]
  w1 = x_u32[
      pl.ds((t0 + 1) * rows_per_tok + c // 2, sub // 2, stride=stride), :
  ]
  lo, hi = _swap_halves(w0, w1)
  return pltpu.bitcast(lo, jnp.bfloat16), pltpu.bitcast(hi, jnp.bfloat16)


def _store_col_pair(x_u32, rows_per_tok, t0: int, c: int, sub: int, lo, hi):
  """Inverse of ``_load_col_pair``."""
  if rows_per_tok is None:
    x_u32[pl.ds(t0, sub), pl.ds(c, 2), :] = jnp.stack([lo, hi], axis=1)
    return
  stride = 2 * rows_per_tok
  w0, w1 = _swap_halves(
      pltpu.bitcast(lo, jnp.uint32), pltpu.bitcast(hi, jnp.uint32)
  )
  x_u32[pl.ds(t0 * rows_per_tok + c // 2, sub // 2, stride=stride), :] = w0
  x_u32[pl.ds((t0 + 1) * rows_per_tok + c // 2, sub // 2, stride=stride), :] = (
      w1
  )


def _relayout_to_2d(slot_ref, out2d, interpret: bool):
  """Copies 3D token rows ``[T, d0, 128]`` to ``out2d`` ``[T, d0 * 128]``."""
  n_rows, d0, _ = slot_ref.shape
  x_u32, rows_per_tok = _u32_rows(slot_ref, interpret)
  for t0 in range(0, n_rows, _RELAYOUT_TOKENS):
    for c in range(0, d0, 2):
      lo, hi = _load_col_pair(x_u32, rows_per_tok, t0, c, _RELAYOUT_TOKENS)
      out2d[pl.ds(t0, _RELAYOUT_TOKENS), pl.ds(c * LANES, LANES)] = lo
      out2d[pl.ds(t0, _RELAYOUT_TOKENS), pl.ds((c + 1) * LANES, LANES)] = hi


# --- Fetching a row tile's tokens by routing index -------------------------


def _index_window(token_ids_sorted_M: jax.Array, tile_m: int):
  """Pads the routing indices so each tile's SMEM index window is in bounds."""
  idx_window = pl.cdiv(tile_m, _IDX_ALIGN) * _IDX_ALIGN + _IDX_ALIGN
  num_indices = token_ids_sorted_M.shape[0]
  idx_pad = max((-num_indices) % _IDX_ALIGN, idx_window - num_indices, 0)
  indices = token_ids_sorted_M.astype(jnp.int32)
  if idx_pad:
    indices = jnp.pad(indices, (0, idx_pad))
  return indices, idx_window


def _gather_scratch(tile_m: int, rows: int, idx_window: int):
  """Two token slots, the SMEM index window and the DMA semaphores."""
  return [
      pltpu.VMEM((tile_m, rows, LANES), jnp.bfloat16),
      pltpu.VMEM((tile_m, rows, LANES), jnp.bfloat16),
      pltpu.SMEM((idx_window,), jnp.int32),
      pltpu.SemaphoreType.DMA(()),
      pltpu.SemaphoreType.DMA((2,)),
  ]


class _RowGather:
  """Double-buffered fetch of a row tile's tokens, by routing index, to VMEM.

  Row ``r`` of tile ``t`` is token ``indices[start + t * tile_m + r]`` of
  ``src_hbm`` (``[G, rows, 128]``): one DMA per row, of the whole token, or of
  ``col_rows`` of its rows from ``col0`` (a K slab). The tile's indices are
  first copied to SMEM in a 128-aligned window. Fetch ``seq`` lands in slot
  ``seq % 2``, so consecutive fetches alternate slots. Rows past this rank's
  routed rows read some valid token and are masked by the caller.
  """

  def __init__(self, idx_hbm, src_hbm, scratch, *, start, tile_m, col_rows=None):
    self.slots = scratch[:2]
    self.idx_smem, self.sem_idx, self.sems = scratch[2:]
    self.idx_hbm = idx_hbm
    self.src_hbm = src_hbm
    self.start = start
    self.tile_m = tile_m
    self.col_rows = col_rows
    self.g_tokens = src_hbm.shape[0]
    self.idx_window = self.idx_smem.shape[0]
    self.max_win_start = idx_hbm.shape[0] - self.idx_window

  def _on_slot(self, seq, fn):
    @pl.when(seq % 2 == 0)
    def _():
      fn(self.slots[0], self.sems.at[0])

    @pl.when(seq % 2 == 1)
    def _():
      fn(self.slots[1], self.sems.at[1])

  def fetch(self, seq, tile, col0=None):
    """Starts tile ``tile``'s row DMAs into slot ``seq % 2``."""

    def _start(slot_ref, sem):
      row0 = self.start + tile * self.tile_m
      win_start = jnp.minimum(
          (row0 // _IDX_ALIGN) * _IDX_ALIGN, self.max_win_start
      )
      off = row0 - win_start
      cp = pltpu.make_async_copy(
          self.idx_hbm.at[
              pl.ds(pl.multiple_of(win_start, _IDX_ALIGN), self.idx_window)
          ],
          self.idx_smem,
          self.sem_idx,
      )
      cp.start()
      cp.wait()

      @pl.loop(0, self.tile_m // _ISSUE_UNROLL)
      def _(i):
        base = i * _ISSUE_UNROLL
        toks = [
            jnp.clip(self.idx_smem[off + base + u], 0, self.g_tokens - 1)
            for u in range(_ISSUE_UNROLL)
        ]
        for u in range(_ISSUE_UNROLL):
          if self.col_rows is None:
            src = self.src_hbm.at[pl.ds(toks[u], 1), :, :]
          else:
            src = self.src_hbm.at[pl.ds(toks[u], 1), pl.ds(col0, self.col_rows), :]
          pltpu.make_async_copy(
              src, slot_ref.at[pl.ds(base + u, 1), :, :], sem
          ).start()

    self._on_slot(seq, _start)

  def wait(self, seq, fn):
    """Waits for fetch ``seq``, then runs ``fn`` on its slot."""

    def _wait(slot_ref, sem):
      pltpu.make_async_copy(slot_ref, slot_ref, sem).wait()
      fn(slot_ref)

    self._on_slot(seq, _wait)


def _gather_tile_once(rg, gm, grid_id, num_steps, on_rows):
  """The GMM-style traversal: fetch each tile once, prefetching the next.

  Tiles are visited in order (a tile shared by two groups twice in a row), so
  tile ``t + 1`` is the next fetch. ``on_rows(slot_ref)`` runs on the first
  visit of each tile, once its rows have landed.
  """
  tile, first_visit, last_tile = _tile_visit(gm, grid_id, num_steps)

  @pl.when(grid_id == 0)
  def _():
    rg.fetch(tile, tile)

  @pl.when(first_visit)
  def _():
    @pl.when(tile < last_tile)
    def _():
      rg.fetch(tile + 1, tile + 1)

    rg.wait(tile, on_rows)

  return first_visit


# --- W1/W3: row gather + paired GMM + SwiGLU x row weight epilogue ---------


def w13_gather_swiglu(
    x_tok3d: jax.Array,
    token_ids_sorted_M: jax.Array,
    start_count_2: jax.Array,
    group_sizes: jax.Array,
    w1: jax.Array,
    w3: jax.Array,
    row_scale: jax.Array,
    *,
    cap: int,
    tile_m: int = 512,
    per_op_rounding: bool = False,
    emit_hidden: bool = True,
    emit_gate_up: bool = False,
    interpret: bool = False,
    vmem_limit_bytes: int | None = None,
):
  """``hidden[r] = bf16(silu(x[t_r] @ w1[e_r]) * (x[t_r] @ w3[e_r])) * scale[r]``.

  Args:
    x_tok3d: ``[G, D / 128, 128]`` bf16 all-gathered tokens (3D layout).
    token_ids_sorted_M: ``[M]`` int32 token id of every expert-sorted slot.
    start_count_2: ``[2]`` int32 ``(start, count)``: this rank's slots are
      ``token_ids_sorted_M[start : start + count]``, sorted by local expert.
    group_sizes: ``[E]`` int32 rows per local expert; sums to ``count``.
    w1, w3: ``[E, D, F]`` bf16 weights.
    row_scale: ``[cap]`` FP32 routing weight per sorted row.
    cap: static row count of the outputs.
    tile_m: row tile. Must divide ``cap``.
    per_op_rounding: SwiGLU rounding (``swiglu_numerics``).
    emit_hidden: return ``hidden``.
    emit_gate_up: also return the bf16 ``gate`` and ``up`` rows.

  Returns:
    ``hidden`` ``[cap, F]`` bf16 and/or ``gate``, ``up`` (in that order).
    Rows ``>= count`` of visited tiles are zero; later rows are unwritten.
  """
  _, d0, lanes = x_tok3d.shape
  d_dim = d0 * lanes
  groups, k_dim, n_dim = w1.shape
  _check_3d(d_dim, x_tok3d.dtype)
  if w3.shape != w1.shape or k_dim != d_dim or lanes != LANES:
    raise ValueError(f"Bad shapes {x_tok3d.shape} {w1.shape} {w3.shape}")
  _check_rows(cap, tile_m)
  if group_sizes.shape != (groups,):
    raise ValueError("group_sizes must have one entry per expert")
  if not (emit_hidden or emit_gate_up):
    raise ValueError("w13_gather_swiglu must emit hidden, gate/up, or both")

  group_metadata, num_active_tiles = _metadata(group_sizes, m=cap, tile_m=tile_m)
  group_offset = jnp.array([0], dtype=jnp.int32)
  scalars = start_count_2.astype(jnp.int32).reshape(2)
  indices, idx_window = _index_window(token_ids_sorted_M, tile_m)
  w_col = row_scale.astype(jnp.float32).reshape(cap, 1)
  n_out = int(emit_hidden) + 2 * int(emit_gate_up)

  def kernel(gm, go, sc, idx_hbm, x_hbm, w1_ref, w3_ref, ws_ref, *refs):
    del go
    outs = refs[:n_out]
    lhs2d, acc1, acc3 = refs[n_out : n_out + 3]
    rg = _RowGather(idx_hbm, x_hbm, refs[n_out + 3 :], start=sc[0], tile_m=tile_m)
    grid_id = pl.program_id(1)

    # One full-K dot per tile, as the 2D path's paired kernel: summing K in
    # chunks would round differently.
    def _dots():
      lhs = lhs2d[...]
      acc1[...] = lax.dot(lhs, w1_ref[...], preferred_element_type=jnp.float32)
      acc3[...] = lax.dot(lhs, w3_ref[...], preferred_element_type=jnp.float32)

    def _on_rows(slot_ref):
      _relayout_to_2d(slot_ref, lhs2d, interpret)
      _dots()

    first_visit = _gather_tile_once(
        rg, gm, grid_id, pl.num_programs(1), _on_rows
    )
    pl.when(jnp.logical_not(first_visit))(_dots)

    mask = _get_store_mask(
        grid_id=grid_id, group_metadata=gm, tm=tile_m, tn=n_dim
    )

    def _store(ref, val):
      prev = jnp.where(first_visit, jnp.zeros_like(val), ref[...])
      ref[...] = jnp.where(mask[...], val, prev)

    vals = []
    if emit_hidden:
      # The 2D path stores gate and up as bf16 before the SwiGLU.
      vals.append(
          sn.swiglu_scaled(
              sn.round_bf16(acc1[...]),
              sn.round_bf16(acc3[...]),
              ws_ref[...],
              per_op_rounding=per_op_rounding,
          )
      )
    if emit_gate_up:
      vals += [acc1[...].astype(jnp.bfloat16), acc3[...].astype(jnp.bfloat16)]
    for ref, val in zip(outs, vals):
      _store(ref, val)

  def w_indices(n_i, grid_id, k_i, gm, go, sc):
    del n_i, k_i, go, sc
    return gm[1][grid_id], 0, 0

  def row_indices(n_i, grid_id, k_i, gm, go, sc):
    del n_i, k_i, go, sc
    return gm[2][grid_id], 0

  hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
  out_spec = pl.BlockSpec((tile_m, n_dim), row_indices)
  outs = pl.pallas_call(
      kernel,
      out_shape=[jax.ShapeDtypeStruct((cap, n_dim), jnp.bfloat16)] * n_out,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=3,
          in_specs=[
              hbm_spec,
              hbm_spec,
              pl.BlockSpec((None, k_dim, n_dim), w_indices),
              pl.BlockSpec((None, k_dim, n_dim), w_indices),
              pl.BlockSpec((tile_m, 1), row_indices),
          ],
          out_specs=[out_spec] * n_out,
          grid=(1, num_active_tiles, 1),
          scratch_shapes=[
              pltpu.VMEM((tile_m, d_dim), jnp.bfloat16),
              pltpu.VMEM((tile_m, n_dim), jnp.float32),
              pltpu.VMEM((tile_m, n_dim), jnp.float32),
              *_gather_scratch(tile_m, d0, idx_window),
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary", "arbitrary", "arbitrary"),
          vmem_limit_bytes=_vmem_limit(interpret, vmem_limit_bytes),
      ),
      interpret=_interp(interpret),
      name="roe_gmm_w13_gather_swiglu",
  )(group_metadata, group_offset, scalars, indices, x_tok3d, w1, w3, w_col)
  return outs[0] if n_out == 1 else tuple(outs)


# --- W2: GMM with a (rows, D / 128, 128) output ----------------------------


def _store_out3d_chunk(
    out_u32, rows_per_tok, part, c0: int, *, full, first_visit, gm, grid_id,
    tile_m: int,
):
  """Stores bf16 ``part`` ``[tile_m, w]`` as 3D columns ``c0 .. c0 + w / 128``.

  Full tiles store every row; a tile shared with another group stores only
  this group's rows and keeps the rows its earlier visit wrote (zeros on the
  first visit).
  """
  sub = min(_RELAYOUT_TOKENS, tile_m)
  n_cols = part.shape[1] // LANES

  def _cols(t0, cl):
    return (
        part[t0 : t0 + sub, cl * LANES : (cl + 1) * LANES],
        part[t0 : t0 + sub, (cl + 1) * LANES : (cl + 2) * LANES],
    )

  @pl.when(full)
  def _():
    for t0 in range(0, tile_m, sub):
      for cl in range(0, n_cols, 2):
        _store_col_pair(out_u32, rows_per_tok, t0, c0 + cl, sub, *_cols(t0, cl))

  @pl.when(jnp.logical_not(full))
  def _():
    for t0 in range(0, tile_m, sub):
      in_group = _group_rows(gm, grid_id, tile_m, t0, (sub, LANES))
      for cl in range(0, n_cols, 2):
        old = _load_col_pair(out_u32, rows_per_tok, t0, c0 + cl, sub)
        vals = []
        for new, prev in zip(_cols(t0, cl), old):
          base = jnp.where(first_visit, jnp.zeros_like(new), prev)
          vals.append(jnp.where(in_group, new, base))
        _store_col_pair(out_u32, rows_per_tok, t0, c0 + cl, sub, *vals)


def w2_gmm_out3d(
    hidden: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    *,
    tile_m: int = 512,
    interpret: bool = False,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
  """Grouped ``hidden @ w2[g]`` written as ``[m, D / 128, 128]`` bf16.

  Rows in no group (``>= sum(group_sizes)``) of visited tiles are zero; tiles
  past ``sum(group_sizes)`` are not written.
  """
  m, f_dim = hidden.shape
  groups, rhs_f, d_dim = w2.shape
  _check_3d(d_dim, hidden.dtype)
  if rhs_f != f_dim or m % tile_m or d_dim % _N_CHUNK:
    raise ValueError(f"Bad w2_gmm_out3d shapes {hidden.shape} {w2.shape}")
  if group_sizes.shape != (groups,):
    raise ValueError("group_sizes must have one entry per expert")
  group_metadata, num_active_tiles = _metadata(group_sizes, m=m, tile_m=tile_m)
  group_offset = jnp.array([0], dtype=jnp.int32)
  d0 = d_dim // LANES

  def kernel(gm, go, lhs_ref, rhs_ref, out_ref):
    del go
    grid_id = pl.program_id(1)
    _, first_visit, _ = _tile_visit(gm, grid_id, pl.num_programs(1))
    full = _full_tile(gm, grid_id, tile_m)
    out_u32, rows_per_tok = _u32_rows(out_ref, interpret)
    for nc in range(0, d_dim, _N_CHUNK):
      part = lax.dot(
          lhs_ref[...],
          rhs_ref[:, pl.ds(nc, _N_CHUNK)],
          preferred_element_type=jnp.float32,
      ).astype(jnp.bfloat16)
      _store_out3d_chunk(
          out_u32, rows_per_tok, part, nc // LANES, full=full,
          first_visit=first_visit, gm=gm, grid_id=grid_id, tile_m=tile_m,
      )

  def lhs_indices(n_i, grid_id, k_i, gm, go):
    del n_i, k_i, go
    return gm[2][grid_id], 0

  def rhs_indices(n_i, grid_id, k_i, gm, go):
    del n_i, k_i, go
    return gm[1][grid_id], 0, 0

  def out_indices(n_i, grid_id, k_i, gm, go):
    del n_i, k_i, go
    return gm[2][grid_id], 0, 0

  return pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct((m, d0, LANES), jnp.bfloat16),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          in_specs=[
              pl.BlockSpec((tile_m, f_dim), lhs_indices),
              pl.BlockSpec((None, f_dim, d_dim), rhs_indices),
          ],
          out_specs=pl.BlockSpec((tile_m, d0, LANES), out_indices),
          grid=(1, num_active_tiles, 1),
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary", "arbitrary"),
          vmem_limit_bytes=_vmem_limit(interpret, vmem_limit_bytes),
      ),
      interpret=_interp(interpret),
      name="roe_gmm_w2_out3d",
  )(group_metadata, group_offset, hidden, w2)


# --- Backward: W2 dInput + SwiGLU backward, on gathered gradient rows ------


def w2_dgrad_swiglu_bwd(
    grad_tok3d: jax.Array,
    token_ids_sorted_M: jax.Array,
    start_count_2: jax.Array,
    group_sizes: jax.Array,
    w2: jax.Array,
    gate: jax.Array,
    up: jax.Array,
    row_scale: jax.Array,
    *,
    tile_m: int = 512,
    per_op_rounding: bool = False,
    interpret: bool = False,
    vmem_limit_bytes: int | None = None,
):
  """W2 dInput on routed gradient rows, with the SwiGLU backward epilogue.

  ``dh[r] = bf16(grad[t_r] @ w2[e_r].T)``, the rows of ``grad_tok3d``
  (``[G, D / 128, 128]``, the gradient of the combine's output) fetched by
  routing index: the combine is a gather-reduce, so its backward is this
  gather. The epilogue applies the backward of
  ``bf16(silu(gate) * up) * row_scale`` (``swiglu_numerics``).

  Returns:
    ``(dgate, dup, hidden)`` bf16 ``[cap, F]`` (``hidden`` recomputed for
    dW2) and ``d_row_scale`` FP32 ``[cap, 1]``. Rows outside every group of
    visited tiles are zero; later rows are unwritten.
  """
  _, d0, lanes = grad_tok3d.shape
  d_dim = d0 * lanes
  cap, f_dim = gate.shape
  groups = group_sizes.shape[0]
  _check_3d(d_dim, grad_tok3d.dtype)
  if (
      w2.shape != (groups, f_dim, d_dim)
      or up.shape != gate.shape
      or row_scale.shape != (cap,)
      or lanes != LANES
  ):
    raise ValueError(
        f"Bad shapes {grad_tok3d.shape} {w2.shape} {gate.shape} {up.shape}"
    )
  _check_rows(cap, tile_m)

  group_metadata, num_active_tiles = _metadata(group_sizes, m=cap, tile_m=tile_m)
  group_offset = jnp.array([0], dtype=jnp.int32)
  scalars = start_count_2.astype(jnp.int32).reshape(2)
  indices, idx_window = _index_window(token_ids_sorted_M, tile_m)
  w_col = row_scale.astype(jnp.float32).reshape(cap, 1)

  def kernel(
      gm, go, sc, idx_hbm, g_hbm, w2_ref, gate_ref, up_ref, ws_ref,
      dgate_ref, dup_ref, h_ref, drs_ref, rhs2d, dh_acc, *gather_scratch,
  ):
    del go
    grid_id = pl.program_id(1)
    rg = _RowGather(idx_hbm, g_hbm, gather_scratch, start=sc[0], tile_m=tile_m)
    first_visit = _gather_tile_once(
        rg,
        gm,
        grid_id,
        pl.num_programs(1),
        lambda slot_ref: _relayout_to_2d(slot_ref, rhs2d, interpret),
    )
    # MegaBlox's transposed-rhs dot: full K (= D) and full N (= F) tiles.
    dh_acc[...] = lax.dot_general(
        rhs2d[...],
        w2_ref[...],
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    for r0 in range(0, tile_m, _EPI_ROWS):
      rows = pl.ds(r0, _EPI_ROWS)
      dgate, dup, d_rs, hidden = sn.swiglu_scaled_bwd(
          sn.round_bf16(dh_acc[rows, :]),
          gate_ref[rows, :].astype(jnp.float32),
          up_ref[rows, :].astype(jnp.float32),
          ws_ref[rows, :],
          per_op_rounding=per_op_rounding,
      )
      for ref, val in (
          (dgate_ref, dgate),
          (dup_ref, dup),
          (h_ref, hidden),
          (drs_ref, d_rs),
      ):
        in_group = _group_rows(gm, grid_id, tile_m, r0, val.shape)
        prev = jnp.where(first_visit, jnp.zeros_like(val), ref[rows, :])
        ref[rows, :] = jnp.where(in_group, val, prev)

  def w_indices(n_i, grid_id, k_i, gm, go, sc):
    del n_i, k_i, go, sc
    return gm[1][grid_id], 0, 0

  def row_indices(n_i, grid_id, k_i, gm, go, sc):
    del n_i, k_i, go, sc
    return gm[2][grid_id], 0

  hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
  row_spec = pl.BlockSpec((tile_m, f_dim), row_indices)
  col_spec = pl.BlockSpec((tile_m, 1), row_indices)
  dgate, dup, hidden, d_row_scale = pl.pallas_call(
      kernel,
      out_shape=[jax.ShapeDtypeStruct((cap, f_dim), jnp.bfloat16)] * 3
      + [jax.ShapeDtypeStruct((cap, 1), jnp.float32)],
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=3,
          in_specs=[
              hbm_spec,
              hbm_spec,
              pl.BlockSpec((None, f_dim, d_dim), w_indices),
              row_spec,
              row_spec,
              col_spec,
          ],
          out_specs=[row_spec] * 3 + [col_spec],
          grid=(1, num_active_tiles, 1),
          scratch_shapes=[
              pltpu.VMEM((tile_m, d_dim), jnp.bfloat16),
              pltpu.VMEM((tile_m, f_dim), jnp.float32),
              *_gather_scratch(tile_m, d0, idx_window),
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary", "arbitrary", "arbitrary"),
          vmem_limit_bytes=_vmem_limit(interpret, vmem_limit_bytes),
      ),
      interpret=_interp(interpret),
      name="roe_gmm_w2_dgrad_swiglu_bwd",
  )(
      group_metadata, group_offset, scalars, indices, grad_tok3d, w2, gate,
      up, w_col,
  )
  return dgate, dup, hidden, d_row_scale


# --- Backward: dW2 on gathered gradient rows -------------------------------


def w2_tgmm_gather(
    hidden: jax.Array,
    grad_tok3d: jax.Array,
    token_ids_sorted_M: jax.Array,
    start_count_2: jax.Array,
    group_sizes: jax.Array,
    *,
    tile_m: int = 512,
    interpret: bool = False,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
  """dW2 ``[E, F, D]`` bf16: per expert, ``hidden[rows].T @ grad[tokens]``.

  MegaBlox's TGMM (``tgmm(hidden.T, grad_rows)``, tiles ``(tile_m, F, D)``)
  with the gradient rows fetched by routing index instead of read from an
  expert-sorted copy: the same masks, per-tile dots and FP32 accumulation.
  """
  cap, f_dim = hidden.shape
  _, d0, lanes = grad_tok3d.shape
  d_dim = d0 * lanes
  groups = group_sizes.shape[0]
  _check_3d(d_dim, grad_tok3d.dtype)
  if lanes != LANES or hidden.dtype != jnp.bfloat16:
    raise ValueError(f"Bad shapes {hidden.shape} {grad_tok3d.shape}")
  _check_rows(cap, tile_m)

  group_metadata, num_active_tiles = _metadata(
      group_sizes, m=cap, tile_m=tile_m, visit_empty_groups=True
  )
  group_offset = jnp.array([0], dtype=jnp.int32)
  scalars = start_count_2.astype(jnp.int32).reshape(2)
  indices, idx_window = _index_window(token_ids_sorted_M, tile_m)

  def kernel(gm, go, sc, idx_hbm, g_hbm, h_ref, out_ref, rhs2d, acc_ref,
             *gather_scratch):
    del go
    grid_id = pl.program_id(2)
    num_steps = pl.num_programs(2)
    rg = _RowGather(idx_hbm, g_hbm, gather_scratch, start=sc[0], tile_m=tile_m)
    _gather_tile_once(
        rg,
        gm,
        grid_id,
        num_steps,
        lambda slot_ref: _relayout_to_2d(slot_ref, rhs2d, interpret),
    )
    group_ids = gm[1]
    group = group_ids[grid_id]
    prev_group = group_ids[jnp.maximum(grid_id - 1, 0)]

    @pl.when(jnp.logical_or(grid_id == 0, prev_group != group))
    def _():
      acc_ref[...] = jnp.zeros_like(acc_ref)

    @pl.when(_get_group_size(grid_id=grid_id, group_metadata=gm) > 0)
    def _():
      lhs_mask = _get_store_mask(
          grid_id=grid_id, group_metadata=gm, tm=tile_m, tn=f_dim
      )
      rhs_mask = _get_store_mask(
          grid_id=grid_id, group_metadata=gm, tm=tile_m, tn=d_dim
      )
      # Masking in bf16 gives the same dot inputs as MegaBlox's FP32 select.
      lhs = lax.select(lhs_mask, h_ref[...], jnp.zeros_like(h_ref)).swapaxes(
          0, 1
      )
      rhs = lax.select(rhs_mask, rhs2d[...], jnp.zeros_like(rhs2d))
      acc_ref[...] += lax.dot(lhs, rhs, preferred_element_type=jnp.float32)

    is_end = grid_id == num_steps - 1
    next_group = group_ids[jnp.where(is_end, grid_id, grid_id + 1)]

    @pl.when(jnp.logical_or(is_end, group != next_group))
    def _():
      out_ref[...] = acc_ref[...].astype(out_ref.dtype)

  def h_indices(n_i, k_i, grid_id, gm, go, sc):
    del n_i, k_i, go, sc
    return gm[2][grid_id], 0

  def out_indices(n_i, k_i, grid_id, gm, go, sc):
    del n_i, k_i, go, sc
    return gm[1][grid_id], 0, 0

  hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
  return pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct((groups, f_dim, d_dim), jnp.bfloat16),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=3,
          in_specs=[
              hbm_spec,
              hbm_spec,
              pl.BlockSpec((tile_m, f_dim), h_indices),
          ],
          out_specs=pl.BlockSpec((None, f_dim, d_dim), out_indices),
          grid=(1, 1, num_active_tiles),
          scratch_shapes=[
              pltpu.VMEM((tile_m, d_dim), jnp.bfloat16),
              pltpu.VMEM((f_dim, d_dim), jnp.float32),
              *_gather_scratch(tile_m, d0, idx_window),
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary", "arbitrary", "arbitrary"),
          vmem_limit_bytes=_vmem_limit(interpret, vmem_limit_bytes),
      ),
      interpret=_interp(interpret),
      name="roe_tgmm_w2_gather",
  )(group_metadata, group_offset, scalars, indices, grad_tok3d, hidden)


# --- Backward: W1 + W3 dInput with a 3D output -----------------------------


def dinput_out3d(
    dgate: jax.Array,
    dup: jax.Array,
    w1: jax.Array,
    w3: jax.Array,
    group_sizes: jax.Array,
    *,
    tile_m: int = 512,
    interpret: bool = False,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
  """``bf16(bf16(dgate @ w1[g].T) + bf16(dup @ w3[g].T))``, ``[m, D/128, 128]``.

  The 2D path's W1 dInput GMM plus its in-place W3 accumulation (each product
  rounded to bf16 before the FP32 add), written in the 3D layout that the
  gather-reduce reads. Rows outside every group of visited tiles are zero;
  tiles past ``sum(group_sizes)`` are not written.
  """
  m, f_dim = dgate.shape
  groups, d_dim, w_f = w1.shape
  _check_3d(d_dim, dgate.dtype)
  if (
      w3.shape != w1.shape
      or w_f != f_dim
      or dup.shape != dgate.shape
      or m % tile_m
      or d_dim % _N_CHUNK
  ):
    raise ValueError(f"Bad dinput_out3d shapes {dgate.shape} {w1.shape}")
  if group_sizes.shape != (groups,):
    raise ValueError("group_sizes must have one entry per expert")
  group_metadata, num_active_tiles = _metadata(group_sizes, m=m, tile_m=tile_m)
  group_offset = jnp.array([0], dtype=jnp.int32)
  d0 = d_dim // LANES
  dims = (((1,), (1,)), ((), ()))

  def kernel(gm, go, dg_ref, du_ref, w1_ref, w3_ref, out_ref):
    del go
    grid_id = pl.program_id(1)
    _, first_visit, _ = _tile_visit(gm, grid_id, pl.num_programs(1))
    full = _full_tile(gm, grid_id, tile_m)
    out_u32, rows_per_tok = _u32_rows(out_ref, interpret)
    for nc in range(0, d_dim, _N_CHUNK):
      a1 = lax.dot_general(
          dg_ref[...],
          w1_ref[pl.ds(nc, _N_CHUNK), :],
          dims,
          preferred_element_type=jnp.float32,
      )
      a3 = lax.dot_general(
          du_ref[...],
          w3_ref[pl.ds(nc, _N_CHUNK), :],
          dims,
          preferred_element_type=jnp.float32,
      )
      part = (sn.round_bf16(a1) + sn.round_bf16(a3)).astype(jnp.bfloat16)
      _store_out3d_chunk(
          out_u32, rows_per_tok, part, nc // LANES, full=full,
          first_visit=first_visit, gm=gm, grid_id=grid_id, tile_m=tile_m,
      )

  def row_indices(n_i, grid_id, k_i, gm, go):
    del n_i, k_i, go
    return gm[2][grid_id], 0

  def w_indices(n_i, grid_id, k_i, gm, go):
    del n_i, k_i, go
    return gm[1][grid_id], 0, 0

  def out_indices(n_i, grid_id, k_i, gm, go):
    del n_i, k_i, go
    return gm[2][grid_id], 0, 0

  row_spec = pl.BlockSpec((tile_m, f_dim), row_indices)
  w_spec = pl.BlockSpec((None, d_dim, f_dim), w_indices)
  return pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct((m, d0, LANES), jnp.bfloat16),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          in_specs=[row_spec, row_spec, w_spec, w_spec],
          out_specs=pl.BlockSpec((tile_m, d0, LANES), out_indices),
          grid=(1, num_active_tiles, 1),
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary", "arbitrary"),
          vmem_limit_bytes=_vmem_limit(interpret, vmem_limit_bytes),
      ),
      interpret=_interp(interpret),
      name="roe_gmm_dinput_out3d",
  )(group_metadata, group_offset, dgate, dup, w1, w3)


# --- Backward: paired dW1/dW3 on gathered token rows -----------------------


def w13_tgmm_gather(
    x_tok3d: jax.Array,
    token_ids_sorted_M: jax.Array,
    start_count_2: jax.Array,
    group_sizes: jax.Array,
    dgate: jax.Array,
    dup: jax.Array,
    *,
    tile_m: int = 512,
    tile_k: int = 2048,
    interpret: bool = False,
    vmem_limit_bytes: int | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Paired ``(dW1, dW3)``, ``[E, D, F]`` bf16, from token rows by index.

  The 2D path's paired dWeight (``X.T @ dgate`` and ``X.T @ dup`` per expert,
  M tiles of ``tile_m``, FP32 accumulation, one rounding) with each K slab of
  the token rows fetched by routing index from the 3D tokens. K is an output
  dimension here, so ``tile_k`` only sets the slab size (VMEM, DMA count):
  every element sums the same products in the same order for any ``tile_k``.
  """
  _, d0, lanes = x_tok3d.shape
  d_dim = d0 * lanes
  cap, f_dim = dgate.shape
  groups = group_sizes.shape[0]
  _check_3d(d_dim, x_tok3d.dtype)
  if dup.shape != dgate.shape or lanes != LANES:
    raise ValueError(f"Bad shapes {x_tok3d.shape} {dgate.shape} {dup.shape}")
  if tile_k % (8 * LANES) or d_dim % tile_k:
    raise ValueError(f"tile_k={tile_k} must divide D={d_dim} in 1024s")
  _check_rows(cap, tile_m)
  kd0 = tile_k // LANES
  num_k = d_dim // tile_k

  group_metadata, num_active_tiles = _metadata(
      group_sizes, m=cap, tile_m=tile_m, visit_empty_groups=True
  )
  group_offset = jnp.array([0], dtype=jnp.int32)
  scalars = start_count_2.astype(jnp.int32).reshape(2)
  indices, idx_window = _index_window(token_ids_sorted_M, tile_m)

  def kernel(gm, go, sc, idx_hbm, x_hbm, dg_ref, du_ref, out1, out3, lhs2d,
             acc1, acc3, *gather_scratch):
    del go
    k_i = pl.program_id(1)
    grid_id = pl.program_id(2)
    num_steps = pl.num_programs(2)
    rg = _RowGather(
        idx_hbm, x_hbm, gather_scratch, start=sc[0], tile_m=tile_m,
        col_rows=kd0,
    )
    # Each K slab replays the row traversal; fetches are numbered across
    # slabs so that consecutive ones alternate slots.
    tile, first_visit, last_tile = _tile_visit(gm, grid_id, num_steps)
    seq = k_i * (last_tile + 1) + tile

    @pl.when(jnp.logical_and(k_i == 0, grid_id == 0))
    def _():
      rg.fetch(seq, tile, col0=0)

    @pl.when(first_visit)
    def _():
      @pl.when(tile < last_tile)
      def _():
        rg.fetch(seq + 1, tile + 1, col0=k_i * kd0)

      @pl.when(jnp.logical_and(tile == last_tile, k_i < num_k - 1))
      def _():
        rg.fetch(seq + 1, 0, col0=(k_i + 1) * kd0)

      rg.wait(seq, lambda slot_ref: _relayout_to_2d(slot_ref, lhs2d, interpret))

    group_ids = gm[1]
    group = group_ids[grid_id]
    prev_group = group_ids[jnp.maximum(grid_id - 1, 0)]

    @pl.when(jnp.logical_or(grid_id == 0, prev_group != group))
    def _():
      acc1[...] = jnp.zeros_like(acc1)
      acc3[...] = jnp.zeros_like(acc3)

    @pl.when(_get_group_size(grid_id=grid_id, group_metadata=gm) > 0)
    def _():
      lhs_mask = _get_store_mask(
          grid_id=grid_id, group_metadata=gm, tm=tile_m, tn=tile_k
      )
      dout_mask = _get_store_mask(
          grid_id=grid_id, group_metadata=gm, tm=tile_m, tn=f_dim
      )
      lhs = lax.select(lhs_mask, lhs2d[...], jnp.zeros_like(lhs2d))
      dims = (((0,), (0,)), ((), ()))
      for acc, dout in ((acc1, dg_ref), (acc3, du_ref)):
        loaded = lax.select(dout_mask, dout[...], jnp.zeros_like(dout))
        acc[...] += lax.dot_general(
            lhs, loaded, dims, preferred_element_type=jnp.float32
        )

    is_end = grid_id == num_steps - 1
    next_group = group_ids[jnp.where(is_end, grid_id, grid_id + 1)]

    @pl.when(jnp.logical_or(is_end, group != next_group))
    def _():
      out1[...] = acc1[...].astype(jnp.bfloat16)
      out3[...] = acc3[...].astype(jnp.bfloat16)

  def row_indices(n_i, k_i, grid_id, gm, go, sc):
    del n_i, k_i, go, sc
    return gm[2][grid_id], 0

  def out_indices(n_i, k_i, grid_id, gm, go, sc):
    del n_i, go, sc
    return gm[1][grid_id], k_i, 0

  hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
  row_spec = pl.BlockSpec((tile_m, f_dim), row_indices)
  out_spec = pl.BlockSpec((None, tile_k, f_dim), out_indices)
  dw1, dw3 = pl.pallas_call(
      kernel,
      out_shape=[jax.ShapeDtypeStruct((groups, d_dim, f_dim), jnp.bfloat16)] * 2,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=3,
          in_specs=[hbm_spec, hbm_spec, row_spec, row_spec],
          out_specs=[out_spec, out_spec],
          grid=(1, num_k, num_active_tiles),
          scratch_shapes=[
              pltpu.VMEM((tile_m, tile_k), jnp.bfloat16),
              pltpu.VMEM((tile_k, f_dim), jnp.float32),
              pltpu.VMEM((tile_k, f_dim), jnp.float32),
              *_gather_scratch(tile_m, kd0, idx_window),
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary", "arbitrary", "arbitrary"),
          vmem_limit_bytes=_vmem_limit(interpret, vmem_limit_bytes),
      ),
      interpret=_interp(interpret),
      name="roe_tgmm_w13_gather",
  )(group_metadata, group_offset, scalars, indices, x_tok3d, dgate, dup)
  return dw1, dw3


__all__ = [
    "dinput_out3d",
    "w13_gather_swiglu",
    "w13_tgmm_gather",
    "w2_dgrad_swiglu_bwd",
    "w2_gmm_out3d",
    "w2_tgmm_gather",
]
