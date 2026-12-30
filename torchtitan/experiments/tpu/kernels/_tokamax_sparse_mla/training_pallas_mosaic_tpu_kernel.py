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
"""Pallas Mosaic TPU forward and SparseCore staging kernels for SparseMLA."""

# Dimensions.
#   T       queries per sequence
#   S       keys per sequence
#   H       attention heads
#   D_nope  latent KV / value head dimension (multiple of 256 on TPU)
#   D_rope  RoPE key head dimension (0 or multiple of 64 on TPU)
#   D_tot   D_nope + D_rope
#   W       (D_nope + D_rope) // 2 packed u32 words per latent row
#   W_pad   W rounded up to a 128-lane multiple for indirect SC gathers
#   QB      queries per block (<= 32)
#   NB      query blocks: T // QB
#   M       rows per query block: QB * H
#   SEG     union slots per segment (multiple of 128)
#   cap     static segment capacity per query chunk
#   NL      output stats lanes (2: [lse, max_logit], or 3 with lse_ns)

from collections.abc import Iterator, Sequence
import contextlib
import dataclasses
import functools
import math
from typing import Any, Literal, overload

import jax
from jax.experimental import checkify
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp
from torchtitan.experiments.tpu.kernels._tokamax_sparse_mla import training_meta
from torchtitan.experiments.tpu.kernels._tokamax_sparse_mla import training_reference

NEG_INF = float("-inf")
M_FLOOR = training_reference.M_FLOOR
_LOG2E = math.log2(math.e)
_LN2 = math.log(2.0)
# Finite log2-space floor strictly below any realizable logit without overflowing
# float32 when subtracted by finite logits.
_M_FLOOR_LOG2 = -1e30
LANES = 128
QB_CANDIDATES = (32, 16, 8, 4, 2, 1)
SEG_CANDIDATES = (512, 256, 128)
TARGET_BLOCK_ROWS = 1024
# Largest (running max with sink) - (max logit without sink) for which lse_ns
# rescales from the sink-inclusive softmax sum before recomputing directly.
_OWN_MAX_GAP = 40.0
# Default TPU VMEM cap (63 MiB) when querying hardware info is unavailable.
_FALLBACK_VMEM_LIMIT_BYTES = 63 * 2**20
# SMEM scalar-prefetch capacity budget (matching Splash Attention's ~0.6 MiB).
MAX_SCALAR_PREFETCH_BYTES = 576 * 1024
# Default per-chunk HBM cap (4 GiB) when sizing partial dL buffers.
DEFAULT_MAX_PARTIAL_BYTES = 4 * 2**30
# Target VMEM ceiling for the single-pass Pallas latent packer tile.
_PACK_TILE_MAX_BYTES = 4 * 2**20
_PACK_BLOCK_ROWS = (512, 256, 128, 64, 32, 16, 8)
# Prime stride to spread padded gather slots across distinct keys in HBM.
_PAD_SCATTER_PRIME = 104729
_NUM_SCALAR_PREFETCH = 2
# Minimum scheduling cost estimate (3 ms floor) for dynamic-grid TensorCore
# kernels so XLA's latency-hiding scheduler does not mis-order collectives or
# SparseCore gathers around them.
MIN_TC_COST_US = 3000.0
DEFAULT_FWD_US_PER_SEG = 20.0
_TPU_PEAK_FLOPS_PER_SEC = 996e12


def estimate_tc_cost(
    cap: int,
    *,
    us_per_seg: float,
    min_us: float = MIN_TC_COST_US,
) -> pl.CostEstimate:
  """Returns a scheduling `CostEstimate` enforcing at least `min_us` us."""
  _require(cap > 0, f"cap ({cap}) must be positive.")
  _require(us_per_seg > 0.0, f"us_per_seg ({us_per_seg}) must be positive.")
  _require(min_us > 0.0, f"min_us ({min_us}) must be positive.")
  us = max(min_us, cap * us_per_seg)
  return pl.CostEstimate(
      flops=int(us * 1e-6 * _TPU_PEAK_FLOPS_PER_SEC),
      transcendentals=0,
      bytes_accessed=0,
  )


def _tie_kernel(
    # Inputs.
    idx_ref,  # [*] any  HBM aliased passthrough buffer
    dep_ref,  # [1] any  HBM 1-element dependency token
    # Outputs.
    out_ref,  # [*] any  HBM aliased to idx_ref
) -> None:
  del idx_ref, dep_ref, out_ref


def _tie_tpu(i_arr: jax.Array, d_arr: jax.Array) -> jax.Array:
  # Empty aliased custom call orders TPU HBM phases without copying `i_arr`.
  return pl.pallas_call(
      _tie_kernel,
      in_specs=[
          pl.BlockSpec(memory_space=pl.ANY),
          pl.BlockSpec(memory_space=pl.ANY),
      ],
      out_specs=pl.BlockSpec(memory_space=pl.ANY),
      out_shape=jax.ShapeDtypeStruct(i_arr.shape, i_arr.dtype),
      input_output_aliases={0: 0},
      name="sparse_mla_after_tie",
  )(i_arr, d_arr)


def _tie_plain(i_arr: jax.Array, d_arr: jax.Array) -> jax.Array:
  return jax.lax.optimization_barrier((i_arr, d_arr))[0]


def after(idx: jax.Array, dep: jax.Array) -> jax.Array:
  """Returns `idx` unchanged with a scheduling dependency on `dep`."""
  token = dep[(0,) * dep.ndim].reshape(1)
  return jax.lax.platform_dependent(
      idx, token, tpu=_tie_tpu, default=_tie_plain
  )


def _require(cond: bool, msg: str) -> None:
  if not cond:
    raise ValueError(msg)


def align_up(x: int, multiple: int) -> int:
  """Rounds positive integer `x` up to a multiple of `multiple`."""
  return -(-x // multiple) * multiple


def min_num_chunks(
    nb: int,
    qb: int,
    k: int,
    seg: int,
    *,
    num_keys: int | None = None,
    partial_row_bytes: int | None = None,
    max_partial_bytes: int = DEFAULT_MAX_PARTIAL_BYTES,
) -> int | None:
  """Returns the smallest divisor of `nb` fitting SMEM and optional HBM caps.

  Args:
    nb: Total number of query blocks (`T // qb`).
    qb: Queries per block (`<= 32`).
    k: Selected top-k keys per query.
    seg: Union slots per segment.
    num_keys: Optional KV sequence length `S`; bounds per-block union size by
      `min(qb * k, num_keys)`.
    partial_row_bytes: Optional per-row staged/partial buffer size in bytes;
      when provided, enforces `cap * seg * partial_row_bytes <=
      max_partial_bytes`.
    max_partial_bytes: Per-chunk HBM staging budget in bytes.

  Returns:
    The smallest divisor of `nb` satisfying both SMEM and HBM caps, or `None`
    if no divisor fits.
  """
  max_unique = qb * k if num_keys is None else min(qb * k, num_keys)
  worst_per_block = max(1, align_up(max_unique, seg) // seg)
  max_cap = MAX_SCALAR_PREFETCH_BYTES // 16
  if partial_row_bytes is not None:
    _require(
        partial_row_bytes > 0,
        f"partial_row_bytes ({partial_row_bytes}) must be positive.",
    )
    max_cap = min(max_cap, max_partial_bytes // (seg * partial_row_bytes))
  if max_cap < 8:
    return None
  start_chunks = max(1, -(-(nb * worst_per_block) // max_cap))
  return next(
      (
          d
          for d in range(start_chunks, nb + 1)
          if nb % d == 0
          and max(8, align_up((nb // d) * worst_per_block, 8)) <= max_cap
      ),
      None,
  )


def select_heuristic_qb_seg(t: int, h: int, k: int) -> tuple[int, int]:
  """Selects heuristic `(qb, seg)` for query length `t`, heads `h`, and `k`."""
  qb = next(
      (
          c
          for c in QB_CANDIDATES
          if t % c == 0 and (c * h) % 8 == 0 and c * h <= TARGET_BLOCK_ROWS
      ),
      None,
  )
  if qb is None:
    qb = next(
        (c for c in QB_CANDIDATES if t % c == 0 and (c * h) % 8 == 0),
        None,
    )
  if qb is None:
    raise NotImplementedError(
        f"No valid query block size qb <= 32 divides T={t} with (qb * H) % 8"
        f" == 0 for H={h}."
    )
  seg = next((c for c in SEG_CANDIDATES if c <= max(128, qb * k)), 128)
  return qb, seg


def iter_autotuning_candidates(
    t: int,
    h: int,
    k: int,
    *,
    partial_row_bytes: int | None,
) -> Iterator[tuple[int, int, int, bool]]:
  """Yields `(qb, seg, num_chunks, use_gather_slots)` autotuning tuples."""
  valid_qbs = (
      qb
      for qb in QB_CANDIDATES
      if t % qb == 0 and (qb * h) % 8 == 0 and qb * h <= TARGET_BLOCK_ROWS
  )
  for qb in valid_qbs:
    nb = t // qb
    for seg in SEG_CANDIDATES:
      if seg > max(128, qb * k):
        continue
      num_chunks = min_num_chunks(
          nb, qb, k, seg, partial_row_bytes=partial_row_bytes
      )
      if num_chunks is None:
        continue
      slot_choices = (True, False) if num_chunks > 2 else (True,)
      for use_gather_slots in slot_choices:
        yield qb, seg, num_chunks, use_gather_slots


def resolve_segment_capacity(
    t: int,
    *,
    qb: int,
    seg: int,
    topk: int,
    num_chunks: int,
    cap_frac: float | None,
    partial_row_bytes: int,
    num_keys: int | None = None,
) -> int | None:
  """Validates and returns static segment capacity (`None` for worst-case)."""
  nb_c = (t // qb) // num_chunks
  if cap_frac is not None:
    cap = training_meta.segment_capacity(
        t,
        qb=qb,
        seg=seg,
        topk=topk,
        num_chunks=num_chunks,
        cap_frac=cap_frac,
        partial_row_bytes=partial_row_bytes,
    )
    effective_cap = cap
  else:
    cap = None
    max_unique = qb * topk if num_keys is None else min(qb * topk, num_keys)
    worst_cap = nb_c * max(1, align_up(max_unique, seg) // seg)
    effective_cap = max(8, align_up(worst_cap, 8))
  max_cap = MAX_SCALAR_PREFETCH_BYTES // 16
  if effective_cap < nb_c or effective_cap > max_cap:
    raise NotImplementedError(
        f"Segment capacity {effective_cap} out of supported range"
        f" [{nb_c}, {max_cap}] for T={t}, qb={qb}, seg={seg},"
        f" num_chunks={num_chunks}."
    )
  return cap


def packed_row_width(d_nope: int, d_rope: int = 0) -> tuple[int, int]:
  """Returns `(w_used, w_pad)` uint32 word widths for `(d_nope, d_rope)`."""
  _require(
      d_nope > 0 and d_nope % 2 == 0 and d_rope >= 0 and d_rope % 2 == 0,
      f"Expected positive even d_nope and non-negative even d_rope, got"
      f" {(d_nope, d_rope)}.",
  )
  w_used = (d_nope + d_rope) // 2
  w_pad = align_up(w_used, LANES)
  return w_used, w_pad


def aligned_split_row_width(
    d_nope: int, d_rope: int, d_idx: int = 0
) -> tuple[int, int]:
  """Returns `(w_used, w_pad)` uint32 widths for aligned split packing.

  Layout places `k_nope[:, :d_nope//2]` + `k_rope` contiguously in the low
  16-bit halfwords and `k_nope[:, d_nope//2:]` + optional `k_idx` contiguously
  in the high 16-bit halfwords, eliminating inner-loop VMEM concatenations on
  128-lane-aligned TPU tiles (for DeepSeek-V3.2 512/64/128: `w_pad = 384`,
  zero extra HBM or SparseCore gather bytes).
  """
  _require(
      d_nope > 0
      and d_nope % 2 == 0
      and d_rope > 0
      and d_rope % 2 == 0
      and d_idx >= 0
      and d_idx % 2 == 0,
      f"aligned_split_row_width: expected even positive d_nope/d_rope and"
      f" non-negative even d_idx, got {(d_nope, d_rope, d_idx)}.",
  )
  hn = d_nope // 2
  w_tail = align_up(max(d_rope, d_idx), LANES)
  w_used = hn + max(d_rope, d_idx)
  w_pad = align_up(hn + w_tail, LANES)
  return w_used, w_pad


def default_vmem_limit_bytes() -> int:
  """Queries TPU VMEM capacity with 1 MiB headroom, falling back to 63 MiB."""
  try:
    vmem_cap = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    if vmem_cap > 2**20:
      return vmem_cap - 2**20
  except (ValueError, AttributeError):
    pass
  return _FALLBACK_VMEM_LIMIT_BYTES


def has_sparse_core() -> bool:
  """Returns True when the active TPU device or abstract mesh has SparseCore."""
  if not pltpu.is_tpu_device():
    return False
  try:
    return pltpu.get_tpu_info().sparse_core is not None
  except ValueError:
    return False


def desc_rows(
    loa: jax.Array,
    k: jax.Array | int,
    rpd: int,
    n_rows: int,
    *,
    align: int = 8,
) -> tuple[jax.Array, jax.Array]:
  """Clamps a `rpd`-row descriptor DMA start inside `[0, n_rows - rpd]`."""
  logical_start = loa + k * rpd
  r0 = pl.multiple_of(jnp.minimum(logical_start, n_rows - rpd), align)
  return r0, logical_start


def require_scatter_rows(
    name: str,
    dls: Sequence[jax.Array],
    keyss: Sequence[jax.Array],
    rpd: int,
    *,
    align: int = 8,
) -> None:
  """Validates partial-row buffers for aligned tail-safe SC scatter-add."""
  _require(
      align > 0,
      f"{name}: align ({align}) must be positive.",
  )
  _require(
      rpd > 0 and rpd % align == 0,
      f"{name}: rows_per_desc ({rpd}) must be a positive multiple of {align}.",
  )
  _require(len(dls) == len(keyss), f"{name}: dls and keyss length mismatch.")
  for dl, keys in zip(dls, keyss, strict=True):
    n_rows = dl.shape[0]
    _require(
        n_rows >= rpd and n_rows % align == 0,
        f"{name}: buffer rows ({n_rows}) must be >= {rpd} and a multiple of"
        f" {align}.",
    )
    _require(
        keys.shape == (n_rows,),
        f"{name}: keys shape {keys.shape} != ({n_rows},).",
    )


def _pack_latent_padded_xla(
    k_nope: jax.Array, k_rope: jax.Array | None = None
) -> jax.Array:
  """XLA elementwise fallback for `pack_latent_padded`."""
  d_nope = k_nope.shape[-1]
  d_rope = 0 if k_rope is None else k_rope.shape[-1]
  w_used, w_pad = packed_row_width(d_nope, d_rope)
  packed = training_meta.pack_latent(k_nope, k_rope)
  if w_pad == w_used:
    return packed
  return jnp.pad(packed, ((0, 0), (0, w_pad - w_used)))


@contextlib.contextmanager
def _tpu_pack_context():
  """Provides a TPU7x abstract mesh when tracing the TPU branch off-TPU."""
  if not pltpu.is_tpu_device():
    abstract_mesh = jax.sharding.AbstractMesh(
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(abstract_mesh):
      yield
  else:
    yield


def _launch_pack_kernel(
    body: Any,
    inputs: Sequence[jax.Array],
    in_specs: Sequence[pl.BlockSpec],
    out_spec: pl.BlockSpec,
    out_type: jax.ShapeDtypeStruct,
    n_steps: int,
) -> jax.Array:
  """Launches a parallel TensorCore pipeline for latent row packing."""
  with _tpu_pack_context():
    mesh = pltpu.TensorCoreMesh(axis_name="core")
    if mesh.num_cores > 1 and n_steps < mesh.num_cores:
      mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)
    core_axis_name = "core" if mesh.num_cores > 1 else None

    def _kernel(*hbm_refs) -> None:
      pltpu.emit_pipeline(
          body,
          grid=(n_steps,),
          in_specs=in_specs,
          out_specs=out_spec,
          core_axis_name=core_axis_name,
          dimension_semantics=(pltpu.PARALLEL,),
          _explicit_indices=True,
      )(*hbm_refs)

    return pl.kernel(
        _kernel,
        out_type=out_type,
        mesh=mesh,
        name="sparse_mla_pack_latent_u32",
    )(*inputs)


def pack_latent_padded(
    k_nope: jax.Array, k_rope: jax.Array | None = None
) -> jax.Array:
  """Packs `[S, D_nope]` + optional `[S, D_rope]` bf16 into `[S, W_pad]` u32.

  Uses a single-pass Pallas VMEM kernel on TPU for aligned shapes (`D_nope %
  256 == 0`, `D_rope % 64 == 0`, and `S` divisible by 8) to avoid multi-pass
  XLA u16/u32 fusion copies, with a bitwise-identical XLA fallback off-TPU or
  on unaligned shapes.

  Args:
    k_nope: `[S, D_nope]` latent KV array.
    k_rope: Optional `[S, D_rope]` RoPE key array (`None` sets `D_rope = 0`).

  Returns:
    `[S, W_pad]` uint32 packed latent rows zero-padded to a 128-lane width.
  """
  _require(
      k_nope.ndim == 2,
      f"pack_latent_padded: expected 2D k_nope [S, D_nope], got"
      f" {k_nope.shape}.",
  )
  s, d_nope = k_nope.shape
  if k_rope is None:
    d_rope = 0
  else:
    _require(
        k_rope.ndim == 2 and k_rope.shape[0] == s and k_rope.shape[1] > 0,
        f"pack_latent_padded: expected k_rope shape ({s}, D_rope > 0), got"
        f" {k_rope.shape}.",
    )
    d_rope = k_rope.shape[1]
  w_used, w_pad = packed_row_width(d_nope, d_rope)
  row_bytes = (d_nope + d_rope) * 2 + w_pad * 4
  br = next(
      (
          b
          for b in _PACK_BLOCK_ROWS
          if s % b == 0 and b * row_bytes <= _PACK_TILE_MAX_BYTES
      ),
      0,
  )
  if s == 0 or br == 0 or d_nope % 256 != 0 or d_rope % 64 != 0:
    return _pack_latent_padded_xla(k_nope, k_rope)

  half_nope = d_nope // 2
  out_type = jax.ShapeDtypeStruct((s, w_pad), jnp.uint32)
  out_spec = pl.BlockSpec((br, w_pad), lambda i: (i, 0))
  n_steps = s // br
  if k_rope is None:

    def _pallas_nope(cn_: jax.Array) -> jax.Array:
      def _kern(step, c_ref, out_ref) -> None:
        del step
        cu = jax.lax.bitcast_convert_type(c_ref[...], jnp.uint16).astype(
            jnp.uint32
        )
        out_ref[...] = cu[:, :half_nope] | (cu[:, half_nope:] << 16)

      return _launch_pack_kernel(
          _kern,
          (cn_.astype(jnp.bfloat16),),
          [pl.BlockSpec((br, d_nope), lambda i: (i, 0))],
          out_spec,
          out_type,
          n_steps,
      )

    return jax.lax.platform_dependent(
        k_nope,
        tpu=_pallas_nope,
        default=lambda cn_: _pack_latent_padded_xla(cn_, None),
    )

  half_rope = d_rope // 2

  def _pallas_both(cn_: jax.Array, kr_: jax.Array) -> jax.Array:
    def _kern(step, c_ref, kpe_ref, out_ref) -> None:
      del step
      cu = jax.lax.bitcast_convert_type(c_ref[...], jnp.uint16).astype(
          jnp.uint32
      )
      ku = jax.lax.bitcast_convert_type(kpe_ref[...], jnp.uint16).astype(
          jnp.uint32
      )
      lo = jnp.concatenate([cu[:, :half_nope], ku[:, :half_rope]], axis=1)
      hi = jnp.concatenate([cu[:, half_nope:], ku[:, half_rope:]], axis=1)
      packed = lo | (hi << 16)
      if w_pad > w_used:
        out_ref[...] = jnp.concatenate(
            [packed, jnp.zeros((br, w_pad - w_used), jnp.uint32)], axis=1
        )
      else:
        out_ref[...] = packed

    return _launch_pack_kernel(
        _kern,
        (cn_.astype(jnp.bfloat16), kr_.astype(jnp.bfloat16)),
        [
            pl.BlockSpec((br, d_nope), lambda i: (i, 0)),
            pl.BlockSpec((br, d_rope), lambda i: (i, 0)),
        ],
        out_spec,
        out_type,
        n_steps,
    )

  return jax.lax.platform_dependent(
      k_nope, k_rope, tpu=_pallas_both, default=_pack_latent_padded_xla
  )


def pack_latent_with_indexer_padded(
    k_nope: jax.Array,
    k_rope: jax.Array,
    k_idx: jax.Array,
) -> jax.Array:
  """Packs `[S, D_nope]`, `[S, D_rope]`, `[S, D_idx]` bf16 into one `[S, W_pad]` u32.

  Piggybacks `k_idx` into the trailing 128-lane padding of `[k_nope | k_rope]`
  (for DeepSeek-V3.2 512+64+128 -> 352 <= 384 uint32 words = ZERO extra HBM
  bytes and ZERO second SparseCore gather pass during joint backward!).
  """
  _require(
      k_nope.ndim == 2 and k_rope.ndim == 2 and k_idx.ndim == 2,
      "pack_latent_with_indexer_padded expects 2D arrays.",
  )
  s, d_nope = k_nope.shape
  d_rope = k_rope.shape[1]
  d_idx = k_idx.shape[1]
  _require(
      k_rope.shape[0] == s and k_idx.shape[0] == s,
      f"Sequence length mismatch: {k_nope.shape}, {k_rope.shape}, {k_idx.shape}.",
  )
  w_used, w_pad = packed_row_width(d_nope, d_rope + d_idx)

  def _xla_pack(cn_, kr_, ki_):
    to_u32 = lambda x: jax.lax.bitcast_convert_type(
        x.astype(jnp.bfloat16), jnp.uint16
    ).astype(jnp.uint32)
    hn, hr, hi = d_nope // 2, d_rope // 2, d_idx // 2
    lo = jnp.concatenate(
        [to_u32(cn_[:, :hn]), to_u32(kr_[:, :hr]), to_u32(ki_[:, :hi])], axis=1
    )
    hi_w = jnp.concatenate(
        [to_u32(cn_[:, hn:]), to_u32(kr_[:, hr:]), to_u32(ki_[:, hi:])], axis=1
    )
    packed = lo | (hi_w << 16)
    if w_pad > w_used:
      return jnp.pad(packed, ((0, 0), (0, w_pad - w_used)))
    return packed

  row_bytes = (d_nope + d_rope + d_idx) * 2 + w_pad * 4
  br = next(
      (
          b
          for b in _PACK_BLOCK_ROWS
          if s % b == 0 and b * row_bytes <= _PACK_TILE_MAX_BYTES
      ),
      0,
  )
  if s == 0 or br == 0 or d_nope % 256 != 0 or d_rope % 64 != 0 or d_idx % 128 != 0:
    return _xla_pack(k_nope, k_rope, k_idx)

  hn, hr, hi = d_nope // 2, d_rope // 2, d_idx // 2
  out_type = jax.ShapeDtypeStruct((s, w_pad), jnp.uint32)
  out_spec = pl.BlockSpec((br, w_pad), lambda i: (i, 0))
  n_steps = s // br

  def _pallas_all(cn_: jax.Array, kr_: jax.Array, ki_: jax.Array) -> jax.Array:
    def _kern(step, c_ref, kpe_ref, kidx_ref, out_ref) -> None:
      del step
      cu = jax.lax.bitcast_convert_type(c_ref[...], jnp.uint16).astype(jnp.uint32)
      ku = jax.lax.bitcast_convert_type(kpe_ref[...], jnp.uint16).astype(jnp.uint32)
      iu = jax.lax.bitcast_convert_type(kidx_ref[...], jnp.uint16).astype(jnp.uint32)
      lo = jnp.concatenate([cu[:, :hn], ku[:, :hr], iu[:, :hi]], axis=1)
      hi_w = jnp.concatenate([cu[:, hn:], ku[:, hr:], iu[:, hi:]], axis=1)
      packed = lo | (hi_w << 16)
      if w_pad > w_used:
        out_ref[...] = jnp.concatenate(
            [packed, jnp.zeros((br, w_pad - w_used), jnp.uint32)], axis=1
        )
      else:
        out_ref[...] = packed

    return _launch_pack_kernel(
        _kern,
        (
            cn_.astype(jnp.bfloat16),
            kr_.astype(jnp.bfloat16),
            ki_.astype(jnp.bfloat16),
        ),
        [
            pl.BlockSpec((br, d_nope), lambda i: (i, 0)),
            pl.BlockSpec((br, d_rope), lambda i: (i, 0)),
            pl.BlockSpec((br, d_idx), lambda i: (i, 0)),
        ],
        out_spec,
        out_type,
        n_steps,
    )

  return jax.lax.platform_dependent(
      k_nope, k_rope, k_idx, tpu=_pallas_all, default=_xla_pack
  )


def pack_aligned_split_padded(
    k_nope: jax.Array,
    k_rope: jax.Array,
    k_idx: jax.Array | None = None,
) -> jax.Array:
  """Packs `[k_nope, k_rope, (k_idx)]` into `[S, W_pad]` u32 on split bounds.

  Word layout (for DeepSeek-V3.2 `D_nope=512, D_rope=64, D_idx=128`, `W_pad=384`):
    - `lo[:, 0:hn] = k_nope[:, 0:hn]`
    - `lo[:, hn:hn+d_rope] = k_rope[:, 0:d_rope]` (contiguous, zero concat!)
    - `lo[:, hn+d_rope:w_pad] = 0`
    - `hi[:, 0:hn] = k_nope[:, hn:d_nope]`
    - `hi[:, hn:hn+d_idx] = k_idx[:, 0:d_idx]` (contiguous, 128-aligned!)
    - `hi[:, hn+d_idx:w_pad] = 0`
  """
  _require(
      k_nope.ndim == 2 and k_rope.ndim == 2,
      "pack_aligned_split_padded expects 2D k_nope and k_rope.",
  )
  s, d_nope = k_nope.shape
  d_rope = k_rope.shape[1]
  _require(
      k_rope.shape[0] == s,
      f"Sequence length mismatch: k_nope={k_nope.shape}, k_rope={k_rope.shape}.",
  )
  if k_idx is not None:
    _require(
        k_idx.ndim == 2 and k_idx.shape[0] == s,
        f"Expected 2D k_idx with S={s}, got {k_idx.shape}.",
    )
    d_idx = k_idx.shape[1]
  else:
    d_idx = 0
  hn = d_nope // 2
  _, w_pad = aligned_split_row_width(d_nope, d_rope, d_idx)

  def _xla_pack(cn_: jax.Array, kr_: jax.Array, ki_: jax.Array | None) -> jax.Array:
    to_u32 = lambda x: jax.lax.bitcast_convert_type(
        x.astype(jnp.bfloat16), jnp.uint16
    ).astype(jnp.uint32)
    lo_parts = [to_u32(cn_[:, :hn]), to_u32(kr_)]
    if w_pad > hn + d_rope:
      lo_parts.append(jnp.zeros((s, w_pad - hn - d_rope), jnp.uint32))
    lo = jnp.concatenate(lo_parts, axis=1)
    hi_parts = [to_u32(cn_[:, hn:])]
    if ki_ is not None:
      hi_parts.append(to_u32(ki_))
    if w_pad > hn + d_idx:
      hi_parts.append(jnp.zeros((s, w_pad - hn - d_idx), jnp.uint32))
    hi = jnp.concatenate(hi_parts, axis=1)
    return lo | (hi << jnp.uint32(16))

  row_bytes = (d_nope + d_rope + d_idx) * 2 + w_pad * 4
  br = next(
      (
          b
          for b in _PACK_BLOCK_ROWS
          if s % b == 0 and b * row_bytes <= _PACK_TILE_MAX_BYTES
      ),
      0,
  )
  if (
      s == 0
      or br == 0
      or d_nope % 256 != 0
      or d_rope % 64 != 0
      or (k_idx is not None and d_idx % 128 != 0)
  ):
    return _xla_pack(k_nope, k_rope, k_idx)

  out_type = jax.ShapeDtypeStruct((s, w_pad), jnp.uint32)
  out_spec = pl.BlockSpec((br, w_pad), lambda i: (i, 0))
  n_steps = s // br

  if k_idx is None:

    def _pallas_no_idx(cn_: jax.Array, kr_: jax.Array) -> jax.Array:
      def _kern(step, c_ref, kpe_ref, out_ref) -> None:
        del step
        cu = jax.lax.bitcast_convert_type(c_ref[...], jnp.uint16).astype(
            jnp.uint32
        )
        ku = jax.lax.bitcast_convert_type(kpe_ref[...], jnp.uint16).astype(
            jnp.uint32
        )
        lo_parts = [cu[:, :hn], ku]
        if w_pad > hn + d_rope:
          lo_parts.append(jnp.zeros((br, w_pad - hn - d_rope), jnp.uint32))
        hi_parts = [cu[:, hn:], jnp.zeros((br, w_pad - hn), jnp.uint32)]
        out_ref[...] = jnp.concatenate(lo_parts, axis=1) | (
            jnp.concatenate(hi_parts, axis=1) << jnp.uint32(16)
        )

      return _launch_pack_kernel(
          _kern,
          (cn_.astype(jnp.bfloat16), kr_.astype(jnp.bfloat16)),
          [
              pl.BlockSpec((br, d_nope), lambda i: (i, 0)),
              pl.BlockSpec((br, d_rope), lambda i: (i, 0)),
          ],
          out_spec,
          out_type,
          n_steps,
      )

    return jax.lax.platform_dependent(
        k_nope,
        k_rope,
        tpu=_pallas_no_idx,
        default=lambda cn_, kr_: _xla_pack(cn_, kr_, None),
    )

  def _pallas_with_idx(
      cn_: jax.Array, kr_: jax.Array, ki_: jax.Array
  ) -> jax.Array:
    def _kern(step, c_ref, kpe_ref, kidx_ref, out_ref) -> None:
      del step
      cu = jax.lax.bitcast_convert_type(c_ref[...], jnp.uint16).astype(
          jnp.uint32
      )
      ku = jax.lax.bitcast_convert_type(kpe_ref[...], jnp.uint16).astype(
          jnp.uint32
      )
      iu = jax.lax.bitcast_convert_type(kidx_ref[...], jnp.uint16).astype(
          jnp.uint32
      )
      lo_parts = [cu[:, :hn], ku]
      if w_pad > hn + d_rope:
        lo_parts.append(jnp.zeros((br, w_pad - hn - d_rope), jnp.uint32))
      hi_parts = [cu[:, hn:], iu]
      if w_pad > hn + d_idx:
        hi_parts.append(jnp.zeros((br, w_pad - hn - d_idx), jnp.uint32))
      out_ref[...] = jnp.concatenate(lo_parts, axis=1) | (
          jnp.concatenate(hi_parts, axis=1) << jnp.uint32(16)
      )

    return _launch_pack_kernel(
        _kern,
        (
            cn_.astype(jnp.bfloat16),
            kr_.astype(jnp.bfloat16),
            ki_.astype(jnp.bfloat16),
        ),
        [
            pl.BlockSpec((br, d_nope), lambda i: (i, 0)),
            pl.BlockSpec((br, d_rope), lambda i: (i, 0)),
            pl.BlockSpec((br, d_idx), lambda i: (i, 0)),
        ],
        out_spec,
        out_type,
        n_steps,
    )

  return jax.lax.platform_dependent(
      k_nope, k_rope, k_idx, tpu=_pallas_with_idx, default=_xla_pack
  )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TrainingMeta:
  """Precomputed chunked metadata and overflow status for one sequence.

  Attributes:
    metas: Per-chunk `UnionMeta` tables (length `num_chunks`).
    overflow: `[num_chunks]` bool array marking chunks exceeding `cap`.
    max_needed: Scalar int32 maximum segment count needed across chunks.
    cap: Explicit static capacity passed to `build_training_meta`, or `None`
      when exact worst-case capacity was sized automatically.
  """

  metas: tuple[training_meta.UnionMeta, ...]
  overflow: jax.Array
  max_needed: jax.Array
  cap: int | None = dataclasses.field(default=None, metadata={"static": True})


def build_training_meta(
    topk_indices: jax.Array,
    num_keys: int,
    *,
    qb: int,
    seg: int,
    num_chunks: int = 1,
    cap: int | None = None,
    use_bitonic: bool = False,
    build_x_keys: bool = False,
    max_unique_keys: int | None = None,
    use_sc_compact: bool = False,
    interpret: bool = False,
) -> TrainingMeta:
  """Builds reusable `TrainingMeta` with explicit non-`checkify` overflow info."""
  metas, overflow, max_needed = build_chunk_metas_fwd(
      topk_indices,
      num_keys,
      qb=qb,
      seg=seg,
      num_chunks=num_chunks,
      cap=cap,
      use_bitonic=use_bitonic,
      build_x_keys=build_x_keys,
      max_unique_keys=max_unique_keys,
      use_sc_compact=use_sc_compact,
      interpret=interpret,
  )
  return TrainingMeta(
      metas=metas, overflow=overflow, max_needed=max_needed, cap=cap
  )


def validate_training_meta(
    meta: TrainingMeta,
    *,
    t: int,
    num_keys: int,
    qb: int,
    seg: int,
    num_chunks: int,
    cap: int | None,
) -> None:
  """Validates a precomputed `TrainingMeta` against caller dimensions."""
  _require(
      qb > 0 and num_chunks >= 1 and t % (qb * num_chunks) == 0,
      f"T ({t}) must be divisible by qb * num_chunks ({qb * num_chunks}).",
  )
  nb_c = (t // qb) // num_chunks
  cap0 = meta.metas[0].num_seg_cap if meta.metas else 0
  _require(
      len(meta.metas) == num_chunks
      and (cap is None or meta.cap == cap)
      and all(
          m.nb == nb_c
          and m.qb == qb
          and m.seg == seg
          and m.num_keys == num_keys
          and m.num_seg_cap == cap0
          and m.num_seg_cap >= nb_c
          for m in meta.metas
      ),
      "Precomputed meta must match (T, num_chunks, qb, seg, num_keys, cap).",
  )


_SC_TILE_SPMEM_WORDS = 131071


def _sc_compact_chunk_meta(
    uk_t: jax.Array,       # [nb_c, nc_t, seg] i32
    um_t: jax.Array,       # [nb_c, nc_t, 1, seg] i32
    c_chunk_idx: jax.Array,  # [cap] i32
    ns: jax.Array,         # [] i32
    scatter: jax.Array,    # [cap, seg] i32
    *,
    num_keys: int,
    build_x_keys: bool,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
  """Compacts active union segments via SparseCore indirect gather (non-vmap)."""
  nb_c, nc_t, seg = uk_t.shape
  cap = c_chunk_idx.shape[0]
  sc = pltpu.get_tpu_info().sparse_core
  assert sc is not None
  lanes = sc.num_lanes
  uk_2d = jax.lax.bitcast_convert_type(
      uk_t.reshape(nb_c * nc_t, seg), jnp.uint32
  )
  um_2d = jax.lax.bitcast_convert_type(
      um_t.reshape(nb_c * nc_t, seg), jnp.uint32
  )
  both = jnp.concatenate([uk_2d, um_2d], axis=1)  # [nb_c * nc_t, 2 * seg] u32
  pad_align = max(lanes * 4, 256)
  pad_c = align_up(cap, pad_align)
  idx_in = (
      c_chunk_idx
      if pad_c == cap
      else jnp.pad(c_chunk_idx, ((0, pad_c - cap),))
  )
  w = 2 * seg
  # Keep double-buffered gather VMEM + index/nv buffers within 512 KiB SPMEM.
  budget = _SC_TILE_SPMEM_WORDS - lanes - 256 - 512
  max_streams = max(1, budget // (2 * lanes * w))
  streams = next(
      s_ for s_ in (4, 2, 1) if s_ <= max_streams and pad_c % (lanes * s_) == 0
  )
  chunk = math.gcd(pad_c, 256)
  gathered = sc_gather(both, idx_in, ns, chunk=chunk, streams=streams)[:cap]
  c_rows = jax.lax.bitcast_convert_type(gathered[:, :seg], jnp.int32)
  c_mem = jax.lax.bitcast_convert_type(gathered[:, seg:], jnp.int32)
  c_real = jnp.arange(cap, dtype=jnp.int32) < ns
  c_live = c_real[:, None] & (c_rows >= 0) & (c_rows < num_keys)
  c_x_rows = jnp.where(c_live, c_rows, scatter).reshape(-1)
  c_x_keys = (
      jnp.where(c_live, c_rows, training_meta.BIG).reshape(-1)
      if build_x_keys
      else None
  )
  c_x_mem = jnp.where(c_real[:, None], c_mem, 0).reshape(cap, 1, seg)
  return c_x_rows, c_x_mem, c_x_keys


def build_chunk_metas_fwd(
    topk_indices: jax.Array,
    num_keys: int,
    *,
    qb: int,
    seg: int,
    num_chunks: int = 1,
    cap: int | None = None,
    use_bitonic: bool = False,
    build_x_keys: bool = False,
    max_unique_keys: int | None = None,
    use_sc_compact: bool = False,
    interpret: bool = False,
) -> tuple[tuple[training_meta.UnionMeta, ...], jax.Array, jax.Array]:
  """Builds per-chunk forward `UnionMeta` tables for one `[T, K]` sequence.

  Computes each chunk's segment table directly from its local ``nb_c`` slice of
  ``ukey`` / ``umem`` (eliminating the global ``[(num_chunks + 1) * cap, seg]``
  gather and ``dynamic_slice`` double-copy), and optionally emits ``x_keys`` in
  the same pass so backward skips a duplicate ``jnp.take``.
  """
  _require(
      topk_indices.ndim == 2,
      f"Expected 2D topk_indices [T, K], got {topk_indices.shape}.",
  )
  t, k = topk_indices.shape
  _require(
      num_chunks >= 1 and t % (qb * num_chunks) == 0,
      f"T ({t}) must be divisible by qb * num_chunks ({qb * num_chunks}).",
  )
  _require(
      seg > 0 and seg % LANES == 0,
      f"seg ({seg}) must be a multiple of 128.",
  )
  nb = t // qb
  nb_c = nb // num_chunks
  ukey, umem, usize = training_meta.union_core_fast(
      topk_indices,
      num_keys,
      qb,
      seg,
      use_bitonic=use_bitonic,
      interpret=interpret,
  )
  nc = ukey.shape[1]
  eff_key_bound = num_keys if max_unique_keys is None else min(num_keys, max_unique_keys)
  max_unique = min(qb * k, eff_key_bound)
  worst_cap = nb_c * max(1, align_up(max_unique, seg) // seg)
  if cap is None:
    cap = max(8, align_up(worst_cap, 8))
  _require(
      cap >= nb_c,
      f"cap ({cap}) must be >= blocks per chunk ({nb_c}).",
  )
  _require(
      4 * cap * 4 <= MAX_SCALAR_PREFETCH_BYTES,
      f"cap ({cap}) exceeds SMEM scalar prefetch budget; use more chunks.",
  )
  nseg_full = jnp.maximum((usize + seg - 1) // seg, 1).astype(jnp.int32)
  need_per_chunk = jnp.sum(nseg_full.reshape(num_chunks, nb_c), axis=1)
  overflow = need_per_chunk > cap
  max_needed = jnp.max(need_per_chunk).astype(jnp.int32)

  ext = (nseg_full - 1).reshape(num_chunks, nb_c)
  kept = jnp.clip((cap - nb_c) - (jnp.cumsum(ext, axis=1) - ext), 0, ext)
  nseg_chunks = (1 + kept).astype(jnp.int32)  # [num_chunks, nb_c]

  scatter = (
      jnp.arange(cap * seg, dtype=jnp.int32).reshape(cap, seg)
      * _PAD_SCATTER_PRIME
  ) % num_keys
  c_ids = jnp.arange(cap, dtype=jnp.int32)

  # Trim the 2 trailing BIG-padded spare segments during table gather;
  # UnionMeta.ukey retains the original `nc` shape for downstream callers.
  # Keep per-chunk emission (no cross-chunk vmap barrier) so XLA can overlap
  # chunk ci's metadata gathers with chunk ci-1's SC/TC execution.
  has_spare = nc > 2
  can_sc_compact = (
      use_sc_compact
      and not interpret
      and has_sparse_core()
      and (seg % LANES == 0)
  )
  metas = []
  for ci in range(num_chunks):
    b0 = ci * nb_c
    nseg_c = nseg_chunks[ci]
    cum_c = jnp.cumsum(nseg_c)
    first_c = (cum_c - nseg_c).astype(jnp.int32)
    ns = jnp.minimum(cum_c[-1], cap).astype(jnp.int32)
    c_real = c_ids < ns
    ss_method = "compare_all" if (nb_c * cap <= 4 * 1024 * 1024) else "scan"
    c_grp_raw = jnp.minimum(
        jnp.searchsorted(cum_c, c_ids, side="right", method=ss_method),
        nb_c - 1,
    ).astype(jnp.int32)
    c_grp = jnp.where(c_real, c_grp_raw, nb_c - 1).astype(jnp.int32)
    c_j = jnp.where(c_real, c_ids - first_c[c_grp], 0).astype(jnp.int32)
    c_start = (c_j * seg).astype(jnp.int32)

    ukey_c = ukey[b0 : b0 + nb_c]
    umem_c = umem[b0 : b0 + nb_c]
    uk_t = ukey_c[:, :-2, :] if has_spare else ukey_c
    um_t = umem_c[:, :-2, :, :] if has_spare else umem_c
    nc_t = uk_t.shape[1]
    c_chunk_idx = c_grp * nc_t + c_j
    if can_sc_compact:
      c_x_rows, c_x_mem, c_x_keys = _sc_compact_chunk_meta(
          uk_t,
          um_t,
          c_chunk_idx,
          ns,
          scatter,
          num_keys=num_keys,
          build_x_keys=build_x_keys,
      )
    else:
      c_rows = jnp.take(uk_t.reshape(nb_c * nc_t, seg), c_chunk_idx, axis=0)
      c_mem = jnp.take(um_t.reshape(nb_c * nc_t, 1, seg), c_chunk_idx, axis=0)
      c_live = c_real[:, None] & (c_rows >= 0) & (c_rows < num_keys)
      c_x_rows = jnp.where(c_live, c_rows, scatter).reshape(-1)
      c_x_keys = (
          jnp.where(c_live, c_rows, training_meta.BIG).reshape(-1)
          if build_x_keys
          else None
      )
      c_x_mem = jnp.where(c_real[:, None, None], c_mem, 0)
    metas.append(
        training_meta.UnionMeta(
            ukey=ukey_c,
            seg_group=c_grp,
            seg_start=c_start,
            num_seg=ns,
            x_rows=c_x_rows,
            x_mem=c_x_mem,
            qb=qb,
            seg=seg,
            num_seg_cap=cap,
            num_keys=num_keys,
            x_keys=c_x_keys,
        )
    )
  return tuple(metas), overflow, max_needed


def compute_doc_run_starts(
    k_seg: jax.Array,  # [S] int32
    q_pos: jax.Array,  # [T] int32
) -> jax.Array:
  """Returns the start key index of each query's contiguous document run.

  Uses an O(S) associative cummax over segment-change positions, so it handles
  arbitrary contiguous segment IDs without requiring monotone-increasing IDs
  and avoids any O(NB * K) HBM gather of ``k_seg``.
  """
  s = k_seg.shape[0]
  idx = jnp.arange(s, dtype=jnp.int32)
  if s <= 1:
    return jnp.zeros_like(q_pos, dtype=jnp.int32)
  is_new = jnp.concatenate([jnp.ones((1,), jnp.bool_), k_seg[1:] != k_seg[:-1]])
  run_start = jax.lax.associative_scan(
      jnp.maximum, jnp.where(is_new, idx, jnp.int32(0))
  )
  return run_start[jnp.clip(q_pos.astype(jnp.int32), 0, s - 1)]


def build_block_shared_metas(
    topk_block: jax.Array,   # [NB, K] int32 sorted ascending, -1 invalid tail
    q_pos: jax.Array,        # [T] int32
    q_seg: jax.Array,        # [T] int32
    k_pos: jax.Array | None, # [S] int32 (None => canonical arange(S))
    k_seg: jax.Array,        # [S] int32
    *,
    num_keys: int,
    qb: int,
    seg: int,
    num_chunks: int = 1,
    build_x_keys: bool = True,
    k_pos_is_iota: bool = True,
    doc_start_q: jax.Array | None = None,
) -> tuple[training_meta.UnionMeta, ...]:
  """Constructs zero-union static `UnionMeta` for Block-Shared Top-K (U/K=1.0).

  Pads ``K`` to ``align_up(K, seg)`` with ``-1``, emits static ``segs_per_blk``
  segments per query block, and appends 2 trailing ``BIG`` spare segments on
  ``ukey`` so ``attach_bwd_meta`` retains all live segments.
  """
  _require(
      topk_block.ndim == 2,
      f"Expected 2D topk_block [NB, K], got {topk_block.shape}.",
  )
  nb, k_top = topk_block.shape
  _require(
      num_chunks >= 1 and nb % num_chunks == 0,
      f"NB ({nb}) must be divisible by num_chunks ({num_chunks}).",
  )
  _require(seg > 0 and seg % LANES == 0, f"seg ({seg}) must be a multiple of 128.")
  _require(1 <= qb <= 32, f"qb ({qb}) must be in [1, 32].")
  k_pad = align_up(k_top, seg)
  if k_pad > k_top:
    tb = jnp.pad(
        topk_block.astype(jnp.int32),
        ((0, 0), (0, k_pad - k_top)),
        constant_values=jnp.int32(-1),
    )
  else:
    tb = topk_block.astype(jnp.int32)
  segs_per_blk = k_pad // seg
  nb_c = nb // num_chunks
  cap = nb_c * segs_per_blk

  valid_k = (tb >= 0) & (tb < num_keys)
  qp = q_pos.astype(jnp.int32).reshape(nb, qb)
  mem_all = jnp.zeros((nb, k_pad), dtype=jnp.int32)
  if k_pos_is_iota:
    ds_flat = (
        compute_doc_run_starts(k_seg.astype(jnp.int32), q_pos.astype(jnp.int32))
        if doc_start_q is None
        else doc_start_q.astype(jnp.int32)
    )
    ds = ds_flat.reshape(nb, qb)
    for r in range(qb):
      ok_r = valid_k & (tb <= qp[:, r : r + 1]) & (tb >= ds[:, r : r + 1])
      mem_all = mem_all | jnp.where(ok_r, jnp.int32(1 << r), jnp.int32(0))
  else:
    safe_k = jnp.where(valid_k, tb, jnp.int32(0))
    kp = (
        safe_k
        if k_pos is None
        else k_pos.astype(jnp.int32)[safe_k]
    )
    ks = k_seg.astype(jnp.int32)[safe_k]
    qs = q_seg.astype(jnp.int32).reshape(nb, qb)
    for r in range(qb):
      ok_r = valid_k & (kp <= qp[:, r : r + 1]) & (ks == qs[:, r : r + 1])
      mem_all = mem_all | jnp.where(ok_r, jnp.int32(1 << r), jnp.int32(0))

  scatter = (
      jnp.arange(cap * seg, dtype=jnp.int32).reshape(cap, seg)
      * _PAD_SCATTER_PRIME
  ) % num_keys
  seg_group = jnp.repeat(jnp.arange(nb_c, dtype=jnp.int32), segs_per_blk)
  seg_start = jnp.tile(jnp.arange(segs_per_blk, dtype=jnp.int32) * seg, (nb_c,))
  ns = jnp.asarray(cap, dtype=jnp.int32)
  spare_big = jnp.full((nb_c, 2, seg), training_meta.BIG, dtype=jnp.int32)

  metas = []
  for ci in range(num_chunks):
    b0 = ci * nb_c
    tb_c = tb[b0 : b0 + nb_c]
    vk_c = valid_k[b0 : b0 + nb_c]
    mem_c = mem_all[b0 : b0 + nb_c]
    ukey_live = jnp.where(vk_c, tb_c, jnp.int32(training_meta.BIG)).reshape(
        nb_c, segs_per_blk, seg
    )
    ukey_c = jnp.concatenate([ukey_live, spare_big], axis=1)
    x_rows = jnp.where(
        vk_c.reshape(cap, seg), tb_c.reshape(cap, seg), scatter
    ).reshape(-1)
    x_keys = (
        jnp.where(
            vk_c.reshape(cap, seg),
            tb_c.reshape(cap, seg),
            jnp.int32(training_meta.BIG),
        ).reshape(-1)
        if build_x_keys
        else None
    )
    x_mem = mem_c.reshape(cap, 1, seg)
    metas.append(
        training_meta.UnionMeta(
            ukey=ukey_c,
            seg_group=seg_group,
            seg_start=seg_start,
            num_seg=ns,
            x_rows=x_rows,
            x_mem=x_mem,
            qb=qb,
            seg=seg,
            num_seg_cap=cap,
            num_keys=num_keys,
            x_keys=x_keys,
        )
    )
  return tuple(metas)


# -----------------------------------------------------------------------------
# SparseCore indirect gather (with XLA fallback off-SparseCore).
# -----------------------------------------------------------------------------


def _gather_call(
    kernel: Any,
    x: jax.Array,
    idx: jax.Array,
    n_valid: jax.Array | int,
    out: jax.Array | None,
    *,
    lanes: int,
    mesh: Any,
    compiler_params: pltpu.CompilerParams,
    scratch_types: Sequence[Any],
) -> jax.Array:
  """Launches a SparseCore gather into a fresh or aliased `out` buffer."""
  n_rows, w = idx.shape[0], x.shape[1]
  nv = jnp.broadcast_to(jnp.asarray(n_valid, jnp.int32), (lanes,))
  if out is None:
    return pl.kernel(
        kernel,
        out_type=jax.ShapeDtypeStruct((n_rows, w), x.dtype),
        mesh=mesh,
        compiler_params=compiler_params,
        scratch_types=scratch_types,
        name="sparse_mla_sc_gather",
    )(nv, idx, x)
  _require(
      out.shape == (n_rows, w) and out.dtype == x.dtype,
      f"sc_gather: slot {out.shape} {out.dtype} != ({n_rows}, {w}) {x.dtype}.",
  )
  o_ref = jax.new_ref(out)
  pl.kernel(
      kernel,
      out_type=(),
      mesh=mesh,
      compiler_params=compiler_params,
      scratch_types=scratch_types,
      name="sparse_mla_sc_gather_slot",
  )(nv, idx, x, o_ref)
  return jax.freeze(o_ref)


def sc_gather(
    x: jax.Array,
    idx: jax.Array,
    n_valid: jax.Array | int,
    *,
    chunk: int = 2048,
    streams: int = 4,
    num_sc_cores: int | None = None,
    out: jax.Array | None = None,
    debug_checks: bool = False,
) -> jax.Array:
  """Gathers `out[i] = x[idx[i]]` for `i < n_valid` on TPU SparseCore.

  Uses `streams` (`1..4`) independent indirect gathers in flight per pipeline
  step (more than 4 streams can hang on TPU7x). Chunks are dealt round-robin
  across all SparseCore subcores so dynamic `n_valid` stays load-balanced.

  Args:
    x: `[S, W_pad]` uint32 packed latent table (`W_pad` multiple of 128).
    idx: `[cap_rows]` int32 row indices (`cap_rows` multiple of `chunk`).
    n_valid: Scalar int32 count of active rows to gather.
    chunk: Rows gathered per subcore chunk.
    streams: Number of concurrent indirect gather streams (`1..4`).
    num_sc_cores: Optional cap on SparseCores used (`None` uses all cores).
    out: Optional `[cap_rows, W_pad]` buffer aliased in place.
    debug_checks: Enables Mosaic bounds checks when True.

  Returns:
    `[cap_rows, W_pad]` gathered rows (valid for `i < ceil(n_valid / chunk) *
    chunk`).
  """
  _require(
      1 <= streams <= 4,
      f"sc_gather: streams must be in 1..4 (more hang on TPU7x), got"
      f" {streams}.",
  )
  sc = pltpu.get_tpu_info().sparse_core
  if sc is None:
    raise NotImplementedError("sc_gather requires a TPU with SparseCore.")
  n_rows = idx.shape[0]
  w = x.shape[1]
  _require(
      w > 0 and w % LANES == 0,
      f"sc_gather: row width ({w}) must be a positive multiple of 128.",
  )
  lanes = sc.num_lanes
  if num_sc_cores is not None:
    _require(
        num_sc_cores > 0,
        f"sc_gather: num_sc_cores must be positive, got {num_sc_cores}.",
    )
    cores = min(sc.num_cores, num_sc_cores)
  else:
    cores = sc.num_cores
  nw = cores * sc.num_subcores
  step_rows = lanes * streams
  _require(
      n_rows > 0
      and chunk > 0
      and n_rows % chunk == 0
      and chunk % step_rows == 0,
      f"sc_gather: {n_rows} rows must be divisible by chunk ({chunk}), which"
      f" must be divisible by {lanes} lanes * {streams} streams.",
  )
  mesh = plsc.VectorSubcoreMesh(
      num_cores=cores,
      num_subcores=sc.num_subcores,
      core_axis_name="core",
      subcore_axis_name="subcore",
  )

  if streams == 1:

    def kernel_single(
        # Inputs.
        nv_hbm_ref,   # [lanes] i32           HBM scalar count broadcast
        idx_hbm_ref,  # [cap_rows] i32        HBM gather indices
        x_hbm_ref,    # [S, W_pad] u32        HBM packed latent table
        # Outputs.
        o_hbm_ref,    # [cap_rows, W_pad] u32 HBM staged rows
        # Scratch.
        nv_vmem_ref,  # [lanes] i32           VMEM
        idx_vmem_ref,  # [chunk] i32          VMEM
    ) -> None:
      wid = jax.lax.axis_index(("core", "subcore"))
      pltpu.sync_copy(nv_hbm_ref, nv_vmem_ref)
      nv = jnp.minimum(nv_vmem_ref[...][0], n_rows)
      my_chunks = pl.cdiv(jnp.maximum(pl.cdiv(nv, chunk) - wid, 0), nw)

      @pl.loop(0, my_chunks)
      def _(k):
        row0 = (k * nw + wid) * chunk
        pltpu.sync_copy(idx_hbm_ref.at[pl.ds(row0, chunk)], idx_vmem_ref)

        @functools.partial(
            pltpu.emit_pipeline,
            grid=(chunk // lanes,),
            in_specs=pl.BlockSpec(
                (pl.Indirect(lanes), w),
                lambda i: (idx_vmem_ref[pl.ds(i * lanes, lanes)], 0),
            ),
            out_specs=(),
            _explicit_indices=True,
        )
        def pipe(step, g_vmem_ref):
          (i,) = step.index
          pltpu.sync_copy(
              g_vmem_ref, o_hbm_ref.at[pl.ds(row0 + i * lanes, lanes), :]
          )

        pipe(x_hbm_ref)

    return _gather_call(
        kernel_single,
        x,
        idx,
        n_valid,
        out,
        lanes=lanes,
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=not debug_checks
        ),
        scratch_types=[
            pltpu.VMEM((lanes,), jnp.int32),
            pltpu.VMEM((chunk,), jnp.int32),
        ],
    )

  def kernel_multi(
      # Inputs.
      nv_hbm_ref,   # [lanes] i32           HBM scalar count broadcast
      idx_hbm_ref,  # [cap_rows] i32        HBM gather indices
      x_hbm_ref,    # [S, W_pad] u32        HBM packed latent table
      # Outputs.
      o_hbm_ref,    # [cap_rows, W_pad] u32 HBM staged rows
      # Scratch.
      nv_vmem_ref,  # [lanes] i32           VMEM
      idx_vmem_ref,  # [chunk] i32          VMEM
      dma_sem,      # [streams] DMA semaphores
  ) -> None:
    wid = jax.lax.axis_index(("core", "subcore"))
    pltpu.sync_copy(nv_hbm_ref, nv_vmem_ref)
    nv = jnp.minimum(nv_vmem_ref[...][0], n_rows)
    my_chunks = pl.cdiv(jnp.maximum(pl.cdiv(nv, chunk) - wid, 0), nw)

    @pl.loop(0, my_chunks)
    def _(k):
      row0 = (k * nw + wid) * chunk
      pltpu.sync_copy(idx_hbm_ref.at[pl.ds(row0, chunk)], idx_vmem_ref)

      def body(step, *g_vmem_refs):
        (r,) = step.index
        copies = []
        for s_i in range(streams):
          cp = pltpu.make_async_copy(
              g_vmem_refs[s_i],
              o_hbm_ref.at[pl.ds(row0 + r * step_rows + s_i * lanes, lanes), :],
              dma_sem.at[s_i],
          )
          cp.start()
          copies.append(cp)
        for cp in copies:
          cp.wait()

      specs = tuple(
          pl.BlockSpec(
              (pl.Indirect(lanes), w),
              lambda r, s_i=s_i: (
                  idx_vmem_ref[pl.ds(r * step_rows + s_i * lanes, lanes)],
                  0,
              ),
          )
          for s_i in range(streams)
      )
      pltpu.emit_pipeline(
          body,
          grid=(chunk // step_rows,),
          in_specs=specs,
          out_specs=(),
          _explicit_indices=True,
      )(*([x_hbm_ref] * streams))

  return _gather_call(
      kernel_multi,
      x,
      idx,
      n_valid,
      out,
      lanes=lanes,
      mesh=mesh,
      compiler_params=pltpu.CompilerParams(
          disable_bounds_checks=not debug_checks
      ),
      scratch_types=[
          pltpu.VMEM((lanes,), jnp.int32),
          pltpu.VMEM((chunk,), jnp.int32),
          pltpu.SemaphoreType.DMA((streams,)),
      ],
  )


def stage_latent_rows(
    packed_lat: jax.Array,
    rows_idx: jax.Array,
    n_valid: jax.Array | int,
    *,
    gather_chunk: int = 2048,
    gather_streams: int = 4,
    num_sc_cores: int | None = None,
    out: jax.Array | None = None,
    use_sparse_core: bool | None = None,
    debug_checks: bool = False,
) -> jax.Array:
  """Stages packed latent rows via SparseCore when available, else XLA take.

  Args:
    packed_lat: `[S, W_pad]` uint32 packed latent table.
    rows_idx: `[cap_rows]` int32 row indices in segment order.
    n_valid: Scalar int32 count of active rows to gather.
    gather_chunk: Rows gathered per SparseCore subcore chunk.
    gather_streams: Number of concurrent indirect gather streams (`1..4`).
    num_sc_cores: Optional cap on SparseCores used (`None` uses all cores).
    out: Optional `[cap_rows, W_pad]` rotating slot buffer aliased in place.
    use_sparse_core: Optional override forcing SparseCore (`True`) or XLA
      (`False`); `None` auto-detects SparseCore availability.
    debug_checks: Enables Mosaic bounds checks when True.

  Returns:
    `[cap_rows, W_pad]` uint32 staged rows.
  """
  explicit_sc = bool(use_sparse_core)
  use_sc = has_sparse_core() if use_sparse_core is None else use_sparse_core
  if use_sc:
    sc = None
    if pltpu.is_tpu_device():
      try:
        sc = pltpu.get_tpu_info().sparse_core
      except ValueError:
        sc = None
    if sc is None:
      if explicit_sc:
        raise NotImplementedError(
            "stage_latent_rows: SparseCore is unavailable on this device."
        )
    else:
      n_rows = rows_idx.shape[0]
      step_rows = sc.num_lanes * gather_streams
      chunk = math.gcd(n_rows, gather_chunk)
      if chunk > 0 and chunk % step_rows == 0:
        return sc_gather(
            packed_lat,
            rows_idx,
            n_valid,
            chunk=chunk,
            streams=gather_streams,
            num_sc_cores=num_sc_cores,
            out=out,
            debug_checks=debug_checks,
        )
      raise ValueError(
          f"stage_latent_rows: gcd(n_rows={n_rows},"
          f" gather_chunk={gather_chunk})={chunk} must be a positive"
          f" multiple of {step_rows} ({sc.num_lanes} lanes *"
          f" {gather_streams} streams)."
      )
  if out is not None:
    rows_idx = after(rows_idx, out)
  return jnp.take(packed_lat, rows_idx, axis=0)


# -----------------------------------------------------------------------------
# TensorCore streaming forward kernel over staged latent rows.
# -----------------------------------------------------------------------------


def _init_ml_log2(sink: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Initializes log2-space online-softmax `(m0, l0)` with NaN safety."""
  sink_log2 = sink * jnp.float32(_LOG2E)
  m0 = jnp.maximum(sink_log2, jnp.float32(_M_FLOOR_LOG2))
  sink_finite = jnp.isfinite(sink)
  l0 = jnp.where(
      sink_finite, jnp.exp2(jnp.where(sink_finite, sink_log2 - m0, 0.0)), 0.0
  )
  return m0, l0


def _finish_log2(
    acc: jax.Array, l: jax.Array, m_log2: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Normalizes log2-space `(acc, l, m_log2)` -> `(out_f32, lse_f32)`."""
  pos = l > 0.0
  l_safe = jnp.where(pos, l, 1.0)
  out = jnp.where(pos, acc / l_safe, 0.0)
  lse = jnp.where(
      pos, m_log2 * jnp.float32(_LN2) + jnp.log(l_safe), jnp.float32(M_FLOOR)
  )
  return out, lse


def mask_bias(bits_row: jax.Array, qb: int, seg: int) -> jax.Array:
  """Converts `(1, SEG)` membership bitmasks into `(QB, SEG)` 0 / -inf bias."""
  r = jax.lax.broadcasted_iota(jnp.int32, (qb, seg), 0)
  shifted = jnp.right_shift(jnp.broadcast_to(bits_row, (qb, seg)), r)
  sel = jnp.bitwise_and(shifted, 1) == 1
  return jnp.where(sel, 0.0, NEG_INF).astype(jnp.float32)


def add_bias(z: jax.Array, bias: jax.Array, heads: int) -> jax.Array:
  """Adds `(QB, SEG)` per-query bias broadcast across `heads` to `(M, SEG)`."""
  m_rows, seg = z.shape
  qb = m_rows // heads
  return (z.reshape(qb, heads, seg) + bias[:, None, :]).reshape(m_rows, seg)


def unpack_u32_pair_vmem(
    w: jax.Array, *, use_unpack_elem: bool = False
) -> tuple[jax.Array, jax.Array]:
  """Unpacks `(..., W)` u32 into `(lo_bf16, hi_bf16)` without concatenating.

  Uses Mosaic TPU `pltpu.unpack_elementwise` when `use_unpack_elem=True` on
  TPU (eliminating shift/mask VPU pressure), and falls back to bit-identical
  shift/mask in CPU interpret mode.
  """
  if use_unpack_elem and hasattr(pltpu, "unpack_elementwise"):
    lo = pltpu.unpack_elementwise(
        w, index=0, packed_dtype=jnp.bfloat16, unpacked_dtype=jnp.float32
    ).astype(jnp.bfloat16)
    hi = pltpu.unpack_elementwise(
        w, index=1, packed_dtype=jnp.bfloat16, unpacked_dtype=jnp.float32
    ).astype(jnp.bfloat16)
    return lo, hi
  lo = jax.lax.bitcast_convert_type(
      jnp.left_shift(w, jnp.uint32(16)), jnp.float32
  ).astype(jnp.bfloat16)
  hi = jax.lax.bitcast_convert_type(
      jnp.bitwise_and(w, jnp.uint32(0xFFFF0000)), jnp.float32
  ).astype(jnp.bfloat16)
  return lo, hi


def unpack_latent_tile(
    rows_vmem: jax.Array, d_nope: int, d_rope: int = 0
) -> jax.Array:
  """Unpacks `(SEG, W_pad)` uint32 rows into `(SEG, D_nope + D_rope)` bf16."""
  half_nope = d_nope // 2
  half_rope = d_rope // 2
  w_used = half_nope + half_rope
  w = rows_vmem[:, :w_used]
  lo = jax.lax.bitcast_convert_type(
      jnp.left_shift(w, jnp.uint32(16)), jnp.float32
  ).astype(jnp.bfloat16)
  hi = jax.lax.bitcast_convert_type(
      jnp.bitwise_and(w, jnp.uint32(0xFFFF0000)), jnp.float32
  ).astype(jnp.bfloat16)
  if d_rope == 0:
    return jnp.concatenate([lo, hi], axis=1)
  c_lo = lo[:, :half_nope]
  c_hi = hi[:, :half_nope]
  k_pe = jnp.concatenate([lo[:, half_nope:], hi[:, half_nope:]], axis=1)
  return jnp.concatenate([c_lo, c_hi, k_pe], axis=1)


def unpack_latent_split_tile(
    rows_vmem: jax.Array, d_nope: int, d_rope: int
) -> tuple[jax.Array, jax.Array]:
  """Unpacks `(SEG, W_pad)` uint32 rows into `(lat_nope, lat_rope)` bf16."""
  half_nope = d_nope // 2
  half_rope = d_rope // 2
  w_used = half_nope + half_rope
  w = rows_vmem[:, :w_used]
  lo = jax.lax.bitcast_convert_type(
      jnp.left_shift(w, jnp.uint32(16)), jnp.float32
  ).astype(jnp.bfloat16)
  hi = jax.lax.bitcast_convert_type(
      jnp.bitwise_and(w, jnp.uint32(0xFFFF0000)), jnp.float32
  ).astype(jnp.bfloat16)
  lat_nope = jnp.concatenate([lo[:, :half_nope], hi[:, :half_nope]], axis=1)
  lat_rope = jnp.concatenate([lo[:, half_nope:], hi[:, half_nope:]], axis=1)
  return lat_nope, lat_rope


def unpack_latent_with_indexer_tile(
    rows_vmem: jax.Array, d_nope: int, d_rope: int, d_idx: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Unpacks `(SEG, W_pad)` uint32 rows into `(lat_nope, lat_rope, k_idx)` bf16."""
  hn = d_nope // 2
  hr = d_rope // 2
  hi_idx = d_idx // 2
  hnr = hn + hr
  w_used = hnr + hi_idx
  w = rows_vmem[:, :w_used]
  lo = jax.lax.bitcast_convert_type(
      jnp.left_shift(w, jnp.uint32(16)), jnp.float32
  ).astype(jnp.bfloat16)
  hi = jax.lax.bitcast_convert_type(
      jnp.bitwise_and(w, jnp.uint32(0xFFFF0000)), jnp.float32
  ).astype(jnp.bfloat16)
  lat_nope = jnp.concatenate([lo[:, :hn], hi[:, :hn]], axis=1)
  lat_rope = jnp.concatenate([lo[:, hn:hnr], hi[:, hn:hnr]], axis=1)
  k_idx = jnp.concatenate([lo[:, hnr:w_used], hi[:, hnr:w_used]], axis=1)
  return lat_nope, lat_rope, k_idx


def q_tile(qc_ref: Any, qpe_ref: Any, qsplit: bool) -> jax.Array:
  """Returns `(M, D_tot)` bf16 query tile, joining split q in VMEM."""
  if qsplit:
    return jnp.concatenate([qc_ref[0], qpe_ref[0]], axis=1).astype(jnp.bfloat16)
  return qc_ref[0].astype(jnp.bfloat16)


def pack_q_rope_cos_sin(
    q_rope_cos: jax.Array,
    q_rope_sin: jax.Array,
    nb: int,
    qb: int,
) -> jax.Array:
  """Packs `[T, D_rope]` f32 `(cos, sin)` tables into `[NB, QB, 2*D_rope]`."""
  d_rope = q_rope_cos.shape[-1]
  _require(
      q_rope_cos.shape == q_rope_sin.shape
      and q_rope_cos.ndim == 2
      and q_rope_cos.shape[0] == nb * qb
      and d_rope > 0
      and (2 * d_rope) % LANES == 0,
      f"pack_q_rope_cos_sin: expected two [{nb * qb}, D_rope] arrays with "
      f"(2 * D_rope) % {LANES} == 0, got {q_rope_cos.shape} and"
      f" {q_rope_sin.shape}.",
  )
  cs = jnp.concatenate(
      [q_rope_cos.astype(jnp.float32), q_rope_sin.astype(jnp.float32)],
      axis=-1,
  )
  return cs.reshape(nb, qb, 2 * d_rope)


def _pair_swap_vmem(x: jax.Array) -> jax.Array:
  """Swaps adjacent even/odd lanes `x[..., 2i] <-> x[..., 2i + 1]` via MXU."""
  n = x.shape[-1]
  rows = jax.lax.broadcasted_iota(jnp.int32, (n, n), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (n, n), 1)
  perm = (cols == jnp.bitwise_xor(rows, 1)).astype(x.dtype)
  prec = jax.lax.Precision.HIGHEST if x.dtype == jnp.float32 else None
  return jnp.dot(x, perm, precision=prec, preferred_element_type=jnp.float32)


def apply_complex_rope_vmem(
    x: jax.Array,
    cs_tile: jax.Array,
    qb: int,
    heads: int,
    *,
    inverse: bool = False,
) -> jax.Array:
  """Applies interleaved ComplexRoPE (or its inverse) to `[QB*H, D_rope]` in VMEM."""
  m_rows, d_rope = x.shape
  cs_full = jnp.broadcast_to(
      cs_tile[:, None, :], (qb, heads, 2 * d_rope)
  ).reshape(m_rows, 2 * d_rope)
  cos_full = cs_full[:, :d_rope]
  sin_full = -cs_full[:, d_rope:] if inverse else cs_full[:, d_rope:]
  return x.astype(jnp.float32) * cos_full + _pair_swap_vmem(x) * sin_full


def dot_nt(a: jax.Array, b: jax.Array) -> jax.Array:
  """Computes `a @ b.T` accumulating in float32."""
  return jax.lax.dot_general(
      a, b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
  )


def dot_nn(a: jax.Array, b: jax.Array) -> jax.Array:
  """Computes `a @ b` accumulating in float32."""
  return jax.lax.dot_general(
      a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
  )


def _l2_own_max_log2(
    l2_ref,
    mx_prev: jax.Array,
    mx_new: jax.Array,
    m_new: jax.Array,
    psum: jax.Array,
    z_log2: jax.Array,
) -> None:
  """Updates sink-free softmax sum `l2 = sum exp2(z_log2 - mx)` without underflow."""
  fin = mx_new > NEG_INF
  mx_safe = jnp.where(fin, mx_new, 0.0)
  a2 = jnp.where(mx_prev > NEG_INF, jnp.exp2(mx_prev - mx_safe), 0.0)
  gap = m_new - mx_safe
  max_gap_log2 = _OWN_MAX_GAP * _LOG2E
  big = fin & (gap > max_gap_log2)
  rescale = jnp.where(
      fin & ~big, jnp.exp2(jnp.minimum(gap, max_gap_log2)), 0.0
  )
  l2_ref[...] = a2 * l2_ref[...] + psum * rescale

  @pl.when(jnp.any(big))
  def _():
    exact = jnp.sum(jnp.exp2(z_log2 - mx_safe), axis=1, keepdims=True)
    l2_ref[...] += jnp.where(big, exact, 0.0)


def _fwd_staged_kernel(
    # Scalar-prefetched SMEM inputs.
    ns_smem_ref,    # [1] i32              SMEM active segment count
    grp_smem_ref,   # [cap] i32            SMEM segment -> block index
    # VMEM inputs.
    rows_vmem_ref,  # [SEG, W_pad] u32     VMEM staged latent tile
    mem_vmem_ref,   # [1, SEG] i32         VMEM membership bits
    qc_vmem_ref,    # [1, M, D_q] bf16/f32 VMEM unified q or split q_nope
    qpe_vmem_ref,   # [1, M, D_rope] or dummy [1, 8, 128] VMEM
    sink_vmem_ref,  # [M, 1] f32           VMEM per-row sink logits
    # VMEM outputs.
    o_vmem_ref,     # [1, M, D_nope] out   VMEM output block
    lse_vmem_ref,   # [1, M, NL] f32       VMEM [lse, max] or [lse, max, lse_ns]
    # Scratch.
    m_scratch,      # [M, 1] f32           VMEM running max (log2-space)
    l_scratch,      # [M, 1] f32           VMEM running denominator
    acc_scratch,    # [M, D_nope] f32      VMEM running numerator
    *rest,          # Optional (mx_scratch[, l2_scratch]) when has_sinks
    seg: int,
    heads: int,
    d_nope: int,
    d_rope: int,
    cap: int,
    sm_scale: float,
    row_split: int,
    has_sinks: bool,
    with_lse_ns: bool,
    qsplit: bool,
    cs_vmem_ref: Any = None,
) -> None:
  """Streams staged union segments through TensorCore log2 online softmax."""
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
  mx_scratch = rest[0] if has_sinks else None
  l2_scratch = rest[1] if (has_sinks and with_lse_ns) else None

  @pl.when(first)
  def _():
    if has_sinks:
      assert mx_scratch is not None
      m0, l0 = _init_ml_log2(sink_vmem_ref[...])
      m_scratch[...] = m0
      l_scratch[...] = l0
      mx_scratch[...] = jnp.full(mx_scratch.shape, NEG_INF, jnp.float32)
      if with_lse_ns:
        assert l2_scratch is not None
        l2_scratch[...] = jnp.zeros_like(l2_scratch)
    else:
      m_scratch[...] = jnp.full(m_scratch.shape, _M_FLOOR_LOG2, jnp.float32)
      l_scratch[...] = jnp.zeros_like(l_scratch)
    acc_scratch[...] = jnp.zeros_like(acc_scratch)

  bits = mem_vmem_ref[...]
  full_bias = mask_bias(bits, m_rows // heads, seg)
  sm_scale_log2 = jnp.float32(sm_scale * _LOG2E)

  if qsplit:
    lat_nope, lat_rope = unpack_latent_split_tile(
        rows_vmem_ref[...], d_nope, d_rope
    )
    qc_bf16 = qc_vmem_ref[0].astype(jnp.bfloat16)
    if cs_vmem_ref is not None:
      qpe_bf16 = apply_complex_rope_vmem(
          qpe_vmem_ref[0], cs_vmem_ref[0], m_rows // heads, heads, inverse=False
      ).astype(jnp.bfloat16)
    else:
      qpe_bf16 = qpe_vmem_ref[0].astype(jnp.bfloat16)
  else:
    lat = unpack_latent_tile(rows_vmem_ref[...], d_nope, d_rope)
    lat_nope = lat if d_rope == 0 else lat[:, :d_nope]
    q_bf16 = qc_vmem_ref[0].astype(jnp.bfloat16)

  def update_rows(z: jax.Array, bias: jax.Array, sl: Any) -> None:
    z = add_bias(z * sm_scale_log2, bias, heads)
    m_prev = m_scratch[sl]
    zmax = jnp.max(z, axis=1, keepdims=True)
    m_new = jnp.maximum(m_prev, zmax)
    alpha = jnp.exp2(m_prev - m_new)
    p = jnp.exp2(z - m_new)
    psum = jnp.sum(p, axis=1, keepdims=True)
    l_scratch[sl] = alpha * l_scratch[sl] + psum
    if has_sinks:
      assert mx_scratch is not None
      mx_prev = mx_scratch[sl]
      mx_new = jnp.maximum(mx_prev, zmax)
      mx_scratch[sl] = mx_new
      if with_lse_ns:
        assert l2_scratch is not None
        l2_ref = l2_scratch if sl is ... else l2_scratch.at[sl]
        _l2_own_max_log2(l2_ref, mx_prev, mx_new, m_new, psum, z)
    pv = dot_nn(p.astype(jnp.bfloat16), lat_nope)
    acc_scratch[sl] = alpha * acc_scratch[sl] + pv
    m_scratch[sl] = m_new

  if row_split > 1:
    rg = m_rows // row_split
    qg = rg // heads
    if qsplit:
      zs = [
          dot_nt(qc_bf16[i * rg : (i + 1) * rg], lat_nope)
          + dot_nt(qpe_bf16[i * rg : (i + 1) * rg], lat_rope)
          for i in range(row_split)
      ]
    else:
      zs = [dot_nt(q_bf16[i * rg : (i + 1) * rg], lat) for i in range(row_split)]
    for i in range(row_split):
      update_rows(
          zs[i],
          full_bias[i * qg : (i + 1) * qg],
          slice(i * rg, (i + 1) * rg),
      )
  else:
    if qsplit:
      z0 = dot_nt(qc_bf16, lat_nope) + dot_nt(qpe_bf16, lat_rope)
    else:
      z0 = dot_nt(q_bf16, lat)
    update_rows(z0, full_bias, ...)

  @pl.when(last)
  def _():
    l_val = l_scratch[...]
    m_val = m_scratch[...]
    out_f32, lse = _finish_log2(acc_scratch[...], l_val, m_val)
    o_vmem_ref[0] = out_f32.astype(o_vmem_ref.dtype)
    if has_sinks:
      assert mx_scratch is not None
      mx = mx_scratch[...] * jnp.float32(_LN2)
      if with_lse_ns:
        assert l2_scratch is not None
        l2 = l2_scratch[...]
        lse_ns = jnp.where(
            l2 > 0.0, mx + jnp.log(jnp.where(l2 > 0.0, l2, 1.0)), NEG_INF
        )
        lse_vmem_ref[0] = jnp.concatenate([lse, mx, lse_ns], axis=1)
      else:
        lse_vmem_ref[0] = jnp.concatenate([lse, mx], axis=1)
    else:
      mx = jnp.where(l_val > 0.0, m_val * jnp.float32(_LN2), NEG_INF)
      if with_lse_ns:
        lse_ns = jnp.where(l_val > 0.0, lse, NEG_INF)
        lse_vmem_ref[0] = jnp.concatenate([lse, mx, lse_ns], axis=1)
      else:
        lse_vmem_ref[0] = jnp.concatenate([lse, mx], axis=1)


def _with_extra_inputs(
    gs: pltpu.PrefetchScalarGridSpec, n_extra: int
) -> pltpu.PrefetchScalarGridSpec:
  """Appends `n_extra` untouched `pl.ANY` HBM inputs for in-place aliasing."""
  return pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=gs.num_scalar_prefetch,
      grid=gs.grid,
      in_specs=(
          list(gs.in_specs) + [pl.BlockSpec(memory_space=pl.ANY)] * n_extra
      ),
      out_specs=gs.out_specs,
      scratch_shapes=gs.scratch_shapes,
  )


@overload
def fwd_staged(
    q: jax.Array,
    staged: jax.Array,
    meta: training_meta.UnionMeta,
    *,
    d_nope: int,
    d_rope: int = ...,
    q_rope: jax.Array | None = ...,
    q_rope_cs: jax.Array | None = ...,
    attention_sinks: jax.Array | None = ...,
    sm_scale: float = ...,
    row_split: int = ...,
    with_lse_ns: bool = ...,
    blocked: bool = ...,
    blk_off: int = ...,
    prev: tuple[jax.Array, jax.Array] | None = ...,
    dep: jax.Array | None = ...,
    local_o: bool = ...,
    pass_staged: Literal[False] = ...,
    vmem_limit_bytes: int | None = ...,
    cost_estimate: pl.CostEstimate | None = ...,
    debug_checks: bool = ...,
    interpret: bool = ...,
) -> tuple[jax.Array, jax.Array]:
  ...


@overload
def fwd_staged(
    q: jax.Array,
    staged: jax.Array,
    meta: training_meta.UnionMeta,
    *,
    d_nope: int,
    d_rope: int = ...,
    q_rope: jax.Array | None = ...,
    q_rope_cs: jax.Array | None = ...,
    attention_sinks: jax.Array | None = ...,
    sm_scale: float = ...,
    row_split: int = ...,
    with_lse_ns: bool = ...,
    blocked: bool = ...,
    blk_off: int = ...,
    prev: tuple[jax.Array, jax.Array] | None = ...,
    dep: jax.Array | None = ...,
    local_o: bool = ...,
    pass_staged: Literal[True],
    vmem_limit_bytes: int | None = ...,
    cost_estimate: pl.CostEstimate | None = ...,
    debug_checks: bool = ...,
    interpret: bool = ...,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  ...


def fwd_staged(
    q: jax.Array,
    staged: jax.Array,
    meta: training_meta.UnionMeta,
    *,
    d_nope: int,
    d_rope: int = 0,
    q_rope: jax.Array | None = None,
    q_rope_cs: jax.Array | None = None,
    attention_sinks: jax.Array | None = None,
    sm_scale: float = 1.0,
    row_split: int = 2,
    with_lse_ns: bool = False,
    blocked: bool = False,
    blk_off: int = 0,
    prev: tuple[jax.Array, jax.Array] | None = None,
    dep: jax.Array | None = None,
    local_o: bool = False,
    pass_staged: bool = False,
    vmem_limit_bytes: int | None = None,
    cost_estimate: pl.CostEstimate | None = None,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
  """Runs TensorCore streaming forward on staged `[cap * SEG, W_pad]` rows.

  Args:
    q: `[T, H, D_tot]` (unified) or `[T, H, D_nope]` (with `q_rope` or
      `d_rope=0`), or blocked `[NB, QB * H, ...]` when `blocked=True`.
    staged: `[cap * SEG, W_pad]` uint32 packed latent rows in segment order.
    meta: `UnionMeta` for this query chunk.
    d_nope: Latent KV / output head dimension.
    d_rope: RoPE key head dimension (`0` when `k_rope` is omitted).
    q_rope: Optional `[T, H, D_rope]` (or blocked `[NB, QB * H, D_rope]`) split
      RoPE query.
    attention_sinks: Optional `[H]` per-head sink logits (`None` -> `-inf`).
    sm_scale: Logit scale factor.
    row_split: Number of independent query-row groups (`1` or divisor of `qb`).
    with_lse_ns: If True, appends sink-free `lse_ns` as a 3rd stats lane
      (`[lse, max_logit, lse_ns]`) for KD; otherwise returns `[lse, max_logit]`.
    blocked: Inputs/outputs use block layout `[NB, QB * H, ...]`.
    blk_off: Block index offset inside `prev` when accumulating multiple chunks.
    prev: Optional `(o_buf, lse_buf)` aliased in place for multi-chunk loops.
    pass_staged: If True (`blocked=True`), aliases and returns `staged` as a
      third output to chain rotating gather slots.
    vmem_limit_bytes: Optional VMEM limit override.
    cost_estimate: Optional scheduling `CostEstimate` (defaults to `>= 3 ms`).
    debug_checks: Enables Mosaic bounds checks when True.
    interpret: Runs `pallas_call` in HLO interpret mode off-TPU.

  Returns:
    `(out, stats)` (or `(out, stats, staged)` when `pass_staged=True`).
  """
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  _, w_pad = packed_row_width(d_nope, d_rope)
  _require(
      staged.shape == (cap * seg, w_pad),
      f"Expected staged shape ({cap * seg}, {w_pad}), got {staged.shape}.",
  )
  _require(
      row_split >= 1 and qb % row_split == 0,
      f"row_split ({row_split}) must be positive and divide qb ({qb}).",
  )
  _require(
      d_rope > 0 or q_rope is None,
      "fwd_staged: q_rope requires d_rope > 0.",
  )
  split = q_rope is not None
  has_q_rope_cs = q_rope_cs is not None
  if has_q_rope_cs:
    _require(split, "fwd_staged: q_rope_cs requires split q_rope.")
    _require(
        d_rope > 0 and (2 * d_rope) % LANES == 0,
        f"fwd_staged: q_rope_cs requires (2 * d_rope) % {LANES} == 0, got"
        f" d_rope={d_rope}.",
    )
  if blocked:
    nb, m_rows, _ = q.shape
    h = m_rows // qb
    t = nb * qb
    qa = q
    qb_in = q_rope if split else jnp.zeros((1, 8, LANES), q.dtype)
  else:
    t, h, _ = q.shape
    _require(t % qb == 0, f"T ({t}) must be divisible by qb ({qb}).")
    nb, m_rows = t // qb, qb * h
    qa = q.reshape(nb, m_rows, q.shape[-1])
    qb_in = (
        q_rope.reshape(nb, m_rows, d_rope)
        if split
        else jnp.zeros((1, 8, LANES), q.dtype)
    )
  _require(
      0 <= blk_off and blk_off + meta.nb <= nb,
      f"blk_off ({blk_off}) + meta.nb ({meta.nb}) out of bounds for nb ({nb}).",
  )
  _require(
      (m_rows // row_split) % 8 == 0,
      f"Rows per split ({m_rows // row_split}) must be a multiple of 8.",
  )
  has_sinks = attention_sinks is not None
  if has_sinks:
    assert attention_sinks is not None
    sink_rows = jnp.tile(attention_sinks.astype(jnp.float32), qb).reshape(
        m_rows, 1
    )
    sink_spec = pl.BlockSpec((m_rows, 1), lambda *_: (0, 0))
  else:
    sink_rows = jnp.zeros((8, LANES), dtype=jnp.float32)
    sink_spec = pl.BlockSpec((8, LANES), lambda *_: (0, 0))
  nl = 3 if with_lse_ns else 2
  blk = lambda s, ns, g: (g[s] + blk_off, 0, 0)
  out_blk = (lambda s, ns, g: (g[s], 0, 0)) if local_o else blk
  out_nb = meta.nb if local_o else nb
  _require(not (local_o and prev is not None), "fwd_staged: local_o=True incompatible with prev.")
  stage_spec = pl.BlockSpec((seg, w_pad), lambda s, ns, g: (s, 0))
  q_width = d_nope if split else d_nope + d_rope
  qpe_spec = (
      pl.BlockSpec((1, m_rows, d_rope), blk)
      if split
      else pl.BlockSpec((1, 8, LANES), lambda *_: (0, 0, 0))
  )
  scratch_shapes = [
      pltpu.VMEM((m_rows, 1), jnp.float32),
      pltpu.VMEM((m_rows, 1), jnp.float32),
      pltpu.VMEM((m_rows, d_nope), jnp.float32),
  ]
  if has_sinks:
    scratch_shapes.append(pltpu.VMEM((m_rows, 1), jnp.float32))
    if with_lse_ns:
      scratch_shapes.append(pltpu.VMEM((m_rows, 1), jnp.float32))
  in_specs: list[Any] = [
      stage_spec,
      pl.BlockSpec((None, 1, seg), lambda s, ns, g: (s, 0, 0)),
      pl.BlockSpec((1, m_rows, q_width), blk),
      qpe_spec,
      sink_spec,
  ]
  base_args: list[jax.Array] = [
      meta.num_seg.reshape(1),
      meta.seg_group,
      staged,
      meta.x_mem,
      qa,
      qb_in,
      sink_rows,
  ]
  if has_q_rope_cs:
    assert q_rope_cs is not None
    cs_blk = q_rope_cs if blocked else q_rope_cs.reshape(nb, qb, 2 * d_rope)
    in_specs.append(pl.BlockSpec((1, qb, 2 * d_rope), blk))
    base_args.append(cs_blk)
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NUM_SCALAR_PREFETCH,
      grid=(meta.num_seg,),
      in_specs=in_specs,
      out_specs=[
          pl.BlockSpec((1, m_rows, d_nope), out_blk),
          pl.BlockSpec((1, m_rows, nl), out_blk),
      ],
      scratch_shapes=scratch_shapes,
  )
  kern0: Any = functools.partial(
      _fwd_staged_kernel,
      seg=seg,
      heads=h,
      d_nope=d_nope,
      d_rope=d_rope,
      cap=cap,
      sm_scale=sm_scale,
      row_split=row_split,
      has_sinks=has_sinks,
      with_lse_ns=with_lse_ns,
      qsplit=split,
  )
  extra: tuple[jax.Array, ...] = ()
  aliases: dict[int, int] = {}
  n_base_in = _NUM_SCALAR_PREFETCH + 5
  n_in = _NUM_SCALAR_PREFETCH + len(in_specs)
  if prev is not None:
    grid_spec = _with_extra_inputs(grid_spec, 2)
    if blocked:
      extra = prev
    else:
      extra = (
          prev[0].reshape(nb, m_rows, d_nope),
          prev[1].reshape(nb, m_rows, nl),
      )
    aliases = {n_in: 0, n_in + 1: 1}
  if dep is not None:
    grid_spec = _with_extra_inputs(grid_spec, 1)
    extra = (*extra, dep)

  out_shape = [
      jax.ShapeDtypeStruct((out_nb, m_rows, d_nope), q.dtype),
      jax.ShapeDtypeStruct((out_nb, m_rows, nl), jnp.float32),
  ]
  if pass_staged:
    _require(blocked, "fwd_staged: pass_staged requires blocked=True.")
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=grid_spec.num_scalar_prefetch,
        grid=grid_spec.grid,
        in_specs=grid_spec.in_specs,
        out_specs=list(grid_spec.out_specs)
        + [pl.BlockSpec(memory_space=pl.ANY)],
        scratch_shapes=grid_spec.scratch_shapes,
    )
    aliases = dict(aliases)
    aliases[_NUM_SCALAR_PREFETCH] = 2
    out_shape.append(jax.ShapeDtypeStruct(staged.shape, staged.dtype))

  n_x = len(extra)
  n_p = 1 if pass_staged else 0

  def kern(*refs: Any) -> None:
    cs_ref = refs[n_base_in] if has_q_rope_cs else None
    outs_ = refs[n_in + n_x : n_in + n_x + 2]
    scratch = refs[n_in + n_x + 2 + n_p :]
    kern0(*refs[:n_base_in], *outs_, *scratch, cs_vmem_ref=cs_ref)

  vmem_limit = (
      default_vmem_limit_bytes()
      if vmem_limit_bytes is None
      else vmem_limit_bytes
  )
  eff_cost = (
      estimate_tc_cost(cap, us_per_seg=DEFAULT_FWD_US_PER_SEG)
      if cost_estimate is None
      else cost_estimate
  )
  outs = pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      out_shape=out_shape,
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,),
          vmem_limit_bytes=vmem_limit,
          disable_bounds_checks=not debug_checks,
      ),
      interpret=interpret,
      name="sparse_mla_fwd_staged",
      input_output_aliases=aliases,
      cost_estimate=eff_cost,
  )(*base_args, *extra)
  o_out, lse_out = outs[0], outs[1]
  if pass_staged:
    return o_out, lse_out, outs[2]
  if blocked:
    return o_out, lse_out
  return o_out.reshape(t, h, d_nope), lse_out.reshape(t, h, nl)


def _fwd_staged_block_shared_kernel(
    rows_vmem_ref,    # [n_sub, sub, W_pad] u32
    mem_vmem_ref,     # [n_sub, 1, sub] i32
    qc_vmem_ref,      # [1, M, D_nope] bf16
    qpe_vmem_ref,     # [1, M, D_rope] bf16
    o_vmem_ref,       # [1, M, D_nope] q.dtype
    lse_vmem_ref,     # [1, M, 2] f32
    *,
    n_sub: int,
    sub: int,
    heads: int,
    d_nope: int,
    d_rope: int,
    sm_scale: float,
    cs_vmem_ref: Any = None,
) -> None:
  """PARALLEL block-shared forward kernel (single-pass or unrolled sub-tiles)."""
  m_rows = qc_vmem_ref.shape[1]
  qb = m_rows // heads
  qn_bf16 = qc_vmem_ref[0].astype(jnp.bfloat16)
  if d_rope > 0:
    if cs_vmem_ref is not None:
      qpe_bf16 = apply_complex_rope_vmem(
          qpe_vmem_ref[0], cs_vmem_ref[0], qb, heads, inverse=False
      ).astype(jnp.bfloat16)
    else:
      qpe_bf16 = qpe_vmem_ref[0].astype(jnp.bfloat16)
    q_all = jnp.concatenate([qn_bf16, qpe_bf16], axis=1)
  else:
    q_all = qn_bf16
  sm_scale_log2 = jnp.float32(sm_scale * _LOG2E)

  if n_sub == 1:
    lat_all = unpack_latent_tile(rows_vmem_ref[0], d_nope, d_rope)
    lat_nope = lat_all[:, :d_nope]
    full_bias = mask_bias(mem_vmem_ref[0], qb, sub)
    z = add_bias(dot_nt(q_all, lat_all) * sm_scale_log2, full_bias, heads)
    m_val = jnp.maximum(jnp.max(z, axis=1, keepdims=True), jnp.float32(_M_FLOOR_LOG2))
    p = jnp.exp2(z - m_val)
    l_val = jnp.sum(p, axis=1, keepdims=True)
    acc = dot_nn(p.astype(jnp.bfloat16), lat_nope)
  else:
    m_val = jnp.full((m_rows, 1), _M_FLOOR_LOG2, jnp.float32)
    l_val = jnp.zeros((m_rows, 1), jnp.float32)
    acc = jnp.zeros((m_rows, d_nope), jnp.float32)
    for j in range(n_sub):
      lat_all = unpack_latent_tile(rows_vmem_ref[j], d_nope, d_rope)
      lat_nope = lat_all[:, :d_nope]
      full_bias = mask_bias(mem_vmem_ref[j], qb, sub)
      z = add_bias(dot_nt(q_all, lat_all) * sm_scale_log2, full_bias, heads)
      zmax = jnp.max(z, axis=1, keepdims=True)
      m_new = jnp.maximum(m_val, zmax)
      alpha = jnp.exp2(m_val - m_new)
      p = jnp.exp2(z - m_new)
      l_val = alpha * l_val + jnp.sum(p, axis=1, keepdims=True)
      acc = alpha * acc + dot_nn(p.astype(jnp.bfloat16), lat_nope)
      m_val = m_new

  out_f32, lse = _finish_log2(acc, l_val, m_val)
  max_logit = jnp.where(l_val > 0.0, m_val * jnp.float32(_LN2), jnp.float32(M_FLOOR))
  o_vmem_ref[0] = out_f32.astype(o_vmem_ref.dtype)
  lse_vmem_ref[0] = jnp.concatenate([lse, max_logit], axis=1)


def fwd_staged_block_shared(
    q: jax.Array,
    staged: jax.Array,
    meta: training_meta.UnionMeta,
    *,
    d_nope: int,
    d_rope: int = 0,
    q_rope: jax.Array | None = None,
    q_rope_cs: jax.Array | None = None,
    sm_scale: float = 1.0,
    blk_off: int = 0,
    prev: tuple[jax.Array, jax.Array] | None = None,
    dep: jax.Array | None = None,
    local_o: bool = False,
    pass_staged: bool = False,
    vmem_limit_bytes: int | None = None,
    cost_estimate: pl.CostEstimate | None = None,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
  """PARALLEL block-shared forward kernel over static `[nb_c, K_pad]` staged rows.

  Eliminates `PrefetchScalarGridSpec` scalar-prefetch stalls and `row_split=2`
  fragmentation (1.39x faster on TPU7x at 32K bshare4, hitting EALU roofline).
  """
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  nb_c = meta.nb
  _require(
      cap % nb_c == 0,
      f"fwd_staged_block_shared requires cap ({cap}) divisible by nb_c ({nb_c}).",
  )
  segs_per_blk = cap // nb_c
  k_pad = segs_per_blk * seg
  nb, m_rows, _ = q.shape
  _require(
      0 <= blk_off and blk_off + nb_c <= nb,
      f"fwd_staged_block_shared: blk_off={blk_off}, nb_c={nb_c} out of range for nb={nb}.",
  )
  h = m_rows // qb
  _, w_pad = packed_row_width(d_nope, d_rope)
  _require(
      staged.shape == (cap * seg, w_pad),
      f"Expected staged shape ({cap * seg}, {w_pad}), got {staged.shape}.",
  )
  _require(
      d_rope > 0 or q_rope is None,
      "fwd_staged_block_shared: q_rope requires d_rope > 0.",
  )
  split = q_rope is not None
  _require(split or d_rope == 0, "fwd_staged_block_shared expects split q_rope when d_rope > 0.")
  has_q_rope_cs = q_rope_cs is not None
  if has_q_rope_cs:
    _require(split, "fwd_staged_block_shared: q_rope_cs requires split q_rope.")
    _require(
        d_rope > 0 and (2 * d_rope) % LANES == 0,
        f"fwd_staged_block_shared: q_rope_cs requires (2 * d_rope) % {LANES}"
        f" == 0, got d_rope={d_rope}.",
    )
  qb_in = q_rope if split else jnp.zeros((1, 8, LANES), q.dtype)

  if k_pad <= 2048 and m_rows <= 512:
    sub = k_pad
  elif k_pad % 1024 == 0 and m_rows <= 1024:
    sub = 1024
  else:
    sub = seg
  n_sub = k_pad // sub

  staged_4d = staged.reshape(nb_c, n_sub, sub, w_pad)
  mem_4d = meta.x_mem.reshape(nb_c, n_sub, 1, sub)
  blk = lambda b: (b + blk_off, 0, 0)
  out_blk = (lambda b: (b, 0, 0)) if local_o else blk
  out_nb = nb_c if local_o else nb
  _require(
      not (local_o and prev is not None),
      "fwd_staged_block_shared: local_o=True incompatible with prev.",
  )
  qpe_spec = (
      pl.BlockSpec((1, m_rows, d_rope), blk)
      if split
      else pl.BlockSpec((1, 8, LANES), lambda _: (0, 0, 0))
  )
  in_specs: list[Any] = [
      pl.BlockSpec((None, n_sub, sub, w_pad), lambda b: (b, 0, 0, 0)),
      pl.BlockSpec((None, n_sub, 1, sub), lambda b: (b, 0, 0, 0)),
      pl.BlockSpec((1, m_rows, d_nope), blk),
      qpe_spec,
  ]
  call_args: list[jax.Array] = [staged_4d, mem_4d, q, qb_in]
  if has_q_rope_cs:
    assert q_rope_cs is not None
    in_specs.append(pl.BlockSpec((1, qb, 2 * d_rope), blk))
    call_args.append(q_rope_cs)
  out_specs: list[Any] = [
      pl.BlockSpec((1, m_rows, d_nope), out_blk),
      pl.BlockSpec((1, m_rows, 2), out_blk),
  ]
  out_shape: list[jax.ShapeDtypeStruct] = [
      jax.ShapeDtypeStruct((out_nb, m_rows, d_nope), q.dtype),
      jax.ShapeDtypeStruct((out_nb, m_rows, 2), jnp.float32),
  ]
  n_in = len(in_specs)
  extra: tuple[jax.Array, ...] = ()
  aliases: dict[int, int] = {}
  if prev is not None:
    in_specs.extend([pl.BlockSpec(memory_space=pl.ANY)] * 2)
    extra = prev
    aliases[n_in] = 0
    aliases[n_in + 1] = 1
  if dep is not None:
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    extra = (*extra, dep)
  if pass_staged:
    out_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    out_shape.append(jax.ShapeDtypeStruct(staged_4d.shape, staged_4d.dtype))
    aliases[0] = 2

  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=0,
      grid=(nb_c,),
      in_specs=in_specs,
      out_specs=out_specs,
  )
  n_x = len(extra)
  kern0 = functools.partial(
      _fwd_staged_block_shared_kernel,
      n_sub=n_sub,
      sub=sub,
      heads=h,
      d_nope=d_nope,
      d_rope=d_rope,
      sm_scale=sm_scale,
  )

  def _kern(*refs: Any) -> None:
    cs_ref = refs[4] if has_q_rope_cs else None
    outs_ = refs[n_in + n_x : n_in + n_x + 2]
    kern0(*refs[:4], *outs_, cs_vmem_ref=cs_ref)

  vmem_limit = (
      default_vmem_limit_bytes()
      if vmem_limit_bytes is None
      else vmem_limit_bytes
  )
  eff_cost = (
      estimate_tc_cost(cap, us_per_seg=DEFAULT_FWD_US_PER_SEG)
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
      name="sparse_mla_fwd_staged_block_shared",
      cost_estimate=eff_cost,
  )(*call_args, *extra)
  if pass_staged:
    return outs[0], outs[1], outs[2].reshape(cap * seg, w_pad)
  return outs[0], outs[1]


def sparse_mla_fwd_single(
    q: jax.Array,
    k_nope: jax.Array,
    k_rope: jax.Array | None,
    topk_indices: jax.Array,
    *,
    q_rope: jax.Array | None = None,
    q_rope_cos: jax.Array | None = None,
    q_rope_sin: jax.Array | None = None,
    attention_sinks: jax.Array | None = None,
    sm_scale: float = 1.0,
    qb: int,
    seg: int,
    num_chunks: int = 1,
    cap: int | None = None,
    row_split: int = 2,
    gather_chunk: int = 2048,
    gather_streams: int = 4,
    inflight: int = 2,
    use_gather_slots: bool = True,
    use_bitonic_meta: bool = False,
    use_sc_compact: bool = False,
    use_sparse_core: bool | None = None,
    vmem_limit_bytes: int | None = None,
    meta: TrainingMeta | None = None,
    max_unique_keys: int | None = None,
    check_overflow: bool = True,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
  """Runs chunked SparseMLA forward for one unbatched sequence `[T, H, ...]`.

  Args:
    q: `[T, H, D_tot]` unified query or `[T, H, D_nope]` with split `q_rope`.
    k_nope: `[S, D_nope]` latent KV (also values).
    k_rope: Optional `[S, D_rope]` RoPE keys (`None` sets `D_rope = 0`).
    topk_indices: `[T, K]` int32 selected key indices.
    q_rope: Optional `[T, H, D_rope]` split RoPE query.
    attention_sinks: Optional `[H]` per-head sink logits.
    sm_scale: Logit scale factor.
    qb: Queries per block (`<= 32`).
    seg: Union slots per segment (multiple of 128).
    num_chunks: Number of query chunks dividing `T // qb`.
    cap: Optional static segment capacity per chunk (`None` uses worst-case).
    row_split: Number of query-row groups dividing `qb`.
    gather_chunk: Rows gathered per SparseCore subcore chunk.
    gather_streams: Number of concurrent indirect gather streams (`1..4`).
    inflight: Maximum in-flight gather buffers (`0` disables gating).
    use_gather_slots: Aliases rotating gather buffers when `num_chunks >
      inflight > 0`.
    use_bitonic_meta: Uses Pallas bitonic merge when eligible (requires
      pre-sorted ascending rows with invalid tail).
    use_sparse_core: Optional SparseCore gather override (`None` auto-detects).
    vmem_limit_bytes: Optional VMEM cap override.
    meta: Optional precomputed `TrainingMeta` (reuses union metadata and lets
      callers inspect `meta.overflow` / `meta.max_needed` without `checkify`).
    max_unique_keys: Optional per-block unique key bound (e.g. `S` when packed).
    check_overflow: Emits `checkify.debug_check` when `meta.cap is not None`.
    debug_checks: Enables Mosaic bounds checks when True.
    interpret: Runs Pallas kernels in HLO interpret mode off-TPU.

  Returns:
    `(out [T, H, D_nope], (lse [T, H], max_logit [T, H]))`.
  """
  t, h, _ = q.shape
  s, d_nope = k_nope.shape
  d_rope = 0 if k_rope is None else k_rope.shape[1]
  _require(
      d_rope > 0 or q_rope is None,
      "sparse_mla_fwd_single: q_rope requires k_rope.",
  )
  _require(
      (q_rope_cos is None) == (q_rope_sin is None),
      "sparse_mla_fwd_single: q_rope_cos and q_rope_sin must both be provided"
      " or both None.",
  )
  if meta is None:
    meta = build_training_meta(
        topk_indices,
        s,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        cap=cap,
        use_bitonic=use_bitonic_meta,
        max_unique_keys=max_unique_keys,
        use_sc_compact=use_sc_compact,
        interpret=interpret,
    )
  else:
    validate_training_meta(
        meta, t=t, num_keys=s, qb=qb, seg=seg, num_chunks=num_chunks, cap=cap
    )
  if check_overflow and meta.cap is not None:
    checkify.debug_check(
        ~jnp.any(meta.overflow),
        f"sparse_mla_fwd_single segment capacity overflow: cap={meta.cap},"
        " max_needed={}",
        meta.max_needed,
    )
  metas = meta.metas
  packed_lat = pack_latent_padded(k_nope, k_rope)
  nb = t // qb
  nb_c = nb // len(metas)
  m_rows = qb * h
  q_blk = q.reshape(nb, m_rows, q.shape[-1])
  q_rope_blk = (
      q_rope.reshape(nb, m_rows, d_rope) if q_rope is not None else None
  )
  q_rope_cs_blk = (
      pack_q_rope_cos_sin(q_rope_cos, q_rope_sin, nb, qb)
      if q_rope_cos is not None and q_rope_sin is not None
      else None
  )

  use_slots = bool(use_gather_slots and inflight > 0 and len(metas) > inflight)
  free_stage: dict[int, jax.Array] = {}
  lse_hist: list[jax.Array] = []

  o_buf: jax.Array | None = None
  lse_buf: jax.Array | None = None
  for ci, chunk_meta in enumerate(metas):
    rows_idx = chunk_meta.x_rows
    if not use_slots and inflight > 0 and ci >= inflight:
      rows_idx = after(rows_idx, lse_hist[ci - inflight])
    slot = (
        free_stage.pop(ci - inflight)
        if use_slots and ci >= inflight
        else None
    )
    staged = stage_latent_rows(
        packed_lat,
        rows_idx,
        chunk_meta.num_seg * seg,
        gather_chunk=gather_chunk,
        gather_streams=gather_streams,
        out=slot,
        use_sparse_core=use_sparse_core,
        debug_checks=debug_checks,
    )
    prev = None if (o_buf is None or lse_buf is None) else (o_buf, lse_buf)
    fwd_out = fwd_staged(
        q_blk,
        staged,
        chunk_meta,
        d_nope=d_nope,
        d_rope=d_rope,
        q_rope=q_rope_blk,
        q_rope_cs=q_rope_cs_blk,
        attention_sinks=attention_sinks,
        sm_scale=sm_scale,
        row_split=row_split,
        blocked=True,
        blk_off=ci * nb_c,
        prev=prev,
        pass_staged=use_slots,
        vmem_limit_bytes=vmem_limit_bytes,
        debug_checks=debug_checks,
        interpret=interpret,
    )
    o_buf, lse_buf, *passed = fwd_out
    if use_slots:
      free_stage[ci] = passed[0]
    if not use_slots and inflight > 0:
      blk0 = ci * nb_c
      lse_hist.append(lse_buf[blk0 : blk0 + 1, :1, :1])
  assert o_buf is not None and lse_buf is not None
  out = o_buf.reshape(t, h, d_nope)
  stats = lse_buf.reshape(t, h, 2)
  return out, (
      jax.lax.stop_gradient(stats[..., 0]),
      jax.lax.stop_gradient(stats[..., 1]),
  )


def sparse_mla_fwd_single_wuv_fp8(
    q: jax.Array,
    k_nope: jax.Array,
    k_rope: jax.Array | None,
    topk_indices: jax.Array,
    w_uv: jax.Array,
    quantize_fn: Any,
    *,
    q_rope: jax.Array | None = None,
    q_rope_cos: jax.Array | None = None,
    q_rope_sin: jax.Array | None = None,
    attention_sinks: jax.Array | None = None,
    sm_scale: float = 1.0,
    qb: int,
    seg: int,
    num_chunks: int = 1,
    cap: int | None = None,
    row_split: int = 2,
    gather_chunk: int = 2048,
    gather_streams: int = 4,
    inflight: int = 2,
    use_gather_slots: bool = True,
    use_bitonic_meta: bool = False,
    use_sc_compact: bool = False,
    use_sparse_core: bool | None = None,
    vmem_limit_bytes: int | None = None,
    meta: TrainingMeta | None = None,
    max_unique_keys: int | None = None,
    check_overflow: bool = True,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Chunked SparseMLA forward + fused ``w_uv`` projection + FP8 quantization.

  Never allocates the full-sequence ``[T, H, D_nope]`` latent output in HBM:
  each query chunk computes ``o_c [nb_c, QB*H, D_nope]``, immediately projects
  ``o_bshd_c = einsum("thc,hdc->thd", o_c, w_uv)`` (BF16 operands, FP32
  accumulation), quantizes via ``quantize_fn`` to ``(o_q_i8, o_scale)``, and
  serializes chunk TC execution with ``after()`` while keeping SparseCore
  gather overlap (``inflight`` rotating slots).

  Returns:
    ``(o_q_i8 [T, H * D_v] int8, o_scale [T, H, 1] f32, lse [T, H] f32)``.
  """
  t, h, _ = q.shape
  s, d_nope = k_nope.shape
  d_rope = 0 if k_rope is None else k_rope.shape[1]
  h_w, d_v, d_c = w_uv.shape
  _require(
      h_w == h and d_c == d_nope,
      f"w_uv shape {w_uv.shape} incompatible with H={h}, D_nope={d_nope}.",
  )
  _require(
      d_rope > 0 or q_rope is None,
      "sparse_mla_fwd_single_wuv_fp8: q_rope requires k_rope.",
  )
  _require(
      (q_rope_cos is None) == (q_rope_sin is None),
      "sparse_mla_fwd_single_wuv_fp8: q_rope_cos and q_rope_sin must both be"
      " provided or both None.",
  )
  if meta is None:
    meta = build_training_meta(
        topk_indices,
        s,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        cap=cap,
        use_bitonic=use_bitonic_meta,
        max_unique_keys=max_unique_keys,
        use_sc_compact=use_sc_compact,
        interpret=interpret,
    )
  else:
    validate_training_meta(
        meta, t=t, num_keys=s, qb=qb, seg=seg, num_chunks=num_chunks, cap=cap
    )
  if check_overflow and meta.cap is not None:
    checkify.debug_check(
        ~jnp.any(meta.overflow),
        f"sparse_mla_fwd_single_wuv_fp8 segment capacity overflow: cap={meta.cap},"
        " max_needed={}",
        meta.max_needed,
    )
  metas = meta.metas
  packed_lat = pack_latent_padded(k_nope, k_rope)
  w_uv_bf16 = w_uv.astype(jnp.bfloat16)
  nb = t // qb
  nb_c = nb // len(metas)
  t_c = nb_c * qb
  m_rows = qb * h
  q_blk = q.reshape(nb, m_rows, q.shape[-1])
  q_rope_blk = (
      q_rope.reshape(nb, m_rows, d_rope) if q_rope is not None else None
  )
  q_rope_cs_blk = (
      pack_q_rope_cos_sin(q_rope_cos, q_rope_sin, nb, qb)
      if q_rope_cos is not None and q_rope_sin is not None
      else None
  )

  use_slots = bool(use_gather_slots and inflight > 0 and len(metas) > inflight)
  free_stage: dict[int, jax.Array] = {}
  lse_hist: list[jax.Array] = []
  oq_hist: list[jax.Array] = []
  o_q_chunks: list[jax.Array] = []
  o_scale_chunks: list[jax.Array] = []
  lse_chunks: list[jax.Array] = []
  # Allow 2 chunks of o_c in flight when >=4 chunks so w_uv(ci-1) overlaps with
  # fwd_staged(ci) while capping transient o_latent HBM at 2/num_chunks.
  o_lag = 2 if len(metas) >= 4 else 1

  for ci, chunk_meta in enumerate(metas):
    blk0 = ci * nb_c
    rows_idx = chunk_meta.x_rows
    if not use_slots and inflight > 0 and ci >= inflight:
      rows_idx = after(rows_idx, lse_hist[ci - inflight])
    slot = (
        free_stage.pop(ci - inflight)
        if use_slots and ci >= inflight
        else None
    )
    staged = stage_latent_rows(
        packed_lat,
        rows_idx,
        chunk_meta.num_seg * seg,
        gather_chunk=gather_chunk,
        gather_streams=gather_streams,
        out=slot,
        use_sparse_core=use_sparse_core,
        debug_checks=debug_checks,
    )
    dep_tok = oq_hist[ci - o_lag] if ci >= o_lag else None
    fwd_out = fwd_staged(
        q_blk,
        staged,
        chunk_meta,
        d_nope=d_nope,
        d_rope=d_rope,
        q_rope=q_rope_blk,
        q_rope_cs=q_rope_cs_blk,
        attention_sinks=attention_sinks,
        sm_scale=sm_scale,
        row_split=row_split,
        blocked=True,
        blk_off=blk0,
        prev=None,
        dep=dep_tok,
        local_o=True,
        pass_staged=use_slots,
        vmem_limit_bytes=vmem_limit_bytes,
        debug_checks=debug_checks,
        interpret=interpret,
    )
    o_c, lse_c, *passed = fwd_out
    if use_slots:
      free_stage[ci] = passed[0]
    o_c_3d = o_c.reshape(t_c, h, d_nope).astype(jnp.bfloat16)
    o_bshd_c = jnp.einsum(
        "thc,hdc->thd", o_c_3d, w_uv_bf16, preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    lse_c_2d = lse_c[..., 0].reshape(t_c, h)
    lse_chunks.append(lse_c_2d)
    if quantize_fn is None:
      o_q_chunks.append(o_bshd_c.reshape(t_c, h * d_v))
      oq_tok = o_bshd_c[:1, :1, :1]
    else:
      o_q_c, o_scale_c = quantize_fn(o_bshd_c)
      o_q_chunks.append(o_q_c)
      o_scale_chunks.append(o_scale_c)
      oq_tok = o_scale_c[:1, :1, :1]
    oq_hist.append(oq_tok)
    if not use_slots and inflight > 0:
      lse_hist.append(oq_tok)

  if quantize_fn is None:
    if len(o_q_chunks) == 1:
      return (o_q_chunks[0], jax.lax.stop_gradient(lse_chunks[0]))  # type: ignore[return-value]
    return (
        jnp.concatenate(o_q_chunks, axis=0),
        jax.lax.stop_gradient(jnp.concatenate(lse_chunks, axis=0)),
    )  # type: ignore[return-value]
  if len(o_q_chunks) == 1:
    return (
        o_q_chunks[0],
        o_scale_chunks[0],
        jax.lax.stop_gradient(lse_chunks[0]),
    )
  return (
      jnp.concatenate(o_q_chunks, axis=0),
      jnp.concatenate(o_scale_chunks, axis=0),
      jax.lax.stop_gradient(jnp.concatenate(lse_chunks, axis=0)),
  )
