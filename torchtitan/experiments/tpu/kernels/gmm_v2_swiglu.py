"""TorchTPU Pallas v2 GMM/TGMM fused SwiGLU MoE MLP bridge.

Wraps upstream ``tokamax._src.ops.gmm_v2`` (``gmm_v2`` / ``tgmm_v2`` Mosaic TPU
kernels with packed-group dynamic M tiling, fused ``fuse_act="silu"`` forward,
``gmm_v2_fusible`` / ``tgmm_v2_fusible`` Pallas fuser epilogues/prologues, and
fused ``w13`` weight ``[E, D, 2F]``) behind clean ``pallas.jax_op`` autograd
boundaries.

Forward runs 2 ``gmm_v2`` kernels (``w13+silu`` with optional fused
``row_scale`` epilogue, and ``w2``) without saving ``pre_act`` across layers.
Backward runs 5 grouped matmul kernels:
  1. ``w13`` remat -> ``pre_act [M, 2F]`` (no ``w2`` forward replay),
  2. ``dgrad_w2`` with fused FP32 SwiGLU backward (+ optional ``d_row_scale``)
     epilogue when ``gmm_v2_fusible`` multi-output fusion is available,
  3. ``dgrad_w13``,
  4. ``tgmm_v2(w13)``,
  5. ``tgmm_v2(w2)`` with fused SwiGLU (+ optional ``row_scale``) LHS prologue
     reading ``pre_act`` directly so ``hidden_rf`` is never materialized to HBM.

Backward reads none of forward's intermediate outputs so under scan
rematerialization XLA dead-code-eliminates the replayed forward MLP.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import Any

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.gmm_v2 import gmm_v2 as tokamax_gmm_v2
from tokamax._src.ops.gmm_v2 import tgmm_v2 as tokamax_tgmm_v2
import torch
from torch_tpu._internal import pallas

try:
  from tokamax._src.ops.gmm_v2 import gmm_fuser as tokamax_gmm_fuser
  from tokamax.ops import op_fusion as tokamax_op_fusion

  _HAS_GMM_FUSER = (
      hasattr(tokamax_gmm_fuser, "gmm_v2_fusible")
      and hasattr(tokamax_gmm_fuser, "tgmm_v2_fusible")
  )
  _HAS_MULTI_OUTPUT_FUSER = _HAS_GMM_FUSER and hasattr(
      tokamax_gmm_v2, "FusedOutRefs"
  )
except ImportError:
  tokamax_gmm_fuser = None
  tokamax_op_fusion = None
  _HAS_GMM_FUSER = False
  _HAS_MULTI_OUTPUT_FUSER = False

_TILE_SIZES_HAS_RHS_BUFFER_COUNT = any(
    f.name == "rhs_buffer_count"
    for f in dataclasses.fields(tokamax_gmm_v2.TileSizes)
)


def _is_tpu7x_or_newer() -> bool:
  try:
    return pltpu.get_tpu_info().generation >= 7
  except Exception:  # pylint: disable=broad-exception-caught
    return False


def _get_tpu_alignment(
    size_m: int, dtype: jnp.dtype
) -> tuple[int, int] | None:
  try:
    tpu_info = pltpu.get_tpu_info()
    sublane = min(tpu_info.get_sublane_tiling(dtype), size_m)
    return sublane, tpu_info.num_lanes
  except Exception:  # pylint: disable=broad-exception-caught
    return None


def _make_tile_sizes(
    *,
    tile_m: int,
    tile_k: int,
    tile_n: int,
    bucket_base: int,
    rhs_buffer_count: int | None = None,
) -> tokamax_gmm_v2.TileSizes:
  kwargs: dict[str, int] = dict(
      tile_m=tile_m,
      tile_k=tile_k,
      tile_n=tile_n,
      bucket_base=bucket_base,
  )
  if rhs_buffer_count is not None and _TILE_SIZES_HAS_RHS_BUFFER_COUNT:
    kwargs["rhs_buffer_count"] = rhs_buffer_count
  return tokamax_gmm_v2.TileSizes(**kwargs)


def _divisor_tile(size: int, cap: int, quantum: int = 256) -> int:
  """Largest multiple of ``quantum`` that is <= ``cap`` and divides ``size``.

  Keeps every tile along D exact (no masked partial tile) for hidden sizes such
  as 7168 = 7 * 1024, where the power-of-two caps 4096 / 2048 do not divide.
  Falls back to ``min(cap, size)`` if no multiple of ``quantum`` divides.
  """
  for tile in range(min(cap, size) // quantum * quantum, 0, -quantum):
    if size % tile == 0:
      return tile
  return min(cap, size)


_KERNEL_NAMES = (
    "w13_fwd",
    "w13_remat",
    "w2_fwd",
    "w2_dgrad",
    "w13_dgrad",
    "tgmm_w13",
    "tgmm_w2",
)


def _parse_tile_spec(
    tile_spec: str,
) -> dict[str, tuple[int, int, int, int | None]]:
  """Parses a canonical ``GmmV2SwigluTilings.to_tile_spec()`` string."""
  if not tile_spec:
    return {}
  overrides: dict[str, tuple[int, int, int, int | None]] = {}
  for entry in tile_spec.split(";"):
    if "=" not in entry:
      raise ValueError(f"Malformed gmm_v2 tile_spec entry: {entry!r}")
    name, raw_vals = entry.split("=", 1)
    if name not in _KERNEL_NAMES:
      raise ValueError(
          f"Unknown gmm_v2 tile_spec kernel {name!r}; expected one of"
          f" {_KERNEL_NAMES}"
      )
    if name in overrides:
      raise ValueError(f"Duplicate gmm_v2 tile_spec kernel {name!r}")
    parts = raw_vals.split(",")
    if len(parts) not in (3, 4):
      raise ValueError(
          f"gmm_v2 tile_spec for {name!r} expects 3 or 4 values, got"
          f" {raw_vals!r}"
      )
    try:
      vals = tuple(int(p) for p in parts)
    except ValueError as exc:
      raise ValueError(
          f"gmm_v2 tile_spec for {name!r} requires positive ints, got"
          f" {raw_vals!r}"
      ) from exc
    if any(v <= 0 for v in vals):
      raise ValueError(
          f"gmm_v2 tile_spec for {name!r} requires positive ints, got"
          f" {raw_vals!r}"
      )
    tm, tk, tn = vals[:3]
    rbc = vals[3] if len(vals) == 4 else None
    if rbc is not None and rbc < 2:
      raise ValueError(
          f"gmm_v2 tile_spec for {name!r} rhs_buffer_count must be >= 2, got"
          f" {rbc}"
      )
    overrides[name] = (tm, tk, tn, rbc)
  return overrides


def _resolve_tiles(
    size_m: int, d_model: int, f_dim: int, tile_spec: str = ""
) -> tuple[
    tokamax_gmm_v2.TileSizes | None,
    tokamax_gmm_v2.TileSizes | None,
    tokamax_gmm_v2.TileSizes | None,
    tokamax_gmm_v2.TileSizes | None,
    tokamax_gmm_v2.TileSizes | None,
    tokamax_gmm_v2.TileSizes | None,
    tokamax_gmm_v2.TileSizes | None,
]:
  """Select tuned TPU7x tiles for large MoE shapes, else let Tokamax auto-tile.

  Tuned for Qwen3.8 (D=8192, F=2048), Qwen3.5-397B-A17B (D=4096, F=1024) and
  DeepSeek-V3 (D=7168, F=2048). Tokamax's auto-tiling does not account for the
  fused SwiGLU backward epilogue: at D=4096, F=1024 it picks a w2 dgrad tile
  (1024, 4096, 1024) that needs ~72 MB of TPU7x's 64 MiB VMEM. At F=1024 the w13
  forward/remat tile is (D-tile 2048, 1024) instead of (D-tile 4096, 512).
  Tiles along D use the largest multiple of 256 under the cap that divides D
  (4096 -> 3584, 2048 -> 1792 at D=7168), so D=4096 / 8192 keep their tiles.

  When ``tile_spec`` is non-empty (encoded from ``GmmV2SwigluTilings``), each
  specified kernel override overlays the default tile directly (even outside
  the TPU7x default-heuristic gate). When an override requests
  ``rhs_buffer_count < 3`` on an older Tokamax build that lacks
  ``TileSizes.rhs_buffer_count``, that kernel keeps its 3-buffer-safe default
  tile to avoid VMEM OOM.

  Returns ``(w13_fwd, w13_remat, w2_fwd, w2_dgrad, w13_dgrad, tgmm_w13,
  tgmm_w2)``; all ``None`` to auto-tile.
  """
  if (
      _is_tpu7x_or_newer()
      and size_m >= 768
      and d_model >= 4096
      and d_model % 1024 == 0
      and ((f_dim >= 2048 and f_dim % 2048 == 0) or f_dim == 1024)
  ):
    if f_dim < 2048:
      w13_tk, w13_tn = _divisor_tile(d_model, 2048), 1024
    else:
      w13_tk, w13_tn = _divisor_tile(d_model, 4096), 512
    w13_fwd = _make_tile_sizes(
        tile_m=768,
        tile_k=w13_tk,
        tile_n=w13_tn,
        bucket_base=256,
        rhs_buffer_count=2,
    )
    w13_remat = _make_tile_sizes(
        tile_m=768,
        tile_k=w13_tk,
        tile_n=min(1024, 2 * f_dim),
        bucket_base=256,
        rhs_buffer_count=2,
    )
    w2_fwd = _make_tile_sizes(
        tile_m=768,
        tile_k=min(2048, f_dim),
        tile_n=_divisor_tile(d_model, 2048),
        bucket_base=256,
    )
    # Full-row tile_n=f_dim (up to 2048) lets the fused SwiGLU backward
    # epilogue reduce d_row_scale over all F columns inside VMEM.
    w2_dgrad = _make_tile_sizes(
        tile_m=512,
        tile_k=_divisor_tile(d_model, 2048),
        tile_n=min(2048, f_dim),
        bucket_base=256,
        rhs_buffer_count=2,
    )
    w13_dgrad = _make_tile_sizes(
        tile_m=768,
        tile_k=min(4096, 2 * f_dim),
        tile_n=_divisor_tile(d_model, 1024),
        bucket_base=256,
    )
    # dW13 = x^T @ d[gate | up]: K = D, N = 2F.
    tgmm_w13 = _make_tile_sizes(
        tile_m=768,
        tile_k=_divisor_tile(d_model, 1024),
        tile_n=_divisor_tile(2 * f_dim, 2048),
        bucket_base=256,
    )
    # dW2 = hidden^T @ dout: K = F, N = D.
    tgmm_w2 = _make_tile_sizes(
        tile_m=768,
        tile_k=_divisor_tile(f_dim, 1024),
        tile_n=_divisor_tile(d_model, 2048),
        bucket_base=256,
    )
    defaults: tuple[tokamax_gmm_v2.TileSizes | None, ...] = (
        w13_fwd,
        w13_remat,
        w2_fwd,
        w2_dgrad,
        w13_dgrad,
        tgmm_w13,
        tgmm_w2,
    )
  else:
    # For smaller proxy/test shapes or earlier TPU generations, fall back to
    # Tokamax's built-in VMEM-aware tiling heuristic.
    defaults = (None, None, None, None, None, None, None)

  if not tile_spec:
    return defaults  # type: ignore[return-value]

  overrides = _parse_tile_spec(tile_spec)
  resolved = list(defaults)
  for idx, name in enumerate(_KERNEL_NAMES):
    if name not in overrides:
      continue
    tm, tk, tn, rbc = overrides[name]
    bucket_base = math.gcd(tm, 256)
    if rbc is not None:
      if _TILE_SIZES_HAS_RHS_BUFFER_COUNT:
        resolved[idx] = _make_tile_sizes(
            tile_m=tm,
            tile_k=tk,
            tile_n=tn,
            bucket_base=bucket_base,
            rhs_buffer_count=rbc,
        )
      elif rbc >= 3:
        resolved[idx] = _make_tile_sizes(
            tile_m=tm,
            tile_k=tk,
            tile_n=tn,
            bucket_base=bucket_base,
        )
      # Older Tokamax builds without rhs_buffer_count default to 3 buffers;
      # keep the 3-buffer-safe default tile when an override asks for rbc < 3.
    else:
      resolved[idx] = _make_tile_sizes(
          tile_m=tm,
          tile_k=tk,
          tile_n=tn,
          bucket_base=bucket_base,
      )
  return tuple(resolved)  # type: ignore[return-value]


def _call_gmm_v2(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    tile_info: tokamax_gmm_v2.TileSizes | None,
    preferred_element_type: jnp.dtype,
    fuse_act: str | None = None,
    transpose_rhs: bool = False,
) -> jax.Array:
  kwargs: dict[str, object] = dict(
      preferred_element_type=preferred_element_type,
      fuse_act=fuse_act,
      transpose_rhs=transpose_rhs,
  )
  if tile_info is not None:
    kwargs["tile_info"] = tile_info
  return tokamax_gmm_v2.gmm_v2(lhs, rhs, group_sizes, **kwargs)


def _call_tgmm_v2(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    num_actual_groups: int,
    tile_info: tokamax_gmm_v2.TileSizes | None,
    preferred_element_type: jnp.dtype,
    partial_sum: jax.Array | None = None,
) -> jax.Array:
  kwargs: dict[str, object] = dict(
      preferred_element_type=preferred_element_type,
  )
  if tile_info is not None:
    kwargs["tile_info"] = tile_info
  if partial_sum is not None:
    kwargs["partial_sum"] = partial_sum
  return tokamax_tgmm_v2.tgmm_v2(
      lhs, rhs, group_sizes, num_actual_groups=num_actual_groups, **kwargs
  )


_DEFAULT_TPU7X_VMEM_BYTES = 64 * 1024**2
_TGMM_VMEM_BUDGET_FRACTION = 0.90
_TGMM_PARTIAL_SUM_VMEM_BUDGET_FRACTION = 0.75
_TGMM_LANES = 128


def _get_tpu_vmem_capacity_bytes() -> int | None:
  try:
    return int(pltpu.get_tpu_info().vmem_capacity_bytes)
  except Exception:  # pylint: disable=broad-exception-caught
    return None


def _estimate_tgmm_vmem_bytes(
    tile_m: int,
    tile_k: int,
    tile_n: int,
    *,
    out_dtype: jnp.dtype,
    has_partial_sum: bool,
    lhs_fused_swiglu: bool = False,
    lhs_dtype: jnp.dtype = jnp.bfloat16,
    rhs_dtype: jnp.dtype = jnp.bfloat16,
    acc_dtype: jnp.dtype = jnp.float32,
) -> int:
  """Estimates VMEM bytes for ``tgmm_v2`` using Tokamax's buffer multipliers."""
  acc_bytes = jnp.dtype(acc_dtype).itemsize
  out_bytes = jnp.dtype(out_dtype).itemsize
  lhs_bytes = jnp.dtype(lhs_dtype).itemsize
  rhs_bytes = jnp.dtype(rhs_dtype).itemsize
  num_buffers = 2
  acc = tile_k * tile_n * acc_bytes
  out = num_buffers * tile_k * tile_n * out_bytes
  partial_sum = (num_buffers * tile_k * tile_n * out_bytes) if has_partial_sum else 0
  if lhs_fused_swiglu:
    # Fused SwiGLU LHS prologue reads [tm, 2*tk] pre_act + [tm, 128] f32
    # row_scale; multiplier (num_buffers + 2) mirrors Tokamax's
    # calculate_tgmm_tiling (HBM double-buffer + transposed cache + masked).
    lhs = (
        (num_buffers + 2) * tile_m * (2 * tile_k) * lhs_bytes
        + num_buffers * tile_m * _TGMM_LANES * 4
    )
  else:
    lhs = (num_buffers + 2) * tile_m * tile_k * lhs_bytes
  rhs = (num_buffers + 1) * tile_m * tile_n * rhs_bytes
  return acc + out + partial_sum + lhs + rhs


def _next_smaller_tgmm_tile(
    size: int, cur: int, min_tile: int
) -> int | None:
  """Returns the next smaller 128-aligned tile (preferring exact divisors)."""
  if cur <= min_tile:
    return None
  for quantum in (256, _TGMM_LANES):
    cand = _divisor_tile(size, cur - _TGMM_LANES, quantum=quantum)
    if min_tile <= cand < cur and size % cand == 0 and cand % _TGMM_LANES == 0:
      return cand
  cand = ((cur // 2) // _TGMM_LANES) * _TGMM_LANES
  if min_tile <= cand < cur:
    return cand
  return None


def _fit_tgmm_tile_to_vmem(
    tile: tokamax_gmm_v2.TileSizes | None,
    *,
    size_k: int,
    size_n: int,
    out_dtype: jnp.dtype,
    has_partial_sum: bool,
    lhs_fused_swiglu: bool = False,
    vmem_capacity_bytes: int | None = None,
) -> tokamax_gmm_v2.TileSizes | None:
  """Shrinks TGMM ``tile_n`` / ``tile_k`` along divisors to fit VMEM budget."""
  if tile is None:
    return None
  cap_bytes = (
      vmem_capacity_bytes
      if vmem_capacity_bytes is not None
      else (_get_tpu_vmem_capacity_bytes() or _DEFAULT_TPU7X_VMEM_BYTES)
  )
  # Tokamax compiles with 0.90 * vmem_capacity_bytes; reserve extra headroom
  # (0.75) when partial_sum adds an extra async-copy pipeline & Mosaic scratch.
  budget_fraction = (
      _TGMM_PARTIAL_SUM_VMEM_BUDGET_FRACTION
      if has_partial_sum
      else _TGMM_VMEM_BUDGET_FRACTION
  )
  budget = int(cap_bytes * budget_fraction)
  cur_k = tile.tile_k
  cur_n = tile.tile_n

  def _fits(tk: int, tn: int) -> bool:
    return (
        _estimate_tgmm_vmem_bytes(
            tile.tile_m,
            tk,
            tn,
            out_dtype=out_dtype,
            has_partial_sum=has_partial_sum,
            lhs_fused_swiglu=lhs_fused_swiglu,
        )
        <= budget
    )

  # Prefer keeping MXU columns wide (>= 1024) before shrinking K (>= 512), then
  # shrink further if needed for smaller VMEM capacities.
  for dim, min_bound in (
      ("n", min(1024, size_n)),
      ("k", min(512, size_k)),
      ("n", min(256, size_n)),
      ("k", min(_TGMM_LANES, size_k)),
  ):
    while not _fits(cur_k, cur_n):
      if dim == "n":
        nxt = _next_smaller_tgmm_tile(size_n, cur_n, min_bound)
        if nxt is None:
          break
        cur_n = nxt
      else:
        nxt = _next_smaller_tgmm_tile(size_k, cur_k, min_bound)
        if nxt is None:
          break
        cur_k = nxt

  if not _fits(cur_k, cur_n):
    logging.getLogger(__name__).warning(
        "tgmm_v2 tile %s exceeds %.1f MiB VMEM budget after shrinking"
        " (k=%d, n=%d); falling back to Tokamax auto-tiling.",
        tile,
        budget / 1024**2,
        cur_k,
        cur_n,
    )
    return None
  if cur_k == tile.tile_k and cur_n == tile.tile_n:
    return tile
  return dataclasses.replace(tile, tile_k=cur_k, tile_n=cur_n)


def _cap_partial_sum_tgmm_tiles(
    tgmm_w13: tokamax_gmm_v2.TileSizes | None,
    tgmm_w2: tokamax_gmm_v2.TileSizes | None,
    *,
    w13_out_dtype: jnp.dtype,
    w2_out_dtype: jnp.dtype,
    has_dw13_ps: bool,
    has_dw2_ps: bool,
    d_model: int,
    f_dim: int,
    w2_lhs_fused_swiglu: bool = False,
    vmem_capacity_bytes: int | None = None,
) -> tuple[tokamax_gmm_v2.TileSizes | None, tokamax_gmm_v2.TileSizes | None]:
  """Fits TGMM tiles to VMEM when FP32 output or ``partial_sum`` grows scratch."""
  tgmm_w13 = _fit_tgmm_tile_to_vmem(
      tgmm_w13,
      size_k=d_model,
      size_n=2 * f_dim,
      out_dtype=w13_out_dtype,
      has_partial_sum=has_dw13_ps,
      lhs_fused_swiglu=False,
      vmem_capacity_bytes=vmem_capacity_bytes,
  )
  tgmm_w2 = _fit_tgmm_tile_to_vmem(
      tgmm_w2,
      size_k=f_dim,
      size_n=d_model,
      out_dtype=w2_out_dtype,
      has_partial_sum=has_dw2_ps,
      # tgmm_v2_fusible does not support partial_sum; overflow windows always
      # run plain tgmm_v2 on unfused [tm, tk] hidden.
      lhs_fused_swiglu=w2_lhs_fused_swiglu and not has_dw2_ps,
      vmem_capacity_bytes=vmem_capacity_bytes,
  )
  return tgmm_w13, tgmm_w2


def _call_w13_silu_scaled_fused(
    x: jax.Array,
    w13: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    *,
    tile_info: tokamax_gmm_v2.TileSizes | None,
) -> jax.Array:
  """Runs ``w13 + fuse_act="silu"`` with a fused FP32 ``* row_scale`` epilogue."""
  size_m = x.shape[0]
  f_dim = w13.shape[2] // 2
  alignment = _get_tpu_alignment(size_m, x.dtype)
  if (
      not _HAS_GMM_FUSER
      or alignment is None
      or size_m % alignment[0] != 0
      or f_dim % alignment[1] != 0
  ):
    act_rf = _call_gmm_v2(
        x,
        w13,
        group_sizes,
        fuse_act="silu",
        tile_info=tile_info,
        preferred_element_type=x.dtype,
    )
    return (
        act_rf.astype(jnp.float32) * row_scale.astype(jnp.float32).reshape(-1, 1)
    ).astype(x.dtype)

  scale_m1 = row_scale.astype(jnp.float32).reshape(size_m, 1)
  gmm_kwargs: dict[str, object] = dict(
      fuse_act="silu",
      preferred_element_type=jnp.float32,
  )
  if tile_info is not None:
    gmm_kwargs["tile_info"] = tile_info

  @tokamax_op_fusion.fuse
  def _fused_fwd(x_in, w13_in, gs_in, scale_in):
    act_f32 = tokamax_gmm_fuser.gmm_v2_fusible(
        x_in, w13_in, gs_in, **gmm_kwargs
    )
    return (act_f32 * scale_in).astype(x_in.dtype)

  return _fused_fwd(x, w13, group_sizes, scale_m1)


def _can_fuse_dgrad_w2_swiglu(
    size_m: int,
    f_dim: int,
    dtype: jnp.dtype,
    w2_dgrad_tile: tokamax_gmm_v2.TileSizes | None,
    has_row_scale: bool,
) -> tuple[bool, int]:
  """Returns ``(can_fuse, num_lanes)`` for fused ``dgrad_w2 + SwiGLU bwd``."""
  if not _HAS_MULTI_OUTPUT_FUSER:
    return False, 0
  alignment = _get_tpu_alignment(size_m, dtype)
  if alignment is None:
    return False, 0
  sublane, num_lanes = alignment
  if size_m % sublane != 0 or f_dim % num_lanes != 0:
    return False, 0
  if w2_dgrad_tile is not None:
    if f_dim % w2_dgrad_tile.tile_n != 0:
      return False, 0
    if has_row_scale and w2_dgrad_tile.tile_n != f_dim:
      return False, 0
  else:
    # Auto-tiler keeps tile_n == f_dim for small lane-aligned F (<= 1024); for
    # larger F without an explicit tile, avoid partial-block slice/reduce_sum.
    if f_dim > 1024:
      return False, 0
  return True, num_lanes


def _can_fuse_dw2_prologue(
    size_m: int,
    f_dim: int,
    dtype: jnp.dtype,
    tgmm_tile: tokamax_gmm_v2.TileSizes | None,
) -> bool:
  """Returns whether ``dw2`` can fuse ``pre_act -> hidden_rf`` as LHS prologue."""
  if not _HAS_GMM_FUSER:
    return False
  alignment = _get_tpu_alignment(size_m, dtype)
  if alignment is None:
    return False
  sublane, num_lanes = alignment
  if size_m % sublane != 0 or f_dim % num_lanes != 0:
    return False
  if tgmm_tile is not None:
    return f_dim % tgmm_tile.tile_k == 0
  # Auto-tiler keeps tile_k == f_dim for small lane-aligned F (<= 1024).
  return f_dim <= 1024


def _can_use_bf16_gather_gate(
    x_all_3d: jax.Array, w13: jax.Array, size_m: int
) -> bool:
  """Whether chunk-0 ``w13_fwd`` / ``w13_remat`` can fuse 3D row gather in-kernel."""
  if jax.default_backend() != "tpu":
    return False
  if x_all_3d.ndim != 3 or w13.ndim != 3:
    return False
  if x_all_3d.dtype != jnp.bfloat16 or w13.dtype != jnp.bfloat16:
    return False
  if x_all_3d.shape[-1] != 128:
    return False
  size_k, size_n = w13.shape[1], w13.shape[2]
  if x_all_3d.shape[1] * 128 != size_k:
    return False
  if size_k < 1024 or size_k % 1024 != 0:
    return False
  if size_n % 256 != 0:
    return False
  half_n = size_n // 2
  return size_m >= 32 and size_m % 32 == 0 and half_n >= 256 and half_n % 128 == 0


def _call_bf16_gather_gate_fwd(
    x_all_3d: jax.Array,
    token_ids: jax.Array,
    start: jax.Array | int,
    w13: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    *,
    cap: int,
) -> jax.Array:
  """Calls ``bf16_gather_gate_swiglu_fwd`` with TPU7x-tuned ``pn=256, xb=2, tk=7168, mr=1536, direct_concat``."""
  from torchtitan.experiments.tpu.kernels.bf16_gather_gate_gmm import (  # pylint: disable=g-import-not-at-top
      Bf16GatherGateConfig,
      bf16_gather_gate_swiglu_fwd,
  )

  size_k = w13.shape[1]
  half_n = w13.shape[2] // 2
  pn = 256 if (half_n >= 512 and half_n % 256 == 0) else 128
  use_dsv3_tiles = _is_tpu7x_or_newer() and size_k == 7168 and pn == 256
  cfg = Bf16GatherGateConfig(
      panel_n=pn,
      max_rows=(1536 if (use_dsv3_tiles and cap >= 1536) else 1024),
      w_buffers=2,
      x_buffers=(2 if use_dsv3_tiles else 1),
      tile_k=(7168 if use_dsv3_tiles else 1024),
      row_bucket=256,
      split="min_tail",
      min_tail=512,
      relayout_mode="direct_concat",
      use_1desc_wait=False,
  )
  return bf16_gather_gate_swiglu_fwd(
      x_all_3d,
      token_ids,
      start,
      w13,
      group_sizes,
      row_scale,
      size_m=cap,
      cfg=cfg,
  )


def _call_bf16_gather_gate_remat_and_x(
    x_all_3d: jax.Array,
    token_ids: jax.Array,
    start: jax.Array | int,
    w13: jax.Array,
    group_sizes: jax.Array,
    *,
    cap: int,
) -> tuple[jax.Array, jax.Array]:
  """Calls ``bf16_gather_gate_remat_and_x`` with TPU7x-tuned ``pn=256, mr=1536, tk=7168, greedy, vmem_2d``."""
  from torchtitan.experiments.tpu.kernels.bf16_gather_gate_gmm import (  # pylint: disable=g-import-not-at-top
      Bf16GatherGateConfig,
      bf16_gather_gate_remat_and_x,
  )

  size_k = w13.shape[1]
  half_n = w13.shape[2] // 2
  pn = 256 if (half_n >= 512 and half_n % 256 == 0) else 128
  use_dsv3_tiles = _is_tpu7x_or_newer() and size_k == 7168 and pn == 256 and cap >= 1536
  cfg = Bf16GatherGateConfig(
      panel_n=pn,
      max_rows=(1536 if use_dsv3_tiles else 1024),
      w_buffers=2,
      x_buffers=1,
      tile_k=(7168 if (size_k == 7168 and _is_tpu7x_or_newer()) else 1024),
      row_bucket=256,
      split=("greedy" if use_dsv3_tiles else "min_tail"),
      min_tail=512,
      relayout_mode="vmem_2d",
      use_1desc_wait=True,
      xb1_prefetch_p=1,
  )
  res = bf16_gather_gate_remat_and_x(
      x_all_3d,
      token_ids,
      start,
      w13,
      group_sizes,
      size_m=cap,
      return_x2d=True,
      cfg=cfg,
  )
  assert isinstance(res, tuple)
  return res


def _resolve_bf16_dgrad_tiles(size_m: int, d_model: int, f_dim: int) -> Any:
  """Selects TPU7x-tuned `Bf16DgradTiles` for DeepSeek-V3 W2 dgrad (`D=7168, F=2048`)."""
  if _is_tpu7x_or_newer() and d_model == 7168 and f_dim == 2048 and size_m >= 1024:
    from torchtitan.experiments.tpu.kernels.bf16_bwd_gather import (  # pylint: disable=g-import-not-at-top
        Bf16DgradTiles,
    )

    return Bf16DgradTiles(
        tile_rows=512,
        bucket_rows=256,
        tile_n=1024,
        tile_k=7168,
        stream_w=True,
        prefetch_p=0,
        relayout_step=256,
        swiglu_step=128,
    )
  return None


def _can_use_bf16_gmm_3d_out(
    lhs: jax.Array,
    rhs: jax.Array,
    size_d: int,
    *,
    transpose_rhs: bool,
) -> bool:
  """Whether chunk-0 ``w2_fwd`` / ``w13_dgrad`` can emit 3D ``[M, D//128, 128]`` directly."""
  if jax.default_backend() != "tpu":
    return False
  if lhs.ndim != 2 or rhs.ndim != 3:
    return False
  if lhs.dtype != jnp.bfloat16 or rhs.dtype != jnp.bfloat16:
    return False
  size_m, size_k = lhs.shape
  rhs_k = rhs.shape[2] if transpose_rhs else rhs.shape[1]
  return (
      size_m >= 128
      and size_m % 16 == 0
      and size_k == rhs_k
      and size_k % 128 == 0
      and size_d >= 1024
      and size_d % 1024 == 0
  )


def _gmm_v2_swiglu_bwd_impl(
    dout: jax.Array,
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array | None,
    *,
    tile_spec: str = "",
    dw13_accum: jax.Array | None = None,
    dw2_partial_sum: jax.Array | None = None,
    dw_dtype: jnp.dtype | None = None,
    dx_out_3d: bool = False,
    pre_act_r2f: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  num_groups = w13.shape[0]
  _, w13_remat, _, w2_dgrad, w13_dgrad, tgmm_w13, tgmm_w2 = _resolve_tiles(
      size_m, d_model, f_dim, tile_spec
  )
  w13_out_dtype = w13.dtype if dw_dtype is None else dw_dtype
  w2_out_dtype = w2.dtype if dw_dtype is None else dw_dtype
  fuse_dgrad, num_lanes = _can_fuse_dgrad_w2_swiglu(
      size_m, f_dim, dout.dtype, w2_dgrad, has_row_scale=row_scale is not None
  )
  w2_lhs_fused = (
      dw2_partial_sum is None
      and fuse_dgrad
      and _can_fuse_dw2_prologue(size_m, f_dim, x.dtype, tgmm_w2)
  )
  tgmm_w13, tgmm_w2 = _cap_partial_sum_tgmm_tiles(
      tgmm_w13,
      tgmm_w2,
      w13_out_dtype=w13_out_dtype,
      w2_out_dtype=w2_out_dtype,
      has_dw13_ps=dw13_accum is not None,
      has_dw2_ps=dw2_partial_sum is not None,
      d_model=d_model,
      f_dim=f_dim,
      w2_lhs_fused_swiglu=w2_lhs_fused,
  )

  # 1. Recompute w13 pre-activation [gate | up] (no w2 forward replay).
  if pre_act_r2f is None:
    pre_act_r2f = _call_gmm_v2(
        x,
        w13,
        group_sizes,
        tile_info=w13_remat,
        preferred_element_type=x.dtype,
    )

  # 2. dgrad_w2 + FP32 SwiGLU backward (+ optional row_scale grad).
  fuse_dw2 = w2_lhs_fused and _can_fuse_dw2_prologue(
      size_m, f_dim, x.dtype, tgmm_w2
  )
  scale_m1 = (
      row_scale.astype(jnp.float32).reshape(size_m, 1)
      if row_scale is not None
      else None
  )

  if fuse_dgrad:
    gate_bf16 = pre_act_r2f[:, :f_dim]
    up_bf16 = pre_act_r2f[:, f_dim:]
    dgrad_kwargs: dict[str, object] = dict(
        transpose_rhs=True,
        preferred_element_type=jnp.float32,
    )
    if w2_dgrad is not None:
      dgrad_kwargs["tile_info"] = w2_dgrad

    # Use inline jax.lax.logistic (not @jax.jit-wrapped jax.nn.sigmoid/silu)
    # inside @op_fusion.fuse to avoid the JAX <= 0.12.0 pallas fuser bug.
    if scale_m1 is not None:
      assert row_scale is not None

      @tokamax_op_fusion.fuse
      def _fused_dgrad_scaled(
          dout_in, w2_in, gs_in, gate_in, up_in, scale_in
      ):
        u_f32 = tokamax_gmm_fuser.gmm_v2_fusible(
            dout_in, w2_in, gs_in, **dgrad_kwargs
        )
        g_f32 = gate_in.astype(jnp.float32)
        up_f32 = up_in.astype(jnp.float32)
        sig_g = jax.lax.logistic(g_f32)
        silu_g = g_f32 * sig_g
        act_f32 = silu_g * up_f32
        dot_1d = jnp.sum(u_f32 * act_f32, axis=-1)
        dot_lanes = jax.lax.broadcast_in_dim(
            dot_1d, (size_m, num_lanes), (0,)
        )
        d_act = u_f32 * scale_in
        dsilu_g = sig_g * (1.0 + g_f32 * (1.0 - sig_g))
        d_gate = (d_act * up_f32 * dsilu_g).astype(dout_in.dtype)
        d_up = (d_act * silu_g).astype(dout_in.dtype)
        return d_gate, d_up, dot_lanes

      d_gate, d_up, dot_lanes = _fused_dgrad_scaled(
          dout, w2, group_sizes, gate_bf16, up_bf16, scale_m1
      )
      d_row_scale: jax.Array | None = (
          dot_lanes[:, 0].reshape(row_scale.shape).astype(row_scale.dtype)
      )
    else:

      @tokamax_op_fusion.fuse
      def _fused_dgrad_unscaled(dout_in, w2_in, gs_in, gate_in, up_in):
        u_f32 = tokamax_gmm_fuser.gmm_v2_fusible(
            dout_in, w2_in, gs_in, **dgrad_kwargs
        )
        g_f32 = gate_in.astype(jnp.float32)
        up_f32 = up_in.astype(jnp.float32)
        sig_g = jax.lax.logistic(g_f32)
        silu_g = g_f32 * sig_g
        dsilu_g = sig_g * (1.0 + g_f32 * (1.0 - sig_g))
        d_gate = (u_f32 * up_f32 * dsilu_g).astype(dout_in.dtype)
        d_up = (u_f32 * silu_g).astype(dout_in.dtype)
        return d_gate, d_up

      d_gate, d_up = _fused_dgrad_unscaled(
          dout, w2, group_sizes, gate_bf16, up_bf16
      )
      d_row_scale = None

    dgate_up_r2f = jnp.concatenate([d_gate, d_up], axis=-1)
    hidden_rf = None
  else:
    gate_f32 = pre_act_r2f[:, :f_dim].astype(jnp.float32)
    up_f32 = pre_act_r2f[:, f_dim:].astype(jnp.float32)
    sig_gate = jax.lax.logistic(gate_f32)
    silu_gate = gate_f32 * sig_gate
    act_f32 = silu_gate * up_f32
    if scale_m1 is not None:
      hidden_rf = (act_f32 * scale_m1).astype(x.dtype)
    else:
      hidden_rf = act_f32.astype(x.dtype)

    u_rf = _call_gmm_v2(
        dout,
        w2,
        group_sizes,
        transpose_rhs=True,
        tile_info=w2_dgrad,
        preferred_element_type=dout.dtype,
    )
    u_f32 = u_rf.astype(jnp.float32)
    if scale_m1 is not None:
      assert row_scale is not None
      d_row_scale = (
          jnp.sum(u_f32 * act_f32, axis=-1)
          .reshape(row_scale.shape)
          .astype(row_scale.dtype)
      )
      d_act = u_f32 * scale_m1
    else:
      d_row_scale = None
      d_act = u_f32
    dsilu_gate = sig_gate * (1.0 + gate_f32 * (1.0 - sig_gate))
    d_gate = d_act * up_f32 * dsilu_gate
    d_up = d_act * silu_gate
    dgate_up_r2f = jnp.concatenate([d_gate, d_up], axis=-1).astype(dout.dtype)

  # 3. Fused dgrad_w13 (single kernel for d_gate @ w1^T + d_up @ w3^T).
  if dx_out_3d and _can_use_bf16_gmm_3d_out(
      dgate_up_r2f, w13, d_model, transpose_rhs=True
  ):
    from torchtitan.experiments.tpu.kernels.bf16_gmm_3d_out import (  # pylint: disable=g-import-not-at-top
        bf16_gmm_3d_out,
    )

    dx = bf16_gmm_3d_out(
        dgate_up_r2f, w13, group_sizes, transpose_rhs=True
    )
  else:
    dx = _call_gmm_v2(
        dgate_up_r2f,
        w13,
        group_sizes,
        transpose_rhs=True,
        tile_info=w13_dgrad,
        preferred_element_type=dout.dtype,
    )

  # 4. wgrad_w13 and wgrad_w2 via tgmm_v2.
  # Passing `partial_sum` adds a double-buffered accumulator tile in VMEM;
  # safe at the default tile_n=2048 bf16, while larger tile_n (e.g. 4096) or
  # fp32 accumulation requires capping tile_n accordingly.
  dw13 = _call_tgmm_v2(
      x,
      dgate_up_r2f,
      group_sizes,
      num_actual_groups=num_groups,
      tile_info=tgmm_w13,
      preferred_element_type=w13_out_dtype,
      partial_sum=dw13_accum,
  )

  # tgmm_v2_fusible does not support partial_sum, so chunk 0 uses the fused
  # SwiGLU prologue while overflow windows (dw2_partial_sum != None) accumulate
  # directly in-place via tgmm_v2(..., partial_sum=dw2_partial_sum).
  if fuse_dw2 and hidden_rf is None and dw2_partial_sum is None:
    gate_bf16 = pre_act_r2f[:, :f_dim]
    up_bf16 = pre_act_r2f[:, f_dim:]
    tgmm_kwargs: dict[str, object] = dict(preferred_element_type=w2_out_dtype)
    if tgmm_w2 is not None:
      tgmm_kwargs["tile_info"] = tgmm_w2

    if scale_m1 is not None:

      @tokamax_op_fusion.fuse
      def _fused_dw2_scaled(gate_in, up_in, scale_in, dout_in, gs_in):
        g_f32 = gate_in.astype(jnp.float32)
        up_f32 = up_in.astype(jnp.float32)
        act_f32 = (g_f32 * jax.lax.logistic(g_f32)) * up_f32
        lhs_bf16 = (act_f32 * scale_in).astype(dout_in.dtype)
        return tokamax_gmm_fuser.tgmm_v2_fusible(
            lhs_bf16, dout_in, gs_in, num_groups, **tgmm_kwargs
        )

      dw2 = _fused_dw2_scaled(gate_bf16, up_bf16, scale_m1, dout, group_sizes)
    else:

      @tokamax_op_fusion.fuse
      def _fused_dw2_unscaled(gate_in, up_in, dout_in, gs_in):
        g_f32 = gate_in.astype(jnp.float32)
        up_f32 = up_in.astype(jnp.float32)
        lhs_bf16 = ((g_f32 * jax.lax.logistic(g_f32)) * up_f32).astype(
            dout_in.dtype
        )
        return tokamax_gmm_fuser.tgmm_v2_fusible(
            lhs_bf16, dout_in, gs_in, num_groups, **tgmm_kwargs
        )

      dw2 = _fused_dw2_unscaled(gate_bf16, up_bf16, dout, group_sizes)
  else:
    if hidden_rf is None:
      gate_f32 = pre_act_r2f[:, :f_dim].astype(jnp.float32)
      up_f32 = pre_act_r2f[:, f_dim:].astype(jnp.float32)
      act_f32 = (gate_f32 * jax.lax.logistic(gate_f32)) * up_f32
      hidden_rf = (
          (act_f32 * scale_m1).astype(x.dtype)
          if scale_m1 is not None
          else act_f32.astype(x.dtype)
      )
    dw2 = _call_tgmm_v2(
        hidden_rf,
        dout,
        group_sizes,
        num_actual_groups=num_groups,
        tile_info=tgmm_w2,
        preferred_element_type=w2_out_dtype,
        partial_sum=dw2_partial_sum,
    )

  return dx, dw13, dw2, d_row_scale


@pallas.jax_op("tt_experts::gmm_v2_swiglu_scaled_fwd")
def _gmm_v2_swiglu_scaled_fwd(
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    tile_spec: str,
) -> jax.Array:
  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  w13_fwd, _, w2_fwd, *_ = _resolve_tiles(size_m, d_model, f_dim, tile_spec)
  hidden_rf = _call_w13_silu_scaled_fused(
      x, w13, group_sizes, row_scale, tile_info=w13_fwd
  )
  return _call_gmm_v2(
      hidden_rf,
      w2,
      group_sizes,
      tile_info=w2_fwd,
      preferred_element_type=x.dtype,
  )


@pallas.jax_op("tt_experts::gmm_v2_swiglu_scaled_bwd")
def _gmm_v2_swiglu_scaled_bwd(
    dout: jax.Array,
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    tile_spec: str,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  dx, dw13, dw2, d_row_scale = _gmm_v2_swiglu_bwd_impl(
      dout, x, w13, w2, group_sizes, row_scale, tile_spec=tile_spec
  )
  assert d_row_scale is not None
  return dx, dw13, dw2, d_row_scale


@pallas.jax_op("tt_experts::gmm_v2_swiglu_scaled_bwd_accum")
def _gmm_v2_swiglu_scaled_bwd_accum(
    dout: jax.Array,
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    tile_spec: str,
    dw13_accum: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  dx, dw13, dw2, d_row_scale = _gmm_v2_swiglu_bwd_impl(
      dout,
      x,
      w13,
      w2,
      group_sizes,
      row_scale,
      tile_spec=tile_spec,
      dw13_accum=dw13_accum,
  )
  assert d_row_scale is not None
  return dx, dw13, dw2, d_row_scale


def _setup_scaled_context(ctx, inputs, output):
  del output
  x, w13, w2, group_sizes, row_scale, tile_spec = inputs
  ctx.save_for_backward(x, w13, w2, group_sizes, row_scale)
  ctx.tile_spec = tile_spec


def _scaled_backward(ctx, grad_output):
  x, w13, w2, group_sizes, row_scale = ctx.saved_tensors
  dx, dw13, dw2, d_row_scale = _gmm_v2_swiglu_scaled_bwd(
      grad_output, x, w13, w2, group_sizes, row_scale, ctx.tile_spec
  )
  return dx, dw13, dw2, None, d_row_scale, None


_gmm_v2_swiglu_scaled_fwd.register_autograd(
    _scaled_backward, setup_context=_setup_scaled_context
)


@pallas.jax_op("tt_experts::gmm_v2_swiglu_fwd")
def _gmm_v2_swiglu_fwd(
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    tile_spec: str,
) -> jax.Array:
  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  w13_fwd, _, w2_fwd, *_ = _resolve_tiles(size_m, d_model, f_dim, tile_spec)
  act_rf = _call_gmm_v2(
      x,
      w13,
      group_sizes,
      fuse_act="silu",
      tile_info=w13_fwd,
      preferred_element_type=x.dtype,
  )
  return _call_gmm_v2(
      act_rf,
      w2,
      group_sizes,
      tile_info=w2_fwd,
      preferred_element_type=x.dtype,
  )


@pallas.jax_op("tt_experts::gmm_v2_swiglu_bwd")
def _gmm_v2_swiglu_bwd(
    dout: jax.Array,
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    tile_spec: str,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  dx, dw13, dw2, _ = _gmm_v2_swiglu_bwd_impl(
      dout, x, w13, w2, group_sizes, row_scale=None, tile_spec=tile_spec
  )
  return dx, dw13, dw2


@pallas.jax_op("tt_experts::gmm_v2_swiglu_bwd_accum")
def _gmm_v2_swiglu_bwd_accum(
    dout: jax.Array,
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    tile_spec: str,
    dw13_accum: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  dx, dw13, dw2, _ = _gmm_v2_swiglu_bwd_impl(
      dout,
      x,
      w13,
      w2,
      group_sizes,
      row_scale=None,
      tile_spec=tile_spec,
      dw13_accum=dw13_accum,
  )
  return dx, dw13, dw2


def _setup_unscaled_context(ctx, inputs, output):
  del output
  x, w13, w2, group_sizes, tile_spec = inputs
  ctx.save_for_backward(x, w13, w2, group_sizes)
  ctx.tile_spec = tile_spec


def _unscaled_backward(ctx, grad_output):
  x, w13, w2, group_sizes = ctx.saved_tensors
  dx, dw13, dw2 = _gmm_v2_swiglu_bwd(
      grad_output, x, w13, w2, group_sizes, ctx.tile_spec
  )
  return dx, dw13, dw2, None, None


_gmm_v2_swiglu_fwd.register_autograd(
    _unscaled_backward, setup_context=_setup_unscaled_context
)


@pallas.jax_op("tt_experts::gmm_v2_swiglu_combine_fwd")
def _gmm_v2_swiglu_combine_fwd(
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    token_indices: jax.Array,
    start_count: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    num_out_tokens: int,
    top_k: int,
    reduce_block_size: int,
    tile_spec: str,
) -> jax.Array:
  """Exact FP32-combine forward (`w13+silu+scale -> w2 -> repack -> ragged_gather_reduce_tc`)."""
  from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
      RaggedGatherReduceMetadata,
      _repack_2d_to_3d_valid_tc,
      ragged_gather_reduce_tc,
  )

  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  w13_fwd, _, w2_fwd, *_ = _resolve_tiles(size_m, d_model, f_dim, tile_spec)
  hidden_rf = _call_w13_silu_scaled_fused(
      x, w13, group_sizes, row_scale, tile_info=w13_fwd
  )
  out_2d = _call_gmm_v2(
      hidden_rf,
      w2,
      group_sizes,
      tile_info=w2_fwd,
      preferred_element_type=x.dtype,
  )
  out_3d = _repack_2d_to_3d_valid_tc(out_2d, start_count[1])
  meta = RaggedGatherReduceMetadata(
      src_rows=src_rows,
      tokens=tokens,
      blocks=blocks,
      block_size=reduce_block_size,
      num_indices=token_indices.shape[0],
  )
  return ragged_gather_reduce_tc(
      out_3d, meta, num_out_tokens=num_out_tokens, top_k=top_k
  )


@pallas.jax_op("tt_experts::gmm_v2_swiglu_combine_bwd")
def _gmm_v2_swiglu_combine_bwd(
    grad_y: jax.Array,
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    token_indices: jax.Array,
    start_count: jax.Array,
    tile_spec: str,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Fused BF16 backward: `linear_bwd_dgrad_bf16` + `w13_dgrad` + `tgmm_w13` + plain `tgmm_w2`."""
  from torchtitan.experiments.tpu.kernels.bf16_bwd_gather import (
      linear_bwd_dgrad_bf16,
  )

  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  num_groups = w13.shape[0]
  _, w13_remat, _, _, w13_dgrad, tgmm_w13, tgmm_w2 = _resolve_tiles(
      size_m, d_model, f_dim, tile_spec
  )

  if pre_act_r2f is None:
    pre_act_r2f = _call_gmm_v2(
        x,
        w13,
        group_sizes,
        tile_info=w13_remat,
        preferred_element_type=x.dtype,
    )
  dgate_up_r2f, d_row_scale_m1, hidden_rf, dout_2d = linear_bwd_dgrad_bf16(
      grad_y,
      token_indices,
      start_count[0],
      w2,
      group_sizes,
      pre_act_r2f,
      row_scale,      tiles=_resolve_bf16_dgrad_tiles(size_m, d_model, f_dim),
  )
  dx = _call_gmm_v2(
      dgate_up_r2f,
      w13,
      group_sizes,
      transpose_rhs=True,
      tile_info=w13_dgrad,
      preferred_element_type=grad_y.dtype,
  )
  dw13 = _call_tgmm_v2(
      x,
      dgate_up_r2f,
      group_sizes,
      num_actual_groups=num_groups,
      tile_info=tgmm_w13,
      preferred_element_type=w13.dtype,
  )
  dw2 = _call_tgmm_v2(
      hidden_rf,
      dout_2d,
      group_sizes,
      num_actual_groups=num_groups,
      tile_info=tgmm_w2,
      preferred_element_type=w2.dtype,
  )
  d_row_scale = d_row_scale_m1.reshape(row_scale.shape).astype(row_scale.dtype)
  return dx, dw13, dw2, d_row_scale


def _combine_setup_context(ctx, inputs, output):
  del output
  (
      x,
      w13,
      w2,
      group_sizes,
      row_scale,
      token_indices,
      start_count,
      _src_rows,
      _tokens,
      _blocks,
      _num_out_tokens,
      _top_k,
      _reduce_block_size,
      tile_spec,
  ) = inputs
  ctx.save_for_backward(
      x, w13, w2, group_sizes, row_scale, token_indices, start_count
  )
  ctx.tile_spec = tile_spec


def _combine_backward(ctx, grad_output):
  x, w13, w2, group_sizes, row_scale, token_indices, start_count = (
      ctx.saved_tensors
  )
  dx, dw13, dw2, d_row_scale = _gmm_v2_swiglu_combine_bwd(
      grad_output.bfloat16().contiguous(),
      x,
      w13,
      w2,
      group_sizes,
      row_scale,
      token_indices,
      start_count,
      ctx.tile_spec,
  )
  return (
      dx,
      dw13,
      dw2,
      None,
      d_row_scale,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
      None,
  )


_gmm_v2_swiglu_combine_fwd.register_autograd(
    _combine_backward, setup_context=_combine_setup_context
)


def gmm_v2_swiglu_combine_mlp(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    group_sizes: torch.Tensor,
    row_scale: torch.Tensor,
    *,
    token_indices: torch.Tensor,
    start_count: torch.Tensor,
    src_rows: torch.Tensor,
    tokens: torch.Tensor,
    blocks: torch.Tensor,
    num_out_tokens: int,
    top_k: int,
    reduce_block_size: int,
    tilings: Any = None,
) -> torch.Tensor:
  """Runs exact BF16/FP32-combine forward and fused `linear_bwd_dgrad_bf16` backward."""
  if group_sizes.dtype != torch.int32:
    group_sizes = group_sizes.to(torch.int32)
  tile_spec = (
      tilings.to_tile_spec()
      if hasattr(tilings, "to_tile_spec")
      else (tilings or "")
  )
  return _gmm_v2_swiglu_combine_fwd(
      x,
      w13,
      w2,
      group_sizes,
      row_scale,
      token_indices,
      start_count,
      src_rows,
      tokens,
      blocks,
      num_out_tokens,
      top_k,
      reduce_block_size,
      tile_spec,
  )


def _chunk_group_sizes(
    group_sizes_e: jax.Array, start: jax.Array, num_tokens: jax.Array
) -> jax.Array:
  """Per-local-expert sizes of sorted slots ``[start, start + num_tokens)``."""
  ends = jnp.cumsum(group_sizes_e)
  begins = ends - group_sizes_e
  stop = start + num_tokens
  return (jnp.clip(ends, start, stop) - jnp.clip(begins, start, stop)).astype(
      jnp.int32
  )


def _overflow_window_tables(
    slot_pad: jax.Array,
    group_sizes_e: jax.Array,
    count_total: jax.Array,
    start: jax.Array,
    *,
    start_offset: jax.Array,
    cap: int,
    top_k: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Slots, validity, tokens, group sizes, and valid count of one overflow window."""
  slots = jax.lax.dynamic_slice_in_dim(
      slot_pad, start_offset + start, cap, axis=0
  )
  iota = jnp.arange(cap, dtype=jnp.int32)
  valid = (start + iota) < count_total
  n_valid = jnp.clip(count_total - start, 0, cap).astype(jnp.int32)
  gs = _chunk_group_sizes(group_sizes_e, start, n_valid)
  tok = jnp.where(valid, slots // top_k, 0)
  return slots, valid, tok, gs, n_valid


def _chunk0_row_scales(
    scores_flat_M: jax.Array,
    window_slot_order_cap: jax.Array,
    window_scores_cap: jax.Array,
    count_0: jax.Array,
    *,
    cap: int,
    use_window_scores: bool,
) -> jax.Array:
  if use_window_scores:
    return window_scores_cap.astype(jnp.float32)
  m = scores_flat_M.shape[0]
  if cap == 0 or m == 0:
    return jnp.zeros((cap,), dtype=jnp.float32)
  valid_cap = jnp.arange(cap, dtype=jnp.int32) < count_0
  slot_r = jnp.clip(window_slot_order_cap, 0, m - 1)
  return jnp.where(valid_cap, scores_flat_M.astype(jnp.float32)[slot_r], 0.0)


_MAX_OVERFLOW_TAIL_CAP = 8192


def _resolve_overflow_tail_cap(cap: int, tail_cap: int | None = None) -> int:
  """Bounds overflow ``while_loop`` window rows so peak temp HBM stays low.

  Chunk 0 keeps the full ``cap`` so zero-overflow steps execute 0 loop
  iterations; capping the overflow loop window to 8,192 rows keeps per-window
  activations ~0.4 GiB instead of 3.2-8.5 GiB when ``compile.max_async_overlap``
  overlaps collectives across the fence-free loop.
  """
  if tail_cap is not None:
    if tail_cap <= 0 or tail_cap > cap:
      raise ValueError(f"tail_cap ({tail_cap}) must be in [1, cap={cap}].")
    return tail_cap
  return min(cap, _MAX_OVERFLOW_TAIL_CAP)


def _gmm_v2_swiglu_fused_bwd_gather_impl(
    grad_partial_3d: jax.Array,
    tok_ids: jax.Array,
    start: jax.Array | int,
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    *,
    tile_spec: str = "",
    dw13_partial_sum: jax.Array | None = None,
    dw2_partial_sum: jax.Array | None = None,
    dw_dtype: jnp.dtype | None = None,
    dx_out_3d: bool = False,
    pre_act_r2f: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Fused BF16 backward gather (`linear_bwd_dgrad_bf16`) + `gmm_v2` / `tgmm_v2`."""
  from torchtitan.experiments.tpu.kernels.bf16_bwd_gather import (  # pylint: disable=g-import-not-at-top
      linear_bwd_dgrad_bf16,
  )

  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  num_groups = w13.shape[0]
  _, w13_remat, _, _, w13_dgrad, tgmm_w13, tgmm_w2 = _resolve_tiles(
      size_m, d_model, f_dim, tile_spec
  )
  w13_out_dtype = w13.dtype if dw_dtype is None else dw_dtype
  w2_out_dtype = w2.dtype if dw_dtype is None else dw_dtype
  tgmm_w13, tgmm_w2 = _cap_partial_sum_tgmm_tiles(
      tgmm_w13,
      tgmm_w2,
      w13_out_dtype=w13_out_dtype,
      w2_out_dtype=w2_out_dtype,
      has_dw13_ps=dw13_partial_sum is not None,
      has_dw2_ps=dw2_partial_sum is not None,
      d_model=d_model,
      f_dim=f_dim,
      w2_lhs_fused_swiglu=False,
  )
  if pre_act_r2f is None:
    pre_act_r2f = _call_gmm_v2(
        x,
        w13,
        group_sizes,
        tile_info=w13_remat,
        preferred_element_type=x.dtype,
    )
  dgate_up_r2f, d_row_scale_m1, hidden_rf, dout_2d = linear_bwd_dgrad_bf16(
      grad_partial_3d,
      tok_ids,
      start,
      w2,
      group_sizes,
      pre_act_r2f,
      row_scale,      tiles=_resolve_bf16_dgrad_tiles(size_m, d_model, f_dim),
  )
  if dx_out_3d and _can_use_bf16_gmm_3d_out(
      dgate_up_r2f, w13, d_model, transpose_rhs=True
  ):
    from torchtitan.experiments.tpu.kernels.bf16_gmm_3d_out import (  # pylint: disable=g-import-not-at-top
        bf16_gmm_3d_out,
    )

    dx = bf16_gmm_3d_out(
        dgate_up_r2f, w13, group_sizes, transpose_rhs=True
    )
  else:
    dx = _call_gmm_v2(
        dgate_up_r2f,
        w13,
        group_sizes,
        transpose_rhs=True,
        tile_info=w13_dgrad,
        preferred_element_type=grad_partial_3d.dtype,
    )
  dw13 = _call_tgmm_v2(
      x,
      dgate_up_r2f,
      group_sizes,
      num_actual_groups=num_groups,
      tile_info=tgmm_w13,
      preferred_element_type=w13_out_dtype,
      partial_sum=dw13_partial_sum,
  )
  dw2 = _call_tgmm_v2(
      hidden_rf,
      dout_2d,
      group_sizes,
      num_actual_groups=num_groups,
      tile_info=tgmm_w2,
      preferred_element_type=w2_out_dtype,
      partial_sum=dw2_partial_sum,
  )
  d_row_scale = d_row_scale_m1.reshape(row_scale.shape).astype(row_scale.dtype)
  return dx, dw13, dw2, d_row_scale


@pallas.jax_op("tt_experts::gmm_v2_swiglu_chunked_combine_fwd")
def _gmm_v2_swiglu_chunked_combine_fwd(
    x_all_GD: jax.Array,
    scores_flat_M: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    local_group_sizes_e: jax.Array,
    token_ids_sorted_cap: jax.Array,
    window_slot_order_cap: jax.Array,
    start_count_2: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    window_scores_cap: jax.Array,
    slot_order_M: jax.Array,
    unclamped_group_sizes_e: jax.Array,
    overflow_start_count_2: jax.Array,
    scores_sorted_M: jax.Array,
    cap: int,
    tail_cap: int,
    num_out_tokens: int,
    top_k: int,
    gather_block_size: int,
    reduce_block_size: int,
    zero_pad_tail: bool,
    out_3d: bool,
    use_window_scores: bool,
    use_sorted_scores: bool,
    fp32_dw_acc: bool,
    use_fused_bwd_gather: bool,
    use_fused_fwd_gather: bool,
    tile_spec: str,
) -> jax.Array:
  """Unified dropless RoE chunk-0 + collective-free ``while_loop`` overflow forward.

  Chunk 0 (``[0, cap)``) runs the exact same Pallas TC gather -> ``gmm_v2``
  SwiGLU+scale -> ``gmm_v2`` W2 -> Pallas TC gather-reduce path as drop mode.
  When ``overflow_start_count_2[1] > cap``, a collective-free ``lax.while_loop``
  processes remaining windows ``[cap, count_total)`` with the same ``gmm_v2``
  kernels and scatter-adds into the chunk-0 partial sum (0 iterations without
  overflow).
  """
  del fp32_dw_acc, use_fused_bwd_gather  # Used in backward; kept for autograd context.
  from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (  # pylint: disable=g-import-not-at-top
      RaggedGatherReduceMetadata,
      _repack_2d_to_3d_valid_tc,
      _roe_gather_2d_impl,
      ragged_gather_reduce_tc,
  )

  if x_all_GD.ndim == 3:
    _, dim0, dim1 = x_all_GD.shape
    d_model = dim0 * dim1
    x_all_3d = x_all_GD
  else:
    d_model = x_all_GD.shape[1]
    x_all_3d = x_all_GD.reshape(num_out_tokens, d_model // 128, 128)
  f_dim = w2.shape[1]
  w13_fwd, _, w2_fwd, *_ = _resolve_tiles(cap, d_model, f_dim, tile_spec)

  # Chunk 0: fast Pallas TC gather -> gmm_v2 -> Pallas TC gather-reduce.
  count_0 = start_count_2[1]
  row_scale_0 = _chunk0_row_scales(
      scores_flat_M,
      window_slot_order_cap,
      window_scores_cap,
      count_0,
      cap=cap,
      use_window_scores=use_window_scores,
  )
  if use_fused_fwd_gather and _can_use_bf16_gather_gate(x_all_3d, w13, cap):
    hidden_0 = _call_bf16_gather_gate_fwd(
        x_all_3d,
        token_ids_sorted_cap,
        start_count_2[0],
        w13,
        local_group_sizes_e,
        row_scale_0,
        cap=cap,
    )
  else:
    x_0 = _roe_gather_2d_impl(
        x_all_3d,
        token_ids_sorted_cap,
        start_count_2[0],
        count_0,
        cap=cap,
        gather_block_size=gather_block_size,
        zero_pad_tail=zero_pad_tail,
    )
    hidden_0 = _call_w13_silu_scaled_fused(
        x_0, w13, local_group_sizes_e, row_scale_0, tile_info=w13_fwd
    )
  if _can_use_bf16_gmm_3d_out(hidden_0, w2, d_model, transpose_rhs=False):
    from torchtitan.experiments.tpu.kernels.bf16_gmm_3d_out import (  # pylint: disable=g-import-not-at-top
        bf16_gmm_3d_out,
    )

    out_0_3d = bf16_gmm_3d_out(
        hidden_0, w2, local_group_sizes_e, transpose_rhs=False
    )
  else:
    out_0 = _call_gmm_v2(
        hidden_0,
        w2,
        local_group_sizes_e,
        tile_info=w2_fwd,
        preferred_element_type=x_all_3d.dtype,
    )
    out_0_3d = _repack_2d_to_3d_valid_tc(out_0, count_0)
  meta_0 = RaggedGatherReduceMetadata(
      src_rows=src_rows,
      tokens=tokens,
      blocks=blocks,
      block_size=reduce_block_size,
      num_indices=token_ids_sorted_cap.shape[0],
  )
  partial_3d = ragged_gather_reduce_tc(
      out_0_3d,
      meta_0,
      num_out_tokens=num_out_tokens,
      top_k=top_k,
      weights=None,
  )
  partial_0 = partial_3d if out_3d else partial_3d.reshape(num_out_tokens, d_model)

  # Overflow tail: collective-free while_loop (0 iterations if count_total <= cap).
  # Slice pre-sorted `scores_sorted_M` instead of indexing `scores_flat_M[slots]`,
  # because XLA offloads a 1-D gather inside a `while_loop` to an async
  # SparseCore `call-start`/`call-done`, turning the loop into a scheduling fence
  # under `compile.max_async_overlap` even when it executes 0 iterations.
  w13_fwd_tail, _, w2_fwd_tail, *_ = _resolve_tiles(
      tail_cap, d_model, f_dim, tile_spec
  )
  tail_gather_block = min(gather_block_size, tail_cap)
  start_abs = overflow_start_count_2[0].astype(jnp.int32)
  count_total = overflow_start_count_2[1].astype(jnp.int32)
  slot_pad = jnp.pad(slot_order_M.astype(jnp.int32), (0, tail_cap))
  scores_sorted_pad = (
      jnp.pad(scores_sorted_M.astype(jnp.float32), (0, tail_cap))
      if use_sorted_scores
      else None
  )
  scores_f32 = None if use_sorted_scores else scores_flat_M.astype(jnp.float32)
  m = scores_flat_M.shape[0]

  def _fwd_body(carry):
    start, partial_acc = carry
    slots, valid, tok, gs, n_valid = _overflow_window_tables(
        slot_pad,
        unclamped_group_sizes_e,
        count_total,
        start,
        start_offset=start_abs,
        cap=tail_cap,
        top_k=top_k,
    )
    x_w = _roe_gather_2d_impl(
        x_all_3d,
        tok,
        jnp.int32(0),
        n_valid,
        cap=tail_cap,
        gather_block_size=tail_gather_block,
        zero_pad_tail=zero_pad_tail,
    )
    if m > 0:
      if use_sorted_scores:
        assert scores_sorted_pad is not None
        w_rows = jnp.where(
            valid,
            jax.lax.dynamic_slice_in_dim(
                scores_sorted_pad, start_abs + start, tail_cap, axis=0
            ),
            0.0,
        )
      else:
        assert scores_f32 is not None
        w_rows = jnp.where(
            valid, scores_f32[jnp.where(valid, jnp.clip(slots, 0, m - 1), 0)], 0.0
        )
    else:
      w_rows = jnp.zeros((tail_cap,), dtype=jnp.float32)
    hidden_w = _call_w13_silu_scaled_fused(
        x_w, w13, gs, w_rows, tile_info=w13_fwd_tail
    )
    out_w = _call_gmm_v2(
        hidden_w,
        w2,
        gs,
        tile_info=w2_fwd_tail,
        preferred_element_type=x_w.dtype,
    ).astype(partial_acc.dtype)
    dst = jnp.where(valid, tok, num_out_tokens)
    partial_acc = partial_acc.at[dst].add(
        out_w.reshape((tail_cap,) + partial_acc.shape[1:]), mode="drop"
    )
    return start + tail_cap, partial_acc

  _, partial_out = jax.lax.while_loop(
      lambda c: c[0] < count_total,
      _fwd_body,
      (jnp.int32(cap), partial_0),
  )
  return partial_out


@pallas.jax_op("tt_experts::gmm_v2_swiglu_chunked_combine_bwd")
def _gmm_v2_swiglu_chunked_combine_bwd(
    grad_partial_GD: jax.Array,
    x_all_GD: jax.Array,
    scores_flat_M: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    local_group_sizes_e: jax.Array,
    token_ids_sorted_cap: jax.Array,
    window_slot_order_cap: jax.Array,
    start_count_2: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    window_scores_cap: jax.Array,
    slot_order_M: jax.Array,
    unclamped_group_sizes_e: jax.Array,
    overflow_start_count_2: jax.Array,
    scores_sorted_M: jax.Array,
    cap: int,
    tail_cap: int,
    num_out_tokens: int,
    top_k: int,
    gather_block_size: int,
    reduce_block_size: int,
    zero_pad_tail: bool,
    use_window_scores: bool,
    use_sorted_scores: bool,
    fp32_dw_acc: bool,
    use_fused_bwd_gather: bool,
    use_fused_fwd_gather: bool,
    tile_spec: str,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Unified dropless RoE backward with in-place ``tgmm_v2(..., partial_sum=...)``.

  Reads none of forward's intermediate outputs so scan rematerialization DCEs
  the replayed forward MLP. Overflow windows accumulate directly into chunk 0's
  ``(dx_all_GD, d_scores_flat_M, dw13, dw2)`` without allocating separate static
  accumulators.
  """
  from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (  # pylint: disable=g-import-not-at-top
      RaggedGatherReduceMetadata,
      _repack_2d_to_3d_valid_tc,
      _roe_gather_2d_impl,
      ragged_gather_reduce_tc,
  )

  x_out_3d = x_all_GD.ndim == 3
  if x_out_3d:
    _, dim0, dim1 = x_all_GD.shape
    d_model = dim0 * dim1
    x_all_3d = x_all_GD
  else:
    d_model = x_all_GD.shape[1]
    x_all_3d = x_all_GD.reshape(num_out_tokens, d_model // 128, 128)
  if grad_partial_GD.ndim == 3:
    grad_partial_3d = grad_partial_GD
  else:
    grad_partial_3d = grad_partial_GD.reshape(num_out_tokens, d_model // 128, 128)

  count_0 = start_count_2[1]
  dw_dtype = jnp.float32 if fp32_dw_acc else w13.dtype

  # Chunk 0 backward.
  if use_fused_fwd_gather and _can_use_bf16_gather_gate(x_all_3d, w13, cap):
    pre_act_0, x_0 = _call_bf16_gather_gate_remat_and_x(
        x_all_3d,
        token_ids_sorted_cap,
        start_count_2[0],
        w13,
        local_group_sizes_e,
        cap=cap,
    )
  else:
    pre_act_0 = None
    x_0 = _roe_gather_2d_impl(
        x_all_3d,
        token_ids_sorted_cap,
        start_count_2[0],
        count_0,
        cap=cap,
        gather_block_size=gather_block_size,
        zero_pad_tail=zero_pad_tail,
    )
  row_scale_0 = _chunk0_row_scales(
      scores_flat_M,
      window_slot_order_cap,
      window_scores_cap,
      count_0,
      cap=cap,
      use_window_scores=use_window_scores,
  )
  if use_fused_bwd_gather:
    dx_0_rows, dw13_0, dw2_0, d_row_scale_0 = (
        _gmm_v2_swiglu_fused_bwd_gather_impl(
            grad_partial_3d,
            token_ids_sorted_cap,
            start_count_2[0],
            x_0,
            w13,
            w2,
            local_group_sizes_e,
            row_scale_0,
            tile_spec=tile_spec,
            dw_dtype=dw_dtype,
            dx_out_3d=True,
            pre_act_r2f=pre_act_0,
        )
    )
  else:
    dout_0 = _roe_gather_2d_impl(
        grad_partial_3d,
        token_ids_sorted_cap,
        start_count_2[0],
        count_0,
        cap=cap,
        gather_block_size=gather_block_size,
        zero_pad_tail=False,
    )
    dx_0_rows, dw13_0, dw2_0, d_row_scale_0 = _gmm_v2_swiglu_bwd_impl(
        dout_0,
        x_0,
        w13,
        w2,
        local_group_sizes_e,
        row_scale_0,
        tile_spec=tile_spec,
        dw_dtype=dw_dtype,
        dx_out_3d=True,
        pre_act_r2f=pre_act_0,
    )
  assert d_row_scale_0 is not None

  meta_0 = RaggedGatherReduceMetadata(
      src_rows=src_rows,
      tokens=tokens,
      blocks=blocks,
      block_size=reduce_block_size,
      num_indices=token_ids_sorted_cap.shape[0],
  )
  dx_0_in_3d = (
      dx_0_rows
      if dx_0_rows.ndim == 3
      else _repack_2d_to_3d_valid_tc(dx_0_rows, count_0)
  )
  dx_0_3d = ragged_gather_reduce_tc(
      dx_0_in_3d,
      meta_0,
      num_out_tokens=num_out_tokens,
      top_k=top_k,
      weights=None,
  )
  dx_0 = dx_0_3d if x_out_3d else dx_0_3d.reshape(num_out_tokens, d_model)

  m = scores_flat_M.shape[0]
  if cap > 0 and m > 0:
    iota_cap = jnp.arange(cap, dtype=jnp.int32)
    valid_cap = iota_cap < count_0
    dw_valid_0 = jnp.where(valid_cap, d_row_scale_0.astype(jnp.float32), 0.0)
    slot_r_0 = jnp.clip(window_slot_order_cap, 0, m - 1)
    scatter_idx_0 = jnp.where(valid_cap, slot_r_0, m + iota_cap)
    d_scores_0 = (
        jnp.zeros((m + cap,), dtype=jnp.float32)
        .at[scatter_idx_0]
        .set(dw_valid_0, unique_indices=True)[:m]
    )
  else:
    d_scores_0 = jnp.zeros((m,), dtype=jnp.float32)

  # Overflow tail backward: collective-free while_loop (0 iterations if <= cap).
  # Slice pre-sorted `scores_sorted_M` to avoid an async SparseCore gather fence.
  from torchtitan.experiments.tpu.kernels.bf16_bwd_gather import (  # pylint: disable=g-import-not-at-top
      supports_bf16_bwd_gather,
  )

  tail_gather_block = min(gather_block_size, tail_cap)
  use_fused_tail = use_fused_bwd_gather and supports_bf16_bwd_gather(
      tail_cap, w2.shape[1], d_model
  )
  start_abs = overflow_start_count_2[0].astype(jnp.int32)
  count_total = overflow_start_count_2[1].astype(jnp.int32)
  slot_pad = jnp.pad(slot_order_M.astype(jnp.int32), (0, tail_cap))
  scores_sorted_pad = (
      jnp.pad(scores_sorted_M.astype(jnp.float32), (0, tail_cap))
      if use_sorted_scores
      else None
  )
  scores_f32 = None if use_sorted_scores else scores_flat_M.astype(jnp.float32)

  def _bwd_body(carry):
    start, dx_acc, ds_acc, dw13_acc, dw2_acc = carry
    slots, valid, tok, gs, n_valid = _overflow_window_tables(
        slot_pad,
        unclamped_group_sizes_e,
        count_total,
        start,
        start_offset=start_abs,
        cap=tail_cap,
        top_k=top_k,
    )
    x_w = _roe_gather_2d_impl(
        x_all_3d,
        tok,
        jnp.int32(0),
        n_valid,
        cap=tail_cap,
        gather_block_size=tail_gather_block,
        zero_pad_tail=zero_pad_tail,
    )
    if m > 0:
      if use_sorted_scores:
        assert scores_sorted_pad is not None
        w_rows = jnp.where(
            valid,
            jax.lax.dynamic_slice_in_dim(
                scores_sorted_pad, start_abs + start, tail_cap, axis=0
            ),
            0.0,
        )
      else:
        assert scores_f32 is not None
        w_rows = jnp.where(
            valid, scores_f32[jnp.where(valid, jnp.clip(slots, 0, m - 1), 0)], 0.0
        )
    else:
      w_rows = jnp.zeros((tail_cap,), dtype=jnp.float32)
    if use_fused_tail:
      dx_w, dw13_acc, dw2_acc, d_w_rows = (
          _gmm_v2_swiglu_fused_bwd_gather_impl(
              grad_partial_3d,
              tok,
              jnp.int32(0),
              x_w,
              w13,
              w2,
              gs,
              w_rows,
              tile_spec=tile_spec,
              dw13_partial_sum=dw13_acc,
              dw2_partial_sum=dw2_acc,
              dw_dtype=dw_dtype,
          )
      )
    else:
      dout_w = _roe_gather_2d_impl(
          grad_partial_3d,
          tok,
          jnp.int32(0),
          n_valid,
          cap=tail_cap,
          gather_block_size=tail_gather_block,
          zero_pad_tail=False,
      )
      dx_w, dw13_acc, dw2_acc, d_w_rows = _gmm_v2_swiglu_bwd_impl(
          dout_w,
          x_w,
          w13,
          w2,
          gs,
          w_rows,
          tile_spec=tile_spec,
          dw13_accum=dw13_acc,
          dw2_partial_sum=dw2_acc,
          dw_dtype=dw_dtype,
      )
    assert d_w_rows is not None
    dst_tok = jnp.where(valid, tok, num_out_tokens)
    dx_acc = dx_acc.at[dst_tok].add(
        dx_w.astype(dx_acc.dtype).reshape((tail_cap,) + dx_acc.shape[1:]),
        mode="drop",
    )
    if m > 0:
      dst_slot = jnp.where(valid, jnp.clip(slots, 0, m - 1), m)
      ds_acc = ds_acc.at[dst_slot].add(
          jnp.where(valid, d_w_rows.astype(jnp.float32), 0.0), mode="drop"
      )
    return start + tail_cap, dx_acc, ds_acc, dw13_acc, dw2_acc

  _, dx_out, ds_out, dw13_out, dw2_out = jax.lax.while_loop(
      lambda c: c[0] < count_total,
      _bwd_body,
      (jnp.int32(cap), dx_0, d_scores_0, dw13_0, dw2_0),
  )
  return (
      dx_out.astype(x_all_GD.dtype),
      ds_out.astype(scores_flat_M.dtype),
      dw13_out.astype(w13.dtype),
      dw2_out.astype(w2.dtype),
  )


def _gmm_v2_swiglu_fused_bwd_dgrad_only_impl(
    grad_partial_3d: jax.Array,
    tok_ids: jax.Array,
    start: jax.Array | int,
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    *,
    tile_spec: str = "",
    dx_out_3d: bool = False,
    pre_act_r2f: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Fused BF16 backward dgrad without `tgmm_v2` `dW` launches."""
  from torchtitan.experiments.tpu.kernels.bf16_bwd_gather import (  # pylint: disable=g-import-not-at-top
      linear_bwd_dgrad_bf16,
  )

  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  _, w13_remat, _, _, w13_dgrad, _, _ = _resolve_tiles(
      size_m, d_model, f_dim, tile_spec
  )
  if pre_act_r2f is None:
    pre_act_r2f = _call_gmm_v2(
        x,
        w13,
        group_sizes,
        tile_info=w13_remat,
        preferred_element_type=x.dtype,
    )
  dgate_up_r2f, d_row_scale_m1, hidden_rf, dout_2d = linear_bwd_dgrad_bf16(
      grad_partial_3d,
      tok_ids,
      start,
      w2,
      group_sizes,
      pre_act_r2f,
      row_scale,
      tiles=_resolve_bf16_dgrad_tiles(size_m, d_model, f_dim),
  )
  if dx_out_3d and _can_use_bf16_gmm_3d_out(
      dgate_up_r2f, w13, d_model, transpose_rhs=True
  ):
    from torchtitan.experiments.tpu.kernels.bf16_gmm_3d_out import (  # pylint: disable=g-import-not-at-top
        bf16_gmm_3d_out,
    )

    dx = bf16_gmm_3d_out(
        dgate_up_r2f, w13, group_sizes, transpose_rhs=True
    )
  else:
    dx = _call_gmm_v2(
        dgate_up_r2f,
        w13,
        group_sizes,
        transpose_rhs=True,
        tile_info=w13_dgrad,
        preferred_element_type=grad_partial_3d.dtype,
    )
  d_row_scale = d_row_scale_m1.reshape(row_scale.shape).astype(row_scale.dtype)
  return dx, d_row_scale, dgate_up_r2f, hidden_rf, dout_2d


def _chunked_combine_dgrad_and_ovf_dw_impl(
    grad_partial_GD: jax.Array,
    x_all_GD: jax.Array,
    scores_flat_M: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    local_group_sizes_e: jax.Array,
    token_ids_sorted_cap: jax.Array,
    window_slot_order_cap: jax.Array,
    start_count_2: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    window_scores_cap: jax.Array,
    slot_order_M: jax.Array,
    unclamped_group_sizes_e: jax.Array,
    overflow_start_count_2: jax.Array,
    scores_sorted_M: jax.Array,
    cap: int,
    tail_cap: int,
    num_out_tokens: int,
    top_k: int,
    gather_block_size: int,
    reduce_block_size: int,
    zero_pad_tail: bool,
    use_window_scores: bool,
    use_sorted_scores: bool,
    fp32_dw_acc: bool,
    use_fused_bwd_gather: bool,
    use_fused_fwd_gather: bool,
    tile_spec: str,
    *,
    dw13_ovf_init: jax.Array | None = None,
    dw2_ovf_init: jax.Array | None = None,
    has_ovf_init: jax.Array | None = None,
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
]:
  """Dropless RoE activation/score backward exporting chunk-0 operands + FP32 overflow tail `dW`."""
  del fp32_dw_acc
  from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (  # pylint: disable=g-import-not-at-top
      RaggedGatherReduceMetadata,
      _repack_2d_to_3d_valid_tc,
      _roe_gather_2d_impl,
      ragged_gather_reduce_tc,
  )

  x_out_3d = x_all_GD.ndim == 3
  if x_out_3d:
    _, dim0, dim1 = x_all_GD.shape
    d_model = dim0 * dim1
    x_all_3d = x_all_GD
  else:
    d_model = x_all_GD.shape[1]
    x_all_3d = x_all_GD.reshape(num_out_tokens, d_model // 128, 128)
  if grad_partial_GD.ndim == 3:
    grad_partial_3d = grad_partial_GD
  else:
    grad_partial_3d = grad_partial_GD.reshape(num_out_tokens, d_model // 128, 128)

  count_0 = start_count_2[1]
  if use_fused_fwd_gather and _can_use_bf16_gather_gate(x_all_3d, w13, cap):
    pre_act_0, x_0 = _call_bf16_gather_gate_remat_and_x(
        x_all_3d,
        token_ids_sorted_cap,
        start_count_2[0],
        w13,
        local_group_sizes_e,
        cap=cap,
    )
  else:
    pre_act_0 = None
    x_0 = _roe_gather_2d_impl(
        x_all_3d,
        token_ids_sorted_cap,
        start_count_2[0],
        count_0,
        cap=cap,
        gather_block_size=gather_block_size,
        zero_pad_tail=zero_pad_tail,
    )
  row_scale_0 = _chunk0_row_scales(
      scores_flat_M,
      window_slot_order_cap,
      window_scores_cap,
      count_0,
      cap=cap,
      use_window_scores=use_window_scores,
  )
  dx_0_rows, d_row_scale_0, dgate_up_0, hidden_0, dout_0 = (
      _gmm_v2_swiglu_fused_bwd_dgrad_only_impl(
          grad_partial_3d,
          token_ids_sorted_cap,
          start_count_2[0],
          x_0,
          w13,
          w2,
          local_group_sizes_e,
          row_scale_0,
          tile_spec=tile_spec,
          dx_out_3d=True,
          pre_act_r2f=pre_act_0,
      )
  )
  meta_0 = RaggedGatherReduceMetadata(
      src_rows=src_rows,
      tokens=tokens,
      blocks=blocks,
      block_size=reduce_block_size,
      num_indices=token_ids_sorted_cap.shape[0],
  )
  dx_0_in_3d = (
      dx_0_rows
      if dx_0_rows.ndim == 3
      else _repack_2d_to_3d_valid_tc(dx_0_rows, count_0)
  )
  dx_0_3d = ragged_gather_reduce_tc(
      dx_0_in_3d,
      meta_0,
      num_out_tokens=num_out_tokens,
      top_k=top_k,
      weights=None,
  )
  dx_0 = dx_0_3d if x_out_3d else dx_0_3d.reshape(num_out_tokens, d_model)

  m = scores_flat_M.shape[0]
  if cap > 0 and m > 0:
    iota_cap = jnp.arange(cap, dtype=jnp.int32)
    valid_cap = iota_cap < count_0
    dw_valid_0 = jnp.where(valid_cap, d_row_scale_0.astype(jnp.float32), 0.0)
    slot_r_0 = jnp.clip(window_slot_order_cap, 0, m - 1)
    scatter_idx_0 = jnp.where(valid_cap, slot_r_0, m + iota_cap)
    d_scores_0 = (
        jnp.zeros((m + cap,), dtype=jnp.float32)
        .at[scatter_idx_0]
        .set(dw_valid_0, unique_indices=True)[:m]
    )
  else:
    d_scores_0 = jnp.zeros((m,), dtype=jnp.float32)

  from torchtitan.experiments.tpu.kernels.bf16_bwd_gather import (  # pylint: disable=g-import-not-at-top
      supports_bf16_bwd_gather,
  )

  tail_gather_block = min(gather_block_size, tail_cap)
  use_fused_tail = use_fused_bwd_gather and supports_bf16_bwd_gather(
      tail_cap, w2.shape[1], d_model
  )
  start_abs = overflow_start_count_2[0].astype(jnp.int32)
  count_total = overflow_start_count_2[1].astype(jnp.int32)
  slot_pad = jnp.pad(slot_order_M.astype(jnp.int32), (0, tail_cap))
  scores_sorted_pad = (
      jnp.pad(scores_sorted_M.astype(jnp.float32), (0, tail_cap))
      if use_sorted_scores
      else None
  )
  scores_f32 = None if use_sorted_scores else scores_flat_M.astype(jnp.float32)
  dw13_init = (
      jnp.zeros_like(w13, dtype=jnp.float32)
      if dw13_ovf_init is None
      else dw13_ovf_init.astype(jnp.float32)
  )
  dw2_init = (
      jnp.zeros_like(w2, dtype=jnp.float32)
      if dw2_ovf_init is None
      else dw2_ovf_init.astype(jnp.float32)
  )
  prev_has_ovf = (
      jnp.zeros((1,), dtype=jnp.int32)
      if has_ovf_init is None
      else has_ovf_init.astype(jnp.int32).reshape((1,))
  )
  cur_has_ovf = (count_total > cap).astype(jnp.int32).reshape((1,))

  def _dgrad_ovf_body(carry):
    start, dx_acc, ds_acc, dw13_acc, dw2_acc = carry
    slots, valid, tok, gs, n_valid = _overflow_window_tables(
        slot_pad,
        unclamped_group_sizes_e,
        count_total,
        start,
        start_offset=start_abs,
        cap=tail_cap,
        top_k=top_k,
    )
    x_w = _roe_gather_2d_impl(
        x_all_3d,
        tok,
        jnp.int32(0),
        n_valid,
        cap=tail_cap,
        gather_block_size=tail_gather_block,
        zero_pad_tail=zero_pad_tail,
    )
    if m > 0:
      if use_sorted_scores:
        assert scores_sorted_pad is not None
        w_rows = jnp.where(
            valid,
            jax.lax.dynamic_slice_in_dim(
                scores_sorted_pad, start_abs + start, tail_cap, axis=0
            ),
            0.0,
        )
      else:
        assert scores_f32 is not None
        w_rows = jnp.where(
            valid, scores_f32[jnp.where(valid, jnp.clip(slots, 0, m - 1), 0)], 0.0
        )
    else:
      w_rows = jnp.zeros((tail_cap,), dtype=jnp.float32)
    if use_fused_tail:
      dx_w, dw13_acc, dw2_acc, d_w_rows = (
          _gmm_v2_swiglu_fused_bwd_gather_impl(
              grad_partial_3d,
              tok,
              jnp.int32(0),
              x_w,
              w13,
              w2,
              gs,
              w_rows,
              tile_spec=tile_spec,
              dw13_partial_sum=dw13_acc,
              dw2_partial_sum=dw2_acc,
              dw_dtype=jnp.float32,
          )
      )
    else:
      dout_w = _roe_gather_2d_impl(
          grad_partial_3d,
          tok,
          jnp.int32(0),
          n_valid,
          cap=tail_cap,
          gather_block_size=tail_gather_block,
          zero_pad_tail=False,
      )
      dx_w, dw13_acc, dw2_acc, d_w_rows = _gmm_v2_swiglu_bwd_impl(
          dout_w,
          x_w,
          w13,
          w2,
          gs,
          w_rows,
          tile_spec=tile_spec,
          dw13_accum=dw13_acc,
          dw2_partial_sum=dw2_acc,
          dw_dtype=jnp.float32,
      )
    assert d_w_rows is not None
    dst_tok = jnp.where(valid, tok, num_out_tokens)
    dx_acc = dx_acc.at[dst_tok].add(
        dx_w.astype(dx_acc.dtype).reshape((tail_cap,) + dx_acc.shape[1:]),
        mode="drop",
    )
    if m > 0:
      dst_slot = jnp.where(valid, jnp.clip(slots, 0, m - 1), m)
      ds_acc = ds_acc.at[dst_slot].add(
          jnp.where(valid, d_w_rows.astype(jnp.float32), 0.0), mode="drop"
      )
    return start + tail_cap, dx_acc, ds_acc, dw13_acc, dw2_acc

  _, dx_out, ds_out, dw13_ovf_out, dw2_ovf_out = jax.lax.while_loop(
      lambda c: c[0] < count_total,
      _dgrad_ovf_body,
      (jnp.int32(cap), dx_0, d_scores_0, dw13_init, dw2_init),
  )
  has_ovf_out = jnp.maximum(prev_has_ovf, cur_has_ovf)
  return (
      dx_out.astype(x_all_GD.dtype),
      ds_out.astype(scores_flat_M.dtype),
      x_0.astype(jnp.bfloat16),
      dgate_up_0.astype(jnp.bfloat16),
      hidden_0.astype(jnp.bfloat16),
      dout_0.astype(jnp.bfloat16),
      dw13_ovf_out.astype(jnp.float32),
      dw2_ovf_out.astype(jnp.float32),
      has_ovf_out.astype(jnp.int32),
  )


@pallas.jax_op("tt_experts::gmm_v2_swiglu_chunked_combine_dgrad_only_bwd")
def _gmm_v2_swiglu_chunked_combine_dgrad_only_bwd(
    grad_partial_GD: jax.Array,
    x_all_GD: jax.Array,
    scores_flat_M: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    local_group_sizes_e: jax.Array,
    token_ids_sorted_cap: jax.Array,
    window_slot_order_cap: jax.Array,
    start_count_2: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    window_scores_cap: jax.Array,
    slot_order_M: jax.Array,
    unclamped_group_sizes_e: jax.Array,
    overflow_start_count_2: jax.Array,
    scores_sorted_M: jax.Array,
    cap: int,
    tail_cap: int,
    num_out_tokens: int,
    top_k: int,
    gather_block_size: int,
    reduce_block_size: int,
    zero_pad_tail: bool,
    use_window_scores: bool,
    use_sorted_scores: bool,
    fp32_dw_acc: bool,
    use_fused_bwd_gather: bool,
    use_fused_fwd_gather: bool,
    tile_spec: str,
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
]:
  return _chunked_combine_dgrad_and_ovf_dw_impl(
      grad_partial_GD,
      x_all_GD,
      scores_flat_M,
      w13,
      w2,
      local_group_sizes_e,
      token_ids_sorted_cap,
      window_slot_order_cap,
      start_count_2,
      src_rows,
      tokens,
      blocks,
      window_scores_cap,
      slot_order_M,
      unclamped_group_sizes_e,
      overflow_start_count_2,
      scores_sorted_M,
      cap,
      tail_cap,
      num_out_tokens,
      top_k,
      gather_block_size,
      reduce_block_size,
      zero_pad_tail,
      use_window_scores,
      use_sorted_scores,
      fp32_dw_acc,
      use_fused_bwd_gather,
      use_fused_fwd_gather,
      tile_spec,
  )


@pallas.jax_op(
    "tt_experts::gmm_v2_swiglu_chunked_combine_dgrad_only_bwd_ovf_accum"
)
def _gmm_v2_swiglu_chunked_combine_dgrad_only_bwd_ovf_accum(
    grad_partial_GD: jax.Array,
    x_all_GD: jax.Array,
    scores_flat_M: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    local_group_sizes_e: jax.Array,
    token_ids_sorted_cap: jax.Array,
    window_slot_order_cap: jax.Array,
    start_count_2: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    window_scores_cap: jax.Array,
    slot_order_M: jax.Array,
    unclamped_group_sizes_e: jax.Array,
    overflow_start_count_2: jax.Array,
    scores_sorted_M: jax.Array,
    cap: int,
    tail_cap: int,
    num_out_tokens: int,
    top_k: int,
    gather_block_size: int,
    reduce_block_size: int,
    zero_pad_tail: bool,
    use_window_scores: bool,
    use_sorted_scores: bool,
    fp32_dw_acc: bool,
    use_fused_bwd_gather: bool,
    use_fused_fwd_gather: bool,
    tile_spec: str,
    dw13_ovf_init: jax.Array,
    dw2_ovf_init: jax.Array,
    has_ovf_init: jax.Array,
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
]:
  return _chunked_combine_dgrad_and_ovf_dw_impl(
      grad_partial_GD,
      x_all_GD,
      scores_flat_M,
      w13,
      w2,
      local_group_sizes_e,
      token_ids_sorted_cap,
      window_slot_order_cap,
      start_count_2,
      src_rows,
      tokens,
      blocks,
      window_scores_cap,
      slot_order_M,
      unclamped_group_sizes_e,
      overflow_start_count_2,
      scores_sorted_M,
      cap,
      tail_cap,
      num_out_tokens,
      top_k,
      gather_block_size,
      reduce_block_size,
      zero_pad_tail,
      use_window_scores,
      use_sorted_scores,
      fp32_dw_acc,
      use_fused_bwd_gather,
      use_fused_fwd_gather,
      tile_spec,
      dw13_ovf_init=dw13_ovf_init,
      dw2_ovf_init=dw2_ovf_init,
      has_ovf_init=has_ovf_init,
  )


def _bf16_tgmm_2mb_f32_fenced_impl(
    lhs_0: jax.Array,
    rhs_0: jax.Array,
    gs_0: jax.Array,
    lhs_1: jax.Array,
    rhs_1: jax.Array,
    gs_1: jax.Array,
    dw_ovf: jax.Array,
    has_ovf: jax.Array,
    fence_anchor: jax.Array,
) -> jax.Array:
  """Single-launch 2-MB BF16->FP32 TGMM fenced after attention backward, plus FP32 overflow tail `dW`."""
  from torchtitan.experiments.tpu.kernels.bf16_tgmm_2mb import (  # pylint: disable=g-import-not-at-top
      bf16_tgmm_2mb_f32,
  )

  _, gs_0_fenced = jax.lax.optimization_barrier((fence_anchor, gs_0))
  dw_chunk0 = bf16_tgmm_2mb_f32(
      lhs_0,
      rhs_0,
      gs_0_fenced,
      lhs_1,
      rhs_1,
      gs_1,
  )
  return jax.lax.cond(
      jnp.any(has_ovf > 0),
      lambda d: d + dw_ovf.astype(jnp.float32),
      lambda d: d,
      dw_chunk0,
  )


@pallas.jax_op("tt_experts::bf16_tgmm_2mb_f32_fenced")
def _bf16_tgmm_2mb_f32_fenced(
    lhs_0: jax.Array,
    rhs_0: jax.Array,
    gs_0: jax.Array,
    lhs_1: jax.Array,
    rhs_1: jax.Array,
    gs_1: jax.Array,
    dw_ovf: jax.Array,
    has_ovf: jax.Array,
    fence_anchor: jax.Array,
) -> jax.Array:
  return _bf16_tgmm_2mb_f32_fenced_impl(
      lhs_0,
      rhs_0,
      gs_0,
      lhs_1,
      rhs_1,
      gs_1,
      dw_ovf,
      has_ovf,
      fence_anchor,
  )


def _setup_chunked_combine_context(ctx, inputs, output):
  del output
  (
      x_all_GD,
      scores_flat_M,
      w13,
      w2,
      local_group_sizes_e,
      token_ids_sorted_cap,
      window_slot_order_cap,
      start_count_2,
      src_rows,
      tokens,
      blocks,
      window_scores_cap,
      slot_order_M,
      unclamped_group_sizes_e,
      overflow_start_count_2,
      scores_sorted_M,
      cap,
      tail_cap,
      num_out_tokens,
      top_k,
      gather_block_size,
      reduce_block_size,
      zero_pad_tail,
      _out_3d,
      use_window_scores,
      use_sorted_scores,
      fp32_dw_acc,
      use_fused_bwd_gather,
      use_fused_fwd_gather,
      tile_spec,
  ) = inputs
  ctx.save_for_backward(
      x_all_GD,
      scores_flat_M,
      w13,
      w2,
      local_group_sizes_e,
      token_ids_sorted_cap,
      window_slot_order_cap,
      start_count_2,
      src_rows,
      tokens,
      blocks,
      window_scores_cap,
      slot_order_M,
      unclamped_group_sizes_e,
      overflow_start_count_2,
      scores_sorted_M,
  )
  ctx.cfg = (
      cap,
      tail_cap,
      num_out_tokens,
      top_k,
      gather_block_size,
      reduce_block_size,
      zero_pad_tail,
      use_window_scores,
      use_sorted_scores,
      fp32_dw_acc,
      use_fused_bwd_gather,
      use_fused_fwd_gather,
      tile_spec,
  )


def _chunked_combine_backward(ctx, grad_output):
  saved = ctx.saved_tensors
  dx_all_GD, d_scores_flat_M, dw13, dw2 = _gmm_v2_swiglu_chunked_combine_bwd(
      grad_output.to(saved[0].dtype).contiguous(),
      *saved,
      *ctx.cfg,
  )
  return (dx_all_GD, d_scores_flat_M, dw13, dw2) + (None,) * 26


_gmm_v2_swiglu_chunked_combine_fwd.register_autograd(
    _chunked_combine_backward, setup_context=_setup_chunked_combine_context
)


def gmm_v2_swiglu_chunked_combine_mlp(
    x_all_GD: torch.Tensor,
    scores_flat_M: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    local_group_sizes_e: torch.Tensor,
    token_ids_sorted_cap: torch.Tensor,
    window_slot_order_cap: torch.Tensor,
    start_count_2: torch.Tensor,
    src_rows: torch.Tensor,
    tokens: torch.Tensor,
    blocks: torch.Tensor,
    slot_order_M: torch.Tensor,
    unclamped_group_sizes_e: torch.Tensor,
    overflow_start_count_2: torch.Tensor,
    cap: int,
    num_out_tokens: int,
    top_k: int,
    gather_block_size: int = 1024,
    reduce_block_size: int = 896,
    zero_pad_tail: bool = False,
    out_3d: bool = False,
    window_scores_cap: torch.Tensor | None = None,
    scores_sorted_M: torch.Tensor | None = None,
    fp32_dw_acc: bool = False,
    use_fused_bwd_gather: bool = False,
    use_fused_fwd_gather: bool = False,
    overflow_tail_cap: int | None = None,
    tilings: Any = None,
) -> torch.Tensor:
  """Unified Lineage-aligned dropless RoE MoE (chunk 0 + ``gmm_v2`` overflow loop)."""
  tail_cap = _resolve_overflow_tail_cap(cap, overflow_tail_cap)
  tile_spec = (
      tilings.to_tile_spec()
      if hasattr(tilings, "to_tile_spec")
      else (tilings or "")
  )
  use_window_scores = window_scores_cap is not None
  if window_scores_cap is None:
    window_scores_cap = scores_flat_M.new_zeros((1,), dtype=torch.float32)
  else:
    window_scores_cap = window_scores_cap.to(torch.float32).contiguous()
  use_sorted_scores = scores_sorted_M is not None
  if scores_sorted_M is None:
    scores_sorted_M = scores_flat_M.new_zeros((1,), dtype=torch.float32)
  else:
    scores_sorted_M = scores_sorted_M.to(torch.float32).contiguous()
  if local_group_sizes_e.dtype != torch.int32:
    local_group_sizes_e = local_group_sizes_e.to(torch.int32)
  if unclamped_group_sizes_e.dtype != torch.int32:
    unclamped_group_sizes_e = unclamped_group_sizes_e.to(torch.int32)
  if overflow_start_count_2.dtype != torch.int32:
    overflow_start_count_2 = overflow_start_count_2.to(torch.int32)
  out = _gmm_v2_swiglu_chunked_combine_fwd(
      x_all_GD.bfloat16().contiguous(),
      scores_flat_M.contiguous(),
      w13.bfloat16().contiguous(),
      w2.bfloat16().contiguous(),
      local_group_sizes_e.contiguous(),
      token_ids_sorted_cap.contiguous(),
      window_slot_order_cap.contiguous(),
      start_count_2.contiguous(),
      src_rows.contiguous(),
      tokens.contiguous(),
      blocks.contiguous(),
      window_scores_cap,
      slot_order_M.contiguous(),
      unclamped_group_sizes_e.contiguous(),
      overflow_start_count_2.contiguous(),
      scores_sorted_M,
      cap,
      tail_cap,
      num_out_tokens,
      top_k,
      gather_block_size,
      reduce_block_size,
      zero_pad_tail,
      out_3d,
      use_window_scores,
      use_sorted_scores,
      fp32_dw_acc,
      use_fused_bwd_gather,
      use_fused_fwd_gather,
      tile_spec,
  )
  return out.type_as(x_all_GD)


def gmm_v2_swiglu_mlp(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    group_sizes: torch.Tensor,
    row_scale: torch.Tensor | None = None,
    tilings: Any = None,
) -> torch.Tensor:
  """Runs fused ``w13+silu -> (optional row_scale) -> w2`` via Tokamax ``gmm_v2``/``tgmm_v2``."""
  if group_sizes.dtype != torch.int32:
    group_sizes = group_sizes.to(torch.int32)
  tile_spec = (
      tilings.to_tile_spec()
      if hasattr(tilings, "to_tile_spec")
      else (tilings or "")
  )
  if row_scale is not None:
    return _gmm_v2_swiglu_scaled_fwd(
        x, w13, w2, group_sizes, row_scale, tile_spec
    )
  return _gmm_v2_swiglu_fwd(x, w13, w2, group_sizes, tile_spec)


__all__ = [
    "gmm_v2_swiglu_chunked_combine_mlp",
    "gmm_v2_swiglu_combine_mlp",
    "gmm_v2_swiglu_mlp",
]
