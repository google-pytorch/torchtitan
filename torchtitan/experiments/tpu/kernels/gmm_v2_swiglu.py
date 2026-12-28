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
import math
from typing import Any
import os

import jax
from jax import lax
from jax.experimental import pallas as pl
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
        tile_n=2048,
        bucket_base=256,
    )
    # dW2 = hidden^T @ dout: K = F, N = D.
    tgmm_w2 = _make_tile_sizes(
        tile_m=768,
        tile_k=1024,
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


def _resolve_tgmm_accum_tiles(
    size_m: int, d_model: int, f_dim: int
) -> tuple[
    tokamax_gmm_v2.TileSizes | tokamax_tgmm_v2.TileTgmmFn,
    tokamax_gmm_v2.TileSizes | tokamax_tgmm_v2.TileTgmmFn,
]:
  """Select VMEM-safe tiles for FP32 output-fused ``tgmm_v2`` accumulation."""
  if (
      _is_tpu7x_or_newer()
      and size_m >= 768
      and d_model == 7168
      and f_dim == 2048
  ):
    return (
        _make_tile_sizes(tile_m=768, tile_k=1024, tile_n=2048, bucket_base=256),
        _make_tile_sizes(tile_m=768, tile_k=1024, tile_n=1792, bucket_base=256),
    )

  def _safe_accum_tiling(
      req: tokamax_tgmm_v2.TgmmTilingRequest,
  ) -> tokamax_gmm_v2.TileSizes:
    # Reserve VMEM for the double-buffered epilogue `dw0` input tile by sizing
    # with `has_partial_sum=True` (strictly >= bf16 epilogue input bytes).
    return tokamax_tgmm_v2.calculate_tgmm_tiling(
        req.dims,
        req.lhs_cfgs,
        req.rhs_cfgs,
        req.vmem_limit_bytes,
        req.out_dtype,
        req.acc_dtype,
        req.target_zero_ref_bytes,
        has_partial_sum=True,
        is_out_fused=req.is_out_fused,
    )

  return _safe_accum_tiling, _safe_accum_tiling


def _fill_empty_groups_bf16_to_f32(
    out_f32: jax.Array, dw0_bf16: jax.Array, group_sizes: jax.Array
) -> jax.Array:
  """Copies ``dw0_bf16[g].astype(f32)`` into ``out_f32[g]`` iff ``group_sizes[g] == 0``.

  ``tgmm_v2_fusible`` without ``partial_sum`` zeroes output slices for groups
  with ``group_sizes[g] == 0`` instead of running the epilogue. When all groups
  are non-empty (normal training), this kernel performs zero HBM DMAs.
  """
  num_groups, size_k, size_n = out_f32.shape
  tile_k = math.gcd(256, size_k)
  tile_n = math.gcd(1024, size_n)
  if tile_k < 8 or tile_n < 128 or tile_k % 8 != 0 or tile_n % 128 != 0:
    return jnp.where(
        (group_sizes[:num_groups] == 0)[:, None, None],
        dw0_bf16.astype(jnp.float32),
        out_f32,
    )
  num_kt = size_k // tile_k
  num_nt = size_n // tile_n

  def _kernel(
      gs_ref, dw0_hbm, _out_in_hbm, out_hbm, in_buf, out_buf, sem_in, sem_out
  ):
    del _out_in_hbm

    def _body(g, _):
      @pl.when(gs_ref[g] == 0)
      def _copy_group():
        for ki in range(num_kt):
          k0 = ki * tile_k
          for ni in range(num_nt):
            n0 = ni * tile_n
            c_in = pltpu.make_async_copy(
                dw0_hbm.at[g, pl.ds(k0, tile_k), pl.ds(n0, tile_n)],
                in_buf,
                sem_in.at[0],
            )
            c_in.start()
            c_in.wait()
            out_buf[...] = in_buf[...].astype(jnp.float32)
            c_out = pltpu.make_async_copy(
                out_buf,
                out_hbm.at[g, pl.ds(k0, tile_k), pl.ds(n0, tile_n)],
                sem_out.at[0],
            )
            c_out.start()
            c_out.wait()

      return None

    lax.fori_loop(0, num_groups, _body, None)

  vmem_cap = pltpu.get_tpu_info().vmem_capacity_bytes
  return pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct(out_f32.shape, jnp.float32),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(1,),
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.HBM),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          scratch_shapes=[
              pltpu.VMEM((tile_k, tile_n), jnp.bfloat16),
              pltpu.VMEM((tile_k, tile_n), jnp.float32),
              pltpu.SemaphoreType.DMA((1,)),
              pltpu.SemaphoreType.DMA((1,)),
          ],
      ),
      input_output_aliases={2: 0},
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=int(0.9 * vmem_cap)
      ),
      name="fill_empty_groups_bf16_to_f32",
  )(group_sizes, dw0_bf16, out_f32)


def _call_tgmm_v2_accum_f32(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    num_actual_groups: int,
    dw0_bf16: jax.Array,
    tile_info: tokamax_gmm_v2.TileSizes | tokamax_tgmm_v2.TileTgmmFn,
) -> jax.Array:
  """Computes ``f32(lhs^T @ rhs) + f32(dw0_bf16)`` in-kernel via ``tgmm_v2_fusible``."""
  if not _HAS_GMM_FUSER:
    return _call_tgmm_v2(
        lhs,
        rhs,
        group_sizes,
        num_actual_groups=num_actual_groups,
        tile_info=None,
        preferred_element_type=jnp.float32,
    ) + dw0_bf16.astype(jnp.float32)

  @tokamax_op_fusion.fuse
  def _fused_accum(lhs_in, rhs_in, gs_in, d0_in):
    d1_f32 = tokamax_gmm_fuser.tgmm_v2_fusible(
        lhs_in,
        rhs_in,
        gs_in,
        num_actual_groups,
        tile_info=tile_info,
        preferred_element_type=jnp.float32,
    )
    return d1_f32 + d0_in.astype(jnp.float32)

  out_f32 = _fused_accum(lhs, rhs, group_sizes, dw0_bf16)
  return _fill_empty_groups_bf16_to_f32(out_f32, dw0_bf16, group_sizes)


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
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  num_groups = w13.shape[0]
  _, w13_remat, _, w2_dgrad, w13_dgrad, tgmm_w13, tgmm_w2 = _resolve_tiles(
      size_m, d_model, f_dim, tile_spec
  )

  # 1. Recompute w13 pre-activation [gate | up] (no w2 forward replay).
  pre_act_r2f = _call_gmm_v2(
      x,
      w13,
      group_sizes,
      tile_info=w13_remat,
      preferred_element_type=x.dtype,
  )

  # 2. dgrad_w2 + FP32 SwiGLU backward (+ optional row_scale grad).
  fuse_dgrad, num_lanes = _can_fuse_dgrad_w2_swiglu(
      size_m, f_dim, dout.dtype, w2_dgrad, has_row_scale=row_scale is not None
  )
  fuse_dw2 = _can_fuse_dw2_prologue(size_m, f_dim, x.dtype, tgmm_w2)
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
      preferred_element_type=w13.dtype,
      partial_sum=dw13_accum,
  )

  if fuse_dw2 and hidden_rf is None:
    gate_bf16 = pre_act_r2f[:, :f_dim]
    up_bf16 = pre_act_r2f[:, f_dim:]
    tgmm_kwargs: dict[str, object] = dict(preferred_element_type=w2.dtype)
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
        preferred_element_type=w2.dtype,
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
  if (
      os.environ.get("TT_BF16_DIRECT_3D_GMM", "0") == "1"
      and d_model >= 1024
      and d_model % 1024 == 0
      and size_m % 16 == 0
  ):
    from torchtitan.experiments.tpu.kernels.bf16_gmm_3d_out import (
        bf16_gmm_3d_out,
    )

    out_3d = bf16_gmm_3d_out(
        hidden_rf, w2, group_sizes, transpose_rhs=False
    )
  else:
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


def _gather_x_2d_from_3d(
    x_tokens: jax.Array,
    token_indices: jax.Array,
    start_count: jax.Array,
    cap: int,
    gather_block_size: int,
) -> jax.Array:
  """Gathers routed 2D rows `[cap, D]` from 3D token rows `[G, D//128, 128]`."""
  from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
      ragged_gather_tc,
      roe_gather_out_2d,
      safe_gather_block_size,
  )

  d_dim = x_tokens.shape[1] * x_tokens.shape[2]
  itemsize = jnp.dtype(x_tokens.dtype).itemsize
  if roe_gather_out_2d(cap, itemsize, False):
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
        x_tokens,
        token_indices,
        start=start_count[0],
        num_tokens=start_count[1],
        max_out_tokens=cap,
        block_size=eff_block,
        out_2d=True,
    )
  out3d = ragged_gather_tc(
      x_tokens,
      token_indices,
      start=start_count[0],
      num_tokens=start_count[1],
      max_out_tokens=cap,
      block_size=gather_block_size,
  )
  return out3d.reshape(cap, d_dim)


@pallas.jax_op("tt_experts::gmm_v2_swiglu_combine_dxc_fwd")
def _gmm_v2_swiglu_combine_dxc_fwd(
    x_tokens: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    token_indices: jax.Array,
    start_count: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    cap: int,
    gather_block_size: int,
    num_out_tokens: int,
    top_k: int,
    reduce_block_size: int,
) -> jax.Array:
  """Direct-3D BF16 RoE forward (`gather -> w13+silu*rs -> w2_3d -> combine`).

  Eliminates both forward and backward `repack_2d_to_3d_valid_tc` kernels by
  having `w2_fwd` and `w13_dgrad` emit 3D `[cap, D//128, 128]` directly.
  """
  from torchtitan.experiments.tpu.kernels.bf16_gmm_3d_out import (
      bf16_gmm_3d_out,
  )
  from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
      RaggedGatherReduceMetadata,
      ragged_gather_reduce_tc,
  )

  x = _gather_x_2d_from_3d(
      x_tokens, token_indices, start_count, cap, gather_block_size
  )
  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  w13_fwd, *_ = _resolve_tiles(size_m, d_model, f_dim)
  hidden_rf = _call_w13_silu_scaled_fused(
      x, w13, group_sizes, row_scale, tile_info=w13_fwd
  )
  out_3d = bf16_gmm_3d_out(hidden_rf, w2, group_sizes, transpose_rhs=False)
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


@pallas.jax_op("tt_experts::gmm_v2_swiglu_combine_dxc_bwd")
def _gmm_v2_swiglu_combine_dxc_bwd(
    grad_y: jax.Array,
    x_tokens: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    token_indices: jax.Array,
    start_count: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    cap: int,
    gather_block_size: int,
    num_out_tokens: int,
    top_k: int,
    reduce_block_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Direct-3D BF16 backward: returns `(dx_tokens_3d, dw13, dw2, d_row_scale)`."""
  from torchtitan.experiments.tpu.kernels.bf16_bwd_gather import (
      linear_bwd_dgrad_bf16,
  )
  from torchtitan.experiments.tpu.kernels.bf16_gmm_3d_out import (
      bf16_gmm_3d_out,
  )
  from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
      RaggedGatherReduceMetadata,
      ragged_gather_reduce_tc,
  )

  x = _gather_x_2d_from_3d(
      x_tokens, token_indices, start_count, cap, gather_block_size
  )
  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  num_groups = w13.shape[0]
  _, w13_remat, _, _, _, tgmm_w13, tgmm_w2 = _resolve_tiles(
      size_m, d_model, f_dim
  )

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
      row_scale,
  )
  dx_3d = bf16_gmm_3d_out(
      dgate_up_r2f, w13, group_sizes, transpose_rhs=True
  )
  meta = RaggedGatherReduceMetadata(
      src_rows=src_rows,
      tokens=tokens,
      blocks=blocks,
      block_size=reduce_block_size,
      num_indices=token_indices.shape[0],
  )
  dx_tokens = ragged_gather_reduce_tc(
      dx_3d, meta, num_out_tokens=num_out_tokens, top_k=top_k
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
  return dx_tokens, dw13, dw2, d_row_scale


@pallas.jax_op("tt_experts::gmm_v2_swiglu_combine_dxc_bwd_accum")
def _gmm_v2_swiglu_combine_dxc_bwd_accum(
    grad_y: jax.Array,
    x_tokens: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    token_indices: jax.Array,
    start_count: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    cap: int,
    gather_block_size: int,
    num_out_tokens: int,
    top_k: int,
    reduce_block_size: int,
    dw13_prev: jax.Array,
    dw2_prev: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Direct-3D BF16 backward with fused FP32 ``+ dw_prev`` in ``tgmm_v2``."""
  from torchtitan.experiments.tpu.kernels.bf16_bwd_gather import (
      linear_bwd_dgrad_bf16,
  )
  from torchtitan.experiments.tpu.kernels.bf16_gmm_3d_out import (
      bf16_gmm_3d_out,
  )
  from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
      RaggedGatherReduceMetadata,
      ragged_gather_reduce_tc,
  )

  x = _gather_x_2d_from_3d(
      x_tokens, token_indices, start_count, cap, gather_block_size
  )
  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  num_groups = w13.shape[0]
  _, w13_remat, *_ = _resolve_tiles(size_m, d_model, f_dim)
  tgmm_w13_accum, tgmm_w2_accum = _resolve_tgmm_accum_tiles(
      size_m, d_model, f_dim
  )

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
      row_scale,
  )
  dx_3d = bf16_gmm_3d_out(
      dgate_up_r2f, w13, group_sizes, transpose_rhs=True
  )
  meta = RaggedGatherReduceMetadata(
      src_rows=src_rows,
      tokens=tokens,
      blocks=blocks,
      block_size=reduce_block_size,
      num_indices=token_indices.shape[0],
  )
  dx_tokens = ragged_gather_reduce_tc(
      dx_3d, meta, num_out_tokens=num_out_tokens, top_k=top_k
  )
  dw13_f32 = _call_tgmm_v2_accum_f32(
      x,
      dgate_up_r2f,
      group_sizes,
      num_actual_groups=num_groups,
      dw0_bf16=dw13_prev,
      tile_info=tgmm_w13_accum,
  )
  dw2_f32 = _call_tgmm_v2_accum_f32(
      hidden_rf,
      dout_2d,
      group_sizes,
      num_actual_groups=num_groups,
      dw0_bf16=dw2_prev,
      tile_info=tgmm_w2_accum,
  )
  d_row_scale = d_row_scale_m1.reshape(row_scale.shape).astype(row_scale.dtype)
  return dx_tokens, dw13_f32, dw2_f32, d_row_scale


def _combine_dxc_setup_context(ctx, inputs, output):
  del output
  (
      x_tokens,
      w13,
      w2,
      group_sizes,
      row_scale,
      token_indices,
      start_count,
      src_rows,
      tokens,
      blocks,
      cap,
      gather_block_size,
      num_out_tokens,
      top_k,
      reduce_block_size,
  ) = inputs
  ctx.save_for_backward(
      x_tokens,
      w13,
      w2,
      group_sizes,
      row_scale,
      token_indices,
      start_count,
      src_rows,
      tokens,
      blocks,
  )
  ctx.dxc_static = (
      cap,
      gather_block_size,
      num_out_tokens,
      top_k,
      reduce_block_size,
  )


def _combine_dxc_backward(ctx, grad_output):
  (
      x_tokens,
      w13,
      w2,
      group_sizes,
      row_scale,
      token_indices,
      start_count,
      src_rows,
      tokens,
      blocks,
  ) = ctx.saved_tensors
  cap, gather_block_size, num_out_tokens, top_k, reduce_block_size = (
      ctx.dxc_static
  )
  dx_tokens, dw13, dw2, d_row_scale = _gmm_v2_swiglu_combine_dxc_bwd(
      grad_output.bfloat16().contiguous(),
      x_tokens,
      w13,
      w2,
      group_sizes,
      row_scale,
      token_indices,
      start_count,
      src_rows,
      tokens,
      blocks,
      cap,
      gather_block_size,
      num_out_tokens,
      top_k,
      reduce_block_size,
  )
  return (
      dx_tokens,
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
      None,
  )


_gmm_v2_swiglu_combine_dxc_fwd.register_autograd(
    _combine_dxc_backward, setup_context=_combine_dxc_setup_context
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
      row_scale,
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


@pallas.jax_op("tt_experts::gmm_v2_swiglu_combine_bwd_accum")
def _gmm_v2_swiglu_combine_bwd_accum(
    grad_y: jax.Array,
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    token_indices: jax.Array,
    start_count: jax.Array,
    dw13_prev: jax.Array,
    dw2_prev: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Like ``_gmm_v2_swiglu_combine_bwd`` with fused FP32 ``+ dw_prev`` in ``tgmm_v2``."""
  from torchtitan.experiments.tpu.kernels.bf16_bwd_gather import (
      linear_bwd_dgrad_bf16,
  )

  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  num_groups = w13.shape[0]
  _, w13_remat, _, _, w13_dgrad, _, _ = _resolve_tiles(size_m, d_model, f_dim)
  tgmm_w13_accum, tgmm_w2_accum = _resolve_tgmm_accum_tiles(
      size_m, d_model, f_dim
  )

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
      row_scale,
  )
  dx = _call_gmm_v2(
      dgate_up_r2f,
      w13,
      group_sizes,
      transpose_rhs=True,
      tile_info=w13_dgrad,
      preferred_element_type=grad_y.dtype,
  )
  dw13_f32 = _call_tgmm_v2_accum_f32(
      x,
      dgate_up_r2f,
      group_sizes,
      num_actual_groups=num_groups,
      dw0_bf16=dw13_prev,
      tile_info=tgmm_w13_accum,
  )
  dw2_f32 = _call_tgmm_v2_accum_f32(
      hidden_rf,
      dout_2d,
      group_sizes,
      num_actual_groups=num_groups,
      dw0_bf16=dw2_prev,
      tile_info=tgmm_w2_accum,
  )
  d_row_scale = d_row_scale_m1.reshape(row_scale.shape).astype(row_scale.dtype)
  return dx, dw13_f32, dw2_f32, d_row_scale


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


def gmm_v2_swiglu_combine_dxc_mlp(
    x_tokens: torch.Tensor,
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
    cap: int,
    gather_block_size: int,
    num_out_tokens: int,
    top_k: int,
    reduce_block_size: int,
) -> torch.Tensor:
  """Direct-3D BF16 forward/backward RoE MLP (no 2D->3D repack kernels)."""
  if group_sizes.dtype != torch.int32:
    group_sizes = group_sizes.to(torch.int32)
  return _gmm_v2_swiglu_combine_dxc_fwd(
      x_tokens,
      w13,
      w2,
      group_sizes,
      row_scale,
      token_indices,
      start_count,
      src_rows,
      tokens,
      blocks,
      cap,
      gather_block_size,
      num_out_tokens,
      top_k,
      reduce_block_size,
  )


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
    "gmm_v2_swiglu_combine_dxc_mlp",
    "gmm_v2_swiglu_combine_mlp",
    "gmm_v2_swiglu_mlp",
]
