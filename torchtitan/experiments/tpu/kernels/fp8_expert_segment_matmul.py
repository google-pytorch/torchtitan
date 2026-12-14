"""FP8 grouped matmul for dynamically routed TPU expert layers.

Same contract as `expert_segment_matmul.segment_matmul_pallas_2d`, but every
GEMM runs on FP8 operands through tokamax's Mosaic-TPU GMM/TGMM kernels. The
numerics follow MaxText's `quantization=fp8_full` recipe with the tokamax v1
GMM (`maxtext/kernels/megablox/ops.py`):

* forward ``Y = X @ W``: X quantized to e4m3 per row (over K); W to e4m3 per
  output column, one scale shared by every expert (over experts and K).
* dInput ``dX = dY @ W.T``: W's per-column scale is folded into dY, which is
  quantized to e5m2 per row (over N); the forward's raw e4m3 W is reused.
* dWeight ``dW = X.T @ dY``: X's per-row scale is folded into dY, which is
  quantized to e5m2 per column (over tokens); the forward's raw e4m3 X is
  reused.

Every operand is therefore quantized once per forward (and once more in the
activation-checkpoint recompute); autograd saves the FP8 values and scales
instead of the BF16 inputs, so the backward never re-reads or re-quantizes X
or W. The W1/W3 projections of a SwiGLU expert share their input, so
`fp8_paired_segment_matmul_pallas_2d` runs them as one GEMM over the
concatenated ``[W1 | W3]`` weight: X is quantized once, and dX comes out of a
single dInput GEMM instead of two GEMMs and an add.

All scales are absmax, computed in FP32 and applied by the kernels to their
FP32 accumulators. Quantization happens in XLA outside the kernels, with a
proper FP8 cast (tokamax's in-kernel quantizer rounds to integers, which is
meant for int8). FP8 residuals cross the torch boundary bitcast to int8.
"""

import dataclasses
import os
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.gmm_v2 import gmm_v2 as tokamax_gmm_v2
from tokamax._src.ops.gmm_v2 import tgmm_v2 as tokamax_tgmm_v2
from tokamax._src.ops.ragged_dot import pallas_mosaic_tpu_kernel as tokamax_gmm
import torch
from torch_tpu._internal import pallas
from torchtitan.experiments.tpu.kernels import fp8_scale
from torchtitan.experiments.tpu.kernels import pallas_vmem
from torchtitan.experiments.tpu.kernels.pallas_naming import call_named

try:
    from tokamax._src.ops.gmm_v2 import gmm_fuser as tokamax_gmm_fuser
    from tokamax.ops import op_fusion as tokamax_op_fusion

    _HAS_GMM_FUSER = hasattr(tokamax_gmm_fuser, "gmm_v2_fusible")
except ImportError:
    tokamax_gmm_fuser = None
    tokamax_op_fusion = None
    _HAS_GMM_FUSER = False

FWD_DTYPE = jnp.float8_e4m3fn
BWD_DTYPE = jnp.float8_e5m2
_PRECISION = (jax.lax.Precision.DEFAULT, jax.lax.Precision.DEFAULT)

Tiling = tuple[int, int, int]


def _quant_vmem_limit_bytes() -> int:
    return int(0.75 * pallas_vmem.vmem_limit_bytes())


def _quantize(
    x: jax.Array, qdtype: jnp.dtype, axis: int | tuple[int, ...]
) -> tuple[jax.Array, jax.Array]:
    """Absmax-quantizes `x`, one FP32 scale per slice along reduced `axis`."""
    amax = jnp.max(jnp.abs(x), axis=axis, keepdims=True).astype(jnp.float32)
    scale = fp8_scale.scale_from_amax(amax, qdtype)
    return (x.astype(jnp.float32) / scale).astype(qdtype), scale


def _resolve(tiling: Tiling, k_dim: int, n_dim: int) -> Tiling:
    """Zero-valued K/N tiles select the full dimension."""
    tm, tk, tn = tiling
    return tm, tk if tk > 0 else k_dim, tn if tn > 0 else n_dim


def _clamp_v1_drhs_tk(tk: int, k_dim: int, m_rows: int) -> int:
    """Keep tokamax v1 tgmm's subchannel_iters = max(1, tk // M) == 1."""
    if tk < 2 * m_rows:
        return tk
    limit = 2 * m_rows - 1
    for cand in range((min(tk, limit) // 128) * 128, 0, -128):
        if k_dim % cand == 0:
            return cand
    aligned = (limit // 128) * 128
    return aligned if aligned > 0 else max(1, m_rows)


def quantize_operands(
    lhs: jax.Array, rhs: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Returns ``(lhs_q [M,K], lhs_scale [M,1], rhs_q [G,K,N], rhs_scale [1,N])``."""
    lhs_q, lhs_scale = _quantize(lhs, FWD_DTYPE, axis=1)
    rhs_q, rhs_scale = _quantize(rhs, FWD_DTYPE, axis=(0, 1))
    return lhs_q, lhs_scale, rhs_q, rhs_scale.reshape(1, -1)


def has_fp8_mxu() -> bool:
    """Returns True if the active TPU supports native FP8 x FP8 MXU ops."""
    try:
        return pltpu.get_tpu_info().fp8_ops_per_second > 0
    except Exception:  # pylint: disable=broad-exception-caught
        return False


def _v2_tile_info(
    tiling: Tiling,
    m_rows: int,
    k_dim: int,
    n_dim: int,
    *,
    fuse_act: bool = False,
) -> tokamax_gmm_v2.TileSizes | None:
    """Builds a v2 TileSizes from ``tiling``, or None to use Tokamax auto-tiling."""
    tm, tk, tn = tiling
    if tm <= 0:
        return None
    out_n = n_dim // 2 if fuse_act else n_dim
    tk = tk if tk > 0 else k_dim
    if tn <= 0:
        tn = out_n
    elif fuse_act:
        # Fused gate/up activation tiles each half (width F = n_dim // 2).
        tn = min(tn // 2 if tn >= 256 else tn, out_n)
    bucket_base = 256 if (tm >= 768 and tm % 256 == 0) else min(128, tm)
    if (
        tm > m_rows
        or tk > k_dim
        or tn > out_n
        or tm % bucket_base != 0
        or tk % 128 != 0
        or tn % 128 != 0
        or (fuse_act and out_n % tn != 0)
    ):
        return None
    ts_kwargs = dict(
        tile_m=tm,
        tile_k=tk,
        tile_n=tn,
        bucket_base=bucket_base,
        lhs_buffer_count=2,
    )
    if any(
        f.name == "rhs_buffer_count"
        for f in dataclasses.fields(tokamax_gmm_v2.TileSizes)
    ):
        ts_kwargs["rhs_buffer_count"] = 2
    return tokamax_gmm_v2.TileSizes(**ts_kwargs)


def fp8_gmm_fwd_quantized(
    lhs_q: jax.Array,
    lhs_scale: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    tiling: Tiling,
    out_dtype: jnp.dtype,
    interpret: bool = False,
    use_gmm_v2: bool = False,
) -> jax.Array:
    """``lhs[M, K] @ rhs[G, K, N]`` per group, on pre-quantized e4m3 operands."""
    num_groups, k_dim, n_dim = rhs_q.shape
    if use_gmm_v2:
        kwargs: dict[str, object] = dict(
            lhs_scale=lhs_scale,
            preferred_element_type=jnp.dtype(out_dtype),
            acc_dtype=jnp.float32,
            maybe_quantize_lhs=False,
            zero_initialize=True,
        )
        tile_info = _v2_tile_info(tiling, lhs_q.shape[0], k_dim, n_dim)
        if tile_info is not None:
            kwargs["tile_info"] = tile_info
        return call_named(
            tokamax_gmm_v2.gmm_v2,
            "fp8_moe_gmm_v2_fwd",
            lhs_q,
            rhs_q,
            group_sizes,
            jnp.broadcast_to(
                rhs_scale.reshape(1, 1, 1, n_dim), (num_groups, 1, 1, n_dim)
            ),
            **kwargs,
        )
    # tokamax v1 wants one scale per (group, column); the column scale is shared.
    rhs_scale = jnp.broadcast_to(rhs_scale[None], (num_groups, 1, n_dim))
    return call_named(
        tokamax_gmm.gmm,
        "fp8_moe_gmm_fwd",
        tokamax_gmm.QArray(qvalue=lhs_q, scale=lhs_scale),
        tokamax_gmm.QArray(qvalue=rhs_q, scale=rhs_scale),
        group_sizes,
        precision=_PRECISION,
        out_dtype=out_dtype,
        tiling=_resolve(tiling, k_dim, n_dim),
        interpret=interpret,
    )


def _routed_rows(num_rows: int, group_sizes: jax.Array) -> jax.Array:
    """``[M, 1]`` mask of the rows inside ``group_sizes`` (``row < sum``)."""
    count = jnp.sum(group_sizes.astype(jnp.int32))
    return (jnp.arange(num_rows, dtype=jnp.int32) < count)[:, None]


_BWD_QUANT_TILE_M = 256


def _row_quant_kernel(valid_ref, x_ref, q_ref, scale_ref):
    tile_m, k_dim = x_ref.shape
    valid = valid_ref[0]
    row_base = pl.program_id(0) * tile_m
    is_valid_2d = (
        row_base + jax.lax.broadcasted_iota(jnp.int32, (tile_m, k_dim), 0)
    ) < valid
    x_clean = jnp.where(is_valid_2d, x_ref[...].astype(jnp.float32), 0.0)
    row_amax = jnp.max(jnp.abs(x_clean), axis=1, keepdims=True)
    row_scale = fp8_scale.scale_from_amax(row_amax, FWD_DTYPE)
    inv_row_scale = 1.0 / row_scale
    q_ref[...] = (x_clean * inv_row_scale).astype(FWD_DTYPE)
    scale_ref[...] = row_scale


def _quantize_rows_pallas(
    x: jax.Array,
    group_sizes: jax.Array,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-pass dynamic-grid Pallas per-row ``e4m3`` quantization of ``x``.

    Skips padding tiles past ``sum(group_sizes)`` and masks rows past
    ``sum(group_sizes)`` on the boundary tile with ``jnp.where`` so NaNs in
    stale EP receive-buffer tails cannot corrupt active rows or scales.
    """
    rows, k_dim = x.shape
    if not _can_use_pallas_bwd_quant(
        rows, k_dim, use_gmm_v2=True, interpret=interpret, swiglu=False
    ):
        routed = _routed_rows(rows, group_sizes)
        x_clean = jnp.where(routed, x.astype(jnp.float32), 0.0)
        return _quantize(x_clean, FWD_DTYPE, axis=1)
    # On TPU7x (57.6 MiB scoped VMEM), tile_m=256 fits comfortably even at
    # D=7168 (17.6 MiB). On v6e (16 MiB scoped VMEM), cap via `_bwd_quant_tile_m`.
    tile_m = (
        _row_quant_tile_m(rows, _BWD_QUANT_TILE_M)
        if has_fp8_mxu()
        else _bwd_quant_tile_m(rows, k_dim, swiglu=False)
    )
    max_tiles = rows // tile_m
    valid_count = jnp.sum(group_sizes, dtype=jnp.int32)
    num_tiles = jnp.clip((valid_count + (tile_m - 1)) // tile_m, 1, max_tiles)
    valid_1 = valid_count.reshape(1)
    return pl.pallas_call(
        _row_quant_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_tiles,),
            in_specs=[pl.BlockSpec((tile_m, k_dim), lambda i, _: (i, 0))],
            out_specs=[
                pl.BlockSpec((tile_m, k_dim), lambda i, _: (i, 0)),
                pl.BlockSpec((tile_m, 1), lambda i, _: (i, 0)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((rows, k_dim), FWD_DTYPE),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_quant_vmem_limit_bytes(),
        ),
        name="fp8_row_quantize",
    )(valid_1, x)


def _bwd_dlhs_quant_and_col_amax_kernel(
    meta_ref,
    dout_ref,
    lhs_scale_ref,
    rhs_scale_ref,
    dlhs_q_ref,
    dlhs_scale_ref,
    col_amax_ref,
    amax_scratch_ref,
):
    tile_m, n_dim = dout_ref.shape
    valid = meta_ref[0]
    last_tile = meta_ref[1] - 1
    pid = pl.program_id(0)
    dout_f32 = dout_ref[...].astype(jnp.float32)
    lhs_f32 = lhs_scale_ref[...].astype(jnp.float32)

    def _mask_tail(pair):
        d, s = pair
        row_base = pid * tile_m
        is_valid_2d = (
            row_base + jax.lax.broadcasted_iota(jnp.int32, (tile_m, n_dim), 0)
        ) < valid
        is_valid_col = (
            row_base + jax.lax.broadcasted_iota(jnp.int32, (tile_m, 1), 0)
        ) < valid
        return jnp.where(is_valid_2d, d, 0.0), jnp.where(is_valid_col, s, 0.0)

    dout_clean, lhs_s = jax.lax.cond(
        pid == last_tile, _mask_tail, lambda pair: pair, (dout_f32, lhs_f32)
    )
    rhs_s = rhs_scale_ref[0:1, :].astype(jnp.float32)

    dlhs_val = dout_clean * rhs_s
    row_amax = jnp.max(jnp.abs(dlhs_val), axis=1, keepdims=True)
    row_scale = fp8_scale.scale_from_amax(row_amax, BWD_DTYPE)
    inv_row_scale = 1.0 / row_scale
    dlhs_q_ref[...] = (dlhs_val * inv_row_scale).astype(BWD_DTYPE)
    dlhs_scale_ref[...] = row_scale

    drhs_abs = jnp.abs(dout_clean * lhs_s)
    acc = drhs_abs[0:8, :]
    for k in range(1, tile_m // 8):
        acc = jnp.maximum(acc, drhs_abs[k * 8 : (k + 1) * 8, :])

    @pl.when(pid == 0)
    def _init_amax():
        amax_scratch_ref[...] = acc

    @pl.when(pid > 0)
    def _update_amax():
        amax_scratch_ref[...] = jnp.maximum(amax_scratch_ref[...], acc)

    @pl.when(pid == last_tile)
    def _store_amax():
        col_amax_ref[...] = amax_scratch_ref[...]


def _bwd_drhs_quant_kernel(
    meta_ref,
    dout_ref,
    lhs_scale_ref,
    inv_drhs_scale_ref,
    drhs_q_ref,
):
    tile_m, n_dim = dout_ref.shape
    valid = meta_ref[0]
    last_tile = meta_ref[1] - 1
    pid = pl.program_id(0)
    dout_f32 = dout_ref[...].astype(jnp.float32)
    lhs_f32 = lhs_scale_ref[...].astype(jnp.float32)

    def _mask_tail(pair):
        d, s = pair
        row_base = pid * tile_m
        is_valid_2d = (
            row_base + jax.lax.broadcasted_iota(jnp.int32, (tile_m, n_dim), 0)
        ) < valid
        is_valid_col = (
            row_base + jax.lax.broadcasted_iota(jnp.int32, (tile_m, 1), 0)
        ) < valid
        return jnp.where(is_valid_2d, d, 0.0), jnp.where(is_valid_col, s, 0.0)

    dout_clean, lhs_s = jax.lax.cond(
        pid == last_tile, _mask_tail, lambda pair: pair, (dout_f32, lhs_f32)
    )
    inv_s = inv_drhs_scale_ref[0:1, :].astype(jnp.float32)
    drhs_q_ref[...] = (dout_clean * lhs_s * inv_s).astype(BWD_DTYPE)


def _bwd_drhs_from_scaled_kernel(
    meta_ref,
    scaled_dout_ref,
    inv_drhs_scale_ref,
    drhs_q_ref,
):
    tile_m, n_dim = scaled_dout_ref.shape
    valid = meta_ref[0]
    last_tile = meta_ref[1] - 1
    pid = pl.program_id(0)
    val_f32 = scaled_dout_ref[...].astype(jnp.float32)

    def _mask_tail(v):
        row_base = pid * tile_m
        is_valid_2d = (
            row_base + jax.lax.broadcasted_iota(jnp.int32, (tile_m, n_dim), 0)
        ) < valid
        return jnp.where(is_valid_2d, v, 0.0)

    val = jax.lax.cond(pid == last_tile, _mask_tail, lambda v: v, val_f32)
    inv_s = inv_drhs_scale_ref[0:1, :].astype(jnp.float32)
    drhs_q_ref[...] = (val * inv_s).astype(BWD_DTYPE)


def _bwd_quant_tile_m(rows: int, n_dim: int, *, swiglu: bool = False) -> int:
    """Chooses row tile size so backward-quant Pallas kernels fit TPU VMEM."""
    cap = 256 if (n_dim >= 4096 if swiglu else n_dim > 4096) else 512
    tile_m = min(cap, rows)
    while tile_m > 32 and rows % tile_m != 0:
        tile_m //= 2
    return tile_m


def _can_use_pallas_bwd_quant(
    rows: int,
    n_dim: int,
    use_gmm_v2: bool,
    interpret: bool,
    *,
    swiglu: bool = False,
) -> bool:
    if not use_gmm_v2 or interpret or n_dim % 128 != 0 or rows < 32:
        return False
    if swiglu and (n_dim // 2) % 128 != 0:
        return False
    tile_m = _bwd_quant_tile_m(rows, n_dim, swiglu=swiglu)
    return tile_m >= 32 and tile_m % 32 == 0 and rows % tile_m == 0


def _quantize_bwd_operands_pallas(
    dout: jax.Array,
    lhs_scale: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Dynamic-grid Pallas quantization of ``dout`` for both dInput and dWeight.

    Skips all padding tiles past ``sum(group_sizes)``, computes ``dlhs``
    row-quantized ``e5m2`` and accumulates masked column absmax in VMEM scratch
    (writing only ``(8, N)`` once to HBM) in a single pass over ``dout``,
    followed by one dynamic-grid pass for ``drhs`` ``e5m2``.
    """
    rows, n_dim = dout.shape
    tile_m = _bwd_quant_tile_m(rows, n_dim, swiglu=False)
    max_tiles = rows // tile_m
    valid_count = jnp.sum(group_sizes, dtype=jnp.int32)
    num_tiles = jnp.clip((valid_count + (tile_m - 1)) // tile_m, 1, max_tiles)
    valid_1 = valid_count.reshape(1)
    meta_2 = jnp.stack([valid_count, num_tiles])
    lhs_scale_2d = lhs_scale.astype(jnp.float32).reshape(rows, 1)
    rhs_scale_8 = jnp.repeat(
        rhs_scale.astype(jnp.float32).reshape(1, n_dim), 8, axis=0
    )

    dlhs_dout, dlhs_dout_scale, col_amax_8 = pl.pallas_call(
        _bwd_dlhs_quant_and_col_amax_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_tiles,),
            in_specs=[
                pl.BlockSpec((tile_m, n_dim), lambda i, _: (i, 0)),
                pl.BlockSpec((tile_m, 1), lambda i, _: (i, 0)),
                pl.BlockSpec((8, n_dim), lambda i, _: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((tile_m, n_dim), lambda i, _: (i, 0)),
                pl.BlockSpec((tile_m, 1), lambda i, _: (i, 0)),
                pl.BlockSpec((8, n_dim), lambda i, _: (0, 0)),
            ],
            scratch_shapes=[pltpu.VMEM((8, n_dim), jnp.float32)],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((rows, n_dim), BWD_DTYPE),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
            jax.ShapeDtypeStruct((8, n_dim), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_quant_vmem_limit_bytes(),
        ),
        name="fp8_bwd_dlhs_quant_and_amax",
    )(meta_2, dout, lhs_scale_2d, rhs_scale_8)

    col_amax = jnp.max(col_amax_8, axis=0, keepdims=True)
    drhs_dout_scale = fp8_scale.scale_from_amax(col_amax, BWD_DTYPE)
    inv_drhs_scale_8 = jnp.repeat(
        (1.0 / drhs_dout_scale).astype(jnp.float32), 8, axis=0
    )

    drhs_dout = pl.pallas_call(
        _bwd_drhs_quant_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_tiles,),
            in_specs=[
                pl.BlockSpec((tile_m, n_dim), lambda i, _: (i, 0)),
                pl.BlockSpec((tile_m, 1), lambda i, _: (i, 0)),
                pl.BlockSpec((8, n_dim), lambda i, _: (0, 0)),
            ],
            out_specs=pl.BlockSpec((tile_m, n_dim), lambda i, _: (i, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((rows, n_dim), BWD_DTYPE),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_quant_vmem_limit_bytes(),
        ),
        name="fp8_bwd_drhs_quant",
    )(meta_2, dout, lhs_scale_2d, inv_drhs_scale_8)
    return dlhs_dout, dlhs_dout_scale, drhs_dout, drhs_dout_scale


def _fp8_gmm_dlhs_v2(
    dlhs_dout: jax.Array,
    dlhs_dout_scale: jax.Array,
    rhs_q: jax.Array,
    group_sizes: jax.Array,
    dlhs_tiling: Tiling,
    dout_dtype: jnp.dtype,
) -> jax.Array:
    """Computes ``dInput`` via Tokamax ``gmm_v2`` from quantized ``dout``."""
    _, k_dim, n_dim = rhs_q.shape
    rows = dlhs_dout.shape[0]
    dlhs_kwargs: dict[str, object] = dict(
        lhs_scale=dlhs_dout_scale,
        preferred_element_type=jnp.dtype(dout_dtype),
        acc_dtype=jnp.float32,
        maybe_quantize_lhs=False,
        transpose_rhs=True,
        zero_initialize=True,
    )
    dlhs_tiles = _v2_tile_info(dlhs_tiling, rows, n_dim, k_dim)
    if dlhs_tiles is not None:
        dlhs_kwargs["tile_info"] = dlhs_tiles
    return call_named(
        tokamax_gmm_v2.gmm_v2,
        "fp8_moe_gmm_v2_dlhs",
        dlhs_dout,
        rhs_q,
        group_sizes,
        **dlhs_kwargs,
    )


def _fp8_gmm_drhs_v2(
    lhs_q: jax.Array,
    drhs_dout: jax.Array,
    drhs_dout_scale: jax.Array,
    group_sizes: jax.Array,
    drhs_tiling: Tiling,
    rhs_dtype: jnp.dtype,
    num_groups: int,
    *,
    partial_sum: jax.Array | None = None,
) -> jax.Array:
    """Computes ``dWeight`` via Tokamax ``tgmm_v2`` from quantized ``dout``."""
    rows, k_dim = lhs_q.shape
    n_dim = drhs_dout.shape[1]
    drhs_kwargs: dict[str, object] = dict(
        rhs_scale=drhs_dout_scale.reshape(1, 1, n_dim),
        preferred_element_type=jnp.dtype(rhs_dtype),
        acc_dtype=jnp.float32,
    )
    if partial_sum is not None:
        drhs_kwargs["partial_sum"] = partial_sum
    drhs_tiles = _v2_tile_info(drhs_tiling, rows, k_dim, n_dim)
    if drhs_tiles is not None:
        drhs_kwargs["tile_info"] = drhs_tiles
    return call_named(
        tokamax_tgmm_v2.tgmm_v2,
        "fp8_moe_tgmm_v2_drhs",
        lhs_q,
        drhs_dout,
        group_sizes,
        num_actual_groups=num_groups,
        **drhs_kwargs,
    )


def _quantize_bwd_dout(
    dout: jax.Array,
    lhs_scale: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    *,
    use_gmm_v2: bool,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Quantizes ``dout`` for ``dInput`` (per-row) and ``dWeight`` (per-col)."""
    n_dim = dout.shape[1]
    if _can_use_pallas_bwd_quant(dout.shape[0], n_dim, use_gmm_v2, interpret):
        return _quantize_bwd_operands_pallas(
            dout, lhs_scale, rhs_scale, group_sizes
        )
    routed = _routed_rows(dout.shape[0], group_sizes)
    dout_f32 = jnp.where(routed, dout.astype(jnp.float32), 0.0)
    dlhs_dout, dlhs_dout_scale = _quantize(dout_f32 * rhs_scale, BWD_DTYPE, 1)
    drhs_dout, drhs_dout_scale = _quantize(
        jnp.where(routed, dout_f32 * lhs_scale, 0.0), BWD_DTYPE, 0
    )
    return dlhs_dout, dlhs_dout_scale, drhs_dout, drhs_dout_scale


def _fp8_gmm_bwd_from_quantized_dout(
    dlhs_dout: jax.Array,
    dlhs_dout_scale: jax.Array,
    drhs_dout: jax.Array,
    drhs_dout_scale: jax.Array,
    lhs_q: jax.Array,
    rhs_q: jax.Array,
    group_sizes: jax.Array,
    dlhs_tiling: Tiling,
    drhs_tiling: Tiling,
    dout_dtype: jnp.dtype,
    rhs_dtype: jnp.dtype,
    interpret: bool = False,
    use_gmm_v2: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Runs dInput and dWeight FP8 grouped matmuls from pre-quantized ``dout``."""
    num_groups, k_dim, n_dim = rhs_q.shape
    rows = dlhs_dout.shape[0]
    if use_gmm_v2:
        grad_lhs = _fp8_gmm_dlhs_v2(
            dlhs_dout,
            dlhs_dout_scale,
            rhs_q,
            group_sizes,
            dlhs_tiling,
            dout_dtype,
        )
        grad_rhs = _fp8_gmm_drhs_v2(
            lhs_q,
            drhs_dout,
            drhs_dout_scale,
            group_sizes,
            drhs_tiling,
            rhs_dtype,
            num_groups,
        )
        return grad_lhs, grad_rhs

    grad_lhs = call_named(
        tokamax_gmm.gmm,
        "fp8_moe_gmm_dlhs",
        tokamax_gmm.QArray(qvalue=dlhs_dout, scale=dlhs_dout_scale),
        rhs_q,
        group_sizes,
        precision=_PRECISION,
        out_dtype=dout_dtype,
        tiling=_resolve(dlhs_tiling, n_dim, k_dim),
        transpose_rhs=True,
        interpret=interpret,
    )
    drhs_tm, drhs_tk, drhs_tn = _resolve(drhs_tiling, k_dim, n_dim)
    drhs_tk = _clamp_v1_drhs_tk(drhs_tk, k_dim, rows)
    grad_rhs = call_named(
        tokamax_gmm.tgmm,
        "fp8_moe_tgmm_drhs",
        jnp.swapaxes(lhs_q, 0, 1),
        tokamax_gmm.QArray(qvalue=drhs_dout, scale=drhs_dout_scale),
        group_sizes,
        precision=_PRECISION,
        out_dtype=rhs_dtype,
        tiling=(drhs_tm, drhs_tk, drhs_tn),
        num_actual_groups=num_groups,
        interpret=interpret,
    )
    return grad_lhs, grad_rhs


def fp8_gmm_bwd_quantized(
    dout: jax.Array,
    lhs_q: jax.Array,
    lhs_scale: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    dlhs_tiling: Tiling,
    drhs_tiling: Tiling,
    rhs_dtype: jnp.dtype,
    interpret: bool = False,
    use_gmm_v2: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Returns ``(dlhs[M, K], drhs[G, K, N])`` from the forward's FP8 operands."""
    dlhs_dout, dlhs_dout_scale, drhs_dout, drhs_dout_scale = _quantize_bwd_dout(
        dout,
        lhs_scale,
        rhs_scale,
        group_sizes,
        use_gmm_v2=use_gmm_v2,
        interpret=interpret,
    )
    return _fp8_gmm_bwd_from_quantized_dout(
        dlhs_dout,
        dlhs_dout_scale,
        drhs_dout,
        drhs_dout_scale,
        lhs_q,
        rhs_q,
        group_sizes,
        dlhs_tiling,
        drhs_tiling,
        dout.dtype,
        rhs_dtype,
        interpret=interpret,
        use_gmm_v2=use_gmm_v2,
    )


def fp8_gmm_fwd(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    tiling: Tiling,
    interpret: bool = False,
    use_gmm_v2: bool = False,
) -> jax.Array:
    """``lhs[M, K] @ rhs[G, K, N]`` per group, quantizing both operands."""
    return fp8_gmm_fwd_quantized(
        *quantize_operands(lhs, rhs),
        group_sizes,
        tiling,
        lhs.dtype,
        interpret=interpret,
        use_gmm_v2=use_gmm_v2,
    )


def fp8_gmm_bwd(
    dout: jax.Array,
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    dlhs_tiling: Tiling,
    drhs_tiling: Tiling,
    interpret: bool = False,
    use_gmm_v2: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """`fp8_gmm_bwd_quantized` on BF16 inputs, quantized as the forward does."""
    return fp8_gmm_bwd_quantized(
        dout,
        *quantize_operands(lhs, rhs),
        group_sizes,
        dlhs_tiling,
        drhs_tiling,
        rhs.dtype,
        interpret=interpret,
        use_gmm_v2=use_gmm_v2,
    )


# ---------------------------------------------------------------------------
# torch ops. The forward returns the FP8 residuals (bitcast to int8, which
# crosses the torch boundary everywhere) so autograd saves those, not BF16.
# ---------------------------------------------------------------------------


def _to_i8(x: jax.Array) -> jax.Array:
    return jax.lax.bitcast_convert_type(x, jnp.int8)


def _from_i8(x: jax.Array) -> jax.Array:
    # Pre-quantized weights arrive as e4m3 already. On TPU an s8 -> f8
    # bitcast-convert is a real copy, not a no-op, so skip it when possible.
    if x.dtype == FWD_DTYPE:
        return x
    return jax.lax.bitcast_convert_type(x, FWD_DTYPE)


def _fwd_with_residuals(
    lhs, rhs, group_sizes, tiling, interpret=False, use_gmm_v2=False
):
    lhs_q, lhs_scale, rhs_q, rhs_scale = quantize_operands(lhs, rhs)
    out = fp8_gmm_fwd_quantized(
        lhs_q,
        lhs_scale,
        rhs_q,
        rhs_scale,
        group_sizes,
        tiling,
        lhs.dtype,
        interpret=interpret,
        use_gmm_v2=use_gmm_v2,
    )
    return out, _to_i8(lhs_q), lhs_scale, _to_i8(rhs_q), rhs_scale


def _bwd_from_residuals(
    residuals,
    dout,
    dlhs_tiling,
    drhs_tiling,
    interpret=False,
    use_gmm_v2=False,
):
    lhs_q, lhs_scale, rhs_q, rhs_scale, group_sizes = residuals
    return fp8_gmm_bwd_quantized(
        dout,
        _from_i8(lhs_q),
        lhs_scale,
        _from_i8(rhs_q),
        rhs_scale,
        group_sizes,
        dlhs_tiling,
        drhs_tiling,
        dout.dtype,
        interpret=interpret,
        use_gmm_v2=use_gmm_v2,
    )


_Residuals = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]

# Every forward op takes all nine tiling ints -- forward, dInput, dWeight --
# plus ``use_gmm_v2`` (0=v1, 1=v2) so autograd can hand them to the backward op.
# torch's custom-op schema is inferred from annotations, which rules out varargs.


@pallas.jax_op("tt_experts::fp8_grouped_mm")
def _fp8_grouped_mm_fwd(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    fwd_tm: int,
    fwd_tk: int,
    fwd_tn: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> _Residuals:
    del dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    return _fwd_with_residuals(
        lhs,
        rhs,
        group_sizes,
        (fwd_tm, fwd_tk, fwd_tn),
        use_gmm_v2=bool(use_gmm_v2),
    )


@pallas.jax_op("tt_experts::fp8_paired_grouped_mm")
def _fp8_paired_grouped_mm_fwd(
    lhs: jax.Array,
    rhs_a: jax.Array,
    rhs_b: jax.Array,
    group_sizes: jax.Array,
    fwd_tm: int,
    fwd_tk: int,
    fwd_tn: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> _Residuals:
    del dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    # XLA fuses the concatenation into the FP8 cast that writes `rhs_q`.
    rhs = jnp.concatenate([rhs_a, rhs_b], axis=2)
    return _fwd_with_residuals(
        lhs,
        rhs,
        group_sizes,
        (fwd_tm, fwd_tk, fwd_tn),
        use_gmm_v2=bool(use_gmm_v2),
    )


@pallas.jax_op("tt_experts::fp8_grouped_mm_bwd")
def _fp8_grouped_mm_bwd(
    dout: jax.Array,
    lhs_q: jax.Array,
    lhs_scale: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> tuple[jax.Array, jax.Array]:
    return _bwd_from_residuals(
        (lhs_q, lhs_scale, rhs_q, rhs_scale, group_sizes),
        dout,
        (dlhs_tm, dlhs_tk, dlhs_tn),
        (drhs_tm, drhs_tk, drhs_tn),
        use_gmm_v2=bool(use_gmm_v2),
    )


@pallas.jax_op("tt_experts::fp8_paired_grouped_mm_bwd")
def _fp8_paired_grouped_mm_bwd(
    dout: jax.Array,
    lhs_q: jax.Array,
    lhs_scale: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    grad_lhs, grad_rhs = _bwd_from_residuals(
        (lhs_q, lhs_scale, rhs_q, rhs_scale, group_sizes),
        dout,
        (dlhs_tm, dlhs_tk, dlhs_tn),
        (drhs_tm, drhs_tk, drhs_tn),
        use_gmm_v2=bool(use_gmm_v2),
    )
    grad_a, grad_b = jnp.split(grad_rhs, 2, axis=2)
    return grad_lhs, grad_a, grad_b


def _register_autograd(fwd_op, bwd_op, num_weights: int) -> None:
    """Autograd that saves the forward's FP8 residuals instead of its inputs."""

    def setup_context(ctx, inputs, output):
        group_sizes = inputs[1 + num_weights]
        _, lhs_q, lhs_scale, rhs_q, rhs_scale = output
        ctx.mark_non_differentiable(lhs_q, lhs_scale, rhs_q, rhs_scale)
        ctx.save_for_backward(lhs_q, lhs_scale, rhs_q, rhs_scale, group_sizes)
        ctx.num_static = len(inputs) - (2 + num_weights)
        # Drop the forward tiling; the backward op takes dInput and dWeight's.
        ctx.bwd_tilings = tuple(inputs[2 + num_weights + 3 :])

    def backward(ctx, grad_out, *unused_residual_grads):
        del unused_residual_grads
        grads = bwd_op(grad_out, *ctx.saved_tensors, *ctx.bwd_tilings)
        # (lhs, *weights) grads, then group_sizes and the static ints.
        return tuple(grads) + (None,) * (1 + ctx.num_static)

    fwd_op.register_autograd(backward, setup_context=setup_context)


_register_autograd(_fp8_grouped_mm_fwd, _fp8_grouped_mm_bwd, num_weights=1)
_register_autograd(
    _fp8_paired_grouped_mm_fwd, _fp8_paired_grouped_mm_bwd, num_weights=2
)


# ---------------------------------------------------------------------------
# In-kernel lhs quantization. tokamax's GMM v2 can quantize BF16 lhs tiles to
# FP8 itself (absmax per row and 512-wide K block, applied to the FP32
# accumulator), which removes the standalone amax and cast passes over the
# T*K routed rows that feed the forward GEMM. The backward still needs the
# row-quantized X for dW, so the op also returns it; in the forward that is
# not activation-checkpointed nothing consumes it and XLA drops that pass,
# leaving one quantization of X (in the recompute) instead of two.
# ---------------------------------------------------------------------------


def fp8_gmm_fwd_fused_lhs(
    lhs: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    out_dtype: jnp.dtype,
    tiling: Tiling = (0, 0, 0),
) -> jax.Array:
    """``lhs[M, K] @ rhs[G, K, N]`` with lhs quantized inside the GMM v2 kernel."""
    num_groups, k_dim, n_dim = rhs_q.shape
    kwargs: dict[str, object] = dict(
        preferred_element_type=jnp.dtype(out_dtype),
        maybe_quantize_lhs=True,
        lhs_quant_dtype=jnp.dtype(FWD_DTYPE),
        zero_initialize=True,
    )
    tile_info = _v2_tile_info(tiling, lhs.shape[0], k_dim, n_dim)
    if tile_info is not None:
        kwargs["tile_info"] = tile_info
    return call_named(
        tokamax_gmm_v2.gmm_v2,
        "fp8_moe_gmm_fwd_fused_lhs",
        lhs,
        rhs_q,
        group_sizes,
        jnp.broadcast_to(
            rhs_scale.reshape(1, 1, 1, n_dim), (num_groups, 1, 1, n_dim)
        ),
        **kwargs,
    )


@pallas.jax_op("tt_experts::fp8_paired_grouped_mm_fq")
def _fp8_paired_grouped_mm_fq_fwd(
    lhs: jax.Array,
    rhs_a: jax.Array,
    rhs_b: jax.Array,
    group_sizes: jax.Array,
    fwd_tm: int,
    fwd_tk: int,
    fwd_tn: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> _Residuals:
    del dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    rhs = jnp.concatenate([rhs_a, rhs_b], axis=2)
    lhs_q, lhs_scale, rhs_q, rhs_scale = quantize_operands(lhs, rhs)
    fwd_tiling = (fwd_tm, fwd_tk, fwd_tn) if use_gmm_v2 else (0, 0, 0)
    out = fp8_gmm_fwd_fused_lhs(
        lhs, rhs_q, rhs_scale, group_sizes, lhs.dtype, tiling=fwd_tiling
    )
    return out, _to_i8(lhs_q), lhs_scale, _to_i8(rhs_q), rhs_scale


_register_autograd(
    _fp8_paired_grouped_mm_fq_fwd, _fp8_paired_grouped_mm_bwd, num_weights=2
)


# ---------------------------------------------------------------------------
# SwiGLU into W2: the op takes the paired W1/W3 output ``[gate | up]`` and
# runs ``silu(gate) * up`` -> per-row e4m3 quantization -> W2 GEMM. With
# ``fused_quant`` a Pallas kernel produces the FP8 hidden and its scales in one
# pass over ``[gate | up]``; the BF16 hidden never reaches HBM. The backward
# returns ``d[gate | up]`` in the paired op's layout, so no split or concat
# sits between the two ops.
# ---------------------------------------------------------------------------

_SWIGLU_QUANT_TILE_M = 256


def _swiglu_f32(gate_up: jax.Array) -> jax.Array:
    gate, up = jnp.split(gate_up.astype(jnp.float32), 2, axis=-1)
    return jax.nn.silu(gate) * up


def _swiglu_quant_kernel(gate_up_ref, q_ref, scale_ref):
    hidden = _swiglu_f32(gate_up_ref[...])
    amax = jnp.max(jnp.abs(hidden), axis=1, keepdims=True)
    scale = fp8_scale.scale_from_amax(amax, FWD_DTYPE)
    q_ref[...] = (hidden / scale).astype(FWD_DTYPE)
    scale_ref[...] = scale


def _active_row_tiles(
    group_sizes: jax.Array, rows: int, tile_m: int
) -> jax.Array:
    """Dynamic grid size covering ``sum(group_sizes)`` rows, clamped to ``[1, max_tiles]``."""
    max_tiles = pl.cdiv(rows, tile_m)
    valid = jnp.sum(group_sizes, dtype=jnp.int32)
    return jnp.clip((valid + (tile_m - 1)) // tile_m, 1, max_tiles)


def _row_quant_tile_m(rows: int, cap: int = _SWIGLU_QUANT_TILE_M) -> int:
    """Largest power-of-two tile ``<= cap`` dividing ``rows`` (floor 32)."""
    tile_m = min(cap, rows)
    while tile_m > 32 and rows % tile_m != 0:
        tile_m //= 2
    return tile_m


def swiglu_quantize(
    gate_up: jax.Array,
    fused: bool,
    interpret: bool = False,
    group_sizes: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """``silu(gate) * up`` as ``(e4m3 [M, F], FP32 row scale [M, 1])``.

    When ``group_sizes`` is provided (and ``not interpret``), uses a dynamic
    Mosaic TPU grid to skip padding tail tiles past ``sum(group_sizes)``.
    """
    if not fused:
        return _quantize(_swiglu_f32(gate_up), FWD_DTYPE, axis=1)
    rows, two_f = gate_up.shape
    tile_m = _row_quant_tile_m(rows)
    in_specs = [pl.BlockSpec((tile_m, two_f), lambda i: (i, 0))]
    out_specs = [
        pl.BlockSpec((tile_m, two_f // 2), lambda i: (i, 0)),
        pl.BlockSpec((tile_m, 1), lambda i: (i, 0)),
    ]
    out_shape = [
        jax.ShapeDtypeStruct((rows, two_f // 2), FWD_DTYPE),
        jax.ShapeDtypeStruct((rows, 1), jnp.float32),
    ]
    if group_sizes is not None and not interpret:
        num_tiles = _active_row_tiles(group_sizes, rows, tile_m)
        return pl.pallas_call(
            _swiglu_quant_kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(num_tiles,),
                in_specs=in_specs,
                out_specs=out_specs,
            ),
            out_shape=out_shape,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",)
            ),
            name="fp8_swiglu_quantize",
        )(gate_up)
    return pl.pallas_call(
        _swiglu_quant_kernel,
        grid=(pl.cdiv(rows, tile_m),),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="fp8_swiglu_quantize",
    )(gate_up)


def _swiglu_grad(gate_up, d_hidden):
    """``d[gate | up]`` of ``silu(gate) * up`` (BF16 out, FP32 math)."""
    num_hidden = gate_up.shape[-1] // 2
    gate = gate_up[:, :num_hidden].astype(jnp.float32)
    up = gate_up[:, num_hidden:].astype(jnp.float32)
    d_hidden = d_hidden.astype(jnp.float32)
    sig = jax.nn.sigmoid(gate)
    d_gate = d_hidden * up * sig * (1.0 + gate * (1.0 - sig))
    d_up = d_hidden * gate * sig
    return d_gate.astype(gate_up.dtype), d_up.astype(gate_up.dtype)


def _swiglu_grad_kernel(gate_up_ref, d_hidden_ref, d_gate_up_ref):
    num_hidden = d_hidden_ref.shape[1]
    d_gate, d_up = _swiglu_grad(gate_up_ref[...], d_hidden_ref[...])
    d_gate_up_ref[:, :num_hidden] = d_gate
    d_gate_up_ref[:, num_hidden:] = d_up


def swiglu_grad(
    gate_up: jax.Array, d_hidden: jax.Array, fused: bool, interpret=False
) -> jax.Array:
    """``d[gate | up]``, in one Pallas pass when ``fused``."""
    if not fused:
        return jnp.concatenate(_swiglu_grad(gate_up, d_hidden), axis=-1)
    rows, two_f = gate_up.shape
    tile_m = min(_SWIGLU_QUANT_TILE_M, rows)
    return pl.pallas_call(
        _swiglu_grad_kernel,
        grid=(pl.cdiv(rows, tile_m),),
        in_specs=[
            pl.BlockSpec((tile_m, two_f), lambda i: (i, 0)),
            pl.BlockSpec((tile_m, two_f // 2), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((tile_m, two_f), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, two_f), gate_up.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="fp8_swiglu_grad",
    )(gate_up, d_hidden)


def _swiglu_grad_scaled_and_quant_kernel(
    meta_ref,
    gate_up_ref,
    d_hidden_ref,
    row_scale_ref,
    w13_scale_ref,
    x_scale_ref,
    d_rs_ref,
    dlhs_q_ref,
    dlhs_scale_ref,
    col_amax_ref,
    d_gu_scaled_ref,
    amax_scratch_ref,
):
    tile_m, two_f = gate_up_ref.shape
    num_hidden = two_f // 2
    valid = meta_ref[0]
    last_tile = meta_ref[1] - 1
    pid = pl.program_id(0)

    gu = gate_up_ref[...]
    gate_f32 = gu[:, :num_hidden].astype(jnp.float32)
    up_f32 = gu[:, num_hidden:].astype(jnp.float32)
    d_h_f32 = d_hidden_ref[...].astype(jnp.float32)
    rs_f32 = row_scale_ref[...].astype(jnp.float32)
    xs_f32 = x_scale_ref[...].astype(jnp.float32)

    def _mask_tail(vals):
        g, u, dh, r, x = vals
        row_base = pid * tile_m
        is_valid_f = (
            row_base
            + jax.lax.broadcasted_iota(jnp.int32, (tile_m, num_hidden), 0)
        ) < valid
        is_valid_col = (
            row_base + jax.lax.broadcasted_iota(jnp.int32, (tile_m, 1), 0)
        ) < valid
        return (
            jnp.where(is_valid_f, g, 0.0),
            jnp.where(is_valid_f, u, 0.0),
            jnp.where(is_valid_f, dh, 0.0),
            jnp.where(is_valid_col, r, 0.0),
            jnp.where(is_valid_col, x, 0.0),
        )

    gate, up, d_h, rs, xs = jax.lax.cond(
        pid == last_tile,
        _mask_tail,
        lambda vals: vals,
        (gate_f32, up_f32, d_h_f32, rs_f32, xs_f32),
    )

    sig = jax.nn.sigmoid(gate)
    silu_g = gate * sig
    hidden = silu_g * up
    d_rs_ref[...] = jnp.sum(d_h * hidden, axis=1, keepdims=True)

    d_u = d_h * rs
    d_gate = d_u * up * sig * (1.0 + gate * (1.0 - sig))
    d_up = d_u * silu_g

    # Per-row e5m2 quantization of [d_gate | d_up] * w13_scale in registers.
    w13_s = w13_scale_ref[0:1, :].astype(jnp.float32)
    dg_dlhs = d_gate * w13_s[:, :num_hidden]
    du_dlhs = d_up * w13_s[:, num_hidden:]
    row_amax = jnp.maximum(
        jnp.max(jnp.abs(dg_dlhs), axis=1, keepdims=True),
        jnp.max(jnp.abs(du_dlhs), axis=1, keepdims=True),
    )
    row_scale_q = fp8_scale.scale_from_amax(row_amax, BWD_DTYPE)
    inv_row_scale_q = 1.0 / row_scale_q
    dlhs_q_ref[:, :num_hidden] = (dg_dlhs * inv_row_scale_q).astype(BWD_DTYPE)
    dlhs_q_ref[:, num_hidden:] = (du_dlhs * inv_row_scale_q).astype(BWD_DTYPE)
    dlhs_scale_ref[...] = row_scale_q

    # Per-tile column absmax (accumulated in VMEM scratch) + BF16 scaled output
    # of [d_gate | d_up] * x_scale.
    dg_drhs = d_gate * xs
    du_drhs = d_up * xs
    d_gu_scaled_ref[:, :num_hidden] = dg_drhs.astype(gate_up_ref.dtype)
    d_gu_scaled_ref[:, num_hidden:] = du_drhs.astype(gate_up_ref.dtype)

    dg_abs = jnp.abs(dg_drhs)
    du_abs = jnp.abs(du_drhs)
    acc_g = dg_abs[0:8, :]
    acc_u = du_abs[0:8, :]
    for k in range(1, tile_m // 8):
        acc_g = jnp.maximum(acc_g, dg_abs[k * 8 : (k + 1) * 8, :])
        acc_u = jnp.maximum(acc_u, du_abs[k * 8 : (k + 1) * 8, :])

    @pl.when(pid == 0)
    def _init_amax():
        amax_scratch_ref[:, :num_hidden] = acc_g
        amax_scratch_ref[:, num_hidden:] = acc_u

    @pl.when(pid > 0)
    def _update_amax():
        amax_scratch_ref[:, :num_hidden] = jnp.maximum(
            amax_scratch_ref[:, :num_hidden], acc_g
        )
        amax_scratch_ref[:, num_hidden:] = jnp.maximum(
            amax_scratch_ref[:, num_hidden:], acc_u
        )

    @pl.when(pid == last_tile)
    def _store_amax():
        col_amax_ref[...] = amax_scratch_ref[...]


def swiglu_grad_scaled_and_quant(
    gate_up: jax.Array,
    d_hidden: jax.Array,
    row_scale: jax.Array,
    w13_scale: jax.Array,
    x_scale: jax.Array,
    group_sizes: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fused SwiGLU backward + W13 backward FP8 operand quantization.

    Computes ``d_row_scale``, W13 ``dlhs`` ``e5m2`` operands, and W13 ``drhs``
    ``e5m2`` operands on dynamic grids skipping padding tiles past
    ``sum(group_sizes)``, accumulating ``col_amax`` in VMEM scratch.
    """
    rows, two_f = gate_up.shape
    tile_m = _bwd_quant_tile_m(rows, two_f, swiglu=True)
    max_tiles = rows // tile_m
    valid_count = jnp.sum(group_sizes, dtype=jnp.int32)
    num_tiles = jnp.clip((valid_count + (tile_m - 1)) // tile_m, 1, max_tiles)
    valid_1 = valid_count.reshape(1)
    meta_2 = jnp.stack([valid_count, num_tiles])
    row_scale_2d = row_scale.astype(jnp.float32).reshape(rows, 1)
    x_scale_2d = x_scale.astype(jnp.float32).reshape(rows, 1)
    w13_scale_8 = jnp.repeat(
        w13_scale.astype(jnp.float32).reshape(1, two_f), 8, axis=0
    )

    d_rs_2d, dlhs_q, dlhs_scale, col_amax_8, d_gu_scaled = pl.pallas_call(
        _swiglu_grad_scaled_and_quant_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_tiles,),
            in_specs=[
                pl.BlockSpec((tile_m, two_f), lambda i, _: (i, 0)),
                pl.BlockSpec((tile_m, two_f // 2), lambda i, _: (i, 0)),
                pl.BlockSpec((tile_m, 1), lambda i, _: (i, 0)),
                pl.BlockSpec((8, two_f), lambda i, _: (0, 0)),
                pl.BlockSpec((tile_m, 1), lambda i, _: (i, 0)),
            ],
            out_specs=[
                pl.BlockSpec((tile_m, 1), lambda i, _: (i, 0)),
                pl.BlockSpec((tile_m, two_f), lambda i, _: (i, 0)),
                pl.BlockSpec((tile_m, 1), lambda i, _: (i, 0)),
                pl.BlockSpec((8, two_f), lambda i, _: (0, 0)),
                pl.BlockSpec((tile_m, two_f), lambda i, _: (i, 0)),
            ],
            scratch_shapes=[pltpu.VMEM((8, two_f), jnp.float32)],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
            jax.ShapeDtypeStruct((rows, two_f), BWD_DTYPE),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
            jax.ShapeDtypeStruct((8, two_f), jnp.float32),
            jax.ShapeDtypeStruct((rows, two_f), gate_up.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_quant_vmem_limit_bytes(),
        ),
        name="fp8_swiglu_grad_scaled_quant",
    )(meta_2, gate_up, d_hidden, row_scale_2d, w13_scale_8, x_scale_2d)

    valid_rows = jnp.arange(rows, dtype=jnp.int32) < valid_count
    d_row_scale = jnp.where(
        valid_rows, d_rs_2d.reshape(rows), 0.0
    ).astype(row_scale.dtype)

    col_amax = jnp.max(col_amax_8, axis=0, keepdims=True)
    drhs_scale = fp8_scale.scale_from_amax(col_amax, BWD_DTYPE)
    inv_drhs_scale_8 = jnp.repeat(
        (1.0 / drhs_scale).astype(jnp.float32), 8, axis=0
    )

    drhs_q = pl.pallas_call(
        _bwd_drhs_from_scaled_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_tiles,),
            in_specs=[
                pl.BlockSpec((tile_m, two_f), lambda i, _: (i, 0)),
                pl.BlockSpec((8, two_f), lambda i, _: (0, 0)),
            ],
            out_specs=pl.BlockSpec((tile_m, two_f), lambda i, _: (i, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((rows, two_f), BWD_DTYPE),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_quant_vmem_limit_bytes(),
        ),
        name="fp8_swiglu_drhs_quant",
    )(meta_2, d_gu_scaled, inv_drhs_scale_8)
    return d_row_scale, dlhs_q, dlhs_scale, drhs_q, drhs_scale
def swiglu_w2_fwd(
    gate_up,
    rhs,
    group_sizes,
    tiling,
    fused,
    interpret=False,
    use_gmm_v2=False,
):
    """Returns ``(out[M, N], h_q (int8 bits), h_scale, rhs_q (int8), rhs_scale)``."""
    h_q, h_scale = swiglu_quantize(
        gate_up, fused, interpret=interpret, group_sizes=group_sizes
    )
    rhs_q, rhs_scale = _quantize(rhs, FWD_DTYPE, axis=(0, 1))
    rhs_scale = rhs_scale.reshape(1, -1)
    out = fp8_gmm_fwd_quantized(
        h_q,
        h_scale,
        rhs_q,
        rhs_scale,
        group_sizes,
        tiling,
        gate_up.dtype,
        interpret=interpret,
        use_gmm_v2=use_gmm_v2,
    )
    return out, _to_i8(h_q), h_scale, _to_i8(rhs_q), rhs_scale


def swiglu_w2_bwd(
    dout,
    gate_up,
    h_q,
    h_scale,
    rhs_q,
    rhs_scale,
    group_sizes,
    dlhs_tiling,
    drhs_tiling,
    fused,
    interpret=False,
    use_gmm_v2=False,
):
    """Returns ``(d_gate_up[M, 2F], d_rhs)``; straight-through over the cast."""
    d_hidden, grad_rhs = fp8_gmm_bwd_quantized(
        dout,
        _from_i8(h_q),
        h_scale,
        _from_i8(rhs_q),
        rhs_scale,
        group_sizes,
        dlhs_tiling,
        drhs_tiling,
        dout.dtype,
        interpret=interpret,
        use_gmm_v2=use_gmm_v2,
    )
    return swiglu_grad(gate_up, d_hidden, fused, interpret=interpret), grad_rhs


@pallas.jax_op("tt_experts::fp8_swiglu_grouped_mm")
def _fp8_swiglu_fwd(
    gate_up: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    fused_quant: int,
    fwd_tm: int,
    fwd_tk: int,
    fwd_tn: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> _Residuals:
    del dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    return swiglu_w2_fwd(
        gate_up,
        rhs,
        group_sizes,
        (fwd_tm, fwd_tk, fwd_tn),
        bool(fused_quant),
        use_gmm_v2=bool(use_gmm_v2),
    )


@pallas.jax_op("tt_experts::fp8_swiglu_grouped_mm_bwd")
def _fp8_swiglu_bwd(
    dout: jax.Array,
    gate_up: jax.Array,
    h_q: jax.Array,
    h_scale: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    fused_quant: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> tuple[jax.Array, jax.Array]:
    return swiglu_w2_bwd(
        dout,
        gate_up,
        h_q,
        h_scale,
        rhs_q,
        rhs_scale,
        group_sizes,
        (dlhs_tm, dlhs_tk, dlhs_tn),
        (drhs_tm, drhs_tk, drhs_tn),
        bool(fused_quant),
        use_gmm_v2=bool(use_gmm_v2),
    )


def _swiglu_setup_context(ctx, inputs, output):
    gate_up, _, group_sizes, fused_quant, *tilings = inputs
    _, h_q, h_scale, rhs_q, rhs_scale = output
    ctx.mark_non_differentiable(h_q, h_scale, rhs_q, rhs_scale)
    ctx.save_for_backward(gate_up, h_q, h_scale, rhs_q, rhs_scale, group_sizes)
    ctx.num_static = 1 + len(tilings)
    ctx.bwd_static = (fused_quant, *tilings[3:])


def _swiglu_backward(ctx, grad_out, *unused_residual_grads):
    del unused_residual_grads
    d_gate_up, grad_rhs = _fp8_swiglu_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_static
    )
    # gate_up, rhs, group_sizes, fused_quant + tiling ints.
    return (d_gate_up, grad_rhs, None) + (None,) * ctx.num_static


_fp8_swiglu_fwd.register_autograd(
    _swiglu_backward, setup_context=_swiglu_setup_context
)


# ---------------------------------------------------------------------------
# Pre-quantized weights. Under scan FSDP every rank gathers each layer's whole
# expert weight and then quantizes all of it -- the same work on every rank,
# twice per step (forward and recompute). Instead each rank quantizes only its
# own shard, with the global per-column scale (an all-gather of the shards'
# column absmax), and the layer is gathered as FP8: 1/world of the
# quantization work and half the gather bytes. The weight stays e4m3 typed all
# the way to the kernels -- on TPU an s8 -> f8 bitcast-convert is a real copy
# of the whole gathered layer. The ops below take that FP8
# weight plus the BF16 gathered weight; they ignore the BF16 value, which only
# routes the weight gradient back to FSDP's reduce-scatter, so XLA drops its
# forward all-gather.
# ---------------------------------------------------------------------------


@pallas.jax_op("tt_experts::weight_col_amax")
def _weight_col_amax(w: jax.Array) -> jax.Array:
    """``[1, N]`` FP32 absmax of ``w[..., N]`` over all other axes."""
    w2d = w.reshape(-1, w.shape[-1])
    return jnp.max(jnp.abs(w2d), axis=0, keepdims=True).astype(jnp.float32)


def _scale_from_amax(amax: jax.Array) -> jax.Array:
    return fp8_scale.scale_from_amax(amax, FWD_DTYPE)


@pallas.jax_op("tt_experts::weight_quant_fp8")
def _weight_quant_fp8(w: jax.Array, amax: jax.Array) -> jax.Array:
    """e4m3 ``w`` with per-column scale from ``amax [1, N]``."""
    scale = _scale_from_amax(amax).reshape((1,) * (w.ndim - 1) + (-1,))
    return (w.astype(jnp.float32) / scale).astype(FWD_DTYPE)


def weight_col_amax(shard: torch.Tensor) -> torch.Tensor:
    """Returns ``[1, N]`` FP32 local column absmax (or per-tensor for Lineage MoE)."""
    col_amax = _weight_col_amax(shard.detach())
    if os.environ.get("TT_LINEAGE_MOE_GMMV2", "0") == "1":
        return col_amax.amax(dim=-1, keepdim=True).expand_as(col_amax).contiguous()
    return col_amax


def quantize_weight_shard_from_amax(
    shard: torch.Tensor, amax: torch.Tensor, all_gather
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes ``shard`` using global ``amax [1, N]`` and gathers FP8."""
    rhs_q = all_gather(_weight_quant_fp8(shard.detach(), amax))
    rhs_scale = torch.clamp(
        amax / float(jnp.finfo(FWD_DTYPE).max), min=fp8_scale.MIN_SCALE
    )
    return rhs_q, rhs_scale


def prequantize_weight_shard(
    shard: torch.Tensor, all_gather, reduce_amax=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes this rank's weight shard and gathers the FP8 layer.

    Args:
      shard: This rank's shard of one layer's expert weight (e.g.
        ``[E_local, K_shard, N]`` or flattened ``[M_shard, N]``, any float).
      all_gather: Gathers the quantized shard across the FSDP shard group along
        its sharded non-column axis.
      reduce_amax: Optional callable reducing a ``[1, N]`` FP32 column absmax
        across the FSDP shard group to ``[1, N]``. When omitted, falls back to
        ``all_gather(local_amax).amax(dim=0, keepdim=True)`` (which assumes
        ``all_gather`` gathers along dim 0).

    Returns:
      ``(rhs_q float8_e4m3fn, rhs_scale [1, N] FP32)``, identical to
      quantizing the gathered weight with `quantize_operands`.
    """
    shard = shard.detach()
    local_amax = weight_col_amax(shard)
    if reduce_amax is not None:
        amax = reduce_amax(local_amax)
    else:
        amax = all_gather(local_amax).amax(dim=0, keepdim=True)
    return quantize_weight_shard_from_amax(shard, amax, all_gather)


@pallas.jax_op("tt_experts::fp8_grouped_mm_fq")
def _fp8_grouped_mm_fq_fwd(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    fwd_tm: int,
    fwd_tk: int,
    fwd_tn: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> _Residuals:
    del dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    lhs_q, lhs_scale, rhs_q, rhs_scale = quantize_operands(lhs, rhs)
    fwd_tiling = (fwd_tm, fwd_tk, fwd_tn) if use_gmm_v2 else (0, 0, 0)
    out = fp8_gmm_fwd_fused_lhs(
        lhs, rhs_q, rhs_scale, group_sizes, lhs.dtype, tiling=fwd_tiling
    )
    return out, _to_i8(lhs_q), lhs_scale, _to_i8(rhs_q), rhs_scale


_register_autograd(
    _fp8_grouped_mm_fq_fwd, _fp8_grouped_mm_bwd, num_weights=1
)


@pallas.jax_op("tt_experts::fp8_grouped_mm_pre")
def _fp8_grouped_mm_pre_fwd(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    fused_lhs: int,
    fwd_tm: int,
    fwd_tk: int,
    fwd_tn: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single-weight FP8 GEMM (e.g. fused W13) on pre-quantized weight; ignores ``rhs``."""
    del rhs, dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    rhs_q = _from_i8(rhs_q)
    lhs_q, lhs_scale = _quantize(lhs, FWD_DTYPE, axis=1)
    if fused_lhs:
        fwd_tiling = (fwd_tm, fwd_tk, fwd_tn) if use_gmm_v2 else (0, 0, 0)
        out = fp8_gmm_fwd_fused_lhs(
            lhs, rhs_q, rhs_scale, group_sizes, lhs.dtype, tiling=fwd_tiling
        )
    else:
        out = fp8_gmm_fwd_quantized(
            lhs_q,
            lhs_scale,
            rhs_q,
            rhs_scale,
            group_sizes,
            (fwd_tm, fwd_tk, fwd_tn),
            lhs.dtype,
            use_gmm_v2=bool(use_gmm_v2),
        )
    return out, _to_i8(lhs_q), lhs_scale


def _single_pre_setup_context(ctx, inputs, output):
    _, _, rhs_q, rhs_scale, group_sizes, *static = inputs
    _, lhs_q, lhs_scale = output
    ctx.mark_non_differentiable(lhs_q, lhs_scale)
    ctx.save_for_backward(lhs_q, lhs_scale, rhs_q, rhs_scale, group_sizes)
    ctx.num_static = len(static)
    # Drop fused_lhs and the forward tiling.
    ctx.bwd_tilings = tuple(static[4:])


def _single_pre_backward(ctx, grad_out, *unused_residual_grads):
    del unused_residual_grads
    grad_lhs, grad_rhs = _fp8_grouped_mm_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_tilings
    )
    # lhs, rhs, rhs_q, rhs_scale, group_sizes, static ints.
    return (grad_lhs, grad_rhs, None, None, None) + (None,) * ctx.num_static


_fp8_grouped_mm_pre_fwd.register_autograd(
    _single_pre_backward, setup_context=_single_pre_setup_context
)


@pallas.jax_op("tt_experts::fp8_paired_grouped_mm_pre")
def _fp8_paired_pre_fwd(
    lhs: jax.Array,
    rhs_a: jax.Array,
    rhs_b: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    fused_lhs: int,
    fwd_tm: int,
    fwd_tk: int,
    fwd_tn: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Paired W1/W3 GEMM on the pre-quantized ``[W1 | W3]``; ignores rhs_a/b."""
    del rhs_a, rhs_b, dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    rhs_q = _from_i8(rhs_q)
    lhs_q, lhs_scale = _quantize(lhs, FWD_DTYPE, axis=1)
    if fused_lhs:
        fwd_tiling = (fwd_tm, fwd_tk, fwd_tn) if use_gmm_v2 else (0, 0, 0)
        out = fp8_gmm_fwd_fused_lhs(
            lhs, rhs_q, rhs_scale, group_sizes, lhs.dtype, tiling=fwd_tiling
        )
    else:
        out = fp8_gmm_fwd_quantized(
            lhs_q,
            lhs_scale,
            rhs_q,
            rhs_scale,
            group_sizes,
            (fwd_tm, fwd_tk, fwd_tn),
            lhs.dtype,
            use_gmm_v2=bool(use_gmm_v2),
        )
    return out, _to_i8(lhs_q), lhs_scale


def _paired_pre_setup_context(ctx, inputs, output):
    _, _, _, rhs_q, rhs_scale, group_sizes, *static = inputs
    _, lhs_q, lhs_scale = output
    ctx.mark_non_differentiable(lhs_q, lhs_scale)
    ctx.save_for_backward(lhs_q, lhs_scale, rhs_q, rhs_scale, group_sizes)
    ctx.num_static = len(static)
    # Drop fused_lhs and the forward tiling.
    ctx.bwd_tilings = tuple(static[4:])


def _paired_pre_backward(ctx, grad_out, *unused_residual_grads):
    del unused_residual_grads
    grad_lhs, grad_a, grad_b = _fp8_paired_grouped_mm_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_tilings
    )
    # lhs, rhs_a, rhs_b, rhs_q, rhs_scale, group_sizes, static ints.
    return (grad_lhs, grad_a, grad_b, None, None, None) + (
        None,
    ) * ctx.num_static


_fp8_paired_pre_fwd.register_autograd(
    _paired_pre_backward, setup_context=_paired_pre_setup_context
)


@pallas.jax_op("tt_experts::fp8_swiglu_grouped_mm_pre")
def _fp8_swiglu_pre_fwd(
    gate_up: jax.Array,
    rhs: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    fused_quant: int,
    fwd_tm: int,
    fwd_tk: int,
    fwd_tn: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`_fp8_swiglu_fwd` on the pre-quantized W2; ignores ``rhs``'s value."""
    del rhs, dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    h_q, h_scale = swiglu_quantize(
        gate_up, bool(fused_quant), group_sizes=group_sizes
    )
    out = fp8_gmm_fwd_quantized(
        h_q,
        h_scale,
        _from_i8(rhs_q),
        rhs_scale,
        group_sizes,
        (fwd_tm, fwd_tk, fwd_tn),
        gate_up.dtype,
        use_gmm_v2=bool(use_gmm_v2),
    )
    return out, _to_i8(h_q), h_scale


def _swiglu_pre_setup_context(ctx, inputs, output):
    gate_up, _, rhs_q, rhs_scale, group_sizes, fused_quant, *tilings = inputs
    _, h_q, h_scale = output
    ctx.mark_non_differentiable(h_q, h_scale)
    ctx.save_for_backward(gate_up, h_q, h_scale, rhs_q, rhs_scale, group_sizes)
    ctx.num_static = 1 + len(tilings)
    ctx.bwd_static = (fused_quant, *tilings[3:])


def _swiglu_pre_backward(ctx, grad_out, *unused_residual_grads):
    del unused_residual_grads
    d_gate_up, grad_rhs = _fp8_swiglu_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_static
    )
    # gate_up, rhs, rhs_q, rhs_scale, group_sizes, fused_quant + tiling ints + use_gmm_v2.
    return (d_gate_up, grad_rhs, None, None, None) + (None,) * ctx.num_static


_fp8_swiglu_pre_fwd.register_autograd(
    _swiglu_pre_backward, setup_context=_swiglu_pre_setup_context
)


# ---------------------------------------------------------------------------
# SwiGLU into W2 with a per-row scale ``s`` (the routing weight that
# ``scale_before_down_proj`` applies before W2): the hidden is
# ``silu(gate) * up * s``, scaled in FP32 before its per-row quantization, so
# W2 sees the same operand the BF16 path scales. The backward also returns
# ``ds = sum_F(silu(gate) * up * dh)`` (FP32), the routing weight's gradient,
# zero for rows past the routed count.
# ---------------------------------------------------------------------------


def _swiglu_rs_quant_kernel(gate_up_ref, s_ref, q_ref, scale_ref):
    hidden = _swiglu_f32(gate_up_ref[...]) * s_ref[...]
    amax = jnp.max(jnp.abs(hidden), axis=1, keepdims=True)
    scale = fp8_scale.scale_from_amax(amax, FWD_DTYPE)
    q_ref[...] = (hidden / scale).astype(FWD_DTYPE)
    scale_ref[...] = scale


def swiglu_rs_quantize(
    gate_up: jax.Array,
    row_scale: jax.Array,
    fused: bool,
    interpret: bool = False,
    group_sizes: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """``silu(gate) * up * s`` as ``(e4m3 [M, F], FP32 row scale [M, 1])``.

    When ``group_sizes`` is provided (and ``not interpret``), uses a dynamic
    Mosaic TPU grid to skip padding tail tiles past ``sum(group_sizes)``.
    """
    s = row_scale.reshape(-1, 1).astype(jnp.float32)
    if not fused:
        return _quantize(_swiglu_f32(gate_up) * s, FWD_DTYPE, axis=1)
    rows, two_f = gate_up.shape
    tile_m = _row_quant_tile_m(rows)
    in_specs = [
        pl.BlockSpec((tile_m, two_f), lambda i: (i, 0)),
        pl.BlockSpec((tile_m, 1), lambda i: (i, 0)),
    ]
    out_specs = [
        pl.BlockSpec((tile_m, two_f // 2), lambda i: (i, 0)),
        pl.BlockSpec((tile_m, 1), lambda i: (i, 0)),
    ]
    out_shape = [
        jax.ShapeDtypeStruct((rows, two_f // 2), FWD_DTYPE),
        jax.ShapeDtypeStruct((rows, 1), jnp.float32),
    ]
    if group_sizes is not None and not interpret:
        num_tiles = _active_row_tiles(group_sizes, rows, tile_m)
        return pl.pallas_call(
            _swiglu_rs_quant_kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(num_tiles,),
                in_specs=in_specs,
                out_specs=out_specs,
            ),
            out_shape=out_shape,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=_quant_vmem_limit_bytes(),
            ),
            name="fp8_swiglu_rs_quantize",
        )(gate_up, s)
    return pl.pallas_call(
        _swiglu_rs_quant_kernel,
        grid=(pl.cdiv(rows, tile_m),),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="fp8_swiglu_rs_quantize",
    )(gate_up, s)


def _swiglu_rs_grad(gate_up, d_hidden, s):
    """``(d_gate, d_up, ds)`` of ``silu(gate) * up * s`` (FP32 math)."""
    num_hidden = gate_up.shape[-1] // 2
    gate = gate_up[:, :num_hidden].astype(jnp.float32)
    up = gate_up[:, num_hidden:].astype(jnp.float32)
    d_hidden = d_hidden.astype(jnp.float32)
    ds = jnp.sum(jax.nn.silu(gate) * up * d_hidden, axis=1, keepdims=True)
    d_gate, d_up = _swiglu_grad(gate_up, d_hidden * s)
    return d_gate, d_up, ds


def _swiglu_rs_grad_kernel(gate_up_ref, d_hidden_ref, s_ref, d_gate_up_ref, ds_ref):
    num_hidden = d_hidden_ref.shape[1]
    d_gate, d_up, ds = _swiglu_rs_grad(
        gate_up_ref[...], d_hidden_ref[...], s_ref[...]
    )
    d_gate_up_ref[:, :num_hidden] = d_gate
    d_gate_up_ref[:, num_hidden:] = d_up
    ds_ref[...] = ds


def swiglu_rs_grad(
    gate_up: jax.Array,
    d_hidden: jax.Array,
    row_scale: jax.Array,
    fused: bool,
    interpret: bool = False,
    group_sizes: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """``(d[gate | up], ds [M, 1] FP32)``, in one Pallas pass when ``fused``.

    When ``group_sizes`` is provided (and ``not interpret``), uses a dynamic
    Mosaic TPU grid to skip padding tail tiles past ``sum(group_sizes)``.
    """
    s = row_scale.reshape(-1, 1).astype(jnp.float32)
    if not fused:
        d_gate, d_up, ds = _swiglu_rs_grad(gate_up, d_hidden, s)
        return jnp.concatenate([d_gate, d_up], axis=-1), ds
    rows, two_f = gate_up.shape
    tile_m = min(_SWIGLU_QUANT_TILE_M, rows)
    in_specs = [
        pl.BlockSpec((tile_m, two_f), lambda i: (i, 0)),
        pl.BlockSpec((tile_m, two_f // 2), lambda i: (i, 0)),
        pl.BlockSpec((tile_m, 1), lambda i: (i, 0)),
    ]
    out_specs = [
        pl.BlockSpec((tile_m, two_f), lambda i: (i, 0)),
        pl.BlockSpec((tile_m, 1), lambda i: (i, 0)),
    ]
    out_shape = [
        jax.ShapeDtypeStruct((rows, two_f), gate_up.dtype),
        jax.ShapeDtypeStruct((rows, 1), jnp.float32),
    ]
    if group_sizes is not None and not interpret:
        num_tiles = _active_row_tiles(group_sizes, rows, tile_m)
        return pl.pallas_call(
            _swiglu_rs_grad_kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(num_tiles,),
                in_specs=in_specs,
                out_specs=out_specs,
            ),
            out_shape=out_shape,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",)
            ),
            name="fp8_swiglu_rs_grad",
        )(gate_up, d_hidden, s)
    return pl.pallas_call(
        _swiglu_rs_grad_kernel,
        grid=(pl.cdiv(rows, tile_m),),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="fp8_swiglu_rs_grad",
    )(gate_up, d_hidden, s)


def swiglu_rs_w2_fwd(
    gate_up,
    row_scale,
    rhs_q,
    rhs_scale,
    group_sizes,
    tiling,
    fused,
    interpret=False,
    use_gmm_v2=False,
):
    """Returns ``(out[M, N], h_q (int8 bits), h_scale)`` on an e4m3 ``rhs_q``."""
    h_q, h_scale = swiglu_rs_quantize(
        gate_up, row_scale, fused, interpret=interpret, group_sizes=group_sizes
    )
    out = fp8_gmm_fwd_quantized(
        h_q,
        h_scale,
        rhs_q,
        rhs_scale,
        group_sizes,
        tiling,
        gate_up.dtype,
        interpret=interpret,
        use_gmm_v2=use_gmm_v2,
    )
    return out, _to_i8(h_q), h_scale


def swiglu_rs_w2_bwd(
    dout,
    gate_up,
    row_scale,
    h_q,
    h_scale,
    rhs_q,
    rhs_scale,
    group_sizes,
    dlhs_tiling,
    drhs_tiling,
    fused,
    interpret=False,
    use_gmm_v2=False,
):
    """Returns ``(d_gate_up[M, 2F], d_row_scale (row_scale's shape), d_rhs)``."""
    d_hidden, grad_rhs = fp8_gmm_bwd_quantized(
        dout,
        _from_i8(h_q),
        h_scale,
        _from_i8(rhs_q),
        rhs_scale,
        group_sizes,
        dlhs_tiling,
        drhs_tiling,
        dout.dtype,
        interpret=interpret,
        use_gmm_v2=use_gmm_v2,
    )
    d_gate_up, ds = swiglu_rs_grad(
        gate_up,
        d_hidden,
        row_scale,
        fused,
        interpret=interpret,
        group_sizes=group_sizes,
    )
    # d_hidden is undefined past the routed count; the routing weights' rows
    # there get no gradient.
    ds = jnp.where(_routed_rows(ds.shape[0], group_sizes), ds, 0.0)
    return d_gate_up, ds.reshape(row_scale.shape).astype(row_scale.dtype), grad_rhs


@pallas.jax_op("tt_experts::fp8_swiglu_rs_grouped_mm")
def _fp8_swiglu_rs_fwd(
    gate_up: jax.Array,
    row_scale: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    fused_quant: int,
    fwd_tm: int,
    fwd_tk: int,
    fwd_tn: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> _Residuals:
    del dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    rhs_q, rhs_scale = _quantize(rhs, FWD_DTYPE, axis=(0, 1))
    rhs_scale = rhs_scale.reshape(1, -1)
    out, h_q, h_scale = swiglu_rs_w2_fwd(
        gate_up,
        row_scale,
        rhs_q,
        rhs_scale,
        group_sizes,
        (fwd_tm, fwd_tk, fwd_tn),
        bool(fused_quant),
        use_gmm_v2=bool(use_gmm_v2),
    )
    return out, h_q, h_scale, _to_i8(rhs_q), rhs_scale


@pallas.jax_op("tt_experts::fp8_swiglu_rs_grouped_mm_pre")
def _fp8_swiglu_rs_pre_fwd(
    gate_up: jax.Array,
    row_scale: jax.Array,
    rhs: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    fused_quant: int,
    fwd_tm: int,
    fwd_tk: int,
    fwd_tn: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`_fp8_swiglu_rs_fwd` on the pre-quantized W2; ignores ``rhs``'s value."""
    del rhs, dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    return swiglu_rs_w2_fwd(
        gate_up,
        row_scale,
        _from_i8(rhs_q),
        rhs_scale,
        group_sizes,
        (fwd_tm, fwd_tk, fwd_tn),
        bool(fused_quant),
        use_gmm_v2=bool(use_gmm_v2),
    )


@pallas.jax_op("tt_experts::fp8_swiglu_rs_grouped_mm_bwd")
def _fp8_swiglu_rs_bwd(
    dout: jax.Array,
    gate_up: jax.Array,
    row_scale: jax.Array,
    h_q: jax.Array,
    h_scale: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    fused_quant: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return swiglu_rs_w2_bwd(
        dout,
        gate_up,
        row_scale,
        h_q,
        h_scale,
        rhs_q,
        rhs_scale,
        group_sizes,
        (dlhs_tm, dlhs_tk, dlhs_tn),
        (drhs_tm, drhs_tk, drhs_tn),
        bool(fused_quant),
        use_gmm_v2=bool(use_gmm_v2),
    )


def _swiglu_rs_setup_context(ctx, inputs, output):
    gate_up, row_scale, _, group_sizes, fused_quant, *tilings = inputs
    _, h_q, h_scale, rhs_q, rhs_scale = output
    ctx.mark_non_differentiable(h_q, h_scale, rhs_q, rhs_scale)
    ctx.save_for_backward(
        gate_up, row_scale, h_q, h_scale, rhs_q, rhs_scale, group_sizes
    )
    ctx.num_static = 1 + len(tilings)
    ctx.bwd_static = (fused_quant, *tilings[3:])


def _swiglu_rs_backward(ctx, grad_out, *unused_residual_grads):
    del unused_residual_grads
    d_gate_up, d_row_scale, grad_rhs = _fp8_swiglu_rs_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_static
    )
    # gate_up, row_scale, rhs, group_sizes, fused_quant + tiling ints + use_gmm_v2.
    return (d_gate_up, d_row_scale, grad_rhs, None) + (None,) * ctx.num_static


_fp8_swiglu_rs_fwd.register_autograd(
    _swiglu_rs_backward, setup_context=_swiglu_rs_setup_context
)


def _swiglu_rs_pre_setup_context(ctx, inputs, output):
    gate_up, row_scale, _, rhs_q, rhs_scale, group_sizes, fused_quant, *tilings = (
        inputs
    )
    _, h_q, h_scale = output
    ctx.mark_non_differentiable(h_q, h_scale)
    ctx.save_for_backward(
        gate_up, row_scale, h_q, h_scale, rhs_q, rhs_scale, group_sizes
    )
    ctx.num_static = 1 + len(tilings)
    ctx.bwd_static = (fused_quant, *tilings[3:])


def _swiglu_rs_pre_backward(ctx, grad_out, *unused_residual_grads):
    del unused_residual_grads
    d_gate_up, d_row_scale, grad_rhs = _fp8_swiglu_rs_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_static
    )
    # gate_up, row_scale, rhs, rhs_q, rhs_scale, group_sizes, fused_quant +
    # tiling ints + use_gmm_v2.
    return (d_gate_up, d_row_scale, grad_rhs, None, None, None) + (
        None,
    ) * ctx.num_static


_fp8_swiglu_rs_pre_fwd.register_autograd(
    _swiglu_rs_pre_backward, setup_context=_swiglu_rs_pre_setup_context
)


# ---------------------------------------------------------------------------
# Pre-quantized token activations (F4a: quantized RoE token all-gather).
# Tokens are quantized row-wise to e4m3 + 1D FP32 scale before the EP
# all-gather, gathered in e4m3, and fed directly into W1/W3 without redoing
# per-row LHS quantization. `lhs_carrier` is ignored in forward (so XLA DCEs
# it) and carries the BF16 dInput gradient back to the RoE gather backward.
# ---------------------------------------------------------------------------


@pallas.jax_op("tt_experts::quantize_tokens_rowwise")
def _quantize_tokens_rowwise_jax(
    x: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Row-wise absmax e4m3 quantization: ``(x_q [T, D] e4m3, scale [T] f32)``."""
    rows, cols = x.shape
    if rows >= 8 and rows % 8 == 0 and cols % 128 == 0:
        from torchtitan.experiments.tpu.kernels import fp8_linear

        x_q, x_scale = fp8_linear.row_quantize(x, FWD_DTYPE)
    else:
        x_q, x_scale = _quantize(x, FWD_DTYPE, axis=1)
    return x_q, x_scale.reshape(-1)


def quantize_tokens_rowwise(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes ``x [T, D]`` row-wise to ``(e4m3 [T, D], FP32 scale [T])``.

    Squeezes the trailing scale axis to 1D so an EP all-gather of scales avoids
    TPU ``1 -> 128`` lane padding, and keeps native ``float8_e4m3fn`` so TPU
    avoids ``s8 <-> f8`` bitcast-copy overhead on the gathered token buffer.
    """
    x_det = x.detach()
    if x_det.device.type == "tpu":
        return _quantize_tokens_rowwise_jax(x_det.contiguous())
    x_f32 = x_det.float()
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    fp8_max = float(jnp.finfo(FWD_DTYPE).max)
    scale = torch.clamp(amax / fp8_max, min=fp8_scale.MIN_SCALE)
    return (x_f32 / scale).to(torch.float8_e4m3fn), scale.reshape(-1)


@pallas.jax_op("tt_experts::quantize_grads_rowwise")
def _quantize_grads_rowwise_jax(
    x: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Row-wise absmax e5m2 quantization: ``(g_q [T, D] e5m2, scale [T] f32)``."""
    rows, cols = x.shape
    if rows >= 8 and rows % 8 == 0 and cols % 128 == 0:
        from torchtitan.experiments.tpu.kernels import fp8_linear

        g_q, g_scale = fp8_linear.row_quantize(x, BWD_DTYPE)
    else:
        g_q, g_scale = _quantize(x, BWD_DTYPE, axis=1)
    return g_q, g_scale.reshape(-1)


def quantize_grads_rowwise(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes ``x [T, D]`` row-wise to ``(e5m2 [T, D], FP32 scale [T])``.

    Used for 1-byte FP8 backward EP token-grad all-gather (``TT_FP8_BWD_TOKEN_AG``):
    cuts backward EP all-gather ICI bytes and backward gather HBM reads in half
    while preserving exact per-row ``float8_e5m2`` dynamic range.
    """
    x_det = x.detach()
    if x_det.device.type == "tpu":
        return _quantize_grads_rowwise_jax(x_det.contiguous())
    x_f32 = x_det.float()
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    fp8_max = float(jnp.finfo(BWD_DTYPE).max)
    scale = torch.clamp(amax / fp8_max, min=fp8_scale.MIN_SCALE)
    return (x_f32 / scale).to(torch.float8_e5m2), scale.reshape(-1)


def paired_gmm_fwd_pre_lhs(
    lhs_q: jax.Array,
    lhs_scale: jax.Array,
    rhs_a: jax.Array,
    rhs_b: jax.Array,
    group_sizes: jax.Array,
    tiling: Tiling,
    out_dtype: jnp.dtype,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Paired W1/W3 forward on pre-quantized ``(lhs_q, lhs_scale)``."""
    rhs = jnp.concatenate([rhs_a, rhs_b], axis=-1)
    rhs_q, rhs_scale = _quantize(rhs, FWD_DTYPE, axis=(0, 1))
    rhs_scale = rhs_scale.reshape(1, -1)
    out = fp8_gmm_fwd_quantized(
        _from_i8(lhs_q),
        lhs_scale.reshape(-1, 1),
        rhs_q,
        rhs_scale,
        group_sizes,
        tiling,
        out_dtype,
        interpret=interpret,
    )
    return out, _to_i8(rhs_q), rhs_scale


@pallas.jax_op("tt_experts::fp8_paired_lhs_grouped_mm")
def _fp8_paired_lhs_fwd(
    lhs_carrier: jax.Array,
    lhs_q: jax.Array,
    lhs_scale: jax.Array,
    rhs_a: jax.Array,
    rhs_b: jax.Array,
    group_sizes: jax.Array,
    fwd_tm: int,
    fwd_tk: int,
    fwd_tn: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Paired W1/W3 GEMM on pre-quantized LHS; ignores ``lhs_carrier`` in fwd."""
    del dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    rhs = jnp.concatenate([rhs_a, rhs_b], axis=-1)
    rhs_q, rhs_scale = _quantize(rhs, FWD_DTYPE, axis=(0, 1))
    rhs_scale = rhs_scale.reshape(1, -1)
    out = fp8_gmm_fwd_quantized(
        _from_i8(lhs_q),
        lhs_scale.reshape(-1, 1),
        rhs_q,
        rhs_scale,
        group_sizes,
        (fwd_tm, fwd_tk, fwd_tn),
        lhs_carrier.dtype,
        use_gmm_v2=bool(use_gmm_v2),
    )
    return out, _to_i8(rhs_q), rhs_scale


def _paired_lhs_setup_context(ctx, inputs, output):
    _, lhs_q, lhs_scale, _, _, group_sizes, *tilings = inputs
    _, rhs_q, rhs_scale = output
    ctx.mark_non_differentiable(rhs_q, rhs_scale)
    ctx.save_for_backward(
        lhs_q, lhs_scale.reshape(-1, 1), rhs_q, rhs_scale, group_sizes
    )
    ctx.num_static = len(tilings)
    ctx.bwd_tilings = tuple(tilings[3:])


def _paired_lhs_backward(ctx, grad_out, *unused_residual_grads):
    del unused_residual_grads
    grad_lhs, grad_a, grad_b = _fp8_paired_grouped_mm_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_tilings
    )
    # lhs_carrier, lhs_q, lhs_scale, rhs_a, rhs_b, group_sizes, static ints.
    return (grad_lhs, None, None, grad_a, grad_b, None) + (
        None,
    ) * ctx.num_static


_fp8_paired_lhs_fwd.register_autograd(
    _paired_lhs_backward, setup_context=_paired_lhs_setup_context
)


@pallas.jax_op("tt_experts::fp8_paired_lhs_grouped_mm_pre")
def _fp8_paired_lhs_pre_fwd(
    lhs_carrier: jax.Array,
    lhs_q: jax.Array,
    lhs_scale: jax.Array,
    rhs_a: jax.Array,
    rhs_b: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    fwd_tm: int,
    fwd_tk: int,
    fwd_tn: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> jax.Array:
    """Paired W1/W3 GEMM on pre-quantized LHS and RHS; ignores carrier & BF16 RHS."""
    del rhs_a, rhs_b, dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    return fp8_gmm_fwd_quantized(
        _from_i8(lhs_q),
        lhs_scale.reshape(-1, 1),
        _from_i8(rhs_q),
        rhs_scale,
        group_sizes,
        (fwd_tm, fwd_tk, fwd_tn),
        lhs_carrier.dtype,
        use_gmm_v2=bool(use_gmm_v2),
    )


def _paired_lhs_pre_setup_context(ctx, inputs, output):
    del output
    _, lhs_q, lhs_scale, _, _, rhs_q, rhs_scale, group_sizes, *tilings = inputs
    ctx.save_for_backward(
        lhs_q, lhs_scale.reshape(-1, 1), rhs_q, rhs_scale, group_sizes
    )
    ctx.num_static = len(tilings)
    ctx.bwd_tilings = tuple(tilings[3:])


def _paired_lhs_pre_backward(ctx, grad_out):
    grad_lhs, grad_a, grad_b = _fp8_paired_grouped_mm_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_tilings
    )
    # lhs_carrier, lhs_q, lhs_scale, rhs_a, rhs_b, rhs_q, rhs_scale,
    # group_sizes, static ints.
    return (grad_lhs, None, None, grad_a, grad_b, None, None, None) + (
        None,
    ) * ctx.num_static


_fp8_paired_lhs_pre_fwd.register_autograd(
    _paired_lhs_pre_backward, setup_context=_paired_lhs_pre_setup_context
)


def _static(
    fwd: Tiling, dlhs: Tiling, drhs: Tiling, use_gmm_v2: bool = False
) -> tuple[int, ...]:
    static = (*fwd, *dlhs, *drhs, int(use_gmm_v2))
    assert len(static) == 10, static
    return static


def _int32(group_sizes: torch.Tensor) -> torch.Tensor:
    return (
        group_sizes
        if group_sizes.dtype == torch.int32
        else group_sizes.to(torch.int32)
    )


def fp8_segment_matmul_pallas_2d(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    fwd_tiling: Tiling = (512, 0, 0),
    dlhs_tiling: Tiling = (512, 0, 0),
    drhs_tiling: Tiling = (512, 0, 0),
    fused_lhs_quant: bool = False,
    rhs_q: torch.Tensor | None = None,
    rhs_scale: torch.Tensor | None = None,
    use_gmm_v2: bool = False,
) -> torch.Tensor:
    """FP8 per-expert matmuls; see the module docstring for the numerics.

    Each tiling is ``(tile_m, tile_k, tile_n)`` in the kernel's own operand
    order, with zero K/N selecting the full dimension: forward ``(M, K, N)``,
    dInput ``(M, N, K)``, dWeight ``(M, K, N)``. When ``use_gmm_v2=True``,
    forward, dInput and dWeight run through Tokamax ``gmm_v2`` / ``tgmm_v2``.
    With ``fused_lhs_quant`` the forward GEMM quantizes lhs in-kernel (GMM v2).
    ``rhs_q``/``rhs_scale``, from `prequantize_weight_shard`, replace
    quantizing ``rhs``, which then only carries the weight gradient.
    """
    if rhs_q is not None:
        out, *_ = _fp8_grouped_mm_pre_fwd(
            lhs,
            rhs,
            rhs_q,
            rhs_scale,
            _int32(group_sizes),
            int(fused_lhs_quant),
            *_static(fwd_tiling, dlhs_tiling, drhs_tiling, use_gmm_v2),
        )
        return out
    op = _fp8_grouped_mm_fq_fwd if fused_lhs_quant else _fp8_grouped_mm_fwd
    out, *_ = op(
        lhs,
        rhs,
        _int32(group_sizes),
        *_static(fwd_tiling, dlhs_tiling, drhs_tiling, use_gmm_v2),
    )
    return out


def fp8_paired_segment_matmul_pallas_2d(
    lhs: torch.Tensor,
    rhs_a: torch.Tensor,
    rhs_b: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    fwd_tiling: Tiling = (512, 0, 0),
    dlhs_tiling: Tiling = (512, 0, 0),
    drhs_tiling: Tiling = (512, 0, 0),
    split: bool = True,
    fused_lhs_quant: bool = False,
    rhs_q: torch.Tensor | None = None,
    rhs_scale: torch.Tensor | None = None,
    use_gmm_v2: bool = False,
    lhs_q: torch.Tensor | None = None,
    lhs_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """``(lhs @ rhs_a, lhs @ rhs_b)`` per expert as one FP8 GEMM over ``[a | b]``.

    Tilings are as in `fp8_segment_matmul_pallas_2d`, for N = 2 * rhs_a's N.
    With ``split=False`` returns the ``[M, 2N]`` concatenation instead. With
    ``fused_lhs_quant`` the forward GEMM quantizes lhs in-kernel (GMM v2, which
    picks its own forward tiling). ``rhs_q``/``rhs_scale``, from
    `prequantize_weight_shard` on ``[a | b]``, replace quantizing ``[a | b]``;
    ``rhs_a``/``rhs_b`` then only carry the weight gradients. Similarly,
    ``lhs_q``/``lhs_scale``, from `quantize_tokens_rowwise` (pre-all-gather),
    replace quantizing ``lhs``; ``lhs`` then only carries the input gradient.
    """
    if lhs_q is not None:
        if lhs_scale is None:
            raise ValueError("lhs_q requires lhs_scale")
        if rhs_q is not None:
            out = _fp8_paired_lhs_pre_fwd(
                lhs,
                lhs_q,
                lhs_scale,
                rhs_a,
                rhs_b,
                rhs_q,
                rhs_scale,
                _int32(group_sizes),
                *_static(fwd_tiling, dlhs_tiling, drhs_tiling, use_gmm_v2),
            )
        else:
            out, *_ = _fp8_paired_lhs_fwd(
                lhs,
                lhs_q,
                lhs_scale,
                rhs_a,
                rhs_b,
                _int32(group_sizes),
                *_static(fwd_tiling, dlhs_tiling, drhs_tiling, use_gmm_v2),
            )
        return out.chunk(2, dim=-1) if split else out
    if rhs_q is not None:
        out, *_ = _fp8_paired_pre_fwd(
            lhs,
            rhs_a,
            rhs_b,
            rhs_q,
            rhs_scale,
            _int32(group_sizes),
            int(fused_lhs_quant),
            *_static(fwd_tiling, dlhs_tiling, drhs_tiling, use_gmm_v2),
        )
        return out.chunk(2, dim=-1) if split else out
    op = (
        _fp8_paired_grouped_mm_fq_fwd
        if fused_lhs_quant
        else _fp8_paired_grouped_mm_fwd
    )
    out, *_ = op(
        lhs,
        rhs_a,
        rhs_b,
        _int32(group_sizes),
        *_static(fwd_tiling, dlhs_tiling, drhs_tiling, use_gmm_v2),
    )
    return out.chunk(2, dim=-1) if split else out


def fp8_swiglu_segment_matmul_pallas_2d(
    gate_up: torch.Tensor,
    rhs: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    fused_quant: bool = True,
    fwd_tiling: Tiling = (512, 0, 0),
    dlhs_tiling: Tiling = (512, 0, 0),
    drhs_tiling: Tiling = (512, 0, 0),
    rhs_q: torch.Tensor | None = None,
    rhs_scale: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
    use_gmm_v2: bool = False,
) -> torch.Tensor:
    """``silu(gate) * up @ rhs`` per expert, ``gate_up = [gate | up]``.

    The hidden is quantized per row to e4m3 (by a fused Pallas kernel when
    ``fused_quant``). Tilings are as in `fp8_segment_matmul_pallas_2d`.
    ``rhs_q``/``rhs_scale`` from `prequantize_weight_shard` replace quantizing
    ``rhs``, which then only carries the weight gradient. ``row_scale`` (FP32,
    one value per row), if given, multiplies each hidden row before its
    quantization and the W2 GEMM, and gets a gradient.
    """
    static = _static(fwd_tiling, dlhs_tiling, drhs_tiling, use_gmm_v2)
    sizes = _int32(group_sizes)
    if row_scale is not None:
        row_scale = row_scale.float()
        if rhs_q is not None:
            out, *_ = _fp8_swiglu_rs_pre_fwd(
                gate_up,
                row_scale,
                rhs,
                rhs_q,
                rhs_scale,
                sizes,
                int(fused_quant),
                *static,
            )
            return out
        out, *_ = _fp8_swiglu_rs_fwd(
            gate_up, row_scale, rhs, sizes, int(fused_quant), *static
        )
        return out
    if rhs_q is not None:
        out, *_ = _fp8_swiglu_pre_fwd(
            gate_up, rhs, rhs_q, rhs_scale, sizes, int(fused_quant), *static
        )
        return out
    out, *_ = _fp8_swiglu_fwd(gate_up, rhs, sizes, int(fused_quant), *static)
    return out


# ---------------------------------------------------------------------------
# Merged FP8 MoE MLP (W13 + SwiGLU + row_scale + W2) for fused W13 + gmm_v2.
# Fuses SwiGLU backward directly with W13 backward FP8 operand quantization on
# dynamic grids skipping padding tiles.
# ---------------------------------------------------------------------------


def _fp8_moe_mlp_bwd_impl(
    dout: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    gate_up: jax.Array,
    row_scale: jax.Array,
    h_q: jax.Array,
    h_scale_eff: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    w13_dlhs_tiling: Tiling,
    w13_drhs_tiling: Tiling,
    w2_dlhs_tiling: Tiling,
    w2_drhs_tiling: Tiling,
    *,
    dx_first_barrier: bool = False,
    dw13_accum: jax.Array | None = None,
    dw2_accum: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    h_q_f8 = _from_i8(h_q)
    w2_q_f8 = _from_i8(w2_q)
    x_q_f8 = _from_i8(x_q)
    w13_q_f8 = _from_i8(w13_q)

    # Critical path first: compute d_hidden -> SwiGLU grad -> grad_x before
    # launching the W2/W13 weight-gradient tgmm_v2s. Under EP with chunked
    # dispatch, gating the drhs inputs on grad_x via optimization_barrier lets
    # unpermute + EP combine reduce-scatter(grad_x) start immediately and
    # overlap with both tgmm_v2s instead of stalling behind them. Keep
    # dw13_accum / dw2_accum strictly outside the barrier so late chunks'
    # critical-path grad_x never waits on earlier chunks' tgmm_v2s.
    w2_dlhs_dout, w2_dlhs_scale, w2_drhs_dout, w2_drhs_scale = (
        _quantize_bwd_dout(
            dout,
            h_scale_eff,
            w2_scale,
            group_sizes,
            use_gmm_v2=True,
            interpret=False,
        )
    )
    d_hidden = _fp8_gmm_dlhs_v2(
        w2_dlhs_dout,
        w2_dlhs_scale,
        w2_q_f8,
        group_sizes,
        w2_dlhs_tiling,
        dout.dtype,
    )
    rows, two_f = gate_up.shape
    if _can_use_pallas_bwd_quant(
        rows, two_f, use_gmm_v2=True, interpret=False, swiglu=True
    ):
        (
            d_row_scale,
            w13_dlhs_dout,
            w13_dlhs_scale,
            w13_drhs_dout,
            w13_drhs_scale,
        ) = swiglu_grad_scaled_and_quant(
            gate_up,
            d_hidden,
            row_scale,
            w13_scale,
            x_scale,
            group_sizes,
        )
    else:
        d_gate_up, ds = swiglu_rs_grad(
            gate_up, d_hidden, row_scale, fused=True, group_sizes=group_sizes
        )
        ds = jnp.where(_routed_rows(ds.shape[0], group_sizes), ds, 0.0)
        d_row_scale = ds.reshape(row_scale.shape).astype(row_scale.dtype)
        w13_dlhs_dout, w13_dlhs_scale, w13_drhs_dout, w13_drhs_scale = (
            _quantize_bwd_dout(
                d_gate_up,
                x_scale,
                w13_scale,
                group_sizes,
                use_gmm_v2=True,
                interpret=False,
            )
        )
    grad_x = _fp8_gmm_dlhs_v2(
        w13_dlhs_dout,
        w13_dlhs_scale,
        w13_q_f8,
        group_sizes,
        w13_dlhs_tiling,
        dout.dtype,
    )
    if dx_first_barrier:
        grad_x, w2_drhs_dout, w13_drhs_dout = jax.lax.optimization_barrier(
            (grad_x, w2_drhs_dout, w13_drhs_dout)
        )
    grad_w2 = _fp8_gmm_drhs_v2(
        h_q_f8,
        w2_drhs_dout,
        w2_drhs_scale,
        group_sizes,
        w2_drhs_tiling,
        dout.dtype,
        w2_q_f8.shape[0],
        partial_sum=dw2_accum,
    )
    grad_w13 = _fp8_gmm_drhs_v2(
        x_q_f8,
        w13_drhs_dout,
        w13_drhs_scale,
        group_sizes,
        w13_drhs_tiling,
        dout.dtype,
        w13_q_f8.shape[0],
        partial_sum=dw13_accum,
    )
    return grad_x, grad_w13, grad_w2, d_row_scale


@pallas.jax_op("tt_experts::fp8_moe_mlp_bwd")
def _fp8_moe_mlp_bwd(
    dout: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    gate_up: jax.Array,
    row_scale: jax.Array,
    h_q: jax.Array,
    h_scale_eff: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    dx_first_barrier: int,
    w13_dlhs_tm: int,
    w13_dlhs_tk: int,
    w13_dlhs_tn: int,
    w13_drhs_tm: int,
    w13_drhs_tk: int,
    w13_drhs_tn: int,
    w2_dlhs_tm: int,
    w2_dlhs_tk: int,
    w2_dlhs_tn: int,
    w2_drhs_tm: int,
    w2_drhs_tk: int,
    w2_drhs_tn: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return _fp8_moe_mlp_bwd_impl(
        dout,
        x_q,
        x_scale,
        gate_up,
        row_scale,
        h_q,
        h_scale_eff,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
        (w13_dlhs_tm, w13_dlhs_tk, w13_dlhs_tn),
        (w13_drhs_tm, w13_drhs_tk, w13_drhs_tn),
        (w2_dlhs_tm, w2_dlhs_tk, w2_dlhs_tn),
        (w2_drhs_tm, w2_drhs_tk, w2_drhs_tn),
        dx_first_barrier=bool(dx_first_barrier),
    )


@pallas.jax_op("tt_experts::fp8_moe_mlp_bwd_accum_w13")
def _fp8_moe_mlp_bwd_accum_w13(
    dout: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    gate_up: jax.Array,
    row_scale: jax.Array,
    h_q: jax.Array,
    h_scale_eff: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    dx_first_barrier: int,
    w13_dlhs_tm: int,
    w13_dlhs_tk: int,
    w13_dlhs_tn: int,
    w13_drhs_tm: int,
    w13_drhs_tk: int,
    w13_drhs_tn: int,
    w2_dlhs_tm: int,
    w2_dlhs_tk: int,
    w2_dlhs_tn: int,
    w2_drhs_tm: int,
    w2_drhs_tk: int,
    w2_drhs_tn: int,
    dw13_accum: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return _fp8_moe_mlp_bwd_impl(
        dout,
        x_q,
        x_scale,
        gate_up,
        row_scale,
        h_q,
        h_scale_eff,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
        (w13_dlhs_tm, w13_dlhs_tk, w13_dlhs_tn),
        (w13_drhs_tm, w13_drhs_tk, w13_drhs_tn),
        (w2_dlhs_tm, w2_dlhs_tk, w2_dlhs_tn),
        (w2_drhs_tm, w2_drhs_tk, w2_drhs_tn),
        dx_first_barrier=bool(dx_first_barrier),
        dw13_accum=dw13_accum,
    )


@pallas.jax_op("tt_experts::fp8_moe_mlp_bwd_accum_w2")
def _fp8_moe_mlp_bwd_accum_w2(
    dout: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    gate_up: jax.Array,
    row_scale: jax.Array,
    h_q: jax.Array,
    h_scale_eff: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    dx_first_barrier: int,
    w13_dlhs_tm: int,
    w13_dlhs_tk: int,
    w13_dlhs_tn: int,
    w13_drhs_tm: int,
    w13_drhs_tk: int,
    w13_drhs_tn: int,
    w2_dlhs_tm: int,
    w2_dlhs_tk: int,
    w2_dlhs_tn: int,
    w2_drhs_tm: int,
    w2_drhs_tk: int,
    w2_drhs_tn: int,
    dw2_accum: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return _fp8_moe_mlp_bwd_impl(
        dout,
        x_q,
        x_scale,
        gate_up,
        row_scale,
        h_q,
        h_scale_eff,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
        (w13_dlhs_tm, w13_dlhs_tk, w13_dlhs_tn),
        (w13_drhs_tm, w13_drhs_tk, w13_drhs_tn),
        (w2_dlhs_tm, w2_dlhs_tk, w2_dlhs_tn),
        (w2_drhs_tm, w2_drhs_tk, w2_drhs_tn),
        dx_first_barrier=bool(dx_first_barrier),
        dw2_accum=dw2_accum,
    )


@pallas.jax_op("tt_experts::fp8_moe_mlp_bwd_accum")
def _fp8_moe_mlp_bwd_accum(
    dout: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    gate_up: jax.Array,
    row_scale: jax.Array,
    h_q: jax.Array,
    h_scale_eff: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    dx_first_barrier: int,
    w13_dlhs_tm: int,
    w13_dlhs_tk: int,
    w13_dlhs_tn: int,
    w13_drhs_tm: int,
    w13_drhs_tk: int,
    w13_drhs_tn: int,
    w2_dlhs_tm: int,
    w2_dlhs_tk: int,
    w2_dlhs_tn: int,
    w2_drhs_tm: int,
    w2_drhs_tk: int,
    w2_drhs_tn: int,
    dw13_accum: jax.Array,
    dw2_accum: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return _fp8_moe_mlp_bwd_impl(
        dout,
        x_q,
        x_scale,
        gate_up,
        row_scale,
        h_q,
        h_scale_eff,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
        (w13_dlhs_tm, w13_dlhs_tk, w13_dlhs_tn),
        (w13_drhs_tm, w13_drhs_tk, w13_drhs_tn),
        (w2_dlhs_tm, w2_dlhs_tk, w2_dlhs_tn),
        (w2_drhs_tm, w2_drhs_tk, w2_drhs_tn),
        dx_first_barrier=bool(dx_first_barrier),
        dw13_accum=dw13_accum,
        dw2_accum=dw2_accum,
    )


@pallas.jax_op("tt_experts::fp8_moe_mlp_pre")
def _fp8_moe_mlp_pre_fwd(
    lhs: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    row_scale: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    fused_lhs: int,
    dx_first_barrier: int,
    w13_fwd_tm: int,
    w13_fwd_tk: int,
    w13_fwd_tn: int,
    w13_dlhs_tm: int,
    w13_dlhs_tk: int,
    w13_dlhs_tn: int,
    w13_drhs_tm: int,
    w13_drhs_tk: int,
    w13_drhs_tn: int,
    w2_fwd_tm: int,
    w2_fwd_tk: int,
    w2_fwd_tn: int,
    w2_dlhs_tm: int,
    w2_dlhs_tk: int,
    w2_dlhs_tn: int,
    w2_drhs_tm: int,
    w2_drhs_tk: int,
    w2_drhs_tn: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Merged W13 + SwiGLU + row_scale + W2 on pre-quantized weights."""
    del (
        w13,
        w2,
        dx_first_barrier,
        w13_dlhs_tm,
        w13_dlhs_tk,
        w13_dlhs_tn,
        w13_drhs_tm,
        w13_drhs_tk,
        w13_drhs_tn,
        w2_dlhs_tm,
        w2_dlhs_tk,
        w2_dlhs_tn,
        w2_drhs_tm,
        w2_drhs_tk,
        w2_drhs_tn,
    )
    w13_q_f8 = _from_i8(w13_q)
    w2_q_f8 = _from_i8(w2_q)
    x_q, x_scale = _quantize_rows_pallas(lhs, group_sizes)
    if fused_lhs:
        gate_up = fp8_gmm_fwd_fused_lhs(
            lhs,
            w13_q_f8,
            w13_scale,
            group_sizes,
            lhs.dtype,
            tiling=(w13_fwd_tm, w13_fwd_tk, w13_fwd_tn),
        )
    else:
        gate_up = fp8_gmm_fwd_quantized(
            x_q,
            x_scale,
            w13_q_f8,
            w13_scale,
            group_sizes,
            (w13_fwd_tm, w13_fwd_tk, w13_fwd_tn),
            lhs.dtype,
            use_gmm_v2=True,
        )
    h_q, h_scale_eff = swiglu_rs_quantize(
        gate_up, row_scale, fused=True, group_sizes=group_sizes
    )
    out = fp8_gmm_fwd_quantized(
        h_q,
        h_scale_eff,
        w2_q_f8,
        w2_scale,
        group_sizes,
        (w2_fwd_tm, w2_fwd_tk, w2_fwd_tn),
        gate_up.dtype,
        use_gmm_v2=True,
    )
    return out, _to_i8(x_q), x_scale, gate_up, _to_i8(h_q), h_scale_eff


def _moe_mlp_pre_setup_context(ctx, inputs, output):
    _, _, _, row_scale, w13_q, w13_scale, w2_q, w2_scale, group_sizes, *static = inputs
    _, x_q, x_scale, gate_up, h_q, h_scale_eff = output
    ctx.mark_non_differentiable(x_q, x_scale, gate_up, h_q, h_scale_eff)
    ctx.save_for_backward(
        x_q,
        x_scale,
        gate_up,
        row_scale,
        h_q,
        h_scale_eff,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
    )
    ctx.num_static = len(static)
    # static = (fused_lhs, dx_first_barrier, w13_fwd(3), w13_dlhs(3), w13_drhs(3), w2_fwd(3), w2_dlhs(3), w2_drhs(3))
    ctx.bwd_tilings = (static[1], *static[5:11], *static[14:20])


def _moe_mlp_pre_backward(ctx, grad_out, *unused):
    del unused
    grad_x, grad_w13, grad_w2, d_row_scale = _fp8_moe_mlp_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_tilings
    )
    # lhs, w13, w2, row_scale, w13_q, w13_scale, w2_q, w2_scale, group_sizes, static
    return (grad_x, grad_w13, grad_w2, d_row_scale, None, None, None, None, None) + (
        None,
    ) * ctx.num_static


_fp8_moe_mlp_pre_fwd.register_autograd(
    _moe_mlp_pre_backward, setup_context=_moe_mlp_pre_setup_context
)


# ---------------------------------------------------------------------------
# Opt-in fused-forward FP8 MoE MLP (for full-remat recipes): runs forward W13
# with Tokamax `gmm_v2_fusible` (`fuse_act="silu"` + FP32 `* row_scale`
# epilogue) on pre-quantized 1-byte `(x_q, x_scale)` and runs W2 with in-kernel
# LHS quantization, eliminating the forward `gate_up` HBM round-trip and
# forward `fp8_swiglu_rs_quantize`. Backward recomputes `gate_up` from the
# saved 1-byte `(x_q, x_scale)` and delegates to `_fp8_moe_mlp_bwd_impl`.
# ---------------------------------------------------------------------------


def _fp8_w13_silu_scaled_fused(
    x_q: jax.Array,
    x_scale: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
    tiling: Tiling,
    out_dtype: jnp.dtype,
) -> jax.Array:
    """Runs FP8 W13 + ``fuse_act="silu"`` with fused FP32 ``* row_scale``.

    Operates on pre-quantized 1-byte ``(x_q, x_scale)`` (`maybe_quantize_lhs=False`);
    dynamic in-kernel LHS quantization inside `gmm_v2_fusible` with `fuse_act="silu"`
    re-quantizes LHS per N-tile and is ~7x slower on TPU7x.
    """
    assert tokamax_op_fusion is not None and tokamax_gmm_fuser is not None
    num_groups, k_dim, two_f = w13_q.shape
    rows = x_q.shape[0]
    scale_m1 = row_scale.astype(jnp.float32).reshape(rows, 1)
    rhs_scale_4d = jnp.broadcast_to(
        w13_scale.reshape(1, 1, 1, two_f), (num_groups, 1, 1, two_f)
    )
    gmm_kwargs: dict[str, object] = dict(
        preferred_element_type=jnp.float32,
        acc_dtype=jnp.float32,
        maybe_quantize_lhs=False,
        fuse_act="silu",
        zero_initialize=True,
    )
    tile_info = _v2_tile_info(tiling, rows, k_dim, two_f, fuse_act=True)
    if tile_info is not None:
        gmm_kwargs["tile_info"] = tile_info

    @tokamax_op_fusion.fuse
    def _fused_fwd(xq_in, xs_in, w13q_in, gs_in, rs4d_in, scale_in):
        act_f32 = tokamax_gmm_fuser.gmm_v2_fusible(
            xq_in,
            w13q_in,
            gs_in,
            rhs_scale=rs4d_in,
            lhs_scale=xs_in,
            **gmm_kwargs,
        )
        return (act_f32 * scale_in).astype(out_dtype)

    return _fused_fwd(x_q, x_scale, w13_q, group_sizes, rhs_scale_4d, scale_m1)


def _fp8_moe_mlp_fused_bwd_impl(
    dout: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    row_scale: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    w13_fwd_tiling: Tiling,
    w13_dlhs_tiling: Tiling,
    w13_drhs_tiling: Tiling,
    w2_dlhs_tiling: Tiling,
    w2_drhs_tiling: Tiling,
    *,
    dx_first_barrier: bool = False,
    dw13_accum: jax.Array | None = None,
    dw2_accum: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    gate_up = fp8_gmm_fwd_quantized(
        _from_i8(x_q),
        x_scale,
        _from_i8(w13_q),
        w13_scale,
        group_sizes,
        w13_fwd_tiling,
        dout.dtype,
        use_gmm_v2=True,
    )
    h_q, h_scale_eff = swiglu_rs_quantize(
        gate_up, row_scale, fused=True, group_sizes=group_sizes
    )
    return _fp8_moe_mlp_bwd_impl(
        dout,
        x_q,
        x_scale,
        gate_up,
        row_scale,
        _to_i8(h_q),
        h_scale_eff,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
        w13_dlhs_tiling,
        w13_drhs_tiling,
        w2_dlhs_tiling,
        w2_drhs_tiling,
        dx_first_barrier=dx_first_barrier,
        dw13_accum=dw13_accum,
        dw2_accum=dw2_accum,
    )


@pallas.jax_op("tt_experts::fp8_moe_mlp_fused_bwd")
def _fp8_moe_mlp_fused_bwd(
    dout: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    row_scale: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    dx_first_barrier: int,
    w13_fwd_tm: int,
    w13_fwd_tk: int,
    w13_fwd_tn: int,
    w13_dlhs_tm: int,
    w13_dlhs_tk: int,
    w13_dlhs_tn: int,
    w13_drhs_tm: int,
    w13_drhs_tk: int,
    w13_drhs_tn: int,
    w2_dlhs_tm: int,
    w2_dlhs_tk: int,
    w2_dlhs_tn: int,
    w2_drhs_tm: int,
    w2_drhs_tk: int,
    w2_drhs_tn: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return _fp8_moe_mlp_fused_bwd_impl(
        dout,
        x_q,
        x_scale,
        row_scale,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
        (w13_fwd_tm, w13_fwd_tk, w13_fwd_tn),
        (w13_dlhs_tm, w13_dlhs_tk, w13_dlhs_tn),
        (w13_drhs_tm, w13_drhs_tk, w13_drhs_tn),
        (w2_dlhs_tm, w2_dlhs_tk, w2_dlhs_tn),
        (w2_drhs_tm, w2_drhs_tk, w2_drhs_tn),
        dx_first_barrier=bool(dx_first_barrier),
    )


@pallas.jax_op("tt_experts::fp8_moe_mlp_fused_bwd_accum_w13")
def _fp8_moe_mlp_fused_bwd_accum_w13(
    dout: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    row_scale: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    dx_first_barrier: int,
    w13_fwd_tm: int,
    w13_fwd_tk: int,
    w13_fwd_tn: int,
    w13_dlhs_tm: int,
    w13_dlhs_tk: int,
    w13_dlhs_tn: int,
    w13_drhs_tm: int,
    w13_drhs_tk: int,
    w13_drhs_tn: int,
    w2_dlhs_tm: int,
    w2_dlhs_tk: int,
    w2_dlhs_tn: int,
    w2_drhs_tm: int,
    w2_drhs_tk: int,
    w2_drhs_tn: int,
    dw13_accum: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return _fp8_moe_mlp_fused_bwd_impl(
        dout,
        x_q,
        x_scale,
        row_scale,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
        (w13_fwd_tm, w13_fwd_tk, w13_fwd_tn),
        (w13_dlhs_tm, w13_dlhs_tk, w13_dlhs_tn),
        (w13_drhs_tm, w13_drhs_tk, w13_drhs_tn),
        (w2_dlhs_tm, w2_dlhs_tk, w2_dlhs_tn),
        (w2_drhs_tm, w2_drhs_tk, w2_drhs_tn),
        dx_first_barrier=bool(dx_first_barrier),
        dw13_accum=dw13_accum,
    )


@pallas.jax_op("tt_experts::fp8_moe_mlp_fused_bwd_accum_w2")
def _fp8_moe_mlp_fused_bwd_accum_w2(
    dout: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    row_scale: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    dx_first_barrier: int,
    w13_fwd_tm: int,
    w13_fwd_tk: int,
    w13_fwd_tn: int,
    w13_dlhs_tm: int,
    w13_dlhs_tk: int,
    w13_dlhs_tn: int,
    w13_drhs_tm: int,
    w13_drhs_tk: int,
    w13_drhs_tn: int,
    w2_dlhs_tm: int,
    w2_dlhs_tk: int,
    w2_dlhs_tn: int,
    w2_drhs_tm: int,
    w2_drhs_tk: int,
    w2_drhs_tn: int,
    dw2_accum: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return _fp8_moe_mlp_fused_bwd_impl(
        dout,
        x_q,
        x_scale,
        row_scale,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
        (w13_fwd_tm, w13_fwd_tk, w13_fwd_tn),
        (w13_dlhs_tm, w13_dlhs_tk, w13_dlhs_tn),
        (w13_drhs_tm, w13_drhs_tk, w13_drhs_tn),
        (w2_dlhs_tm, w2_dlhs_tk, w2_dlhs_tn),
        (w2_drhs_tm, w2_drhs_tk, w2_drhs_tn),
        dx_first_barrier=bool(dx_first_barrier),
        dw2_accum=dw2_accum,
    )


@pallas.jax_op("tt_experts::fp8_moe_mlp_fused_bwd_accum")
def _fp8_moe_mlp_fused_bwd_accum(
    dout: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    row_scale: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    dx_first_barrier: int,
    w13_fwd_tm: int,
    w13_fwd_tk: int,
    w13_fwd_tn: int,
    w13_dlhs_tm: int,
    w13_dlhs_tk: int,
    w13_dlhs_tn: int,
    w13_drhs_tm: int,
    w13_drhs_tk: int,
    w13_drhs_tn: int,
    w2_dlhs_tm: int,
    w2_dlhs_tk: int,
    w2_dlhs_tn: int,
    w2_drhs_tm: int,
    w2_drhs_tk: int,
    w2_drhs_tn: int,
    dw13_accum: jax.Array,
    dw2_accum: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return _fp8_moe_mlp_fused_bwd_impl(
        dout,
        x_q,
        x_scale,
        row_scale,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
        (w13_fwd_tm, w13_fwd_tk, w13_fwd_tn),
        (w13_dlhs_tm, w13_dlhs_tk, w13_dlhs_tn),
        (w13_drhs_tm, w13_drhs_tk, w13_drhs_tn),
        (w2_dlhs_tm, w2_dlhs_tk, w2_dlhs_tn),
        (w2_drhs_tm, w2_drhs_tk, w2_drhs_tn),
        dx_first_barrier=bool(dx_first_barrier),
        dw13_accum=dw13_accum,
        dw2_accum=dw2_accum,
    )


@pallas.jax_op("tt_experts::fp8_moe_mlp_fused_pre")
def _fp8_moe_mlp_fused_pre_fwd(
    lhs: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    row_scale: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    fused_lhs: int,
    dx_first_barrier: int,
    w13_fwd_tm: int,
    w13_fwd_tk: int,
    w13_fwd_tn: int,
    w13_dlhs_tm: int,
    w13_dlhs_tk: int,
    w13_dlhs_tn: int,
    w13_drhs_tm: int,
    w13_drhs_tk: int,
    w13_drhs_tn: int,
    w2_fwd_tm: int,
    w2_fwd_tk: int,
    w2_fwd_tn: int,
    w2_dlhs_tm: int,
    w2_dlhs_tk: int,
    w2_dlhs_tn: int,
    w2_drhs_tm: int,
    w2_drhs_tk: int,
    w2_drhs_tn: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fused-forward W13+SiLU+row_scale + W2 with in-kernel LHS quant on v7x."""
    del (
        w13,
        w2,
        dx_first_barrier,
        w13_dlhs_tm,
        w13_dlhs_tk,
        w13_dlhs_tn,
        w13_drhs_tm,
        w13_drhs_tk,
        w13_drhs_tn,
        w2_dlhs_tm,
        w2_dlhs_tk,
        w2_dlhs_tn,
        w2_drhs_tm,
        w2_drhs_tk,
        w2_drhs_tn,
    )
    w13_q_f8 = _from_i8(w13_q)
    w2_q_f8 = _from_i8(w2_q)
    x_q, x_scale = _quantize_rows_pallas(lhs, group_sizes)
    hidden_rf = _fp8_w13_silu_scaled_fused(
        x_q,
        x_scale,
        w13_q_f8,
        w13_scale,
        group_sizes,
        row_scale,
        (w13_fwd_tm, w13_fwd_tk, w13_fwd_tn),
        lhs.dtype,
    )
    if fused_lhs and has_fp8_mxu():
        out = fp8_gmm_fwd_fused_lhs(
            hidden_rf,
            w2_q_f8,
            w2_scale,
            group_sizes,
            lhs.dtype,
            tiling=(w2_fwd_tm, w2_fwd_tk, w2_fwd_tn),
        )
    else:
        h_q, h_scale = _quantize_rows_pallas(hidden_rf, group_sizes)
        out = fp8_gmm_fwd_quantized(
            h_q,
            h_scale,
            w2_q_f8,
            w2_scale,
            group_sizes,
            (w2_fwd_tm, w2_fwd_tk, w2_fwd_tn),
            lhs.dtype,
            use_gmm_v2=True,
        )
    return out, _to_i8(x_q), x_scale


def _moe_mlp_fused_pre_setup_context(ctx, inputs, output):
    _, _, _, row_scale, w13_q, w13_scale, w2_q, w2_scale, group_sizes, *static = (
        inputs
    )
    _, x_q, x_scale = output
    ctx.mark_non_differentiable(x_q, x_scale)
    ctx.save_for_backward(
        x_q,
        x_scale,
        row_scale,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
    )
    ctx.num_static = len(static)
    # static = (fused_lhs, dx_first_barrier, w13_fwd(3), w13_dlhs(3), w13_drhs(3), w2_fwd(3), w2_dlhs(3), w2_drhs(3))
    ctx.bwd_tilings = (static[1], *static[2:11], *static[14:20])


def _moe_mlp_fused_pre_backward(ctx, grad_out, *unused):
    del unused
    grad_x, grad_w13, grad_w2, d_row_scale = _fp8_moe_mlp_fused_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_tilings
    )
    # lhs, w13, w2, row_scale, w13_q, w13_scale, w2_q, w2_scale, group_sizes, static
    return (grad_x, grad_w13, grad_w2, d_row_scale, None, None, None, None, None) + (
        None,
    ) * ctx.num_static


_fp8_moe_mlp_fused_pre_fwd.register_autograd(
    _moe_mlp_fused_pre_backward, setup_context=_moe_mlp_fused_pre_setup_context
)


@pallas.jax_op("tt_experts::fp8_moe_mlp_lhs_pre")
def _fp8_moe_mlp_lhs_pre_fwd(
    lhs_carrier: jax.Array,
    lhs_q: jax.Array,
    lhs_scale: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    row_scale: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    dx_first_barrier: int,
    w13_fwd_tm: int,
    w13_fwd_tk: int,
    w13_fwd_tn: int,
    w13_dlhs_tm: int,
    w13_dlhs_tk: int,
    w13_dlhs_tn: int,
    w13_drhs_tm: int,
    w13_drhs_tk: int,
    w13_drhs_tn: int,
    w2_fwd_tm: int,
    w2_fwd_tk: int,
    w2_fwd_tn: int,
    w2_dlhs_tm: int,
    w2_dlhs_tk: int,
    w2_dlhs_tn: int,
    w2_drhs_tm: int,
    w2_drhs_tk: int,
    w2_drhs_tn: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Merged W13 + SwiGLU + row_scale + W2 on pre-quantized LHS and weights."""
    del (
        w13,
        w2,
        dx_first_barrier,
        w13_dlhs_tm,
        w13_dlhs_tk,
        w13_dlhs_tn,
        w13_drhs_tm,
        w13_drhs_tk,
        w13_drhs_tn,
        w2_dlhs_tm,
        w2_dlhs_tk,
        w2_dlhs_tn,
        w2_drhs_tm,
        w2_drhs_tk,
        w2_drhs_tn,
    )
    w13_q_f8 = _from_i8(w13_q)
    w2_q_f8 = _from_i8(w2_q)
    x_q_f8 = _from_i8(lhs_q)
    x_scale_2d = lhs_scale.reshape(-1, 1)
    gate_up = fp8_gmm_fwd_quantized(
        x_q_f8,
        x_scale_2d,
        w13_q_f8,
        w13_scale,
        group_sizes,
        (w13_fwd_tm, w13_fwd_tk, w13_fwd_tn),
        lhs_carrier.dtype,
        use_gmm_v2=True,
    )
    h_q, h_scale_eff = swiglu_rs_quantize(
        gate_up, row_scale, fused=True, group_sizes=group_sizes
    )
    out = fp8_gmm_fwd_quantized(
        h_q,
        h_scale_eff,
        w2_q_f8,
        w2_scale,
        group_sizes,
        (w2_fwd_tm, w2_fwd_tk, w2_fwd_tn),
        gate_up.dtype,
        use_gmm_v2=True,
    )
    return out, gate_up, h_q, h_scale_eff


def _moe_mlp_lhs_pre_setup_context(ctx, inputs, output):
    (
        _,
        lhs_q,
        lhs_scale,
        _,
        _,
        row_scale,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
        *static,
    ) = inputs
    _, gate_up, h_q, h_scale_eff = output
    ctx.mark_non_differentiable(gate_up, h_q, h_scale_eff)
    ctx.save_for_backward(
        lhs_q,
        lhs_scale.reshape(-1, 1),
        gate_up,
        row_scale,
        h_q,
        h_scale_eff,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
    )
    ctx.num_static = len(static)
    # static = (dx_first_barrier, w13_fwd(3), w13_dlhs(3), w13_drhs(3), w2_fwd(3), w2_dlhs(3), w2_drhs(3))
    ctx.bwd_tilings = (static[0], *static[4:10], *static[13:19])


def _moe_mlp_lhs_pre_backward(ctx, grad_out, *unused):
    del unused
    grad_x, grad_w13, grad_w2, d_row_scale = _fp8_moe_mlp_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_tilings
    )
    # lhs_carrier, lhs_q, lhs_scale, w13, w2, row_scale, w13_q, w13_scale,
    # w2_q, w2_scale, group_sizes, static
    return (
        grad_x,
        None,
        None,
        grad_w13,
        grad_w2,
        d_row_scale,
        None,
        None,
        None,
        None,
        None,
    ) + (None,) * ctx.num_static


_fp8_moe_mlp_lhs_pre_fwd.register_autograd(
    _moe_mlp_lhs_pre_backward, setup_context=_moe_mlp_lhs_pre_setup_context
)


@pallas.jax_op("tt_experts::fp8_moe_mlp_fused_lhs_pre")
def _fp8_moe_mlp_fused_lhs_pre_fwd(
    lhs_carrier: jax.Array,
    lhs_q: jax.Array,
    lhs_scale: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    row_scale: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    group_sizes: jax.Array,
    fused_lhs: int,
    dx_first_barrier: int,
    w13_fwd_tm: int,
    w13_fwd_tk: int,
    w13_fwd_tn: int,
    w13_dlhs_tm: int,
    w13_dlhs_tk: int,
    w13_dlhs_tn: int,
    w13_drhs_tm: int,
    w13_drhs_tk: int,
    w13_drhs_tn: int,
    w2_fwd_tm: int,
    w2_fwd_tk: int,
    w2_fwd_tn: int,
    w2_dlhs_tm: int,
    w2_dlhs_tk: int,
    w2_dlhs_tn: int,
    w2_drhs_tm: int,
    w2_drhs_tk: int,
    w2_drhs_tn: int,
) -> jax.Array:
    """Fused-forward W13+SiLU+row_scale + W2 on pre-quantized LHS and weights."""
    del (
        w13,
        w2,
        dx_first_barrier,
        w13_dlhs_tm,
        w13_dlhs_tk,
        w13_dlhs_tn,
        w13_drhs_tm,
        w13_drhs_tk,
        w13_drhs_tn,
        w2_dlhs_tm,
        w2_dlhs_tk,
        w2_dlhs_tn,
        w2_drhs_tm,
        w2_drhs_tk,
        w2_drhs_tn,
    )
    w13_q_f8 = _from_i8(w13_q)
    w2_q_f8 = _from_i8(w2_q)
    x_q_f8 = _from_i8(lhs_q)
    x_scale_2d = lhs_scale.reshape(-1, 1)
    hidden_rf = _fp8_w13_silu_scaled_fused(
        x_q_f8,
        x_scale_2d,
        w13_q_f8,
        w13_scale,
        group_sizes,
        row_scale,
        (w13_fwd_tm, w13_fwd_tk, w13_fwd_tn),
        lhs_carrier.dtype,
    )
    if fused_lhs and has_fp8_mxu():
        return fp8_gmm_fwd_fused_lhs(
            hidden_rf,
            w2_q_f8,
            w2_scale,
            group_sizes,
            lhs_carrier.dtype,
            tiling=(w2_fwd_tm, w2_fwd_tk, w2_fwd_tn),
        )
    h_q, h_scale = _quantize_rows_pallas(hidden_rf, group_sizes)
    return fp8_gmm_fwd_quantized(
        h_q,
        h_scale,
        w2_q_f8,
        w2_scale,
        group_sizes,
        (w2_fwd_tm, w2_fwd_tk, w2_fwd_tn),
        lhs_carrier.dtype,
        use_gmm_v2=True,
    )


def _moe_mlp_fused_lhs_pre_setup_context(ctx, inputs, output):
    del output
    (
        _,
        lhs_q,
        lhs_scale,
        _,
        _,
        row_scale,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
        *static,
    ) = inputs
    ctx.save_for_backward(
        lhs_q,
        lhs_scale.reshape(-1, 1),
        row_scale,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        group_sizes,
    )
    ctx.num_static = len(static)
    # static = (fused_lhs, dx_first_barrier, w13_fwd(3), w13_dlhs(3), w13_drhs(3), w2_fwd(3), w2_dlhs(3), w2_drhs(3))
    ctx.bwd_tilings = (static[1], *static[2:11], *static[14:20])


def _moe_mlp_fused_lhs_pre_backward(ctx, grad_out):
    grad_x, grad_w13, grad_w2, d_row_scale = _fp8_moe_mlp_fused_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_tilings
    )
    # lhs_carrier, lhs_q, lhs_scale, w13, w2, row_scale, w13_q, w13_scale,
    # w2_q, w2_scale, group_sizes, static
    return (
        grad_x,
        None,
        None,
        grad_w13,
        grad_w2,
        d_row_scale,
        None,
        None,
        None,
        None,
        None,
    ) + (None,) * ctx.num_static


_fp8_moe_mlp_fused_lhs_pre_fwd.register_autograd(
    _moe_mlp_fused_lhs_pre_backward,
    setup_context=_moe_mlp_fused_lhs_pre_setup_context,
)


def fp8_moe_mlp_pallas_2d(
    lhs: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    group_sizes: torch.Tensor,
    row_scale: torch.Tensor,
    *,
    w13_tilings: tuple[Tiling, Tiling, Tiling],
    w2_tilings: tuple[Tiling, Tiling, Tiling],
    w13_q: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_q: torch.Tensor,
    w2_scale: torch.Tensor,
    fused_lhs_quant: bool = True,
    fused_w13_fwd: bool = False,
    dx_first_barrier: bool = False,
    lhs_q: torch.Tensor | None = None,
    lhs_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Merged FP8 v2 MoE MLP ``((silu(gate) * up) * row_scale) @ W2``.

    When ``lhs_q`` and ``lhs_scale`` (from pre-all-gather
    `quantize_tokens_rowwise`) are provided, forward skips LHS quantization
    and uses ``lhs`` only to route the BF16 input gradient.
    """
    sizes = _int32(group_sizes)
    rs_1d = row_scale.reshape(-1)
    tilings_flat = (
        *w13_tilings[0],
        *w13_tilings[1],
        *w13_tilings[2],
        *w2_tilings[0],
        *w2_tilings[1],
        *w2_tilings[2],
    )
    use_fused = (
        fused_w13_fwd
        and _HAS_GMM_FUSER
        and lhs.shape[0] % 32 == 0
        and lhs.shape[1] % 128 == 0
        and (w13.shape[2] // 2) % 128 == 0
    )
    if lhs_q is not None:
        if lhs_scale is None:
            raise ValueError("lhs_q requires lhs_scale")
        if use_fused:
            return _fp8_moe_mlp_fused_lhs_pre_fwd(
                lhs,
                lhs_q,
                lhs_scale,
                w13,
                w2,
                rs_1d,
                w13_q,
                w13_scale,
                w2_q,
                w2_scale,
                sizes,
                int(fused_lhs_quant),
                int(dx_first_barrier),
                *tilings_flat,
            )
        out, *_ = _fp8_moe_mlp_lhs_pre_fwd(
            lhs,
            lhs_q,
            lhs_scale,
            w13,
            w2,
            rs_1d,
            w13_q,
            w13_scale,
            w2_q,
            w2_scale,
            sizes,
            int(dx_first_barrier),
            *tilings_flat,
        )
        return out
    if use_fused:
        out, *_ = _fp8_moe_mlp_fused_pre_fwd(
            lhs,
            w13,
            w2,
            rs_1d,
            w13_q,
            w13_scale,
            w2_q,
            w2_scale,
            sizes,
            int(fused_lhs_quant),
            int(dx_first_barrier),
            *tilings_flat,
        )
        return out
    out, *_ = _fp8_moe_mlp_pre_fwd(
        lhs,
        w13,
        w2,
        rs_1d,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        sizes,
        int(fused_lhs_quant),
        int(dx_first_barrier),
        *tilings_flat,
    )
    return out


__all__ = [
    "fp8_gmm_bwd",
    "fp8_gmm_bwd_quantized",
    "fp8_gmm_fwd",
    "fp8_gmm_fwd_quantized",
    "fp8_moe_mlp_pallas_2d",
    "fp8_paired_segment_matmul_pallas_2d",
    "fp8_segment_matmul_pallas_2d",
    "fp8_swiglu_segment_matmul_pallas_2d",
    "has_fp8_mxu",
    "prequantize_weight_shard",
    "quantize_operands",
    "quantize_weight_shard_from_amax",
    "swiglu_grad_scaled_and_quant",
    "swiglu_rs_grad",
    "swiglu_rs_quantize",
    "weight_col_amax",
]
