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
from torchtitan.experiments.tpu.kernels import linear_bwd_gather
from torchtitan.experiments.tpu.kernels.linear_combine_fwd import Tiles as LinearCombineTiles
from torchtitan.experiments.tpu.kernels.linear_combine_fwd import linear_combine_fwd
from torchtitan.experiments.tpu.kernels.pallas_naming import call_named
from torchtitan.experiments.tpu.kernels.ragged_gather_tc import _roe_gather_fwd

FWD_DTYPE = jnp.float8_e4m3fn
BWD_DTYPE = jnp.float8_e5m2
_PRECISION = (jax.lax.Precision.DEFAULT, jax.lax.Precision.DEFAULT)

Tiling = tuple[int, int, int]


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
    tiling: Tiling, m_rows: int, k_dim: int, n_dim: int
) -> tokamax_gmm_v2.TileSizes | None:
    """Builds a v2 TileSizes from ``tiling``, or None to use Tokamax auto-tiling."""
    tm, tk, tn = tiling
    if tm <= 0:
        return None
    tk = tk if tk > 0 else k_dim
    tn = tn if tn > 0 else n_dim
    bucket_base = min(128, tm)
    if (
        tm > m_rows
        or tk > k_dim
        or tn > n_dim
        or tm % bucket_base != 0
        or tk % 128 != 0
        or tn % 128 != 0
    ):
        return None
    return tokamax_gmm_v2.TileSizes(
        tile_m=tm,
        tile_k=tk,
        tile_n=tn,
        bucket_base=bucket_base,
        lhs_buffer_count=2,
        rhs_buffer_count=2,
    )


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


def _quantize_dweight_dout(
    dout_f32: jax.Array, lhs_scale: jax.Array, routed: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """dW's ``dY * x_scale`` in e5m2 with one scale per column over the routed rows.

    ``dout_f32`` is already zero past the routed count, but a stale row's
    ``lhs_scale`` can be inf/NaN and ``0 * inf`` is NaN, so the product is
    masked again before the per-column absmax. Only this mask keeps those rows
    out on every backend: CPU's max skips NaN, TPU's propagates it.
    """
    return _quantize(jnp.where(routed, dout_f32 * lhs_scale, 0.0), BWD_DTYPE, 0)


# TT_EXPERT_DY_ROUTED_QUANT=1 quantizes the expert backward's dY in two Pallas
# passes over the routed rows only, instead of XLA passes over the whole
# capacity buffer. TODO(jackoh): move the env switch to a config field before
# review (it needs a static op arg through the expert config).
_DOUT_QUANT_ENV = "TT_EXPERT_DY_ROUTED_QUANT"
# Rows per block: the fastest of 64 / 128 / 256 on tpu7x at N 4096 and 7168.
_DOUT_QUANT_ROW_BLOCK = 256
# Scoped VMEM for both passes; a 256-row block at N 7168 fits in it.
_DOUT_QUANT_VMEM_LIMIT_BYTES = 48 * 2**20


def _quantize_dout_routed(
    dout: jax.Array,
    rhs_scale: jax.Array,
    lhs_scale: jax.Array,
    group_sizes: jax.Array,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """`fp8_gmm_bwd_quantized`'s two e5m2 quantizes of dY, on the routed rows only.

    Returns ``(dlhs_dout [M, N], dlhs_scale [M, 1], drhs_dout [M, N],
    drhs_scale [1, N])``, bit-identical to the XLA path on rows below
    ``sum(group_sizes)``. Rows past it are capacity padding at the end of the
    buffer: their row blocks are not read or written, so those output rows are
    undefined (no GEMM reads them: gmm_v2 and tgmm_v2 mask rows outside the
    groups). Pass 1 takes the per-column amax of ``dY * lhs_scale``; pass 2
    writes both quantized copies and the row scales.
    """
    rows, n_dim = dout.shape
    block = _DOUT_QUANT_ROW_BLOCK
    count = jnp.sum(group_sizes.astype(jnp.int32)).reshape(1)

    def row_block(i, count_ref):
        # Past the routed rows, stay on the last routed block: no DMA, no
        # write-back.
        last_routed = jnp.maximum(pl.cdiv(count_ref[0], block) - 1, 0)
        return jnp.minimum(i, last_routed), 0

    def routed_rows(count_ref):
        start = pl.program_id(0) * block
        offsets = jax.lax.broadcasted_iota(jnp.int32, (block, 1), 0)
        return start + offsets < count_ref[0]

    def col_amax_kernel(count_ref, dout_ref, lhs_scale_ref, amax_ref):
        @pl.when(pl.program_id(0) == 0)
        def _():
            amax_ref[...] = jnp.zeros_like(amax_ref)

        @pl.when(pl.program_id(0) * block < count_ref[0])
        def _():
            x = dout_ref[...].astype(jnp.float32) * lhs_scale_ref[...]
            x = jnp.where(routed_rows(count_ref), x, 0.0)
            amax_ref[...] = jnp.maximum(
                amax_ref[...], jnp.max(jnp.abs(x), axis=0, keepdims=True)
            )

    def quant_kernel(
        count_ref, dout_ref, rhs_scale_ref, lhs_scale_ref, col_scale_ref,
        dlhs_ref, dlhs_scale_ref, drhs_ref,
    ):
        @pl.when(pl.program_id(0) * block < count_ref[0])
        def _():
            routed = routed_rows(count_ref)
            x = jnp.where(routed, dout_ref[...].astype(jnp.float32), 0.0)
            xa = x * rhs_scale_ref[...]
            amax = jnp.max(jnp.abs(xa), axis=1, keepdims=True)
            scale = fp8_scale.scale_from_amax(amax, BWD_DTYPE)
            dlhs_ref[...] = (xa / scale).astype(BWD_DTYPE)
            dlhs_scale_ref[...] = scale
            xb = jnp.where(routed, x * lhs_scale_ref[...], 0.0)
            drhs_ref[...] = (xb / col_scale_ref[...]).astype(BWD_DTYPE)

    whole_row = pl.BlockSpec((1, n_dim), lambda i, count_ref: (0, 0))
    params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",),
        vmem_limit_bytes=_DOUT_QUANT_VMEM_LIMIT_BYTES,
    )
    col_amax = pl.pallas_call(
        col_amax_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(pl.cdiv(rows, block),),
            in_specs=[
                pl.BlockSpec((block, n_dim), row_block),
                pl.BlockSpec((block, 1), row_block),
            ],
            out_specs=whole_row,
        ),
        out_shape=jax.ShapeDtypeStruct((1, n_dim), jnp.float32),
        compiler_params=params,
        interpret=pltpu.InterpretParams() if interpret else False,
        name="fp8_dout_col_amax",
    )(count, dout, lhs_scale)
    col_scale = fp8_scale.scale_from_amax(col_amax, BWD_DTYPE)
    dlhs_dout, dlhs_scale, drhs_dout = pl.pallas_call(
        quant_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(pl.cdiv(rows, block),),
            in_specs=[
                pl.BlockSpec((block, n_dim), row_block),
                whole_row,
                pl.BlockSpec((block, 1), row_block),
                whole_row,
            ],
            out_specs=[
                pl.BlockSpec((block, n_dim), row_block),
                pl.BlockSpec((block, 1), row_block),
                pl.BlockSpec((block, n_dim), row_block),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((rows, n_dim), BWD_DTYPE),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
            jax.ShapeDtypeStruct((rows, n_dim), BWD_DTYPE),
        ],
        compiler_params=params,
        interpret=pltpu.InterpretParams() if interpret else False,
        name="fp8_dout_quant",
    )(count, dout, rhs_scale, lhs_scale, col_scale)
    return dlhs_dout, dlhs_scale, drhs_dout, col_scale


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
    dout_quantized: (
        tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None
    ) = None,
) -> tuple[jax.Array, jax.Array]:
    """Returns ``(dlhs[M, K], drhs[G, K, N])`` from the forward's FP8 operands.

    ``dout_quantized``: ``_quantize_dout_routed``'s output, used instead of
    quantizing dY here.

    ``group_sizes`` may sum to less than M, as under expert parallelism, where
    the rows past the routed count hold stale data (or uninitialized output of
    the previous GEMM). Those rows reach no output row inside the groups and no
    weight gradient: dY is zeroed there before any scale is computed, so in
    particular dW's per-column scale over tokens covers only the routed rows.
    dlhs rows past the routed count are left undefined, as in the forward.
    """
    num_groups, k_dim, n_dim = rhs_q.shape
    if dout_quantized is None:
        routed = _routed_rows(dout.shape[0], group_sizes)
        dout_f32 = jnp.where(routed, dout.astype(jnp.float32), 0.0)

        # dX = dY @ W.T contracts over N, along which W is scaled: fold W's
        # column scale into dY so the forward's raw e4m3 W can be used as is.
        dlhs_dout, dlhs_dout_scale = _quantize(dout_f32 * rhs_scale, BWD_DTYPE, 1)
    else:
        dlhs_dout, dlhs_dout_scale, drhs_dout, drhs_dout_scale = dout_quantized
    if use_gmm_v2:
        dlhs_kwargs: dict[str, object] = dict(
            lhs_scale=dlhs_dout_scale,
            preferred_element_type=jnp.dtype(dout.dtype),
            acc_dtype=jnp.float32,
            maybe_quantize_lhs=False,
            transpose_rhs=True,
            zero_initialize=True,
        )
        dlhs_tiles = _v2_tile_info(dlhs_tiling, dout.shape[0], n_dim, k_dim)
        if dlhs_tiles is not None:
            dlhs_kwargs["tile_info"] = dlhs_tiles
        grad_lhs = call_named(
            tokamax_gmm_v2.gmm_v2,
            "fp8_moe_gmm_v2_dlhs",
            dlhs_dout,
            rhs_q,
            group_sizes,
            **dlhs_kwargs,
        )
    else:
        grad_lhs = call_named(
            tokamax_gmm.gmm,
            "fp8_moe_gmm_dlhs",
            tokamax_gmm.QArray(qvalue=dlhs_dout, scale=dlhs_dout_scale),  # scale [M, 1]
            rhs_q,
            group_sizes,
            precision=_PRECISION,
            out_dtype=dout.dtype,
            tiling=_resolve(dlhs_tiling, n_dim, k_dim),
            transpose_rhs=True,
            interpret=interpret,
        )

    # dW = X.T @ dY contracts over tokens, along which X is scaled: fold X's row
    # scale into dY, then give dY one scale per column.
    if dout_quantized is None:
        drhs_dout, drhs_dout_scale = _quantize_dweight_dout(
            dout_f32, lhs_scale, routed
        )
    if use_gmm_v2:
        drhs_kwargs: dict[str, object] = dict(
            rhs_scale=drhs_dout_scale.reshape(1, 1, n_dim),
            preferred_element_type=jnp.dtype(rhs_dtype),
            acc_dtype=jnp.float32,
        )
        drhs_tiles = _v2_tile_info(drhs_tiling, dout.shape[0], k_dim, n_dim)
        if drhs_tiles is not None:
            drhs_kwargs["tile_info"] = drhs_tiles
        grad_rhs = call_named(
            tokamax_tgmm_v2.tgmm_v2,
            "fp8_moe_tgmm_v2_drhs",
            lhs_q,
            drhs_dout,
            group_sizes,
            num_actual_groups=num_groups,
            **drhs_kwargs,
        )
    else:
        drhs_tm, drhs_tk, drhs_tn = _resolve(drhs_tiling, k_dim, n_dim)
        drhs_tk = _clamp_v1_drhs_tk(drhs_tk, k_dim, dout.shape[0])
        grad_rhs = call_named(
            tokamax_gmm.tgmm,
            "fp8_moe_tgmm_drhs",
            jnp.swapaxes(lhs_q, 0, 1),  # [K, M], raw e4m3 values
            tokamax_gmm.QArray(qvalue=drhs_dout, scale=drhs_dout_scale),  # scale [1, N]
            group_sizes,
            precision=_PRECISION,
            # Store in the weight's dtype; autograd would cast to it anyway.
            out_dtype=rhs_dtype,
            tiling=(drhs_tm, drhs_tk, drhs_tn),
            num_actual_groups=num_groups,
            interpret=interpret,
        )
    return grad_lhs, grad_rhs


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
    dout_quantized=None,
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
        dout_quantized=dout_quantized,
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
    tile_m = min(_SWIGLU_QUANT_TILE_M, rows)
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
    local_amax = _weight_col_amax(shard)
    if reduce_amax is not None:
        amax = reduce_amax(local_amax)
    else:
        amax = all_gather(local_amax).amax(dim=0, keepdim=True)
    rhs_q = all_gather(_weight_quant_fp8(shard, amax))
    rhs_scale = torch.clamp(
        amax / float(jnp.finfo(FWD_DTYPE).max), min=fp8_scale.MIN_SCALE
    )
    return rhs_q, rhs_scale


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


def unpack_e4m3_rows(packed: jax.Array) -> jax.Array:
    """``token_dispatcher._quantize_rows_packed``'s BF16 view -> e4m3 ``[M, K]``.

    ``packed [M, K // 2]`` (any trailing shape with that size) holds row
    column ``j`` in its low byte and column ``j + K // 2`` in its high byte,
    with the high byte's low 7 bits flipped (see `_quantize_rows_packed`).
    """
    u16 = jax.lax.bitcast_convert_type(packed.reshape(packed.shape[0], -1), jnp.uint16)
    hi = u16 >> 8
    hi = jnp.where((hi & 0x7F) == 0, hi & 0x80, hi ^ 0x7F)
    halves = [(u16 & 0xFF).astype(jnp.uint8), hi.astype(jnp.uint8)]
    return jax.lax.bitcast_convert_type(jnp.concatenate(halves, axis=1), FWD_DTYPE)


@pallas.jax_op("tt_experts::fp8_paired_grouped_mm_direct")
def _fp8_paired_direct_fwd(
    lhs: jax.Array,
    lhs_packed: jax.Array,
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
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`_fp8_paired_pre_fwd` on lhs given as its e4m3 bytes and row scales.

    ``lhs`` is not read: it is only the autograd input that dX goes to.
    ``(lhs_packed, lhs_scale)`` are what `_quantize(lhs, axis=1)` would give
    (bit-identical: ``lhs`` is their dequantization, same absmax formula).
    """
    del lhs, rhs_a, rhs_b, dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    out, lhs_q = _paired_direct_gemm(
        lhs_packed, lhs_scale, rhs_q, rhs_scale, group_sizes,
        (fwd_tm, fwd_tk, fwd_tn), use_gmm_v2,
    )
    return out, lhs_q, lhs_scale


def _paired_direct_gemm(
    lhs_packed, lhs_scale, rhs_q, rhs_scale, group_sizes, tiling, use_gmm_v2
):
    """`_fp8_paired_direct_fwd`'s GEMM and its e4m3 rows as int8 (a plain JAX
    function)."""
    # roe_fp8_gather_unpack already hands over e4m3 rows: no unpack then.
    lhs_q = (
        lhs_packed.reshape(lhs_packed.shape[0], -1)
        if lhs_packed.dtype == FWD_DTYPE
        else unpack_e4m3_rows(lhs_packed)
    )
    out = fp8_gmm_fwd_quantized(
        lhs_q,
        lhs_scale,
        _from_i8(rhs_q),
        rhs_scale,
        group_sizes,
        tiling,
        jnp.bfloat16,
        use_gmm_v2=bool(use_gmm_v2),
    )
    return out, _to_i8(lhs_q)


def _paired_direct_setup_context(ctx, inputs, output):
    _, _, _, _, _, rhs_q, rhs_scale, group_sizes, *static = inputs
    _, lhs_q, lhs_scale = output
    ctx.mark_non_differentiable(lhs_q, lhs_scale)
    ctx.save_for_backward(lhs_q, lhs_scale, rhs_q, rhs_scale, group_sizes)
    ctx.num_static = len(static)
    # Drop the forward tiling.
    ctx.bwd_tilings = tuple(static[3:])


def _paired_direct_backward(ctx, grad_out, *unused_residual_grads):
    del unused_residual_grads
    grad_lhs, grad_a, grad_b = _fp8_paired_grouped_mm_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_tilings
    )
    # lhs, lhs_packed, lhs_scale, rhs_a, rhs_b, rhs_q, rhs_scale, group_sizes.
    return (grad_lhs, None, None, grad_a, grad_b, None, None, None) + (
        None,
    ) * ctx.num_static


_fp8_paired_direct_fwd.register_autograd(
    _paired_direct_backward, setup_context=_paired_direct_setup_context
)


# The dX GEMM contracts over 2F (4096 for DeepSeek-V3): two whole [2F, D] e4m3
# weights do not fit VMEM (69.3 of 63.9 MB), so stream them.
# tile_n 3584 (half of D = 7168) was fastest on tpu7x, 6.816 ms vs 7.402 (1024)
# and 8.475 (512) per DeepSeek-V3 chunk.
_DX_COMBINE_TILES = LinearCombineTiles(tile_n=3584, stream_w=True)


@pallas.jax_op("tt_experts::fp8_paired_grouped_mm_direct_dxc")
def _fp8_paired_direct_dxc_fwd(
    x_tokens: jax.Array,
    lhs_packed: jax.Array,
    lhs_scale: jax.Array,
    rhs_a: jax.Array,
    rhs_b: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    token_indices: jax.Array,
    start_count: jax.Array,
    sorted_tokens: jax.Array,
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
    """`_fp8_paired_direct_fwd` whose dX goes to the
    RoE window's tokens, not the sorted rows.

    ``x_tokens`` (BF16 ``[G, D // 128, 128]``, the dequantized all-gathered
    tokens) is only the autograd input: the backward writes dX straight into
    token order with `linear_combine_fwd` (dX GEMM + top-k sum in one kernel),
    replacing the dX GEMM + repack + `ragged_gather_reduce_tc` of the sort-
    gather's backward. The forward and its saved e4m3 rows are
    `_fp8_paired_direct_fwd`'s.
    """
    del x_tokens, rhs_a, rhs_b, token_indices, start_count, sorted_tokens
    del dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    out, lhs_q = _paired_direct_gemm(
        lhs_packed, lhs_scale, rhs_q, rhs_scale, group_sizes,
        (fwd_tm, fwd_tk, fwd_tn), use_gmm_v2,
    )
    return out, lhs_q, lhs_scale


@pallas.jax_op("tt_experts::fp8_paired_grouped_mm_direct_dxc_bwd")
def _fp8_paired_direct_dxc_bwd(
    dout: jax.Array,
    x_tokens: jax.Array,
    lhs_q: jax.Array,
    lhs_scale: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    token_indices: jax.Array,
    start_count: jax.Array,
    sorted_tokens: jax.Array,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``(dX in token order [G, D // 128, 128], dW_a, dW_b)``.

    dX = dY @ W.T with W's column scale folded into dY, quantized e5m2 per row
    (as `fp8_gmm_bwd_quantized`), then `linear_combine_fwd` against W read
    as is with ``transpose_w`` (weight scale 1). Each top-k add rounds to BF16
    (not one FP32 sum), as in the fused W2 combine's forward. dW is
    `_fp8_paired_grouped_mm_bwd`'s (its unused dX GEMM is dead code here).
    """
    dout_quantized = None
    if os.environ.get(_DOUT_QUANT_ENV) == "1":
        dout_quantized = _quantize_dout_routed(
            dout, rhs_scale.reshape(1, -1), lhs_scale, group_sizes
        )
    _, grad_rhs = _bwd_from_residuals(
        (lhs_q, lhs_scale, rhs_q, rhs_scale, group_sizes),
        dout,
        (dlhs_tm, dlhs_tk, dlhs_tn),
        (drhs_tm, drhs_tk, drhs_tn),
        use_gmm_v2=bool(use_gmm_v2),
        dout_quantized=dout_quantized,
    )
    grad_a, grad_b = jnp.split(grad_rhs, 2, axis=2)
    if dout_quantized is None:
        routed = _routed_rows(dout.shape[0], group_sizes)
        dout_f32 = jnp.where(routed, dout.astype(jnp.float32), 0.0)
        dx_q, dx_scale = _quantize(dout_f32 * rhs_scale, BWD_DTYPE, 1)
    else:
        dx_q, dx_scale = dout_quantized[:2]
    w_q = _from_i8(rhs_q)  # [E, K, N]: contracted over N with transpose_w.
    dx = linear_combine_fwd(
        dx_q, dx_scale, w_q, jnp.ones((1, w_q.shape[1]), jnp.float32),
        group_sizes, token_indices, start_count[0], sorted_tokens,
        num_out_tokens=x_tokens.shape[0], tiles=_DX_COMBINE_TILES,
        transpose_w=True,
    )
    return dx.reshape(x_tokens.shape).astype(x_tokens.dtype), grad_a, grad_b


def _paired_direct_dxc_setup_context(ctx, inputs, output):
    (x_tokens, _, _, _, _, rhs_q, rhs_scale, group_sizes,
     token_indices, start_count, sorted_tokens, *static) = inputs
    _, lhs_q, lhs_scale = output
    ctx.mark_non_differentiable(lhs_q, lhs_scale)
    ctx.save_for_backward(
        x_tokens, lhs_q, lhs_scale, rhs_q, rhs_scale, group_sizes,
        token_indices, start_count, sorted_tokens,
    )
    ctx.num_static = len(static)
    ctx.bwd_tilings = tuple(static[3:])


def _paired_direct_dxc_backward(ctx, grad_out, *unused_residual_grads):
    del unused_residual_grads
    dx, grad_a, grad_b = _fp8_paired_direct_dxc_bwd(
        grad_out, *ctx.saved_tensors, *ctx.bwd_tilings
    )
    # x_tokens, lhs_packed, lhs_scale, rhs_a, rhs_b, rhs_q, rhs_scale,
    # group_sizes, token_indices, start_count, sorted_tokens.
    return (dx, None, None, grad_a, grad_b) + (None,) * (6 + ctx.num_static)


_fp8_paired_direct_dxc_fwd.register_autograd(
    _paired_direct_dxc_backward, setup_context=_paired_direct_dxc_setup_context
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
    tile_m = min(_SWIGLU_QUANT_TILE_M, rows)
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
                dimension_semantics=("parallel",)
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


def swiglu_rs_w2_bwd_gather(
    grad_out,
    token_indices,
    start,
    gate_up,
    row_scale,
    h_q,
    h_scale,
    rhs_q,
    rhs_scale,
    group_sizes,
    grad_scale=None,
):
    """`swiglu_rs_w2_bwd` of the rows ``grad_out[token_indices[start + m]]``,
    with the row gather fused in (`linear_bwd_gather`, from Lineage's
    gmmv2/linear_bwd_split.py).

    ``grad_out`` is ``[N, D // 128, 128]`` BF16. Same outputs as
    `swiglu_rs_w2_bwd` on `_roe_gather_fwd`'s rows, but dY is quantized to e5m2
    with one power-of-two scale per 256-row tile (as Lineage's dgrad) instead
    of one scale per row (dX) and per column (dW).

    With ``grad_scale`` (``[N, 1, 1]`` FP32), ``grad_out`` is the e5m2 token
    rows ``[N, e5m2_dy_rows(D), 128]`` and token ``n`` is
    ``bf16(grad_out[n] * grad_scale[n])``, dequantized inside the dgrad kernel.
    """
    dy_row_scale = None
    if grad_scale is not None:
        # Each sorted row's token scale. Rows past the routed count are never
        # read; clipping keeps their (any) token in range.
        rows = start + jnp.arange(gate_up.shape[0], dtype=jnp.int32)
        tokens = jnp.take(token_indices, rows, mode="clip")
        dy_row_scale = jnp.take(grad_scale.reshape(-1), tokens, mode="clip")[:, None]
    d_gate_up, ds, dy_q, tile_exps = linear_bwd_gather.linear_bwd_dgrad_rs(
        grad_out,
        token_indices,
        start,
        _from_i8(rhs_q),
        rhs_scale,
        group_sizes,
        gate_up,
        row_scale.reshape(-1, 1),
        h_scale,
        dy_row_scale=dy_row_scale,
    )
    # h_scale is folded into dy_q, so the saved e4m3 h is used as is.
    grad_rhs = linear_bwd_gather.linear_bwd_wgrad(
        _from_i8(h_q),
        dy_q,
        tile_exps,
        group_sizes,
        act_scale=1.0,
        dgrad_tile_rows=linear_bwd_gather.DEFAULT_DGRAD_TILES.tile_rows,
        dw_dtype=jnp.bfloat16,
    )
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


@pallas.jax_op("tt_experts::fp8_swiglu_rs_gather_bwd")
def _fp8_swiglu_rs_gather_bwd(
    grad_out: jax.Array,
    token_indices: jax.Array,
    start_count: jax.Array,
    gate_up: jax.Array,
    row_scale: jax.Array,
    h_q: jax.Array,
    h_scale: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return swiglu_rs_w2_bwd_gather(
        grad_out,
        token_indices,
        start_count[0],
        gate_up,
        row_scale,
        h_q,
        h_scale,
        rhs_q,
        rhs_scale,
        group_sizes,
    )


@pallas.jax_op("tt_experts::fp8_swiglu_rs_gather_e5m2_bwd")
def _fp8_swiglu_rs_gather_e5m2_bwd(
    grad_rows: jax.Array,
    grad_scale: jax.Array,
    token_indices: jax.Array,
    start_count: jax.Array,
    gate_up: jax.Array,
    row_scale: jax.Array,
    h_q: jax.Array,
    h_scale: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return swiglu_rs_w2_bwd_gather(
        grad_rows,
        token_indices,
        start_count[0],
        gate_up,
        row_scale,
        h_q,
        h_scale,
        rhs_q,
        rhs_scale,
        group_sizes,
        grad_scale=grad_scale,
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


@pallas.jax_op("tt_experts::fp8_swiglu_rs_combine")
def _fp8_swiglu_rs_combine_fwd(
    gate_up: jax.Array,
    row_scale: jax.Array,
    rhs: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    token_indices: jax.Array,
    start_count: jax.Array,
    sorted_tokens: jax.Array,
    num_out_tokens: int,
    fused_quant: int,
    gather_block: int,
    fused_bwd_gather: int,
    dlhs_tm: int,
    dlhs_tk: int,
    dlhs_tn: int,
    drhs_tm: int,
    drhs_tk: int,
    drhs_tn: int,
    use_gmm_v2: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`_fp8_swiglu_rs_pre_fwd` + the RoE unsort-reduce, with W2 and the top-k
    sum in one kernel (Lineage's `linear_combine_fwd`).

    Returns ``(y [num_out_tokens, D // 128, 128], h_q, h_scale)``: each sorted
    row's W2 output goes straight to its token's row of ``y``, so the
    ``[M, D]`` expert output never round-trips HBM. Unlike
    `ragged_gather_reduce_tc` (FP32 top-k sum, one rounding), each add into
    ``y`` rounds to BF16 (read-modify-write per expert). ``token_indices``/``start_count``/
    ``sorted_tokens`` are the RoE window's sorted tokens, row start and count,
    and ascending tokens (`roe_unsort_reduce`'s metadata). ``fused_bwd_gather``
    selects the backward (see `_swiglu_rs_combine_backward`).
    """
    del rhs, gather_block, fused_bwd_gather, dlhs_tm, dlhs_tk, dlhs_tn, drhs_tm, drhs_tk, drhs_tn
    del use_gmm_v2
    return _swiglu_rs_combine(
        gate_up, row_scale, rhs_q, rhs_scale, group_sizes, token_indices,
        start_count, sorted_tokens, num_out_tokens, fused_quant,
    )


def _swiglu_rs_combine(
    gate_up, row_scale, rhs_q, rhs_scale, group_sizes, token_indices,
    start_count, sorted_tokens, num_out_tokens, fused_quant,
):
    """`_fp8_swiglu_rs_combine_fwd`'s computation (a plain JAX function)."""
    h_q, h_scale = swiglu_rs_quantize(
        gate_up, row_scale, bool(fused_quant), group_sizes=group_sizes
    )
    y = linear_combine_fwd(
        _from_i8(h_q), h_scale, _from_i8(rhs_q), rhs_scale, group_sizes,
        token_indices, start_count[0], sorted_tokens,
        num_out_tokens=num_out_tokens,
    )
    return y, h_q, h_scale


def _swiglu_rs_combine_setup_context(ctx, inputs, output):
    (gate_up, row_scale, _, rhs_q, rhs_scale, group_sizes, token_indices,
     start_count, _, _, fused_quant, gather_block, fused_bwd_gather,
     *tilings) = inputs
    _, h_q, h_scale = output
    ctx.mark_non_differentiable(h_q, h_scale)
    ctx.save_for_backward(
        gate_up, row_scale, h_q, h_scale, rhs_q, rhs_scale, group_sizes,
        token_indices, start_count,
    )
    ctx.gather_block = gather_block
    ctx.fused_bwd_gather = bool(fused_bwd_gather)
    ctx.num_static = 4 + len(tilings)
    ctx.bwd_static = (fused_quant, *tilings)


def _swiglu_rs_combine_backward(ctx, grad_out, *unused_residual_grads):
    del unused_residual_grads
    (gate_up, row_scale, h_q, h_scale, rhs_q, rhs_scale, group_sizes,
     token_indices, start_count) = ctx.saved_tensors
    if ctx.fused_bwd_gather:
        d_gate_up, d_row_scale, grad_rhs = _fp8_swiglu_rs_gather_bwd(
            grad_out.contiguous(), token_indices, start_count, gate_up,
            row_scale, h_q, h_scale, rhs_q, rhs_scale, group_sizes,
        )
        return (d_gate_up, d_row_scale, grad_rhs) + (None,) * (6 + ctx.num_static)
    # The unsort-reduce's transpose (`_RoEUnsortReduce.backward`): each sorted
    # row's output gradient is its token's.
    d_out = _roe_gather_fwd(
        grad_out.contiguous(), token_indices, start_count, gate_up.shape[0],
        ctx.gather_block, False,
    )
    d_gate_up, d_row_scale, grad_rhs = _fp8_swiglu_rs_bwd(
        d_out, gate_up, row_scale, h_q, h_scale, rhs_q, rhs_scale, group_sizes,
        *ctx.bwd_static,
    )
    # gate_up, row_scale, rhs, rhs_q, rhs_scale, group_sizes, token_indices,
    # start_count, sorted_tokens + num_out_tokens, fused_quant, gather_block,
    # fused_bwd_gather, tiling ints, use_gmm_v2.
    return (d_gate_up, d_row_scale, grad_rhs) + (None,) * (6 + ctx.num_static)


_fp8_swiglu_rs_combine_fwd.register_autograd(
    _swiglu_rs_combine_backward, setup_context=_swiglu_rs_combine_setup_context
)


@pallas.jax_op("tt_experts::fp8_swiglu_rs_combine_e5m2_grad")
def _fp8_swiglu_rs_combine_e5m2_grad_fwd(
    gate_up: jax.Array,
    row_scale: jax.Array,
    rhs: jax.Array,
    rhs_q: jax.Array,
    rhs_scale: jax.Array,
    group_sizes: jax.Array,
    token_indices: jax.Array,
    start_count: jax.Array,
    sorted_tokens: jax.Array,
    num_out_tokens: int,
    fused_quant: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """`_fp8_swiglu_rs_combine_fwd` with the fused backward gather, whose
    output gradient arrives as e5m2 token rows and FP32 scales.

    Returns ``(y, h_q, h_scale, grad_rows, grad_scale)``: ``grad_rows``
    ``[num_out_tokens, e5m2_dy_rows(D), 128]`` e5m2 and ``grad_scale``
    ``[num_out_tokens, 1, 1]`` are gradient carriers, zeros that nothing reads
    (XLA drops them). Their gradients are the e5m2 all-gather of y's gradient
    (`token_dispatcher._EpReduceScatter`), which the dgrad kernel dequantizes;
    y itself gets none.
    """
    del rhs
    y, h_q, h_scale = _swiglu_rs_combine(
        gate_up, row_scale, rhs_q, rhs_scale, group_sizes, token_indices,
        start_count, sorted_tokens, num_out_tokens, fused_quant,
    )
    grad_rows = jnp.zeros(
        (num_out_tokens, linear_bwd_gather.e5m2_dy_rows(rhs_q.shape[-1]), 128),
        BWD_DTYPE,
    )
    grad_scale = jnp.zeros((num_out_tokens, 1, 1), jnp.float32)
    return y, h_q, h_scale, grad_rows, grad_scale


def _swiglu_rs_combine_e5m2_grad_setup_context(ctx, inputs, output):
    (gate_up, row_scale, _, rhs_q, rhs_scale, group_sizes, token_indices,
     start_count, *_) = inputs
    _, h_q, h_scale, _, _ = output
    ctx.mark_non_differentiable(h_q, h_scale)
    ctx.save_for_backward(
        gate_up, row_scale, h_q, h_scale, rhs_q, rhs_scale, group_sizes,
        token_indices, start_count,
    )


def _swiglu_rs_combine_e5m2_grad_backward(
    ctx, grad_y, grad_h_q, grad_h_scale, grad_rows, grad_scale
):
    del grad_y, grad_h_q, grad_h_scale  # dY comes as grad_rows / grad_scale.
    (gate_up, row_scale, h_q, h_scale, rhs_q, rhs_scale, group_sizes,
     token_indices, start_count) = ctx.saved_tensors
    d_gate_up, d_row_scale, grad_rhs = _fp8_swiglu_rs_gather_e5m2_bwd(
        grad_rows.contiguous(), grad_scale.contiguous(), token_indices,
        start_count, gate_up, row_scale, h_q, h_scale, rhs_q, rhs_scale,
        group_sizes,
    )
    # gate_up, row_scale, rhs, rhs_q, rhs_scale, group_sizes, token_indices,
    # start_count, sorted_tokens, num_out_tokens, fused_quant.
    return (d_gate_up, d_row_scale, grad_rhs) + (None,) * 8


_fp8_swiglu_rs_combine_e5m2_grad_fwd.register_autograd(
    _swiglu_rs_combine_e5m2_grad_backward,
    setup_context=_swiglu_rs_combine_e5m2_grad_setup_context,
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
    use_gmm_v2: bool = False,
) -> torch.Tensor:
    """FP8 per-expert matmuls; see the module docstring for the numerics.

    Each tiling is ``(tile_m, tile_k, tile_n)`` in the kernel's own operand
    order, with zero K/N selecting the full dimension: forward ``(M, K, N)``,
    dInput ``(M, N, K)``, dWeight ``(M, K, N)``. When ``use_gmm_v2=True``,
    forward, dInput and dWeight run through Tokamax ``gmm_v2`` / ``tgmm_v2``.
    """
    out, *_ = _fp8_grouped_mm_fwd(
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
    lhs_rows: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """``(lhs @ rhs_a, lhs @ rhs_b)`` per expert as one FP8 GEMM over ``[a | b]``.

    Tilings are as in `fp8_segment_matmul_pallas_2d`, for N = 2 * rhs_a's N.
    With ``split=False`` returns the ``[M, 2N]`` concatenation instead. With
    ``fused_lhs_quant`` the forward GEMM quantizes lhs in-kernel (GMM v2).
    ``rhs_q``/``rhs_scale``, from `prequantize_weight_shard` on ``[a | b]``,
    replace quantizing ``[a | b]``; ``rhs_a``/``rhs_b`` then only carry the
    weight gradients. ``lhs_rows`` (pre-quantized weights only), lhs's packed
    e4m3 bytes and FP32 row scales from the token all-gather, replaces
    quantizing lhs; lhs then only carries dX.
    """
    if lhs_rows is not None:
        if rhs_q is None or fused_lhs_quant:
            raise ValueError(
                "ep_roe_fp8_direct feeds pre-quantized token rows to the W1/W3 "
                "GEMM, which needs scan-prequantized W1/W3 weights "
                "(fp8_gather_quantized_weights) and fp8_w13_fused_lhs_quant "
                "off."
            )
        out, *_ = _fp8_paired_direct_fwd(
            lhs,
            *lhs_rows,
            rhs_a,
            rhs_b,
            rhs_q,
            rhs_scale,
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


def _check_bwd_gather_shapes(size_f: int, size_d: int) -> None:
    """Raise if `swiglu_rs_w2_bwd_gather`'s kernels (default tiles) cannot take
    W2 ``[E, F, D]``; mirrors the checks in `linear_bwd_dgrad_rs` and
    `linear_bwd_wgrad`."""
    lanes = linear_bwd_gather.LANES
    dgrad = linear_bwd_gather.DEFAULT_DGRAD_TILES
    tile_k = min(dgrad.tile_k, size_d)
    tile_d0 = tile_k // lanes
    tile_n = min(dgrad.tile_n, size_f)
    tile_d = min(linear_bwd_gather.DEFAULT_WGRAD_TILES.tile_d, size_d)
    if (
        size_d % tile_k
        or tile_d0 % 2
        or (tile_d0 % 8 and tile_k != size_d)
        or size_f % tile_n
        or tile_n % lanes
        or size_d % tile_d
        or tile_d % lanes
        or size_f % linear_bwd_gather._ZERO_ROWS
    ):
        raise ValueError(
            f"fused_bwd_gather does not support W2 with F={size_f}, D={size_d}"
            f" (dgrad tile_n {tile_n}, tile_k {tile_k}; wgrad tile_d {tile_d})."
        )


def fp8_swiglu_combine_pallas_2d(
    gate_up: torch.Tensor,
    rhs: torch.Tensor,
    group_sizes: torch.Tensor,
    row_scale: torch.Tensor,
    rhs_q: torch.Tensor,
    rhs_scale: torch.Tensor,
    token_indices: torch.Tensor,
    start_count: torch.Tensor,
    sorted_tokens: torch.Tensor,
    *,
    num_out_tokens: int,
    gather_block_size: int,
    fused_quant: bool = True,
    dlhs_tiling: Tiling = (512, 0, 0),
    drhs_tiling: Tiling = (512, 0, 0),
    use_gmm_v2: bool = False,
    fused_bwd_gather: bool = False,
    fp8_grad_tokens: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`fp8_swiglu_segment_matmul_pallas_2d` (``row_scale`` and pre-quantized
    W2 only) followed by `roe_unsort_reduce`, as one fused W2 + top-k combine.

    Returns this rank's ``[num_out_tokens, D // 128, 128]`` partial sum. The
    backward gathers the output gradient's rows (``gather_block_size``) and
    runs the W2 / SwiGLU backward of `fp8_swiglu_segment_matmul_pallas_2d`;
    with ``fused_bwd_gather`` it runs `swiglu_rs_w2_bwd_gather` instead (the
    gather inside the W2 dgrad kernel, dY scaled per 256-row tile; the tilings
    are then unused).

    ``fp8_grad_tokens`` (needs ``fused_bwd_gather``) also returns the two
    gradient carriers of `_fp8_swiglu_rs_combine_e5m2_grad_fwd`: the backward
    then takes dY as their gradients, e5m2 rows and scales, and dequantizes
    them inside the dgrad kernel.
    """
    if fused_bwd_gather:
        # Fail here, not one step later in the backward.
        _check_bwd_gather_shapes(rhs_q.shape[1], rhs_q.shape[2])
    if fp8_grad_tokens:
        if not fused_bwd_gather:
            raise ValueError("fp8_grad_tokens needs fused_bwd_gather")
        y, _, _, grad_rows, grad_scale = _fp8_swiglu_rs_combine_e5m2_grad_fwd(
            gate_up,
            row_scale.float(),
            rhs,
            rhs_q,
            rhs_scale,
            _int32(group_sizes),
            token_indices,
            start_count,
            sorted_tokens,
            num_out_tokens,
            int(fused_quant),
        )
        return y, grad_rows, grad_scale
    y, *_ = _fp8_swiglu_rs_combine_fwd(
        gate_up,
        row_scale.float(),
        rhs,
        rhs_q,
        rhs_scale,
        _int32(group_sizes),
        token_indices,
        start_count,
        sorted_tokens,
        num_out_tokens,
        int(fused_quant),
        gather_block_size,
        int(fused_bwd_gather),
        *dlhs_tiling,
        *drhs_tiling,
        int(use_gmm_v2),
    )
    return y


def fp8_paired_direct_dxc_pallas_2d(
    dx_tokens: torch.Tensor,
    lhs_rows: tuple[torch.Tensor, torch.Tensor],
    rhs_a: torch.Tensor,
    rhs_b: torch.Tensor,
    rhs_q: torch.Tensor,
    rhs_scale: torch.Tensor,
    group_sizes: torch.Tensor,
    token_indices: torch.Tensor,
    start_count: torch.Tensor,
    sorted_tokens: torch.Tensor,
    *,
    fwd_tiling: Tiling = (512, 0, 0),
    dlhs_tiling: Tiling = (512, 0, 0),
    drhs_tiling: Tiling = (512, 0, 0),
    use_gmm_v2: bool = False,
) -> torch.Tensor:
    """`fp8_paired_segment_matmul_pallas_2d` (``lhs_rows``, pre-quantized
    ``[a | b]``, ``split=False``) whose dX goes to ``dx_tokens`` (the window's
    BF16 tokens ``[G, D // 128, 128]``) in token order, through one fused dX
    GEMM + top-k sum. Returns ``[M, 2N]``.
    """
    size_d = dx_tokens.shape[1] * dx_tokens.shape[2]
    if size_d % min(_DX_COMBINE_TILES.tile_n, size_d):
        # Fail here, not one step later in the backward's linear_combine_fwd.
        raise ValueError(
            f"the fused dX combine needs D divisible by its tile_n "
            f"{_DX_COMBINE_TILES.tile_n}; got D={size_d}."
        )
    rows, scale = lhs_rows
    out, *_ = _fp8_paired_direct_dxc_fwd(
        dx_tokens,
        rows,
        scale,
        rhs_a,
        rhs_b,
        rhs_q,
        rhs_scale,
        _int32(group_sizes),
        token_indices,
        start_count,
        sorted_tokens,
        *_static(fwd_tiling, dlhs_tiling, drhs_tiling, use_gmm_v2),
    )
    return out


__all__ = [
    "fp8_gmm_bwd",
    "fp8_gmm_bwd_quantized",
    "fp8_gmm_fwd",
    "fp8_gmm_fwd_quantized",
    "fp8_paired_direct_dxc_pallas_2d",
    "fp8_paired_segment_matmul_pallas_2d",
    "fp8_segment_matmul_pallas_2d",
    "fp8_swiglu_combine_pallas_2d",
    "fp8_swiglu_segment_matmul_pallas_2d",
    "has_fp8_mxu",
    "prequantize_weight_shard",
    "quantize_operands",
    "swiglu_rs_grad",
    "swiglu_rs_quantize",
    "swiglu_rs_w2_bwd_gather",
]
