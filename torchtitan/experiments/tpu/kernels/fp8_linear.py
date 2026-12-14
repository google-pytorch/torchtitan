"""TPU-native FP8 linear layer.

torchao's `Float8Linear` targets CUDA `_scaled_mm`: it quantizes every
operand once per contraction axis in separate reduce and convert passes, and
forces the operand layouts cuBLAS needs. On TPU those layouts become real
transposes, and the extra passes cost more than FP8 saves on Qwen3's attention
projections. Here the GEMMs are plain XLA `dot_general`s inside a `jax_op`,
and every row-wise quantization is one Pallas pass (read BF16, write FP8 plus
an FP32 row scale) instead of XLA's separate absmax and convert passes.

Numerics (absmax, FP32 scales applied to FP32 accumulators), following
MaxText's `fp8_full`:

* forward ``y = x @ w.T``: x in e4m3, one scale per row (over K); w in e4m3,
  one scale per output channel (over K).
* dInput ``dx = dy @ w``: w's channel scale is folded into dy, which is
  quantized to e5m2 per row (over N); the forward's e4m3 w is reused.
* dWeight ``dw = dy.T @ x``: BF16 by default. Contracting over tokens needs
  dy scaled per column, i.e. a second full pass over dy plus a transpose,
  which costs more than the FP8 GEMM saves at these shapes. With
  ``fp8_grad_weight`` it is FP8 as in MaxText: x's row scale is folded into
  dy, which is quantized to e5m2 per column; the forward's e4m3 x is reused.
"""

import dataclasses
from typing import Sequence

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import spmd_types as spmd
import torch
from torch.distributed.tensor import DTensor
from torch_tpu._internal import pallas
from torchtitan.distributed.spmd_types import _per_axis_types
from torchtitan.experiments.tpu.kernels import fp8_scale
from torchtitan.experiments.tpu.kernels import pallas_vmem
from torchtitan.models.common.linear import Linear
from torchtitan.protocols.sharding import ShardingConfig

FWD_DTYPE = jnp.float8_e4m3fn
BWD_DTYPE = jnp.float8_e5m2
_ROW_TILE = 256
# Cap per-tile elements so double-buffered BF16 in + FP8 out + FP32 compute
# stays ~20 MiB in scoped VMEM (e.g. cols=8192 -> tile_m=256, cols=32768 ->
# tile_m=64 instead of 80 MiB VMEM OOM on Qwen3.8 attention.wq backward).
_MAX_TILE_ELEMS = 256 * 8192


def _quant_vmem_limit_bytes() -> int:
    return int(0.75 * pallas_vmem.vmem_limit_bytes())


def _row_tile_m(rows: int, cols: int) -> int:
    tile_m = min(_ROW_TILE, rows)
    while tile_m > 8 and tile_m * cols > _MAX_TILE_ELEMS:
        tile_m //= 2
    return tile_m


def _quantize(
    x: jax.Array, qdtype: jnp.dtype, axis: int
) -> tuple[jax.Array, jax.Array]:
    """Absmax-quantizes `x`, one FP32 scale per slice along reduced `axis`."""
    amax = jnp.max(jnp.abs(x), axis=axis, keepdims=True).astype(jnp.float32)
    scale = fp8_scale.scale_from_amax(amax, qdtype)
    return (x.astype(jnp.float32) / scale).astype(qdtype), scale


def _row_quant_kernel(x_ref, mult_ref, q_ref, scale_ref):
    v = x_ref[...].astype(jnp.float32) * mult_ref[...]
    amax = jnp.max(jnp.abs(v), axis=1, keepdims=True)
    scale = fp8_scale.scale_from_amax(amax, q_ref.dtype)
    q_ref[...] = (v * (1.0 / scale)).astype(q_ref.dtype)
    scale_ref[...] = scale


def row_quantize(
    x: jax.Array,
    qdtype: jnp.dtype,
    col_mult: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """``x * col_mult`` as ``(qdtype [M, K], FP32 row scale [M, 1])``, one pass."""
    rows, cols = x.shape
    if col_mult is None:
        col_mult = jnp.ones((1, cols), jnp.float32)
    tile_m = _row_tile_m(rows, cols)
    return pl.pallas_call(
        _row_quant_kernel,
        grid=(pl.cdiv(rows, tile_m),),
        in_specs=[
            pl.BlockSpec((tile_m, cols), lambda i: (i, 0)),
            pl.BlockSpec((1, cols), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tile_m, cols), lambda i: (i, 0)),
            pl.BlockSpec((tile_m, 1), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, cols), qdtype),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_quant_vmem_limit_bytes(),
        ),
        interpret=interpret,
        name="fp8_row_quantize",
    )(x, col_mult.astype(jnp.float32).reshape(1, cols))


def _bwd_dy_pass1_kernel(
    dy_ref,
    x_scale_ref,
    w_scale_ref,
    dx_q_ref,
    dx_scale_ref,
    col_amax_ref,
    amax_scratch_ref,
    *,
    num_tiles: int,
):
    """One-pass VMEM read of ``dy`` -> row-quant ``dy * w_scale`` + VMEM col_amax of ``dy * x_scale``."""
    tile_m = dy_ref.shape[0]
    pid = pl.program_id(0)
    dy_f32 = dy_ref[...].astype(jnp.float32)
    # 1. Row-wise e5m2 quantization of dy * w_scale for dx = dy @ w.
    v_dx = dy_f32 * w_scale_ref[0:1, :]
    row_amax = jnp.max(jnp.abs(v_dx), axis=1, keepdims=True)
    row_scale = fp8_scale.scale_from_amax(row_amax, dx_q_ref.dtype)
    dx_q_ref[...] = (v_dx * (1.0 / row_scale)).astype(dx_q_ref.dtype)
    dx_scale_ref[...] = row_scale
    # 2. Accumulate sublane-aligned (8, cols) absmax of dy * x_scale in VMEM scratch.
    v_dw_abs = jnp.abs(dy_f32 * x_scale_ref[...])
    acc = v_dw_abs[0:8, :]
    for k in range(1, tile_m // 8):
        acc = jnp.maximum(acc, v_dw_abs[k * 8 : (k + 1) * 8, :])

    @pl.when(pid == 0)
    def _init():
        amax_scratch_ref[...] = acc

    @pl.when(pid > 0)
    def _upd():
        amax_scratch_ref[...] = jnp.maximum(amax_scratch_ref[...], acc)

    @pl.when(pid == num_tiles - 1)
    def _store():
        col_amax_ref[...] = amax_scratch_ref[...]


def _bwd_dy_col_quant_kernel(dy_ref, x_scale_ref, inv_col_scale_ref, dw_q_ref):
    """Streaming VMEM col-quant of ``dy * x_scale`` using precomputed ``1 / col_scale``."""
    v_dw = dy_ref[...].astype(jnp.float32) * x_scale_ref[...]
    dw_q_ref[...] = (v_dw * inv_col_scale_ref[0:1, :]).astype(dw_q_ref.dtype)


def bwd_dy_quantize(
    dy: jax.Array,
    x_scale: jax.Array,
    w_scale: jax.Array,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fused 2-pass Pallas quantization of ``dy`` for both ``dx`` and ``dw``.

    Reads ``dy [M, N]`` twice instead of three times and keeps all scale math
    in VMEM (reciprocal multiply instead of XLA elementwise division):
      - Pass 1: row-quantizes ``dy * w_scale`` to ``(dx_dy_q, dx_dy_scale)``
        and accumulates ``col_amax [8, N]`` of ``dy * x_scale`` in pinned VMEM.
      - Pass 2: col-quantizes ``dy * x_scale`` to ``dw_dy_q`` using ``1 / col_scale``.
    """
    dy_2d = _flat(dy)
    rows, cols = dy_2d.shape
    x_s_2d = _flat(x_scale).astype(jnp.float32)
    w_s_2d = w_scale.astype(jnp.float32).reshape(1, cols)
    # Fall back to exact row_quantize + XLA col_quant when rows isn't a multiple
    # of tile_m (so partial boundary tiles never pollute col_amax).
    tile_m = _row_tile_m(rows, cols)
    if rows % tile_m != 0 or tile_m < 8 or tile_m % 8 != 0:
        dx_dy_q, dx_dy_scale = row_quantize(
            dy_2d, BWD_DTYPE, col_mult=w_s_2d, interpret=interpret
        )
        dw_dy_q, dw_dy_scale = _quantize(
            dy_2d.astype(jnp.float32) * x_s_2d, BWD_DTYPE, 0
        )
        return dx_dy_q, dx_dy_scale, dw_dy_q, dw_dy_scale

    num_tiles = rows // tile_m
    w_s_8 = jnp.repeat(w_s_2d, 8, axis=0)
    dx_dy_q, dx_dy_scale, col_amax_8 = pl.pallas_call(
        lambda *refs: _bwd_dy_pass1_kernel(*refs, num_tiles=num_tiles),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(num_tiles,),
            in_specs=[
                pl.BlockSpec((tile_m, cols), lambda i: (i, 0)),
                pl.BlockSpec((tile_m, 1), lambda i: (i, 0)),
                pl.BlockSpec((8, cols), lambda i: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((tile_m, cols), lambda i: (i, 0)),
                pl.BlockSpec((tile_m, 1), lambda i: (i, 0)),
                pl.BlockSpec((8, cols), lambda i: (0, 0)),
            ],
            scratch_shapes=[pltpu.VMEM((8, cols), jnp.float32)],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((rows, cols), BWD_DTYPE),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
            jax.ShapeDtypeStruct((8, cols), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_quant_vmem_limit_bytes(),
        ),
        interpret=interpret,
        name="fp8_bwd_dy_row_quant_col_amax",
    )(dy_2d, x_s_2d, w_s_8)

    col_amax = jnp.max(col_amax_8, axis=0, keepdims=True)
    dw_dy_scale = fp8_scale.scale_from_amax(col_amax, BWD_DTYPE)
    inv_col_scale_8 = jnp.repeat(
        (1.0 / dw_dy_scale).astype(jnp.float32), 8, axis=0
    )

    dw_dy_q = pl.pallas_call(
        _bwd_dy_col_quant_kernel,
        grid=(num_tiles,),
        in_specs=[
            pl.BlockSpec((tile_m, cols), lambda i: (i, 0)),
            pl.BlockSpec((tile_m, 1), lambda i: (i, 0)),
            pl.BlockSpec((8, cols), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tile_m, cols), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, cols), BWD_DTYPE),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_quant_vmem_limit_bytes(),
        ),
        interpret=interpret,
        name="fp8_bwd_dy_col_quant",
    )(dy_2d, x_s_2d, inv_col_scale_8)
    return dx_dy_q, dx_dy_scale, dw_dy_q, dw_dy_scale


def _dot(lhs, rhs, contract_lhs: int, contract_rhs: int) -> jax.Array:
    return jax.lax.dot_general(
        lhs,
        rhs,
        (((contract_lhs,), (contract_rhs,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


def fp8_linear_fwd_pre(
    x: jax.Array, w_q: jax.Array, w_scale: jax.Array, interpret: bool = False
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Forward on pre-quantized ``(w_q: e4m3 [N, K], w_scale: fp32 [N, 1])``."""
    lead, k = x.shape[:-1], x.shape[-1]
    x_q, x_scale = row_quantize(
        x.reshape(-1, k), FWD_DTYPE, interpret=interpret
    )
    x_q, x_scale = x_q.reshape(*lead, k), x_scale.reshape(*lead, 1)
    y = _dot(x_q, w_q, x.ndim - 1, 1) * x_scale * w_scale.reshape(-1)
    return y.astype(x.dtype), x_q, x_scale


def fp8_linear_fwd(
    x: jax.Array, w: jax.Array, interpret: bool = False
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Returns ``(y [...,N], x_q [...,K], x_scale [...,1], w_q [N,K], w_scale [N,1])``.

    The GEMM keeps x's leading dims so XLA can lay y out for its consumer (a
    flat [M, N] result forced a relayout before the attention head reshape).
    """
    w_q, w_scale = _quantize(w, FWD_DTYPE, axis=1)  # small; XLA is fine
    y, x_q, x_scale = fp8_linear_fwd_pre(x, w_q, w_scale, interpret=interpret)
    return y, x_q, x_scale, w_q, w_scale


def _flat(a: jax.Array) -> jax.Array:
    return a.reshape(-1, a.shape[-1])


def fp8_linear_dx(
    dy: jax.Array, w_q: jax.Array, w_scale: jax.Array, interpret: bool = False
) -> jax.Array:
    """``dy @ w`` with w's channel scale folded into the e5m2 dy."""
    dy_q, dy_scale = row_quantize(
        _flat(dy),
        BWD_DTYPE,
        col_mult=w_scale.reshape(1, -1),
        interpret=interpret,
    )
    dx = (_dot(dy_q, w_q, 1, 0) * dy_scale).astype(dy.dtype)
    return dx.reshape(*dy.shape[:-1], w_q.shape[1])


def fp8_linear_bwd(
    dy: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """``(dx, dw)``, both FP8 (MaxText `fp8_full`), using 2-pass Pallas `dy` quant."""
    dx_dy_q, dx_dy_scale, dw_dy_q, dw_dy_scale = bwd_dy_quantize(
        dy, x_scale, w_scale, interpret=interpret
    )
    dx = (_dot(dx_dy_q, w_q, 1, 0) * dx_dy_scale).astype(dy.dtype)
    dx = dx.reshape(*dy.shape[:-1], w_q.shape[1])
    dw = _dot(dw_dy_q, _flat(x_q), 0, 0) * dw_dy_scale.reshape(-1, 1)
    return dx, dw.astype(dy.dtype)


def fp8_linear_bwd_hp_dw(
    dy: jax.Array,
    x: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """``(dx, dw)`` with FP8 dx and BF16 dw."""
    dx = fp8_linear_dx(dy, w_q, w_scale, interpret=interpret)
    dw = _dot(_flat(dy), _flat(x), 0, 0).astype(dy.dtype)
    return dx, dw


# FP8 residuals cross the torch boundary bitcast to int8 (for x_q/w_q in non-pre
# ops); pre-quantized scan weights stay e4m3 directly to avoid s8->f8 copies.
def _to_i8(x: jax.Array) -> jax.Array:
    return jax.lax.bitcast_convert_type(x, jnp.int8)


def _from_i8(x: jax.Array) -> jax.Array:
    if x.dtype == FWD_DTYPE:
        return x
    return jax.lax.bitcast_convert_type(x, FWD_DTYPE)


@pallas.jax_op("tt_fp8::linear_weight_quant")
def _fp8_linear_weight_quant_op(
    w_shard: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Quantizes one rank's ``[N_shard, K]`` weight shard to ``(e4m3 [N_shard, K], fp32 [N_shard])``."""
    w_q, w_scale = _quantize(w_shard, FWD_DTYPE, axis=1)
    return w_q, w_scale.reshape(-1)


@pallas.jax_op("tt_fp8::linear_weight_row_amax")
def _fp8_linear_weight_row_amax_op(w_shard: jax.Array) -> jax.Array:
    """Returns ``[1, N]`` FP32 local row absmax of ``[N, K_shard]``."""
    return jnp.max(jnp.abs(w_shard), axis=1).astype(jnp.float32).reshape(1, -1)


@pallas.jax_op("tt_fp8::linear_weight_quant_from_amax")
def _fp8_linear_weight_quant_from_amax_op(
    w_shard: jax.Array, amax: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Quantizes ``[N, K_shard]`` using global ``amax [1, N]``."""
    scale = fp8_scale.scale_from_amax(amax.reshape(-1, 1), FWD_DTYPE)
    w_q = (w_shard.astype(jnp.float32) / scale).astype(FWD_DTYPE)
    return w_q, scale


@pallas.jax_op("tt_fp8::linear")
def _fp8_linear_op(
    x: jax.Array, w: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    y, x_q, x_scale, w_q, w_scale = fp8_linear_fwd(x, w)
    return y, _to_i8(x_q), x_scale, _to_i8(w_q), w_scale


@pallas.jax_op("tt_fp8::linear_bwd")
def _fp8_linear_bwd_op(
    dy: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    return fp8_linear_bwd(dy, _from_i8(x_q), x_scale, _from_i8(w_q), w_scale)


@pallas.jax_op("tt_fp8::linear_pre")
def _fp8_linear_pre_op(
    x: jax.Array, w: jax.Array, w_q: jax.Array, w_scale: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pre-quantized FP8 linear fwd (``w`` is ignored so XLA DCE drops BF16 AG)."""
    del w
    y, x_q, x_scale = fp8_linear_fwd_pre(x, w_q, w_scale)
    return y, x_q, x_scale


@pallas.jax_op("tt_fp8::linear_pre_bwd")
def _fp8_linear_pre_bwd_op(
    dy: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    return fp8_linear_bwd(dy, _from_i8(x_q), x_scale, w_q, w_scale)


@pallas.jax_op("tt_fp8::linear_hp_dw")
def _fp8_linear_hp_dw_op(
    x: jax.Array, w: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    y, _, _, w_q, w_scale = fp8_linear_fwd(x, w)
    return y, _to_i8(w_q), w_scale


@pallas.jax_op("tt_fp8::linear_hp_dw_bwd")
def _fp8_linear_hp_dw_bwd_op(
    dy: jax.Array, x: jax.Array, w_q: jax.Array, w_scale: jax.Array
) -> tuple[jax.Array, jax.Array]:
    return fp8_linear_bwd_hp_dw(dy, x, _from_i8(w_q), w_scale)


@pallas.jax_op("tt_fp8::linear_hp_dw_pre")
def _fp8_linear_hp_dw_pre_op(
    x: jax.Array, w: jax.Array, w_q: jax.Array, w_scale: jax.Array
) -> jax.Array:
    """Pre-quantized FP8 fwd + BF16 dWeight (``w`` ignored so XLA DCE drops BF16 AG)."""
    del w
    return fp8_linear_fwd_pre(x, w_q, w_scale)[0]


@pallas.jax_op("tt_fp8::linear_hp_dw_pre_bwd")
def _fp8_linear_hp_dw_pre_bwd_op(
    dy: jax.Array, x: jax.Array, w_q: jax.Array, w_scale: jax.Array
) -> tuple[jax.Array, jax.Array]:
    return fp8_linear_bwd_hp_dw(dy, x, w_q, w_scale)


def _setup_context(ctx, inputs, output):
    del inputs
    _, x_q, x_scale, w_q, w_scale = output
    ctx.mark_non_differentiable(x_q, x_scale, w_q, w_scale)
    ctx.save_for_backward(x_q, x_scale, w_q, w_scale)


def _backward(ctx, grad_out, *unused_residual_grads):
    del unused_residual_grads
    return tuple(_fp8_linear_bwd_op(grad_out.contiguous(), *ctx.saved_tensors))


def _pre_setup_context(ctx, inputs, output):
    _, _, w_q, w_scale = inputs
    _, x_q, x_scale = output
    ctx.mark_non_differentiable(x_q, x_scale)
    ctx.save_for_backward(x_q, x_scale, w_q, w_scale)


def _pre_backward(ctx, grad_out, *unused_residual_grads):
    del unused_residual_grads
    dx, dw = _fp8_linear_pre_bwd_op(grad_out.contiguous(), *ctx.saved_tensors)
    return dx, dw, None, None


def _hp_dw_setup_context(ctx, inputs, output):
    _, w_q, w_scale = output
    ctx.mark_non_differentiable(w_q, w_scale)
    ctx.save_for_backward(inputs[0], w_q, w_scale)


def _hp_dw_backward(ctx, grad_out, *unused_residual_grads):
    del unused_residual_grads
    return tuple(
        _fp8_linear_hp_dw_bwd_op(grad_out.contiguous(), *ctx.saved_tensors)
    )


def _hp_dw_pre_setup_context(ctx, inputs, output):
    del output
    x, _, w_q, w_scale = inputs
    ctx.save_for_backward(x, w_q, w_scale)


def _hp_dw_pre_backward(ctx, grad_out):
    dx, dw = _fp8_linear_hp_dw_pre_bwd_op(
        grad_out.contiguous(), *ctx.saved_tensors
    )
    return dx, dw, None, None


_fp8_linear_op.register_autograd(_backward, setup_context=_setup_context)
_fp8_linear_pre_op.register_autograd(
    _pre_backward, setup_context=_pre_setup_context
)
_fp8_linear_hp_dw_op.register_autograd(
    _hp_dw_backward, setup_context=_hp_dw_setup_context
)
_fp8_linear_hp_dw_pre_op.register_autograd(
    _hp_dw_pre_backward, setup_context=_hp_dw_pre_setup_context
)


@pallas.jax_op("tt_fp8::linear_fwd_only")
def _fp8_linear_fwd_only_op(x: jax.Array, w: jax.Array) -> jax.Array:
    return fp8_linear_fwd(x, w)[0]


def _fwd_only_setup_context(ctx, inputs, output):
    del output
    ctx.save_for_backward(*inputs)


def _fwd_only_backward(ctx, grad_out):
    # Plain BF16 GEMMs: XLA consumes dy in whatever layout it arrives in, while
    # quantizing dy needs a row-major copy plus an extra pass.
    x, w = ctx.saved_tensors
    dx = grad_out @ w
    dw = grad_out.reshape(-1, grad_out.shape[-1]).t() @ x.reshape(
        -1, x.shape[-1]
    )
    return dx, dw


_fp8_linear_fwd_only_op.register_autograd(
    _fwd_only_backward, setup_context=_fwd_only_setup_context
)


def linear_weight_row_amax(shard: torch.Tensor) -> torch.Tensor:
    """Returns ``[1, N]`` FP32 local row absmax of ``[N, K_shard]``."""
    return _fp8_linear_weight_row_amax_op(shard.detach())


def quantize_linear_weight_shard_from_amax(
    shard: torch.Tensor, amax: torch.Tensor, all_gather
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes ``[N, K_shard]`` using global ``amax [1, N]`` and gathers FP8."""
    w_q_shard, w_scale = _fp8_linear_weight_quant_from_amax_op(
        shard.detach(), amax
    )
    return all_gather(w_q_shard), w_scale


def prequantize_linear_weight_shard(
    shard: torch.Tensor, all_gather, reduce_amax=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes one rank's weight shard and gathers FP8.

    - ``gather_dim == 0`` (``[N_shard, K]``): each rank owns full ``K`` for its
      rows, so no cross-rank amax all-reduce is needed; both ``w_q`` and
      ``w_scale`` are gathered along dim 0.
    - ``gather_dim == 1`` (``[N, K_shard]``): ``K`` is sharded, so per-row
      absmax is reduced via ``reduce_amax`` across the FSDP group and ``w_q``
      is gathered along dim 1.
    """
    spec = getattr(all_gather, "keywords", {}).get("spec")
    if spec is not None and spec.gather_dim == 1:
        local_amax = linear_weight_row_amax(shard)
        if reduce_amax is None:
            raise ValueError(
                "prequantize_linear_weight_shard(gather_dim=1) requires reduce_amax"
            )
        amax = reduce_amax(local_amax)
        return quantize_linear_weight_shard_from_amax(shard, amax, all_gather)
    w_q_shard, w_scale_shard = _fp8_linear_weight_quant_op(shard.detach())
    w_q = all_gather(w_q_shard)
    w_scale = all_gather(w_scale_shard).reshape(-1, 1)
    return w_q, w_scale


def fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    fp8_grad_weight: bool = False,
    fp8_grad_input: bool = True,
    *,
    w_q: torch.Tensor | None = None,
    w_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x @ weight.T`` in FP8 (no bias); see the module docstring."""
    if not fp8_grad_input:
        return _fp8_linear_fwd_only_op(x, weight)
    if w_q is not None and w_scale is not None:
        if fp8_grad_weight:
            return _fp8_linear_pre_op(x, weight, w_q, w_scale)[0]
        return _fp8_linear_hp_dw_pre_op(x, weight, w_q, w_scale)
    op = _fp8_linear_op if fp8_grad_weight else _fp8_linear_hp_dw_op
    return op(x, weight)[0]


class TpuFp8Linear(Linear):
    """Bias-free `Linear` whose matmuls run in FP8 through `fp8_linear`."""

    @dataclasses.dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        fp8_grad_weight: bool = False
        """FP8 dWeight as in MaxText; BF16 when False (see module docstring)."""
        fp8_grad_input: bool = True
        """FP8 dInput; when False the whole backward is BF16."""
        fp8_gather_quantized_weights: bool = False
        """Pre-quantize FSDP weight shards to e4m3 before scan all-gather."""

    def __init__(self, config: Config):
        if config.bias:
            raise ValueError("TpuFp8Linear does not support bias.")
        super().__init__(config)
        self.fp8_grad_weight = config.fp8_grad_weight
        self.fp8_grad_input = config.fp8_grad_input
        self.fp8_gather_quantized_weights = config.fp8_gather_quantized_weights
        if self.fp8_gather_quantized_weights and self.fp8_grad_input:
            self.register_buffer(
                "fp8_w_q",
                torch.empty(0, dtype=torch.float8_e4m3fn),
                persistent=False,
            )
            self.register_buffer(
                "fp8_w_scale",
                torch.empty(0, dtype=torch.float32),
                persistent=False,
            )

    def _with_prequantized_placements(
        self, config: ShardingConfig
    ) -> ShardingConfig:
        """``config`` plus replicated placements for the pre-quantized buffers.

        ``Module._distribute_states`` requires a placement for every buffer.
        The placeholder buffers stay empty and replicated; ``LayerStack.run``
        swaps each scanned layer's gathered FP8 weight and scale in.
        """
        state_shardings = dict(config.state_shardings)
        ref = state_shardings.get("weight")
        if ref is None:
            ref = next(iter(state_shardings.values()), None)
        if ref is not None:
            placement = spmd.SpmdType(
                {axis.value: spmd.R for axis in _per_axis_types(ref)}
            )
            for key in self.scan_prequantize_groups():
                for suffix in ("_q", "_scale"):
                    state_shardings.setdefault(f"{key}{suffix}", placement)
        return dataclasses.replace(config, state_shardings=state_shardings)

    def _distribute_states(self, parallel_dims) -> None:
        if (
            self.fp8_gather_quantized_weights
            and self.fp8_grad_input
            and self._sharding_config is not None
        ):
            self._sharding_config = self._with_prequantized_placements(
                self._sharding_config
            )
        super()._distribute_states(parallel_dims)

    scan_prequantize_supports_trailing_dim = True

    @staticmethod
    def scan_prequantize_needs_amax_for_dim(gather_dim: int) -> bool:
        return gather_dim == 1

    def scan_prequantize_groups(self) -> dict[str, tuple[str, ...]]:
        """Opt in to `LayerStack` pre-quantized FP8 scan gathers."""
        if not (self.fp8_gather_quantized_weights and self.fp8_grad_input):
            return {}
        return {"fp8_w": ("weight",)}

    @staticmethod
    def scan_prequantize_local_amax(shard: torch.Tensor) -> torch.Tensor:
        return linear_weight_row_amax(shard)

    @staticmethod
    def scan_prequantize_from_amax(
        shard: torch.Tensor, amax: torch.Tensor, all_gather
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return quantize_linear_weight_shard_from_amax(shard, amax, all_gather)

    @staticmethod
    def scan_prequantize(
        shard: torch.Tensor, all_gather, reduce_amax=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return prequantize_linear_weight_shard(
            shard, all_gather, reduce_amax=reduce_amax
        )

    def _prequantized(
        self,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        q = getattr(self, "fp8_w_q", None)
        if q is None or q.numel() == 0:
            return None, None
        return q, getattr(self, "fp8_w_scale")

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # pylint: disable=redefined-builtin
        weight = self.weight
        # As in `TpuGroupedExperts`: FSDP has already gathered the weight.
        if isinstance(weight, DTensor):
            weight = weight.to_local()
        w_q, w_scale = self._prequantized()
        return fp8_linear(
            input,
            weight,
            self.fp8_grad_weight,
            self.fp8_grad_input,
            w_q=w_q,
            w_scale=w_scale,
        )


def convert_linears(
    model_config,
    filter_fqns: Sequence[str] = (),
    fp8_grad_weight: bool = False,
    fp8_grad_input: bool = True,
    fp8_gather_quantized_weights: bool = False,
):
    """Swaps every bias-free `Linear.Config` not matching `filter_fqns`."""
    for fqn, linear_config, parent, attr in model_config.traverse(
        Linear.Config
    ):
        if type(linear_config) is not Linear.Config:  # pylint: disable=unidiomatic-typecheck
            continue
        if linear_config.bias or any(f in fqn for f in filter_fqns):
            continue
        new_config = TpuFp8Linear.Config(
            in_features=linear_config.in_features,
            out_features=linear_config.out_features,
            bias=False,
            param_init=linear_config.param_init,
            sharding_config=linear_config.sharding_config,
            fp8_grad_weight=fp8_grad_weight,
            fp8_grad_input=fp8_grad_input,
            fp8_gather_quantized_weights=fp8_gather_quantized_weights,
        )
        if parent is None:
            model_config = new_config
        elif isinstance(parent, list):
            parent[attr] = new_config
        else:
            setattr(parent, attr, new_config)
    return model_config


__all__ = [
    "TpuFp8Linear",
    "bwd_dy_quantize",
    "convert_linears",
    "fp8_linear",
    "fp8_linear_bwd",
    "fp8_linear_bwd_hp_dw",
    "fp8_linear_fwd",
    "fp8_linear_fwd_pre",
    "prequantize_linear_weight_shard",
    "row_quantize",
]
