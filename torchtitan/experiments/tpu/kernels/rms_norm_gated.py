"""Pallas TPU kernels for Qwen3.5's gated RMSNorm (``RMSNormGated``).

GatedDeltaNet normalizes every ``[T, H, 128]`` head output in FP32, scales it by
a learned weight, rounds to the input dtype and multiplies by ``silu(gate)``
(``qwen3_5.gdn.RMSNormGated``). XLA splits this into several elementwise and
reduction fusions with FP32 intermediates in HBM; under full rematerialization
they run twice forward and once backward per layer. These kernels process a
block of rows in VMEM per pass, so each pass reads its inputs and writes its
outputs once. Numerics follow ``RMSNormGated.forward``.
"""

import os

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import os

import jax.numpy as jnp
# pyformat: disable
# With torch_tpu, torch must be imported before spmd_types to avoid a circular
# import when torch autoloads torch_tpu -> torch.distributed.fsdp -> spmd_types.
import torch  # isort: skip
import spmd_types as spmd
# pyformat: enable
from torch.distributed.tensor import DTensor
import torch.nn.functional as F
from torch_tpu._internal import pallas

_BLOCK_ROWS = 2048
_BLOCK_DIM = 128
_MAX_DIM = 512
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float32)


def _silu_and_grad(g: jax.Array) -> tuple[jax.Array, jax.Array]:
  sig = jax.nn.sigmoid(g)
  return g * sig, sig * (1.0 + g * (1.0 - sig))


def _fwd_kernel(eps, x_ref, g_ref, w_ref, o_ref):
  x = x_ref[...].astype(jnp.float32)
  rstd = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
  normed = (w_ref[...] * (x * rstd)).astype(o_ref.dtype).astype(jnp.float32)
  silu, _ = _silu_and_grad(g_ref[...].astype(jnp.float32))
  o_ref[...] = (normed * silu).astype(o_ref.dtype)


def _bwd_kernel(eps, x_ref, g_ref, w_ref, dy_ref, dx_ref, dg_ref, dw_ref):
  x = x_ref[...].astype(jnp.float32)
  w = w_ref[...]
  rstd = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
  n = x * rstd
  scaled = (w * n).astype(x_ref.dtype).astype(jnp.float32)
  silu, dsilu = _silu_and_grad(g_ref[...].astype(jnp.float32))
  dy = dy_ref[...].astype(jnp.float32)
  dg_ref[...] = (dy * scaled * dsilu).astype(dg_ref.dtype)
  d_scaled = dy * silu

  @pl.when(pl.program_id(0) == 0)
  def _():
    dw_ref[...] = jnp.zeros_like(dw_ref)

  dw_ref[...] += jnp.sum(d_scaled * n, axis=0, keepdims=True)
  dn = d_scaled * w
  dx = rstd * (dn - n * jnp.mean(dn * n, axis=-1, keepdims=True))
  dx_ref[...] = dx.astype(dx_ref.dtype)


def _vmem_limit_bytes() -> int | None:
  """Scoped VMEM limit for both kernels: 90% of the core's VMEM."""
  try:
    return int(0.9 * pltpu.get_tpu_info().vmem_capacity_bytes)
  except (AttributeError, RuntimeError, ValueError):
    return None


def _block_rows(dim: int, *dtypes) -> int:
  """Row block size (``<= 2048``, power of 2) keeping tile buffers <= 1 MiB."""
  elem_bytes = max(jnp.dtype(dt).itemsize for dt in dtypes)
  # Keep each (block_rows, dim) buffer <= 1 MiB: the backward's 5
  # double-buffered arrays (x, gate, dy, dx, dg) take <= 10 MiB, plus ~8 fp32
  # (block_rows, dim) temporaries (<= 8 MiB at 2048 x 128). The kernels request
  # `_vmem_limit_bytes()`, so this does not rely on the default scoped VMEM.
  block = _BLOCK_ROWS
  while block > 128 and block * dim * elem_bytes > 1024 * 1024:
    block //= 2
  return block


def _row_spec(block_rows: int, dim: int) -> pl.BlockSpec:
  return pl.BlockSpec((block_rows, dim), lambda i: (i, 0))


def rms_norm_gated_fwd_jax(
    x: jax.Array, gate: jax.Array, w: jax.Array, eps: float
) -> jax.Array:
  rows, dim = x.shape
  block_rows = _block_rows(dim, x.dtype, gate.dtype)
  if rows <= 0 or rows % block_rows != 0:
    raise ValueError(
        f"rows ({rows}) must be a positive multiple of block_rows"
        f" ({block_rows})"
    )
  row_spec = _row_spec(block_rows, dim)
  return pl.pallas_call(
      lambda *refs: _fwd_kernel(eps, *refs),
      grid=(rows // block_rows,),
      in_specs=[
          row_spec,
          row_spec,
          pl.BlockSpec((1, dim), lambda i: (0, 0)),
      ],
      out_specs=row_spec,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
          vmem_limit_bytes=_vmem_limit_bytes(),
      ),
      name="rms_norm_gated_fwd",
  )(x, gate, w)


def rms_norm_gated_bwd_jax(
    x: jax.Array, gate: jax.Array, w: jax.Array, dy: jax.Array, eps: float
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Returns ``(dx, dg, dw_1D)`` accumulated in FP32 across row blocks."""
  rows, dim = x.shape
  block_rows = _block_rows(dim, x.dtype, gate.dtype, dy.dtype)
  if rows <= 0 or rows % block_rows != 0:
    raise ValueError(
        f"rows ({rows}) must be a positive multiple of block_rows"
        f" ({block_rows})"
    )
  row_spec = _row_spec(block_rows, dim)
  return pl.pallas_call(
      lambda *refs: _bwd_kernel(eps, *refs),
      grid=(rows // block_rows,),
      in_specs=[
          row_spec,
          row_spec,
          pl.BlockSpec((1, dim), lambda i: (0, 0)),
          row_spec,
      ],
      out_specs=[
          row_spec,
          row_spec,
          pl.BlockSpec((1, dim), lambda i: (0, 0)),
      ],
      out_shape=[
          jax.ShapeDtypeStruct(x.shape, x.dtype),
          jax.ShapeDtypeStruct(gate.shape, gate.dtype),
          jax.ShapeDtypeStruct((1, dim), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary",),
          vmem_limit_bytes=_vmem_limit_bytes(),
      ),
      name="rms_norm_gated_bwd",
  )(x, gate, w, dy)


@pallas.jax_op("tt_qwen35::rms_norm_gated_fwd")
def _fwd_op(
    x: jax.Array, gate: jax.Array, w: jax.Array, eps: float
) -> jax.Array:
  return rms_norm_gated_fwd_jax(x, gate, w, eps)


@pallas.jax_op("tt_qwen35::rms_norm_gated_bwd")
def _bwd_op(
    x: jax.Array, gate: jax.Array, w: jax.Array, dy: jax.Array, eps: float
) -> tuple[jax.Array, jax.Array, jax.Array]:
  return rms_norm_gated_bwd_jax(x, gate, w, dy, eps)


def _setup_context(ctx, inputs, output):
  del output
  ctx.set_materialize_grads(False)
  x, gate, w, eps = inputs
  ctx.save_for_backward(x, gate, w)
  ctx.eps = eps


def _backward(ctx, dy):
  need_dx, need_dg, need_dw, _ = ctx.needs_input_grad
  if dy is None or not (need_dx or need_dg or need_dw):
    return None, None, None, None
  x, gate, w = ctx.saved_tensors
  dx, dg, dw = _bwd_op(x, gate, w, dy.contiguous(), ctx.eps)
  return (
      dx if need_dx else None,
      dg if need_dg else None,
      dw.reshape(w.shape) if need_dw else None,
      None,
  )


_fwd_op.register_autograd(_backward, setup_context=_setup_context)


@torch._dynamo.assume_constant_result
def _is_spmd_type_checking() -> bool:
  return spmd.is_type_checking()


def _native_rms_norm_gated(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
  dtype = x.dtype
  xf = x.float()
  xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
  out = (weight.float() * xf).to(dtype)
  return (out * F.silu(gate.float())).to(dtype)


class _RmsNormGatedSpmdFn(torch.autograd.Function):
  """``rms_norm_gated`` wrapper registered with ``spmd.register_decomposition``."""

  @staticmethod
  def forward(
      ctx,
      x: torch.Tensor,
      gate: torch.Tensor,
      weight: torch.Tensor,
      eps: float,
  ) -> torch.Tensor:
    ctx.set_materialize_grads(False)
    dim = x.shape[-1]
    ctx.orig_shape = x.shape
    ctx.weight_shape = weight.shape
    ctx.weight_dtype = weight.dtype
    ctx.eps = float(eps)
    with spmd.no_typecheck():
      x_2d = x.reshape(-1, dim).contiguous()
      gate_2d = gate.reshape(-1, dim).contiguous()
      w_2d = weight.to(torch.float32).reshape(1, dim).contiguous()
      out = _fwd_op(x_2d, gate_2d, w_2d, ctx.eps).reshape(x.shape)
    ctx.save_for_backward(x_2d, gate_2d, w_2d)
    return out

  @staticmethod
  def backward(ctx, dy):
    need_dx, need_dg, need_dw, _ = ctx.needs_input_grad
    if dy is None or not (need_dx or need_dg or need_dw):
      return None, None, None, None
    x_2d, gate_2d, w_2d = ctx.saved_tensors
    dim = ctx.orig_shape[-1]
    with spmd.no_typecheck():
      dx_2d, dg_2d, dw_2d = _bwd_op(
          x_2d, gate_2d, w_2d, dy.reshape(-1, dim).contiguous(), ctx.eps
      )
      dx = dx_2d.reshape(ctx.orig_shape) if need_dx else None
      dg = dg_2d.reshape(ctx.orig_shape) if need_dg else None
      dw = (
          dw_2d.reshape(ctx.weight_shape).to(ctx.weight_dtype)
          if need_dw
          else None
      )
    return dx, dg, dw, None


spmd.register_decomposition(_RmsNormGatedSpmdFn, _native_rms_norm_gated)


def _has_sharded_norm_dim(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor
) -> bool:
  for t in (x, gate):
    ps = spmd.get_partition_spec(t)
    if ps is not None and len(ps) > 0 and ps[-1] is not None:
      return True
  w_ps = spmd.get_partition_spec(weight)
  return w_ps is not None and len(w_ps) > 0 and w_ps[0] is not None


def supports(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor) -> bool:
  """Whether ``(x, gate, weight)`` satisfy the Pallas kernel limits."""
  if (
      isinstance(x, DTensor)
      or isinstance(gate, DTensor)
      or isinstance(weight, DTensor)
  ):
    return False
  if _is_spmd_type_checking() and _has_sharded_norm_dim(x, gate, weight):
    return False
  if (
      x.device.type != "tpu"
      or gate.device != x.device
      or weight.device != x.device
  ):
    return False
  if (
      x.dtype not in _SUPPORTED_DTYPES
      or gate.dtype not in _SUPPORTED_DTYPES
      or weight.dtype not in _SUPPORTED_DTYPES
  ):
    return False
  if x.ndim < 2 or gate.shape != x.shape:
    return False
  dim = x.shape[-1]
  if dim <= 0 or dim > _MAX_DIM or dim % _BLOCK_DIM != 0:
    return False
  if weight.shape != (dim,):
    return False
  rows = x.numel() // dim
  return rows > 0 and rows % _BLOCK_ROWS == 0


def _tile_th(t_dim: int, h_dim: int, dim: int, *dtypes) -> tuple[int, int]:
  """Picks ``(tile_t, tile_h)`` multiples of 8 keeping each tile <= 1 MiB."""
  elem_bytes = max(jnp.dtype(dt).itemsize for dt in dtypes)
  tile_h = 64
  while tile_h > 8 and (h_dim % tile_h != 0 or tile_h > h_dim):
    tile_h //= 2
  tile_t = 16
  while tile_t > 8 and (
      t_dim % tile_t != 0
      or tile_t > t_dim
      or tile_t * tile_h * dim * elem_bytes > 1024 * 1024
  ):
    tile_t //= 2
  return tile_t, tile_h


def _fwd_2d_io_kernel(eps, tile_t, tile_h, dim, x_ref, g_ref, w_ref, o_ref):
  w = w_ref[...].reshape(1, 1, dim)
  for tb in range(0, tile_t, 8):
    for hb in range(0, tile_h, 8):
      x_htd = jnp.transpose(
          x_ref[pl.ds(tb, 8), pl.ds(hb, 8), :], (1, 0, 2)
      ).astype(jnp.float32)
      g_htd = jnp.stack(
          [
              g_ref[pl.ds(tb, 8), pl.ds((hb + k) * dim, dim)]
              for k in range(8)
          ],
          axis=0,
      ).astype(jnp.float32)
      rstd = jax.lax.rsqrt(
          jnp.mean(x_htd * x_htd, axis=-1, keepdims=True) + eps
      )
      normed = (w * (x_htd * rstd)).astype(o_ref.dtype).astype(jnp.float32)
      silu, _ = _silu_and_grad(g_htd)
      out_htd = (normed * silu).astype(o_ref.dtype)
      for k in range(8):
        o_ref[pl.ds(tb, 8), pl.ds((hb + k) * dim, dim)] = out_htd[k]


def _bwd_2d_io_kernel(
    eps,
    tile_t,
    tile_h,
    dim,
    grid_t,
    grid_h,
    x_ref,
    g_ref,
    w_ref,
    dy_ref,
    dx_ref,
    dg_ref,
    dw_ref,
    dw_scratch_ref,
):
  w = w_ref[...].reshape(1, 1, dim)
  it = pl.program_id(0)
  ih = pl.program_id(1)

  dw_acc = jnp.zeros((1, dim), jnp.float32)
  for tb in range(0, tile_t, 8):
    for hb in range(0, tile_h, 8):
      x_htd = jnp.transpose(
          x_ref[pl.ds(tb, 8), pl.ds(hb, 8), :], (1, 0, 2)
      ).astype(jnp.float32)
      g_htd = jnp.stack(
          [
              g_ref[pl.ds(tb, 8), pl.ds((hb + k) * dim, dim)]
              for k in range(8)
          ],
          axis=0,
      ).astype(jnp.float32)
      dy_htd = jnp.stack(
          [
              dy_ref[pl.ds(tb, 8), pl.ds((hb + k) * dim, dim)]
              for k in range(8)
          ],
          axis=0,
      ).astype(jnp.float32)
      rstd = jax.lax.rsqrt(
          jnp.mean(x_htd * x_htd, axis=-1, keepdims=True) + eps
      )
      n = x_htd * rstd
      scaled = (w * n).astype(x_ref.dtype).astype(jnp.float32)
      silu, dsilu = _silu_and_grad(g_htd)
      dg_htd = (dy_htd * scaled * dsilu).astype(dg_ref.dtype)
      for k in range(8):
        dg_ref[pl.ds(tb, 8), pl.ds((hb + k) * dim, dim)] = dg_htd[k]
      d_scaled = dy_htd * silu
      dw_acc = dw_acc + jnp.sum(d_scaled * n, axis=(0, 1)).reshape(1, dim)
      dn = d_scaled * w
      dx_htd = (
          rstd * (dn - n * jnp.mean(dn * n, axis=-1, keepdims=True))
      ).astype(dx_ref.dtype)
      dx_ref[pl.ds(tb, 8), pl.ds(hb, 8), :] = jnp.transpose(dx_htd, (1, 0, 2))

  is_first = (it == 0) & (ih == 0)
  is_last = (it == grid_t - 1) & (ih == grid_h - 1)
  dw_acc_8 = jnp.broadcast_to(dw_acc, (8, dim))

  @pl.when(is_first)
  def _init_dw():
    dw_scratch_ref[...] = dw_acc_8

  @pl.when(~is_first)
  def _accum_dw():
    dw_scratch_ref[...] = dw_scratch_ref[...] + dw_acc_8

  @pl.when(is_last)
  def _store_dw():
    dw_ref[...] = dw_scratch_ref[0:1, :]


def rms_norm_gated_2d_io_fwd_jax(
    x: jax.Array,
    gate_2d: jax.Array,
    w: jax.Array,
    eps: float,
    interpret: bool = False,
) -> jax.Array:
  """Gated RMSNorm from ``x [T, H, D]`` and ``gate_2d [T, H*D]`` -> ``[T, H*D]``."""
  t_dim, h_dim, dim = x.shape
  tile_t, tile_h = _tile_th(t_dim, h_dim, dim, x.dtype, gate_2d.dtype)
  return pl.pallas_call(
      lambda *refs: _fwd_2d_io_kernel(eps, tile_t, tile_h, dim, *refs),
      grid=(t_dim // tile_t, h_dim // tile_h),
      in_specs=[
          pl.BlockSpec((tile_t, tile_h, dim), lambda it, ih: (it, ih, 0)),
          pl.BlockSpec((tile_t, tile_h * dim), lambda it, ih: (it, ih)),
          pl.BlockSpec((1, dim), lambda it, ih: (0, 0)),
      ],
      out_specs=pl.BlockSpec((tile_t, tile_h * dim), lambda it, ih: (it, ih)),
      out_shape=jax.ShapeDtypeStruct(gate_2d.shape, x.dtype),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel"),
          vmem_limit_bytes=_vmem_limit_bytes(),
      ),
      interpret=interpret,
      name="rms_norm_gated_2d_io_fwd",
  )(x, gate_2d, w)


def rms_norm_gated_2d_io_bwd_jax(
    x: jax.Array,
    gate_2d: jax.Array,
    w: jax.Array,
    dy_2d: jax.Array,
    eps: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Backward for ``rms_norm_gated_2d_io_fwd_jax`` returning ``(dx_3d, dg_2d, dw)``."""
  t_dim, h_dim, dim = x.shape
  tile_t, tile_h = _tile_th(
      t_dim, h_dim, dim, x.dtype, gate_2d.dtype, dy_2d.dtype
  )
  grid_t, grid_h = t_dim // tile_t, h_dim // tile_h
  return pl.pallas_call(
      lambda *refs: _bwd_2d_io_kernel(
          eps, tile_t, tile_h, dim, grid_t, grid_h, *refs
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          grid=(grid_t, grid_h),
          in_specs=[
              pl.BlockSpec((tile_t, tile_h, dim), lambda it, ih: (it, ih, 0)),
              pl.BlockSpec((tile_t, tile_h * dim), lambda it, ih: (it, ih)),
              pl.BlockSpec((1, dim), lambda it, ih: (0, 0)),
              pl.BlockSpec((tile_t, tile_h * dim), lambda it, ih: (it, ih)),
          ],
          out_specs=[
              pl.BlockSpec((tile_t, tile_h, dim), lambda it, ih: (it, ih, 0)),
              pl.BlockSpec((tile_t, tile_h * dim), lambda it, ih: (it, ih)),
              pl.BlockSpec((1, dim), lambda it, ih: (0, 0)),
          ],
          scratch_shapes=[pltpu.VMEM((8, dim), jnp.float32)],
      ),
      out_shape=[
          jax.ShapeDtypeStruct(x.shape, x.dtype),
          jax.ShapeDtypeStruct(gate_2d.shape, gate_2d.dtype),
          jax.ShapeDtypeStruct((1, dim), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary", "arbitrary"),
          vmem_limit_bytes=_vmem_limit_bytes(),
      ),
      interpret=interpret,
      name="rms_norm_gated_2d_io_bwd",
  )(x, gate_2d, w, dy_2d)


@pallas.jax_op("tt_qwen35::rms_norm_gated_2d_io_fwd")
def _fwd_2d_io_op(
    x: jax.Array, gate_2d: jax.Array, w: jax.Array, eps: float
) -> jax.Array:
  return rms_norm_gated_2d_io_fwd_jax(x, gate_2d, w, eps)


@pallas.jax_op("tt_qwen35::rms_norm_gated_2d_io_bwd")
def _bwd_2d_io_op(
    x: jax.Array,
    gate_2d: jax.Array,
    w: jax.Array,
    dy_2d: jax.Array,
    eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  return rms_norm_gated_2d_io_bwd_jax(x, gate_2d, w, dy_2d, eps)


def _setup_context_2d_io(ctx, inputs, output):
  del output
  ctx.set_materialize_grads(False)
  x, gate_2d, w, eps = inputs
  ctx.save_for_backward(x, gate_2d, w)
  ctx.eps = eps


def _backward_2d_io(ctx, dy_2d):
  need_dx, need_dg, need_dw, _ = ctx.needs_input_grad
  if dy_2d is None or not (need_dx or need_dg or need_dw):
    return None, None, None, None
  x, gate_2d, w = ctx.saved_tensors
  dx, dg, dw = _bwd_2d_io_op(x, gate_2d, w, dy_2d.contiguous(), ctx.eps)
  return (
      dx if need_dx else None,
      dg if need_dg else None,
      dw.reshape(w.shape) if need_dw else None,
      None,
  )


_fwd_2d_io_op.register_autograd(
    _backward_2d_io, setup_context=_setup_context_2d_io
)


def _native_rms_norm_gated_2d_io(
    x: torch.Tensor, gate_2d: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
  return _native_rms_norm_gated(
      x, gate_2d.view(x.shape), weight, eps
  ).reshape(gate_2d.shape)


class _RmsNormGated2dIoSpmdFn(torch.autograd.Function):
  """SPMD wrapper for ``rms_norm_gated_2d_io`` avoiding 2D<->3D HBM copies."""

  @staticmethod
  def forward(
      ctx,
      x: torch.Tensor,
      gate_2d: torch.Tensor,
      weight: torch.Tensor,
      eps: float,
  ) -> torch.Tensor:
    ctx.set_materialize_grads(False)
    ctx.weight_shape = weight.shape
    ctx.weight_dtype = weight.dtype
    ctx.eps = float(eps)
    dim = x.shape[-1]
    with spmd.no_typecheck():
      x_c = x.contiguous()
      g_c = gate_2d.contiguous()
      w_2d = weight.to(torch.float32).reshape(1, dim).contiguous()
      out_2d = _fwd_2d_io_op(x_c, g_c, w_2d, ctx.eps)
    ctx.save_for_backward(x_c, g_c, w_2d)
    return out_2d

  @staticmethod
  def backward(ctx, dy_2d):
    need_dx, need_dg, need_dw, _ = ctx.needs_input_grad
    if dy_2d is None or not (need_dx or need_dg or need_dw):
      return None, None, None, None
    x_c, g_c, w_2d = ctx.saved_tensors
    with spmd.no_typecheck():
      dx, dg, dw_2d = _bwd_2d_io_op(
          x_c, g_c, w_2d, dy_2d.contiguous(), ctx.eps
      )
      dw = (
          dw_2d.reshape(ctx.weight_shape).to(ctx.weight_dtype)
          if need_dw
          else None
      )
    return (
        dx if need_dx else None,
        dg if need_dg else None,
        dw,
        None,
    )


spmd.register_decomposition(
    _RmsNormGated2dIoSpmdFn, _native_rms_norm_gated_2d_io
)


def supports_2d_io(
    x: torch.Tensor, gate_2d: torch.Tensor, weight: torch.Tensor
) -> bool:
  """Whether ``(x [T, H, D], gate_2d [T, H*D], weight [D])`` fit 2D-IO Pallas."""
  if (
      isinstance(x, DTensor)
      or isinstance(gate_2d, DTensor)
      or isinstance(weight, DTensor)
  ):
    return False
  if _is_spmd_type_checking():
    x_ps = spmd.get_partition_spec(x)
    if x_ps is not None and len(x_ps) >= 2 and (
        x_ps[-1] is not None or x_ps[-2] is not None
    ):
      return False
    g_ps = spmd.get_partition_spec(gate_2d)
    if g_ps is not None and len(g_ps) >= 1 and g_ps[-1] is not None:
      return False
    w_ps = spmd.get_partition_spec(weight)
    if w_ps is not None and len(w_ps) >= 1 and w_ps[0] is not None:
      return False
  if (
      x.device.type != "tpu"
      or gate_2d.device != x.device
      or weight.device != x.device
  ):
    return False
  if (
      x.dtype not in _SUPPORTED_DTYPES
      or gate_2d.dtype not in _SUPPORTED_DTYPES
      or weight.dtype not in _SUPPORTED_DTYPES
  ):
    return False
  if x.ndim != 3 or gate_2d.ndim != 2:
    return False
  t_dim, h_dim, dim = x.shape
  if gate_2d.shape != (t_dim, h_dim * dim) or weight.shape != (dim,):
    return False
  if dim != _BLOCK_DIM or h_dim < 8 or h_dim % 8 != 0 or t_dim < 8 or t_dim % 8 != 0:
    return False
  return True


def rms_norm_gated_2d_io(
    x: torch.Tensor, gate_2d: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
  """Zero-copy ``RMSNormGated`` for ``x [T, H, D]`` and ``gate_2d [T, H*D]`` -> ``[T, H*D]``."""
  if not supports_2d_io(x, gate_2d, weight):
    raise ValueError(
        "Unsupported inputs for Pallas rms_norm_gated_2d_io:"
        f" x={tuple(x.shape)} ({x.dtype}, {x.device}),"
        f" gate_2d={tuple(gate_2d.shape)} ({gate_2d.dtype}, {gate_2d.device}),"
        f" weight={tuple(weight.shape)} ({weight.dtype}, {weight.device})"
    )
  if eps < 0:
    raise ValueError(f"eps must be non-negative, got {eps}")
  if _is_spmd_type_checking():
    return _RmsNormGated2dIoSpmdFn.apply(x, gate_2d, weight, float(eps))
  dim = x.shape[-1]
  w = weight.to(torch.float32).reshape(1, dim).contiguous()
  return _fwd_2d_io_op(x.contiguous(), gate_2d.contiguous(), w, float(eps))


def rms_norm_gated(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
  """``RMSNormGated`` over the last dim of ``x``; ``gate`` has ``x``'s shape."""
  if not supports(x, gate, weight):
    raise ValueError(
        "Unsupported inputs for Pallas rms_norm_gated:"
        f" x={tuple(x.shape)} ({x.dtype}, {x.device}),"
        f" gate={tuple(gate.shape)} ({gate.dtype}, {gate.device}),"
        f" weight={tuple(weight.shape)} ({weight.dtype}, {weight.device})"
    )
  if eps < 0:
    raise ValueError(f"eps must be non-negative, got {eps}")
  if _is_spmd_type_checking():
    return _RmsNormGatedSpmdFn.apply(x, gate, weight, float(eps))
  dim = x.shape[-1]
  w = weight.to(torch.float32).reshape(1, dim).contiguous()
  out = _fwd_op(
      x.reshape(-1, dim).contiguous(),
      gate.reshape(-1, dim).contiguous(),
      w,
      float(eps),
  )
  return out.reshape(x.shape)
