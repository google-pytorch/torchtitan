"""Fused Pallas TPU RoPE kernels for DeepSeek-V3.2.

Provides:
  - ``fused_partial_cossin_rope``: 2D streaming Pallas TC kernel for partial
    rotate-half ``CosSinRoPE`` (``rope_dim=64`` on ``head_dim=128``, passthrough
    on ``[64:128]``), eliminating ``torch.split`` / FP32 slice-negate-cat /
    ``torch.cat`` copies in ``DeepSeekV32Indexer``.
    Bit-exact to ``CosSinRoPE`` in both forward and backward (linear in ``q``;
    backward saves only ``cos``/``sin`` and calls the same kernel with ``-sin``).
"""

from __future__ import annotations

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import spmd_types as spmd
import torch
from torch_tpu._internal import pallas


def _make_rotate_half_perm_128(dtype: jnp.dtype) -> jax.Array:
  """Constant 128x128 permutation matrix mapping ``[x1, x2, nope] -> [-x2, x1, 0]``."""
  rows = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
  cols = lax.broadcasted_iota(jnp.int32, (128, 128), 1)
  neg_x2 = ((rows >= 32) & (rows < 64) & (cols == rows - 32)).astype(dtype) * (
      -1.0
  )
  pos_x1 = ((rows < 32) & (cols == rows + 32)).astype(dtype)
  return (neg_x2 + pos_x1).astype(dtype)


def partial_cossin_rope_jax(
    q: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    *,
    inverse: bool = False,
    interpret: bool = False,
) -> jax.Array:
  """Applies partial rotate-half CosSinRoPE on the first 64 of 128 dims.

  Args:
    q: Query tensor of shape ``[T, H, 128]`` (bf16/f32), with ``T % 128 == 0``
      and ``H % 16 == 0``.
    cos: Cosine table of shape ``[T, 64]`` (duplicated halves ``[c, c]``).
    sin: Sine table of shape ``[T, 64]`` (duplicated halves ``[s, s]``).
    inverse: If True, applies the exact transpose (negates ``sin``).
    interpret: If True, runs the Pallas kernel body in JAX interpret mode.

  Returns:
    Rotated tensor of shape ``[T, H, 128]`` matching ``q.dtype``.
  """
  if q.ndim != 3:
    raise ValueError(f"Expected 3D q [T, H, 128], got shape {q.shape}.")
  t, h, d = q.shape
  if d != 128:
    raise ValueError(f"partial_cossin_rope_jax requires D == 128, got {d}.")
  if cos.shape != (t, 64) or sin.shape != (t, 64):
    raise ValueError(
        f"Expected cos/sin shape ({t}, 64), got {cos.shape} and {sin.shape}."
    )
  if t % 128 != 0 or h % 16 != 0:
    raise ValueError(
        "partial_cossin_rope_jax requires T % 128 == 0 and H % 16 == 0, "
        f"got T={t}, H={h}."
    )

  bt = next(b for b in (512, 256, 128) if t % b == 0)
  bh = 16
  cos_f32 = cos.astype(jnp.float32)
  sin_f32 = (-sin if inverse else sin).astype(jnp.float32)
  cos128 = jnp.concatenate([cos_f32, jnp.ones((t, 64), jnp.float32)], axis=-1)
  sin128 = jnp.concatenate([sin_f32, jnp.zeros((t, 64), jnp.float32)], axis=-1)
  q2d = q.reshape(t, h * d)

  def _kern(q_ref, c_ref, s_ref, o_ref):
    perm = _make_rotate_half_perm_128(q_ref.dtype)
    c = c_ref[...]
    s = s_ref[...]
    prec = lax.Precision.HIGHEST if q_ref.dtype == jnp.float32 else None
    for hi in range(bh):
      sl = slice(hi * 128, (hi + 1) * 128)
      x = q_ref[:, sl]
      rot = jnp.dot(
          x, perm, precision=prec, preferred_element_type=jnp.float32
      )
      o_ref[:, sl] = (x.astype(jnp.float32) * c + rot * s).astype(o_ref.dtype)

  out2d = pl.pallas_call(
      _kern,
      grid=(t // bt, h // bh),
      in_specs=[
          pl.BlockSpec((bt, bh * 128), lambda ti, hi: (ti, hi)),
          pl.BlockSpec((bt, 128), lambda ti, hi: (ti, 0)),
          pl.BlockSpec((bt, 128), lambda ti, hi: (ti, 0)),
      ],
      out_specs=pl.BlockSpec((bt, bh * 128), lambda ti, hi: (ti, hi)),
      out_shape=jax.ShapeDtypeStruct(q2d.shape, q2d.dtype),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel")
      ),
      interpret=interpret,
      name="partial_cossin_rope_bwd" if inverse else "partial_cossin_rope_fwd",
  )(q2d, cos128, sin128)
  return out2d.reshape(t, h, d)


def _jax_partial_cossin_rope_fwd(
    q: jax.Array, cos: jax.Array, sin: jax.Array
) -> jax.Array:
  return partial_cossin_rope_jax(q, cos, sin, inverse=False)


def _jax_partial_cossin_rope_bwd(
    grad_out: jax.Array, cos: jax.Array, sin: jax.Array
) -> jax.Array:
  return partial_cossin_rope_jax(grad_out, cos, sin, inverse=True)


partial_cossin_rope_fwd_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op("pallas::partial_cossin_rope_fwd", _jax_partial_cossin_rope_fwd)
)
partial_cossin_rope_bwd_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op("pallas::partial_cossin_rope_bwd", _jax_partial_cossin_rope_bwd)
)


def _partial_cossin_setup_context(ctx, inputs, output, **kwargs):
  del output, kwargs
  _, cos, sin = inputs
  ctx.save_for_backward(cos, sin)


def _partial_cossin_backward(ctx, grad_out):
  cos, sin = ctx.saved_tensors
  with spmd.no_typecheck():
    dq = partial_cossin_rope_bwd_op(grad_out.contiguous(), cos, sin)
  return dq, None, None


partial_cossin_rope_fwd_op.register_autograd(
    _partial_cossin_backward, setup_context=_partial_cossin_setup_context
)


def fused_partial_cossin_rope(
    q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
  """Fused Pallas TPU partial CosSinRoPE on ``q [T, H, 128]`` (first 64 dims)."""
  with spmd.no_typecheck():
    return partial_cossin_rope_fwd_op(
        q.contiguous(),
        cos.detach().float().contiguous(),
        sin.detach().float().contiguous(),
    )
