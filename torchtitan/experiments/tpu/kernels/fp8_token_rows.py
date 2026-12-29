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

"""Per-row FP8 token quantization, with the FP8 bytes carried as BF16.

The Ring-of-Experts token all-gather (``ep_roe_fp8_tokens``) sends each token
as FP8 plus one FP32 scale. The bytes travel as a BF16 view because XLA
offloads BF16 all-gathers to the SparseCore, but runs a uint8 one
synchronously on the TensorCore and rejects it when pinned to a SparseCore
(``sparse_core_collective_offload.cc``). ``pack_halves`` / ``unpack_halves``
are the torch (CPU) twins of the JAX ops, with the same bytes.
``token_rows_quantize`` writes plain FP8 rows in one Pallas pass instead, for
the float8 all-gather of ``ep_roe_fp8_plain_tokens``.
"""

import functools
import math

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
import torch
from torch_tpu._internal import pallas


_JAX_FP8 = {0: jnp.float8_e4m3fn, 1: jnp.float8_e5m2}
FP8_CODE = {torch.float8_e4m3fn: 0, torch.float8_e5m2: 1}


@pallas.jax_op("tt_ep::quantize_rows_packed")
def quantize_rows_packed(x: jax.Array, code: int) -> tuple[jax.Array, jax.Array]:
  """Absmax FP8 per row, with the FP8 bytes returned as a BF16 view.

  Same numerics as ``quantize_rows``. The two halves of dim 1 share one BF16
  element: low byte from the first half, high byte from the second. Every
  bitcast keeps its width, so packing is elementwise and fuses into the
  quantize. Pairing neighbours along the last dim (a torch
  ``.view(torch.bfloat16)``, or a ``[..., D/2, 2]`` bitcast) changes width
  along the lanes and costs TensorCore relayout copies.

  TPU flushes BF16 denormals to zero, which wipes both bytes; a +-0 high byte
  next to a positive low byte makes one. So the high byte's low 7 bits are
  flipped: exponent 0 then needs a NaN high byte, which a finite quantized
  value never is. The last bad case (+-0 high byte, negative low byte gives
  exponent 255) moves to the unused NaN codes. The exponent stays in
  [1, 254], so every packed value is a normal BF16.
  """
  qd = _JAX_FP8[code]
  fmax = float(jnp.finfo(qd).max)
  xf = x.astype(jnp.float32)
  amax = jnp.max(jnp.abs(xf), axis=tuple(range(1, x.ndim)), keepdims=True)
  scale = jnp.maximum(amax / fmax, jnp.finfo(jnp.float32).tiny)
  q = (xf / scale).astype(qd)
  u8 = jax.lax.bitcast_convert_type(q, jnp.uint8)
  lo, hi = jnp.split(u8.astype(jnp.uint16), 2, axis=1)
  flipped = hi ^ 0x7F
  hi = jnp.where(
      ((flipped & 0x7F) == 0x7F) & (lo >= 0x80), flipped & 0x80, flipped
  )
  return jax.lax.bitcast_convert_type(lo | (hi << 8), jnp.bfloat16), scale


# Tokens per grid step: the f32 temporaries of a [tm, 7168] block stay well
# inside scoped VMEM.
_TOKEN_TILE = 64


def _token_rows_kernel(x_ref, q_ref, scale_ref, *, qd):
  # ``quantize_rows``'s math, on [tm, D] rows.
  x = x_ref[...].astype(jnp.float32)
  amax = jnp.max(jnp.abs(x), axis=1, keepdims=True)
  # XLA turns ``amax / fmax`` into this product; Mosaic would divide.
  inv_fmax = np.float32(1.0) / np.float32(jnp.finfo(qd).max)
  scale = jnp.maximum(amax * inv_fmax, jnp.finfo(jnp.float32).tiny)
  scale_ref[...] = scale.reshape(scale_ref.shape)
  v = (x / scale).reshape((x.shape[0],) + _x_rest(q_ref, x.shape[1]))
  if v.shape != q_ref.shape:
    # Zero rows appended in f32 (8-row tiles; 56 rows are aligned), so the FP8
    # store is one aligned write.
    pad = (v.shape[0], q_ref.shape[1] - v.shape[1]) + v.shape[2:]
    v = jnp.concatenate([v, jnp.zeros(pad, v.dtype)], axis=1)
  q_ref[...] = v.astype(qd)


def _x_rest(q_ref, d: int) -> tuple[int, ...]:
  """x's per-token shape in the kernel: ``q_ref``'s, without dim 1 padding."""
  if q_ref.ndim == 2:
    return (d,)
  return (d // q_ref.shape[2], q_ref.shape[2])


def token_rows_quantize(
    x: jax.Array, qd: jnp.dtype, *, pad_to: int = 1, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
  """Absmax FP8 per row of ``x [N, ...]`` in one Pallas pass: ``(q, scale)``.

  ``q`` is plain ``qd`` rows, with dim 1 of a 3-D ``x`` zero-padded to a
  multiple of ``pad_to``; ``scale`` is FP32 ``[N, 1, ...]``. Same bytes as
  ``quantize_rows`` compiled by XLA (+ the pad). The kernel reads the rows
  2-D, the layout the token producer writes, so XLA adds no relayout.
  """
  n, rest = x.shape[0], x.shape[1:]
  q_rows = rest[0]
  if len(rest) == 2:
    q_rows += -rest[0] % pad_to
  q_rest = (q_rows,) + rest[1:]
  tm = min(_TOKEN_TILE, n)
  zeros = (0,) * len(rest)
  return pl.pallas_call(
      functools.partial(_token_rows_kernel, qd=qd),
      grid=(pl.cdiv(n, tm),),
      in_specs=[pl.BlockSpec((tm, math.prod(rest)), lambda i: (i, 0))],
      out_specs=[
          pl.BlockSpec((tm,) + q_rest, lambda i: (i,) + zeros),
          pl.BlockSpec((tm,) + (1,) * len(rest), lambda i: (i,) + zeros),
      ],
      out_shape=[
          jax.ShapeDtypeStruct((n,) + q_rest, qd),
          jax.ShapeDtypeStruct((n,) + (1,) * len(rest), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
      interpret=interpret,
      name="token_rows_quantize",
  )(x.reshape(n, -1))


@pallas.jax_op("tt_ep::quantize_rows_kernel")
def quantize_rows_kernel(
    x: jax.Array, code: int, pad_to: int
) -> tuple[jax.Array, jax.Array]:
  """``token_rows_quantize`` on TPU tensors (see there)."""
  return token_rows_quantize(x, _JAX_FP8[code], pad_to=pad_to)


@pallas.jax_op("tt_ep::dequantize_rows_packed")
def dequantize_rows_packed(
    packed: jax.Array, scale: jax.Array, code: int
) -> jax.Array:
  """Inverse of ``quantize_rows_packed``: BF16 rows ``q * scale``."""
  u16 = jax.lax.bitcast_convert_type(packed, jnp.uint16)
  hi = u16 >> 8
  hi = jnp.where((hi & 0x7F) == 0, hi & 0x80, hi ^ 0x7F)
  halves = [(u16 & 0xFF).astype(jnp.uint8), hi.astype(jnp.uint8)]
  q = jax.lax.bitcast_convert_type(
      jnp.concatenate(halves, axis=1), _JAX_FP8[code]
  )
  return (q.astype(jnp.float32) * scale).astype(jnp.bfloat16)


def quantize_rows(
    x: torch.Tensor, fp8_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
  """Absmax FP8 per row (dim 0): ``(q, scale)`` with ``x ~= q * scale``.

  The same numerics as the FP8 expert matmul's operand quantization
  (``fp8_expert_segment_matmul._quantize``, MaxText's ``fp8_full``): FP32
  scale ``amax / finfo(fp8_dtype).max``, floored at the smallest normal FP32
  so an all-zero row does not divide by zero.
  """
  fmax = torch.finfo(fp8_dtype).max
  amax = x.abs().amax(dim=tuple(range(1, x.dim())), keepdim=True).float()
  scale = torch.clamp(amax / fmax, min=torch.finfo(torch.float32).tiny)
  return (x.float() / scale).to(fp8_dtype), scale


def pack_halves(q: torch.Tensor) -> torch.Tensor:
  """CPU twin of ``quantize_rows_packed``'s packing (same bytes)."""
  lo, hi = q.view(torch.uint8).chunk(2, dim=1)
  flipped = hi ^ 0x7F
  hi = torch.where(
      ((flipped & 0x7F) == 0x7F) & (lo >= 0x80), flipped & 0x80, flipped
  )
  return torch.stack([lo, hi], dim=-1).view(torch.bfloat16).squeeze(-1)


def unpack_halves(packed: torch.Tensor, fp8_dtype: torch.dtype) -> torch.Tensor:
  """CPU twin of ``dequantize_rows_packed``'s unpacking."""
  pairs = packed.unsqueeze(-1).view(torch.uint8)  # [..., 2]: low, high byte
  hi = pairs[..., 1]
  hi = torch.where((hi & 0x7F) == 0, hi & 0x80, hi ^ 0x7F)
  return torch.cat([pairs[..., 0], hi], dim=1).view(fp8_dtype)
