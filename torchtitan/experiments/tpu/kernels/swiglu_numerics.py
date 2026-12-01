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

"""SwiGLU x per-row routing weight, as the experts' compiled graph computes it.

The Pallas expert path computes ``hidden = bf16(silu(gate) * up) * w`` from
bf16 ``gate``/``up`` and an FP32 routing weight ``w`` per row:
``F.silu(gate) * up`` in bf16, then ``(hidden.float() * w).to(bf16)``. Run
eagerly or compiled by torch_tpu (``xla_allow_excess_precision`` off by
default), these ops round ``silu(gate)`` and ``silu(gate) * up`` to bf16
before the FP32 multiply by ``w`` (``per_op_rounding``). With excess precision
allowed, as in JAX, XLA fuses the same ops into one FP32 expression with one
final rounding. The functions here reproduce both, forward and backward, in
the same order of FP32 operations as XLA's fusions
(``silu(g) = g / (exp(-g) + 1)`` and ``silu'(g) = s * (g * (1 - s) + 1)``
with ``s = 1 / (exp(-g) + 1)``) and with XLA's row-reduction order for the
routing-weight gradient, so kernels that fuse the SwiGLU into their epilogues
get the same bits. They take FP32 copies of bf16 values and work on whole
arrays, inside or outside Pallas kernels.
"""

import jax
import jax.numpy as jnp


def round_bf16(x: jax.Array) -> jax.Array:
  """Rounds FP32 ``x`` to bf16 and back."""
  return x.astype(jnp.bfloat16).astype(jnp.float32)


# XLA's TPU row reduction takes this order for rows of up to 1024 elements.
_XLA_ROW_SUM_MAX = 1024


def row_sums(x: jax.Array) -> jax.Array:
  """FP32 row sums ``[rows, 1]``, in the order of XLA's TPU row reduction.

  For ``F % 128 == 0`` and ``F <= 1024``, XLA adds the ``F / 128`` chunks of
  128 lanes elementwise in order, then for each ``j < 8`` lanes ``j, j + 8,
  ..., j + 120`` in order, then the 8 partial sums as a tree of halves
  (``j`` with ``j + 4``, ``j + 2``, ``j + 1``). Other widths sum in
  ``jnp.sum``'s order, which can differ from XLA's in the last bit.
  """
  f = x.shape[1]
  if f % 128 or f > _XLA_ROW_SUM_MAX:
    return jnp.sum(x, axis=1, keepdims=True)
  acc = x[:, :128]
  for c in range(1, f // 128):
    acc = acc + x[:, c * 128 : (c + 1) * 128]
  return lane_partial_sums(acc)


def lane_partial_sums(acc: jax.Array) -> jax.Array:
  """Steps 2 and 3 of ``row_sums`` on its ``[rows, 128]`` chunk sums."""
  t = acc[:, 0:8]
  for i in range(1, 16):
    t = t + acc[:, 8 * i : 8 * i + 8]
  t = t[:, 0:4] + t[:, 4:8]
  t = t[:, 0:2] + t[:, 2:4]
  return t[:, 0:1] + t[:, 1:2]


def swiglu_scaled(gate, up, w_col, *, per_op_rounding: bool) -> jax.Array:
  """bf16 ``silu(gate) * up * w`` from FP32 copies of bf16 ``gate``/``up``."""
  silu = gate / (jnp.exp(-gate) + 1.0)
  if per_op_rounding:
    return (round_bf16(round_bf16(silu) * up) * w_col).astype(jnp.bfloat16)
  return (silu * up * w_col).astype(jnp.bfloat16)


def swiglu_scaled_bwd(dh, gate, up, w_col, *, per_op_rounding: bool):
  """The backward of ``swiglu_scaled`` for the bf16 output gradient ``dh``.

  Returns ``dgate``, ``dup`` (bf16), the routing-weight gradient
  ``sum(dh * silu(gate) * up)`` (FP32 ``[rows, 1]``, ``row_sums``) and the
  recomputed bf16 hidden.
  """
  den = jnp.exp(-gate) + 1.0
  sig = 1.0 / den
  dsilu = sig * (gate * (1.0 - sig) + 1.0)
  silu = gate / den
  if per_op_rounding:
    t = round_bf16(dh * w_col)
    dgate = (round_bf16(t * up) * dsilu).astype(jnp.bfloat16)
    silu = round_bf16(silu)
    p = round_bf16(silu * up)
  else:
    t = dh * w_col
    dgate = (t * up * dsilu).astype(jnp.bfloat16)
    p = silu * up
  dup = (t * silu).astype(jnp.bfloat16)
  d_row_scale = row_sums(dh * p)
  hidden = (p * w_col).astype(jnp.bfloat16)
  return dgate, dup, d_row_scale, hidden


def swiglu_scaled_reference(
    gate, up, row_scale, *, per_op_rounding: bool = True
) -> jax.Array:
  """``swiglu_scaled`` on bf16 ``[rows, F]`` ``gate``/``up``, ``[rows]`` weights."""
  return swiglu_scaled(
      gate.astype(jnp.float32),
      up.astype(jnp.float32),
      row_scale.astype(jnp.float32)[:, None],
      per_op_rounding=per_op_rounding,
  )


def swiglu_scaled_bwd_reference(
    dh, gate, up, row_scale, *, per_op_rounding: bool = True
):
  """``(dgate, dup, d_row_scale [rows], hidden)`` of ``swiglu_scaled_reference``."""
  dgate, dup, d_row_scale, hidden = swiglu_scaled_bwd(
      dh.astype(jnp.float32),
      gate.astype(jnp.float32),
      up.astype(jnp.float32),
      row_scale.astype(jnp.float32)[:, None],
      per_op_rounding=per_op_rounding,
  )
  return dgate, dup, d_row_scale[:, 0], hidden


__all__ = [
    "lane_partial_sums",
    "round_bf16",
    "row_sums",
    "swiglu_scaled",
    "swiglu_scaled_bwd",
    "swiglu_scaled_bwd_reference",
    "swiglu_scaled_reference",
]
