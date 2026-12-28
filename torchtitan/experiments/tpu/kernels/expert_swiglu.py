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

"""Count-bounded SwiGLU x routing weight for the experts' expert-sorted rows.

Under static-shape expert parallelism (Ring-of-Experts or ragged all-to-all)
each rank's expert buffer ``[R, F]`` has room for the worst case, while only
its leading ``count = sum(num_tokens_per_expert)`` rows hold routed tokens
(about 1/8 of them at EP = 8, dropless). XLA's fused SwiGLU runs over all
``R`` rows. These kernels run over a dynamic grid of
``cdiv(aligned_count, block)`` row blocks, ``aligned_count`` being ``count``
rounded up to the expert matmuls' M tile (``row_align``): rows in
``[count, aligned_count)`` are written as zeros, later rows are not touched
(the grouped matmuls skip them).

The math is ``swiglu_numerics``'. By default it keeps the bf16 rounding after
each op of the PyTorch expression, as the compiled graph does, and gives the
compiled SwiGLU's forward and backward bit for bit.
"""

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import torch
import torch.nn.functional as F
from torch_tpu._internal import pallas
from torchtitan.experiments.tpu.kernels import pallas_vmem
from torchtitan.experiments.tpu.kernels import swiglu_numerics as sn


def _choose_tiling(
    num_rows: int, f_dim: int, vmem_limit: int, *, is_bwd: bool
) -> tuple[int, int] | None:
  """``(row_block, f_chunk)`` fitting in ``0.75 * vmem_limit``, or ``None``.

  The backward takes whole rows (``f_chunk == F``): the routing-weight
  gradient sums each row in XLA's order (``swiglu_numerics.row_sums``).
  """
  if f_dim < 128 or f_dim % 128:
    return None
  # Double-buffered bf16 blocks (3 in + 2 out backward, 2 in + 1 out forward)
  # plus FP32 temporaries.
  bytes_per_elem = (2 * 5 * 2 + 32) if is_bwd else (2 * 3 * 2 + 16)
  budget = int(0.75 * vmem_limit)
  blocks = [b for b in (1024, 512, 256, 128) if num_rows >= b and num_rows % b == 0]
  if is_bwd:
    return next(
        ((b, f_dim) for b in blocks if b * f_dim * bytes_per_elem <= budget), None
    )
  if not blocks:
    return None
  for num_chunks in range(1, f_dim // 128 + 1):
    f_chunk = f_dim // num_chunks
    if f_dim % num_chunks or f_chunk % 128:
      continue
    if blocks[0] * f_chunk * bytes_per_elem <= budget:
      return blocks[0], f_chunk
  return None


def _counts(group_sizes_E, num_rows: int, row_align: int):
  count = jnp.clip(jnp.sum(group_sizes_E, dtype=jnp.int32), 0, num_rows)
  aligned = jnp.minimum(pl.cdiv(count, row_align) * row_align, num_rows)
  return jnp.stack([count, aligned])


def _swiglu_fwd(gate, up, row_scale, group_sizes_E, row_align, per_op_rounding):
  num_rows, f_dim = gate.shape
  vmem_limit = pallas_vmem.vmem_limit_bytes()
  tiling = _choose_tiling(num_rows, f_dim, vmem_limit, is_bwd=False)
  scalars = _counts(group_sizes_E, num_rows, row_align)
  w_col = row_scale.astype(jnp.float32).reshape(num_rows, 1)
  if tiling is None:
    valid = (jnp.arange(num_rows, dtype=jnp.int32) < scalars[0])[:, None]
    hidden = sn.swiglu_scaled(
        gate.astype(jnp.float32), up.astype(jnp.float32), w_col,
        per_op_rounding=per_op_rounding,
    )
    return jnp.where(valid, hidden, jnp.zeros((), hidden.dtype))
  block, f_chunk = tiling

  def kernel(s_ref, g_ref, u_ref, w_ref, o_ref):
    start_row = pl.program_id(0) * block
    n_valid = s_ref[0]

    @pl.when(start_row < n_valid)
    def _():
      hidden = sn.swiglu_scaled(
          g_ref[...].astype(jnp.float32),
          u_ref[...].astype(jnp.float32),
          w_ref[...],
          per_op_rounding=per_op_rounding,
      )
      rows = start_row + jax.lax.broadcasted_iota(jnp.int32, hidden.shape, 0)
      o_ref[...] = jnp.where(rows < n_valid, hidden, jnp.zeros_like(hidden))

    @pl.when(start_row >= n_valid)
    def _():
      o_ref[...] = jnp.zeros_like(o_ref)

  spec = pl.BlockSpec((block, f_chunk), lambda i, j, s: (i, j))
  return pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct((num_rows, f_dim), jnp.bfloat16),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(pl.cdiv(scalars[1], block), f_dim // f_chunk),
          in_specs=[spec, spec, pl.BlockSpec((block, 1), lambda i, j, s: (i, 0))],
          out_specs=spec,
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel"),
          vmem_limit_bytes=vmem_limit,
      ),
      name="expert_swiglu_scaled_fwd",
  )(scalars, gate, up, w_col)


def _swiglu_bwd(dh, gate, up, row_scale, group_sizes_E, row_align,
                per_op_rounding):
  num_rows, f_dim = gate.shape
  vmem_limit = pallas_vmem.vmem_limit_bytes()
  tiling = _choose_tiling(num_rows, f_dim, vmem_limit, is_bwd=True)
  scalars = _counts(group_sizes_E, num_rows, row_align)
  w_col = row_scale.astype(jnp.float32).reshape(num_rows, 1)
  if tiling is None:
    valid = (jnp.arange(num_rows, dtype=jnp.int32) < scalars[0])[:, None]
    dgate, dup, d_rs, _ = sn.swiglu_scaled_bwd(
        dh.astype(jnp.float32), gate.astype(jnp.float32),
        up.astype(jnp.float32), w_col, per_op_rounding=per_op_rounding,
    )
    zero = jnp.zeros((), jnp.bfloat16)
    return (
        jnp.where(valid, dgate, zero),
        jnp.where(valid, dup, zero),
        jnp.where(valid[:, 0], d_rs[:, 0], 0.0),
    )
  block, _ = tiling

  def kernel(s_ref, dh_ref, g_ref, u_ref, w_ref, dg_ref, du_ref, dw_ref):
    start_row = pl.program_id(0) * block
    n_valid = s_ref[0]

    @pl.when(start_row < n_valid)
    def _():
      dgate, dup, d_rs, _ = sn.swiglu_scaled_bwd(
          dh_ref[...].astype(jnp.float32),
          g_ref[...].astype(jnp.float32),
          u_ref[...].astype(jnp.float32),
          w_ref[...],
          per_op_rounding=per_op_rounding,
      )
      rows = start_row + jax.lax.broadcasted_iota(jnp.int32, dgate.shape, 0)
      valid = rows < n_valid
      dg_ref[...] = jnp.where(valid, dgate, jnp.zeros_like(dgate))
      du_ref[...] = jnp.where(valid, dup, jnp.zeros_like(dup))
      dw_ref[...] = jnp.where(valid[:, :1], d_rs, 0.0)

    @pl.when(start_row >= n_valid)
    def _():
      dg_ref[...] = jnp.zeros_like(dg_ref)
      du_ref[...] = jnp.zeros_like(du_ref)
      dw_ref[...] = jnp.zeros_like(dw_ref)

  spec = pl.BlockSpec((block, f_dim), lambda i, s: (i, 0))
  col_spec = pl.BlockSpec((block, 1), lambda i, s: (i, 0))
  dgate, dup, d_rs = pl.pallas_call(
      kernel,
      out_shape=[
          jax.ShapeDtypeStruct((num_rows, f_dim), jnp.bfloat16),
          jax.ShapeDtypeStruct((num_rows, f_dim), jnp.bfloat16),
          jax.ShapeDtypeStruct((num_rows, 1), jnp.float32),
      ],
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(pl.cdiv(scalars[1], block),),
          in_specs=[spec, spec, spec, col_spec],
          out_specs=[spec, spec, col_spec],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
          vmem_limit_bytes=vmem_limit,
      ),
      name="expert_swiglu_scaled_bwd",
  )(scalars, dh, gate, up, w_col)
  # Rows past aligned_count are not visited: their gradient is zero.
  valid = jnp.arange(num_rows, dtype=jnp.int32) < scalars[0]
  return dgate, dup, jnp.where(valid, d_rs[:, 0], 0.0)


@pallas.jax_op("tt_moe::expert_swiglu_scaled_fwd")
def _expert_swiglu_fwd(
    gate: jax.Array,
    up: jax.Array,
    row_scale: jax.Array,
    group_sizes_E: jax.Array,
    row_align: int,
    per_op_rounding: bool,
) -> jax.Array:
  return _swiglu_fwd(gate, up, row_scale, group_sizes_E, row_align,
                     per_op_rounding)


@pallas.jax_op("tt_moe::expert_swiglu_scaled_bwd")
def _expert_swiglu_bwd(
    dh: jax.Array,
    gate: jax.Array,
    up: jax.Array,
    row_scale: jax.Array,
    group_sizes_E: jax.Array,
    row_align: int,
    per_op_rounding: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  return _swiglu_bwd(dh, gate, up, row_scale, group_sizes_E, row_align,
                     per_op_rounding)


def _setup_context(ctx, inputs, output):
  del output
  gate, up, row_scale, group_sizes_E, row_align, per_op_rounding = inputs
  ctx.save_for_backward(gate, up, row_scale, group_sizes_E)
  ctx.static = (row_align, per_op_rounding)
  ctx.scale_dtype = row_scale.dtype


def _backward(ctx, dh):
  gate, up, row_scale, group_sizes_E = ctx.saved_tensors
  dgate, dup, d_rs = _expert_swiglu_bwd(
      dh.contiguous(), gate, up, row_scale, group_sizes_E, *ctx.static
  )
  return dgate, dup, d_rs.to(ctx.scale_dtype), None, None, None


_expert_swiglu_fwd.register_autograd(_backward, setup_context=_setup_context)


def expert_swiglu(
    gate_RF: torch.Tensor,
    up_RF: torch.Tensor,
    num_tokens_per_expert_E: torch.Tensor,
    *,
    row_scale_R: torch.Tensor,
    row_align: int = 1024,
    per_op_rounding: bool = True,
) -> torch.Tensor:
  """``bf16(silu(gate) * up) * row_scale`` over the routed rows only.

  Rows ``>= sum(num_tokens_per_expert_E)`` up to the next multiple of
  ``row_align`` are zero and later rows are unwritten. By default
  (``per_op_rounding``) each op of the PyTorch expression rounds to bf16, as
  in the compiled graph and run eagerly; ``per_op_rounding=False`` rounds
  once, as XLA does with ``xla_allow_excess_precision`` on (JAX's default).
  Other devices, dtypes and shapes run the PyTorch expression on every row.
  """
  num_rows, f_dim = gate_RF.shape
  if not (
      gate_RF.device.type == "tpu"
      and gate_RF.dtype == torch.bfloat16
      and up_RF.dtype == torch.bfloat16
      and num_rows % 128 == 0
      and f_dim % 128 == 0
      and num_rows > 0
  ):
    hidden_RF = F.silu(gate_RF) * up_RF
    return (hidden_RF.float() * row_scale_R.reshape(-1, 1)).to(hidden_RF.dtype)
  return _expert_swiglu_fwd(
      gate_RF.contiguous(),
      up_RF.contiguous(),
      row_scale_R.float().contiguous(),
      num_tokens_per_expert_E.to(torch.int32).contiguous(),
      row_align,
      per_op_rounding,
  )


__all__ = ["expert_swiglu"]
