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

"""The Ring-of-Experts expert block on the 3D token layout, as one op.

``roe_expert_block`` maps the all-gathered tokens (``[G, D / 128, 128]``) to
this rank's partial sums of the expert outputs per token (same layout), for
the reduce-scatter: the experts' W1/W3, SwiGLU x routing weight, W2, and the
combine gather-reduce. Its backward is the same block in reverse, on the
same layout. Neither direction writes an expert-sorted ``[rows, D]`` copy of
the tokens or of their gradient (``roe_expert_gmm`` has the kernels).

It is numerically the 2D path: ``roe_sort_gather``, the paired W1/W3 grouped
matmul, SwiGLU x row weight, the W2 grouped matmul and ``roe_unsort_reduce``,
with ``scale_before_down_proj`` and the expert weights in the kernel-native
``(E, in, out)`` layout. The backward saves only the op's inputs and
recomputes gate and up, as the 2D path's rematerialization does.
"""

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas
from torchtitan.experiments.tpu.kernels import roe_expert_gmm as reg
from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
    RaggedGatherReduceMetadata,
    ragged_gather_reduce_tc,
)


def _gather_reduce(rows3d, token_ids_sorted_M, src_rows, tokens, blocks, *,
                   num_out_tokens, top_k, reduce_block_size):
  meta = RaggedGatherReduceMetadata(
      src_rows=src_rows,
      tokens=tokens,
      blocks=blocks,
      block_size=reduce_block_size,
      num_indices=token_ids_sorted_M.shape[0],
  )
  return ragged_gather_reduce_tc(
      rows3d, meta, num_out_tokens=num_out_tokens, top_k=top_k, weights=None
  )


@pallas.jax_op("tt_moe::roe_expert_block")
def _roe_expert_block_fwd(
    x_tok3d: jax.Array,
    token_ids_sorted_M: jax.Array,
    start_count_2: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    group_sizes: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w3: jax.Array,
    row_scale: jax.Array,
    cap: int,
    top_k: int,
    reduce_block_size: int,
    tile_m: int,
    w13_tgmm_tile_m: int,
    w13_tgmm_tile_k: int,
    w2_tgmm_tile_m: int,
    per_op_rounding: bool,
) -> jax.Array:
  del w13_tgmm_tile_m, w13_tgmm_tile_k, w2_tgmm_tile_m
  hidden = reg.w13_gather_swiglu(
      x_tok3d,
      token_ids_sorted_M,
      start_count_2,
      group_sizes,
      w1,
      w3,
      row_scale,
      cap=cap,
      tile_m=tile_m,
      per_op_rounding=per_op_rounding,
  )
  out3d = reg.w2_gmm_out3d(hidden, w2, group_sizes, tile_m=tile_m)
  return _gather_reduce(
      out3d,
      token_ids_sorted_M,
      src_rows,
      tokens,
      blocks,
      num_out_tokens=x_tok3d.shape[0],
      top_k=top_k,
      reduce_block_size=reduce_block_size,
  )


@pallas.jax_op("tt_moe::roe_expert_block_bwd")
def _roe_expert_block_bwd(
    grad_partial3d: jax.Array,
    x_tok3d: jax.Array,
    token_ids_sorted_M: jax.Array,
    start_count_2: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    group_sizes: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w3: jax.Array,
    row_scale: jax.Array,
    cap: int,
    top_k: int,
    reduce_block_size: int,
    tile_m: int,
    w13_tgmm_tile_m: int,
    w13_tgmm_tile_k: int,
    w2_tgmm_tile_m: int,
    per_op_rounding: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  gate, up = reg.w13_gather_swiglu(
      x_tok3d,
      token_ids_sorted_M,
      start_count_2,
      group_sizes,
      w1,
      w3,
      row_scale,
      cap=cap,
      tile_m=tile_m,
      emit_hidden=False,
      emit_gate_up=True,
  )
  dgate, dup, hidden, d_row_scale = reg.w2_dgrad_swiglu_bwd(
      grad_partial3d,
      token_ids_sorted_M,
      start_count_2,
      group_sizes,
      w2,
      gate,
      up,
      row_scale,
      tile_m=tile_m,
      per_op_rounding=per_op_rounding,
  )
  dw2 = reg.w2_tgmm_gather(
      hidden,
      grad_partial3d,
      token_ids_sorted_M,
      start_count_2,
      group_sizes,
      tile_m=w2_tgmm_tile_m,
  )
  dx_rows3d = reg.dinput_out3d(dgate, dup, w1, w3, group_sizes, tile_m=tile_m)
  dx_tok3d = _gather_reduce(
      dx_rows3d,
      token_ids_sorted_M,
      src_rows,
      tokens,
      blocks,
      num_out_tokens=x_tok3d.shape[0],
      top_k=top_k,
      reduce_block_size=reduce_block_size,
  )
  dw1, dw3 = reg.w13_tgmm_gather(
      x_tok3d,
      token_ids_sorted_M,
      start_count_2,
      group_sizes,
      dgate,
      dup,
      tile_m=w13_tgmm_tile_m,
      tile_k=w13_tgmm_tile_k,
  )
  # Rows past this rank's routed rows get no routing-weight gradient.
  valid = jnp.arange(cap, dtype=jnp.int32) < start_count_2[1]
  d_row_scale = jnp.where(valid, d_row_scale[:, 0], 0.0)
  return dx_tok3d, dw1, dw2, dw3, d_row_scale


def _setup_context(ctx, inputs, output):
  del output
  tensors, static = inputs[:11], inputs[11:]
  ctx.save_for_backward(*tensors)
  ctx.static = static


def _backward(ctx, grad_partial3d):
  dx, dw1, dw2, dw3, d_row_scale = _roe_expert_block_bwd(
      grad_partial3d.contiguous(), *ctx.saved_tensors, *ctx.static
  )
  return (dx,) + (None,) * 6 + (dw1, dw2, dw3, d_row_scale) + (None,) * 8


_roe_expert_block_fwd.register_autograd(_backward, setup_context=_setup_context)


def roe_expert_block(
    x_tok3d: torch.Tensor,
    token_ids_sorted_M: torch.Tensor,
    start_count_2: torch.Tensor,
    src_rows: torch.Tensor,
    tokens: torch.Tensor,
    blocks: torch.Tensor,
    group_sizes: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    row_scale: torch.Tensor,
    *,
    cap: int,
    top_k: int,
    reduce_block_size: int,
    tile_m: int = 512,
    w13_tgmm_tile_m: int = 512,
    w13_tgmm_tile_k: int = 2048,
    w2_tgmm_tile_m: int = 512,
    per_op_rounding: bool = False,
) -> torch.Tensor:
  """This rank's expert outputs, summed per token: ``[G, D / 128, 128]``.

  Args:
    x_tok3d: ``[G, D / 128, 128]`` bf16 all-gathered tokens.
    token_ids_sorted_M, start_count_2, src_rows, tokens, blocks: the
      Ring-of-Experts routing tables (``roe_compute_routing``).
    group_sizes: ``[E]`` int32 routed rows per local expert.
    w1, w3: ``[E, D, F]`` bf16; w2: ``[E, F, D]`` bf16 (kernel-native).
    row_scale: ``[cap]`` FP32 routing weight per routed row.
    cap: routed-row capacity (a multiple of every M tile).
    top_k, reduce_block_size: as for ``roe_unsort_reduce``.
    tile_m: M tile of the grouped matmuls (forward and dInput).
    w13_tgmm_tile_m, w2_tgmm_tile_m: M tiles of the dWeight matmuls.
    w13_tgmm_tile_k: K slab of the W1/W3 dWeight (VMEM only, no numerics).
    per_op_rounding: round the SwiGLU as the ops run eagerly instead of as
      XLA's fusion in the compiled graph (``swiglu_numerics``).
  """
  if group_sizes.dtype != torch.int32:
    group_sizes = group_sizes.to(torch.int32)
  return _roe_expert_block_fwd(
      x_tok3d.contiguous(),
      token_ids_sorted_M,
      start_count_2,
      src_rows,
      tokens,
      blocks,
      group_sizes,
      w1,
      w2,
      w3,
      row_scale,
      cap,
      top_k,
      reduce_block_size,
      tile_m,
      w13_tgmm_tile_m,
      w13_tgmm_tile_k,
      w2_tgmm_tile_m,
      per_op_rounding,
  )


__all__ = ["roe_expert_block"]
