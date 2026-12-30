# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sort-free TPU approximate top-k indices via ``jax.lax.approx_max_k``.

On TPU, ``torch.topk(dim=-1)`` lowers to a full-width bitonic ``sort`` HLO.
``jax.lax.approx_max_k(..., aggregate_to_topk=False)`` instead runs XLA TPU's
VPU ``ApproxTopK`` / ``PartialReduce`` custom call (zero ``sort`` HLOs),
shrinking the width (e.g. ``512 -> 256`` at ``recall_target=0.95`` or
``512 -> 128`` at ``recall_target=0.90`` for ``k=10``). Following that with
``top_k`` VPU ``argmax`` + ``where`` steps selects the ``top_k`` winning expert
indices with zero ``sort`` and zero ``gather`` HLOs.
"""

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas


def _approx_topk_indices_jax(
    scores_TE: jax.Array, top_k: int, recall_target_bp: int
) -> jax.Array:
  """Selects approximate descending top-k indices along dim=-1 without ``sort``.

  Args:
    scores_TE: 2-D ``[T, E]`` router scores (float32 or bfloat16).
    top_k: Number of experts per token.
    recall_target_bp: Target recall in basis points (``1..10000``, e.g.
      ``9500`` for ``0.95``).

  Returns:
    ``int32[T, top_k]`` distinct expert indices per row in descending order of
    their score within the reduced candidate set.
  """
  recall_target = recall_target_bp / 10000.0
  vals_TW, idx_TW = jax.lax.approx_max_k(
      scores_TE,
      k=top_k,
      reduction_dimension=-1,
      recall_target=recall_target,
      aggregate_to_topk=False,
  )
  width = vals_TW.shape[-1]
  cols_1W = jnp.arange(width, dtype=jnp.int32)[None, :]
  masked_TW = vals_TW
  neg_inf = jnp.array(-jnp.inf, dtype=vals_TW.dtype)
  idx_i32_TW = idx_TW.astype(jnp.int32)
  selected = []
  for step in range(top_k):
    pos_T1 = jnp.argmax(masked_TW, axis=-1, keepdims=True).astype(jnp.int32)
    mask_TW = cols_1W == pos_T1
    chosen_T1 = jnp.sum(
        jnp.where(mask_TW, idx_i32_TW, 0), axis=-1, keepdims=True
    ).astype(jnp.int32)
    selected.append(chosen_T1)
    if step + 1 < top_k:
      masked_TW = jnp.where(mask_TW, neg_inf, masked_TW)
  return jnp.concatenate(selected, axis=-1)


_approx_topk_indices_op = pallas.jax_op(
    "tt_router::approx_topk_indices", _approx_topk_indices_jax
)


def approx_topk_indices(
    scores_TE: torch.Tensor, top_k: int, recall_target: float = 0.95
) -> torch.Tensor:
  """TPU sort-free approximate top-k expert indices along dim=-1.

  Args:
    scores_TE: ``[T, E]`` router selection scores (detached inside).
    top_k: Number of experts per token.
    recall_target: Target recall in ``(0, 1]`` passed to
      ``jax.lax.approx_max_k``.

  Returns:
    ``int64[T, top_k]`` expert indices.
  """
  if not (0.0 < recall_target <= 1.0):
    raise ValueError(
        f"recall_target must be in (0, 1], got {recall_target!r}"
    )
  recall_target_bp = max(1, min(10000, round(recall_target * 10000)))
  idx_i32 = _approx_topk_indices_op(
      scores_TE.detach().contiguous(), top_k, recall_target_bp
  )
  return idx_i32.to(torch.int64)


__all__ = ["approx_topk_indices"]
