# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-layer dynamic expert shuffling for TPU Expert Parallelism.

An expert permutation ``perm`` of shape ``(num_experts,)`` maps logical expert
``e`` to physical position ``p = perm[e]``, i.e. local slot ``p % L`` of expert
shard ``p // L``, where ``L = num_experts // num_shards`` is the number of
experts per EP rank. Without a permutation, logical expert ``e`` lives at
physical position ``e`` (shard ``e // L``, slot ``e % L``).

The permutation is realized with one ``ragged_all_to_all`` per routed expert
weight tensor along the EP axis, moving each local expert slot to its physical
destination. Each shard sends and receives exactly ``L`` slots, so the transfer
volume per shard is one shard's worth of routed expert weights. Backward runs
the inverse ``ragged_all_to_all`` (permuting by ``argsort(perm)``), moving
weight gradients back to logical expert order before FSDP reduction and
optimizer update.

The router stays in logical expert order (so router weights, biases, and aux
loss see logical expert IDs unchanged). Only routing metadata passed to EP
dispatch (``topk_expert_ids_TK``, ``num_local_tokens_per_expert_E``) is
remapped to physical expert IDs via :func:`remap_selected_experts` and
:func:`remap_group_sizes`.
"""

from typing import Literal

import torch
from torch.autograd.function import once_differentiable

ExpertPermutationAlgorithm = Literal["none", "lpt"]
EXPERT_PERMUTATION_ALGORITHMS: tuple[str, ...] = ("none", "lpt")


def inverse_permutation(perm: torch.Tensor) -> torch.Tensor:
  """Returns the inverse of each ``(..., E)`` permutation along the last dim."""
  return torch.argsort(perm, dim=-1).to(perm.dtype)


def _pack_permutation_i32(perm: torch.Tensor) -> tuple[torch.Tensor, int, int]:
  """Packs a 1-D ``perm`` into int32 words of ``per_word`` ``bits``-wide entries."""
  num_experts = perm.shape[0]
  bits = max(1, (num_experts - 1).bit_length())
  per_word = 32 // bits
  num_words = -(-num_experts // per_word)
  pad = num_words * per_word - num_experts
  perm_i32 = perm.to(torch.int32)
  if pad > 0:
    perm_i32 = torch.cat(
        [perm_i32, perm_i32.new_zeros((pad,))], dim=0
    )
  table = perm_i32.reshape(num_words, per_word)
  shifts = (
      torch.arange(per_word, dtype=torch.int32, device=perm.device) * bits
  ).unsqueeze(0)
  # Pack in int64 to avoid signed int32 shift UB on bit 31, then narrow to int32.
  # Unpacking masks with `(1 << bits) - 1`, which clears any arithmetic sign
  # extension from bit 31 when `per_word * bits == 32` (e.g. E=256, bits=8).
  shifted = table.to(torch.int64) << shifts.to(torch.int64)
  packed_i64 = shifted[:, 0]
  for j in range(1, per_word):
    packed_i64 = packed_i64 | shifted[:, j]
  return packed_i64.to(torch.int32), bits, per_word


def remap_selected_experts(
    selected_experts: torch.Tensor,
    perm: torch.Tensor,
) -> torch.Tensor:
  """Maps logical expert ids to physical positions under ``perm``.

  Equivalent to ``perm[selected_experts]``, implemented as an elementwise
  lookup in a bit-packed copy of ``perm`` (``ceil(E / (32 // ceil(log2 E)))``
  int32 words selected via an unrolled ``torch.where`` chain) to avoid a
  per-token index gather on TPU.
  """
  if perm.ndim != 1:
    raise ValueError(f"perm must be 1-D [num_experts], got {tuple(perm.shape)}")
  packed, bits, per_word = _pack_permutation_i32(perm)
  sel = selected_experts.to(torch.int32)
  word_index = torch.div(sel, per_word, rounding_mode="floor")
  shift = (sel - word_index * per_word) * bits
  word = torch.zeros_like(sel, dtype=torch.int32)
  for i in range(packed.shape[0]):
    word = torch.where(word_index == i, packed[i], word)
  mask = (1 << bits) - 1
  return ((word >> shift) & mask).to(selected_experts.dtype)


def remap_group_sizes(
    group_sizes: torch.Tensor,
    perm: torch.Tensor,
) -> torch.Tensor:
  """Reorders per-logical-expert counts ``[E]`` into physical position order."""
  if group_sizes.ndim != 1 or perm.ndim != 1 or group_sizes.shape != perm.shape:
    raise ValueError(
        "remap_group_sizes expects matching 1-D tensors [num_experts], got "
        f"{tuple(group_sizes.shape)} vs {tuple(perm.shape)}"
    )
  return torch.zeros_like(group_sizes).scatter(
      0, perm.to(torch.int64), group_sizes
  )


def local_slot_routing(
    perm: torch.Tensor,
    *,
    shard_index: torch.Tensor | int,
    num_shards: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Computes ragged all-to-all routing moving local slot ``s`` to ``perm[...]``.

  On EP shard ``d``, local slot ``s`` holds logical position ``d * L + s`` and
  moves to physical position ``perm[d * L + s]`` (shard ``dest // L``, local
  slot ``dest % L``). Emits ``E = num_shards * L`` size-1 updates (``L`` per
  destination shard) using functional out-of-place ops so it traces cleanly
  under ``make_fx`` and ``scan``.

  Returns:
    ``(input_offsets, send_sizes, output_offsets, recv_sizes)`` int32 tensors
    of shape ``(num_experts,)`` for ``ragged_all_to_all``.
  """
  num_experts = perm.shape[0]
  if num_shards <= 0 or num_experts % num_shards != 0:
    raise ValueError(
        f"num_experts ({num_experts}) must be divisible by num_shards"
        f" ({num_shards})"
    )
  local_experts = num_experts // num_shards
  device = perm.device
  perm_i32 = perm.to(torch.int32)
  if isinstance(shard_index, torch.Tensor):
    shard_idx = shard_index.to(device=device, dtype=torch.int32).reshape(())
  else:
    shard_idx = torch.tensor(shard_index, dtype=torch.int32, device=device)

  slots = torch.arange(local_experts, dtype=torch.int32, device=device)
  local_global_ids = (shard_idx * local_experts + slots).to(torch.int64)
  dest = perm_i32.index_select(0, local_global_ids)
  dest_shard = torch.div(dest, local_experts, rounding_mode="floor")
  dest_slot = dest - dest_shard * local_experts

  # Rank of each local slot among earlier local slots sharing its destination.
  same_dest = dest_shard.unsqueeze(1) == dest_shard.unsqueeze(0)
  earlier = slots.unsqueeze(0) < slots.unsqueeze(1)
  rank = (same_dest & earlier).sum(dim=1, dtype=torch.int32)
  update = (dest_shard * local_experts + rank).to(torch.int64)

  zeros = torch.zeros((num_experts,), dtype=torch.int32, device=device)
  input_offsets = zeros.scatter(0, update, slots)
  send_sizes = zeros.scatter(0, update, torch.ones_like(slots))
  output_offsets = zeros.scatter(0, update, dest_slot)

  # Shard j sends us `counts[j]` slots in updates j * L + [0, counts[j]).
  dest_shards_all = torch.div(
      perm_i32, local_experts, rounding_mode="floor"
  ).reshape(num_shards, local_experts)
  counts = (dest_shards_all == shard_idx).sum(dim=1, dtype=torch.int32)
  recv_sizes = (
      (slots.unsqueeze(0) < counts.unsqueeze(1)).reshape(-1).to(torch.int32)
  )
  return input_offsets, send_sizes, output_offsets, recv_sizes


class _PermuteExperts(torch.autograd.Function):
  """Permutes expert dim 0 across EP via ``ragged_all_to_all``; inverse in VJP."""

  @staticmethod
  def forward(
      ctx,
      operand: torch.Tensor,
      fwd_in_off: torch.Tensor,
      fwd_send: torch.Tensor,
      fwd_out_off: torch.Tensor,
      fwd_recv: torch.Tensor,
      bwd_in_off: torch.Tensor,
      bwd_send: torch.Tensor,
      bwd_out_off: torch.Tensor,
      bwd_recv: torch.Tensor,
      ep_mesh,
      pg,
  ) -> torch.Tensor:
    # Local import to avoid circular dependency with token_dispatcher.
    from torchtitan.experiments.tpu.components.token_dispatcher import (
        _ragged_all_to_all_impl,
    )

    ctx.set_materialize_grads(False)
    ctx.save_for_backward(bwd_in_off, bwd_send, bwd_out_off, bwd_recv)
    ctx.ep_mesh = ep_mesh
    ctx.pg = pg
    return _ragged_all_to_all_impl(
        operand,
        operand.shape[0],
        fwd_in_off,
        fwd_send,
        fwd_out_off,
        fwd_recv,
        ep_mesh,
        pg,
        uninitialized_output=True,
    )

  @staticmethod
  @once_differentiable
  def backward(ctx, grad_out: torch.Tensor | None):
    if grad_out is None or not ctx.needs_input_grad[0]:
      return (None,) * 11
    from torchtitan.experiments.tpu.components.token_dispatcher import (
        _ragged_all_to_all_impl,
    )

    bwd_in_off, bwd_send, bwd_out_off, bwd_recv = ctx.saved_tensors
    grad_in = _ragged_all_to_all_impl(
        grad_out,
        grad_out.shape[0],
        bwd_in_off,
        bwd_send,
        bwd_out_off,
        bwd_recv,
        ctx.ep_mesh,
        ctx.pg,
        uninitialized_output=True,
    )
    return (grad_in,) + (None,) * 10


def shuffle_expert_weights(
    weights: tuple[torch.Tensor, ...],
    perm: torch.Tensor,
    *,
    ep_mesh,
    pg,
    shard_index: torch.Tensor | int,
) -> tuple[torch.Tensor, ...]:
  """Moves expert-sharded weight tensors from logical to physical EP slots.

  Each tensor in ``weights`` must have local experts ``L = num_experts // ep_size``
  on dim 0. Computes the forward and inverse ``ragged_all_to_all`` routing once
  and applies pure data movement to every weight tensor (bit-exact in both
  forward and backward).
  """
  ep_size = ep_mesh.size()
  if ep_size <= 1:
    return weights
  with torch.no_grad():
    inv_perm = inverse_permutation(perm)
    fwd_routing = local_slot_routing(
        perm, shard_index=shard_index, num_shards=ep_size
    )
    bwd_routing = local_slot_routing(
        inv_perm, shard_index=shard_index, num_shards=ep_size
    )
  return tuple(
      _PermuteExperts.apply(
          w,
          *fwd_routing,
          *bwd_routing,
          ep_mesh,
          pg,
      )
      for w in weights
  )


def validate_expert_permutations(
    perm: torch.Tensor | None,
    *,
    num_experts: int,
    num_layers: int | None = None,
) -> None:
  """Validates shape, dtype, and (when eager) bijectivity of a permutation."""
  if perm is None:
    return
  expected_rank = 1 if num_layers is None else 2
  if perm.ndim != expected_rank:
    raise ValueError(
        f"expert_permutations must have rank {expected_rank}, got"
        f" {tuple(perm.shape)}"
    )
  if perm.shape[-1] != num_experts:
    raise ValueError(
        f"expert_permutations last dim must equal num_experts ({num_experts}),"
        f" got {tuple(perm.shape)}"
    )
  if num_layers is not None and perm.shape[0] < num_layers:
    raise ValueError(
        f"expert_permutations must have at least {num_layers} rows, got"
        f" {tuple(perm.shape)}"
    )
  if perm.dtype not in (
      torch.int8,
      torch.int16,
      torch.int32,
      torch.int64,
      torch.uint8,
  ):
    raise ValueError(
        f"expert_permutations must be integer, got {perm.dtype}"
    )
  if isinstance(perm, torch._subclasses.FakeTensor) or perm.is_meta:
    return
  rows = perm.detach().to(device="cpu", dtype=torch.int64).reshape(
      -1, num_experts
  )
  expected = torch.arange(num_experts, dtype=torch.int64)
  for i in range(rows.shape[0]):
    if not torch.equal(torch.sort(rows[i]).values, expected):
      raise ValueError(
          f"expert_permutations row {i} is not a permutation of"
          f" range({num_experts}): {rows[i].tolist()}"
      )


def _lpt_permutation_1d(
    expert_loads_E: torch.Tensor, num_shards: int
) -> torch.Tensor:
  """Deterministic single-layer LPT with cardinality ``L = E // num_shards``."""
  num_experts = expert_loads_E.shape[0]
  local_experts = num_experts // num_shards
  loads = expert_loads_E.detach().to(device="cpu", dtype=torch.int64).tolist()
  # Most popular first; Python's Timsort is stable so ties go to lower expert id.
  order = sorted(range(num_experts), key=lambda e: (-loads[e], e))
  shard_load = [0] * num_shards
  shard_count = [0] * num_shards
  perm = [0] * num_experts
  for e in order:
    best_d = -1
    best_load = None
    for d in range(num_shards):
      if shard_count[d] >= local_experts:
        continue
      if best_load is None or shard_load[d] < best_load:
        best_load = shard_load[d]
        best_d = d
    perm[e] = best_d * local_experts + shard_count[best_d]
    shard_load[best_d] += loads[e]
    shard_count[best_d] += 1
  return torch.tensor(perm, dtype=torch.int32, device=expert_loads_E.device)


def lpt_expert_permutation(
    expert_loads: torch.Tensor,
    *,
    num_shards: int,
) -> torch.Tensor:
  """Computes a load-balancing LPT expert permutation from observed expert loads.

  Assigns experts from highest to lowest token count to the EP shard with the
  smallest total load among shards that still have a free slot (every shard
  gets exactly ``L = num_experts // num_shards`` experts). Ties break toward
  the lower expert ID and lower shard index, matching MaxText Lineage LPT.

  Args:
    expert_loads: Token counts per logical expert: shape ``(E,)`` for one layer,
      or ``(num_layers, E)`` for multiple layers.
    num_shards: Number of EP shards (must divide ``E``).

  Returns:
    ``int32`` permutation tensor of the same shape as ``expert_loads``: logical
    expert ``e`` maps to physical position ``perm[..., e]`` (shard
    ``perm[..., e] // L``, local slot ``perm[..., e] % L``).
  """
  if expert_loads.ndim not in (1, 2):
    raise ValueError(
        "expert_loads must have shape (num_experts,) or (num_layers,"
        f" num_experts), got {tuple(expert_loads.shape)}"
    )
  num_experts = expert_loads.shape[-1]
  if num_shards <= 0 or num_experts % num_shards != 0:
    raise ValueError(
        f"num_experts ({num_experts}) must be divisible by num_shards"
        f" ({num_shards})"
    )
  if expert_loads.ndim == 1:
    return _lpt_permutation_1d(expert_loads, num_shards)
  rows = [
      _lpt_permutation_1d(expert_loads[i], num_shards)
      for i in range(expert_loads.shape[0])
  ]
  return torch.stack(rows, dim=0)


def next_expert_permutation(
    algorithm: str,
    expert_loads: torch.Tensor,
    *,
    num_shards: int,
) -> torch.Tensor | None:
  """Computes the next step's expert permutation under ``algorithm``."""
  if algorithm == "none":
    return None
  if algorithm == "lpt":
    return lpt_expert_permutation(expert_loads, num_shards=num_shards)
  raise ValueError(
      f"Unknown expert_permutation algorithm {algorithm!r}; expected one of"
      f" {EXPERT_PERMUTATION_ALGORITHMS}"
  )
