# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Expert relabeling: balance EP load by renumbering a MoE layer's experts.

TPU expert parallelism places expert slot ``s`` on EP rank ``s // (E / ep)``.
A MoE layer is invariant under renumbering its experts: permuting the router
gate's output rows (and the per-expert bias and counters) together with the
expert weights gives the same function, because the router's softmax / sigmoid
and top-k treat experts symmetrically and the combine sums each token's routes.
So periodic expert re-placement for training (EPLB) needs no logical-to-physical
remap table in the forward pass, no change to the compiled step and no
checkpoint format change: between steps, move every per-expert tensor of the
layer (router rows, expert weights, and their optimizer state) to its new slot,
and the next steps route to the new slots by themselves.

What this module provides:

- ``relabel_source``: the slot permutation ``src`` (``new[s] = old[src[s]]``)
  that puts every expert on its target rank while keeping the experts that stay
  on their rank in their current slot, so as few rows as possible move.
- ``group_balanced_placement``: ``ep_placement.balanced_placement`` restricted
  to routing groups (DeepSeek's group-limited routing picks groups by
  contiguous expert-id blocks, so an expert must stay in its group's block).
- ``permute_expert_rows_``: the move for a tensor that holds every expert.
- ``exchange_rows`` / ``exchange_expert_rows``: the move for a tensor sharded
  on its expert dim (any contiguous slot range per rank, e.g. EP x expert-FSDP
  shards of a stacked ``[L, E, ...]`` parameter along dim 1): one uneven
  all-to-all that sends only the rows that change rank.
- ``relabel_moe_``: applies one permutation to a ``MoE`` module (router gate,
  per-expert bias and counters, routed experts) and to the optimizer state of
  those parameters.

Not handled here yet: TPU graph-trainer integration (parameters stacked over
layers by ``LayerStack``, SimpleFSDP ``DTensor`` placements, the in-graph
optimizer's state buffers). Exact ties in the router's top-k may pick a
different expert after relabeling.
"""

from collections.abc import Iterable

import torch
import torch.distributed as dist

from torchtitan.experiments.tpu.components.ep_placement import (
    balanced_placement,
)

__all__ = [
    "align_to_current_ranks",
    "exchange_expert_rows",
    "exchange_rows",
    "group_balanced_placement",
    "moe_expert_tensors",
    "permute_expert_rows_",
    "relabel_moe_",
    "relabel_source",
]


def align_to_current_ranks(rank_of_slot: torch.Tensor, ep: int) -> torch.Tensor:
  """Renames the target ranks so that as many experts as possible stay put.

  A placement solver only decides which experts share a rank; which rank
  each group lands on is free. This maps solver bins to ranks greedily by
  how many of a bin's experts already sit on a rank (largest overlap first),
  so fewer expert rows move. Returns the renamed ``[E]`` targets.
  """
  num_experts = rank_of_slot.numel()
  per_rank = num_experts // ep
  bins = rank_of_slot.to(torch.int64).flatten()
  current = torch.arange(num_experts) // per_rank
  overlap = torch.zeros(ep, ep, dtype=torch.int64)
  overlap.index_put_((bins, current), torch.ones_like(bins), accumulate=True)
  pairs = sorted(
      ((int(overlap[b, r]), b, r) for b in range(ep) for r in range(ep)),
      key=lambda t: (-t[0], t[1], t[2]),
  )
  bin_to_rank = [-1] * ep
  used = [False] * ep
  for _, b, r in pairs:
    if bin_to_rank[b] < 0 and not used[r]:
      bin_to_rank[b] = r
      used[r] = True
  return torch.tensor(bin_to_rank, dtype=torch.int64)[bins]


def relabel_source(
    rank_of_slot: torch.Tensor, ep: int, *, align: bool = True
) -> torch.Tensor:
  """Int64 ``[E]`` source slot of every new slot: ``new[s] = old[src[s]]``.

  ``rank_of_slot[s]`` is the EP rank (or, with ``align``, the solver bin)
  the expert now in slot ``s`` should move to; every rank must receive
  exactly ``E / ep`` experts. With ``align`` the bins are first renamed by
  ``align_to_current_ranks``. Experts that stay on their rank keep their
  slot; the others fill the freed slots of their target rank in increasing
  order of their current slot.
  """
  num_experts = rank_of_slot.numel()
  if ep <= 0 or num_experts % ep != 0:
    raise ValueError(f"{num_experts} experts do not divide over ep={ep}")
  per_rank = num_experts // ep
  if align and rank_of_slot.numel() and int(rank_of_slot.max()) < ep:
    rank_of_slot = align_to_current_ranks(rank_of_slot, ep)
  rank_of = rank_of_slot.to(torch.int64).flatten().tolist()
  counts = [0] * ep
  for r in rank_of:
    if not 0 <= r < ep:
      raise ValueError(f"target rank {r} outside [0, {ep})")
    counts[r] += 1
  if any(c != per_rank for c in counts):
    raise ValueError(
        f"every rank must receive {per_rank} experts, got {counts}"
    )
  src = [-1] * num_experts
  incoming: list[list[int]] = [[] for _ in range(ep)]
  for s, r in enumerate(rank_of):
    if s // per_rank == r:
      src[s] = s
    else:
      incoming[r].append(s)
  for r in range(ep):
    free = [s for s in range(r * per_rank, (r + 1) * per_rank) if src[s] < 0]
    for s_new, s_old in zip(free, incoming[r], strict=True):
      src[s_new] = s_old
  return torch.tensor(src, dtype=torch.int64)


def group_balanced_placement(
    load_E: torch.Tensor, ep: int, num_groups: int = 1
) -> torch.Tensor:
  """``balanced_placement`` that keeps every expert inside its routing group.

  Group ``g`` owns slots ``[g * E/G, (g + 1) * E/G)``. With ``G <= ep`` (each
  group spanning ``ep / G`` whole ranks) the experts are balanced over their
  group's ranks, already aligned to the current ranks within the group (pass
  ``align=False`` to ``relabel_source``, which would otherwise rename ranks
  across groups); with one group this is ``balanced_placement``. Groups
  smaller than a rank cannot move without changing the routing, so they
  raise.
  """
  num_experts = load_E.numel()
  if num_groups <= 1:
    return balanced_placement(load_E, ep)
  if num_experts % num_groups != 0 or ep % num_groups != 0:
    raise ValueError(
        f"{num_groups} routing groups must divide both {num_experts} experts"
        f" and ep={ep} for group-preserving relabeling"
    )
  per_group = num_experts // num_groups
  ranks_per_group = ep // num_groups
  rank_of = torch.empty(num_experts, dtype=torch.int64)
  for g in range(num_groups):
    lo = g * per_group
    local = align_to_current_ranks(
        balanced_placement(load_E[lo : lo + per_group], ranks_per_group),
        ranks_per_group,
    )
    rank_of[lo : lo + per_group] = local + g * ranks_per_group
  return rank_of


def permute_expert_rows_(
    tensor: torch.Tensor, src: torch.Tensor, dim: int = 0
) -> torch.Tensor:
  """Moves ``tensor``'s expert rows along ``dim`` in place: ``new[s] = old[src[s]]``."""
  with torch.no_grad():
    moved = tensor.index_select(dim, src.to(tensor.device))
    tensor.copy_(moved)
  return tensor


def exchange_rows(
    local: torch.Tensor,
    src: torch.Tensor,
    *,
    ranges: list[tuple[int, int]],
    index: int,
    group: dist.ProcessGroup | None = None,
    dim: int = 0,
) -> torch.Tensor:
  """New local shard of a per-expert tensor sharded along ``dim``.

  ``ranges[i] = (lo, n)``: group rank ``i`` holds slots ``[lo, lo + n)``
  (disjoint, covering every slot); this rank is ``index`` and ``local`` holds
  its ``n`` rows along ``dim``. After relabeling, new slot ``s`` holds old
  slot ``src[s]``. Rows that stay on this rank are copied locally; the rest
  move in one uneven ``all_to_all_single`` over ``group`` (every rank of the
  group calls this with the same ``src`` and ``ranges``). Returns a new
  tensor.
  """
  world = len(ranges)
  src_list = src.to(torch.int64).flatten().tolist()
  owner_of = [-1] * len(src_list)
  for i, (lo, n) in enumerate(ranges):
    for s in range(lo, lo + n):
      if owner_of[s] >= 0:
        raise ValueError(f"slot {s} is held by ranks {owner_of[s]} and {i}")
      owner_of[s] = i
  if min(owner_of, default=0) < 0:
    raise ValueError("ranges do not cover every slot")
  my_lo, my_n = ranges[index]
  x = local.movedim(dim, 0)
  if x.shape[0] != my_n:
    raise ValueError(f"local has {x.shape[0]} rows along dim {dim}, not {my_n}")
  # Rows this rank sends, grouped by destination in destination-slot order.
  send_rows: list[int] = []
  send_counts = [0] * world
  for dst, (lo, n) in enumerate(ranges):
    if dst == index:
      continue
    for s_new in range(lo, lo + n):
      if owner_of[src_list[s_new]] == index:
        send_rows.append(src_list[s_new] - my_lo)
        send_counts[dst] += 1
  # Where received rows go (grouped by source rank), and the local copies.
  recv_slots: list[int] = []
  recv_counts = [0] * world
  keep_new, keep_old = [], []
  for owner in range(world):
    for j in range(my_n):
      s_old = src_list[my_lo + j]
      if owner_of[s_old] != owner:
        continue
      if owner == index:
        keep_new.append(j)
        keep_old.append(s_old - my_lo)
      else:
        recv_slots.append(j)
        recv_counts[owner] += 1
  dev = local.device
  out = torch.empty_like(x)
  if keep_new:
    out.index_copy_(
        0,
        torch.tensor(keep_new, dtype=torch.int64, device=dev),
        x.index_select(0, torch.tensor(keep_old, dtype=torch.int64, device=dev)),
    )
  if world > 1:
    # Every rank joins the collective, even with nothing to send or receive.
    send = x.index_select(
        0, torch.tensor(send_rows, dtype=torch.int64, device=dev)
    ).contiguous()
    recv = x.new_empty((sum(recv_counts),) + tuple(x.shape[1:]))
    dist.all_to_all_single(
        recv,
        send,
        output_split_sizes=recv_counts,
        input_split_sizes=send_counts,
        group=group,
    )
    if recv_slots:
      out.index_copy_(
          0, torch.tensor(recv_slots, dtype=torch.int64, device=dev), recv
      )
  return out.movedim(0, dim).contiguous()


def exchange_expert_rows(
    local: torch.Tensor,
    src: torch.Tensor,
    *,
    rank: int,
    ep: int,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
  """``exchange_rows`` for an EP-sharded tensor: rank ``r`` holds slots
  ``[r * E/ep, (r + 1) * E/ep)`` along dim 0."""
  per_rank = local.shape[0]
  if src.numel() != per_rank * ep:
    raise ValueError(
        f"src has {src.numel()} slots, expected {per_rank} x ep={ep}"
    )
  return exchange_rows(
      local,
      src,
      ranges=[(r * per_rank, per_rank) for r in range(ep)],
      index=rank,
      group=group,
  )


def moe_expert_tensors(moe: torch.nn.Module) -> dict[str, torch.Tensor]:
  """The ``MoE`` module's per-expert tensors (expert dim 0), by qualified name.

  The router gate's weight (and bias), the per-expert bias and token counter,
  and every parameter of the routed experts' ``inner_experts``. Inner-expert
  tensors hold this rank's ``E / ep`` experts under expert parallelism; the
  others hold all ``E``.
  """
  out: dict[str, torch.Tensor] = {}
  router = getattr(moe, "router", None)
  gate = getattr(router, "gate", None)
  for name in ("weight", "bias"):
    t = getattr(gate, name, None) if gate is not None else None
    if isinstance(t, torch.Tensor):
      out[f"router.gate.{name}"] = t
  for owner, prefix, name in (
      (moe, "", "expert_bias_E"),
      (router, "router.", "tokens_per_expert_E"),
  ):
    t = getattr(owner, name, None) if owner is not None else None
    if isinstance(t, torch.Tensor) and t.ndim >= 1:
      out[f"{prefix}{name}"] = t
  inner = getattr(getattr(moe, "routed_experts", None), "inner_experts", None)
  if inner is not None:
    for name, p in inner.named_parameters():
      out[f"routed_experts.inner_experts.{name}"] = p
  return out


def _optimizer_states(
    optimizer: torch.optim.Optimizer | None, param: torch.Tensor
) -> Iterable[torch.Tensor]:
  if optimizer is None:
    return ()
  state = optimizer.state.get(param, {})
  return [
      v
      for v in state.values()
      if isinstance(v, torch.Tensor) and v.shape == param.shape
  ]


def relabel_moe_(
    moe: torch.nn.Module,
    src: torch.Tensor,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    ep_rank: int = 0,
    ep_size: int = 1,
    ep_group: dist.ProcessGroup | None = None,
) -> None:
  """Renumbers ``moe``'s experts in place: new slot ``s`` gets old slot ``src[s]``.

  Moves every tensor of ``moe_expert_tensors`` and the optimizer state
  tensors shaped like each parameter (e.g. AdamW's ``exp_avg`` and
  ``exp_avg_sq``). With ``ep_size > 1`` the inner experts' tensors are this
  rank's shard and move with ``exchange_expert_rows``; every rank of the EP
  group must call this with the same ``src``. Call it between optimizer steps
  (no pending gradients).
  """
  src = src.to(torch.int64)
  with torch.no_grad():
    for name, t in moe_expert_tensors(moe).items():
      sharded = ep_size > 1 and name.startswith("routed_experts.inner_experts.")
      for target in (t, *_optimizer_states(optimizer, t)):
        if sharded:
          target.copy_(
              exchange_expert_rows(
                  target, src, rank=ep_rank, ep=ep_size, group=ep_group
              )
          )
        else:
          permute_expert_rows_(target, src)
