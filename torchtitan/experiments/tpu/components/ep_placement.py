# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-expert EP load analysis and expert placement (host side, CPU only).

TPU expert parallelism places logical expert ``e`` on EP rank
``e // (E / ep)`` (contiguous blocks). Under a real router a few hot experts
can land on the same rank, which then receives far more than its balanced
share of routes and holds up every rank of the EP group (a bigger capacity
factor, or more ``ep_overflow_mode="chunked"`` tail windows).

This module answers, from per-expert route counts, how much other placements
would help:

- ``contiguous_placement`` / ``strided_placement``: zero-cost static layouts.
- ``balanced_placement``: a permutation (one slot per expert, ``E / ep``
  experts per rank) from greedy longest-processing-time packing, as in
  DeepSeek's EPLB ``balanced_packing``: what periodic re-placement can reach.
- ``replicated_placement``: ``R`` extra slots for the hottest experts
  (water-filling on load per replica), then the same capped packing with at
  most one replica of an expert per rank: what hot-expert replication can
  reach, assuming each expert's routes split evenly over its replicas.

``ExpertLoadTracker`` turns a stream of per-step ``[L, E]`` histograms into
per-step summaries: concentration, the imbalance of each placement (the
balanced one both as an oracle on the step's own counts and as a stale
placement solved on an EMA of earlier steps), and step-to-step persistence.

Everything here is CPU-side ``torch`` with small Python loops; it never
runs inside a traced step.
"""

from dataclasses import dataclass, field
import heapq
import math

import torch

__all__ = [
    "ExpertLoadTracker",
    "LayerLoadSummary",
    "balanced_placement",
    "contiguous_placement",
    "imbalance",
    "rank_loads",
    "replicated_placement",
    "spearman",
    "strided_placement",
    "summarize_layer",
    "top_share",
    "topk_jaccard",
]


def _check_divisible(num_slots: int, ep: int) -> int:
  if ep <= 0 or num_slots % ep != 0:
    raise ValueError(f"{num_slots} expert slots do not divide over ep={ep}")
  return num_slots // ep


def contiguous_placement(num_experts: int, ep: int) -> torch.Tensor:
  """Int64 ``[E]`` EP rank of each expert: ``e // (E / ep)`` (today's layout)."""
  per_rank = _check_divisible(num_experts, ep)
  return torch.arange(num_experts, dtype=torch.int64) // per_rank


def strided_placement(num_experts: int, ep: int) -> torch.Tensor:
  """Int64 ``[E]`` EP rank of each expert: ``e % ep``.

  Spreads neighbouring expert ids over the ranks, which helps only if hot
  experts cluster by id.
  """
  _check_divisible(num_experts, ep)
  return torch.arange(num_experts, dtype=torch.int64) % ep


def balanced_placement(load_E: torch.Tensor, ep: int) -> torch.Tensor:
  """Int64 ``[E]`` EP rank of each expert minimizing the busiest rank's load.

  Greedy longest-processing-time packing with exactly ``E / ep`` experts per
  rank: experts in decreasing load (ties by id) go to the least-loaded rank
  that still has a free slot (ties by rank). Deterministic, so every rank
  that runs it on the same counts gets the same placement.
  """
  num_experts = load_E.numel()
  per_rank = _check_divisible(num_experts, ep)
  load = load_E.detach().to(torch.float64).flatten().tolist()
  order = sorted(range(num_experts), key=lambda e: (-load[e], e))
  # Heap of (rank load, rank) over ranks with free slots.
  heap = [(0.0, r) for r in range(ep)]
  free = [per_rank] * ep
  rank_of = [0] * num_experts
  for e in order:
    rank_load, r = heapq.heappop(heap)
    rank_of[e] = r
    free[r] -= 1
    if free[r] > 0:
      heapq.heappush(heap, (rank_load + load[e], r))
  return torch.tensor(rank_of, dtype=torch.int64)


@dataclass(frozen=True)
class ReplicatedPlacement:
  """A placement with ``E + R`` physical slots.

  ``replicas_E[e]`` is how many slots logical expert ``e`` holds and
  ``slot_expert[s]`` / ``slot_rank[s]`` the logical expert and EP rank of
  physical slot ``s``.
  """

  replicas_E: torch.Tensor
  slot_expert: torch.Tensor
  slot_rank: torch.Tensor


def replicated_placement(
    load_E: torch.Tensor, ep: int, num_redundant: int
) -> ReplicatedPlacement:
  """Replicate the hottest experts into ``num_redundant`` extra slots.

  1. Water-fill: each extra slot goes to the expert with the largest load per
     replica (greedy is optimal for the max load per replica), up to one
     replica per EP rank.
  2. Pack the ``E + R`` replicas, each weighing its expert's load over its
     replica count, with at most ``(E + R) / ep`` per rank, onto the
     least-loaded rank that does not already hold that expert (falling back
     to the least-loaded rank with room).

  This mirrors ``solve_placement`` in serving-side EPLB solvers and vLLM's
  ``replicate_experts`` + ``balanced_packing``.
  """
  num_experts = load_E.numel()
  num_slots = num_experts + num_redundant
  per_rank = _check_divisible(num_slots, ep)
  if num_redundant < 0:
    raise ValueError(f"num_redundant must be >= 0, got {num_redundant}")
  load = load_E.detach().to(torch.float64).flatten().tolist()
  replicas = [1] * num_experts
  heap = [(-load[e], e) for e in range(num_experts)]
  heapq.heapify(heap)
  for _ in range(num_redundant):
    if not heap:
      raise ValueError(
          f"{num_redundant} redundant slots exceed one replica per expert"
          f" per EP rank ({num_experts} experts, ep={ep})"
      )
    _, e = heapq.heappop(heap)
    replicas[e] += 1
    if replicas[e] < ep:
      heapq.heappush(heap, (-load[e] / replicas[e], e))

  items = [
      (load[e] / replicas[e], e)
      for e in range(num_experts)
      for _ in range(replicas[e])
  ]
  items.sort(key=lambda it: (-it[0], it[1]))
  free = [per_rank] * ep
  holds: list[set[int]] = [set() for _ in range(ep)]
  # Heap of (rank load, rank) over ranks with free slots.
  rank_heap = [(0.0, r) for r in range(ep)]
  slot_expert, slot_rank = [], []
  for weight, e in items:
    skipped = []
    while rank_heap and e in holds[rank_heap[0][1]]:
      skipped.append(heapq.heappop(rank_heap))
    if rank_heap:
      rank_load, r = heapq.heappop(rank_heap)
    else:  # Every rank with room holds e already.
      rank_load, r = skipped.pop(0)
    for entry in skipped:
      heapq.heappush(rank_heap, entry)
    free[r] -= 1
    holds[r].add(e)
    if free[r] > 0:
      heapq.heappush(rank_heap, (rank_load + weight, r))
    slot_expert.append(e)
    slot_rank.append(r)
  return ReplicatedPlacement(
      replicas_E=torch.tensor(replicas, dtype=torch.int64),
      slot_expert=torch.tensor(slot_expert, dtype=torch.int64),
      slot_rank=torch.tensor(slot_rank, dtype=torch.int64),
  )


def rank_loads(
    load_E: torch.Tensor,
    placement: torch.Tensor | ReplicatedPlacement,
    ep: int,
) -> torch.Tensor:
  """Float64 ``[ep]`` routes each EP rank receives under ``placement``.

  ``placement`` is an ``[E]`` rank per expert, or a ``ReplicatedPlacement``
  whose experts split their routes evenly over their replicas.
  """
  load = load_E.detach().to(torch.float64).flatten()
  if isinstance(placement, ReplicatedPlacement):
    weight = load[placement.slot_expert] / placement.replicas_E[
        placement.slot_expert
    ].to(torch.float64)
    return torch.zeros(ep, dtype=torch.float64).index_add_(
        0, placement.slot_rank, weight
    )
  return torch.zeros(ep, dtype=torch.float64).index_add_(0, placement, load)


def imbalance(loads: torch.Tensor) -> float:
  """Busiest over mean load (1.0 when balanced or empty).

  For EP routes this is the capacity factor the busiest rank needs.
  """
  mean = float(loads.to(torch.float64).mean())
  if mean <= 0.0:
    return 1.0
  return float(loads.max()) / mean


def top_share(load_E: torch.Tensor, fraction: float) -> float:
  """Share of the routes that the hottest ``ceil(fraction * E)`` experts get."""
  load = load_E.detach().to(torch.float64).flatten()
  total = float(load.sum())
  if total <= 0.0:
    return 0.0
  k = max(1, math.ceil(fraction * load.numel()))
  return float(torch.topk(load, k).values.sum()) / total


def _ranks(x: torch.Tensor) -> torch.Tensor:
  """Average ranks (ties share their mean rank), float64."""
  values = x.detach().to(torch.float64).flatten().tolist()
  order = sorted(range(len(values)), key=lambda i: values[i])
  ranks = [0.0] * len(values)
  n = len(values)
  i = 0
  while i < n:
    j = i
    while j + 1 < n and values[order[j + 1]] == values[order[i]]:
      j += 1
    for k in range(i, j + 1):
      ranks[order[k]] = (i + j) / 2.0
    i = j + 1
  return torch.tensor(ranks, dtype=torch.float64)


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
  """Spearman rank correlation of two per-expert loads (0.0 if constant)."""
  ra, rb = _ranks(a), _ranks(b)
  ra, rb = ra - ra.mean(), rb - rb.mean()
  denom = float(ra.norm() * rb.norm())
  if denom == 0.0:
    return 0.0
  return float((ra * rb).sum()) / denom


def topk_jaccard(a: torch.Tensor, b: torch.Tensor, fraction: float) -> float:
  """Jaccard overlap of the hottest ``ceil(fraction * E)`` experts of a and b."""
  k = max(1, math.ceil(fraction * a.numel()))
  top_a = set(torch.topk(a.detach().to(torch.float64).flatten(), k).indices.tolist())
  top_b = set(torch.topk(b.detach().to(torch.float64).flatten(), k).indices.tolist())
  return len(top_a & top_b) / len(top_a | top_b)


@dataclass
class LayerLoadSummary:
  """Load metrics of one MoE layer in one step.

  Imbalances are busiest-rank over mean-rank routes (the capacity factor the
  busiest rank needs), for one EP group's histogram.

  - ``hottest_x_ep``: the hottest expert's routes over a rank's balanced
    share. Above 1, no permutation can balance the layer and only
    replication can.
  - ``top_share``: routes share of the hottest 1/5/10% of experts.
  - ``contiguous`` / ``strided``: today's layout and ``e % ep``.
  - ``balanced_oracle``: ``balanced_placement`` solved on this step's own
    counts (the best any permutation can do).
  - ``balanced_stale``: solved on the tracker's EMA of earlier steps and
    applied to this step (what periodic re-placement would see); ``None``
    before there is history.
  - ``replicated_oracle``: ``replicated_placement`` with ``num_redundant``
    extra slots on this step's counts; ``None`` without redundant slots.
  """

  hottest_x_ep: float
  top_share: dict[float, float]
  contiguous: float
  strided: float
  balanced_oracle: float
  balanced_stale: float | None = None
  replicated_oracle: float | None = None


def summarize_layer(
    load_E: torch.Tensor,
    ep: int,
    *,
    reference_load_E: torch.Tensor | None = None,
    num_redundant: int = 0,
    top_fractions: tuple[float, ...] = (0.01, 0.05, 0.10),
) -> LayerLoadSummary:
  """``LayerLoadSummary`` of one layer's per-expert routes at EP size ``ep``.

  ``reference_load_E`` (e.g. an EMA of earlier steps) is what the stale
  balanced placement is solved on.
  """
  num_experts = load_E.numel()
  load = load_E.detach().to(torch.float64).flatten()
  total = float(load.sum())
  hottest_x_ep = float(load.max()) * ep / total if total > 0 else 0.0
  stale = None
  if reference_load_E is not None:
    stale = imbalance(
        rank_loads(load, balanced_placement(reference_load_E, ep), ep)
    )
  replicated = None
  if num_redundant > 0:
    replicated = imbalance(
        rank_loads(load, replicated_placement(load, ep, num_redundant), ep)
    )
  return LayerLoadSummary(
      hottest_x_ep=hottest_x_ep,
      top_share={f: top_share(load, f) for f in top_fractions},
      contiguous=imbalance(
          rank_loads(load, contiguous_placement(num_experts, ep), ep)
      ),
      strided=imbalance(
          rank_loads(load, strided_placement(num_experts, ep), ep)
      ),
      balanced_oracle=imbalance(
          rank_loads(load, balanced_placement(load, ep), ep)
      ),
      balanced_stale=stale,
      replicated_oracle=replicated,
  )


def _median(values: list[float]) -> float:
  return float(torch.tensor(values, dtype=torch.float64).median())


@dataclass
class ExpertLoadTracker:
  """Summarizes a stream of per-step ``[L, E]`` per-expert route histograms.

  ``update(group_LE, global_LE)`` takes one step's histogram of one EP group
  (what that group's ranks process; it sets the step's imbalance) and of the
  whole job (what placement decisions would use), and returns per-layer
  summaries plus a one-line digest. The EMA of the global histograms (decay
  ``ema_decay`` per update) is the reference the stale balanced placement is
  solved on, and persistence compares each global histogram with the
  previous update's.
  """

  ep: int
  num_redundant: int = 0
  ema_decay: float = 0.9
  top_fractions: tuple[float, ...] = (0.01, 0.05, 0.10)
  jaccard_fraction: float = 0.05
  ema_LE: torch.Tensor | None = field(default=None, init=False)
  prev_LE: torch.Tensor | None = field(default=None, init=False)

  def update(
      self, group_LE: torch.Tensor, global_LE: torch.Tensor | None = None
  ) -> tuple[list[LayerLoadSummary], dict[str, float]]:
    """Summaries of this step's layers and their digest (see ``digest``)."""
    group_LE = group_LE.detach().to(torch.float64).cpu()
    global_LE = (
        group_LE if global_LE is None else global_LE.detach().to(torch.float64).cpu()
    )
    if group_LE.shape != global_LE.shape or group_LE.ndim != 2:
      raise ValueError(
          f"expected matching [L, E] histograms, got {tuple(group_LE.shape)}"
          f" and {tuple(global_LE.shape)}"
      )
    summaries = [
        summarize_layer(
            group_LE[layer],
            self.ep,
            reference_load_E=(
                self.ema_LE[layer] if self.ema_LE is not None else None
            ),
            num_redundant=self.num_redundant,
            top_fractions=self.top_fractions,
        )
        for layer in range(group_LE.shape[0])
    ]
    digest = self.digest(summaries)
    if self.prev_LE is not None:
      rho = [spearman(global_LE[l], self.prev_LE[l]) for l in range(len(summaries))]
      jac = [
          topk_jaccard(global_LE[l], self.prev_LE[l], self.jaccard_fraction)
          for l in range(len(summaries))
      ]
      digest["spearman_prev_median"] = _median(rho)
      digest["spearman_prev_min"] = min(rho)
      digest["top_jaccard_prev_median"] = _median(jac)
    self.prev_LE = global_LE
    # Normalize each layer to route shares so steps of different token counts
    # weigh the same in the EMA.
    shares_LE = global_LE / global_LE.sum(dim=1, keepdim=True).clamp_min(1.0)
    self.ema_LE = (
        shares_LE
        if self.ema_LE is None
        else self.ema_decay * self.ema_LE + (1.0 - self.ema_decay) * shares_LE
    )
    return summaries, digest

  @staticmethod
  def digest(summaries: list[LayerLoadSummary]) -> dict[str, float]:
    """Max and median over layers of each imbalance, plus concentration."""
    out: dict[str, float] = {}
    for name in ("contiguous", "strided", "balanced_oracle", "balanced_stale",
                 "replicated_oracle", "hottest_x_ep"):
      values = [getattr(s, name) for s in summaries]
      if not values or any(v is None for v in values):
        continue
      out[f"{name}_max"] = max(values)
      out[f"{name}_median"] = _median(values)
    if summaries:
      for frac in summaries[0].top_share:
        out[f"top{frac:g}_share_median"] = _median(
            [s.top_share[frac] for s in summaries]
        )
      out["layers_hottest_over_rank_share"] = float(
          sum(s.hottest_x_ep > 1.0 for s in summaries)
      )
    return out
