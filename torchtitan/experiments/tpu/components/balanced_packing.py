# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local Splash-attention load-balanced sequence packing for TPU training.

Document-masked Splash attention (``mla_splash``) skips causal tiles whose query
and key blocks share no document segment. When each DP rank independently draws
variable-length packed sequences, the slowest rank out of 512+ sets every
layer's collective barrier.

``BalancedAttentionPackingConfig`` packs documents into ``max_context_length``
rows via Grain's ``ConcatThenSplitIterDataset``, buffers a local window of
``window_rows`` rows on each rank (zero cross-rank communication, zero token or
document dropping), scores each row by its exact causal+document active Splash
tile count, and runs Longest Processing Time (LPT) bin-packing to equalize
per-step (and per-microbatch) attention cost.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
import logging
import math
from typing import Any

import grain.python as grain
import numpy as np

from torchtitan.components.data.dataset import DatasetConfig, TextSequence
from torchtitan.components.data.packing import (
    _packing_output_is_full,
    _packing_output_to_text_sequence,
    _text_sequence_to_packing_input,
)
from torchtitan.components.data.types import DatasetBuildContext, DatasetIterationPolicy

logger = logging.getLogger(__name__)

# Weight ratio matching TPU7x mla_splash latency for 2x FWD (fwd + bwd remat)
# plus 1x BWD: (2 * 12.67/40) / (20.21/80) = 2.508 ~= 5 / 2.
_FWD_TILE_WEIGHT = 5
_BWD_TILE_WEIGHT = 2
_RNG_STRIDE = 0x9E3779B97F4A7C15


def splash_active_tile_counts(
    positions: np.ndarray,
    *,
    block_q: int = 1024,
    block_kv_fwd: int = 1024,
    block_kv_bwd: int = 512,
) -> tuple[int, int]:
  """Counts causal+document active Splash tiles for one ``[S]`` packed row.

  Mirrors ``mla_splash._schedule`` block-range overlap checks on ``segment_ids``
  derived from ``positions == 0``. Falls back to exact per-document squared
  token counts (scaled to integer units) if ``S`` is not divisible by the tile
  sizes (e.g. small debug configs).
  """
  pos = np.asarray(positions)
  seq_len = int(pos.shape[0])
  if seq_len == 0:
    return (0, 0)
  seg = np.cumsum(pos == 0, dtype=np.int32) - 1
  if (
      seq_len % block_q != 0
      or seq_len % block_kv_fwd != 0
      or seq_len % block_kv_bwd != 0
  ):
    _, counts = np.unique(seg, return_counts=True)
    quad = int(np.sum(counts.astype(np.int64) ** 2))
    return (quad, quad)

  nq = seq_len // block_q
  q_blocks = seg.reshape(nq, block_q)
  qmin = q_blocks.min(axis=-1)[:, None]
  qmax = q_blocks.max(axis=-1)[:, None]
  qi = np.arange(nq, dtype=np.int32)[:, None]

  def _count_for_kv(block_kv: int) -> int:
    nk = seq_len // block_kv
    k_blocks = seg.reshape(nk, block_kv)
    kmin = k_blocks.min(axis=-1)[None, :]
    kmax = k_blocks.max(axis=-1)[None, :]
    kj = np.arange(nk, dtype=np.int32)[None, :]
    causal = kj * block_kv <= qi * block_q + block_q - 1
    overlap = (qmin <= kmax) & (kmin <= qmax)
    return int(np.sum(causal & overlap))

  return (_count_for_kv(block_kv_fwd), _count_for_kv(block_kv_bwd))


def splash_row_cost(
    positions: np.ndarray,
    *,
    block_q: int = 1024,
    block_kv_fwd: int = 1024,
    block_kv_bwd: int = 512,
) -> int:
  """Returns weighted Splash attention cost for one packed ``[S]`` row."""
  fwd, bwd = splash_active_tile_counts(
      positions,
      block_q=block_q,
      block_kv_fwd=block_kv_fwd,
      block_kv_bwd=block_kv_bwd,
  )
  return _FWD_TILE_WEIGHT * fwd + _BWD_TILE_WEIGHT * bwd


def partition_lpt_batches(
    costs: Sequence[int],
    *,
    rows_per_batch: int,
    microbatches_per_batch: int = 2,
) -> list[list[int]]:
  """Partitions row indices into fixed-size cost-balanced batches via LPT.

  Assigns rows in descending cost order to the lightest bin with spare capacity,
  preserving exact bin size ``rows_per_batch`` (for full multiples). When
  ``microbatches_per_batch > 1`` evenly divides ``rows_per_batch``, interleaves
  LPT sub-bins so the trainer's strided ``0::2``/``1::2`` microbatch split
  receives the exact LPT sub-bins.
  """
  if rows_per_batch <= 0:
    raise ValueError(f"rows_per_batch must be positive, got {rows_per_batch}")
  n = len(costs)
  if n == 0:
    return []
  num_batches = math.ceil(n / rows_per_batch)
  bins: list[list[int]] = [[] for _ in range(num_batches)]
  loads = [0] * num_batches
  for idx in sorted(range(n), key=lambda i: (-costs[i], i)):
    best = min(
        (b for b in range(num_batches) if len(bins[b]) < rows_per_batch),
        key=lambda b: (loads[b], len(bins[b]), b),
    )
    bins[best].append(idx)
    loads[best] += costs[idx]

  if (
      microbatches_per_batch > 1
      and rows_per_batch % microbatches_per_batch == 0
  ):
    mb_size = rows_per_batch // microbatches_per_batch
    for b_idx, batch in enumerate(bins):
      if len(batch) != rows_per_batch:
        continue
      sub_bins: list[list[int]] = [[] for _ in range(microbatches_per_batch)]
      sub_loads = [0] * microbatches_per_batch
      for idx in sorted(batch, key=lambda i: (-costs[i], i)):
        best_mb = min(
            (m for m in range(microbatches_per_batch) if len(sub_bins[m]) < mb_size),
            key=lambda m: (sub_loads[m], len(sub_bins[m]), m),
        )
        sub_bins[best_mb].append(idx)
        sub_loads[best_mb] += costs[idx]
      # Order each sub-bin from extremes inward (heaviest, lightest, ...) and
      # interleave across microbatches so strided splits (layer_stack.py
      # unflatten(0, (-1, 2, seq_len)) -> rows 0::2 vs 1::2) receive exact LPT
      # sub-bins and contiguous splits (chunk(2)) stay approximately balanced.
      pair_order: list[int] = []
      lo, hi = 0, mb_size - 1
      while lo <= hi:
        pair_order.append(lo)
        if lo != hi:
          pair_order.append(hi)
        lo += 1
        hi -= 1
      bins[b_idx] = [sb[k] for k in pair_order for sb in sub_bins]

  return bins


def _concat_text_sequences(rows: Sequence[TextSequence]) -> TextSequence:
  """Concatenates packed fixed-length ``TextSequence`` rows into one batch."""
  if len(rows) == 1:
    return rows[0]
  positions_list = [r.positions for r in rows]
  padding_list = [r.padding_mask for r in rows]
  return TextSequence(
      input_ids=np.concatenate([np.asarray(r.input_ids) for r in rows]),
      labels=np.concatenate([np.asarray(r.labels) for r in rows]),
      positions=(
          None
          if any(p is None for p in positions_list)
          else np.concatenate([np.asarray(p) for p in positions_list])
      ),
      padding_mask=(
          None
          if any(m is None for m in padding_list)
          else np.concatenate([np.asarray(m) for m in padding_list])
      ),
  )


class _BalancedAttentionBatchIterDataset(grain.IterDataset):
  """Buffers packed ``max_context_length`` rows and emits balanced batches."""

  def __init__(
      self,
      parent: grain.IterDataset,
      *,
      rows_per_batch: int,
      window_rows: int,
      block_q: int,
      block_kv_fwd: int,
      block_kv_bwd: int,
      microbatches_per_batch: int,
      seed: int,
  ) -> None:
    super().__init__(parent)
    self._rows_per_batch = rows_per_batch
    self._window_rows = window_rows
    self._block_q = block_q
    self._block_kv_fwd = block_kv_fwd
    self._block_kv_bwd = block_kv_bwd
    self._microbatches_per_batch = microbatches_per_batch
    self._seed = seed

  def __iter__(self) -> grain.DatasetIterator:
    return _BalancedAttentionBatchIterator(
        iter(self._parent),
        rows_per_batch=self._rows_per_batch,
        window_rows=self._window_rows,
        block_q=self._block_q,
        block_kv_fwd=self._block_kv_fwd,
        block_kv_bwd=self._block_kv_bwd,
        microbatches_per_batch=self._microbatches_per_batch,
        seed=self._seed,
    )


class _BalancedAttentionBatchIterator(grain.DatasetIterator):
  """Checkpointable windowed LPT batcher over packed fixed-length sequences."""

  def __init__(
      self,
      parent: grain.DatasetIterator,
      *,
      rows_per_batch: int,
      window_rows: int,
      block_q: int,
      block_kv_fwd: int,
      block_kv_bwd: int,
      microbatches_per_batch: int,
      seed: int,
  ) -> None:
    super().__init__(parent)
    self._rows_per_batch = rows_per_batch
    self._window_rows = max(
        rows_per_batch,
        ((window_rows + rows_per_batch - 1) // rows_per_batch) * rows_per_batch,
    )
    self._block_q = block_q
    self._block_kv_fwd = block_kv_fwd
    self._block_kv_bwd = block_kv_bwd
    self._microbatches_per_batch = microbatches_per_batch
    self._seed = seed
    self._window_index = 0
    self._window_parent_state: dict[str, Any] | None = None
    self._pending_batches: list[TextSequence] = []
    self._batch_offset = 0
    self._exhausted = False

  def _refill_window(self) -> None:
    self._window_parent_state = self._parent.get_state()
    rows: list[TextSequence] = []
    while len(rows) < self._window_rows:
      try:
        rows.append(next(self._parent))
      except StopIteration:
        self._exhausted = True
        break
    if not rows:
      self._pending_batches = []
      self._batch_offset = 0
      return

    # Drop incomplete trailing batch on finite exhaustion so every emitted batch
    # has exact length rows_per_batch * max_context_length.
    usable = (len(rows) // self._rows_per_batch) * self._rows_per_batch
    if usable == 0:
      self._pending_batches = []
      self._batch_offset = 0
      return
    rows = rows[:usable]

    costs = [
        splash_row_cost(
            np.arange(len(r.input_ids), dtype=np.int64)
            if r.positions is None
            else np.asarray(r.positions),
            block_q=self._block_q,
            block_kv_fwd=self._block_kv_fwd,
            block_kv_bwd=self._block_kv_bwd,
        )
        for r in rows
    ]
    bins = partition_lpt_batches(
        costs,
        rows_per_batch=self._rows_per_batch,
        microbatches_per_batch=self._microbatches_per_batch,
    )
    # Shuffle bin emission order deterministically so step k does not always
    # draw bin 0 (which receives the single heaviest row in LPT).
    rng_seed = (self._seed + self._window_index * _RNG_STRIDE) & ((1 << 64) - 1)
    rng = np.random.default_rng(rng_seed)
    order = rng.permutation(len(bins))
    self._pending_batches = [
        _concat_text_sequences([rows[i] for i in bins[int(b_idx)]])
        for b_idx in order
    ]
    self._batch_offset = 0
    self._window_index += 1

  def __next__(self) -> TextSequence:
    self._assert_not_closed()
    while self._batch_offset >= len(self._pending_batches):
      if self._exhausted:
        raise StopIteration
      self._refill_window()
      if not self._pending_batches:
        raise StopIteration
    batch = self._pending_batches[self._batch_offset]
    self._batch_offset += 1
    return batch

  def get_state(self) -> dict[str, Any]:
    if self._batch_offset >= len(self._pending_batches):
      return {
          "parent": self._parent.get_state(),
          "window_index": self._window_index,
          "batch_offset": 0,
          "in_window": False,
          "exhausted": self._exhausted,
      }
    assert self._window_parent_state is not None
    return {
        "parent": self._window_parent_state,
        "window_index": self._window_index - 1,
        "batch_offset": self._batch_offset,
        "in_window": True,
        "exhausted": False,
    }

  def set_state(self, state: dict[str, Any]) -> None:
    self._parent.set_state(state["parent"])
    self._window_index = int(state["window_index"])
    self._window_parent_state = None
    self._pending_batches = []
    self._batch_offset = 0
    self._exhausted = bool(state["exhausted"])
    if state["in_window"]:
      self._refill_window()
      self._batch_offset = int(state["batch_offset"])


@dataclass(frozen=True, kw_only=True, slots=True)
class BalancedAttentionPackingConfig:
  """Packs documents into ``max_context_length`` rows and LPT-balances batches.

  Drop-in replacement for ``ConcatThenSplitPackingConfig`` when
  ``num_tokens_per_microbatch`` is a multiple of ``max_context_length``. Preserves
  every packed sequence verbatim (zero dropping, zero truncation) while reducing
  cross-rank Splash attention straggler variance.
  """

  dataset: DatasetConfig
  window_rows: int = 256
  block_q: int = 1024
  block_kv_fwd: int = 1024
  block_kv_bwd: int = 512
  microbatches_per_batch: int = 2

  def __post_init__(self) -> None:
    if self.window_rows <= 0:
      raise ValueError(f"window_rows must be positive, got {self.window_rows}")
    if self.microbatches_per_batch <= 0:
      raise ValueError(
          f"microbatches_per_batch must be positive, got {self.microbatches_per_batch}"
      )

  def build(
      self,
      *,
      context: DatasetBuildContext,
      dataset_iteration_policy: DatasetIterationPolicy,
  ) -> grain.IterDataset:
    if context.max_num_documents is not None:
      raise NotImplementedError(
          "BalancedAttentionPackingConfig does not support max_num_documents "
          f"(got {context.max_num_documents})"
      )
    if context.num_tokens_per_microbatch % context.max_context_length != 0:
      raise ValueError(
          "BalancedAttentionPackingConfig requires num_tokens_per_microbatch "
          f"({context.num_tokens_per_microbatch}) to be a multiple of "
          f"max_context_length ({context.max_context_length})"
      )
    rows_per_batch = (
        context.num_tokens_per_microbatch // context.max_context_length
    )
    dataset = self.dataset.build(
        context=context,
        dataset_iteration_policy=dataset_iteration_policy,
    )
    dataset = dataset.map(
        partial(
            _text_sequence_to_packing_input,
            max_context_length=context.max_context_length,
        )
    )
    if isinstance(dataset, grain.MapDataset):
      dataset = dataset.to_iter_dataset(read_options=context.read_options)
    dataset = grain.experimental.ConcatThenSplitIterDataset(
        dataset,
        length_struct={
            "input_ids": context.max_context_length,
            "labels": context.max_context_length,
            "positions": context.max_context_length,
            "padding_mask": context.max_context_length,
        },
    )
    dataset = dataset.filter(_packing_output_is_full)
    dataset = dataset.map(
        partial(
            _packing_output_to_text_sequence,
            max_context_length=context.max_context_length,
        )
    )
    if rows_per_batch == 1:
      logger.warning(
          "balance_attention_window=%d has no effect: each microbatch is one "
          "%d-token row, so there is nothing to balance within a microbatch.",
          self.window_rows,
          context.max_context_length,
      )
      return dataset
    seed = (
        dataset_iteration_policy.seed
        + 1_000_003 * dataset_iteration_policy.dp_rank
    )
    return _BalancedAttentionBatchIterDataset(
        dataset,
        rows_per_batch=rows_per_batch,
        window_rows=self.window_rows,
        block_q=self.block_q,
        block_kv_fwd=self.block_kv_fwd,
        block_kv_bwd=self.block_kv_bwd,
        microbatches_per_batch=self.microbatches_per_batch,
        seed=seed,
    )
