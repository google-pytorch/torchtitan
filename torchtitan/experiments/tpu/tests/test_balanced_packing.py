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

"""Unit tests for Splash-attention load-balanced sequence packing."""

from __future__ import annotations

from absl.testing import absltest
import grain.python as grain
import numpy as np

from torchtitan.components.data.dataset import TextSequence
from torchtitan.experiments.tpu.components import balanced_packing as bp


def _make_seq(doc_lengths: list[int], token_val: int) -> TextSequence:
  pos = np.concatenate([np.arange(L, dtype=np.int64) for L in doc_lengths])
  n = len(pos)
  return TextSequence(
      input_ids=np.full(n, token_val, dtype=np.int64),
      labels=np.full(n, token_val + 1, dtype=np.int64),
      positions=pos,
      padding_mask=np.zeros(n, dtype=np.bool_),
  )


class BalancedPackingTest(absltest.TestCase):

  def test_splash_active_tile_counts_dense_vs_short_docs(self) -> None:
    # Single 4096-token document: all causal tiles active (10 FWD, 20 BWD).
    dense_pos = np.arange(4096, dtype=np.int64)
    self.assertEqual(bp.splash_active_tile_counts(dense_pos), (10, 20))
    self.assertEqual(bp.splash_row_cost(dense_pos), 5 * 10 + 2 * 20)

    # Eight 512-token documents: only diagonal 1024x1024 / 1024x512 tiles active.
    short_pos = np.concatenate([np.arange(512, dtype=np.int64)] * 8)
    self.assertEqual(bp.splash_active_tile_counts(short_pos), (4, 8))
    self.assertEqual(bp.splash_row_cost(short_pos), 5 * 4 + 2 * 8)

  def test_splash_active_tile_counts_non_divisible_fallback(self) -> None:
    pos = np.concatenate([np.arange(30, dtype=np.int64), np.arange(20, dtype=np.int64)])
    fwd, bwd = bp.splash_active_tile_counts(pos)
    self.assertEqual(fwd, 30 * 30 + 20 * 20)
    self.assertEqual(bwd, 30 * 30 + 20 * 20)

  def test_partition_lpt_batches_equalizes_batch_and_microbatch_loads(self) -> None:
    # 32 rows: half heavy (cost 90), half light (cost 36) -> 4 batches of 8.
    costs = [90] * 16 + [36] * 16
    bins = bp.partition_lpt_batches(costs, rows_per_batch=8, microbatches_per_batch=2)
    self.assertLen(bins, 4)
    seen = []
    for batch in bins:
      self.assertLen(batch, 8)
      seen.extend(batch)
      self.assertEqual(sum(costs[i] for i in batch), 4 * 90 + 4 * 36)
      # Strided split (layer_stack.py unflatten(0, (-1, 2, seq_len))): 0::2 vs 1::2.
      self.assertEqual(
          sum(costs[i] for i in batch[0::2]),
          sum(costs[i] for i in batch[1::2]),
      )
      # Contiguous half split (chunk(2)): :4 vs 4:.
      self.assertEqual(
          sum(costs[i] for i in batch[:4]),
          sum(costs[i] for i in batch[4:]),
      )
    self.assertEqual(sorted(seen), list(range(32)))

  def test_partition_lpt_interleaved_non_binary_costs(self) -> None:
    # Distinct costs: verify strided 0::2 vs 1::2 gets exact LPT balance
    # (not systematic even >= odd skew).
    costs = [90, 82, 74, 66, 58, 50, 42, 36]
    bins = bp.partition_lpt_batches(costs, rows_per_batch=8, microbatches_per_batch=2)
    self.assertLen(bins, 1)
    batch = bins[0]
    even_load = sum(costs[i] for i in batch[0::2])
    odd_load = sum(costs[i] for i in batch[1::2])
    self.assertLessEqual(abs(even_load - odd_load), 2)

  def test_iterator_preserves_exact_rows_and_total_tile_cost(self) -> None:
    # 32 distinct rows: 16 dense 4096-doc rows + 16 short-doc rows (exact multiset).
    rows = [
        _make_seq([4096], i) if i % 2 == 0 else _make_seq([512] * 8, i)
        for i in range(32)
    ]
    parent = grain.MapDataset.source(rows).to_iter_dataset()
    ds = bp._BalancedAttentionBatchIterDataset(
        parent,
        rows_per_batch=8,
        window_rows=32,
        block_q=1024,
        block_kv_fwd=1024,
        block_kv_bwd=512,
        microbatches_per_batch=2,
        seed=42,
    )
    batches = list(ds)
    self.assertLen(batches, 4)
    emitted_ids = []
    for b in batches:
      self.assertEqual(len(b.input_ids), 8 * 4096)
      # Every 4096-token row boundary starts at position 0.
      self.assertTrue(np.all(b.positions.reshape(8, 4096)[:, 0] == 0))
      # Each batch must have exact balanced cost = 4*90 + 4*36 = 504.
      row_costs = [
          bp.splash_row_cost(b.positions[k * 4096 : (k + 1) * 4096])
          for k in range(8)
      ]
      self.assertEqual(sum(row_costs), 504)
      self.assertEqual(sum(row_costs[0::2]), sum(row_costs[1::2]))
      self.assertEqual(sum(row_costs[:4]), sum(row_costs[4:]))
      emitted_ids.extend(int(b.input_ids[k * 4096]) for k in range(8))
    # Exact bijection: every input row appears once, zero drops/duplicates.
    self.assertEqual(sorted(emitted_ids), list(range(32)))

  def test_iterator_checkpoint_resume_matches_uninterrupted(self) -> None:
    rows = [
        _make_seq([4096], i) if i % 3 == 0 else _make_seq([512] * 8, i)
        for i in range(64)
    ]
    parent_a = grain.MapDataset.source(rows).to_iter_dataset()
    parent_b = grain.MapDataset.source(rows).to_iter_dataset()
    kwargs = dict(
        rows_per_batch=8,
        window_rows=32,
        block_q=1024,
        block_kv_fwd=1024,
        block_kv_bwd=512,
        microbatches_per_batch=2,
        seed=123,
    )
    it_a = iter(bp._BalancedAttentionBatchIterDataset(parent_a, **kwargs))
    all_a = list(it_a)
    self.assertLen(all_a, 8)

    # Stop mid-window (after 2 of 4 batches in window 0), save state, resume!
    it_b = iter(bp._BalancedAttentionBatchIterDataset(parent_b, **kwargs))
    prefix = [next(it_b), next(it_b)]
    state = it_b.get_state()

    parent_c = grain.MapDataset.source(rows).to_iter_dataset()
    it_c = iter(bp._BalancedAttentionBatchIterDataset(parent_c, **kwargs))
    it_c.set_state(state)
    suffix = list(it_c)
    resumed = prefix + suffix
    self.assertLen(resumed, len(all_a))
    for exp, got in zip(all_a, resumed):
      np.testing.assert_array_equal(exp.input_ids, got.input_ids)
      np.testing.assert_array_equal(exp.positions, got.positions)

  def test_iterator_checkpoint_resume_at_window_boundary(self) -> None:
    rows = [
        _make_seq([4096], i) if i % 2 == 0 else _make_seq([512] * 8, i)
        for i in range(64)
    ]
    kwargs = dict(
        rows_per_batch=8,
        window_rows=32,
        block_q=1024,
        block_kv_fwd=1024,
        block_kv_bwd=512,
        microbatches_per_batch=2,
        seed=99,
    )
    all_a = list(
        bp._BalancedAttentionBatchIterDataset(
            grain.MapDataset.source(rows).to_iter_dataset(), **kwargs
        )
    )
    it_b = iter(
        bp._BalancedAttentionBatchIterDataset(
            grain.MapDataset.source(rows).to_iter_dataset(), **kwargs
        )
    )
    # Consume entire window 0 (4 batches) so batch_offset == len(pending_batches).
    prefix = [next(it_b) for _ in range(4)]
    state = it_b.get_state()
    self.assertFalse(state["in_window"])
    it_c = iter(
        bp._BalancedAttentionBatchIterDataset(
            grain.MapDataset.source(rows).to_iter_dataset(), **kwargs
        )
    )
    it_c.set_state(state)
    resumed = prefix + list(it_c)
    self.assertLen(resumed, len(all_a))
    for exp, got in zip(all_a, resumed):
      np.testing.assert_array_equal(exp.input_ids, got.input_ids)
      np.testing.assert_array_equal(exp.positions, got.positions)

  def test_config_validation_rejects_invalid_args(self) -> None:
    from torchtitan.experiments.tpu.components.datasets import TPUGrainDataLoader

    with self.assertRaisesRegex(ValueError, "non-negative"):
      TPUGrainDataLoader.Config(balance_attention_window=-1)
    with self.assertRaisesRegex(ValueError, "positive"):
      TPUGrainDataLoader.Config(balance_attention_microbatches=0)

  def test_single_row_microbatch_warns_and_returns_unbalanced(self) -> None:
    from torchtitan.components.tokenizer import HuggingFaceTokenizer
    from torchtitan.experiments.tpu.components.datasets import TPUGrainDataLoader

    tokenizer = HuggingFaceTokenizer(tokenizer_path="tests/assets/tokenizer")
    unbal = TPUGrainDataLoader.Config(
        dataset="c4_test", shuffle=False, seed=42, balance_attention_window=0
    ).build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=tokenizer,
        max_context_length=128,
        num_tokens_per_microbatch=128,
    )
    try:
      with self.assertLogs(
          "torchtitan.experiments.tpu.components.balanced_packing",
          level="WARNING",
      ) as logs:
        bal = TPUGrainDataLoader.Config(
            dataset="c4_test",
            shuffle=False,
            seed=42,
            balance_attention_window=16,
        ).build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=tokenizer,
            max_context_length=128,
            num_tokens_per_microbatch=128,
        )
      try:
        self.assertIn("has no effect", "\n".join(logs.output))
        np.testing.assert_array_equal(
            next(iter(unbal)).input.numpy(),
            next(iter(bal)).input.numpy(),
        )
      finally:
        bal.close()
    finally:
      unbal.close()


if __name__ == "__main__":
  absltest.main()
