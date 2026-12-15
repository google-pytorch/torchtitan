# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the host-side EP expert placement analysis (``ep_placement``)."""

from absl.testing import absltest
from absl.testing import parameterized
import torch

from torchtitan.experiments.tpu.components import ep_placement as ep


def _zipf_load(num_experts: int, alpha: float, seed: int) -> torch.Tensor:
  gen = torch.Generator().manual_seed(seed)
  weights = 1.0 / torch.arange(1, num_experts + 1, dtype=torch.float64) ** alpha
  # A random expert order, so hot experts are not contiguous ids.
  return (weights[torch.randperm(num_experts, generator=gen)] * 1e5).round()


class PlacementTest(parameterized.TestCase):

  def test_static_placements(self):
    self.assertEqual(
        ep.contiguous_placement(8, 4).tolist(), [0, 0, 1, 1, 2, 2, 3, 3]
    )
    self.assertEqual(
        ep.strided_placement(8, 4).tolist(), [0, 1, 2, 3, 0, 1, 2, 3]
    )
    with self.assertRaisesRegex(ValueError, "do not divide"):
      ep.contiguous_placement(6, 4)

  @parameterized.parameters((64, 8, 0.8), (512, 16, 1.0), (256, 32, 1.2))
  def test_balanced_placement_fills_every_rank_and_beats_contiguous(
      self, num_experts, ep_size, alpha
  ):
    load = _zipf_load(num_experts, alpha, seed=num_experts)
    rank_of = ep.balanced_placement(load, ep_size)
    self.assertEqual(
        torch.bincount(rank_of, minlength=ep_size).tolist(),
        [num_experts // ep_size] * ep_size,
    )
    balanced = ep.imbalance(ep.rank_loads(load, rank_of, ep_size))
    contiguous = ep.imbalance(
        ep.rank_loads(load, ep.contiguous_placement(num_experts, ep_size), ep_size)
    )
    self.assertLessEqual(balanced, contiguous)
    # Never below the bound set by the hottest expert.
    hottest_bound = float(load.max()) * ep_size / float(load.sum())
    self.assertGreaterEqual(balanced, max(1.0, hottest_bound) - 1e-9)
    # Deterministic.
    self.assertTrue(torch.equal(rank_of, ep.balanced_placement(load, ep_size)))

  def test_balanced_placement_of_uniform_load_is_perfect(self):
    load = torch.full((32,), 7.0)
    loads = ep.rank_loads(load, ep.balanced_placement(load, 4), 4)
    self.assertEqual(loads.tolist(), [56.0] * 4)
    self.assertEqual(ep.imbalance(loads), 1.0)

  def test_rank_loads_conserve_routes(self):
    load = _zipf_load(64, 1.0, seed=3)
    for placement in (
        ep.contiguous_placement(64, 8),
        ep.balanced_placement(load, 8),
        ep.replicated_placement(load, 8, 8),
    ):
      self.assertAlmostEqual(
          float(ep.rank_loads(load, placement, 8).sum()), float(load.sum())
      )

  def test_replication_balances_an_expert_hotter_than_a_rank(self):
    # Expert 0 gets half of the routes: at ep=4 that is 2x a rank's share,
    # so no permutation can do better than its rank's (28 + 4) / 14.
    load = torch.tensor([28.0, 4, 4, 4, 4, 4, 4, 4])
    perm = ep.imbalance(ep.rank_loads(load, ep.balanced_placement(load, 4), 4))
    self.assertAlmostEqual(perm, 32 / 14)
    plan = ep.replicated_placement(load, 4, num_redundant=4)
    self.assertEqual(int(plan.replicas_E.sum()), 12)
    # Capped at one replica per rank; the last slot goes to the next expert.
    self.assertEqual(int(plan.replicas_E[0]), 4)
    self.assertEqual(int(plan.replicas_E[1]), 2)
    self.assertEqual(
        torch.bincount(plan.slot_rank, minlength=4).tolist(), [3, 3, 3, 3]
    )
    # Expert 0's replicas sit on distinct ranks.
    self.assertEqual(
        sorted(plan.slot_rank[plan.slot_expert == 0].tolist()), [0, 1, 2, 3]
    )
    self.assertLess(ep.imbalance(ep.rank_loads(load, plan, 4)), 15 / 14 + 1e-9)

  def test_replication_caps_replicas_at_one_per_rank(self):
    load = torch.tensor([100.0, 1, 1, 1])
    plan = ep.replicated_placement(load, 2, num_redundant=2)
    self.assertEqual(int(plan.replicas_E[0]), 2)
    with self.assertRaisesRegex(ValueError, "exceed one replica"):
      ep.replicated_placement(torch.ones(2), 2, num_redundant=4)

  def test_concentration_and_persistence(self):
    load = torch.tensor([50.0, 30, 10, 5, 3, 1, 1, 0])
    self.assertAlmostEqual(ep.top_share(load, 0.125), 0.5)
    self.assertAlmostEqual(ep.top_share(load, 0.25), 0.8)
    self.assertAlmostEqual(ep.spearman(load, load * 3 + 1), 1.0)
    self.assertAlmostEqual(ep.spearman(load, -load), -1.0)
    # Ties take their average rank.
    self.assertAlmostEqual(
        ep.spearman(torch.tensor([1.0, 1, 2]), torch.tensor([1.0, 1, 2])), 1.0
    )
    self.assertEqual(ep.spearman(torch.ones(4), load[:4]), 0.0)
    self.assertEqual(ep.topk_jaccard(load, load, 0.25), 1.0)
    shuffled = torch.tensor([0.0, 1, 1, 3, 5, 10, 30, 50])
    self.assertEqual(ep.topk_jaccard(load, shuffled, 0.25), 0.0)


class SummaryTest(absltest.TestCase):

  def test_summarize_layer(self):
    load = torch.tensor([10.0, 10, 1, 1, 1, 1, 1, 1])
    s = ep.summarize_layer(load, 2, num_redundant=2)
    self.assertAlmostEqual(s.hottest_x_ep, 10 * 2 / 26)
    self.assertAlmostEqual(s.contiguous, 22 / 13)
    self.assertAlmostEqual(s.strided, 1.0)
    self.assertAlmostEqual(s.balanced_oracle, 1.0)
    self.assertIsNone(s.balanced_stale)
    self.assertIsNotNone(s.replicated_oracle)

  def test_tracker_stale_placement_and_persistence(self):
    tracker = ep.ExpertLoadTracker(ep=4, ema_decay=0.5)
    hot_low = torch.zeros(2, 16)
    hot_low[:, :4] = 10.0
    hot_low[:, 4:] = 1.0
    _, first = tracker.update(hot_low)
    self.assertNotIn("balanced_stale_max", first)
    self.assertNotIn("spearman_prev_median", first)
    self.assertAlmostEqual(first["contiguous_max"], 40 / 13)
    self.assertAlmostEqual(first["balanced_oracle_max"], 1.0)
    # Same hot set again: the stale placement is as good as the oracle.
    _, second = tracker.update(hot_low * 2)
    self.assertAlmostEqual(second["balanced_stale_max"], 1.0)
    self.assertAlmostEqual(second["spearman_prev_median"], 1.0)
    self.assertAlmostEqual(second["top_jaccard_prev_median"], 1.0)
    # The hot set moves onto experts the stale placement put on one rank
    # (rank 0 got 0, 4, 8 and 12): it no longer fits.
    hot_new = torch.ones(2, 16)
    hot_new[:, [4, 8, 12]] = 10.0
    _, third = tracker.update(hot_new)
    self.assertAlmostEqual(third["balanced_stale_max"], 31 / (43 / 4))
    self.assertAlmostEqual(third["balanced_oracle_max"], 13 / (43 / 4))
    self.assertLess(third["spearman_prev_median"], 0.5)

  def test_tracker_group_and_global_histograms(self):
    tracker = ep.ExpertLoadTracker(ep=2)
    group = torch.tensor([[4.0, 4, 1, 1]])
    summaries, digest = tracker.update(group, global_LE=group * 8)
    self.assertLen(summaries, 1)
    self.assertAlmostEqual(digest["contiguous_max"], 1.6)
    with self.assertRaisesRegex(ValueError, "matching"):
      tracker.update(group, global_LE=torch.ones(1, 8))


if __name__ == "__main__":
  absltest.main()
