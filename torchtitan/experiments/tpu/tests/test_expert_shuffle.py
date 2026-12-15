# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for dynamic EP expert shuffling (`expert_shuffle.py`)."""

from absl.testing import absltest, parameterized
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from torchtitan.experiments.tpu.components.expert_parallel import (
    use_expert_parallel,
)
from torchtitan.experiments.tpu.components.expert_shuffle import (
    inverse_permutation,
    local_slot_routing,
    lpt_expert_permutation,
    next_expert_permutation,
    remap_group_sizes,
    remap_selected_experts,
    validate_expert_permutations,
)
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
)
from torchtitan.models.common.moe import GroupedExperts, RoutedExperts


class ExpertShuffleUnitTest(parameterized.TestCase):

  @parameterized.parameters(4, 8, 16, 64, 128, 256, 512)
  def test_remap_selected_experts_matches_indexing(self, num_experts: int):
    """Bit-packed int32 lookup matches ``perm[selected_experts]`` for all E."""
    g = torch.Generator().manual_seed(num_experts)
    perm = torch.randperm(num_experts, generator=g, dtype=torch.int32)
    # Cover every expert id at least once plus random multi-dim indices.
    all_ids = torch.arange(num_experts, dtype=torch.int32)
    self.assertTrue(
        torch.equal(remap_selected_experts(all_ids, perm), perm)
    )
    for id_dtype in (torch.int32, torch.int64):
      sel = torch.randint(0, num_experts, (17, 6), generator=g, dtype=id_dtype)
      got = remap_selected_experts(sel, perm)
      want = perm[sel.to(torch.int64)].to(id_dtype)
      self.assertEqual(got.dtype, id_dtype)
      self.assertTrue(torch.equal(got, want))

  def test_remap_group_sizes_and_inverse_permutation(self):
    g = torch.Generator().manual_seed(7)
    perm = torch.randperm(16, generator=g, dtype=torch.int32)
    inv = inverse_permutation(perm)
    self.assertTrue(torch.equal(perm[inv.to(torch.int64)], torch.arange(16, dtype=torch.int32)))
    self.assertTrue(torch.equal(inv[perm.to(torch.int64)], torch.arange(16, dtype=torch.int32)))

    counts = torch.randint(0, 100, (16,), generator=g, dtype=torch.int32)
    phys = remap_group_sizes(counts, perm)
    for e in range(16):
      self.assertEqual(int(phys[int(perm[e])]), int(counts[e]))

    # 2-D batched inverse_permutation.
    perms_2d = torch.stack(
        [torch.randperm(8, generator=g, dtype=torch.int32) for _ in range(4)]
    )
    inv_2d = inverse_permutation(perms_2d)
    for row in range(4):
      self.assertTrue(
          torch.equal(
              perms_2d[row][inv_2d[row].to(torch.int64)],
              torch.arange(8, dtype=torch.int32),
          )
      )

  @parameterized.parameters((8, 2), (8, 4), (16, 4), (32, 8))
  def test_local_slot_routing_moves_every_slot_to_perm(
      self, num_experts: int, num_shards: int
  ):
    g = torch.Generator().manual_seed(num_experts * 10 + num_shards)
    perm = torch.randperm(num_experts, generator=g, dtype=torch.int32)
    local_e = num_experts // num_shards

    # Simulate ragged_all_to_all across all shards using local_slot_routing.
    logical = torch.arange(num_experts, dtype=torch.int32).reshape(
        num_shards, local_e
    )
    physical = torch.full((num_shards, local_e), -1, dtype=torch.int32)
    routings = [
        local_slot_routing(perm, shard_index=d, num_shards=num_shards)
        for d in range(num_shards)
    ]
    for src in range(num_shards):
      in_off, send_sz, out_off, recv_sz = routings[src]
      self.assertEqual(int(send_sz.sum()), local_e)
      self.assertEqual(int(recv_sz.sum()), local_e)
      for dst in range(num_shards):
        for t in range(local_e):
          upd = dst * local_e + t
          sz = int(send_sz[upd])
          # Sender's send_sizes for dst must match dst's recv_sizes from src.
          self.assertEqual(sz, int(routings[dst][3][src * local_e + t]))
          if sz > 0:
            self.assertEqual(sz, 1)
            physical[dst, int(out_off[upd])] = logical[src, int(in_off[upd])]

    # Every physical slot p must hold logical expert argsort(perm)[p].
    inv = inverse_permutation(perm)
    self.assertTrue(torch.equal(physical.reshape(-1), inv))

  def test_lpt_expert_permutation_balances_skewed_loads(self):
    # 8 experts, 4 shards (2 experts/shard). Experts 0 and 1 are both hot on
    # shard 0 (1000 + 900 = 1900 vs 10 on other shards).
    loads = torch.tensor([1000, 900, 800, 700, 10, 20, 30, 40], dtype=torch.int32)
    perm = lpt_expert_permutation(loads, num_shards=4)
    validate_expert_permutations(perm, num_experts=8)

    # Check physical shard loads: LPT pairs (1000+10, 900+20, 800+30, 700+40).
    phys_loads = remap_group_sizes(loads, perm).reshape(4, 2).sum(dim=1)
    self.assertEqual(int(phys_loads.max()), 1010)
    self.assertEqual(int(phys_loads.min()), 740)

    # Batched 2-D [L, E] input.
    loads_2d = torch.stack([loads, loads.flip(0)], dim=0)
    perms_2d = lpt_expert_permutation(loads_2d, num_shards=4)
    validate_expert_permutations(perms_2d, num_experts=8, num_layers=2)
    self.assertTrue(torch.equal(perms_2d[0], perm))

    self.assertIsNone(next_expert_permutation("none", loads, num_shards=4))
    self.assertTrue(
        torch.equal(
            next_expert_permutation("lpt", loads, num_shards=4), perm
        )
    )
    with self.assertRaisesRegex(ValueError, "Unknown expert_permutation"):
      next_expert_permutation("bogus", loads, num_shards=4)

  def test_validate_expert_permutations_rejects_invalid(self):
    with self.assertRaisesRegex(ValueError, "rank 1"):
      validate_expert_permutations(torch.zeros(2, 4, dtype=torch.int32), num_experts=4)
    with self.assertRaisesRegex(ValueError, "last dim"):
      validate_expert_permutations(torch.arange(3, dtype=torch.int32), num_experts=4)
    with self.assertRaisesRegex(ValueError, "integer"):
      validate_expert_permutations(torch.arange(4, dtype=torch.float32), num_experts=4)
    with self.assertRaisesRegex(ValueError, "not a permutation"):
      validate_expert_permutations(
          torch.tensor([0, 0, 2, 3], dtype=torch.int32), num_experts=4
      )

  def test_make_fx_traces_shuffle_helpers_cleanly(self):
    perm = torch.tensor([3, 1, 0, 2, 7, 5, 4, 6], dtype=torch.int32)
    sel = torch.tensor([[0, 7], [3, 4]], dtype=torch.int32)
    counts = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32)
    shard_idx = torch.tensor([1], dtype=torch.long)

    def fn(p, s, c, idx):
      rs = remap_selected_experts(s, p)
      rc = remap_group_sizes(c, p)
      rt = local_slot_routing(p, shard_index=idx, num_shards=2)
      return rs, rc, *rt

    gm = make_fx(fn)(perm, sel, counts, shard_idx)
    got = gm(perm, sel, counts, shard_idx)
    want = fn(perm, sel, counts, shard_idx)
    for g, w in zip(got, want, strict=True):
      self.assertTrue(torch.equal(g, w))

  @parameterized.parameters((None, "none"), ("none", "none"), ("lpt", "lpt"))
  def test_use_expert_parallel_plumbs_expert_permutation(
      self, override, expected
  ):
    from dataclasses import dataclass
    from torchtitan.config import Configurable

    @dataclass(kw_only=True, slots=True)
    class _ModelCfg(Configurable.Config):
      routed: RoutedExperts.Config

    cfg = _ModelCfg(
        routed=RoutedExperts.Config(
            inner_experts=GroupedExperts.Config(dim=8, hidden_dim=12, num_experts=4),
            token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                num_experts=4, top_k=2
            ),
        )
    )
    use_expert_parallel(cfg, ep_degree=2, expert_permutation=override)
    self.assertIsInstance(cfg.routed, TpuRoutedExperts.Config)
    self.assertEqual(cfg.routed.expert_permutation, expected)
    routed = cfg.routed.build()
    self.assertEqual(routed.expert_permutation, expected)
    # `_expert_perm_E` is registered in `parallelize()` (after `state_shardings`
    # validation), not `__init__()`, matching `_ep_local_rank`.
    self.assertNotIn("_expert_perm_E", routed._buffers)


if __name__ == "__main__":
  absltest.main()
