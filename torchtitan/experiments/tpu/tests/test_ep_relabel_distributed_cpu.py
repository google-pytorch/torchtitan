# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for expert relabeling (``components/ep_relabel.py``).

A MoE layer whose experts are renumbered (router rows, per-expert tensors,
expert weights and their AdamW state moved together) must compute the same
function and train identically. Single-process tests cover the permutation
solver and a few AdamW steps at EP=1; multi-process CPU (gloo) tests cover the
EP-sharded row exchange and a Ring-of-Experts MoE at EP=2.
"""

import copy

from absl.testing import absltest
from absl.testing import parameterized
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
import torch.nn.functional as F

from torchtitan.experiments.tpu.components import ep_relabel as rl
from torchtitan.experiments.tpu.components.ep_placement import (
    balanced_placement,
    contiguous_placement,
    imbalance,
    rank_loads,
)
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
)
from torchtitan.experiments.tpu.distributed import (
    accelerator_device_type as device_type,
)
from torchtitan.experiments.tpu.distributed import distributed
from torchtitan.experiments.tpu.testing.roe_reference import (
    ReferenceRoETokenDispatcher,
)
from torchtitan.models.common.activation import Softmax
from torchtitan.models.common.config_utils import (
    make_moe_config,
    make_router_config,
)
from torchtitan.models.common.moe import GroupedExperts

_E, _K, _D, _F = 8, 2, 8, 12


class _SwiGLUExperts(torch.nn.Module):
  """Per-row SwiGLU experts; rows past ``sum(counts)`` are ignored."""

  def __init__(self, w1_EDF, w3_EDF, w2_EFD):
    super().__init__()
    self.w1_EDF = torch.nn.Parameter(w1_EDF)
    self.w3_EDF = torch.nn.Parameter(w3_EDF)
    self.w2_EFD = torch.nn.Parameter(w2_EFD)

  def forward(self, x_RD, num_tokens_per_expert_E, row_scale_R=None, **kwargs):
    del kwargs
    counts = num_tokens_per_expert_E.to(torch.long)
    valid_rows = int(counts.sum().item())
    expert_R = torch.repeat_interleave(
        torch.arange(len(counts), device=x_RD.device), counts
    )
    x_valid = x_RD[:valid_rows]
    gate = F.silu(torch.einsum("rd,rdf->rf", x_valid, self.w1_EDF[expert_R]))
    hidden = gate * torch.einsum("rd,rdf->rf", x_valid, self.w3_EDF[expert_R])
    if row_scale_R is not None:
      hidden = hidden * row_scale_R[:valid_rows].reshape(-1, 1)
    out_valid = torch.einsum("rf,rfd->rd", hidden, self.w2_EFD[expert_R])
    zero = (self.w1_EDF.sum() + self.w3_EDF.sum() + self.w2_EFD.sum()) * 0.0
    return F.pad(out_valid, (0, 0, 0, x_RD.shape[0] - valid_rows)) + zero


def _moe(dispatcher_cfg, local_e, weights, gate_w, expert_bias=False):
  moe = make_moe_config(
      num_experts=_E,
      router=make_router_config(
          dim=_D,
          num_experts=_E,
          gate_param_init={"weight": torch.nn.init.zeros_},
          top_k=_K,
          score_func=Softmax.Config(),
      ),
      routed_experts=TpuRoutedExperts.Config(
          inner_experts=GroupedExperts.Config(
              dim=_D, hidden_dim=_F, num_experts=local_e
          ),
          token_dispatcher=dispatcher_cfg,
      ),
      load_balance_coeff=1e-3 if expert_bias else None,
  ).build()
  with torch.no_grad():
    moe.router.gate.weight.copy_(gate_w)
    if expert_bias:
      moe.expert_bias_E = 0.01 * torch.arange(_E, dtype=torch.float32)
  moe.routed_experts.inner_experts = _SwiGLUExperts(*(w.clone() for w in weights))
  return moe


def _weights(seed):
  gen = torch.Generator().manual_seed(seed)
  return (
      0.3 * torch.randn(_E, _D, _F, generator=gen),
      0.3 * torch.randn(_E, _D, _F, generator=gen),
      0.3 * torch.randn(_E, _F, _D, generator=gen),
      torch.randn(_E, _D, generator=gen),
  )


class RelabelSourceTest(parameterized.TestCase):

  def test_identity_when_every_expert_stays(self):
    rank_of = contiguous_placement(8, 4)
    self.assertEqual(rl.relabel_source(rank_of, 4).tolist(), list(range(8)))

  @parameterized.parameters(0, 1, 2)
  def test_moves_experts_to_their_rank_and_keeps_stayers(self, seed):
    gen = torch.Generator().manual_seed(seed)
    load = torch.rand(32, generator=gen) ** 4
    bins = balanced_placement(load, 4)
    rank_of = rl.align_to_current_ranks(bins, 4)
    # Renaming bins keeps who shares a rank.
    for b in range(4):
      self.assertLen(set(rank_of[bins == b].tolist()), 1)
    src = rl.relabel_source(bins, 4)
    self.assertEqual(sorted(src.tolist()), list(range(32)))
    for s_new, s_old in enumerate(src.tolist()):
      # The expert now in slot s_new is on the rank it was assigned.
      self.assertEqual(s_new // 8, int(rank_of[s_old]))
      if s_old // 8 == int(rank_of[s_old]):
        self.assertEqual(s_new, s_old)  # stayers keep their slot
    # Aligning never moves more rows than taking the bins as ranks.
    moved = int((src != torch.arange(32)).sum())
    unaligned = rl.relabel_source(bins, 4, align=False)
    self.assertLessEqual(moved, int((unaligned != torch.arange(32)).sum()))
    # The relabeled loads are the balanced placement's.
    new_load = load[src]
    self.assertAlmostEqual(
        imbalance(rank_loads(new_load, contiguous_placement(32, 4), 4)),
        imbalance(rank_loads(load, bins, 4)),
    )

  def test_rejects_unbalanced_targets(self):
    with self.assertRaisesRegex(ValueError, "must receive"):
      rl.relabel_source(torch.tensor([0, 0, 0, 1]), 2)

  def test_group_placement_keeps_experts_in_their_group(self):
    load = torch.tensor([9.0, 9, 1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 1, 1, 1, 1])
    rank_of = rl.group_balanced_placement(load, ep=4, num_groups=2)
    self.assertTrue(bool((rank_of[:8] < 2).all()))
    self.assertTrue(bool((rank_of[8:] >= 2).all()))
    self.assertEqual(int(rank_of[0] != rank_of[1]), 1)
    src = rl.relabel_source(rank_of, 4, align=False)
    self.assertTrue(bool((src[:8] < 8).all()) and bool((src[8:] >= 8).all()))
    with self.assertRaisesRegex(ValueError, "routing groups"):
      rl.group_balanced_placement(load, ep=4, num_groups=8)


class RelabelMoeTest(absltest.TestCase):

  def test_relabeled_moe_computes_and_trains_identically(self):
    """EP=1: same outputs and losses through AdamW steps, before and after."""
    w1, w3, w2, gate_w = _weights(0)
    disp = TpuAllToAllTokenDispatcher.Config(num_experts=_E, top_k=_K)
    a = _moe(disp, _E, (w1, w3, w2), gate_w, expert_bias=True)
    b = copy.deepcopy(a)
    opt_a = torch.optim.AdamW(a.parameters(), lr=1e-2)
    opt_b = torch.optim.AdamW(b.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(1)
    xs = [torch.randn(16, _D, generator=gen) for _ in range(5)]
    targets = [torch.randn(16, _D, generator=gen) for _ in range(5)]

    def step(moe, opt, i):
      opt.zero_grad()
      loss = ((moe(xs[i]) - targets[i]) ** 2).mean()
      loss.backward()
      opt.step()
      return loss.detach()

    for i in range(2):
      torch.testing.assert_close(step(a, opt_a, i), step(b, opt_b, i))
    src = torch.randperm(_E, generator=torch.Generator().manual_seed(7))
    rl.relabel_moe_(b, src, optimizer=opt_b)
    # Every per-expert tensor (and its AdamW state) moved to its new slot.
    for name, t in rl.moe_expert_tensors(a).items():
      torch.testing.assert_close(
          rl.moe_expert_tensors(b)[name], t[src], msg=name
      )
    pa = dict(a.named_parameters())
    for name, p in b.named_parameters():
      for key in ("exp_avg", "exp_avg_sq"):
        want = opt_a.state[pa[name]][key]
        if want.shape and want.shape[0] == _E:
          want = want[src]
        torch.testing.assert_close(opt_b.state[p][key], want, msg=name)
    for i in range(2, 5):
      torch.testing.assert_close(
          step(b, opt_b, i), step(a, opt_a, i), rtol=1e-5, atol=1e-6
      )


def _run_ep_exchange(device, rank, world_size):
  per = 3
  e = per * world_size
  full = torch.arange(e * 2, dtype=torch.float32, device=device).reshape(e, 2)
  for seed in range(4):
    src = torch.randperm(e, generator=torch.Generator().manual_seed(seed))
    local = full[rank * per : (rank + 1) * per].clone()
    out = rl.exchange_expert_rows(local, src, rank=rank, ep=world_size)
    want = full[src][rank * per : (rank + 1) * per]
    assert torch.equal(out, want), (seed, out, want)
  # Identity moves nothing and still joins the collective.
  out = rl.exchange_expert_rows(
      full[rank * per : (rank + 1) * per].clone(),
      torch.arange(e),
      rank=rank,
      ep=world_size,
  )
  assert torch.equal(out, full[rank * per : (rank + 1) * per])
  # Uneven contiguous ranges along dim 1 of a stacked [L, E, D] tensor, in
  # a rank order that differs from slot order (as EP x efsdp shards can).
  sizes = [2 + (i % 2) for i in range(world_size)]
  order = list(reversed(range(world_size)))
  ranges, lo = [None] * world_size, 0
  for i in order:
    ranges[i] = (lo, sizes[i])
    lo += sizes[i]
  stacked = torch.arange(3 * lo * 2, dtype=torch.float32).reshape(3, lo, 2)
  my_lo, my_n = ranges[rank]
  for seed in range(3):
    src = torch.randperm(lo, generator=torch.Generator().manual_seed(seed))
    out = rl.exchange_rows(
        stacked[:, my_lo : my_lo + my_n].clone(),
        src,
        ranges=ranges,
        index=rank,
        dim=1,
    )
    want = stacked[:, src][:, my_lo : my_lo + my_n]
    assert torch.equal(out, want), (seed, rank)


def _run_ep_moe_relabel(device, rank, world_size):
  local_e = _E // world_size
  w1, w3, w2, gate_w = _weights(3)
  es, ee = rank * local_e, (rank + 1) * local_e
  disp = ReferenceRoETokenDispatcher.Config(
      num_experts=_E, top_k=_K, ep_transport="ring_of_experts"
  )
  moe = _moe(disp, local_e, (w1[es:ee], w3[es:ee], w2[es:ee]), gate_w)
  routed = moe.routed_experts
  ep_mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("ep",))
  routed.token_dispatcher.ep_mesh = ep_mesh
  routed.register_buffer(
      "_ep_local_rank", torch.tensor([rank], dtype=torch.long), persistent=False
  )
  routed.token_dispatcher.bind_ep_rank_holder(routed)
  routed._ep_mesh = ep_mesh
  opt = torch.optim.AdamW(moe.parameters(), lr=1e-2)
  x = torch.randn(16, _D, generator=torch.Generator().manual_seed(10 + rank))
  target = torch.randn(16, _D, generator=torch.Generator().manual_seed(20 + rank))
  opt.zero_grad()
  ((moe(x) - target) ** 2).mean().backward()
  opt.step()
  with torch.no_grad():
    out_before = moe(x)
  inner = routed.inner_experts

  def gather(t):
    parts = [torch.empty_like(t) for _ in range(world_size)]
    dist.all_gather(parts, t.contiguous())
    return torch.cat(parts)

  full_w1 = gather(inner.w1_EDF.detach())
  full_m1 = gather(opt.state[inner.w1_EDF]["exp_avg"])
  # A real placement: balance the observed loads (the same on every rank).
  load = torch.bincount(
      moe.router(x)[1].reshape(-1), minlength=_E
  ).float()
  dist.all_reduce(load)
  src = rl.relabel_source(balanced_placement(load, world_size), world_size)
  if torch.equal(src, torch.arange(_E)):
    src = torch.roll(torch.arange(_E), local_e // 2 + 1)
  rl.relabel_moe_(
      moe, src, optimizer=opt, ep_rank=rank, ep_size=world_size
  )
  assert torch.equal(inner.w1_EDF.detach(), full_w1[src][es:ee])
  assert torch.equal(opt.state[inner.w1_EDF]["exp_avg"], full_m1[src][es:ee])
  with torch.no_grad():
    out_after = moe(x)
  torch.testing.assert_close(out_after, out_before, rtol=1e-5, atol=1e-6)


class RelabelDistributedTest(absltest.TestCase):

  def test_ep_exchange_matches_full_permutation(self):
    for world_size in (2, 4):
      distributed.run_distributed(
          world_size, device_type.AcceleratorDeviceType.CPU, _run_ep_exchange
      )

  def test_ep_moe_relabel_keeps_the_function(self):
    distributed.run_distributed(
        2, device_type.AcceleratorDeviceType.CPU, _run_ep_moe_relabel
    )


if __name__ == "__main__":
  absltest.main()
