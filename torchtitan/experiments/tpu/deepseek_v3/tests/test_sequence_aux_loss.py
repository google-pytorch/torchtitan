# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The ``*_scan_aux`` recipes' router aux loss against DeepSeek-V3's formula.

``MoELoadBalanceAuxLoss(type="sequence_wise")`` should be DeepSeek-V3's
complementary sequence-wise balance loss (arXiv 2412.19437, Sec 2.1.2,
Eqs 17-20), written out here per sequence.
"""

from absl.testing import absltest
import torch
from torch.nn import functional as F
from torchtitan.models.common.moe import (
    _sequence_wise_load_balance_loss,
    MoELoadBalanceAuxLoss,
)

_B, _L, _E, _K = 3, 6, 8, 2
# The recipes' weight (Lineage's load_balance_loss_weight).
_COEFF = 0.01


def _deepseek_v3_loss(scores_BLE, expert_ids_BLK, coeff):
  """DeepSeek-V3 Eqs 17-20 for each sequence, averaged over the batch."""
  losses = []
  for scores_LE, expert_ids_LK in zip(scores_BLE, expert_ids_BLK):
    num_tokens = scores_LE.size(0)
    # Eq 18: f_i = E / (K T) * sum_t 1[expert i is in token t's top K].
    selected_LE = F.one_hot(expert_ids_LK, _E).sum(dim=1)
    f_E = _E / (_K * num_tokens) * selected_LE.sum(dim=0)
    # Eq 19: s'_t,i = s_t,i / sum_j s_t,j. Eq 20: P_i = (1 / T) sum_t s'_t,i.
    p_E = (scores_LE / scores_LE.sum(dim=-1, keepdim=True)).mean(dim=0)
    # Eq 17: L_bal = alpha * sum_i f_i P_i.
    losses.append(coeff * (f_E * p_E).sum())
  return torch.stack(losses).mean()


def _router_outputs(seed):
  """Positive scores (DeepSeek-V3's sigmoid) and their top-K experts."""
  torch.manual_seed(seed)
  scores_BLE = torch.rand(_B, _L, _E, dtype=torch.double)
  return scores_BLE, scores_BLE.topk(_K, dim=-1).indices


class SequenceAuxLossTest(absltest.TestCase):

  def test_value_matches_deepseek_v3(self):
    scores_BLE, expert_ids_BLK = _router_outputs(seed=0)
    routing_map_BLE = F.one_hot(expert_ids_BLK, _E).sum(dim=-2).bool()

    got = _sequence_wise_load_balance_loss(
        scores_BLE, routing_map_BLE, _K, _COEFF
    )

    want = _deepseek_v3_loss(scores_BLE, expert_ids_BLK, _COEFF)
    torch.testing.assert_close(got, want)
    self.assertGreater(got.item(), 0)

  def test_router_gradient_matches_deepseek_v3(self):
    """The gradient the loss injects into the router's ``[T, E]`` scores.

    This rank holds half of the global batch, so the loss is weighted by
    ``B / global_batch_size = 1 / 2``.
    """
    scores_BLE, expert_ids_BLK = _router_outputs(seed=1)
    aux_loss = MoELoadBalanceAuxLoss.Config(
        type="sequence_wise",
        top_k=_K,
        coeff=_COEFF,
        global_batch_size=2 * _B,
        seq_len=_L,
    ).build()
    scores_TE = scores_BLE.reshape(-1, _E).clone().requires_grad_(True)
    routing_map_TE = (
        F.one_hot(expert_ids_BLK, _E).sum(dim=-2).bool().reshape(-1, _E)
    )
    # A separate carrier, so the scores' gradient is the aux loss's only.
    carrier_TK = torch.zeros(_B * _L, _K, dtype=torch.double, requires_grad=True)

    aux_loss(scores_TE, routing_map_TE, carrier=carrier_TK).sum().backward()

    reference_BLE = scores_BLE.clone().requires_grad_(True)
    (_deepseek_v3_loss(reference_BLE, expert_ids_BLK, _COEFF) / 2).backward()
    torch.testing.assert_close(
        scores_TE.grad, reference_BLE.grad.reshape(-1, _E)
    )
    self.assertGreater(scores_TE.grad.abs().sum().item(), 0)


if __name__ == "__main__":
  absltest.main()
