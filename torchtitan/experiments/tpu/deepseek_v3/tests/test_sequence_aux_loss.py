# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The ``*_scan_aux`` recipes' router aux loss against DeepSeek-V3's formula.

``MoELoadBalanceAuxLoss(type="sequence_wise")`` should be DeepSeek-V3's
complementary sequence-wise balance loss (arXiv 2412.19437, Sec 2.1.2,
Eqs 17-20), written out here per sequence: on its own, and through
DeepSeek-V3's router with group-limited picks and padding.
"""

from absl.testing import absltest
import torch
from torch.nn import functional as F
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear as RouterGateLinear
from torchtitan.models.common.moe import MoELoadBalanceAuxLoss
from torchtitan.models.common.moe.moe import _sequence_wise_load_balance_loss
from torchtitan.models.deepseek_v3.moe import DeepSeekV3Router

_B, _L, _E, _K = 3, 6, 8, 2
# The recipes' weight (upstream DeepSeek-V3's aux_loss_coeff).
_COEFF = 1e-3


def _deepseek_v3_loss(scores_BLE, expert_ids_BLK, coeff, valid_BL=None):
  """DeepSeek-V3 Eqs 17-20 for each sequence, averaged over the batch.

  Only the tokens where ``valid_BL`` is true count (all if it is None).
  """
  num_experts, top_k = scores_BLE.size(-1), expert_ids_BLK.size(-1)
  if valid_BL is None:
    valid_BL = torch.ones(scores_BLE.shape[:-1], dtype=torch.bool)
  losses = []
  for scores_LE, expert_ids_LK, valid_L in zip(
      scores_BLE, expert_ids_BLK, valid_BL
  ):
    scores_TE, expert_ids_TK = scores_LE[valid_L], expert_ids_LK[valid_L]
    num_tokens = scores_TE.size(0)
    # Eq 18: f_i = E / (K T) * sum_t 1[expert i is in token t's top K].
    selected_TE = F.one_hot(expert_ids_TK, num_experts).sum(dim=1)
    f_E = num_experts / (top_k * num_tokens) * selected_TE.sum(dim=0)
    # Eq 19: s'_t,i = s_t,i / sum_j s_t,j. Eq 20: P_i = (1 / T) sum_t s'_t,i.
    p_E = (scores_TE / scores_TE.sum(dim=-1, keepdim=True)).mean(dim=0)
    # Eq 17: L_bal = alpha * sum_i f_i P_i.
    losses.append(coeff * (f_E * p_E).sum())
  return torch.stack(losses).mean()


def _group_limited_top_k(scores_TE, num_groups, num_limited_groups, top_k):
  """DeepSeek-V3's picks: top K experts within each token's best groups.

  A group's score is the sum of its two highest expert scores, as in
  DeepSeek-V3's inference/model.py ``Gate`` (with its expert bias).
  """
  scores_TGP = scores_TE.unflatten(-1, (num_groups, -1))
  group_scores_TG = scores_TGP.topk(2, dim=-1).values.sum(dim=-1)
  group_ids_TL = group_scores_TG.topk(num_limited_groups, dim=-1).indices
  in_group_TG = torch.zeros_like(group_scores_TG, dtype=torch.bool)
  in_group_TG.scatter_(-1, group_ids_TL, True)
  limited_scores_TE = scores_TGP.masked_fill(
      ~in_group_TG.unsqueeze(-1), float("-inf")
  ).flatten(-2)
  return limited_scores_TE.topk(top_k, dim=-1).indices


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

  def test_router_gradient_matches_deepseek_v3_with_group_limited_picks(self):
    """The router's gate gradient is DeepSeek-V3's loss on its actual picks.

    The router's flat ``[T, E]`` outputs are regrouped into sequences, its
    group-limited picks are counted (not a plain top-k), and padding counts
    for nothing.
    """
    batch, seq_len, dim = 3, 8, 8
    num_experts, top_k, num_groups, num_limited_groups = 16, 4, 4, 2
    # The loss is linear in its weight; 1.0 keeps the float32 gate gradient
    # well above assert_close's tolerance.
    coeff = 1.0
    torch.manual_seed(0)
    router = DeepSeekV3Router.Config(
        num_experts=num_experts,
        top_k=top_k,
        gate=RouterGateLinear.Config(in_features=dim, out_features=num_experts),
        score_func=Sigmoid.Config(),
        num_expert_groups=num_groups,
        num_limited_groups=num_limited_groups,
        aux_loss=MoELoadBalanceAuxLoss.Config(
            type="sequence_wise",
            top_k=top_k,
            coeff=coeff,
            global_batch_size=batch,
            seq_len=seq_len,
        ),
    ).build()
    weight = router.gate.weight
    with torch.no_grad():
      weight.normal_()
    # Each sequence leans toward an expert in a different group, so the
    # per-sequence counts differ.
    preferred_BD = weight.detach()[torch.tensor([0, 6, 13])]
    x_BLD = torch.randn(batch, seq_len, dim) + preferred_BD.unsqueeze(1)
    padding_BL = torch.zeros(batch, seq_len, dtype=torch.bool)
    padding_BL[1, -3:] = True

    topk_scores_TK, _, _ = router(
        x_BLD.flatten(0, 1), padding_mask_T=padding_BL.flatten()
    )
    # Zero main loss, so the gate gradient is the aux loss's alone.
    (topk_scores_TK * 0).sum().backward()

    scores_BLE = torch.sigmoid(x_BLD @ weight.T)
    expert_ids_BLK = _group_limited_top_k(
        scores_BLE.detach(), num_groups, num_limited_groups, top_k
    )
    plain_ids_BLK = scores_BLE.detach().topk(top_k, dim=-1).indices
    self.assertFalse(
        torch.equal(expert_ids_BLK.sort().values, plain_ids_BLK.sort().values)
    )
    (want,) = torch.autograd.grad(
        _deepseek_v3_loss(scores_BLE, expert_ids_BLK, coeff, ~padding_BL),
        weight,
    )
    torch.testing.assert_close(weight.grad, want)


if __name__ == "__main__":
  absltest.main()
