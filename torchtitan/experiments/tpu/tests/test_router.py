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

"""Scatter-free router counts and DeepSeek-V3 group mask (CPU)."""

import pytest
import torch

from torchtitan.experiments.tpu.components import router as tpu_router
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.linear import RouterGateLinear
from torchtitan.models.deepseek_v3.moe import DeepSeekV3Router

_NUM_EXPERTS = 256


def _router(vpu_token_counts: bool) -> tpu_router.TpuDeepSeekV3Router:
  return tpu_router.TpuDeepSeekV3Router.Config(
      num_experts=_NUM_EXPERTS,
      gate=RouterGateLinear.Config(in_features=8, out_features=_NUM_EXPERTS),
      score_func=Sigmoid.Config(),
      num_expert_groups=8,
      num_limited_groups=4,
      top_k=8,
      vpu_token_counts=vpu_token_counts,
  ).build()


def test_token_counts_match_histc():
  """Same int64 counts as ``histc``, padding ids (-1, E + 1) counted nowhere."""
  torch.manual_seed(0)
  ids_TK = torch.randint(0, _NUM_EXPERTS, (1024, 8))
  ids_TK[:7] = -1
  ids_TK[7:9] = _NUM_EXPERTS + 1
  want = _router(False)._count_tokens_per_expert(ids_TK)
  got = _router(True)._count_tokens_per_expert(ids_TK)
  assert got.dtype == want.dtype == torch.int64
  torch.testing.assert_close(got, want, rtol=0, atol=0)
  assert int(got.sum()) == 1024 * 8 - 9 * 8


def _scatter_group_mask(selected_TL: torch.Tensor, num_groups: int) -> torch.Tensor:
  """Upstream's mask (before the compare): ones + ``scatter_`` False."""
  mask_TG = torch.ones(selected_TL.shape[0], num_groups, dtype=torch.bool)
  return mask_TG.scatter_(-1, selected_TL, False)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_group_mask_picks_the_same_experts_as_scatter(seed):
  """``_select_experts`` with the compare mask equals the scatter version."""
  torch.manual_seed(seed)
  router = _router(True)
  scores_TE = torch.rand(512, _NUM_EXPERTS)
  got = router._select_experts(scores_TE)
  # Reference: the same group-limited selection with upstream's scatter mask.
  scores_TGP = scores_TE.unflatten(-1, (8, _NUM_EXPERTS // 8))
  group_scores_TG = scores_TGP.topk(2, dim=-1).values.sum(dim=-1)
  selected_TL = torch.topk(group_scores_TG, k=4, dim=-1, sorted=False).indices
  masked = scores_TGP.masked_fill(
      _scatter_group_mask(selected_TL, 8).unsqueeze(-1), float("-inf")
  ).flatten(-2)
  want = torch.topk(masked, k=8, dim=-1, sorted=True).indices
  torch.testing.assert_close(got, want, rtol=0, atol=0)
  assert isinstance(router, DeepSeekV3Router)
