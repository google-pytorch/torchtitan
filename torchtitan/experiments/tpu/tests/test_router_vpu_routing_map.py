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

"""The compare-built routing map equals upstream's scatter_ (CPU)."""

import pytest
import torch

from torchtitan.experiments.tpu.components import router as tpu_router
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.linear import RouterGateLinear
from torchtitan.models.common.moe import MoELoadBalanceAuxLoss

_E = 256
_K = 8
_SEQ = 64


def _scatter_map(ids_TK: torch.Tensor, num_experts: int = _E) -> torch.Tensor:
  """Upstream's map (``TokenChoiceTopKRouter._build_routing_map``)."""
  return torch.zeros(ids_TK.shape[0], num_experts, dtype=torch.bool).scatter_(
      -1, ids_TK, True
  )


def _check(ids_TK: torch.Tensor) -> None:
  want = _scatter_map(ids_TK)
  got = tpu_router._routing_map_by_compare(ids_TK, _E)
  assert got.dtype == torch.bool and got.shape == want.shape
  assert torch.equal(got, want)
  # Per-sequence counts, as the sequence-wise loss takes them.
  if ids_TK.shape[0] % _SEQ == 0:
    torch.testing.assert_close(
        got.reshape(-1, _SEQ, _E).sum(dim=1),
        want.reshape(-1, _SEQ, _E).sum(dim=1),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_distinct_topk_ids(seed):
  """Distinct top-8 ids per row (what a top-k returns)."""
  torch.manual_seed(seed)
  ids_TK = torch.rand(4096, _E).topk(_K, dim=-1).indices
  _check(ids_TK)


def test_duplicate_ids():
  """Duplicates in a row: scatter_ writes True twice, compare matches once."""
  torch.manual_seed(5)
  ids_TK = torch.randint(0, _E, (1024, _K))
  ids_TK[:, 1] = ids_TK[:, 0]
  _check(ids_TK)


def test_edge_rows():
  """First / last expert, one row, all rows identical."""
  _check(torch.zeros(_SEQ, _K, dtype=torch.long))
  _check(torch.full((_SEQ, _K), _E - 1, dtype=torch.long))
  _check(torch.arange(_E - _K, _E).unsqueeze(0))
  _check(torch.arange(_K).repeat(_SEQ, 1))
  _check(torch.arange(_E).reshape(-1, _K).repeat(2, 1))


def _router(vpu_routing_map: bool) -> tpu_router.TpuDeepSeekV3Router:
  torch.manual_seed(0)
  router = tpu_router.TpuDeepSeekV3Router.Config(
      num_experts=_E,
      gate=RouterGateLinear.Config(in_features=16, out_features=_E),
      score_func=Sigmoid.Config(),
      num_expert_groups=8,
      num_limited_groups=4,
      top_k=_K,
      vpu_routing_map=vpu_routing_map,
      aux_loss=MoELoadBalanceAuxLoss.Config(
          type="sequence_wise",
          top_k=_K,
          coeff=1e-3,
          global_batch_size=8,
          seq_len=_SEQ,
      ),
  ).build()
  torch.nn.init.normal_(router.gate.weight)
  router.train()
  return router


@pytest.mark.parametrize("padding", [False, True])
def test_router_forward_and_aux_grad_bit_equal(padding):
  """Router outputs, map, counter and the aux-injected gradient are bit-equal."""
  torch.manual_seed(1)
  x = torch.randn(4 * _SEQ, 16)
  mask_T = None
  if padding:
    mask_T = torch.zeros(4 * _SEQ, dtype=torch.bool)
    mask_T[-13:] = True
  outs, grads, counts = [], [], []
  for flag in (False, True):
    router = _router(flag)
    assert router.build_routing_map
    xi = x.clone().requires_grad_(True)
    scores_TK, ids_TK, map_TE = router(xi, padding_mask_T=mask_T)
    (scores_TK * torch.linspace(0.5, 1.5, _K)).sum().backward()
    outs.append((scores_TK.detach(), ids_TK, map_TE))
    grads.append((xi.grad, router.gate.weight.grad))
    counts.append(router.tokens_per_expert_E.clone())
  for a, b in zip(outs[0], outs[1]):
    assert torch.equal(a, b)
  for a, b in zip(grads[0], grads[1]):
    assert torch.equal(a, b)
  assert torch.equal(counts[0], counts[1])


def test_switch_off_builds_the_upstream_map(monkeypatch):
  """Without the flag the upstream ``scatter_`` builds the map."""
  router = _router(False)
  monkeypatch.setattr(
      tpu_router,
      "_routing_map_by_compare",
      lambda *a, **k: (_ for _ in ()).throw(AssertionError("compare used")),
  )
  _, ids_TK, map_TE = router(torch.randn(_SEQ, 16))
  assert torch.equal(map_TE, _scatter_map(ids_TK))


def test_use_expert_parallel_sets_router_vpu_routing_map():
  import dataclasses

  from torchtitan.config.configurable import Configurable
  from torchtitan.experiments.tpu.components.expert_parallel import (
      use_expert_parallel,
  )
  from torchtitan.models.common.moe import TokenChoiceTopKRouter

  @dataclasses.dataclass(kw_only=True, slots=True)
  class Root(Configurable.Config):
    router: TokenChoiceTopKRouter.Config

  root = Root(
      router=TokenChoiceTopKRouter.Config(
          num_experts=4,
          top_k=2,
          gate=RouterGateLinear.Config(in_features=8, out_features=4),
          score_func=Sigmoid.Config(),
      )
  )
  use_expert_parallel(root, ep_degree=2, router_vpu_routing_map=True)
  assert root.router.vpu_routing_map

  # `False` overrides a recipe that turned it on; `None` keeps the recipe's.
  use_expert_parallel(root, ep_degree=2, router_vpu_routing_map=None)
  assert root.router.vpu_routing_map
  use_expert_parallel(root, ep_degree=2, router_vpu_routing_map=False)
  assert isinstance(root.router, tpu_router.TpuTokenChoiceTopKRouter.Config)
  assert not root.router.vpu_routing_map
