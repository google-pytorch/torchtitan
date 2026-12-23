# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TPU top-k router: opt-in gather- and scatter-free top-k score selection."""

from dataclasses import dataclass

import spmd_types as spmd
import torch

from torchtitan.config import derive
from torchtitan.config.transform import ModelConfigConverter
from torchtitan.models.common.moe import (
    RoundRobinTokenChoiceTopKRouter,
    TokenChoiceTopKRouter,
)
from torchtitan.models.deepseek_v3.moe import DeepSeekV3Router


def _one_hot_select(scores_TE: torch.Tensor, idx_TK: torch.Tensor) -> torch.Tensor:
  """``scores_TE.gather(-1, idx_TK)`` as ``K`` one-hot ``where`` + row sums.

  Exact: each row sum adds one selected value to zeros. XLA lowers the
  row-wise ``gather`` to an index gather that runs on a SparseCore, queued
  with the EP collectives, or as a TensorCore loop (3.5-5.3 ms per call for
  16k tokens x 256 experts in a 256-chip TPU7x DeepSeek-V3 trace). The masks
  run on the VPU.
  """
  idx_i32 = idx_TK.to(torch.int32)
  cols_1E = torch.arange(
      scores_TE.shape[-1], device=scores_TE.device, dtype=torch.int32
  ).unsqueeze(0)
  return torch.stack(
      [
          torch.where(idx_i32[:, k : k + 1] == cols_1E, scores_TE, 0.0).sum(-1)
          for k in range(idx_i32.shape[1])
      ],
      dim=-1,
  )


def _routing_map_by_compare(ids_TK: torch.Tensor, num_experts: int) -> torch.Tensor:
  """The ``(T, E)`` bool routing map of the top-k ids, as one compare + ``any``.

  Equal to ``zeros((T, E), bool).scatter_(-1, ids_TK, True)`` for ids in
  ``[0, E)``, duplicates included. XLA lowers that ``scatter_`` to a serial
  scatter fusion on the TensorCore; the compare runs on the VPU.
  """
  experts_11E = torch.arange(
      num_experts, device=ids_TK.device, dtype=ids_TK.dtype
  ).view(1, 1, -1)
  return (ids_TK.unsqueeze(-1) == experts_11E).any(dim=-2)


class _DistinctRowGather(torch.autograd.Function):
  """Row-wise gather ``scores_TE.gather(-1, idx_TK)`` with a scatter-free VJP.

  The backward builds the ``(T, E)`` gradient as a sum of ``K`` one-hot
  ``where`` masks on the VPU instead of the scatter-add XLA emits for
  ``gather``'s VJP. With ``vpu_gather_fwd`` the forward is ``_one_hot_select``
  instead of a ``gather``. The name refers to the router's top-k ids, which are
  distinct per row; duplicate ids in a row are still handled (their masks add
  up, as in scatter-add).
  """

  @staticmethod
  def forward(
      ctx,
      scores_TE: torch.Tensor,
      idx_TK: torch.Tensor,
      vpu_gather_fwd: bool = False,
  ) -> torch.Tensor:
    ctx.save_for_backward(idx_TK)
    ctx.num_experts = scores_TE.shape[-1]
    if vpu_gather_fwd:
      return _one_hot_select(scores_TE, idx_TK)
    return scores_TE.gather(dim=-1, index=idx_TK)

  @staticmethod
  @spmd.no_typecheck()
  def backward(ctx, grad_TK: torch.Tensor):
    (idx_TK,) = ctx.saved_tensors
    idx_i32 = idx_TK.to(torch.int32)
    cols_1E = torch.arange(
        ctx.num_experts, device=grad_TK.device, dtype=torch.int32
    ).unsqueeze(0)
    out_TE = torch.where(idx_i32[:, 0:1] == cols_1E, grad_TK[:, 0:1], 0.0)
    for k in range(1, idx_i32.shape[1]):
      out_TE = out_TE + torch.where(
          idx_i32[:, k : k + 1] == cols_1E, grad_TK[:, k : k + 1], 0.0
      )
    return out_TE.to(grad_TK.dtype), None, None


class TpuTokenChoiceTopKRouter(TokenChoiceTopKRouter):
  """``TokenChoiceTopKRouter`` with an opt-in VPU backward for its gather."""

  @dataclass(kw_only=True, slots=True)
  class Config(TokenChoiceTopKRouter.Config):
    vpu_gather_bwd: bool = False
    """Gather the top-k scores with ``_DistinctRowGather``, whose backward is a
    sum of ``K`` one-hot ``where`` masks on the VPU instead of the scatter-add
    XLA emits for ``gather``'s VJP. Ignored off TPU."""
    vpu_gather_fwd: bool = False
    """Also select the forward top-k scores with one-hot masks on the VPU
    (``_one_hot_select``) instead of a ``gather``; values are identical.
    Implies ``vpu_gather_bwd``. Ignored off TPU."""
    vpu_routing_map: bool = False
    """Build the ``(T, E)`` routing map (made only when an aux loss needs it)
    with a VPU compare (``_routing_map_by_compare``) instead of the upstream
    ``scatter_``. The map is identical."""

  def __init__(self, config: Config):
    super().__init__(config)
    self.vpu_gather_bwd = config.vpu_gather_bwd or config.vpu_gather_fwd
    self.vpu_gather_fwd = config.vpu_gather_fwd
    self.vpu_routing_map = config.vpu_routing_map

  def _build_routing_map(
      self, scores_TE: torch.Tensor, topk_expert_ids_TK: torch.Tensor
  ) -> torch.Tensor:
    if not self.vpu_routing_map:
      return super()._build_routing_map(scores_TE, topk_expert_ids_TK)
    return _routing_map_by_compare(topk_expert_ids_TK, scores_TE.shape[-1])

  def _gather_topk_scores(
      self, scores_TE: torch.Tensor, topk_expert_ids_TK: torch.Tensor
  ) -> torch.Tensor:
    if not (self.vpu_gather_bwd and scores_TE.device.type == "tpu"):
      return super()._gather_topk_scores(scores_TE, topk_expert_ids_TK)
    type_checking = spmd.is_type_checking()
    if type_checking:
      scores_type = (
          spmd.get_local_type(scores_TE),
          spmd.get_partition_spec(scores_TE),
      )
    with spmd.no_typecheck():
      topk_scores_TK = _DistinctRowGather.apply(
          scores_TE, topk_expert_ids_TK, self.vpu_gather_fwd
      )
    if type_checking and not spmd.has_local_type(topk_scores_TK):
      spmd.assert_type(topk_scores_TK, *scores_type)
    return topk_scores_TK


class TpuDeepSeekV3Router(TpuTokenChoiceTopKRouter, DeepSeekV3Router):
  """``DeepSeekV3Router`` with ``TpuTokenChoiceTopKRouter``'s top-k gather.

  The MRO keeps DeepSeek-V3's group-limited ``_select_experts`` and takes the
  TPU ``_gather_topk_scores``.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(DeepSeekV3Router.Config):
    # Same fields as `TpuTokenChoiceTopKRouter.Config`: two slotted dataclass
    # bases that both add fields cannot be combined.
    vpu_gather_bwd: bool = False
    vpu_gather_fwd: bool = False
    vpu_routing_map: bool = False


class TpuRoundRobinTokenChoiceTopKRouter(
    TpuTokenChoiceTopKRouter, RoundRobinTokenChoiceTopKRouter
):
  """``RoundRobinTokenChoiceTopKRouter`` with ``TpuTokenChoiceTopKRouter``'s gather.

  The MRO keeps ``RoundRobinTokenChoiceTopKRouter._select_experts`` (upstream
  #4908's replacement for ``_debug_force_load_balance``) and takes the TPU
  ``_gather_topk_scores``.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(TpuTokenChoiceTopKRouter.Config):
    pass


# Upstream router config type -> its TPU router config. Exact types only: other
# subclasses change routing in ways the TPU routers would drop.
_TPU_ROUTER_CONFIGS = {
    TokenChoiceTopKRouter.Config: TpuTokenChoiceTopKRouter.Config,
    RoundRobinTokenChoiceTopKRouter.Config: (
        TpuRoundRobinTokenChoiceTopKRouter.Config
    ),
    DeepSeekV3Router.Config: TpuDeepSeekV3Router.Config,
}


def to_tpu_router_config(
    cfg: TokenChoiceTopKRouter.Config, **deltas: object
) -> TokenChoiceTopKRouter.Config:
  """Returns ``cfg`` as its TPU router config with ``deltas``.

  Args:
    cfg: An upstream router config of a type in ``_TPU_ROUTER_CONFIGS``, or a
      TPU router config.
    **deltas: ``TpuTokenChoiceTopKRouter.Config`` fields to set.

  Returns:
    The TPU router config.

  Raises:
    TypeError: If ``cfg`` is another ``TokenChoiceTopKRouter`` subclass, whose
      behavior the TPU router would drop.
  """
  if isinstance(cfg, tuple(_TPU_ROUTER_CONFIGS.values())):
    return derive(cfg, type(cfg), **deltas)
  tpu_config = _TPU_ROUTER_CONFIGS.get(type(cfg))
  if tpu_config is None:
    raise TypeError(
        "No TPU router replaces"
        f" {type(cfg).__qualname__}; supported: TokenChoiceTopKRouter,"
        " DeepSeekV3Router"
    )
  return derive(cfg, tpu_config, **deltas)


class TpuRouterConverter(ModelConfigConverter):
  """Select ``TpuTokenChoiceTopKRouter`` for the standard top-k router."""

  @dataclass(kw_only=True, slots=True)
  class Config(ModelConfigConverter.Config):
    pass

  def __init__(self, config: Config):
    pass

  def convert(self, model_config):
    matches = list(model_config.traverse(TokenChoiceTopKRouter.Config))
    for _, config, parent, field_name in matches:
      # pylint: disable-next=unidiomatic-typecheck
      if type(config) is not TokenChoiceTopKRouter.Config:
        continue
      replacement = to_tpu_router_config(config)
      if parent is None:
        model_config = replacement
      elif isinstance(parent, list):
        assert isinstance(field_name, int)
        parent[field_name] = replacement
      else:
        assert isinstance(field_name, str)
        setattr(parent, field_name, replacement)
    return model_config


__all__ = [
    "TpuDeepSeekV3Router",
    "TpuRoundRobinTokenChoiceTopKRouter",
    "TpuRouterConverter",
    "TpuTokenChoiceTopKRouter",
    "to_tpu_router_config",
]
