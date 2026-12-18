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
from torchtitan.models.common.moe import TokenChoiceTopKRouter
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


def _count_by_compare(ids_TK: torch.Tensor, num_experts: int) -> torch.Tensor:
  """``histc`` of the top-k ids as one compare + column sum, int64 ``(E,)``.

  Exact. Ids outside ``[0, E)`` (padding sends them to -1 or E + 1) match no
  column, as ``histc`` ignores them; an id of exactly ``E``, which ``histc``
  would put in the last bin, cannot come out of a top-k.
  """
  experts_1E = torch.arange(
      num_experts, device=ids_TK.device, dtype=ids_TK.dtype
  ).unsqueeze(0)
  return (ids_TK.reshape(-1, 1) == experts_1E).sum(dim=0)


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
    vpu_token_counts: bool = False
    """Count the routes per expert by comparing the top-k ids with every
    expert id on the VPU (``_count_by_compare``) instead of ``histc``, which
    lowers to a serial scatter-add on TPU. Counts are identical. The
    DeepSeek-V3 router also builds its group mask by compare (see
    ``TpuDeepSeekV3Router``)."""

  def __init__(self, config: Config):
    super().__init__(config)
    self.vpu_gather_bwd = config.vpu_gather_bwd or config.vpu_gather_fwd
    self.vpu_gather_fwd = config.vpu_gather_fwd
    self.vpu_token_counts = config.vpu_token_counts

  def _count_tokens_per_expert(
      self, topk_expert_ids_TK: torch.Tensor
  ) -> torch.Tensor:
    if not self.vpu_token_counts:
      return super()._count_tokens_per_expert(topk_expert_ids_TK)
    return _count_by_compare(topk_expert_ids_TK, self.num_experts)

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
  TPU ``_gather_topk_scores`` and ``_count_tokens_per_expert``; with
  ``vpu_token_counts`` it also builds the unselected-group mask by compare.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(DeepSeekV3Router.Config):
    # Same fields as `TpuTokenChoiceTopKRouter.Config`: two slotted dataclass
    # bases that both add fields cannot be combined.
    vpu_gather_bwd: bool = False
    vpu_gather_fwd: bool = False
    vpu_token_counts: bool = False

  def _unselected_groups(
      self, group_scores_TG: torch.Tensor, selected_group_ids_TL: torch.Tensor
  ) -> torch.Tensor:
    # With vpu_token_counts, the group mask's scatter_ (the routing decision's
    # other serial scatter on TPU) becomes a compare too; same mask.
    if not self.vpu_token_counts:
      return super()._unselected_groups(group_scores_TG, selected_group_ids_TL)
    group_ids_G = torch.arange(
        group_scores_TG.shape[-1], device=selected_group_ids_TL.device
    )
    return (selected_group_ids_TL.unsqueeze(-1) != group_ids_G).all(dim=1)


# Upstream router config type -> its TPU router config. Exact types only: other
# subclasses change routing in ways the TPU routers would drop.
_TPU_ROUTER_CONFIGS = {
    TokenChoiceTopKRouter.Config: TpuTokenChoiceTopKRouter.Config,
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
    "TpuRouterConverter",
    "TpuTokenChoiceTopKRouter",
    "to_tpu_router_config",
]
