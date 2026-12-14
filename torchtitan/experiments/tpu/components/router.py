# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TPU top-k router: an opt-in scatter-free VJP for the top-k score gather."""

from dataclasses import dataclass

import spmd_types as spmd
import torch

from torchtitan.config import derive
from torchtitan.config.transform import ModelConfigConverter
from torchtitan.models.common.moe import TokenChoiceTopKRouter


class _DistinctRowGather(torch.autograd.Function):
  """Row-wise gather ``scores_TE.gather(-1, idx_TK)`` with a scatter-free VJP.

  The backward builds the ``(T, E)`` gradient as a sum of ``K`` one-hot
  ``where`` masks on the VPU instead of the scatter-add XLA emits for
  ``gather``'s VJP. The name refers to the router's top-k ids, which are
  distinct per row; duplicate ids in a row are still handled (their masks add
  up, as in scatter-add).
  """

  @staticmethod
  def forward(
      ctx, scores_TE: torch.Tensor, idx_TK: torch.Tensor
  ) -> torch.Tensor:
    ctx.save_for_backward(idx_TK)
    ctx.num_experts = scores_TE.shape[-1]
    # VPU one-hot select avoids XLA's slow TensorCore gather_fusion when
    # xla_tpu_offload_gather_to_sparsecore=false (~666 ms -> <5 ms on 92L).
    idx_i32 = idx_TK.to(torch.int32)
    cols_1E = torch.arange(
        scores_TE.shape[-1], device=scores_TE.device, dtype=torch.int32
    ).unsqueeze(0)
    out_TK = torch.stack(
        [
            torch.where(
                idx_i32[:, k : k + 1] == cols_1E, scores_TE, 0.0
            ).sum(dim=-1)
            for k in range(idx_i32.shape[1])
        ],
        dim=-1,
    )
    return out_TK.to(scores_TE.dtype)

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
    return out_TE.to(grad_TK.dtype), None


class TpuTokenChoiceTopKRouter(TokenChoiceTopKRouter):
  """``TokenChoiceTopKRouter`` with an opt-in VPU backward for its gather."""

  @dataclass(kw_only=True, slots=True)
  class Config(TokenChoiceTopKRouter.Config):
    vpu_gather_bwd: bool = False
    """Gather the top-k scores with ``_DistinctRowGather``, whose backward is a
    sum of ``K`` one-hot ``where`` masks on the VPU instead of the scatter-add
    XLA emits for ``gather``'s VJP. Ignored off TPU."""

  def __init__(self, config: Config):
    super().__init__(config)
    self.vpu_gather_bwd = config.vpu_gather_bwd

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
      topk_scores_TK = _DistinctRowGather.apply(scores_TE, topk_expert_ids_TK)
    if type_checking and not spmd.has_local_type(topk_scores_TK):
      spmd.assert_type(topk_scores_TK, *scores_type)
    return topk_scores_TK


def to_tpu_router_config(
    cfg: TokenChoiceTopKRouter.Config, **deltas: object
) -> TpuTokenChoiceTopKRouter.Config:
  """Returns ``cfg`` as a ``TpuTokenChoiceTopKRouter.Config`` with ``deltas``.

  Args:
    cfg: An upstream or TPU router config.
    **deltas: ``TpuTokenChoiceTopKRouter.Config`` fields to set.

  Returns:
    The TPU router config.

  Raises:
    TypeError: If ``cfg`` is another ``TokenChoiceTopKRouter`` subclass, whose
      behavior the TPU router would drop.
  """
  if isinstance(cfg, TpuTokenChoiceTopKRouter.Config):
    return derive(cfg, type(cfg), **deltas)
  # pylint: disable-next=unidiomatic-typecheck
  if type(cfg) is not TokenChoiceTopKRouter.Config:
    raise TypeError(
        "TpuTokenChoiceTopKRouter replaces only TokenChoiceTopKRouter, got"
        f" {type(cfg).__qualname__}"
    )
  return derive(cfg, TpuTokenChoiceTopKRouter.Config, **deltas)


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
    "TpuRouterConverter",
    "TpuTokenChoiceTopKRouter",
    "to_tpu_router_config",
]
