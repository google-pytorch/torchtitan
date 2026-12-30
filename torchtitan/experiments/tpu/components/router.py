# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TPU top-k router: opt-in sort-, gather-, and scatter-free top-k routing."""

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


def _iterative_topk_indices(scores_TE: torch.Tensor, k: int) -> torch.Tensor:
  """Exact top-k expert indices along dim=-1 via ``k`` VPU argmax+mask steps.

  Each iteration finds the row-wise ``argmax`` on the VPU and masks the winning
  column to ``-inf`` with a broadcast ``where`` (no ``sort`` or ``scatter``
  HLOs). Produces descending top-k indices matching
  ``torch.topk(..., dim=-1, sorted=True)`` with deterministic smallest-index
  tie-breaking.
  """
  cols_1E = torch.arange(
      scores_TE.shape[-1], device=scores_TE.device, dtype=torch.int32
  ).unsqueeze(0)
  masked_TE = scores_TE.detach()
  indices = []
  for step in range(k):
    idx_T1 = masked_TE.argmax(dim=-1, keepdim=True).to(torch.int32)
    indices.append(idx_T1)
    if step + 1 < k:
      masked_TE = torch.where(cols_1E == idx_T1, float("-inf"), masked_TE)
  return torch.cat(indices, dim=-1).to(torch.int64)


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
  """``TokenChoiceTopKRouter`` with opt-in VPU top-k and score gather."""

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
    iterative_topk: bool = False
    """Select the top-k expert indices via ``top_k`` VPU ``argmax`` + ``where``
    iterations (``_iterative_topk_indices``) instead of ``torch.topk``'s
    full-width ``sort`` HLO. Ignored off TPU."""
    approx_topk: bool = False
    """Select the top-k expert indices via TPU ``jax.lax.approx_max_k``
    (``aggregate_to_topk=False``) followed by ``top_k`` VPU ``argmax`` +
    ``where`` steps on the reduced candidate width (zero ``sort`` and zero
    ``gather`` HLOs). Mutually exclusive with ``iterative_topk``. Ignored off
    TPU."""
    approx_topk_recall: float = 0.95
    """Target recall in ``(0, 1]`` passed to ``jax.lax.approx_max_k`` when
    ``approx_topk=True`` (e.g. ``0.95`` reduces width 512 -> 256 at k=10 with
    ~99.1% empirical recall; ``0.90`` reduces 512 -> 128)."""

  def __init__(self, config: Config):
    super().__init__(config)
    if config.iterative_topk and config.approx_topk:
      raise ValueError(
          "TpuTokenChoiceTopKRouter: iterative_topk and approx_topk are"
          " mutually exclusive"
      )
    if (
        isinstance(config.approx_topk_recall, bool)
        or not (0.0 < config.approx_topk_recall <= 1.0)
    ):
      raise ValueError(
          "TpuTokenChoiceTopKRouter: approx_topk_recall must be in (0, 1],"
          f" got {config.approx_topk_recall!r}"
      )
    self.vpu_gather_bwd = config.vpu_gather_bwd or config.vpu_gather_fwd
    self.vpu_gather_fwd = config.vpu_gather_fwd
    self.iterative_topk = config.iterative_topk
    self.approx_topk = config.approx_topk
    self.approx_topk_recall = float(config.approx_topk_recall)

  def _should_use_iterative_topk(self, scores_TE: torch.Tensor) -> bool:
    return self.iterative_topk and scores_TE.device.type == "tpu"

  def _should_use_approx_topk(self, scores_TE: torch.Tensor) -> bool:
    return self.approx_topk and scores_TE.device.type == "tpu"

  def _select_experts(
      self,
      scores_TE: torch.Tensor,
      expert_bias_E: torch.Tensor | None = None,
      **router_kwargs,
  ) -> torch.Tensor:
    use_iterative = self._should_use_iterative_topk(scores_TE)
    use_approx = self._should_use_approx_topk(scores_TE)
    if not (use_iterative or use_approx):
      return super()._select_experts(
          scores_TE, expert_bias_E, **router_kwargs
      )
    scores_for_choice_TE = (
        scores_TE if expert_bias_E is None else scores_TE + expert_bias_E
    )
    type_checking = spmd.is_type_checking()
    if type_checking:
      scores_type = (
          spmd.get_local_type(scores_for_choice_TE),
          spmd.get_partition_spec(scores_for_choice_TE),
      )
    with spmd.no_typecheck():
      if use_approx:
        # Lazy import so CPU-only environments never import JAX / torch_tpu.
        # pylint: disable=g-import-not-at-top
        from torchtitan.experiments.tpu.kernels.approx_topk import (
            approx_topk_indices,
        )
        # pylint: enable=g-import-not-at-top

        topk_expert_ids_TK = approx_topk_indices(
            scores_for_choice_TE, self.top_k, self.approx_topk_recall
        )
      else:
        topk_expert_ids_TK = _iterative_topk_indices(
            scores_for_choice_TE, self.top_k
        )
    if type_checking and not spmd.has_local_type(topk_expert_ids_TK):
      spmd.assert_type(topk_expert_ids_TK, *scores_type)
    return topk_expert_ids_TK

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


class TpuDeepSeekV3Router(DeepSeekV3Router, TpuTokenChoiceTopKRouter):
  """``DeepSeekV3Router`` with ``TpuTokenChoiceTopKRouter``'s TPU hooks.

  The MRO keeps DeepSeek-V3's group-limited ``_select_experts`` (which
  delegates to ``TpuTokenChoiceTopKRouter._select_experts`` when
  ``num_expert_groups is None``) and takes the TPU ``_gather_topk_scores``.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(DeepSeekV3Router.Config):
    # Same fields as `TpuTokenChoiceTopKRouter.Config`: two slotted dataclass
    # bases that both add fields cannot be combined.
    vpu_gather_bwd: bool = False
    vpu_gather_fwd: bool = False
    iterative_topk: bool = False
    approx_topk: bool = False
    approx_topk_recall: float = 0.95


class TpuRoundRobinTokenChoiceTopKRouter(
    RoundRobinTokenChoiceTopKRouter, TpuTokenChoiceTopKRouter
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
