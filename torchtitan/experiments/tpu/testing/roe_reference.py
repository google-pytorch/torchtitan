# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pure-PyTorch Ring-of-Experts reference for tests.

Production Ring-of-Experts runs only on the Pallas TensorCore kernels in
``kernels/ragged_gather_tc.py``. ``ReferenceRoETokenDispatcher`` swaps in a
pure-PyTorch dispatch and combine with the same semantics, so CPU (gloo) tests
can exercise everything around them (transport selection, capacity and
dropped routes, routing weights before W2, chunking) and TPU tests can compare
the kernels against it. It is not a fallback: production code never builds it.
"""

from dataclasses import dataclass

import torch

from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh
from torchtitan.experiments.tpu.components import token_dispatcher as td
from torchtitan.experiments.tpu.components.remat_regions import (
    annotate_region,
    MOE_EP_DISPATCH,
    MOE_ROUTING,
)


@dataclass(frozen=True, kw_only=True)
class RoEReferenceDispatchMetadata(td.TpuEpDispatchMetadata):
  """Metadata of the reference Ring-of-Experts dispatch.

  ``token_indices_experts_sorted_N`` and ``topk_scores_experts_sorted_N`` hold
  every global route, local routes first in expert order; ``local_mask_sorted_M``
  marks the local routes kept within the capacity.
  """

  topk_scores_experts_sorted_N: torch.Tensor
  num_global_tokens: int
  local_mask_sorted_M: torch.Tensor


class ReferenceRoETokenDispatcher(td.TpuAllToAllTokenDispatcher):
  """``TpuAllToAllTokenDispatcher`` with a pure-PyTorch Ring-of-Experts.

  Runs on any device. Capacity uses ``_ep_buffer_capacity`` without the
  Pallas kernel's 1024-row alignment, so small test shapes can overflow.
  It always moves 2D ``[T, D]`` tokens and ignores ``roe_3d_tokens``; the
  production layouts are tested with fake kernels in
  ``tests/test_roe_ep_dispatcher_distributed.py`` (``RoeTokenLayoutTest``).
  """

  @dataclass(kw_only=True, slots=True)
  class Config(td.TpuAllToAllTokenDispatcher.Config):
    pass

  def ring_of_experts_unsupported_reason(
      self, device_type: str, hidden_dim: int | None = None
  ) -> str | None:
    del device_type, hidden_dim
    return None

  def _resolve_roe_3d_tokens(self, hidden_dim: int, itemsize: int) -> bool:
    # The reference always moves 2D `[T, D]` tokens (also through the
    # pipeline's staged `dispatch_roe_ag`).
    del hidden_dim, itemsize
    return False

  def _dispatch_ring_of_experts(
      self,
      x_TD: torch.Tensor,
      topk_scores_TK: torch.Tensor,
      topk_expert_ids_TK: torch.Tensor,
      *,
      pre_gathered_ids_GK: torch.Tensor | None = None,
      pre_gathered_scores_GK: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, RoEReferenceDispatchMetadata]:
    assert self.ep_mesh is not None
    with maybe_set_sparse_mesh():
      pg = self.ep_mesh.get_group()
      with torch.no_grad():
        if pre_gathered_ids_GK is not None:
          ids_all_GK = pre_gathered_ids_GK
        else:
          ids_i32_TK = topk_expert_ids_TK.to(torch.int32).contiguous()
          with annotate_region(MOE_ROUTING):
            # Looked up on the module so tests can patch the collective.
            ids_all_GK = td._ep_all_gather_impl(ids_i32_TK, self.ep_mesh, pg)
      with annotate_region(MOE_EP_DISPATCH):
        x_all_GD = td._EpAllGather.apply(x_TD, self.ep_mesh, pg)
        if pre_gathered_scores_GK is not None:
          scores_all_GK = pre_gathered_scores_GK
        else:
          scores_all_GK = td._EpAllGather.apply(
              topk_scores_TK, self.ep_mesh, pg
          )
    return self.dispatch_roe_gather(x_all_GD, scores_all_GK, ids_all_GK, x_TD)

  def dispatch_roe_gather(
      self,
      x_all_GD: torch.Tensor,
      scores_all_GK: torch.Tensor,
      ids_all_GK: torch.Tensor,
      x_TD: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, RoEReferenceDispatchMetadata]:
    """The routing and expert gather of the all-gathered tokens, in PyTorch.

    The reference for the staged (pipelined) Ring-of-Experts path, whose
    all-gather stage is the production ``dispatch_roe_ag``.
    """
    assert self.ep_mesh is not None
    ep_size = self.ep_mesh.size()
    e = self.num_experts // ep_size
    num_tokens, hidden_dim = x_TD.shape
    g_tokens = ep_size * num_tokens
    num_routed = num_tokens * self.top_k
    worst_case_cap = ep_size * max(num_routed, 1)
    cap = self._ep_buffer_capacity(num_routed, ep_size)
    is_capped = cap < worst_case_cap

    with maybe_set_sparse_mesh():
      with torch.no_grad():
        rank_idx_i32 = self._get_ep_local_rank_tensor(x_TD).to(torch.int32)
        with annotate_region(MOE_ROUTING):
          ids_flat_M = ids_all_GK.reshape(-1)
          rel_ids_M = ids_flat_M - rank_idx_i32 * e
          is_local_M = (rel_ids_M >= 0) & (rel_ids_M < e)
          sort_key_M = torch.where(
              is_local_M,
              rel_ids_M,
              torch.full_like(rel_ids_M, e),
          )
          perm_M = torch.argsort(sort_key_M, stable=True)
        local_mask_sorted_M = torch.index_select(is_local_M, 0, perm_M)
        if cap < ids_flat_M.shape[0]:
          within_cap_M = (
              torch.arange(ids_flat_M.shape[0], device=perm_M.device) < cap
          )
          local_mask_sorted_M = local_mask_sorted_M & within_cap_M
        all_counts_ep1 = torch.histc(
            sort_key_M.float(),
            bins=e + 1,
            min=0,
            max=e + 1,
        ).to(torch.int32)
        unclamped_local_counts_e = all_counts_ep1[:e]
        unclamped_count = unclamped_local_counts_e.sum(dtype=torch.int32)
        overflow_tables = None
        if is_capped and e > 0:
          cum_e = unclamped_local_counts_e.cumsum(dim=0, dtype=torch.int32)
          clamped_cum_e = torch.clamp(cum_e, max=cap)
          prev_clamped_e = torch.nn.functional.pad(clamped_cum_e[:-1], (1, 0))
          num_global_tokens_per_local_expert_e = clamped_cum_e - prev_clamped_e
          valid_count = clamped_cum_e[-1]
          dropped_count = unclamped_count - valid_count
          if self.ep_overflow_mode == "chunked":
            # The overflow tail runs the routes past `cap` in combine.
            overflow_tables = (
                perm_M.to(torch.int32),
                unclamped_local_counts_e,
                unclamped_count,
            )
            dropped_count = valid_count.new_zeros(())
        else:
          num_global_tokens_per_local_expert_e = unclamped_local_counts_e
          valid_count = unclamped_count
          dropped_count = valid_count.new_zeros(())
        self._record_dropped_count(
            x_TD,
            dropped_count,
            (
                unclamped_count - valid_count
                if self.ep_overflow_mode == "chunked"
                else None
            ),
        )

      if g_tokens == 0:
        routed_input_RD = x_TD.new_zeros((cap, hidden_dim))
        token_indices_M = perm_M
        scores_sorted_M = scores_all_GK.reshape(-1)
        row_scale_R = (
            x_TD.new_zeros((cap,), dtype=scores_sorted_M.dtype)
            if self._scale_before_down_proj
            else None
        )
      else:
        routed_input_MD, token_indices_M, scores_sorted_M = (
            td._LocalReorder.apply(
                x_all_GD,
                scores_all_GK,
                perm_M,
                self.top_k,
            )
        )
        zero_x = torch.zeros(
            (), dtype=routed_input_MD.dtype, device=routed_input_MD.device
        )
        zero_s = torch.zeros(
            (), dtype=scores_sorted_M.dtype, device=scores_sorted_M.device
        )
        scores_sorted_M = torch.where(
            local_mask_sorted_M, scores_sorted_M, zero_s
        )
        routed_input_RD = torch.where(
            local_mask_sorted_M[:cap].unsqueeze(-1),
            routed_input_MD[:cap],
            zero_x,
        )
        row_scale_R = (
            scores_sorted_M[:cap] if self._scale_before_down_proj else None
        )

      metadata = RoEReferenceDispatchMetadata(
          token_indices_experts_sorted_N=token_indices_M,
          valid_count=valid_count,
          dropped_count=dropped_count,
          row_scale_R=row_scale_R,
          topk_scores_experts_sorted_N=scores_sorted_M,
          num_global_tokens=g_tokens,
          local_mask_sorted_M=local_mask_sorted_M,
          overflow=self._overflow_routing(
              overflow_tables, x_all_GD, scores_all_GK, cap
          ),
      )
      return routed_input_RD, num_global_tokens_per_local_expert_e, metadata

  def _combine_ring_of_experts(
      self,
      routed_output_RD: torch.Tensor,
      metadata: td.TpuEpDispatchMetadata,
      x_TD: torch.Tensor,
  ) -> torch.Tensor:
    assert self.ep_mesh is not None
    partial_GD = self._roe_unsort_only(routed_output_RD, metadata, x_TD)
    if partial_GD is None:
      return x_TD.new_zeros(x_TD.shape)
    with maybe_set_sparse_mesh():
      pg = self.ep_mesh.get_group()
      return td._EpReduceScatter.apply(partial_GD, self.ep_mesh, pg)

  def _roe_unsort_only(
      self,
      routed_output_RD: torch.Tensor,
      metadata: td.TpuEpDispatchMetadata,
      x_TD: torch.Tensor,
  ) -> torch.Tensor | None:
    """Weights, unsorts and reduces to the `[G, D]` partial sum, in PyTorch.

    Includes the chunked overflow tail; the reduce-scatter is the caller's
    (``combine_roe_rs`` in the staged path). ``None`` without tokens.
    """
    del x_TD
    assert isinstance(metadata, RoEReferenceDispatchMetadata), type(metadata)
    if metadata.num_global_tokens == 0:
      return None

    with maybe_set_sparse_mesh():
      total_slots = metadata.local_mask_sorted_M.shape[0]
      if routed_output_RD.shape[0] < total_slots:
        routed_output_MD = torch.nn.functional.pad(
            routed_output_RD, (0, 0, 0, total_slots - routed_output_RD.shape[0])
        )
      else:
        routed_output_MD = routed_output_RD[:total_slots]
      zero_y = torch.zeros(
          (), dtype=routed_output_MD.dtype, device=routed_output_MD.device
      )
      masked_output_MD = torch.where(
          metadata.local_mask_sorted_M.unsqueeze(-1), routed_output_MD, zero_y
      )
      if metadata.row_scale_applied:
        weighted_MD = masked_output_MD
      elif self.fuse_route_score_backward:
        weighted_MD = td.scale_route_weights(
            masked_output_MD,
            metadata.topk_scores_experts_sorted_N,
        )
      else:
        weighted_MD = (
            masked_output_MD.float()
            * metadata.topk_scores_experts_sorted_N.reshape(-1, 1)
        ).to(masked_output_MD.dtype)
      partial_GD = td.stable_grouped_reduce(
          weighted_MD,
          metadata.token_indices_experts_sorted_N,
          self.top_k,
      )
      return self._apply_overflow_tail(partial_GD, metadata)


def local_routing(
    ids_flat_M: torch.Tensor,
    rank_idx: torch.Tensor,
    num_local_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """``(slot_order_M, group_sizes_e, count_total)`` of this rank's local routes.

  Test-only ``EpOverflowRouting`` tables: local routes first, in local expert
  order (stable), like the reference dispatcher's ``perm_M``.

  ``ids_flat_M`` holds the global expert id of every all-gathered slot and
  ``rank_idx`` this rank's EP index (shape ``[1]`` or ``[]``).
  """
  with torch.no_grad():
    e = num_local_experts
    rel_M = (
        ids_flat_M.to(torch.int32) - rank_idx.to(torch.int32).reshape(()) * e
    )
    is_local_M = (rel_M >= 0) & (rel_M < e)
    key_M = torch.where(is_local_M, rel_M, torch.full_like(rel_M, e))
    slot_order_M = torch.argsort(key_M, stable=True).to(torch.int32)
    counts_ep1 = torch.zeros(
        (e + 1,), dtype=torch.int32, device=ids_flat_M.device
    ).scatter_add_(0, key_M.long(), torch.ones_like(key_M))
    group_sizes_e = counts_ep1[:e]
    count_total = group_sizes_e.sum(dtype=torch.int32)
  return slot_order_M, group_sizes_e, count_total


__all__ = [
    "ReferenceRoETokenDispatcher",
    "RoEReferenceDispatchMetadata",
    "local_routing",
]
