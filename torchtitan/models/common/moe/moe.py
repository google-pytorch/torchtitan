# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, cast, Literal, Protocol

import spmd_types as spmd

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch_remat as remat
from torch.distributed.device_mesh import DeviceMesh
from torch.fx.traceback import annotate_fn
from torch.optim import Optimizer

from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.distributed.local_compile import local_compile
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import (
    maybe_set_sparse_mesh,
    spmd_dense_sp_enabled,
    spmd_local_context,
    spmd_mesh_group,
    spmd_mesh_size,
    spmd_sparse_mesh,
)
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import (
    BinaryActivationFn,
    Sigmoid,
    SwiGLU,
    UnaryActivationFn,
)
from torchtitan.models.common.aux_loss import _AuxLossInjection, AuxLoss
from torchtitan.models.common.feed_forward import DenseFeedForward, FeedForward
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear

from .token_dispatcher import (
    EPDispatchMetadata,
    HybridEPTokenDispatcher,
    LocalTokenDispatcher,
)

# Shape suffix legend
# (https://medium.com/@NoamShazeer/shape-suffixes-good-coding-style-f836e72e24fd):
#   T = num tokens, D = model dimension,
#   F = hidden (FFN intermediate) dimension, E = num experts,
#   B = histogram bins,
#   e = num local experts (E / EP, used in token dispatcher for
#       per-local-expert token counts after EP dispatch /_permute),
#   K = top-k, N = routed tokens (T*K),
#   R = routed tokens assigned to local experts,
#   O = expert output features, I = expert input features
#       (roles, not model dims: the _grouped_mm seam takes the expert
#        weight in its stored (E, O, I) orientation, which is (E, F, D)
#        for the up/gate projections and (E, D, F) for the down one)


# BEGIN PR3000 cherry-pick from db0c4a456b2fd3377f68a4f0cddef015e83ae10e.
# Keep the load-balance math in this block in sync with the upstream PR. The
# module plumbing is adapted to d771abb0, which moved MoE auxiliary losses into
# the router (``TokenChoiceTopKRouter.Config.aux_loss``).
def _sequence_wise_load_balance_loss(
    scores_BLE: torch.Tensor,
    routing_map_BLE: torch.Tensor,
    top_k: int,
    aux_loss_coeff: float,
    *,
    cp_mesh: DeviceMesh | None = None,
    tp_mesh: DeviceMesh | None = None,
) -> torch.Tensor:
    """Sequence-wise auxiliary load-balance loss (DeepSeek-V3 Eqs 17-20).

    For each sequence, compute f_i * p_i across that sequence's expert
    probability scores, then average the resulting load-balance losses over the
    batch.

    With sequence partitioning, counts_BE starts as per-batch,
    per-sequence-shard expert counts and is all-reduced across sequence-shard
    groups (CP, and TP when EP enables sequence parallelism) to get full-sequence
    expert counts.
    """
    B, L, num_experts = scores_BLE.shape
    denom = scores_BLE.sum(dim=-1, keepdim=True) + 1e-20
    probs_BLE = scores_BLE / denom
    prob_sums_BE = probs_BLE.sum(dim=1)
    counts_BE = routing_map_BLE.sum(dim=1).to(dtype=scores_BLE.dtype)

    counts_BE = _all_reduce_expert_counts(
        counts_BE,
        reduction="sequence",
        dp_mesh=None,
        cp_mesh=cp_mesh,
        tp_mesh=tp_mesh,
    )
    # clamp_min: a fully padded sequence (padding_mask_T) has no routed tokens.
    num_tokens_B = (counts_BE.sum(dim=1) / top_k).clamp_min(1)

    p_BE = prob_sums_BE / num_tokens_B.unsqueeze(1)
    f_BE = counts_BE * (num_experts / (top_k * num_tokens_B.unsqueeze(1)))
    return (f_BE * p_BE).sum(dim=1).mean() * aux_loss_coeff


def _batch_wise_load_balance_loss(
    scores_BLE: torch.Tensor,
    routing_map_BLE: torch.Tensor,
    top_k: int,
    aux_loss_coeff: float,
    *,
    dp_mesh: DeviceMesh | None = None,
    cp_mesh: DeviceMesh | None = None,
    tp_mesh: DeviceMesh | None = None,
    num_tokens_per_expert: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batch-wise auxiliary load-balance loss.

    Computes f_i * p_i using expert frequency across the global batch. Counts
    start as an [E] per-expert count for the local batch and sequence shard, then
    are all-reduced across DP and sequence-shard groups (CP, and TP when EP
    enables sequence parallelism) to get global-batch expert counts.
    """
    B, L, num_experts = scores_BLE.shape
    if num_tokens_per_expert is None:
        num_tokens_per_expert = routing_map_BLE.sum(dim=(0, 1))
    probs_BLE = scores_BLE / (scores_BLE.sum(dim=-1, keepdim=True) + 1e-20)
    prob_sums_E = probs_BLE.sum(dim=(0, 1))

    num_tokens_per_expert = num_tokens_per_expert.to(scores_BLE.dtype)
    global_num_tokens_per_expert = _all_reduce_expert_counts(
        num_tokens_per_expert,
        reduction="batch",
        dp_mesh=dp_mesh,
        cp_mesh=cp_mesh,
        tp_mesh=tp_mesh,
    )
    global_tokens = (global_num_tokens_per_expert.sum() / top_k).clamp_min(1)

    # DP contributes through summed gradients and scaled_coeff, so p_i uses the
    # non-DP token count for this local batch contribution.
    dp_degree = dp_mesh.size() if dp_mesh is not None else 1
    local_non_dp_tokens = global_tokens / dp_degree
    p_i = prob_sums_E / local_non_dp_tokens
    f_i = global_num_tokens_per_expert * (
        num_experts / (top_k * global_tokens)
    )
    return (f_i * p_i).sum() * aux_loss_coeff


# Labels this all-reduce as region "moe.expert_counts", so a remat policy can save
# its result instead of redoing the all-reduce in backward. Metadata only.
@annotate_fn({"remat_region": "moe.expert_counts"})
def _all_reduce_expert_counts(
    counts: torch.Tensor,
    *,
    reduction: Literal["batch", "sequence"],
    dp_mesh: DeviceMesh | None,
    cp_mesh: DeviceMesh | None,
    tp_mesh: DeviceMesh | None,
) -> torch.Tensor:
    """Sum non-differentiable expert counts over token-partition mesh axes.

    The tensor shape is preserved. For batch-wise loss this is ``[E]``; for
    sequence-wise loss this is ``[B, E]`` so the per-sequence objective never
    reduces across the batch dimension.
    """
    assert not counts.requires_grad, "MoE load-balance counts should not require grad"
    if reduction == "batch":
        assert counts.ndim == 1, (
            f"batch-wise expert counts must be 1D, got {counts.shape}"
        )
        reduce_meshes = (tp_mesh, dp_mesh, cp_mesh)
    else:
        assert reduction == "sequence"
        assert counts.ndim == 2, (
            f"sequence-wise expert counts must be 2D, got {counts.shape}"
        )
        assert dp_mesh is None, "sequence-wise expert counts must not reduce over DP"
        reduce_meshes = (tp_mesh, cp_mesh)

    with torch.no_grad():
        for reduce_mesh in reduce_meshes:
            if reduce_mesh is None:
                continue
            dist.all_reduce(
                counts, group=reduce_mesh.get_group(), op=dist.ReduceOp.SUM
            )
    return counts


class MoELoadBalanceAuxLoss(AuxLoss):
    """MoE auxiliary load-balance loss, configured on the router."""

    @dataclass(kw_only=True, slots=True)
    class Config(AuxLoss.Config):
        type: Literal["sequence_wise", "batch_wise"]
        top_k: int
        global_batch_size: int | None = None
        seq_len: int | None = None

    def __init__(self, config: Config):
        if config.coeff <= 0:
            raise ValueError(
                f"aux_loss.coeff must be > 0, got {config.coeff}. "
                "Set router.aux_loss to None to disable aux loss."
            )
        if config.type not in ("sequence_wise", "batch_wise"):
            raise ValueError(
                f"Unknown aux loss type '{config.type}', "
                f"expected one of ('sequence_wise', 'batch_wise')"
            )
        super().__init__(config)
        # Not reported by ``collect_aux_loss_metrics``; see the class docstring.
        metric_group = (self.reduce_mesh, self.metric_name)
        AuxLoss._group_counts[metric_group] -= 1
        if AuxLoss._group_counts[metric_group] == 0:
            del AuxLoss._group_counts[metric_group]
        # Unused: this loss doesn't call inject(), so drop the base class's
        # metric buffer.
        del self.instance_acc
        self.type = config.type
        self.global_batch_size = config.global_batch_size
        self.seq_len = config.seq_len
        self.top_k = config.top_k
        self.dp_mesh: DeviceMesh | None = None
        self.cp_mesh: DeviceMesh | None = None
        self.tp_mesh: DeviceMesh | None = None
        self.collect_routing_metrics = False

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        # No buffers: the base class's instance_acc is dropped in __init__.
        pass

    def set_meshes(
        self,
        *,
        dp_mesh: DeviceMesh | None,
        cp_mesh: DeviceMesh | None,
        tp_mesh: DeviceMesh | None,
    ) -> None:
        self.dp_mesh = dp_mesh
        self.cp_mesh = cp_mesh
        self.tp_mesh = tp_mesh

    def forward(
        self,
        scores_TE: torch.Tensor,
        routing_map_TE: torch.Tensor | None,
        *,
        carrier: torch.Tensor,
        expert_ids_TK: torch.Tensor | None = None,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_experts = scores_TE.size(-1)
        if self.global_batch_size is None:
            raise ValueError(
                "MoELoadBalanceAuxLoss.global_batch_size is not set. Call "
                "update_moe_aux_loss_configs from the model's "
                "update_from_config, which also validates PP and gradient "
                "accumulation."
            )
        seq_len = scores_TE.size(1) if scores_TE.ndim == 3 else self.seq_len
        if seq_len is None:
            raise ValueError(
                "MoELoadBalanceAuxLoss.seq_len is not set. Call "
                "update_moe_aux_loss_configs from the model's "
                "update_from_config."
            )
        if padding_mask_T is not None:
            scores_TE = scores_TE * ~padding_mask_T.unsqueeze(-1)
        local_counts_E = None
        if routing_map_TE is None:
            ids_TK = _mask_padded_expert_ids(expert_ids_TK, padding_mask_T)
            local_counts_E = _tokens_per_expert(ids_TK, num_experts)
        num_local_tokens = scores_TE.numel() // num_experts
        scaled_coeff = (
            self.coeff * num_local_tokens / (self.global_batch_size * seq_len)
        )
        if self.type == "sequence_wise":
            if num_local_tokens % seq_len != 0:
                raise ValueError(
                    f"The router's local token count ({num_local_tokens}) is "
                    f"not a multiple of seq_len ({seq_len}), so it cannot be "
                    "regrouped into whole sequences."
                )
            aux_loss = _sequence_wise_load_balance_loss(
                scores_TE.reshape(-1, seq_len, num_experts),
                routing_map_TE.reshape(-1, seq_len, num_experts),
                self.top_k,
                scaled_coeff,
                cp_mesh=self.cp_mesh,
                tp_mesh=self.tp_mesh,
            )
        else:
            scores_1TE = scores_TE.reshape(1, -1, num_experts)
            aux_loss = _batch_wise_load_balance_loss(
                scores_1TE,
                routing_map_TE.reshape(1, -1, num_experts)
                if routing_map_TE is not None
                else None,
                self.top_k,
                scaled_coeff,
                dp_mesh=self.dp_mesh,
                cp_mesh=self.cp_mesh,
                tp_mesh=self.tp_mesh,
                num_tokens_per_expert=local_counts_E,
            )
            if self.collect_routing_metrics:
                self._last_local_normalized_aux_loss = (
                    aux_loss / scaled_coeff
                ).detach().float()
        if self.collect_routing_metrics:
            self._last_local_tokens_per_expert_E = (
                local_counts_E
                if local_counts_E is not None
                else routing_map_TE.reshape(-1, num_experts).sum(dim=0)
            ).detach().float()
        return _AuxLossInjection.apply(carrier, aux_loss)


def configure_moe_aux_loss_reduction(
    model: nn.Module, parallelism_context
) -> None:
    dp_mesh = parallelism_context.get_optional_mesh("dp")
    cp_mesh = parallelism_context.get_optional_mesh("cp")
    tp_mesh = (
        parallelism_context.get_optional_mesh("tp")
        if parallelism_context.ep_enabled
        else None
    )
    aux_losses = [
        m for m in model.modules() if isinstance(m, MoELoadBalanceAuxLoss)
    ]
    if aux_losses and (cp_mesh is not None or tp_mesh is not None):
        raise NotImplementedError(
            "MoELoadBalanceAuxLoss does not support context parallelism or "
            "tensor parallelism with expert parallelism: it would group the "
            "rank-local tokens into the wrong batch size without error. Use "
            "MicrobatchWiseLoadBalanceLoss, or wait for "
            "pytorch/torchtitan#4772."
        )
    for module in aux_losses:
        module.set_meshes(dp_mesh=dp_mesh, cp_mesh=cp_mesh, tp_mesh=tp_mesh)


# END PR3000 cherry-pick.


def _tokens_per_expert(
    topk_expert_ids_BLK: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Count selected routes without materializing a ``(B, L, E)`` map."""
    return torch.histc(
        topk_expert_ids_BLK.reshape(-1).float(),
        bins=num_experts,
        min=0,
        max=num_experts,
    ).to(torch.int64)


# Fork divergence from upstream pytorch/torchtitan: upstream drops padded tokens
# with boolean indexing (ids[~padding_mask]), whose data-dependent shape does not
# compile on TPU/XLA. Keep this static-shape version when merging upstream.
# TODO: upstream this so the divergence goes away.
def _mask_padded_expert_ids(
    topk_expert_ids_TK: torch.Tensor, padding_mask_T: torch.Tensor | None
) -> torch.Tensor:
    """Send padded tokens' ids to -1, which ``_tokens_per_expert`` ignores.

    Keeps the shape static (no boolean indexing / ``nonzero``), so the count
    compiles on TPU/XLA.
    """
    if padding_mask_T is None:
        return topk_expert_ids_TK
    return topk_expert_ids_TK.masked_fill(padding_mask_T.unsqueeze(-1), -1)


class GroupedExperts(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        hidden_dim: int
        num_experts: int
        activation_fn: BinaryActivationFn.Config = field(default_factory=SwiGLU.Config)

    def __init__(self, config: Config):
        super().__init__()
        self.num_experts = config.num_experts
        self.w1_EFD = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_dim, config.dim)
        )
        self.w2_EDF = nn.Parameter(
            torch.empty(config.num_experts, config.dim, config.hidden_dim)
        )
        self.w3_EFD = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_dim, config.dim)
        )
        self.activation_fn = config.activation_fn.build()

    def forward(
        self,
        x_RD: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
    ) -> torch.Tensor:
        """Raw expert computation without dispatch/combine."""
        offsets_E = torch.cumsum(num_tokens_per_expert_E, dim=0, dtype=torch.int32)
        if spmd.is_type_checking() and spmd_mesh_size("ep") == 1:
            for axis in ("dp", "cp"):
                spmd.mutate_type(offsets_E, axis, src=spmd.P, dst=spmd.V)

        gate_RF = self._grouped_mm(
            A=x_RD.bfloat16(), weight_EOI=self.w1_EFD, offs=offsets_E
        )
        up_RF = self._grouped_mm(
            A=x_RD.bfloat16(), weight_EOI=self.w3_EFD, offs=offsets_E
        )
        h_RF = self.activation_fn(
            torch.stack([gate_RF, up_RF], dim=-2), offsets=offsets_E
        )
        return self._grouped_mm(A=h_RF, weight_EOI=self.w2_EDF, offs=offsets_E).type_as(
            x_RD
        )

    def _grouped_mm(
        self, *, A: torch.Tensor, weight_EOI: torch.Tensor, offs: torch.Tensor
    ) -> torch.Tensor:
        return torch._grouped_mm(A, weight_EOI.bfloat16().transpose(-2, -1), offs=offs)


@local_compile("moe_masked_output_postprocess", batch_invariant=False)
def _masked_output_postprocess(
    postprocess: Module, routed_output_RD: torch.Tensor, offsets_E: torch.Tensor
) -> torch.Tensor:
    """Run ``postprocess`` on non-blocking HybridEP output with capacity rows.

    HybridEP sizes the routed rows to its capacity. Rows past the last offset
    are never written: not by w2 in forward, and not by the combine backward.
    Mask them around the postprocess so its forward stays finite and its
    parameters get no gradient from them. ``torch.where`` also drops NaN
    garbage. Compiling the region fuses both masks into the postprocess kernels.
    """
    row_ids_R = torch.arange(routed_output_RD.shape[0], device=offsets_E.device)
    valid_R1 = (row_ids_R < offsets_E[-1]).unsqueeze(-1)
    routed_output_RD = postprocess(torch.where(valid_R1, routed_output_RD, 0))
    return torch.where(valid_R1, routed_output_RD, 0)


class RoutedExperts(Module):
    """Local SPMD region with first-class grouped expert projections."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        w13: GroupedLinear.Config | None = None
        w2: GroupedLinear.Config | None = None
        token_dispatcher: LocalTokenDispatcher.Config
        activation_fn: BinaryActivationFn.Config = field(default_factory=SwiGLU.Config)
        output_postprocess: Module.Config | None = None
        # Fork divergence from upstream pytorch/torchtitan: upstream dropped the
        # pluggable expert module (#4872). The TPU expert implementations
        # (TpuGroupedExperts, Pallas, Ring-of-Experts) still plug in here; when
        # set, ``w13`` / ``w2`` are None. TODO: retire with the TPU converters.
        inner_experts: GroupedExperts.Config | None = None

        @property
        def num_experts(self) -> int:
            if self.inner_experts is not None:
                # The TPU expert modules may hold only this EP rank's experts;
                # the dispatcher always carries the global count.
                return self.token_dispatcher.num_experts
            assert self.w13 is not None
            return self.w13.group_size

        def __post_init__(self) -> None:
            if self.inner_experts is not None:
                return
            if self.w13 is None or self.w2 is None:
                raise ValueError(
                    "RoutedExperts.Config requires either (w13, w2) or inner_experts"
                )
            if self.w13.group_size != self.w2.group_size:
                raise ValueError("w13 and w2 must contain the same number of experts")
            if self.token_dispatcher.num_experts != self.w13.group_size:
                raise ValueError(
                    "token dispatcher and grouped linears must contain the same "
                    "number of experts"
                )
            if self.w13.in_features != self.w2.out_features:
                raise ValueError("w13 input and w2 output dimensions must match")
            if self.w13.num_linears != 2:
                raise ValueError("w13 output must contain gate and up projections")
            if self.w13.out_features != self.w2.in_features:
                raise ValueError("w13 output and w2 input dimensions must match")
            if self.w2.num_linears != 1:
                raise ValueError("w2 must contain one down projection")

    def __init__(self, config: Config):
        super().__init__()
        if config.inner_experts is not None:
            self.inner_experts = config.inner_experts.build()
        else:
            # Plain attribute, so the TPU dispatchers can test for the
            # pluggable expert module on either layout.
            self.inner_experts = None
            assert config.w13 is not None and config.w2 is not None
            self.w13 = config.w13.build()
            self.w2 = config.w2.build()
            self.activation_fn = config.activation_fn.build()
        self.output_postprocess = (
            config.output_postprocess.build()
            if config.output_postprocess is not None
            else None
        )
        self.token_dispatcher = config.token_dispatcher.build()

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        del buffer_device
        if getattr(self.token_dispatcher, "ep_mesh", None) is None:
            return
        self.token_dispatcher.init_buffer()

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dispatch tokens to experts, compute, combine, and scatter_add.

        When parallelized, ``local_spmd`` (from ``sharding_config``) establishes
        the local SPMD types for the forward body.

        ``padding_mask_T`` is unused: padding rows are dispatched and computed
        like real tokens, and the router already leaves them out of the
        load-balancing statistics.
        """
        # TODO(acisseJZhong): skip padding rows' dispatch, expert compute and
        # combine in the stock token dispatchers too, as Dist-MoE does.
        del padding_mask_T
        (
            routed_input_RD,
            num_global_tokens_per_local_expert_e,
            metadata,
        ) = self.token_dispatcher.dispatch(
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            routing_map_TE,
        )
        if self.inner_experts is not None:
            with maybe_set_sparse_mesh():
                routed_output_RD = self.inner_experts(
                    routed_input_RD,
                    num_global_tokens_per_local_expert_e,
                )
                if self.output_postprocess is not None:
                    routed_output_RD = self.output_postprocess(routed_output_RD)
            return self.token_dispatcher.combine(
                routed_output_RD,
                metadata,
                x_TD,
            )

        offsets_E = torch.cumsum(
            num_global_tokens_per_local_expert_e,
            dim=0,
            dtype=torch.int32,
        )

        with maybe_set_sparse_mesh():
            # w13 and w2 declare their own remat regions (<fqn>.grouped_mm).
            # The bf16 cast reads the dispatched tokens with bare ops.
            remat.recompute_needs_tensor(routed_input_RD)
            gate_up_R2F = self.w13(routed_input_RD.bfloat16(), offsets_E)
            remat.recompute_needs_tensor(gate_up_R2F)
            hidden_RF = self.activation_fn(gate_up_R2F, offsets=offsets_E)
            if (
                isinstance(metadata, EPDispatchMetadata)
                and self.output_postprocess is None
            ):
                routed_output_RD = self.w2(
                    hidden_RF, offsets_E, scores_R=metadata.scores_R
                )
            else:
                routed_output_RD = self.w2(hidden_RF, offsets_E)
            # A real dtype cast and the output postprocess read the w2 output with
            # bare ops, so pin it only then. In the common bf16 case without a
            # postprocess, type_as is a no-op and the w2 output goes straight to
            # the combine region, so an unconditional pin would keep it alive
            # even when w2 and the combine are both saved.
            if (
                routed_output_RD.dtype != routed_input_RD.dtype
                or self.output_postprocess is not None
            ):
                remat.recompute_needs_tensor(routed_output_RD)
            routed_output_RD = routed_output_RD.type_as(routed_input_RD)
            if self.output_postprocess is not None:
                # Non-blocking HybridEP leaves rows past offsets_E[-1] unwritten.
                # DeepEP needs no mask: training uses its compact layout, which
                # has no such rows, and its expand layout runs only without grad.
                if (
                    isinstance(self.token_dispatcher, HybridEPTokenDispatcher)
                    and self.token_dispatcher.non_blocking_capacity_factor is not None
                ):
                    routed_output_RD = _masked_output_postprocess(
                        self.output_postprocess, routed_output_RD, offsets_E
                    )
                else:
                    routed_output_RD = self.output_postprocess(routed_output_RD)
                if isinstance(metadata, EPDispatchMetadata):
                    # A nonlinear postprocess must run before score multiplication.
                    remat.recompute_needs_tensor(routed_output_RD, metadata.scores_R)
                    # Promote the product without saving a float32 output copy.
                    routed_output_RD = (
                        routed_output_RD
                        * metadata.scores_R.reshape(-1, 1).to(torch.float32)
                    ).to(routed_output_RD.dtype)
        out_TD = self.token_dispatcher.combine(
            routed_output_RD,
            metadata,
            x_TD,
        )
        return out_TD


class TokenChoiceTopKRouter(Module):
    """This class implements token-choice routing. In token-choice top-K routing, each token is
    routed to top K experts based on the router scores.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_experts: int
        gate: HiMidLoLinear.Config
        score_func: UnaryActivationFn.Config
        top_k: int = 1
        route_norm: bool = False
        route_norm_epsilon: float = 1e-20
        route_scale: float = 1.0
        aux_loss: AuxLoss.Config | None = None
        freeze_gate: bool = False
        """Keep ``gate.weight`` (and ``gate.bias``, if any) at their loaded values: no gradient,
        no optimizer state. The gate's input still gets gradients."""

        token_count_impl: Literal["histc", "routing_map"] = "histc"
        """How routed tokens are counted per expert. ``"routing_map"`` builds
        upstream's one-hot ``(T, E)`` map with ``zeros_like + scatter_``
        (pytorch/torchtitan#3450) and sums it; ``"histc"`` counts the top-k ids
        directly, skipping that scatter, which is slow on TPU. The map is still
        built when ``aux_loss`` consumes it: any aux loss except the batch-wise
        MoELoadBalanceAuxLoss, which counts the top-k ids itself."""

    def __init__(self, config: Config):
        super().__init__()
        self.gate = config.gate.build()
        if config.freeze_gate:
            self.gate.requires_grad_(False)
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.score_func = config.score_func.build()
        self.route_norm = config.route_norm
        self.route_norm_epsilon = config.route_norm_epsilon
        self.route_scale = config.route_scale
        self.aux_loss = config.aux_loss.build() if config.aux_loss is not None else None
        self.token_count_impl = config.token_count_impl
        # tokens_per_expert_E will be used to track expert usage and to update the expert bias for load balancing
        self.register_buffer(
            "tokens_per_expert_E",
            torch.zeros(config.num_experts, dtype=torch.float32),
            persistent=False,
        )

    # Fork divergence from upstream pytorch/torchtitan: upstream decides
    # build_routing_map once in __init__. Keep this property so assigning
    # router.aux_loss after construction (e.g., in tests/unit_tests/cpu/test_moe.py
    # test_router_masks_padding_only_for_aux_loss) still takes effect; no TPU
    # recipe or converter assigns router.aux_loss post-init.
    # TODO: upstream this (or fix the test) so the divergence goes away.
    @property
    def build_routing_map(self) -> bool:
        """Whether forward materializes the ``[T, E]`` routing map.

        ``token_count_impl="histc"`` skips it, unless an aux loss needs it:
        MoELoadBalanceAuxLoss's batch-wise form counts the top-k ids itself;
        other aux losses consume the map. Evaluated per forward so an
        ``aux_loss`` assigned after construction is honored.
        """
        aux_loss_needs_map = self.aux_loss is not None and not (
            (
                isinstance(self.aux_loss, MoELoadBalanceAuxLoss)
                and self.aux_loss.type == "batch_wise"
            )
            or isinstance(self.aux_loss, BatchWiseLoadBalanceLoss)
        )
        return self.token_count_impl == "routing_map" or aux_loss_needs_map

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            # After ``to_empty()``, the existing buffer records the target device.
            buffer_device = self.tokens_per_expert_E.device
        self.tokens_per_expert_E = torch.zeros(
            self.num_experts,
            dtype=torch.float32,
            device=buffer_device,
        )

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        scores_for_choice_TE = (
            scores_TE if expert_bias_E is None else scores_TE + expert_bias_E
        )
        return torch.topk(
            # TODO(b/510002414): Force sorted=True for TorchTPU Aten kernel compatibility.
            scores_for_choice_TE, k=self.top_k, dim=-1, sorted=True
        ).indices

    def _gather_topk_scores(
        self, scores_TE: torch.Tensor, topk_expert_ids_TK: torch.Tensor
    ) -> torch.Tensor:
        """Gathers the top-k routing scores ``(T, K)`` from ``scores_TE``.

        A hook for backends that want a different gather VJP.
        """
        return scores_TE.gather(dim=-1, index=topk_expert_ids_TK)

    def forward(
        self,
        x_TD: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        *,
        padding_mask_T: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        **router_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Args:
            x_TD: Input ``(T, D)``.
            expert_bias_E: Optional load-balancing bias ``(E,)``.
            padding_mask_T: Boolean ``(T,)`` mask that is true for padding.
                Padding is dropped from the expert counts and the aux loss
                (as upstream). The returned routes still include padding;
                ``MoE.Config.skip_padding_tokens`` drops them after the router.

        Returns:
            topk_scores_TK: Routing scores ``(T, K)``.
            topk_expert_ids_TK: Expert indices ``(T, K)``.
            routing_map_TE: One-hot boolean routing map ``(T, E)``, or None
                with ``token_count_impl="histc"`` (count ``topk_expert_ids_TK``).
        """
        # HiMidLoLinear returns FP32, so configured scoring runs in FP32.
        gate_TE = self.gate(x_TD)
        # The scoring function reads the router gate projection output with bare ops.
        remat.recompute_needs_tensor(gate_TE)
        scores_TE = self.score_func(gate_TE)

        if padding_mask_T is not None:
            if padding_mask_T.dtype != torch.bool:
                raise ValueError(
                    "padding_mask_T must have dtype bool, "
                    f"got {padding_mask_T.dtype}."
                )
            if padding_mask_T.shape != scores_TE.shape[:-1]:
                raise ValueError(
                    "padding_mask_T must have shape matching the routing-map "
                    f"token axis, got {tuple(padding_mask_T.shape)} for scores "
                    f"{tuple(scores_TE.shape)}."
                )

        topk_expert_ids_TK = remat.region(
            self._select_experts,
            "routing_decision",
            recompute=False,
        )(
            scores_TE,
            expert_bias_E,
            padding_mask_T=padding_mask_T,
            **router_kwargs,
        )
        remat.recompute_needs_tensor(topk_expert_ids_TK)
        # The expert bias is only used for routing. The gating value is
        # still derived from the original scores.
        topk_scores_TK = self._gather_topk_scores(scores_TE, topk_expert_ids_TK)

        if self.route_norm:
            denominator_T1 = (
                topk_scores_TK.sum(dim=-1, keepdim=True) + self.route_norm_epsilon
            )
            topk_scores_TK = topk_scores_TK / denominator_T1
        topk_scores_TK = topk_scores_TK * self.route_scale

        # Build a one-hot boolean routing map (T, E) marking the experts each
        # token is routed to. Under TP/SP the router outputs are sharded on the
        # token dimension; scatter_ writes along the replicated expert
        # dimension and therefore needs no redistribution.
        routing_map_TE = (
            torch.zeros_like(scores_TE, dtype=torch.bool).scatter_(
                -1,
                topk_expert_ids_TK,
                True,
            )
            if self.build_routing_map
            else None
        )
        # Keep the full routing map for dispatch, and build the masked view once
        # for all load-balancing statistics. The auxiliary-loss gradient is
        # injected into topk_scores_TK on backward; see ``AuxLoss.inject``.
        # With ``token_count_impl="histc"`` there is no routing map: the
        # counts come from the top-k ids instead.
        if self.training:
            if routing_map_TE is None:
                masked_routing_map_TE = None
                ids_TK = _mask_padded_expert_ids(topk_expert_ids_TK, padding_mask_T)
                masked_counts_E = _tokens_per_expert(ids_TK, self.num_experts)
            else:
                masked_routing_map_TE = (
                    routing_map_TE
                    if padding_mask_T is None
                    else routing_map_TE & ~padding_mask_T.unsqueeze(-1)
                )
                masked_counts_E = masked_routing_map_TE.reshape(
                    -1, self.num_experts
                ).sum(dim=0)
            if not remat.is_recomputing():
                with torch.no_grad():
                    self.tokens_per_expert_E.add_(masked_counts_E)
            if self.aux_loss is not None:
                aux_kwargs: dict[str, Any] = {}
                if isinstance(self.aux_loss, MoELoadBalanceAuxLoss):
                    aux_kwargs["expert_ids_TK"] = topk_expert_ids_TK
                elif aux_loss_denominator is None:
                    raise ValueError("An auxiliary-loss denominator is required.")
                else:
                    aux_kwargs["denominator"] = aux_loss_denominator
                    if (
                        isinstance(self.aux_loss, BatchWiseLoadBalanceLoss)
                        and masked_routing_map_TE is None
                    ):
                        aux_kwargs["expert_counts_E"] = masked_counts_E
                topk_scores_TK = self.aux_loss(
                    scores_TE,
                    masked_routing_map_TE,
                    carrier=topk_scores_TK,
                    padding_mask_T=padding_mask_T,
                    **aux_kwargs,
                )
        return (
            topk_scores_TK,
            topk_expert_ids_TK,
            routing_map_TE,
        )


class RoundRobinTokenChoiceTopKRouter(TokenChoiceTopKRouter):
    """Route token-expert assignments round-robin with exact balance."""

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        pass

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        del expert_bias_E, router_kwargs
        num_tokens = scores_TE.shape[0]
        return (
            torch.arange(
                num_tokens * self.top_k,
                device=scores_TE.device,
                dtype=torch.int64,
            ).reshape(num_tokens, self.top_k)
            % self.num_experts
        )


class QuantileBalancedTopKRouter(TokenChoiceTopKRouter):
    """Top-k router that uses a biased Top-(k+1) cutoff during training."""

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        num_bins: int

    def __init__(self, config: Config):
        super().__init__(config)
        if not isinstance(self.score_func, Sigmoid):
            raise ValueError("Quantile balancing requires sigmoid router scores.")
        self.quantile_balancer = QuantileBalancer.Config(
            num_experts=self.num_experts,
            top_k=self.top_k,
            num_bins=config.num_bins,
        ).build()

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        padding_mask_T: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        if expert_bias_E is None:
            raise ValueError("Quantile balancing requires an expert bias.")
        biased_scores_TE = scores_TE + expert_bias_E
        topk_plus_one_scores, topk_plus_one_expert_ids = torch.topk(
            biased_scores_TE,
            k=self.top_k + 1,
            dim=-1,
            sorted=True,
        )
        if self.training and not remat.is_recomputing():
            self.quantile_balancer.observe(
                scores_TE,
                topk_plus_one_scores[:, self.top_k :],
                expert_bias_E,
                padding_mask_T,
            )
        return topk_plus_one_expert_ids[:, : self.top_k].contiguous()


class QuantileBalancer(Module):
    """Accumulate and recover histogram-based quantile bias updates.

    For scores bounded between zero and one, required expert biases lie between
    the current minimum bias minus one and maximum bias plus one. Each training
    micro-batch is accumulated into uniform bins over that interval.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_experts: int
        top_k: int
        num_bins: int

    def __init__(self, config: Config):
        super().__init__()
        if not 0 < config.top_k < config.num_experts:
            raise ValueError("top_k must be between zero and num_experts.")
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.num_bins = config.num_bins
        self.register_buffer(
            "required_bias_histogram_EB",
            torch.zeros(config.num_experts, config.num_bins, dtype=torch.int32),
            persistent=False,
        )

    def observe(
        self,
        scores_TE: torch.Tensor,
        cutoff_T1: torch.Tensor,
        expert_bias_E: torch.Tensor,
        padding_mask_T: torch.Tensor | None,
    ) -> None:
        """Accumulate required-bias histograms for one local micro-batch."""
        if not self.training:
            return

        with spmd.no_typecheck(), torch.no_grad():
            lower_bound = expert_bias_E.min() - 1.0
            bin_width = (
                expert_bias_E.max() - expert_bias_E.min() + 2.0
            ) / self.num_bins
            required_bias_TE = cutoff_T1 - scores_TE
            bin_indices_TE = torch.floor(
                (required_bias_TE - lower_bound) / bin_width
            ).to(torch.int64)
            bin_indices_ET = bin_indices_TE.clamp_(0, self.num_bins - 1).transpose(0, 1)
            histogram_updates_ET = torch.ones_like(
                bin_indices_ET,
                dtype=self.required_bias_histogram_EB.dtype,
            )
            if padding_mask_T is not None:
                histogram_updates_ET = histogram_updates_ET * (
                    ~padding_mask_T
                ).unsqueeze(0)
            self.required_bias_histogram_EB.scatter_add_(
                1,
                bin_indices_ET,
                histogram_updates_ET,
            )

    def estimate_expert_bias(
        self,
        histogram_EB: torch.Tensor,
        expert_bias_E: torch.Tensor,
    ) -> torch.Tensor:
        """Estimate the next mean-centered expert bias from the histogram."""
        counts_E = histogram_EB.sum(dim=-1, dtype=torch.int64)
        target_count_E = counts_E.float() * (self.top_k / self.num_experts)
        cumulative_counts_EB = histogram_EB.cumsum(dim=-1, dtype=torch.int64)
        target_rank_E = target_count_E.ceil().to(torch.int64)
        target_bin_E = (cumulative_counts_EB < target_rank_E.unsqueeze(-1)).sum(dim=-1)

        target_bin_E1 = target_bin_E.unsqueeze(-1)
        counts_in_bin_E = histogram_EB.gather(-1, target_bin_E1).squeeze(-1)
        counts_before_E = (
            cumulative_counts_EB.gather(-1, target_bin_E1).squeeze(-1) - counts_in_bin_E
        )
        # Fork divergence from upstream pytorch/torchtitan: upstream divides by
        # ``counts_in_bin_E`` unguarded. When every token of the step is padding
        # the histogram is empty, the division is 0 / 0, and the optimizer
        # pre-hook copies the NaN into ``expert_bias_E`` for good. An expert
        # with no observations keeps its current bias instead. The clamp only
        # changes the empty case: the target bin of a non-empty histogram holds
        # at least one count.
        fraction_E = (
            target_count_E - counts_before_E.float()
        ) / counts_in_bin_E.float().clamp(min=1)

        bin_width = (expert_bias_E.max() - expert_bias_E.min() + 2.0) / self.num_bins
        quantile_position_E = target_bin_E.float() + fraction_E
        next_expert_bias_E = (
            quantile_position_E - quantile_position_E.mean()
        ) * bin_width
        return torch.where(
            counts_E > 0,
            next_expert_bias_E,
            expert_bias_E.to(next_expert_bias_E.dtype),
        )

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            buffer_device = self.required_bias_histogram_EB.device
        with torch.device(buffer_device):
            self.required_bias_histogram_EB = torch.zeros(
                self.num_experts,
                self.num_bins,
                dtype=torch.int32,
            )


@local_compile("moe_aux_loss", batch_invariant=False)
def _microbatch_load_balance_local_stats(
    scores_TE: torch.Tensor,
    routing_map_TE: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute local counts and score sums without a compiled ``[T, E]`` temporary."""
    counts_E = (
        routing_map_TE.to(scores_TE.dtype)
        .reshape(-1, scores_TE.shape[-1])
        .sum(dim=0)
    )
    probs_TE = F.normalize(scores_TE, p=1, dim=-1)
    if padding_mask_T is not None:
        probs_TE = probs_TE * ~padding_mask_T.unsqueeze(-1)
    return counts_E, probs_TE.reshape(-1, probs_TE.shape[-1]).sum(dim=0)


class MicrobatchWiseLoadBalanceLoss(AuxLoss):
    """Per-forward MoE load-balance gradient (DeepSeek-V3 Sec 2.1.2 Eqs 17-20).

    The balancing unit is one forward's folded token stream (a DP-local
    microbatch).  Global (corpus-level) balance is left to the
    auxiliary-loss-free bias path (``expert_bias_E``); this loss only
    discourages extreme load imbalance within individual forwards (samples),
    per the DeepSeek-V3 design (Sec 2.1.2, "Complementary Sequence-Wise
    Auxiliary Loss").

    With ``E`` experts, top-``K`` selection and ``T`` valid tokens per forward:

    Eq. 18: ``f_i = (E / (K T)) * sum_t 1[token t routes to expert i]``
    Eq. 19: ``p_i = (1 / T) * sum_t s'_t,i``,
            where ``s'_t,i = s_t,i / sum_j s_t,j`` is the per-token
            normalized score.
    Eq. 17: ``L_bal = sum_i f_i * p_i``

    The returned value is ``T * L_bal`` (token-mode): Eqs 17-20 define a
    per-token-normalized value, while ``AuxLoss`` scales every auxiliary
    loss by the reciprocal of the step's global routing-token count, so the
    sum-type form keeps the injected weight at ``coeff * L_bal``.

    The counts (Eq. 18) and normalized-score sums (Eq. 19) are sums over the
    folded token dim, hence Partial over the mesh axes that shard it (CP
    always, plus TP under EP).  They are all-reduced to Invariant before
    the formula, so every rank computes the same per-forward loss.  The
    one-hot counts are non-differentiable: the gradient reaches the router
    only through the normalized-score sums and the top-k score carrier.
    ``T`` is the forward's token count: the code evaluates Eq. 18 in the
    T-free form ``f_i = E * counts_i / sum_j counts_j``, which equals
    ``(E / (K T)) * counts_i`` because each token contributes K entries, so
    ``sum_j counts_j = K T``.  That needs no shape or mesh-degree assumption
    and follows any masking the router applies to the routing map.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(AuxLoss.Config):
        """Same fields as ``AuxLoss.Config``; this loss adds no knobs.

        A distinct Config is required even without new fields: ``Config.build()``
        constructs the class that owns the config (``__init_subclass__`` sets
        ``_owner``), so a router configured with ``AuxLoss.Config`` would
        build a plain ``AuxLoss``, which has no ``forward``.
        """

    def forward(
        self,
        scores_TE: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        carrier: torch.Tensor,
        padding_mask_T: torch.Tensor | None = None,
        denominator: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the per-forward balance loss and inject its gradient.

        Args:
            scores_TE: Router scores ``(T, E)`` for the forward's tokens.
            routing_map_TE: One-hot routing map ``(T, E)`` for the same tokens,
                as counted by the router.
            carrier: Tensor whose backward path carries the injected
                gradient (the router's top-k scores).
            padding_mask_T: Boolean ``(T,)`` mask that is true for padding.

        Returns:
            ``carrier`` unchanged (identity forward).
        """
        # Mark DP local for the counts arithmetic: each DP rank owns an
        # independent token stream, so DP must not be reduced; only the
        # global axes that shard the stream (CP, TP under EP) are.
        with spmd_local_context("dp"):
            E = scores_TE.size(-1)
            # Eq. 18: per-expert routing frequency counts_i over the forward's
            # tokens, then f_i = E * counts_i / sum_j counts_j (so
            # sum_i f_i = E).  The latter is the (E / (K T)) form with
            # T = sum_j counts_j / K, so it needs no token count, shape or mesh
            # degree and follows any masking the router applies to the map.
            # The map is cast to float before the reduction: casting a Partial
            # tensor is non-linear and rejected by spmd_types.
            local_counts_E, local_prob_sums_E = _microbatch_load_balance_local_stats(
                scores_TE,
                routing_map_TE,
                padding_mask_T,
            )
            counts_E = self._reduce_token_partials(local_counts_E)
            f_E = F.normalize(counts_E, p=1, dim=0) * E

            # Eq. 19: p_i = (1/T) sum_t s'_t,i, the per-token L1-normalized
            # scores.  F.normalize's eps clamp only guards an all-zero score
            # row: the scores are non-negative, so the norm is a plain sum.
            p_E = self._reduce_token_partials(local_prob_sums_E)

            # Eq. 17: L_bal = sum_i f_i * p_i
            loss = (f_E * p_E).sum()
            return self.inject(loss, carrier=carrier, denominator=denominator)


class BatchWiseLoadBalanceLoss(AuxLoss):
    """Rolling batch-wise MoE load-balance gradient.

    On forward ``m``, routing frequencies use cumulative expert counts from
    forwards ``[0, m]`` in the current optimizer step. Normalized-score sums
    remain local to forward ``m``. Expert counts are global across DP and every
    axis that shards tokens; normalized-score sums are reduced only across
    token shards within one DP coordinate because DP gradient reduction combines
    their additive contributions.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(AuxLoss.Config):
        num_experts: int
        """Number of routed experts; sizes the rolling expert-count buffer."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.num_experts = config.num_experts
        self.type = "batch_wise"
        self.collect_routing_metrics = False
        self._counts_already_global = True
        self.dp_mesh = None
        self.cp_mesh = None
        self.tp_mesh = None
        self.register_buffer(
            "_cumulative_expert_counts_E",
            torch.zeros(self.num_experts, dtype=torch.float32),
            persistent=False,
        )

    def _reset_accumulators(self) -> None:
        super()._reset_accumulators()
        self._cumulative_expert_counts_E.zero_()

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        super()._init_self_buffers(buffer_device=buffer_device)
        if buffer_device is None:
            buffer_device = self._cumulative_expert_counts_E.device
        self._cumulative_expert_counts_E = torch.zeros(
            self.num_experts, dtype=torch.float32, device=buffer_device
        )

    def _accumulate_expert_counts(self, counts_E: torch.Tensor) -> torch.Tensor:
        """Add this forward's global expert counts and return the rolling sum."""
        # Counts define the non-differentiable global routing frequency, so
        # every DP coordinate must use the same value.
        global_counts_E = self._reduce_token_partials(counts_E, include_dp_axis=True)
        # The buffer is allocated at build time without an SPMD type; update it
        # outside the checker and type the snapshot like the counts it sums.
        with torch.no_grad(), spmd.no_typecheck():
            self._cumulative_expert_counts_E.add_(global_counts_E)
            cumulative_counts_E = self._cumulative_expert_counts_E.clone().to(
                global_counts_E.dtype
            )
        spmd.assert_type_like(cumulative_counts_E, global_counts_E)
        return cumulative_counts_E

    def forward(  # pyrefly: ignore [bad-override]
        self,
        scores_TE: torch.Tensor,
        routing_map_TE: torch.Tensor | None,
        *,
        carrier: torch.Tensor,
        padding_mask_T: torch.Tensor | None = None,
        denominator: torch.Tensor,
        expert_counts_E: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute batch-wise balance and inject its router gradient."""
        E = scores_TE.size(-1)
        if routing_map_TE is not None:
            # Cast before summing: casting a Partial tensor is non-linear and
            # rejected by spmd_types.
            counts_E = routing_map_TE.to(scores_TE.dtype).reshape(-1, E).sum(dim=0)
        elif expert_counts_E is not None:
            # ``expert_counts_E`` holds integer per-expert counts from
            # ``_tokens_per_expert`` (already Partial on token-sharded axes).
            with torch.no_grad(), spmd.no_typecheck():
                counts_E = expert_counts_E.to(scores_TE.dtype)
            spmd.assert_type_like(counts_E, expert_counts_E)
        else:
            raise ValueError(
                "BatchWiseLoadBalanceLoss requires routing_map_TE or expert_counts_E."
            )

        # The rolling-count update is a forward side effect, and the snapshot
        # must match the original forward even if later microbatches' forwards
        # run before this one's checkpoint replay (pipeline schedules). A
        # retained torch_remat region skips the update, the count all-reduce,
        # and the snapshot read during recompute and reuses the
        # original snapshot.
        cumulative_counts_E = remat.region(
            self._accumulate_expert_counts,
            self.remat_region_name("expert_counts"),
            recompute=False,
        )(counts_E)
        remat.recompute_needs_tensor(cumulative_counts_E)
        f_E = F.normalize(cumulative_counts_E, p=1, dim=0) * E
        if spmd_mesh_size("dp") > 1:
            # f_E is identical on every DP coordinate after the count
            # all-reduce, but it weights a DP-local score contribution below.
            # Reinterpret it as Replicate so the type system permits I * V.
            # Counts are non-differentiable, so the conversion's backward
            # reduction cannot affect router gradients.
            f_E = spmd.convert(f_E, "dp", src=spmd.I, dst=spmd.R)

        # CP and TP-under-EP partition one DP coordinate's token stream. DP
        # remains local here because parameter-gradient reduction combines
        # these additive score-sum contributions across DP coordinates.
        with spmd_local_context("dp"):
            prob_sums_E = self._norm_sum_scores_over_tokens(scores_TE, padding_mask_T)
            prob_sums_E = self._reduce_token_partials(prob_sums_E)
            loss = (f_E * prob_sums_E).sum()
            out = self.inject(loss, carrier=carrier, denominator=denominator)
        if self.collect_routing_metrics:
            with torch.no_grad(), spmd.no_typecheck():
                self._last_local_tokens_per_expert_E = (
                    cumulative_counts_E.detach().float()
                )
                self._last_local_normalized_aux_loss = (
                    loss / denominator.clamp_min(1)
                ).detach().float()
        return out


class MoE(FeedForward):
    """Mixture of Experts layer.

    The forward pass proceeds as:
    1. Router computes expert assignments.
    2. RoutedExperts.forward() enters a local SPMD region, then handles:
       a. dispatch (TokenDispatcher) — reorder tokens by expert assignment.
          With EP, also performs all-to-all communication to send tokens
          to expert-owning ranks.
       b. expert computation (W13, activation, and W2 on local tensors)
       c. combine (TokenDispatcher) — reverse the dispatch reordering.
          - LocalTokenDispatcher (no EP): scatter_add only.
          - AllToAll: all-to-all communication, then scatter_add.
          - DeepEP: combine_tokens followed by backend synchronization.
          - HybridEP: synchronous combine_tokens.
    3. Shared experts compute their output.
    4. Routed and shared expert outputs are summed.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        num_experts: int = 8
        routed_experts: RoutedExperts.Config
        router: TokenChoiceTopKRouter.Config
        load_balance_coeff: float | None = 1e-3
        freeze_expert_bias: bool = False
        """Route with ``expert_bias_E`` but never update it: no balancing hook is registered.
        ``load_balance_coeff=None`` instead removes the bias from routing."""
        shared_experts: DenseFeedForward.Config | None = None
        # Fork divergence from upstream pytorch/torchtitan: skip padded tokens in routing.
        skip_padding_tokens: bool = False

        def __post_init__(self) -> None:
            expert_counts = {
                "moe": self.num_experts,
                "router": self.router.num_experts,
                "routed_experts": self.routed_experts.num_experts,
            }
            if len(set(expert_counts.values())) != 1:
                raise ValueError(
                    "MoE expert counts must match: "
                    + ", ".join(
                        f"{owner}={count}" for owner, count in expert_counts.items()
                    )
                )

    def __init__(self, config: Config):
        super().__init__()

        self.num_experts = config.num_experts
        self.skip_padding_tokens = config.skip_padding_tokens
        self.routed_experts = config.routed_experts.build()
        self.router = config.router.build()
        self.shared_experts = (
            config.shared_experts.build() if config.shared_experts is not None else None
        )

        # define fields for auxiliary-loss-free load balancing (https://arxiv.org/abs/2408.15664)
        # NOTE: router.tokens_per_expert_E is accumulated in the router forward pass.
        #       expert_bias_E is updated outside the model in an optimizer step pre hook
        #       to work with gradient accumulation.
        self.load_balance_coeff = config.load_balance_coeff
        self.freeze_expert_bias = config.freeze_expert_bias
        if self.load_balance_coeff is not None and isinstance(
            self.router.aux_loss, MoELoadBalanceAuxLoss
        ):
            raise ValueError(
                "load_balance_coeff and router.aux_loss (MoELoadBalanceAuxLoss) "
                "are mutually exclusive"
            )
        if self.load_balance_coeff is not None:
            assert self.load_balance_coeff > 0.0
            self.register_buffer(
                "expert_bias_E",
                torch.zeros(self.num_experts, dtype=torch.float32),
                persistent=True,
            )
        else:
            self.expert_bias_E = None

    def forward(
        self,
        x_TD: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        """
        Args:
            x_TD: Input ``(T, D)``.
            padding_mask_T: Boolean ``(T,)`` mask that is true for padding.
                Padding is masked out of the router's expert counts and aux
                loss, as upstream, and is still dispatched and computed. With
                ``Config.skip_padding_tokens`` padding is also skipped in
                dispatch and compute, which implements upstream's TODO: padded
                tokens get a sentinel expert id, so the grouped matmuls skip
                the padded tail, and the padded output rows are zeroed. The
                skip needs EP=1, or EP>1 with a token dispatcher that supports
                padding sentinels (``accepts_padding_sentinel``); other EP
                dispatchers raise NotImplementedError. Any mask shape with one
                entry per token is reshaped to the token axes.

        Returns:
            Output ``(T, D)``.

        The MoE wrapper owns the TP transitions shared across its router,
        routed-expert, and shared-expert branches. Routed expert computation
        runs in a local SPMD region. When EP internally sequence-shards tokens
        across TP, the caller must provide a TP-divisible token count.
        """
        if padding_mask_T is not None and padding_mask_T.dtype != torch.bool:
            raise ValueError(
                "padding_mask_T must have dtype bool, "
                f"got {padding_mask_T.dtype}."
            )
        # Fork divergence from upstream pytorch/torchtitan: accept 3D (B, L, D)
        # inputs (e.g. from the TPU unflatten shim) by flattening to (T, D) and
        # restoring the leading shape on return.
        orig_shape = None
        if x_TD.ndim > 2:
            orig_shape = x_TD.shape
            x_TD = x_TD.reshape(-1, orig_shape[-1])
            if padding_mask_T is not None and padding_mask_T.ndim > 1:
                padding_mask_T = padding_mask_T.reshape(-1)
        (
            routed_x_TD,
            routed_padding_mask_T,
        ) = self._maybe_shard_routed_branch_inputs_across_tp(x_TD, padding_mask_T)
        if routed_padding_mask_T is not None:
            # Fork divergence from upstream pytorch/torchtitan: upstream passes
            # the mask to the router as is, which requires the exact shape of
            # the token axes. Here any mask with one entry per token is taken
            # (a flat ``(T,)`` mask for ``(B, L, D)`` input, or ``(B, L)`` for
            # flat input) and reshaped to the token axes. Keep when merging
            # upstream.
            if routed_padding_mask_T.shape != routed_x_TD.shape[:-1]:
                num_tokens = routed_x_TD.numel() // routed_x_TD.shape[-1]
                if routed_padding_mask_T.numel() != num_tokens:
                    raise ValueError(
                        f"padding_mask_T {tuple(routed_padding_mask_T.shape)} must "
                        f"have one entry per token of x_TD {tuple(routed_x_TD.shape)} "
                        f"({num_tokens} tokens); under TP/CP pass this rank's "
                        "token shard."
                    )
                routed_padding_mask_T = routed_padding_mask_T.reshape(
                    routed_x_TD.shape[:-1]
                )
        if (
            padding_mask_T is not None
            and padding_mask_T.shape != x_TD.shape[:-1]
        ):
            num_shared_tokens = x_TD.numel() // x_TD.shape[-1]
            if padding_mask_T.numel() == num_shared_tokens:
                padding_mask_T = padding_mask_T.reshape(x_TD.shape[:-1])

        # Fork divergence from upstream pytorch/torchtitan (``skip_padding_tokens``):
        # rows to keep when padding is skipped; None when it is not. ``keep_T1``
        # follows the routed (possibly TP-sharded) tokens, ``shared_keep_T1``
        # follows ``shared_x_TD`` (TP-sharded when EP + dense SP are active,
        # otherwise unsharded).
        keep_T1 = None
        shared_keep_T1 = None
        x_in_TD = routed_x_TD
        shared_x_TD = x_TD
        if padding_mask_T is not None and getattr(self, "skip_padding_tokens", False):
            dispatcher = getattr(self.routed_experts, "token_dispatcher", None)
            if getattr(dispatcher, "ep_mesh", None) is not None:
                # Optional hook for EP dispatchers that handle the padding
                # sentinel expert id (num_experts + 1).
                accepts = getattr(dispatcher, "accepts_padding_sentinel", None)
                if not (callable(accepts) and accepts(routed_x_TD)):
                    hint_fn = getattr(
                        dispatcher, "padding_sentinel_unsupported_hint", None
                    )
                    hint = hint_fn(routed_x_TD) if callable(hint_fn) else None
                    msg = (
                        f"EP dispatcher {type(dispatcher).__name__!r} does not "
                        "support padding_mask_T (padding skip)."
                    )
                    if hint:
                        msg = f"{msg} {hint}"
                    else:
                        msg = f"{msg} Use EP=1 or unset skip_padding_tokens."
                    raise NotImplementedError(msg)
            assert routed_padding_mask_T is not None
            keep_T1 = ~routed_padding_mask_T.unsqueeze(-1)
            x_tp_sharded = (
                spmd_mesh_group(MeshAxisName.TP) is not None
                and spmd_sparse_mesh() is not None
                and spmd_dense_sp_enabled()
            )
            shared_keep_T1 = (
                keep_T1 if x_tp_sharded else ~padding_mask_T.unsqueeze(-1)
            )
            # Padded tokens route to expert num_experts + 1 below, so the
            # grouped matmuls skip their tail tiles and leave those output
            # rows uninitialized. Zeroing the padded rows of the input and of
            # each expert output (torch.where also zeroes their gradients)
            # keeps NaN/garbage from leaking.
            x_in_TD = torch.where(keep_T1, routed_x_TD, 0.0)
            shared_x_TD = torch.where(shared_keep_T1, x_TD, 0.0)
        # topk scores and expert IDs have shape (T, K); the routing map (T, E)
        # marks the experts each token is routed to (built inside the router).
        # The router drops padding from its expert counts and aux loss.
        (topk_scores_TK, topk_expert_ids_TK, routing_map_TE,) = self.router(
            x_in_TD,
            self.expert_bias_E,
            padding_mask_T=routed_padding_mask_T,
            aux_loss_denominator=aux_loss_denominator,
            **router_kwargs,
        )
        if keep_T1 is not None:
            # Beyond upstream (which still dispatches and computes padding):
            # zero-score the padding routes and give them a sentinel expert id.
            # Values > num_experts are excluded by _tokens_per_expert's histc
            # (min=0, max=num_experts) and sort after all real experts
            # (0..E-1) in local_reorder, so MegaBlox skips padded tail tiles
            # completely.
            topk_scores_TK = torch.where(keep_T1, topk_scores_TK, 0.0)
            topk_expert_ids_TK = torch.where(
                keep_T1,
                topk_expert_ids_TK,
                topk_expert_ids_TK.new_full((), self.router.num_experts + 1),
            )
            if routing_map_TE is not None:
                routing_map_TE = routing_map_TE & keep_T1

        out_TD = self.routed_experts(
            x_in_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            routing_map_TE,
            padding_mask_T=routed_padding_mask_T,
        )
        if keep_T1 is not None:
            out_TD = torch.where(keep_T1, out_TD, 0.0)
        out = self._add_shared_experts_and_reduce_across_tp(out_TD, shared_x_TD)
        if orig_shape is not None:
            out = out.reshape(orig_shape)
        return out

    def _add_shared_experts_and_reduce_across_tp(
        self, routed_out_TD: torch.Tensor, x_TD: torch.Tensor
    ) -> torch.Tensor:
        """Add the shared experts' output of ``x_TD`` to the routed output and
        materialize the MoE output across TP.

        Args:
            routed_out_TD: The routed branch's output, of the routed tokens.
            x_TD: The MoE input.
        """
        if self.shared_experts is not None and is_in_batch_invariant_mode():
            # Adding a token's routed output to its TP rank's shared-expert partial
            # sum (below) makes the reduced sum depend on which rank owns the token,
            # which moves with the token count. Reduce the routed output (exact: the
            # other ranks add zeros) and the shared partials separately, then add:
            # one more all-reduce with EP over TP.
            routed_out_TD = self._maybe_all_reduce_moe_output_across_tp(
                self._maybe_zero_fill_routed_output_to_tp_partial(routed_out_TD),
                region_name="tp_routed_reduction",
            )
            shared_TD = self._maybe_all_reduce_moe_output_across_tp(
                self.shared_experts(x_TD)
            )
            return remat.region(
                torch.add, self.remat_region_name("shared_add"), recompute=False
            )(routed_out_TD, shared_TD)
        out_TD = self._maybe_zero_fill_routed_output_to_tp_partial(routed_out_TD)
        if self.shared_experts is not None:
            shared_TD = self.shared_experts(x_TD)
            # Trailing add, always saved: it saves nothing for backward, so replay skips
            # it and its inputs need no persisting, matching checkpoint early stop.
            out_TD = remat.region(
                torch.add, self.remat_region_name("shared_add"), recompute=False
            )(out_TD, shared_TD)
        return self._maybe_all_reduce_moe_output_across_tp(out_TD)

    def _maybe_shard_routed_branch_inputs_across_tp(
        self,
        x_TD: torch.Tensor,
        padding_mask_T: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Prepare the router and routed-expert inputs for TP token sharding.

        With EP, the routed branch consumes ``Shard(0)`` tokens across TP. Dense
        SP already provides that layout for ``x_TD``; otherwise this boundary
        explicitly shards it. The padding mask enters the MoE replicated in
        either case and is explicitly sharded here to follow the routed tokens.
        """
        if spmd_sparse_mesh() is None:
            assert (
                spmd_mesh_group(MeshAxisName.TP) is None
            ), "MoE requires expert parallelism when tensor parallelism is enabled on dense modules"
            return x_TD, padding_mask_T

        tp_group = spmd_mesh_group(MeshAxisName.TP)
        if tp_group is None:
            return x_TD, padding_mask_T

        if not spmd_dense_sp_enabled():
            x_TD = spmd.redistribute(
                x_TD,
                tp_group,
                src=spmd.I,
                dst=spmd.S(0),
                backward_options={"op_dtype": x_TD.dtype},
            )
        # The padding mask is replicated even when SP has already sharded x_TD.
        if padding_mask_T is not None:
            padding_mask_T = spmd.redistribute(
                padding_mask_T,
                tp_group,
                src=spmd.R,
                dst=spmd.S(0),
                backward_options={"op_dtype": padding_mask_T.dtype},
            )
        return x_TD, padding_mask_T

    def _maybe_zero_fill_routed_output_to_tp_partial(
        self, routed_output_TD: torch.Tensor
    ) -> torch.Tensor:
        """Convert the routed token shard to a TP partial without communication.

        With EP enabled and dense SP disabled, each TP rank computes only its
        ``Shard(0)`` of routed tokens, while the shared expert produces a
        ``Partial`` contribution over all tokens. Zero-filling positions owned
        by other TP ranks converts the routed output to the same ``Partial``
        representation. The two branches can then be added locally and kept
        partial until one final all-reduce materializes the complete MoE output.
        """
        if spmd_sparse_mesh() is None or spmd_dense_sp_enabled():
            return routed_output_TD

        tp_group = spmd_mesh_group(MeshAxisName.TP)
        if tp_group is None:
            return routed_output_TD
        # The zero-fill reads the routed output with bare ops.
        remat.recompute_needs_tensor(routed_output_TD)
        return spmd.redistribute(
            routed_output_TD,
            tp_group,
            src=spmd.S(0),
            dst=spmd.P,
            backward_options={"op_dtype": routed_output_TD.dtype},
        )

    def _maybe_all_reduce_moe_output_across_tp(
        self, out_TD: torch.Tensor, *, region_name: str = "tp_output_reduction"
    ) -> torch.Tensor:
        """Reduce a TP-partial MoE output when dense SP is disabled.

        Args:
            region_name: The reduction's remat region.
        """
        if spmd_dense_sp_enabled():
            return out_TD
        tp_group = spmd_mesh_group(MeshAxisName.TP)
        if tp_group is None:
            return out_TD
        # This reduction needs a standalone region: routed token combine and
        # shared/routed branch addition separate it from either w2 computation.
        out_TD = remat.region(
            spmd.redistribute,
            self.remat_region_name(region_name),
            recompute=self.remat_should_recompute(region_name),
        )(
            out_TD,
            tp_group,
            src=spmd.P,
            dst=spmd.I,
            backward_options={"op_dtype": out_TD.dtype},
        )
        return out_TD

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            # After ``to_empty()``, the existing buffer records the target device.
            # Reinitialize MoE buffers there when no explicit buffer device is passed.
            buffer_device = self.router.tokens_per_expert_E.device

        with torch.device(buffer_device):
            if self.load_balance_coeff is not None:
                self.expert_bias_E = torch.zeros(
                    self.router.num_experts,
                    dtype=torch.float32,
                )


class _MoERouterLike(Protocol):
    tokens_per_expert_E: torch.Tensor  # noqa: N815


class _MoELike(Protocol):
    load_balance_coeff: float | None
    freeze_expert_bias: bool
    expert_bias_E: torch.Tensor  # noqa: N815
    router: _MoERouterLike


def register_moe_load_balancing_hook(
    optimizers: Optimizer,
    model_parts: list[nn.Module],
    parallelism_context: ParallelismContext,
) -> None:
    """Register an optimizer step pre-hook for MoE auxiliary-loss-free load balancing.

    This function checks if MoE load balancing is enabled and, if so, registers
    a hook that updates expert biases before each optimizer step.

    Args:
        optimizers: The optimizers container to register the hook on.
        model_parts: List of model parts that may contain MoE layers.
        parallelism_context: Parallel dimensions for distributed communication.
    """

    def _iter_moe_layers(
        model_parts: list[nn.Module],
    ) -> Iterator[tuple[nn.Module, _MoELike]]:
        for model_part in model_parts:
            # MTP decoder blocks live in ``mtp_layers`` after FSDP wrapping;
            # they are only temporarily inserted into ``layers`` while FSDP
            # is applied. Keep both containers in the runtime hook so MTP
            # expert bias and usage counters receive the same update as the
            # main decoder layers.
            layers = getattr(model_part, "layers", None)
            if layers is None:
                continue
            layer_containers = [layers]
            mtp_layers = getattr(model_part, "mtp_layers", None)
            if mtp_layers is not None:
                layer_containers.append(mtp_layers)
            for layers in layer_containers:
                assert isinstance(layers, (nn.ModuleDict, nn.ModuleList))
                for transformer_block in layers.children():
                    for moe in transformer_block.children():
                        if isinstance(moe, MoE):
                            yield transformer_block, cast(_MoELike, moe)

    # for MoE auxiliary-loss-free load balancing
    def _update_expert_bias(
        model_parts: list[nn.Module],
        parallelism_context: ParallelismContext,
    ):
        loss_mesh = parallelism_context.get_optional_mesh("loss")
        # TODO: Currently this sync is blocking (thus exposed) and happens on the
        # default compute stream. Need to assess if this is OK performance-wise.
        tokens_per_expert_E_list = []
        for _, moe in _iter_moe_layers(model_parts):
            tokens_per_expert_E_list.append(moe.router.tokens_per_expert_E)

        if not tokens_per_expert_E_list:
            return

        tokens_per_expert_E_by_layer = torch.vstack(tokens_per_expert_E_list)

        if parallelism_context.ep_enabled and parallelism_context.tp > 1:
            torch.distributed.all_reduce(
                tokens_per_expert_E_by_layer,
                group=parallelism_context.get_dense_tp_mesh().get_group(),
            )
        if loss_mesh is not None:
            torch.distributed.all_reduce(
                tokens_per_expert_E_by_layer,
                group=loss_mesh.get_group(),
                op=torch.distributed.ReduceOp.SUM,
            )
        moe_layer_idx = 0
        with torch.no_grad():
            for _transformer_block, moe in _iter_moe_layers(model_parts):
                load_balance_coeff = moe.load_balance_coeff
                assert load_balance_coeff is not None

                tokens_per_expert_E = tokens_per_expert_E_by_layer[
                    moe_layer_idx
                ].float()
                moe_layer_idx += 1

                # update the expert bias
                # this is not exactly the same as https://arxiv.org/pdf/2408.15664 proposed
                expert_bias_delta_E = load_balance_coeff * torch.sign(
                    tokens_per_expert_E.mean() - tokens_per_expert_E
                )
                expert_bias_delta_E = expert_bias_delta_E - expert_bias_delta_E.mean()
                moe.expert_bias_E.add_(expert_bias_delta_E)
                moe.router.tokens_per_expert_E.zero_()

    moe_layers = [moe for _transformer_block, moe in _iter_moe_layers(model_parts)]
    balanced_layers = [moe for moe in moe_layers if moe.load_balance_coeff is not None]
    if 0 < len(balanced_layers) < len(moe_layers):
        raise ValueError(
            "MoE load_balance_coeff must be configured consistently "
            "across all MoE layers. Either set it for every MoE layer "
            "or leave it unset for all MoE layers."
        )
    if _should_register_moe_balancing_hook(balanced_layers):
        optimizers.register_step_pre_hook(
            lambda *args, **kwargs: _update_expert_bias(
                model_parts, parallelism_context=parallelism_context
            )
        )


def register_moe_quantile_balancing_hook(
    optimizers: Optimizer,
    model_parts: list[nn.Module],
    parallelism_context: ParallelismContext,
) -> None:
    """Update quantile-balanced expert biases before each optimizer step."""
    moe_layers: list[tuple[MoE, QuantileBalancedTopKRouter]] = []
    for model_part in model_parts:
        for module in model_part.modules():
            if isinstance(module, MoE) and isinstance(
                module.router, QuantileBalancedTopKRouter
            ):
                moe_layers.append((module, module.router))

    if not _should_register_moe_balancing_hook(
        [cast(_MoELike, moe) for moe, _router in moe_layers]
    ):
        return

    @torch.no_grad()
    def _update_expert_bias() -> None:
        reduction_groups = []
        # With EP, the router is token-sharded on the dense TP axis even when
        # model-wide sequence parallelism is disabled.
        if parallelism_context.ep_enabled and parallelism_context.tp > 1:
            reduction_groups.append(parallelism_context.get_dense_tp_mesh().get_group())
        loss_mesh = parallelism_context.get_optional_mesh("loss")
        if loss_mesh is not None:
            reduction_groups.append(loss_mesh.get_group())

        histograms = [
            router.quantile_balancer.required_bias_histogram_EB
            for _moe, router in moe_layers
        ]
        if reduction_groups:
            reduced_histograms_LEB = torch.stack(histograms)
            for group in reduction_groups:
                torch.distributed.all_reduce(
                    reduced_histograms_LEB,
                    group=group,
                    op=torch.distributed.ReduceOp.SUM,
                )
            histograms = list(reduced_histograms_LEB.unbind())

        for histogram_EB, (moe, router) in zip(
            histograms,
            moe_layers,
            strict=True,
        ):
            expert_bias_E = moe.expert_bias_E
            assert expert_bias_E is not None
            quantile_balancer = router.quantile_balancer
            next_expert_bias_E = quantile_balancer.estimate_expert_bias(
                histogram_EB,
                expert_bias_E,
            )
            expert_bias_E.copy_(next_expert_bias_E)
            quantile_balancer.required_bias_histogram_EB.zero_()
            router.tokens_per_expert_E.zero_()

    optimizers.register_step_pre_hook(lambda *args, **kwargs: _update_expert_bias())


def _should_register_moe_balancing_hook(moe_layers: list[_MoELike]) -> bool:
    """Whether a balancing hook should update these MoE layers' expert biases.

    Example, by ``freeze_expert_bias`` on the layers:
        no layers       -> False
        all False       -> True
        all True        -> False: no hook, so no counts all-reduce
        mixed           -> ValueError
    """
    if not moe_layers:
        return False

    frozen = moe_layers[0].freeze_expert_bias
    if any(moe.freeze_expert_bias != frozen for moe in moe_layers):
        raise ValueError(
            "MoE freeze_expert_bias must be configured consistently "
            "across all MoE layers."
        )
    # TODO: frozen layers never zero router.tokens_per_expert_E (or the quantile
    # histogram). Add a zero-only hook once something else reads them.
    return not frozen
