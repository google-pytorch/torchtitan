# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import spmd_types as spmd

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_remat as remat
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.fx.traceback import annotate_fn

from torchtitan.distributed.spmd_types import (
    maybe_set_sparse_mesh,
    spmd_local_context,
    spmd_mesh_size,
    spmd_sparse_mesh,
)
from torchtitan.models.common.activation import (
    BinaryActivationFn,
    Sigmoid,
    SwiGLU,
    UnaryActivationFn,
)
from torchtitan.models.common.aux_loss import _AuxLossInjection, AuxLoss
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.linear import RouterGateLinear
from torchtitan.protocols.module import Module

from .token_dispatcher import LocalTokenDispatcher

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
    """MoE auxiliary load-balance loss, configured on the router.

    Set as ``TokenChoiceTopKRouter.Config.aux_loss``: the router calls it in
    training with its scores and routing map, and it injects the loss gradient
    into the router's top-k scores without changing the model output (PP-safe),
    through the base class's ``_AuxLossInjection``.

    It does not go through ``AuxLoss.inject``, for two reasons:

    - The normalization is this loss's own. ``batch_wise`` is Qwen's
      global-batch loss: f_i and p_i are taken over the global batch (counts
      are all-reduced over the meshes set by
      ``configure_moe_aux_loss_reduction``) and each forward is weighted by
      ``B / global_batch_size`` (see ``update_moe_aux_loss_configs``), rather
      than by the step's global valid-token count.
    - ``inject`` accumulates its logged value into the ``instance_acc`` buffer
      during the forward, and a scanned layer stack cannot write to a buffer it
      closed over. The per-layer value is logged by the MoE routing metrics
      (``moe/global_aux_loss_normalized``) instead, so this loss is not
      registered with ``collect_aux_loss_metrics``. Because the value is
      overwritten on each forward rather than accumulated, it is also not
      double-counted when activation checkpointing replays the forward.

    Unregistering means adjusting the private ``AuxLoss._group_counts`` after
    ``super().__init__``; ``test_global_batch_aux_loss_is_not_a_logged_aux_loss_group``
    fails if upstream changes that bookkeeping.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(AuxLoss.Config):
        type: Literal["sequence_wise", "batch_wise"]
        """Loss variant. sequence_wise (DeepSeek-V3 Eqs 17-20) computes
        per-sequence then averages; batch_wise averages over all tokens.
        Set router.aux_loss to None to disable aux loss entirely."""
        top_k: int
        """Number of experts per token. Must match the router's top_k."""
        global_batch_size: int | None = None
        """Global batch size to normalize aux loss across all batches/microbatches.
        Torchtitan generally uses sum aggregation & global_bs division.
        Because batch_wise aux loss doesn't commute over microbatches, we ban
        batch_wise + PP usage in any case."""
        seq_len: int | None = None
        """Tokens per sequence (``training.max_context_length``). Converts the
        router's ``[T, E]`` token count to samples for the ``global_batch_size``
        weight, and regroups tokens into sequences for ``sequence_wise``. Set
        by ``update_moe_aux_loss_configs``."""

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
        """Compute the load-balance loss and inject its gradient.

        Args:
            scores_TE: Router scores ``(T, E)``.
            routing_map_TE: One-hot routing map ``(T, E)`` for the same tokens,
                as counted by the router; None for batch-wise with
                ``token_count_impl="histc"``.
            carrier: Tensor whose backward path carries the injected gradient
                (the router's top-k scores).
            expert_ids_TK: The router's top-k expert ids ``(T, K)``, counted
                with ``histc`` when ``routing_map_TE`` is None.
            padding_mask_T: Boolean ``(T,)`` mask that is true for padding.
                Padded tokens are dropped from the expert counts and their
                scores zeroed, as in ``MicrobatchWiseLoadBalanceLoss``; the
                router passes ``routing_map_TE`` already masked.

        Returns:
            ``carrier`` unchanged (identity forward).
        """
        # The expert counts are all-reduced explicitly over the meshes wired by
        # ``configure_moe_aux_loss_reduction``, so the loss works on this
        # rank's local tokens.
        num_experts = scores_TE.size(-1)
        if self.global_batch_size is None:
            # Falling back to B would drop the 1 / dp-degree factor, making the
            # aux gradient dp-times too large after the DP gradient sum.
            raise ValueError(
                "MoELoadBalanceAuxLoss.global_batch_size is not set. Call "
                "update_moe_aux_loss_configs from the model's "
                "update_from_config, which also validates PP and gradient "
                "accumulation."
            )
        # [B, L, E] inputs carry their own sequence length; the router's
        # [T, E] outputs need the configured one.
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
        # This rank's share of the global batch, B / global_batch_size, counted
        # in tokens so the batch-wise loss never regroups tokens into sequences.
        num_local_tokens = scores_TE.numel() // num_experts
        scaled_coeff = (
            self.coeff * num_local_tokens / (self.global_batch_size * seq_len)
        )
        if self.type == "sequence_wise":
            # Per-sequence expert frequencies need the sequence boundaries.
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
            # The batch-wise loss only sums over tokens, so a single
            # [1, T, E] "sequence" gives the same result as any [B, L, E]
            # grouping of the same tokens.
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
            # Local routed-token counts for the MoE routing metrics; read by
            # ``collect_moe_routing_metric_tensors`` right after the forward.
            self._last_local_tokens_per_expert_E = (
                local_counts_E
                if local_counts_E is not None
                else routing_map_TE.reshape(-1, num_experts).sum(dim=0)
            ).detach().float()
        return _AuxLossInjection.apply(carrier, aux_loss)


def configure_moe_aux_loss_reduction(model: nn.Module, parallel_dims) -> None:
    """Wire process meshes used to reduce MoE auxiliary-loss counts.

    The loss functions choose which meshes they need from these handles:
    batch-wise reduces ``[E]`` counts over DP, CP, and TP when applicable.
    Sequence-wise reduces ``[B, E]`` counts over TP (when applicable) and CP
    only, preserving per-sequence counts and avoiding DP.

    In the current MoE sharding, TP only splits router/count tokens when EP is
    enabled: the TP axis doubles as a sequence-parallel split for routing. When
    EP is disabled, router counts are replicated over TP and must not be
    all-reduced on the TP mesh.
    """
    # TODO: the meshes are wired by hand, assuming TP splits router tokens only
    # under EP. Upstream's global batch-wise loss (pytorch/torchtitan#4772)
    # infers this from spmd_types placements; switch when it lands.
    dp_mesh = parallel_dims.get_optional_mesh("batch")
    cp_mesh = parallel_dims.get_optional_mesh("cp")
    tp_mesh = (
        parallel_dims.get_optional_mesh("tp") if parallel_dims.ep_enabled else None
    )
    aux_losses = [
        m for m in model.modules() if isinstance(m, MoELoadBalanceAuxLoss)
    ]
    if aux_losses and (cp_mesh is not None or tp_mesh is not None):
        # The loss treats the router's rank-local tokens as whole sequences of
        # the global seq_len (its share of the batch, and sequence_wise's
        # grouping), which is wrong once CP, or TP with EP, splits them.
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
        """Raw expert computation without dispatch/combine.

        Shape suffixes here describe logical grouped-mm inputs, not physical
        sharding. Under EP, E may be a local shard of experts; under TP,
        expert weights shard hidden dimensions instead; under SP, R may be a
        local token shard. Keep logical capital suffixes here to avoid encoding
        a specific parallel layout in these local tensor names.
        """
        offsets_E = torch.cumsum(num_tokens_per_expert_E, dim=0, dtype=torch.int32)
        if spmd.is_type_checking() and spmd_mesh_size("ep") == 1:
            for axis in ("dp", "cp"):
                # if no EP, convert to V for grouped_mm, which would otherwise see
                # x:R, w1:V, offsets:P in local SPMD typechecking.
                # spmd.P is not currently allowed to mix with spmd.V.
                # TODO(pianpwk): likely relax this in spmd_types.
                spmd.mutate_type(offsets_E, axis, src=spmd.P, dst=spmd.V)

        gate_RF = self._grouped_mm(
            A=x_RD.bfloat16(), weight_EOI=self.w1_EFD, offs=offsets_E
        )
        up_RF = self._grouped_mm(
            A=x_RD.bfloat16(), weight_EOI=self.w3_EFD, offs=offsets_E
        )
        h_RF = self.activation_fn(gate_RF, up_RF)
        return self._grouped_mm(A=h_RF, weight_EOI=self.w2_EDF, offs=offsets_E).type_as(
            x_RD
        )

    def _grouped_mm(
        self, *, A: torch.Tensor, weight_EOI: torch.Tensor, offs: torch.Tensor
    ) -> torch.Tensor:
        """Grouped matmul of ``A @ weight_EOI.transpose(-2, -1)``.

        ``weight_EOI`` is the grouped expert weight in its stored
        ``(experts, out_features, in_features)`` orientation; the transpose to
        the grouped-GEMM right operand happens here. Overridable seam for
        low-precision variants (e.g. the MXFP8 converter swaps this for a
        scaled grouped GEMM). Variants receive the weight rather than its
        transpose because a quantized representation may be owned by the
        weight's FSDP unshard lifetime and is keyed off the stored orientation.
        Keeping the op here -- rather than behind a tensor-subclass
        ``__torch_function__`` -- means it is captured by FX tracers such as
        graph_trainer's make_fx path.
        """
        return torch._grouped_mm(A, weight_EOI.bfloat16().transpose(-2, -1), offs=offs)


class RoutedExperts(Module):
    """Local SPMD region composing token_dispatcher and inner_experts
    as sibling nodes so each can be overridden independently."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        inner_experts: GroupedExperts.Config
        token_dispatcher: LocalTokenDispatcher.Config

    def __init__(self, config: Config):
        super().__init__()
        self.inner_experts = config.inner_experts.build()
        self.token_dispatcher = config.token_dispatcher.build()

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
    ) -> torch.Tensor:
        """Dispatch tokens to experts, compute, combine, and scatter_add.

        When parallelized, ``local_spmd`` (from ``sharding_config``) establishes
        the local SPMD types for the forward body.
        """
        (
            routed_input_RD,
            num_global_tokens_per_local_expert_e,
            metadata,
        ) = self.token_dispatcher.dispatch(
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            num_local_tokens_per_expert_E,
        )
        with maybe_set_sparse_mesh():
            routed_output_RD = self.inner_experts(
                routed_input_RD, num_global_tokens_per_local_expert_e
            )
        out_TD = self.token_dispatcher.combine(
            routed_output_RD,
            metadata,
            x_TD,
        )
        return out_TD

    def parallelize(self, parallel_dims) -> None:
        """Parallelize the grouped experts, then wire the EP mesh on the
        dispatcher so dispatch/combine see the right mesh at runtime."""
        super().parallelize(parallel_dims)
        # TODO(@pianpwk): With spmd_types and set_current_spmd_mesh, replace wire_meshes
        # with current_spmd_mesh calls inside AllToAllTokenDispatcher and
        # DeepEPTokenDispatcher.
        self.token_dispatcher.wire_meshes(
            ep_mesh=parallel_dims.get_optional_mesh("ep"),
        )


class TokenChoiceTopKRouter(Module):
    """This class implements token-choice routing. In token-choice top-K routing, each token is
    routed to top K experts based on the router scores.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_experts: int
        gate: RouterGateLinear.Config
        score_func: UnaryActivationFn.Config
        top_k: int = 1
        route_norm: bool = False
        route_norm_epsilon: float = 1e-20
        route_scale: float = 1.0
        aux_loss: AuxLoss.Config | None = None
        token_count_impl: Literal["histc", "routing_map"] = "histc"
        """How routed tokens are counted per expert. ``"routing_map"`` builds
        upstream's one-hot ``(T, E)`` map with ``zeros_like + scatter_``
        (pytorch/torchtitan#3450) and sums it; ``"histc"`` counts the top-k ids
        directly, skipping that scatter, which is slow on TPU. The map is still
        built when ``aux_loss`` consumes it: any aux loss except the batch-wise
        MoELoadBalanceAuxLoss, which counts the top-k ids itself."""
        _debug_force_load_balance: bool = False

    def __init__(self, config: Config):
        super().__init__()
        self.gate = config.gate.build()
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.score_func = config.score_func.build()
        self.route_norm = config.route_norm
        self.route_norm_epsilon = config.route_norm_epsilon
        self.route_scale = config.route_scale
        self.aux_loss = config.aux_loss.build() if config.aux_loss is not None else None
        self.token_count_impl = config.token_count_impl
        self._debug_force_load_balance = config._debug_force_load_balance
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
            isinstance(self.aux_loss, MoELoadBalanceAuxLoss)
            and self.aux_loss.type == "batch_wise"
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

    def _debug_force_load_balance_routing(
        self, scores_TE: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Balanced round-robin expert assignment.
        Returns expert IDs and scores with shape ``(T, K)``.
        """
        num_tokens = scores_TE.shape[0]
        # Round-robin indices with exact balance
        topk_expert_ids_TK = (
            torch.arange(
                num_tokens * self.top_k,
                device=scores_TE.device,
                dtype=torch.int64,
            ).reshape(num_tokens, self.top_k)
            % self.num_experts
        )
        topk_scores_TK = scores_TE.gather(dim=-1, index=topk_expert_ids_TK)
        return topk_expert_ids_TK, topk_scores_TK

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

    # Fork divergence from upstream pytorch/torchtitan: a hook so the TPU
    # router can count without ``histc``, which lowers to a serial scatter-add
    # on TPU. Keep when merging upstream.
    def _count_tokens_per_expert(
        self, topk_expert_ids_TK: torch.Tensor
    ) -> torch.Tensor:
        """Routes per expert ``(E,)``; ids outside ``[0, E)`` count nowhere.

        A hook for backends that want a different count.
        """
        return _tokens_per_expert(topk_expert_ids_TK, self.num_experts)

    def forward(
        self,
        x_TD: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        *,
        padding_mask_T: torch.Tensor | None = None,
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
        # RouterGateLinear returns FP32, so configured scoring runs in FP32.
        scores_TE = self.score_func(self.gate(x_TD))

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

        if self._debug_force_load_balance:
            topk_expert_ids_TK, topk_scores_TK = self._debug_force_load_balance_routing(
                scores_TE
            )
        else:
            # Routing choices must remain identical between forward and replay.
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

            # The expert bias is only used for routing. The gating value is
            # still derived from the original scores.
            remat.recompute_needs_tensor(topk_expert_ids_TK)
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
                masked_counts_E = self._count_tokens_per_expert(ids_TK)
            else:
                masked_routing_map_TE = (
                    routing_map_TE
                    if padding_mask_T is None
                    else routing_map_TE & ~padding_mask_T.unsqueeze(-1)
                )
                masked_counts_E = masked_routing_map_TE.sum(dim=0)
            # TODO: Activation Checkpointing has the side effect of double counting tokens_per_expert_E --
            #       first in the forward pass, and then in the backward pass. However, this has no
            #       effect on the expert bias update thanks to the torch.sign() operator.
            with torch.no_grad():
                self.tokens_per_expert_E.add_(masked_counts_E)
            if self.aux_loss is not None:
                # MoELoadBalanceAuxLoss's batch-wise form counts the top-k ids
                # itself; other aux losses consume the map.
                aux_kwargs = (
                    {"expert_ids_TK": topk_expert_ids_TK}
                    if isinstance(self.aux_loss, MoELoadBalanceAuxLoss)
                    else {}
                )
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


class QuantileBalancedTopKRouter(TokenChoiceTopKRouter):
    """Top-k router that uses a biased Top-(k+1) cutoff during training."""

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        num_bins: int

    def __init__(self, config: Config):
        super().__init__(config)
        if not isinstance(self.score_func, Sigmoid):
            raise ValueError("Quantile balancing requires sigmoid router scores.")
        if self._debug_force_load_balance:
            raise ValueError(
                "Quantile balancing does not support forced debug load balancing."
            )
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
        if not self.training:
            return super()._select_experts(
                scores_TE,
                expert_bias_E,
                **router_kwargs,
            )

        biased_scores_TE = scores_TE + expert_bias_E
        topk_plus_one_scores, topk_plus_one_expert_ids = torch.topk(
            biased_scores_TE,
            k=self.top_k + 1,
            dim=-1,
            sorted=True,
        )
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
            if padding_mask_T is not None:
                valid_mask_T = ~padding_mask_T
                scores_TE = scores_TE[valid_mask_T]
                cutoff_T1 = cutoff_T1[valid_mask_T]

            lower_bound = expert_bias_E.min() - 1.0
            bin_width = (
                expert_bias_E.max() - expert_bias_E.min() + 2.0
            ) / self.num_bins
            required_bias_TE = cutoff_T1 - scores_TE
            bin_indices_TE = torch.floor(
                (required_bias_TE - lower_bound) / bin_width
            ).to(torch.int64)
            bin_indices_ET = bin_indices_TE.clamp_(0, self.num_bins - 1).transpose(0, 1)
            self.required_bias_histogram_EB.scatter_add_(
                1,
                bin_indices_ET,
                torch.ones_like(
                    bin_indices_ET,
                    dtype=self.required_bias_histogram_EB.dtype,
                ),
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
    loss by ``1 / global_valid_tokens`` (the step's valid-token count), so the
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

    def _reduce_token_partials(
        self, partial_E: torch.Tensor, axes: tuple[str, ...]
    ) -> torch.Tensor:
        """Partial -> Invariant all-reduce over the token-partition axes.

        Axes are passed by name, so spmd_types resolves them against the
        ambient mesh and no DeviceMesh escapes into model code; an inactive
        axis is skipped rather than run as a no-op collective.  ``P -> I`` is
        an all-reduce in forward with an identity backward: the reduced sums,
        and hence the loss and its gradient, are identical on every rank of
        the reduction group.
        """
        for axis in axes:
            if spmd_mesh_size(axis) == 1:
                # No mesh context or a size-1 axis: nothing shards the tokens.
                continue
            partial_E = spmd.redistribute(
                partial_E,
                axis,
                src=spmd.Partial,
                dst=spmd.Invariant,
                backward_options={"op_dtype": partial_E.dtype},
            )
        return partial_E

    def forward(
        self,
        scores_TE: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        carrier: torch.Tensor,
        padding_mask_T: torch.Tensor | None = None,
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
            # Axes that shard the router output's token dim: CP in every
            # layout, TP only under EP, which distributes tokens over TP (the
            # gate computes and emits dense_sequence_parallel_placement
            # whenever EP is on, and tokens_per_expert_E is TP-Partial for the
            # same reason).
            axes = ("cp", "tp") if spmd_sparse_mesh() is not None else ("cp",)

            # Eq. 18: per-expert routing frequency counts_i over the forward's
            # tokens, then f_i = E * counts_i / sum_j counts_j (so
            # sum_i f_i = E).  The latter is the (E / (K T)) form with
            # T = sum_j counts_j / K, so it needs no token count, shape or mesh
            # degree and follows any masking the router applies to the map.
            # The map is cast to float before the reduction: casting a Partial
            # tensor is non-linear and rejected by spmd_types.
            counts_E = self._reduce_token_partials(
                routing_map_TE.to(scores_TE.dtype).sum(dim=0), axes
            )
            f_E = F.normalize(counts_E, p=1, dim=0) * E

            # Eq. 19: p_i = (1/T) sum_t s'_t,i, the per-token L1-normalized
            # scores.  F.normalize's eps clamp only guards an all-zero score
            # row: the scores are non-negative, so the norm is a plain sum.
            probs_TE = F.normalize(scores_TE, p=1, dim=-1)
            if padding_mask_T is not None:
                probs_TE = probs_TE * ~padding_mask_T.unsqueeze(-1)
            p_E = self._reduce_token_partials(probs_TE.sum(dim=0), axes)

            # Eq. 17: L_bal = sum_i f_i * p_i
            loss = (f_E * p_E).sum()
            return self.inject(loss, carrier=carrier)


class MoE(Module):
    """Mixture of Experts layer.

    The forward pass proceeds as:
    1. Router computes expert assignments.
    2. RoutedExperts.forward() enters a local SPMD region, then handles:
       a. dispatch (TokenDispatcher) — reorder tokens by expert assignment.
          With EP, also performs all-to-all communication to send tokens
          to expert-owning ranks.
       b. expert computation (GroupedExperts, local tensors)
       c. combine (TokenDispatcher) — reverse the dispatch reordering.
          - LocalTokenDispatcher (no EP): scatter_add only.
          - AllToAll: all-to-all communication, then scatter_add.
          - DeepEP: combine_tokens followed by backend synchronization.
          - HybridEP: synchronous combine_tokens.
    3. Shared experts compute their output.
    4. Routed and shared expert outputs are summed.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_experts: int = 8
        routed_experts: RoutedExperts.Config
        router: TokenChoiceTopKRouter.Config
        load_balance_coeff: float | None = 1e-3
        shared_experts: FeedForward.Config | None = None
        # Fork divergence from upstream pytorch/torchtitan: upstream has no
        # such field. Upstream only drops padding (``padding_mask_T``) from the
        # router's expert counts and aux loss; padded tokens are still
        # dispatched and computed (the TODO in its ``MoE.forward``). When set,
        # padded tokens are also routed to no expert: a zero score and a
        # sentinel expert id, which the grouped matmuls skip, and their input
        # and output rows are zeroed. EP=1, or EP>1 with a token dispatcher
        # whose ``accepts_padding_sentinel`` hook accepts the sentinel id (the
        # TPU Ring-of-Experts transport); other EP dispatchers raise. Keep
        # this field when merging upstream.
        # TODO: upstream this so the divergence goes away.
        skip_padding_tokens: bool = False

    def __init__(self, config: Config):
        super().__init__()

        num_experts = config.num_experts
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
                torch.zeros(num_experts, dtype=torch.float32),
                persistent=True,
            )
        else:
            self.expert_bias_E = None

    def forward(
        self,
        x_TD: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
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

        Under TP, the MoE wrapper's ``sharding_config`` (set by
        ``set_moe_sharding_config``) handles input/output redistribution:
        input is redistributed from sp_layout to desired_input_layouts;
        output is redistributed to sp_layout. GroupedExperts operates in a
        local SPMD region. When EP internally
        sequence-shards tokens across TP, the caller must provide a TP-divisible
        token count.
        """
        # Rows to keep when padding is skipped; None when it is not.
        keep_T1 = None
        x_in_TD = x_TD
        if padding_mask_T is not None and self.skip_padding_tokens:
            dispatcher = getattr(self.routed_experts, "token_dispatcher", None)
            if getattr(dispatcher, "ep_mesh", None) is not None:
                # Optional hook for EP dispatchers that handle the padding
                # sentinel expert id (num_experts + 1).
                accepts = getattr(dispatcher, "accepts_padding_sentinel", None)
                if not (callable(accepts) and accepts(x_TD)):
                    hint_fn = getattr(
                        dispatcher, "padding_sentinel_unsupported_hint", None
                    )
                    hint = hint_fn(x_TD) if callable(hint_fn) else None
                    msg = (
                        f"EP dispatcher {type(dispatcher).__name__!r} does not "
                        "support padding_mask_T (padding skip)."
                    )
                    if hint:
                        msg = f"{msg} {hint}"
                    else:
                        msg = f"{msg} Use EP=1 or unset skip_padding_tokens."
                    raise NotImplementedError(msg)
        if padding_mask_T is not None:
            if padding_mask_T.dtype != torch.bool:
                raise ValueError(
                    "padding_mask_T must have dtype bool, "
                    f"got {padding_mask_T.dtype}."
                )
            # Fork divergence from upstream pytorch/torchtitan: upstream passes
            # the mask to the router as is, which requires the exact shape of
            # the token axes. Here any mask with one entry per token is taken
            # (a flat ``(T,)`` mask for ``(B, L, D)`` input, or ``(B, L)`` for
            # flat input) and reshaped to the token axes. Keep when merging
            # upstream.
            if padding_mask_T.shape != x_TD.shape[:-1]:
                num_tokens = x_TD.numel() // x_TD.shape[-1]
                if padding_mask_T.numel() != num_tokens:
                    raise ValueError(
                        f"padding_mask_T {tuple(padding_mask_T.shape)} must "
                        f"have one entry per token of x_TD {tuple(x_TD.shape)} "
                        f"({num_tokens} tokens); under TP/CP pass this rank's "
                        "token shard."
                    )
                padding_mask_T = padding_mask_T.reshape(x_TD.shape[:-1])
        if padding_mask_T is not None and self.skip_padding_tokens:
            keep_T1 = ~padding_mask_T.unsqueeze(-1)
            # Padded tokens route to expert num_experts + 1 below, so the
            # grouped matmuls skip their tail tiles and leave those output
            # rows uninitialized. Zeroing the padded rows of the input and of
            # each expert output (torch.where also zeroes their gradients)
            # keeps NaN/garbage from leaking.
            x_in_TD = torch.where(keep_T1, x_TD, 0.0)
        # topk scores and expert IDs have shape (T, K); the routing map (T, E)
        # marks the experts each token is routed to (built inside the router).
        # The router drops padding from its expert counts and aux loss.
        (topk_scores_TK, topk_expert_ids_TK, routing_map_TE,) = self.router(
            x_in_TD,
            self.expert_bias_E,
            padding_mask_T=padding_mask_T,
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
        num_local_tokens_per_expert_E = (
            routing_map_TE.sum(dim=0)
            if routing_map_TE is not None
            else _tokens_per_expert(topk_expert_ids_TK, self.router.num_experts)
        )

        out_TD = self.routed_experts(
            x_in_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            num_local_tokens_per_expert_E,
        )
        if keep_T1 is not None:
            out_TD = torch.where(keep_T1, out_TD, 0.0)

        shared_out_TD = (
            self.shared_experts(x_in_TD) if self.shared_experts is not None else None
        )

        if shared_out_TD is not None:
            if keep_T1 is not None:
                shared_out_TD = torch.where(keep_T1, shared_out_TD, 0.0)
            out_TD = out_TD + shared_out_TD
        return out_TD

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            # After ``to_empty()``, the existing buffer records the target device.
            # Reinitialize MoE buffers there when no explicit buffer device is passed.
            buffer_device = self.router.tokens_per_expert_E.device

        with torch.device(buffer_device):
            if self.load_balance_coeff is not None:
                self.expert_bias_E = torch.zeros(
                    self.routed_experts.inner_experts.num_experts,
                    dtype=torch.float32,
                )
