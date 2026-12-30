# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared helpers for building model configurations.

These helpers construct fully-specified sub-configs with all dimensional
fields set at config creation time.
"""

import dataclasses
from collections.abc import Callable
from typing import Literal

import torch
from torch.distributed.tensor import DTensor

from torchtitan.distributed.spmd_types import current_spmd_mesh, spmd_mesh_size
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import UnaryActivationFn
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    GQAttention,
    InnerAttention,
    QKVLinear,
    VarlenInnerAttention,
)
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.decoder_sharding import (
    colwise_sharding_config,
    feed_forward_sharding_config,
    gqa_attention_sharding_config,
    head_norm_sharding_config,
    inner_attention_local_spmd_sharding_config,
    residual_activation_placement,
    rope_cache_sharding_config,
    rowwise_sharding_config,
    stacked_colwise_sharding_config,
)
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    GroupedLinear,
    Linear,
    RowParallelLinear,
)
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.moe import (
    BatchWiseLoadBalanceLoss,
    MicrobatchWiseLoadBalanceLoss,
    MoE,
    MoELoadBalanceAuxLoss,
    RoutedExperts,
    TokenChoiceTopKRouter,
)
from torchtitan.models.common.moe.sharding import (
    moe_sharding_config,
    routed_expert_linear_sharding_config,
    routed_experts_sharding_config,
    router_gate_sharding_config,
    router_sharding_config,
    shared_expert_rowwise_sharding_config,
    shared_experts_output_placement,
    shared_experts_sharding_config,
)
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import RoPE


DEFAULT_DEBUG_MODEL_SEQ_LEN = 2048


# Fork divergence from upstream pytorch/torchtitan: upstream builds this
# initializer and the fused-QKV one (`_FusedQKVInit` below) as closures. Here
# they are top-level classes, so that model configs carrying them can be
# pickled, with a `__repr__` by value, so that two configs built by the same
# recipe print the same. Keep both when merging upstream.
# TODO: upstream this so the divergence goes away.
class _FusedLinearInit:
    """Initializer for a stacked ``[2, F, D]`` gate/up linear weight.

    A top-level class instead of a closure so that model configs carrying it
    can be pickled (as `_FusedQKVInit`).
    """

    def __init__(self, gate_init: Callable, up_init: Callable) -> None:
        self.gate_init = gate_init
        self.up_init = up_init

    def __repr__(self) -> str:
        # By value, so that two configs built by the same recipe print the same.
        return (
            f"{type(self).__name__}(gate_init={self.gate_init!r}, "
            f"up_init={self.up_init!r})"
        )

    def __call__(self, t: torch.Tensor) -> None:
        if not isinstance(t, DTensor):
            self.gate_init(t[0])
            self.up_init(t[1])
            return
        # ``t[0]`` on a DTensor whose dim 0 is sharded is a redistributed copy,
        # not a view, so in-place init would never reach the parameter (the
        # TPU scan stacks present ``w13`` that way). Init replicated, then
        # ``copy_`` scatters into ``t``'s placements, as ``_FusedQKVInit`` does.
        gate = t.new_empty(t.shape[1:])
        up = t.new_empty(t.shape[1:])
        self.gate_init(gate)
        self.up_init(up)
        with torch.no_grad():
            t.copy_(torch.stack([gate, up]))


def _make_fused_linear_init(gate_init: Callable, up_init: Callable) -> Callable:
    """Build an initializer for a stacked gate/up linear weight."""
    return _FusedLinearInit(gate_init, up_init)


def decoder_vocab_size(model_config: Module.Config) -> int:
    """Assert Decoder.Config type so lint is not annoyed."""
    assert isinstance(model_config, Decoder.Config)
    return model_config.vocab_size


def get_attention_config(
    backend: str,
) -> InnerAttention.Config:
    """Map backend string to an inner_attention config.

    Language models always use block_causal masking (the dataloaders always
    emit per-document positions), so every backend here is a masked attention
    backend.
    """
    if backend == "sdpa":
        # Fork divergence: upstream removed ScaledDotProductInnerAttention from
        # models.common.attention; TPU lane keeps it under experiments/tpu.
        from torchtitan.experiments.tpu.components.attention import (
            ScaledDotProductInnerAttention,
        )

        return ScaledDotProductInnerAttention.Config()
    elif backend == "flex":
        return FlexInnerAttention.Config()
    elif backend == "flex_flash":
        from torchtitan.tools.utils import has_cuda_capability

        if not has_cuda_capability(9, 0):
            raise ValueError(
                "Flash backend of FlexInnerAttention is only supported on Hopper or Blackwell"
            )
        return FlexInnerAttention.Config(
            block_size=(256, 128), kernel_options={"BACKEND": "FLASH"}
        )
    elif backend == "varlen":
        return VarlenInnerAttention.Config()

    else:
        raise ValueError(f"Unknown backend: {backend}")


class _FusedQKVInit:
    """Picklable fused-QKV initializer; see ``fused_qkv_param_init``.

    A top-level class instead of a closure so that model configs carrying it
    can be pickled.
    """

    def __init__(
        self,
        base_init: Callable,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
    ):
        self.base_init = base_init
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.heads_per_kv = n_heads // n_kv_heads

    def __repr__(self) -> str:
        # By value, as `_FusedLinearInit`.
        return (
            f"{type(self).__name__}(base_init={self.base_init!r}, "
            f"n_heads={self.n_heads}, n_kv_heads={self.n_kv_heads}, "
            f"head_dim={self.head_dim})"
        )

    def __call__(self, t):
        n_heads = self.n_heads
        n_kv_heads = self.n_kv_heads
        head_dim = self.head_dim
        heads_per_kv = self.heads_per_kv
        base_init = self.base_init

        tail = t.shape[1:]
        q = t.new_empty(n_heads * head_dim, *tail)
        k = t.new_empty(n_kv_heads * head_dim, *tail)
        v = t.new_empty(n_kv_heads * head_dim, *tail)
        base_init(q)
        base_init(k)
        base_init(v)
        fused = torch.cat(
            [
                q.view(n_kv_heads, heads_per_kv, head_dim, *tail),
                k.view(n_kv_heads, 1, head_dim, *tail),
                v.view(n_kv_heads, 1, head_dim, *tail),
            ],
            dim=1,
        ).view(-1, *tail)
        with torch.no_grad():
            if not isinstance(t, DTensor) and (tp_size := spmd_mesh_size("tp")) > 1:
                mesh = current_spmd_mesh()
                assert mesh is not None
                tp_rank = mesh.get_local_rank("tp")
                fused = fused.chunk(tp_size, dim=0)[tp_rank]
            t.copy_(fused)


def fused_qkv_param_init(
    base_param_init: dict[str, Callable],
    *,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
) -> dict[str, Callable]:
    """Initialize fused ``wqkv`` from logical ``wq``/``wk``/``wv`` draws.

    Q, K, and V are initialized as separate contiguous tensors, then packed into
    the fused ``(n_kv_heads, R, head_dim, dim)`` layout, where
    ``R = heads_per_kv + 2``. This preserves logical initialization order and
    matches the packing used when loading separate checkpoint tensors.

    Parallelism-agnostic RNG: at init ``t`` is the (possibly sharded) matrix --
    e.g. a ``Shard(0)`` DTensor for the colwise wqkv. ``t.new_empty(...)``
    returns ``Replicate`` DTensors, so each ``base_init`` runs on the full tensor
    and draws the same values on every rank (the weights do not depend on the
    TP/FSDP degree). ``cat`` of ``Replicate`` stays ``Replicate``, and the final
    ``copy_`` scatters it into the sharded ``t`` (each rank keeps its shard).
    This "init replicated, then shard" path keeps RNG independent of the
    parallelism.
    """
    out: dict[str, Callable] = {}
    for param in ("weight", "bias"):
        base_init = base_param_init.get(param)
        if base_init is not None:
            out[param] = _FusedQKVInit(base_init, n_heads, n_kv_heads, head_dim)
    return out


def fused_gate_up_param_init(
    gate_param_init: dict[str, Callable],
    up_param_init: dict[str, Callable],
) -> dict[str, Callable] | None:
    """Initialize the logical gate and up slices of a fused ``w13`` weight."""
    gate_init = gate_param_init.get("weight")
    up_init = up_param_init.get("weight")
    if gate_init is None or up_init is None:
        return None
    return {"weight": _make_fused_linear_init(gate_init, up_init)}


# Fork divergence from upstream pytorch/torchtitan: a top-level class instead
# of upstream's closure, as `_FusedLinearInit` / `_FusedQKVInit` above, so model
# configs carrying it can be pickled (spawned TPU tests) and the TPU
# `TpuGroupedExpertsConverter` can read back the per-weight initializers.
class _FusedGroupedGateUpInit:
    """Initializer for a stacked ``[E, 2, F, D]`` grouped gate/up linear weight."""

    def __init__(self, w1_init: Callable, w3_init: Callable) -> None:
        self.w1_init = w1_init
        self.w3_init = w3_init

    def __repr__(self) -> str:
        # By value, so that two configs built by the same recipe print the same.
        return (
            f"{type(self).__name__}(w1_init={self.w1_init!r}, "
            f"w3_init={self.w3_init!r})"
        )

    def __call__(self, weight_E2FD: torch.Tensor) -> None:
        self.w1_init(weight_E2FD[:, 0])
        self.w3_init(weight_E2FD[:, 1])


def fused_grouped_gate_up_param_init(
    param_init: dict[str, Callable],
) -> dict[str, Callable]:
    """Build ``w13.weight`` initialization from logical expert projections."""
    missing = {"w1_EFD", "w3_EFD"} - param_init.keys()
    if missing:
        raise ValueError(f"Missing routed-expert initializers: {sorted(missing)}")

    return {
        "weight": _FusedGroupedGateUpInit(
            param_init["w1_EFD"], param_init["w3_EFD"]
        )
    }


def make_gqa_config(
    *,
    dim: int,
    n_heads: int,
    wqkv_param_init: dict[str, Callable],
    wo_param_init: dict[str, Callable],
    inner_attention: InnerAttention.Config,
    rope: RoPE.Config | None,
    n_kv_heads: int | None = None,
    head_dim: int | None = None,
    qk_norm: RMSNorm.Config | None = None,
    enable_sp: bool,
) -> GQAttention.Config:
    """Build a fully-specified, sharded GQAttention.Config.

    ``rope=None`` builds a NoPE layer (no positional encoding); see
    :class:`GQAttention`.

    The projection types make the standard synchronous TP collectives explicit.
    Without a TP mesh, they execute as ordinary linear modules. The input and
    output use the residual layout selected by ``enable_sp``.
    """
    n_kv = n_kv_heads if n_kv_heads is not None else n_heads
    per_head_dim = head_dim if head_dim is not None else dim // n_heads
    rope = (
        dataclasses.replace(rope, sharding_config=rope_cache_sharding_config())
        if rope is not None
        else None
    )
    if qk_norm is not None:
        qk_norm = dataclasses.replace(
            qk_norm, sharding_config=head_norm_sharding_config()
        )
    inner_attention = dataclasses.replace(
        inner_attention, sharding_config=inner_attention_local_spmd_sharding_config()
    )
    x_layout = residual_activation_placement(enable_sp=enable_sp)

    qkv = QKVLinear.Config(
        head_dim=per_head_dim,
        n_heads=n_heads,
        n_kv_heads=n_kv,
        wqkv=ColumnParallelLinear.Config(
            in_features=dim,
            out_features=(n_heads + 2 * n_kv) * per_head_dim,
            param_init=fused_qkv_param_init(
                wqkv_param_init,
                n_heads=n_heads,
                n_kv_heads=n_kv,
                head_dim=per_head_dim,
            ),
            sharding_config=colwise_sharding_config(input_layout=x_layout),
        ),
    )

    return GQAttention.Config(
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dim=dim,
        qkv_linear=qkv,
        wo=RowParallelLinear.Config(
            in_features=n_heads * per_head_dim,
            out_features=dim,
            param_init=wo_param_init,
            sharding_config=rowwise_sharding_config(output_layout=x_layout),
        ),
        qk_norm=qk_norm,
        inner_attention=inner_attention,
        rope=rope,
        sharding_config=gqa_attention_sharding_config(enable_sp=enable_sp),
    )


def make_ffn_config(
    *,
    dim: int,
    hidden_dim: int,
    w13_param_init: dict[str, Callable],
    w2_param_init: dict[str, Callable],
    enable_sp: bool,
) -> DenseFeedForward.Config:
    """Build a fully-specified, sharded DenseFeedForward.Config.

    ``w1`` and ``w3`` are the gate/up projections and share
    ``w13_param_init``; ``w2`` is the residual output projection. The input
    and output use the residual layout selected by ``enable_sp``.
    """
    x_layout = residual_activation_placement(enable_sp=enable_sp)
    return DenseFeedForward.Config(
        w13=ColumnParallelLinear.Config(
            in_features=dim,
            out_features=hidden_dim,
            num_linears=2,
            param_init=fused_gate_up_param_init(w13_param_init, w13_param_init),
            sharding_config=stacked_colwise_sharding_config(input_layout=x_layout),
        ),
        w2=RowParallelLinear.Config(
            in_features=hidden_dim,
            out_features=dim,
            param_init=w2_param_init,
            sharding_config=rowwise_sharding_config(output_layout=x_layout),
        ),
        sharding_config=feed_forward_sharding_config(enable_sp=enable_sp),
    )


def make_shared_expert_down_proj_config(
    *,
    in_features: int,
    out_features: int,
    param_init: dict[str, Callable],
    enable_sp: bool,
) -> Linear.Config:
    """Build the down projection (``w2``) of an MoE's shared experts.

    With SP, a ``RowParallelLinear`` reduce-scatters its output to the
    sequence-parallel layout. Without SP, a plain ``Linear`` keeps its
    TP-Partial output so the MoE reduces the routed and shared sum once.
    """
    projection = RowParallelLinear if enable_sp else Linear
    return projection.Config(
        in_features=in_features,
        out_features=out_features,
        param_init=param_init,
        sharding_config=shared_expert_rowwise_sharding_config(
            output_layout=shared_experts_output_placement(enable_sp=enable_sp)
        ),
    )


def make_shared_expert_ffn_config(
    *,
    dim: int,
    hidden_dim: int,
    w13_param_init: dict[str, Callable],
    w2_param_init: dict[str, Callable],
    enable_sp: bool,
) -> DenseFeedForward.Config:
    """Build a sharded shared-expert FFN for an MoE.

    ``w1`` and ``w3`` are the gate/up projections and share
    ``w13_param_init``; ``w2`` is the residual output projection (see
    ``make_shared_expert_down_proj_config``).
    """
    x_layout = residual_activation_placement(enable_sp=enable_sp)
    return DenseFeedForward.Config(
        w13=ColumnParallelLinear.Config(
            in_features=dim,
            out_features=hidden_dim,
            num_linears=2,
            param_init=fused_gate_up_param_init(w13_param_init, w13_param_init),
            sharding_config=stacked_colwise_sharding_config(input_layout=x_layout),
        ),
        w2=make_shared_expert_down_proj_config(
            in_features=hidden_dim,
            out_features=dim,
            param_init=w2_param_init,
            enable_sp=enable_sp,
        ),
        sharding_config=shared_experts_sharding_config(enable_sp=enable_sp),
    )


def make_aux_loss_config(
    *,
    type: Literal["sequence_wise", "batch_wise"],
    coeff: float,
    top_k: int,
) -> MoELoadBalanceAuxLoss.Config:
    """Build a MoELoadBalanceAuxLoss.Config for ``router.aux_loss``."""
    return MoELoadBalanceAuxLoss.Config(type=type, coeff=coeff, top_k=top_k)


def make_moe_config(
    *,
    num_experts: int = 8,
    router: TokenChoiceTopKRouter.Config,
    routed_experts: RoutedExperts.Config,
    shared_experts: DenseFeedForward.Config | None = None,
    load_balance_coeff: float | None = None,
    aux_loss_coeff: float | None = None,
    aux_loss_type: Literal["microbatch_wise", "batch_wise"] = "microbatch_wise",
    enable_sp: bool,
) -> MoE.Config:
    """Build a fully-specified, sharded MoE.Config.

    The MoE input and output use the residual layout selected by
    ``enable_sp``. ``router``, ``routed_experts`` and ``shared_experts`` carry
    their own sharding.
    """
    aux_loss = None
    if aux_loss_coeff is not None:
        if aux_loss_type == "microbatch_wise":
            aux_loss = MicrobatchWiseLoadBalanceLoss.Config(coeff=aux_loss_coeff)
        elif aux_loss_type == "batch_wise":
            aux_loss = BatchWiseLoadBalanceLoss.Config(
                coeff=aux_loss_coeff, num_experts=num_experts
            )
        else:
            raise ValueError(
                f"Unknown aux_loss_type {aux_loss_type!r}; expected "
                "'microbatch_wise' or 'batch_wise'."
            )
    router = dataclasses.replace(router, aux_loss=aux_loss)
    return MoE.Config(
        num_experts=num_experts,
        load_balance_coeff=load_balance_coeff,
        router=router,
        routed_experts=routed_experts,
        shared_experts=shared_experts,
        sharding_config=moe_sharding_config(enable_sp=enable_sp),
    )


def make_router_config(
    *,
    dim: int,
    num_experts: int,
    gate_param_init: dict[str, Callable],
    score_func: UnaryActivationFn.Config,
    top_k: int = 1,
    route_norm: bool = False,
    route_norm_epsilon: float = 1e-20,
    route_scale: float = 1.0,
    bias: bool = False,
) -> TokenChoiceTopKRouter.Config:
    """Build a fully-specified, sharded TokenChoiceTopKRouter.Config."""
    return TokenChoiceTopKRouter.Config(
        num_experts=num_experts,
        gate=HiMidLoLinear.Config(
            in_features=dim,
            out_features=num_experts,
            backward_mode="hi_mid_lo",
            bias=bias,
            param_init=gate_param_init,
            sharding_config=router_gate_sharding_config(),
        ),
        top_k=top_k,
        score_func=score_func,
        route_norm=route_norm,
        route_norm_epsilon=route_norm_epsilon,
        route_scale=route_scale,
        sharding_config=router_sharding_config(),
    )


def make_routed_experts_config(
    *,
    dim: int,
    hidden_dim: int,
    num_experts: int,
    top_k: int,
    param_init: dict[str, Callable],
    enable_ep: bool,
) -> RoutedExperts.Config:
    """Build sharded routed experts with gate/up and down projections.

    Expert weights use sparse ``{EP}`` placements when ``enable_ep`` and
    dense replicated placements otherwise.
    """
    missing = {"w1_EFD", "w2_EDF", "w3_EFD"} - param_init.keys()
    if param_init and missing:
        raise ValueError(f"Missing routed-expert initializers: {sorted(missing)}")

    return RoutedExperts.Config(
        w13=GroupedLinear.Config(
            group_size=num_experts,
            in_features=dim,
            out_features=hidden_dim,
            num_linears=2,
            param_init=(
                fused_grouped_gate_up_param_init(param_init) if param_init else None
            ),
            sharding_config=routed_expert_linear_sharding_config(enable_ep=enable_ep),
        ),
        w2=GroupedLinear.Config(
            group_size=num_experts,
            in_features=hidden_dim,
            out_features=dim,
            param_init={"weight": param_init["w2_EDF"]} if param_init else None,
            sharding_config=routed_expert_linear_sharding_config(enable_ep=enable_ep),
        ),
        token_dispatcher=AllToAllTokenDispatcher.Config(
            num_experts=num_experts,
            top_k=top_k,
        ),
        sharding_config=routed_experts_sharding_config(),
    )


def moe_load_balance_aux_loss_configs(
    layers: list,
) -> list[MoELoadBalanceAuxLoss.Config]:
    """The ``MoELoadBalanceAuxLoss`` router configs among ``layers``.

    Upstream aux losses (e.g. MicrobatchWiseLoadBalanceLoss) self-normalize and
    are not included.
    """
    configs = []
    for layer_cfg in layers:
        moe_cfg = getattr(layer_cfg, "feed_forward", None)
        aux_loss = getattr(getattr(moe_cfg, "router", None), "aux_loss", None)
        if isinstance(aux_loss, MoELoadBalanceAuxLoss.Config):
            configs.append(aux_loss)
    return configs


def update_moe_aux_loss_configs(
    layers: list,
    *,
    pp_enabled: bool,
    local_global_batch_size: int,
    global_batch_size: int,
    seq_len: int,
) -> None:
    """Update aux loss configs for all MoE layers from trainer config.

    Call this from each model's ``update_from_config`` to set
    ``global_batch_size`` for gradient normalization across PP microbatches,
    gradient accumulation steps, and DP ranks (FSDP sum), and ``seq_len`` so
    the loss can work on the router's flat ``[T, E]`` outputs. Also validates
    that batch-wise aux loss is not used with PP or gradient accumulation.
    """
    for aux_loss in moe_load_balance_aux_loss_configs(layers):
        if aux_loss.type == "batch_wise" and pp_enabled:
            raise ValueError(
                "batch_wise MoE aux loss is incompatible with pipeline "
                "parallelism. Use sequence_wise instead."
            )
        if aux_loss.type == "batch_wise" and global_batch_size != local_global_batch_size:
            raise ValueError(
                "batch_wise MoE aux loss is incompatible with gradient accumulation: "
                f"global batch is {global_batch_size} sequences but one step covers "
                f"{local_global_batch_size} (per-rank microbatch x DP degree). Use "
                "sequence_wise, or set training.num_tokens_per_train_step to "
                "training.num_tokens_per_microbatch_per_dp_rank * data-parallel degree."
            )
        aux_loss.global_batch_size = global_batch_size
        aux_loss.seq_len = seq_len

