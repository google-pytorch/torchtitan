# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass, field

import spmd_types as spmd
import torch
from torch.distributed.tensor import DTensor
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_dense_sp_enabled, spmd_mesh_group
from torchtitan.experiments.tpu.components.remat_regions import (
    FEED_FORWARD_W13,
    MOE_SHARED_EXPERTS_W13,
    annotate_region,
)
from torchtitan.models.common.activation import BinaryActivationFn, SwiGLU
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    Linear,
    SharedExpertRowParallelLinear,
)
from torchtitan.protocols.module import Module

# Shape suffix legend:
#   T = token dimensions, D = model dimension, F = feed-forward hidden dimension

__all__ = ["FeedForward", "compute_ffn_hidden_dim"]


def compute_ffn_hidden_dim(
    dim: int,
    *,
    multiple_of: int = 1,
    ffn_dim_multiplier: float | None = None,
) -> int:
    """Compute the SwiGLU hidden dimension for Llama3/4-style models.

    This applies the 2/3 scaling, optional multiplier, and rounds up to multiple_of.
    """
    hidden_dim = int(2 * 4 * dim / 3)
    if ffn_dim_multiplier is not None:
        hidden_dim = int(ffn_dim_multiplier * hidden_dim)
    return multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)


class FeedForward(Module):
    """SwiGLU feed-forward with one physical gate-and-up projection.

    ``w13`` stores the gate and up projections as ``[2, F, D]``. Config takes the
    **final** hidden_dim (no internal 2/3 scaling). Use
    compute_ffn_hidden_dim() for Llama3/4-style dim computation.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        w13: Linear.Config
        w2: Linear.Config
        activation_fn: BinaryActivationFn.Config = field(default_factory=SwiGLU.Config)

    def __init__(self, config: Config):
        super().__init__()
        if config.w13.num_linears != 2:
            raise ValueError(
                "FeedForward w13 requires num_linears=2 for gate/up projections"
            )
        self.w13 = config.w13.build()
        self.w2 = config.w2.build()
        self.activation_fn = config.activation_fn.build()
        self._w13_remat_region = (
            MOE_SHARED_EXPERTS_W13
            if isinstance(self.w2, SharedExpertRowParallelLinear)
            else FEED_FORWARD_W13
        )

    def _run_w13_annotated(self, x: torch.Tensor) -> torch.Tensor | None:
        w13_fwd = type(self.w13).forward
        if not (
            isinstance(self.w13, torch.nn.Linear)
            and (
                w13_fwd is torch.nn.Linear.forward
                or (
                    w13_fwd in (Linear.forward, ColumnParallelLinear.forward)
                    and type(self.w13)._linear is Linear._linear
                )
            )
        ):
            return None
        raw_weight, raw_bias = self.w13.weight, self.w13.bias
        if isinstance(raw_weight, DTensor):
            return None
        tp_group = (
            spmd_mesh_group(MeshAxisName.TP)
            if isinstance(self.w13, ColumnParallelLinear)
            else None
        )
        x_in = (
            spmd.redistribute(
                x,
                tp_group,
                src=spmd.S(0) if spmd_dense_sp_enabled() else spmd.I,
                dst=spmd.R,
                backward_options={"op_dtype": x.dtype},
            )
            if tp_group is not None
            else x
        )
        weight_2d = raw_weight.flatten(0, -2)
        bias_1d = None if raw_bias is None else raw_bias.flatten()
        region = getattr(self, "_w13_remat_region", FEED_FORWARD_W13)
        with annotate_region(region):
            out_2d = F.linear(x_in, weight_2d, bias_1d)
        if getattr(self.w13, "num_linears", 1) == 1:
            return out_2d
        return out_2d.unflatten(-1, raw_weight.shape[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up_T2F = self._run_w13_annotated(x)
        if gate_up_T2F is None:
            gate_up_T2F = remat.region(
                self.w13,
                self.remat_region_name("w13"),
                recompute=self.remat_should_recompute("w13"),
            )(x)
        gate_TF, up_TF = gate_up_T2F.unbind(-2)
        remat.recompute_needs_tensor(gate_TF, up_TF)
        out_TD = remat.region(
            self.w2,
            self.remat_region_name("w2"),
            recompute=self.remat_should_recompute("w2"),
        )(self.activation_fn(gate_TF, up_TF))
        remat.recompute_needs_tensor(out_TD)
        return out_TD
