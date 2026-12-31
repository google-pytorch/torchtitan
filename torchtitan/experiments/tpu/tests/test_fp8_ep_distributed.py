# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-rank TPU integration tests for FP8 grouped experts under EP and scan.

Covers:
1. Ring-of-Experts (roe_zero_pad_tail=False) EP=2 vs EP=1 FP8 parity & finiteness
   (balanced and skewed all-to-one routing where one EP rank gets zero rows).
2. Ragged All-to-All (dropless and capped/drop ep_capacity_factor=0.5) FP8 EP.
3. EP token chunking (num_token_chunks=2, FP32 chunk dW accumulation) with FP8.
4. Pre-quantized FP8 weight all-gather on 8-rank TPU meshes for Case A
   (EP=1 flattened stacks, E < world_size, gather_dim=0), Case B1 (EP=2,
   efsdp=4, efsdp * ep > E and divisible -> flattened gather_dim=0), and
   Case B2 (EP=2, efsdp=4, efsdp * ep does not divide E -> unflattened
   gather_dim=1), including reduce_max_like tracing.
"""

import functools

from absl.testing import absltest
import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torchtitan.config import PrecisionConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.experiments.graph_trainer.simple_fsdp import (
    data_parallel,
    MixedPrecisionPolicy,
)
from torchtitan.experiments.tpu.components.grouped_experts import TpuGroupedExperts
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
)
from torchtitan.experiments.tpu.distributed import distributed
from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
    _mangle,
    LayerStack,
    LayerStackHolder,
    shard_expert_stacks,
    StackedLayers,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    gather_like,
    plan_stacked_gathers,
    reduce_max_like,
)
from torchtitan.experiments.tpu.kernels import fp8_expert_segment_matmul as fp8_esm
from torchtitan.experiments.tpu.testing import base_distributed_device_test

_TILING = (128, 0, 0)
_DRHS_TILING = (128, 128, 0)
_FP8_TILINGS = (_TILING, _TILING, _DRHS_TILING)


def _rel_err(got: torch.Tensor, want: torch.Tensor) -> float:
    got_f = got.detach().float().cpu()
    want_f = want.detach().float().cpu()
    denom = want_f.norm().item()
    if denom == 0.0:
        return got_f.norm().item()
    return (got_f - want_f).norm().item() / denom


def _build_fp8_routed_experts(
    *,
    num_experts: int,
    top_k: int,
    dim: int,
    hidden_dim: int,
    ep_transport: str,
    ep_mesh,
    ep_rank: int,
    device: torch.device,
    w1_full: torch.Tensor,
    w2_full: torch.Tensor,
    w3_full: torch.Tensor,
    ep_capacity_factor: float | None = None,
    num_token_chunks: int = 1,
    scale_before_down_proj: bool = False,
    fp8_use_gmm_v2: bool = False,
) -> TpuRoutedExperts:
    local_e = num_experts // ep_mesh.size() if ep_mesh is not None else num_experts
    tilings = ((0, 0, 0), (0, 0, 0), (0, 0, 0)) if fp8_use_gmm_v2 else _FP8_TILINGS
    experts_cfg = TpuGroupedExperts.Config(
        dim=dim,
        hidden_dim=hidden_dim,
        num_experts=local_e,
        use_pallas_grouped_mm=True,
        use_kernel_native_weight_layout=True,
        use_fp8_grouped_mm=True,
        fp8_w13_tilings=tilings,
        fp8_w2_tilings=tilings,
        fp8_w13_fused_lhs_quant=False,
        fp8_use_gmm_v2=fp8_use_gmm_v2,
    )
    dispatcher_cfg = TpuAllToAllTokenDispatcher.Config(
        num_experts=num_experts,
        top_k=top_k,
        ep_transport=ep_transport,
        ep_capacity_factor=ep_capacity_factor,
        roe_zero_pad_tail=False,
        fuse_route_score_backward=not scale_before_down_proj,
    )
    routed = TpuRoutedExperts.Config(
        inner_experts=experts_cfg,
        token_dispatcher=dispatcher_cfg,
        scale_before_down_proj=scale_before_down_proj,
        num_token_chunks=num_token_chunks,
        accumulate_chunk_weight_grads_fp32=True,
    ).build().to(device=device, dtype=torch.bfloat16)

    start_e = ep_rank * local_e if ep_mesh is not None else 0
    end_e = start_e + local_e
    with torch.no_grad():
        routed.inner_experts.w1_EDF.copy_(w1_full[start_e:end_e])
        routed.inner_experts.w2_EFD.copy_(w2_full[start_e:end_e])
        routed.inner_experts.w3_EDF.copy_(w3_full[start_e:end_e])

    if ep_mesh is not None:
        routed.token_dispatcher.ep_mesh = ep_mesh
        routed.register_buffer(
            "_ep_local_rank",
            torch.tensor([ep_rank], dtype=torch.long, device=device),
            persistent=False,
        )
        routed.token_dispatcher.bind_ep_rank_holder(routed)
    return routed


def _run_fp8_ep_transport_parity(
    device,
    rank,
    world_size,
    *,
    ep_transport: str,
    mode: str = "balanced",
    ep_capacity_factor: float | None = None,
    scale_before_down_proj: bool = False,
    fp8_use_gmm_v2: bool = False,
):
    ep_size = 2
    assert world_size % ep_size == 0
    mesh = init_device_mesh(
        device.type, (world_size // ep_size, ep_size), mesh_dim_names=("dp", "ep")
    )
    ep_mesh = mesh["ep"]
    ep_rank = ep_mesh.get_local_rank()
    ep_group = ep_mesh.get_group()

    num_experts, top_k, dim, hidden_dim = 8, 2, 256, 256
    tokens_per_rank = 128
    total_tokens = tokens_per_rank * ep_size

    torch.manual_seed(1234)
    w1_full = (
        torch.randn(num_experts, dim, hidden_dim, dtype=torch.bfloat16, device=device)
        * 0.05
    )
    w2_full = (
        torch.randn(num_experts, hidden_dim, dim, dtype=torch.bfloat16, device=device)
        * 0.05
    )
    w3_full = (
        torch.randn(num_experts, dim, hidden_dim, dtype=torch.bfloat16, device=device)
        * 0.05
    )
    global_x = torch.randn(total_tokens, dim, dtype=torch.bfloat16, device=device)
    global_scores = (
        0.1 + torch.rand(total_tokens, top_k, dtype=torch.float32, device=device)
    )
    if mode == "skewed":
        # Route 100% of tokens to rank 0's local experts [0..3]; rank 1 gets 0 rows.
        global_ids = torch.randint(0, num_experts // ep_size, (total_tokens, top_k), device=device)
    else:
        global_ids = torch.randint(0, num_experts, (total_tokens, top_k), device=device)
    global_grad_out = torch.randn(total_tokens, dim, dtype=torch.bfloat16, device=device)

    sl = slice(ep_rank * tokens_per_rank, (ep_rank + 1) * tokens_per_rank)
    local_x = global_x[sl].detach().clone().requires_grad_(True)
    local_scores = global_scores[sl].detach().clone().requires_grad_(True)
    local_ids = global_ids[sl]

    routed_ep = _build_fp8_routed_experts(
        num_experts=num_experts,
        top_k=top_k,
        dim=dim,
        hidden_dim=hidden_dim,
        ep_transport=ep_transport,
        ep_mesh=ep_mesh,
        ep_rank=ep_rank,
        device=device,
        w1_full=w1_full,
        w2_full=w2_full,
        w3_full=w3_full,
        ep_capacity_factor=ep_capacity_factor,
        scale_before_down_proj=scale_before_down_proj,
        fp8_use_gmm_v2=fp8_use_gmm_v2,
    )
    out_ep = routed_ep(
        local_x,
        local_scores,
        local_ids,
        torch.nn.functional.one_hot(local_ids, num_experts).sum(dim=-2),
    )
    out_ep.backward(global_grad_out[sl])

    assert torch.isfinite(out_ep.float()).all(), f"{ep_transport}/{mode} out non-finite"
    assert torch.isfinite(local_x.grad.float()).all(), f"{ep_transport}/{mode} dx non-finite"
    assert torch.isfinite(local_scores.grad.float()).all(), f"{ep_transport}/{mode} ds non-finite"
    for name, p in routed_ep.inner_experts.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad.float()).all(), (
            f"{ep_transport}/{mode} {name}.grad non-finite"
        )
        if mode == "skewed" and ep_rank == 1:
            torch.testing.assert_close(
                p.grad.cpu(), torch.zeros_like(p.grad.cpu()), rtol=0, atol=0
            )

    if ep_capacity_factor is not None:
        # Capped/drop mode intentionally drops routes past capacity; finiteness
        # and shape/backward stability are checked above.
        return

    # Dropless EP=2 must closely match EP=1 FP8 (differences come only from
    # per-EP-rank vs global column weight scales).
    ref_x = global_x.detach().clone().requires_grad_(True)
    ref_scores = global_scores.detach().clone().requires_grad_(True)
    routed_ref = _build_fp8_routed_experts(
        num_experts=num_experts,
        top_k=top_k,
        dim=dim,
        hidden_dim=hidden_dim,
        ep_transport="all_to_all",
        ep_mesh=None,
        ep_rank=0,
        device=device,
        w1_full=w1_full,
        w2_full=w2_full,
        w3_full=w3_full,
        scale_before_down_proj=scale_before_down_proj,
        fp8_use_gmm_v2=fp8_use_gmm_v2,
    )
    out_ref = routed_ref(
        ref_x,
        ref_scores,
        global_ids,
        torch.nn.functional.one_hot(global_ids, num_experts).sum(dim=-2),
    )
    out_ref.backward(global_grad_out)

    assert _rel_err(out_ep, out_ref[sl]) < 0.08
    assert _rel_err(local_x.grad, ref_x.grad[sl]) < 0.15
    assert _rel_err(local_scores.grad, ref_scores.grad[sl]) < 0.15
    local_e = num_experts // ep_size
    e_sl = slice(ep_rank * local_e, (ep_rank + 1) * local_e)
    for attr in ("w1_EDF", "w2_EFD", "w3_EDF"):
        ep_g = getattr(routed_ep.inner_experts, attr).grad
        ref_g = getattr(routed_ref.inner_experts, attr).grad[e_sl]
        assert _rel_err(ep_g, ref_g) < 0.15, f"{ep_transport}/{mode} {attr} grad mismatch"
    dist.barrier(group=ep_group)


def _run_fp8_ep_chunking_parity(device, rank, world_size):
    ep_size = 2
    mesh = init_device_mesh(
        device.type, (world_size // ep_size, ep_size), mesh_dim_names=("dp", "ep")
    )
    ep_mesh = mesh["ep"]
    ep_rank = ep_mesh.get_local_rank()

    num_experts, top_k, dim, hidden_dim = 8, 2, 256, 256
    tokens_per_rank = 256
    total_tokens = tokens_per_rank * ep_size

    torch.manual_seed(5678)
    w1_full = (
        torch.randn(num_experts, dim, hidden_dim, dtype=torch.bfloat16, device=device)
        * 0.05
    )
    w2_full = (
        torch.randn(num_experts, hidden_dim, dim, dtype=torch.bfloat16, device=device)
        * 0.05
    )
    w3_full = (
        torch.randn(num_experts, dim, hidden_dim, dtype=torch.bfloat16, device=device)
        * 0.05
    )
    global_x = torch.randn(total_tokens, dim, dtype=torch.bfloat16, device=device)
    global_scores = (
        0.1 + torch.rand(total_tokens, top_k, dtype=torch.float32, device=device)
    )
    global_ids = torch.randint(0, num_experts, (total_tokens, top_k), device=device)
    global_grad_out = torch.randn(total_tokens, dim, dtype=torch.bfloat16, device=device)
    sl = slice(ep_rank * tokens_per_rank, (ep_rank + 1) * tokens_per_rank)

    def run(num_chunks: int):
        x = global_x[sl].detach().clone().requires_grad_(True)
        scores = global_scores[sl].detach().clone().requires_grad_(True)
        ids = global_ids[sl]
        routed = _build_fp8_routed_experts(
            num_experts=num_experts,
            top_k=top_k,
            dim=dim,
            hidden_dim=hidden_dim,
            ep_transport="ring_of_experts",
            ep_mesh=ep_mesh,
            ep_rank=ep_rank,
            device=device,
            w1_full=w1_full,
            w2_full=w2_full,
            w3_full=w3_full,
            num_token_chunks=num_chunks,
        )
        out = routed(
            x,
            scores,
            ids,
            torch.nn.functional.one_hot(ids, num_experts).sum(dim=-2),
        )
        out.backward(global_grad_out[sl])
        w_grads = tuple(
            getattr(routed.inner_experts, attr).grad.detach().clone()
            for attr in ("w1_EDF", "w2_EFD", "w3_EDF")
        )
        return out.detach(), x.grad.detach(), scores.grad.detach(), w_grads

    out1, dx1, ds1, dw1 = run(num_chunks=1)
    out2, dx2, ds2, dw2 = run(num_chunks=2)

    assert torch.isfinite(out2.float()).all()
    assert torch.isfinite(dx2.float()).all()
    assert torch.isfinite(ds2.float()).all()
    assert _rel_err(out2, out1) < 0.05
    assert _rel_err(dx2, dx1) < 0.08
    assert _rel_err(ds2, ds1) < 0.08
    for g2, g1 in zip(dw2, dw1):
        assert torch.isfinite(g2.float()).all()
        assert _rel_err(g2, g1) < 0.1


def _run_prequantized_fp8_gather_cases(device, rank, world_size):
    """Tests Case A (EP=1 flattened) and Case B (EP=2, efsdp=4, gather_dim=1)."""
    del rank
    assert world_size == 8
    import torchtitan.distributed.parallelism_context as parallel_dims_mod  # pylint: disable=g-import-not-at-top

    parallel_dims_mod.device_type = device.type
    n_layers, num_experts, d_model, f_dim = 2, 4, 256, 128

    torch.manual_seed(9001)
    w1_ref = (
        torch.randn(n_layers, num_experts, d_model, f_dim, dtype=torch.bfloat16, device=device)
        * 0.05
    )
    w3_ref = (
        torch.randn(n_layers, num_experts, d_model, f_dim, dtype=torch.bfloat16, device=device)
        * 0.05
    )
    w2_ref = (
        torch.randn(n_layers, num_experts, f_dim, d_model, dtype=torch.bfloat16, device=device)
        * 0.05
    )

    # --- Case A: EP=1, world_size=8 > num_experts=4 -> flattened [L, E*K, N] ---
    fsdp_mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("fsdp",))
    holder_a = LayerStackHolder()
    holder_a.register_parameter("moe__experts__w1_EDF", nn.Parameter(w1_ref.clone()))
    holder_a.register_parameter("moe__experts__w3_EDF", nn.Parameter(w3_ref.clone()))
    holder_a.register_parameter("moe__experts__w2_EFD", nn.Parameter(w2_ref.clone()))
    holder_a.flatten_for(world_size)
    assert set(holder_a.layer_shapes) == {
        "moe__experts__w1_EDF",
        "moe__experts__w3_EDF",
        "moe__experts__w2_EFD",
    }
    data_parallel(
        holder_a,
        fsdp_mesh,
        "fully_shard",
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
        ),
        shard_dim=holder_a.plan_shard_dims(world_size),
    )
    holder_a.build_split_meshes()
    plan_a = plan_stacked_gathers(holder_a)
    for key, spec in plan_a.items():
        assert spec.sharded and spec.gather_dim == 0, f"Case A {key}: {spec}"

    # Verify prequantize_weight_shard + reduce_max_like + view matches full ref.
    w1_shard = holder_a._parameters["moe__experts__w1_EDF"].to_local()[0]
    w3_shard = holder_a._parameters["moe__experts__w3_EDF"].to_local()[0]
    shard_13 = torch.cat([w1_shard, w3_shard], dim=-1)
    spec_13 = plan_a["moe__experts__w1_EDF"]
    q13_flat, s13 = fp8_esm.prequantize_weight_shard(
        shard_13,
        functools.partial(gather_like, spec=spec_13),
        reduce_amax=functools.partial(reduce_max_like, spec=spec_13),
    )
    q13_3d = q13_flat.view(num_experts, d_model, 2 * f_dim)
    want_q13, want_s13 = fp8_esm.prequantize_weight_shard(
        torch.cat([w1_ref[0], w3_ref[0]], dim=-1), lambda t: t
    )
    torch.testing.assert_close(s13.cpu(), want_s13.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(q13_3d.cpu().float(), want_q13.cpu().float(), rtol=0, atol=0)

    # --- Case B1: EP=2, edp_shard=4, edp_shard * ep = 8 > num_experts=4 (divisible) -> flattened 2D gather_dim=0 ---
    pdims = ParallelismContext(
        dp_replicate=1,
        dp_shard=world_size,
        cp=1,
        tp=1,
        pp=1,
        ep=2,
        world_size=world_size,
    )
    expert_holder = LayerStackHolder()
    expert_holder.register_parameter(
        "moe__routed_experts__inner_experts__w1_EDF", nn.Parameter(w1_ref.clone())
    )
    expert_holder.register_parameter(
        "moe__routed_experts__inner_experts__w3_EDF", nn.Parameter(w3_ref.clone())
    )
    expert_holder.register_parameter(
        "moe__routed_experts__inner_experts__w2_EFD", nn.Parameter(w2_ref.clone())
    )

    stack = LayerStack(nn.ModuleDict(), holder=LayerStackHolder(), expert_holder=expert_holder)
    stack.names = [
        "moe.routed_experts.inner_experts.w1_EDF",
        "moe.routed_experts.inner_experts.w3_EDF",
        "moe.routed_experts.inner_experts.w2_EFD",
    ]
    model = nn.Module()
    model.layers = StackedLayers(nn.ModuleDict(), [stack], use_scan=True)
    sharded = shard_expert_stacks(
        model,
        parallelism_context=pdims,
        precision=PrecisionConfig(
            param_dtype="bfloat16", reduce_dtype="bfloat16"
        ),
    )
    assert sharded
    assert set(expert_holder.layer_shapes) == {
        "moe__routed_experts__inner_experts__w1_EDF",
        "moe__routed_experts__inner_experts__w3_EDF",
        "moe__routed_experts__inner_experts__w2_EFD",
    }
    # Subsequent dense-FSDP flatten_for call on an already-sharded holder must be a no-op.
    expert_holder.flatten_for(world_size)
    expert_holder.build_split_meshes()
    # Verify as_layer_shape reconstructs exact per-layer [E, K, N] DTensor view.
    w1_layer0 = expert_holder.as_layer_shape(
        "moe__routed_experts__inner_experts__w1_EDF",
        expert_holder._parameters["moe__routed_experts__inner_experts__w1_EDF"][0],
    )
    assert tuple(w1_layer0.shape) == (num_experts, d_model, f_dim)
    torch.testing.assert_close(w1_layer0.full_tensor().cpu(), w1_ref[0].cpu(), rtol=0, atol=0)

    plan_b = plan_stacked_gathers(expert_holder)
    for key, spec in plan_b.items():
        assert spec.sharded and spec.gather_dim == 0, f"Case B1 {key}: {spec}"

    # Verify LayerStack._plan_prequantized_gathers accepts flattened EP (gather_dim=0)
    # with EP-local shapes and _prequantized_scan_body reproduces exact EP-local weights.
    stack.fsdp_plan = plan_b
    experts_template = TpuGroupedExperts.Config(
        dim=d_model,
        hidden_dim=f_dim,
        num_experts=num_experts,
        use_pallas_grouped_mm=True,
        use_kernel_native_weight_layout=True,
        use_fp8_grouped_mm=True,
        fp8_gather_quantized_weights=True,
    ).build()
    template = nn.Module()
    template.moe = nn.Module()
    template.moe.routed_experts = nn.Module()
    template.moe.routed_experts.inner_experts = experts_template
    eff_shapes_b1 = {
        n: LayerStack._effective_layer_shape(expert_holder, _mangle(n))
        for n in stack.names
        if _mangle(n) in expert_holder.layer_shapes
    }
    assert eff_shapes_b1["moe.routed_experts.inner_experts.w1_EDF"] == torch.Size(
        (num_experts // 2, d_model, f_dim)
    )
    prequant = stack._plan_prequantized_gathers(template, eff_shapes_b1)
    assert len(prequant) == 2, f"Expected fp8_w13 and fp8_w2 in plan, got {prequant}"

    ep_rank = pdims.get_mesh("ep").get_local_rank()
    local_e = num_experts // 2
    e_sl = slice(ep_rank * local_e, (ep_rank + 1) * local_e)
    captured = {}

    def capture_body(carry, params):
        captured.update(params)
        return carry

    scan_body = stack._prequantized_scan_body(capture_body, prequant)
    slices = {
        key: param.to_local()[0] if isinstance(param, DTensor) else param[0]
        for key, param in expert_holder._parameters.items()
    }
    scan_body(torch.zeros(1, device=device), slices)

    want_ep_q13, want_ep_s13 = fp8_esm.prequantize_weight_shard(
        torch.cat([w1_ref[0, e_sl], w3_ref[0, e_sl]], dim=-1), lambda t: t
    )
    want_ep_q2, want_ep_s2 = fp8_esm.prequantize_weight_shard(
        w2_ref[0, e_sl], lambda t: t
    )
    torch.testing.assert_close(
        captured["moe.routed_experts.inner_experts.fp8_w13_scale"].cpu(),
        want_ep_s13.cpu(),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        captured["moe.routed_experts.inner_experts.fp8_w13_q"].cpu().float(),
        want_ep_q13.cpu().float(),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        captured["moe.routed_experts.inner_experts.fp8_w2_scale"].cpu(),
        want_ep_s2.cpu(),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        captured["moe.routed_experts.inner_experts.fp8_w2_q"].cpu().float(),
        want_ep_q2.cpu().float(),
        rtol=0,
        atol=0,
    )

    # --- Case B2: EP=2, efsdp=4, efsdp * ep = 8 does NOT divide num_experts=6 -> unflattened gather_dim=1 ---
    num_experts_uneven = 6
    torch.manual_seed(9002)
    w1_u = torch.randn(n_layers, num_experts_uneven, d_model, f_dim, dtype=torch.bfloat16, device=device) * 0.05
    w3_u = torch.randn(n_layers, num_experts_uneven, d_model, f_dim, dtype=torch.bfloat16, device=device) * 0.05
    w2_u = torch.randn(n_layers, num_experts_uneven, f_dim, d_model, dtype=torch.bfloat16, device=device) * 0.05
    holder_u = LayerStackHolder()
    holder_u.register_parameter(
        "moe__routed_experts__inner_experts__w1_EDF", nn.Parameter(w1_u.clone())
    )
    holder_u.register_parameter(
        "moe__routed_experts__inner_experts__w3_EDF", nn.Parameter(w3_u.clone())
    )
    holder_u.register_parameter(
        "moe__routed_experts__inner_experts__w2_EFD", nn.Parameter(w2_u.clone())
    )
    stack_u = LayerStack(nn.ModuleDict(), holder=LayerStackHolder(), expert_holder=holder_u)
    stack_u.names = [
        "moe.routed_experts.inner_experts.w1_EDF",
        "moe.routed_experts.inner_experts.w3_EDF",
        "moe.routed_experts.inner_experts.w2_EFD",
    ]
    model_u = nn.Module()
    model_u.layers = StackedLayers(nn.ModuleDict(), [stack_u], use_scan=True)
    assert shard_expert_stacks(
        model_u,
        parallelism_context=pdims,
        precision=PrecisionConfig(param_dtype="bfloat16", reduce_dtype="bfloat16"),
    )
    assert not holder_u.layer_shapes
    plan_u = plan_stacked_gathers(holder_u)
    for key, spec in plan_u.items():
        assert spec.sharded and spec.gather_dim == 1, f"Case B2 {key}: {spec}"
    stack_u.fsdp_plan = plan_u
    tmpl_u = nn.Module()
    tmpl_u.moe = nn.Module()
    tmpl_u.moe.routed_experts = nn.Module()
    tmpl_u.moe.routed_experts.inner_experts = TpuGroupedExperts.Config(
        dim=d_model,
        hidden_dim=f_dim,
        num_experts=num_experts_uneven,
        use_pallas_grouped_mm=True,
        use_kernel_native_weight_layout=True,
        use_fp8_grouped_mm=True,
        fp8_gather_quantized_weights=True,
    ).build()
    prequant_u = stack_u._plan_prequantized_gathers(tmpl_u, {})
    assert len(prequant_u) == 2
    cap_u = {}
    scan_body_u = stack_u._prequantized_scan_body(lambda c, p: (cap_u.update(p), c)[1], prequant_u)
    slices_u = {k: p.to_local()[0] for k, p in holder_u._parameters.items()}
    scan_body_u(torch.zeros(1, device=device), slices_u)
    e_sl_u = slice(ep_rank * 3, (ep_rank + 1) * 3)
    want_uq13, want_us13 = fp8_esm.prequantize_weight_shard(
        torch.cat([w1_u[0, e_sl_u], w3_u[0, e_sl_u]], dim=-1), lambda t: t
    )
    torch.testing.assert_close(
        cap_u["moe.routed_experts.inner_experts.fp8_w13_scale"].cpu(),
        want_us13.cpu(),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        cap_u["moe.routed_experts.inner_experts.fp8_w13_q"].cpu().float(),
        want_uq13.cpu().float(),
        rtol=0,
        atol=0,
    )

    # Also verify the prequantized scan body (including reduce_max_like
    # all_reduce("max") and gather_like(dim=0)) traces and executes inside
    # torch.ops.higher_order.scan under torch.compile(backend="tpu").
    from torch._higher_order_ops.scan import scan as hop_scan  # pylint: disable=g-import-not-at-top

    xs_b = {
        key: param.to_local().detach() if isinstance(param, DTensor) else param.detach()
        for key, param in expert_holder._parameters.items()
    }

    def scan_body_for_compile(carry, layer_slices):
        def inner(c, params):
            return c + params["moe.routed_experts.inner_experts.fp8_w13_scale"].sum()

        sb = stack._prequantized_scan_body(inner, prequant)
        return sb(carry, layer_slices)

    compiled = torch.compile(
        lambda x_in: hop_scan(
            scan_body_for_compile, torch.zeros((), device=device), x_in
        ),
        backend="tpu",
        fullgraph=True,
    )
    carry_out, _ = compiled(xs_b)
    want_ep_s13_l1 = fp8_esm.prequantize_weight_shard(
        torch.cat([w1_ref[1, e_sl], w3_ref[1, e_sl]], dim=-1), lambda t: t
    )[1]
    expected_sum = want_ep_s13.sum() + want_ep_s13_l1.sum()
    torch.testing.assert_close(
        carry_out.cpu(), expected_sum.cpu(), rtol=1e-5, atol=1e-5
    )


class Fp8EpDistributedTest(base_distributed_device_test.BaseDistributedDeviceTest):
    """Multi-rank TPU integration tests for FP8 experts + EP + prequantized gather."""

    def _on_devices(self, worker):
        distributed.run_distributed(
            self.num_devices, self.accelerator_device_type, worker
        )

    def test_fp8_roe_ep_matches_ep1_balanced(self):
        self._on_devices(
            functools.partial(
                _run_fp8_ep_transport_parity,
                ep_transport="ring_of_experts",
                mode="balanced",
            )
        )

    def test_fp8_roe_ep_matches_ep1_skewed(self):
        self._on_devices(
            functools.partial(
                _run_fp8_ep_transport_parity,
                ep_transport="ring_of_experts",
                mode="skewed",
            )
        )

    def test_fp8_roe_ep_scale_before_down_proj_and_v2_matches_ep1(self):
        self._on_devices(
            functools.partial(
                _run_fp8_ep_transport_parity,
                ep_transport="ring_of_experts",
                mode="balanced",
                scale_before_down_proj=True,
                fp8_use_gmm_v2=True,
            )
        )

    def test_fp8_ragged_all_to_all_dropless_and_capped(self):
        self._on_devices(
            functools.partial(
                _run_fp8_ep_transport_parity,
                ep_transport="ragged_all_to_all",
                mode="balanced",
                ep_capacity_factor=None,
            )
        )
        self._on_devices(
            functools.partial(
                _run_fp8_ep_transport_parity,
                ep_transport="ragged_all_to_all",
                mode="balanced",
                ep_capacity_factor=0.5,
            )
        )

    def test_fp8_ep_token_chunking_matches_unchunked(self):
        self._on_devices(_run_fp8_ep_chunking_parity)

    def test_prequantized_fp8_gather_flattened_and_ep_gather_dim_1(self):
        self._on_devices(_run_prequantized_fp8_gather_cases)


if __name__ == "__main__":
    absltest.main()
