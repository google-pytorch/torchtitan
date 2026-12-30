# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for EP token chunking, FP32 cross-chunk dW, and the chunk barrier pass."""

import operator
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed._composable.fsdp import FSDPModule
from torch.distributed.device_mesh import init_device_mesh
import torch.nn.functional as F
from torch.fx.experimental.proxy_tensor import make_fx

from torchtitan.experiments.tpu.components.expert_parallel import (
    default_num_token_chunks,
)
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
    collect_ep_drop_stat_tensors,
    collect_ep_load_stat_tensors,
    configure_ep_drop_stats,
    configure_ep_load_stats,
)
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.distributed import distributed
from torchtitan.experiments.tpu.testing.roe_reference import (
    ReferenceRoETokenDispatcher,
)
from torchtitan.experiments.tpu.graph_trainer.passes.insert_ep_chunk_barriers import (
    apply_ep_chunk_barrier_pass,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    _optimization_barrier,
)
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.models.common.moe.moe import _tokens_per_expert


class _CountingRaggedSwiGLUExperts(torch.nn.Module):
    """Per-row SwiGLU experts (rows past ``sum(counts)`` ignored, like Pallas GMMs).

    Counts weight unshards so tests can check that chunking unshards once.
    """

    def __init__(self, w1_EDF: torch.Tensor, w3_EDF: torch.Tensor, w2_EFD: torch.Tensor):
        super().__init__()
        self.w1_EDF = torch.nn.Parameter(w1_EDF)
        self.w3_EDF = torch.nn.Parameter(w3_EDF)
        self.w2_EFD = torch.nn.Parameter(w2_EFD)
        self.unshard_calls = 0

    def unshard_weights(self):
        self.unshard_calls += 1
        return self.w1_EDF, self.w2_EFD, self.w3_EDF

    def overflow_tail_weights(self, pre_unsharded_weights=None):
        w1, w2, w3 = (
            pre_unsharded_weights
            if pre_unsharded_weights is not None
            else (self.w1_EDF, self.w2_EFD, self.w3_EDF)
        )
        return w1, w3, w2

    def forward(
        self,
        x_RD,
        num_tokens_per_expert_E,
        row_scale_R=None,
        *,
        pre_unsharded_weights=None,
    ):
        w1_EDF, w2_EFD, w3_EDF = (
            pre_unsharded_weights
            if pre_unsharded_weights is not None
            else self.unshard_weights()
        )
        valid_rows = int(num_tokens_per_expert_E.sum().item())
        if valid_rows == 0:
            # Stay in the autograd graph (zero gradients, not none), as the
            # Pallas GMMs do, so every rank runs the same backward collectives.
            zero = (w1_EDF.sum() + w3_EDF.sum() + w2_EFD.sum()) * 0.0
            if row_scale_R is not None:
                zero = zero + row_scale_R.sum() * 0.0
            return x_RD * 0.0 + zero
        counts = num_tokens_per_expert_E.to(torch.long)
        expert_R = torch.repeat_interleave(
            torch.arange(len(counts), device=x_RD.device), counts
        )
        x_valid = x_RD[:valid_rows]
        gate = F.silu(torch.einsum("rd,rdf->rf", x_valid, w1_EDF[expert_R]))
        up = torch.einsum("rd,rdf->rf", x_valid, w3_EDF[expert_R])
        hidden = gate * up
        if row_scale_R is not None:
            hidden = (hidden.float() * row_scale_R[:valid_rows].reshape(-1, 1)).to(
                hidden.dtype
            )
        out_valid = torch.einsum("rf,rfd->rd", hidden, w2_EFD[expert_R])
        if valid_rows < x_RD.shape[0]:
            return F.pad(out_valid, (0, 0, 0, x_RD.shape[0] - valid_rows))
        return out_valid


def _run_chunked_ep_parity(
    device,
    rank,
    world_size,
    ep_transport,
    scale_before_w2,
    num_chunks,
    tokens_per_rank,
):
    num_experts, top_k, dim, hidden = 8, 2, 8, 12
    total_tokens = tokens_per_rank * world_size
    local_e = num_experts // world_size
    torch.manual_seed(321)
    w1_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
    w3_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
    w2_full = 0.2 * torch.randn(num_experts, hidden, dim, device=device)
    global_x = torch.randn(total_tokens, dim, device=device)
    global_scores = 0.1 + torch.rand(total_tokens, top_k, device=device)
    global_ids = torch.randint(0, num_experts, (total_tokens, top_k), device=device)
    # Skew the first tokens onto expert 0 and leave expert 5 empty.
    global_ids[:3] = 0
    global_ids[global_ids == 5] = 6

    s = rank * tokens_per_rank
    e = s + tokens_per_rank
    local_x = global_x[s:e].clone().requires_grad_()
    local_scores = global_scores[s:e].clone().requires_grad_()
    local_ids = global_ids[s:e]
    local_routing_map = F.one_hot(local_ids, num_experts).sum(dim=-2)

    routed = TpuRoutedExperts.Config(
        inner_experts=GroupedExperts.Config(
            dim=dim, hidden_dim=hidden, num_experts=local_e
        ),
        token_dispatcher=ReferenceRoETokenDispatcher.Config(
            num_experts=num_experts, top_k=top_k, ep_transport=ep_transport
        ),
        scale_before_down_proj=scale_before_w2,
        num_token_chunks=num_chunks,
        max_inflight_chunks=2,
    ).build()
    experts = _CountingRaggedSwiGLUExperts(
        w1_full[rank * local_e : (rank + 1) * local_e].clone(),
        w3_full[rank * local_e : (rank + 1) * local_e].clone(),
        w2_full[rank * local_e : (rank + 1) * local_e].clone(),
    )
    routed.inner_experts = experts
    ep_mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("ep",))
    routed.token_dispatcher.ep_mesh = ep_mesh
    routed.register_buffer(
        "_ep_local_rank",
        torch.tensor([rank], dtype=torch.long, device=device),
        persistent=False,
    )
    routed.token_dispatcher.bind_ep_rank_holder(routed)

    out = routed(local_x, local_scores, local_ids, local_routing_map)
    # Chunking unshards the expert weights once per layer, not once per chunk.
    assert experts.unshard_calls == 1

    torch.manual_seed(500 + rank)
    local_grad = torch.randn_like(out)
    out.backward(local_grad)

    ref_routed = TpuRoutedExperts.Config(
        inner_experts=GroupedExperts.Config(
            dim=dim, hidden_dim=hidden, num_experts=num_experts
        ),
        token_dispatcher=TpuAllToAllTokenDispatcher.Config(
            num_experts=num_experts, top_k=top_k
        ),
        scale_before_down_proj=scale_before_w2,
    ).build()
    ref_experts = _CountingRaggedSwiGLUExperts(
        w1_full.clone(), w3_full.clone(), w2_full.clone()
    )
    ref_routed.inner_experts = ref_experts
    ref_x = global_x.clone().requires_grad_()
    ref_scores = global_scores.clone().requires_grad_()
    ref_routing_map = F.one_hot(global_ids, num_experts).sum(dim=-2)
    ref_out = ref_routed(ref_x, ref_scores, global_ids, ref_routing_map)
    global_grad = torch.zeros_like(ref_out)
    global_grad[s:e] = local_grad
    dist.all_reduce(global_grad)
    ref_out.backward(global_grad)

    tol = dict(rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out, ref_out[s:e], **tol)
    torch.testing.assert_close(local_x.grad, ref_x.grad[s:e], **tol)
    torch.testing.assert_close(local_scores.grad, ref_scores.grad[s:e], **tol)
    es, ee = rank * local_e, (rank + 1) * local_e
    for name in ("w1_EDF", "w3_EDF", "w2_EFD"):
        torch.testing.assert_close(
            getattr(experts, name).grad,
            getattr(ref_experts, name).grad[es:ee],
            **tol,
        )


class ChunkedEpParityTest(parameterized.TestCase):
    """Multi-process parity of chunked EP against an EP=1 reference."""

    @parameterized.parameters(
        (2, "ring_of_experts", False, 3, 12),
        (2, "ring_of_experts", True, 4, 12),
        (2, "ragged_all_to_all", False, 3, 12),
        (4, "ragged_all_to_all", True, 4, 8),
        (4, "auto", False, 4, 8),
        # 10 tokens are not divisible by 4 chunks: snaps to 2 chunks.
        (2, "ring_of_experts", False, 4, 10),
    )
    def test_chunked_ep_matches_ep1(
        self, ep_size, ep_transport, scale_before_w2, num_chunks, tokens_per_rank
    ):
        distributed.run_distributed(
            ep_size,
            device_type.AcceleratorDeviceType.CPU,
            _run_chunked_ep_parity,
            ep_transport,
            scale_before_w2,
            num_chunks,
            tokens_per_rank,
        )


class _LinearExperts(torch.nn.Module):
    """One shared linear 'expert' that records the weight dtype each chunk sees."""

    def __init__(self, dim: int, dtype: torch.dtype):
        super().__init__()
        self.w = torch.nn.Parameter((0.1 * torch.randn(dim, dim)).to(dtype))
        self.unshard_calls = 0
        self.weight_dtypes: list[torch.dtype] = []

    def unshard_weights(self):
        self.unshard_calls += 1
        return self.w, self.w, self.w

    def forward(
        self,
        x_RD,
        num_tokens_per_expert_E,
        row_scale_R=None,
        *,
        pre_unsharded_weights=None,
    ):
        weights = (
            pre_unsharded_weights
            if pre_unsharded_weights is not None
            else self.unshard_weights()
        )
        self.weight_dtypes.append(weights[0].dtype)
        return (x_RD.bfloat16() @ weights[0].bfloat16()).to(x_RD.dtype)


def _stub_chunked_routed(dim: int, num_chunks: int, accumulate_fp32: bool):
    """A chunked ``TpuRoutedExperts`` with identity dispatch/combine on one process."""
    routed = TpuRoutedExperts.Config(
        inner_experts=GroupedExperts.Config(dim=dim, hidden_dim=dim, num_experts=2),
        token_dispatcher=ReferenceRoETokenDispatcher.Config(
            num_experts=2, top_k=1, ep_transport="ring_of_experts"
        ),
        num_token_chunks=num_chunks,
        accumulate_chunk_weight_grads_fp32=accumulate_fp32,
    ).build()
    routed.inner_experts = _LinearExperts(dim, torch.bfloat16)
    dispatcher = routed.token_dispatcher
    ep_mesh = mock.Mock()
    ep_mesh.size.return_value = 2
    dispatcher.ep_mesh = ep_mesh
    chunk_rows: list[int] = []

    def fake_dispatch(x_c, scores_c, ids_c, counts_c):
        chunk_rows.append(x_c.shape[0])
        return x_c, counts_c, None

    def fake_combine(routed_output_c, metadata_c, x_c):
        return routed_output_c

    dispatcher.dispatch = fake_dispatch
    dispatcher.combine = fake_combine
    return routed, chunk_rows


def _stub_inputs(tokens: int):
    ids = torch.zeros(tokens, 1, dtype=torch.long)
    return (
        torch.ones(tokens, 1),
        ids,
        F.one_hot(ids, 2).sum(dim=-2),
    )


class ChunkedRoutedExpertsTest(parameterized.TestCase):
    """Single-process checks of chunked TpuRoutedExperts."""

    @parameterized.parameters(True, False)
    def test_chunked_forward_unshards_once_and_keeps_bf16_weights(
        self, accumulate_fp32
    ):
        torch.manual_seed(0)
        dim, tokens = 8, 12
        routed, chunk_rows = _stub_chunked_routed(dim, 4, accumulate_fp32)
        x = torch.randn(tokens, dim)
        out = routed(x, *_stub_inputs(tokens))
        experts = routed.inner_experts
        assert experts.unshard_calls == 1
        assert chunk_rows == [3, 3, 3, 3]
        # FP32 dW accumulation no longer widens the weights the chunks read.
        assert experts.weight_dtypes == [torch.bfloat16] * 4
        torch.testing.assert_close(
            out, (x.bfloat16() @ experts.w.bfloat16()).float(), rtol=1e-2, atol=1e-2
        )
        out.sum().backward()
        assert experts.w.grad is not None
        assert experts.w.grad.dtype == torch.bfloat16

    def test_chunked_backward_saves_one_weight_storage(self):
        torch.manual_seed(0)
        dim, tokens, num_chunks = 8, 12, 4
        routed, _ = _stub_chunked_routed(dim, num_chunks, True)
        weight = routed.inner_experts.w
        saved_weight_storages = []

        def pack(saved):
            if saved.shape == weight.shape:
                saved_weight_storages.append(saved.untyped_storage().data_ptr())
            return saved

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved):
            # x needs a gradient too, or the matmuls don't save the weight.
            x = torch.randn(tokens, dim, requires_grad=True)
            routed(x, *_stub_inputs(tokens))
        # Each chunk's matmul saves the weight, all the same BF16 storage.
        assert len(saved_weight_storages) == num_chunks
        assert set(saved_weight_storages) == {weight.untyped_storage().data_ptr()}

    def test_fp32_chunk_weight_grads_match_widened_weight_reference(self):
        torch.manual_seed(0)
        dim, tokens, num_chunks = 8, 16, 4
        x = torch.randn(tokens, dim)
        grad_out = torch.randn(tokens, dim)
        routed, _ = _stub_chunked_routed(dim, num_chunks, True)
        # The FP32 widening this replaces: the chunks read an FP32 copy of the
        # weight, so autograd sums the BF16 casts' FP32 gradients across chunks.
        reference, _ = _stub_chunked_routed(dim, num_chunks, False)
        ref_experts = reference.inner_experts
        with torch.no_grad():
            ref_experts.w.copy_(routed.inner_experts.w)
        ref_experts.unshard_weights = lambda: tuple(
            w.float() for w in (ref_experts.w,) * 3
        )

        for module in (routed, reference):
            module(x, *_stub_inputs(tokens)).backward(grad_out)
        assert ref_experts.weight_dtypes == [torch.float32] * num_chunks
        # Both sum the same per-chunk FP32 gradients in the same order.
        torch.testing.assert_close(
            routed.inner_experts.w.grad, ref_experts.w.grad, rtol=0, atol=0
        )

    @parameterized.parameters(
        (True, torch.float32), (False, torch.bfloat16)
    )
    def test_chunk_weight_grads_accumulate_in_fp32(
        self, accumulate_fp32, add_dtype
    ):
        dim, tokens, num_chunks = 8, 16, 4
        routed, _ = _stub_chunked_routed(dim, num_chunks, accumulate_fp32)
        stub_inputs = _stub_inputs(tokens)

        def step(x, w):
            out = torch.func.functional_call(
                routed, {"inner_experts.w": w}, (x, *stub_inputs)
            )
            (dw,) = torch.autograd.grad(out.float().sum(), (w,))
            return dw

        with torch.fx.traceback.preserve_node_meta():
            gm = make_fx(step)(
                torch.randn(tokens, dim),
                routed.inner_experts.w.detach().clone().requires_grad_(True),
            )
        add_ops = (torch.ops.aten.add.Tensor, torch.ops.aten.add_.Tensor)
        weight_grad_adds = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function"
            and n.target in add_ops
            and isinstance(n.meta.get("val"), torch.Tensor)
            and tuple(n.meta["val"].shape) == (dim, dim)
        ]
        # Autograd sums the C per-chunk weight gradients with C - 1 adds.
        assert len(weight_grad_adds) == num_chunks - 1
        assert {n.meta["val"].dtype for n in weight_grad_adds} == {add_dtype}
        chunk_ids = {
            n.meta["custom"]["ep_chunk_idx"]
            for n in gm.graph.nodes
            if "ep_chunk_idx" in n.meta.get("custom", {})
        }
        assert chunk_ids == set(range(num_chunks))

    def test_unshard_weights_matches_forward_layout_and_module_fqn(self):
        from torchtitan.experiments.graph_trainer.common_utils import (
            annotate_module_fqns,
        )
        from torchtitan.experiments.tpu.components.grouped_experts import (
            TpuGroupedExperts,
        )
        from torchtitan.experiments.tpu.graph_trainer.qwen3_5 import (
            annotate_expert_unshard_fqns,
        )

        class _Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.experts = TpuGroupedExperts.Config(
                    dim=128, hidden_dim=128, num_experts=2, use_pallas_grouped_mm=True
                ).build()

        model = torch.nn.Module()
        model.block = _Block()
        experts = model.block.experts
        with torch.no_grad():  # build() leaves the parameters uninitialized
            for param in experts.parameters():
                param.copy_(torch.randn_like(param))
        w1, w2, w3 = experts.unshard_weights()
        # The Pallas grouped matmuls take [E, K, N] weights.
        assert torch.equal(w1, experts.w1_EFD.transpose(-2, -1))
        assert torch.equal(w3, experts.w3_EFD.transpose(-2, -1))
        assert w2.shape == (2, 128, 128)

        annotate_module_fqns(model)
        annotate_expert_unshard_fqns(model)

        def step(x):
            u1, u2, u3 = experts.unshard_weights()
            return x + u1.sum() + u2.sum() + u3.sum()

        with torch.fx.traceback.preserve_node_meta():
            gm = make_fx(step)(torch.zeros(()))
        transposes = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.transpose.int
        ]
        assert transposes
        assert {n.meta.get("custom", {}).get("module_fqn") for n in transposes} == {
            "block.experts"
        }

    def test_chunked_ep_rejects_fsdp2_experts(self):
        routed, _ = _stub_chunked_routed(8, 4, True)
        experts = routed.inner_experts
        # fully_shard swaps the module class the same way.
        experts.__class__ = type(
            f"FSDP{type(experts).__name__}", (FSDPModule, type(experts)), {}
        )
        with self.assertRaisesRegex(NotImplementedError, "SimpleFSDP"):
            routed(torch.randn(8, 8), *_stub_inputs(8))


def _tag(
    node, val, *, fqn=None, chunk=None, bwd=False, chunk_weight=False, ep_stage=None
):
    node.meta["val"] = val
    custom = {}
    if fqn is not None:
        custom["module_fqn"] = fqn
    if ep_stage is not None:
        custom["EP"] = ep_stage
    if chunk is not None:
        custom["ep_chunk_idx"] = chunk
        custom["ep_max_inflight_chunks"] = 2
    if chunk_weight:
        custom["ep_chunk_weight"] = True
    if custom:
        node.meta["custom"] = custom
    if bwd:
        node.meta["autograd_backward"] = True
    return node


def _chunked_moe_graph(
    num_layers=2, num_chunks=4, rows=2, dim=4, shared_backward_weight=False
):
    """A joint graph shaped like chunked MoE layers with FP32 dW accumulation.

    With ``shared_backward_weight``, each chunk's slice is its dispatch, and
    each layer's backward starts with one weight view that every chunk uses
    but that carries chunk 0's annotation, as in the scan backward body.
    """
    stage = "dispatch" if shared_backward_weight else None
    aten = torch.ops.aten
    graph = torch.fx.Graph()

    def bf16(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16)

    def f32(*shape):
        return torch.empty(*shape, dtype=torch.float32)

    tokens = num_chunks * rows
    x = _tag(graph.placeholder("x"), bf16(tokens, dim))
    tangent = _tag(graph.placeholder("tangent"), bf16(tokens, dim))
    weights = [
        _tag(graph.placeholder(f"w{i}"), bf16(dim, dim)) for i in range(num_layers)
    ]

    h = x
    for layer in range(num_layers):
        fqn = f"layers.{layer}.moe.routed_experts"
        h = _tag(graph.call_function(aten.relu.default, (h,)), bf16(tokens, dim), fqn=fqn)
        # Stands in for the unshard (all-gather) output every chunk reads.
        w_unsharded = _tag(
            graph.call_function(aten.clone.default, (weights[layer],)),
            bf16(dim, dim),
            fqn=fqn,
        )
        ys = []
        for c in range(num_chunks):
            x_c = _tag(
                graph.call_function(aten.slice.Tensor, (h, 0, c * rows, (c + 1) * rows)),
                bf16(rows, dim),
                fqn=fqn,
                chunk=c,
                ep_stage=stage,
            )
            w_c = _tag(
                graph.call_function(aten.alias.default, (w_unsharded,)),
                bf16(dim, dim),
                fqn=fqn,
                chunk=c,
                chunk_weight=True,
            )
            ys.append(
                _tag(
                    graph.call_function(aten.mm.default, (x_c, w_c)),
                    bf16(rows, dim),
                    fqn=fqn,
                    chunk=c,
                )
            )
        h = _tag(graph.call_function(aten.cat.default, (ys, 0)), bf16(tokens, dim), fqn=fqn)

    grads = []
    g = tangent
    for layer in reversed(range(num_layers)):
        fqn = f"layers.{layer}.moe.routed_experts"
        g = _tag(
            graph.call_function(aten.relu.default, (g,)),
            bf16(tokens, dim),
            fqn=fqn,
            bwd=True,
        )
        acc = None
        if shared_backward_weight:
            w_shared = _tag(
                graph.call_function(aten.alias.default, (weights[layer],)),
                bf16(dim, dim),
                fqn=fqn,
                chunk=0,
                bwd=True,
            )
        for c in reversed(range(num_chunks)):
            g_c = _tag(
                graph.call_function(aten.slice.Tensor, (g, 0, c * rows, (c + 1) * rows)),
                bf16(rows, dim),
                fqn=fqn,
                chunk=c,
                bwd=True,
                ep_stage=stage,
            )
            g_c_t = _tag(
                graph.call_function(aten.t.default, (g_c,)),
                bf16(dim, rows),
                fqn=fqn,
                chunk=c,
                bwd=True,
            )
            dw_c = _tag(
                graph.call_function(aten.mm.default, (g_c_t, g_c)),
                bf16(dim, dim),
                fqn=fqn,
                chunk=c,
                bwd=True,
            )
            if shared_backward_weight:
                dw_c = _tag(
                    graph.call_function(aten.add.Tensor, (dw_c, w_shared)),
                    bf16(dim, dim),
                    fqn=fqn,
                    chunk=c,
                    bwd=True,
                )
            dw_c_fp32 = _tag(
                graph.call_function(
                    aten._to_copy.default, (dw_c,), {"dtype": torch.float32}
                ),
                f32(dim, dim),
                fqn=fqn,
                chunk=c,
                bwd=True,
                # `_ChunkWeight`'s backward inherits its forward annotation.
                chunk_weight=True,
            )
            # Autograd's cross-chunk accumulation carries no module_fqn.
            acc = (
                dw_c_fp32
                if acc is None
                else _tag(
                    graph.call_function(aten.add.Tensor, (acc, dw_c_fp32)),
                    f32(dim, dim),
                )
            )
        grads.append(
            _tag(
                graph.call_function(
                    aten._to_copy.default, (acc,), {"dtype": torch.bfloat16}
                ),
                bf16(dim, dim),
                fqn=fqn,
                bwd=True,
            )
        )
    graph.output((h, *grads))
    return torch.fx.GraphModule(torch.nn.Module(), graph)


class EpChunkBarrierPassTest(parameterized.TestCase):
    """Tests for the EP chunk optimization-barrier pass."""

    def test_ep_chunk_barrier_pass_bounds_inflight_chunks(self):
        num_layers, num_chunks, rows, dim = 2, 4, 2, 4
        torch.manual_seed(1)
        inputs = (
            torch.randn(num_chunks * rows, dim).bfloat16(),
            torch.randn(num_chunks * rows, dim).bfloat16(),
            *(torch.randn(dim, dim).bfloat16() for _ in range(num_layers)),
        )
        expected = _chunked_moe_graph(num_layers, num_chunks, rows, dim)(*inputs)

        gm = apply_ep_chunk_barrier_pass(
            _chunked_moe_graph(num_layers, num_chunks, rows, dim)
        )
        barriers = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target is _optimization_barrier
        ]
        fwd = [b for b in barriers if not b.meta.get("autograd_backward")]
        bwd = [b for b in barriers if b.meta.get("autograd_backward")]
        # layers * (C - W) barriers per phase, with W = 2.
        assert len(fwd) == num_layers * (num_chunks - 2)
        assert len(bwd) == num_layers * (num_chunks - 2)
        # The shared unsharded weight each chunk reads through its
        # `_ChunkWeight` view stays out of forward barriers.
        for barrier in fwd:
            assert all(arg.meta["val"].dtype == torch.bfloat16 for arg in barrier.args)
            assert not [
                arg
                for arg in barrier.args
                if arg.target is torch.ops.aten.clone.default
            ]
        # Backward barriers hold the running FP32 weight-gradient accumulators.
        fp32_accumulators = [
            arg
            for barrier in bwd
            for arg in barrier.args
            if arg.target is torch.ops.aten.add.Tensor
            and arg.meta["val"].dtype == torch.float32
        ]
        assert len(fp32_accumulators) == num_layers
        # Barriers are identities on CPU: the outputs are unchanged.
        for got, want in zip(gm(*inputs), expected):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    def _scan_of(self, body):
        """A graph whose only op is a `higher_order.scan` over ``body``."""
        root = torch.nn.Module()
        root.body = body
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        scan = graph.call_function(
            torch.ops.higher_order.scan, (graph.get_attr("body"), [x], [x], [])
        )
        graph.output(scan)
        return torch.fx.GraphModule(root, graph)

    def _barriers(self, gm):
        return [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target is _optimization_barrier
        ]

    def test_ep_chunk_barrier_pass_bounds_chunks_in_scan_body(self):
        num_layers, num_chunks = 2, 4
        gm = apply_ep_chunk_barrier_pass(
            self._scan_of(_chunked_moe_graph(num_layers, num_chunks))
        )
        barriers = self._barriers(gm.body)
        bwd = [b for b in barriers if b.meta.get("autograd_backward")]
        # layers * (C - W) barriers per phase, with W = 2.
        assert len(barriers) - len(bwd) == num_layers * (num_chunks - 2)
        assert len(bwd) == num_layers * (num_chunks - 2)
        assert not self._barriers(gm)

    def test_ep_chunk_barrier_pass_ignores_shared_nodes_before_dispatch(self):
        """A shared weight view tagged chunk 0 does not cost chunk 0 its barrier."""
        num_layers, num_chunks = 2, 4
        gm = apply_ep_chunk_barrier_pass(
            _chunked_moe_graph(num_layers, num_chunks, shared_backward_weight=True)
        )
        bwd = [b for b in self._barriers(gm) if b.meta.get("autograd_backward")]
        assert len(bwd) == num_layers * (num_chunks - 2)

    def test_ep_chunk_barrier_pass_leaves_unchunked_scan_body_alone(self):
        """EP 1 runs no chunk loop, so its scan body has no chunk annotations."""
        body = _chunked_moe_graph()
        for node in body.graph.nodes:
            node.meta.get("custom", {}).pop("ep_chunk_idx", None)
        num_nodes = len(body.graph.nodes)
        gm = apply_ep_chunk_barrier_pass(self._scan_of(body))
        assert len(gm.body.graph.nodes) == num_nodes

    def test_ep_chunk_barrier_pass_warns_on_unannotated_backward_chunks(self):
        body = _chunked_moe_graph()
        for node in body.graph.nodes:
            if node.meta.get("autograd_backward"):
                node.meta.get("custom", {}).pop("ep_chunk_idx", None)
        with self.assertLogs(
            "torchtitan.experiments.tpu.graph_trainer.passes.insert_ep_chunk_barriers",
            "WARNING",
        ) as logs:
            apply_ep_chunk_barrier_pass(self._scan_of(body))
        assert "backward chunks are unbounded" in logs.output[0]

    def test_ep_chunk_barrier_pass_does_not_warn_on_forward_only_graph(self):
        body = _chunked_moe_graph()
        # Strip backward nodes to mimic construct_tpu_forward_pass_pipeline.
        for node in list(body.graph.nodes):
            if node.meta.get("autograd_backward"):
                node.meta.pop("autograd_backward", None)
                node.meta.get("custom", {}).pop("ep_chunk_idx", None)
        with self.assertNoLogs(
            "torchtitan.experiments.tpu.graph_trainer.passes.insert_ep_chunk_barriers",
            "WARNING",
        ):
            apply_ep_chunk_barrier_pass(self._scan_of(body))

    def test_ep_chunk_barrier_pass_bounds_combine_first_backward_chunks(self):
        """Backward without dispatch recompute starts at combine_bwd, not dispatch_bwd."""
        num_layers, num_chunks = 2, 4
        gm = _chunked_moe_graph(num_layers, num_chunks, shared_backward_weight=True)
        # Re-tag each backward chunk to match no-AC autograd order:
        # combine_bwd (slice) -> experts_bwd (t, mm, add) -> dispatch_bwd (_to_copy).
        for node in gm.graph.nodes:
            if not node.meta.get("autograd_backward"):
                continue
            custom = node.meta.get("custom")
            if not isinstance(custom, dict) or "ep_chunk_idx" not in custom:
                continue
            if node.target is torch.ops.aten.slice.Tensor:
                custom["EP"] = "combine"
            elif node.target is torch.ops.aten._to_copy.default:
                custom["EP"] = "dispatch"
        gm = apply_ep_chunk_barrier_pass(gm)
        nodes = list(gm.graph.nodes)
        order = {n: i for i, n in enumerate(nodes)}
        bwd_barriers = [
            b for b in self._barriers(gm) if b.meta.get("autograd_backward")
        ]
        assert len(bwd_barriers) == num_layers * (num_chunks - 2)
        # Each barrier must sit before the chunk's combine_bwd (slice), not after it
        # at dispatch_bwd (_to_copy).
        first_combine_per_chunk = {}
        for n in nodes:
            if (
                n.meta.get("autograd_backward")
                and n.target is torch.ops.aten.slice.Tensor
                and isinstance(n.meta.get("custom"), dict)
            ):
                key = (n.meta["custom"].get("module_fqn"), n.meta["custom"].get("ep_chunk_idx"))
                first_combine_per_chunk[key] = order[n]
        for b in bwd_barriers:
            # Barrier feeds a slice (combine_bwd) directly or via getitem.
            users = [
                u
                for g in b.users
                for u in (g.users if g.target is operator.getitem else (g,))
            ]
            assert any(u.target is torch.ops.aten.slice.Tensor for u in users), (
                f"Expected barrier {b} to gate combine_bwd slice, got users {users}"
            )


class _AllGather(torch.autograd.Function):
    """SimpleFSDP-like all-gather on a 1-rank gloo group (funcol ops in the graph)."""

    @staticmethod
    def forward(ctx, shard):
        group_name = dist.group.WORLD.group_name
        ctx.group_name = group_name
        out = torch.ops._c10d_functional.all_gather_into_tensor(shard, 1, group_name)
        return torch.ops._c10d_functional.wait_tensor(out)

    @staticmethod
    def backward(ctx, grad):
        out = torch.ops._c10d_functional.reduce_scatter_tensor(
            grad.contiguous(), "sum", 1, ctx.group_name
        )
        return torch.ops._c10d_functional.wait_tensor(out)


class _GatheredSwiGLUExperts(torch.nn.Module):
    """Dense SwiGLU experts whose unshard all-gathers, with per-chunk BF16 casts."""

    def __init__(self, dim, hidden):
        super().__init__()
        generator = torch.Generator().manual_seed(0)

        def init(*shape):
            return torch.nn.Parameter(
                (0.1 * torch.randn(*shape, generator=generator)).bfloat16()
            )

        self.w1 = init(dim, hidden)
        self.w3 = init(dim, hidden)
        self.w2 = init(hidden, dim)

    def unshard_weights(self):
        from torchtitan.experiments.graph_trainer.simple_fsdp import (
            FSDP_PARAM_FQNS_META,
        )

        # As SimpleFSDP's parametrization does: GraphTrainer finds a parameter's
        # unshard by this provenance on the all-gather and its wait.
        weights = []
        for name in ("w1", "w2", "w3"):
            with torch.fx.traceback.annotate({FSDP_PARAM_FQNS_META: (name,)}):
                weights.append(_AllGather.apply(getattr(self, name)))
        return tuple(weights)

    def forward(
        self, x_RD, num_tokens_per_expert_E, row_scale_R=None, *, pre_unsharded_weights
    ):
        w1, w2, w3 = pre_unsharded_weights
        x_bf16 = x_RD.bfloat16()
        h = F.silu(x_bf16 @ w1.bfloat16()) * (x_bf16 @ w3.bfloat16())
        return (h @ w2.bfloat16()).to(x_RD.dtype)


_GATHERED_DIM, _GATHERED_HIDDEN = 24, 40
_GATHERED_WEIGHT_SHAPES = frozenset(
    {(_GATHERED_DIM, _GATHERED_HIDDEN), (_GATHERED_HIDDEN, _GATHERED_DIM)}
)


def _trace_gathered_chunked_step(num_chunks, tokens=32):
    """Joint graph of chunked EP over all-gathered experts, FP32 dW sums on."""
    from torchtitan.experiments.graph_trainer.common_utils import _MODULE_FQN
    from torchtitan.experiments.graph_trainer.make_fx_tracer import (
        minimal_fx_tracer,
    )

    created_group = not dist.is_initialized()
    if created_group:
        dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        routed = TpuRoutedExperts.Config(
            inner_experts=GroupedExperts.Config(
                dim=_GATHERED_DIM, hidden_dim=_GATHERED_HIDDEN, num_experts=2
            ),
            token_dispatcher=ReferenceRoETokenDispatcher.Config(
                num_experts=2, top_k=1, ep_transport="ring_of_experts"
            ),
            num_token_chunks=num_chunks,
            accumulate_chunk_weight_grads_fp32=True,
        ).build()
        routed.inner_experts = _GatheredSwiGLUExperts(_GATHERED_DIM, _GATHERED_HIDDEN)
        dispatcher = routed.token_dispatcher
        ep_mesh = mock.Mock()
        ep_mesh.size.return_value = 2
        dispatcher.ep_mesh = ep_mesh
        dispatcher.dispatch = lambda x_c, s_c, i_c, c_c: (x_c, c_c, None)
        dispatcher.combine = lambda out_c, meta_c, x_c: out_c

        def step(x, scores, ids, counts):
            with torch.fx.traceback.annotate({_MODULE_FQN: "layers.0.moe.experts"}):
                out = routed(x, scores, ids, counts)
            params = [p for p in routed.parameters() if p.requires_grad]
            return torch.autograd.grad(out.float().sum(), [x, *params])

        return minimal_fx_tracer(step, module=routed)(
            torch.randn(tokens, _GATHERED_DIM, requires_grad=True),
            *_stub_inputs(tokens),
        ).gm
    finally:
        if created_group:
            dist.destroy_process_group()


def _is_gathered_weight(arg):
    val = arg.meta.get("val") if isinstance(arg, torch.fx.Node) else None
    return isinstance(val, torch.Tensor) and tuple(val.shape) in _GATHERED_WEIGHT_SHAPES


class Zero2EpChunkUnshardTest(parameterized.TestCase):
    """The unshard output GraphTrainer ZeRO-2 saves under chunked EP."""

    def test_zero2_saves_bf16_unshard_outputs(self):
        from torchtitan.experiments.graph_trainer.fsdp_patterns import (
            find_fsdp_unshard_save_nodes,
        )

        gm = _trace_gathered_chunked_step(num_chunks=4)
        save_nodes = []
        for placeholder in gm.graph.find_nodes(op="placeholder"):
            save_nodes.extend(find_fsdp_unshard_save_nodes(placeholder))
        assert len(save_nodes) == 3, save_nodes
        # The BF16 all-gather output, not an FP32 copy of it.
        assert all(_is_gathered_weight(n) for n in save_nodes), save_nodes
        assert {n.meta["val"].dtype for n in save_nodes} == {torch.bfloat16}


class Zero3EpChunkBarrierTest(parameterized.TestCase):
    """EP chunk barriers under ZeRO-3 (full recompute) on a 1-rank gloo group."""

    def test_zero3_barriers_keep_unsharded_weights_out(self):
        """ZeRO-3 recomputes the all-gathers in backward; barriers skip them."""
        from torchtitan.experiments.graph_trainer.common_utils import (
            _is_backward_node,
        )
        from torchtitan.experiments.graph_trainer.memory_policy import (
            _make_full_memory_policy,
            tag_sac_policy,
        )
        from torchtitan.experiments.graph_trainer.selective_activation_remat import (
            selective_activation_remat_pass,
        )

        num_chunks = 4
        gm = _trace_gathered_chunked_step(num_chunks)
        # ZeRO-3: full recompute, including the SimpleFSDP all-gathers.
        tag_sac_policy(gm, policy_fn=_make_full_memory_policy())
        selective_activation_remat_pass(gm)
        apply_ep_chunk_barrier_pass(gm)

        barriers = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target is _optimization_barrier
        ]
        fwd = [b for b in barriers if not _is_backward_node(b)]
        bwd = [b for b in barriers if _is_backward_node(b)]
        assert len(fwd) == len(bwd) == num_chunks - 2
        # No barrier operand is an (original or recomputed) BF16 unsharded
        # weight: the weight-shaped operands are the backward FP32 dW partials
        # and their running sums.
        assert not [a for b in fwd for a in b.args if _is_gathered_weight(a)]
        weight_args = [a for b in bwd for a in b.args if _is_gathered_weight(a)]
        assert any(a.target is torch.ops.aten.add.Tensor for a in weight_args)
        bad_args = [
            (a.name, a.target, a.meta["val"].dtype)
            for a in weight_args
            if a.meta["val"].dtype != torch.float32
        ]
        assert not bad_args, bad_args

    def test_scan_body_chunk_barriers(self):
        """Chunk barriers are inserted inside higher_order.scan body subgraphs."""
        from torchtitan.experiments.graph_trainer.common_utils import (
            _is_backward_node,
        )

        num_chunks = 4
        body_gm = _trace_gathered_chunked_step(num_chunks)
        # Wrap the chunked step inside a top-level graph that invokes it via
        # `torch.ops.higher_order.scan`, mirroring scanned MoE layers.
        outer_graph = torch.fx.Graph()
        x = outer_graph.placeholder("x")
        xs = outer_graph.placeholder("xs")
        body_attr = outer_graph.get_attr("scan_body")
        scan_out = outer_graph.call_function(
            torch.ops.higher_order.scan, args=(body_attr, [x], [xs], ())
        )
        outer_graph.output(scan_out)
        outer_mod = torch.nn.Module()
        outer_mod.scan_body = body_gm
        outer_gm = torch.fx.GraphModule(outer_mod, outer_graph)

        apply_ep_chunk_barrier_pass(outer_gm)

        barriers = [
            n
            for n in outer_gm.scan_body.graph.nodes
            if n.op == "call_function" and n.target is _optimization_barrier
        ]
        fwd = [b for b in barriers if not _is_backward_node(b)]
        bwd = [b for b in barriers if _is_backward_node(b)]
        assert len(fwd) == len(bwd) == num_chunks - 2, (len(fwd), len(bwd))

    def test_real_scan_with_remat_and_backward_patch_barriers(self):
        """Real scan_with_remat_policy + scan_backward_patch keeps bwd barriers."""
        from torch._guards import tracing, TracingContext
        from torch._higher_order_ops.scan import ScanAutogradImpl
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.traceback import annotate, preserve_node_meta
        from torchtitan.experiments.graph_trainer.common_utils import (
            _is_backward_node,
        )
        from torchtitan.experiments.graph_trainer.make_fx_tracer import (
            _copy_fwd_metadata_to_bw_nodes,
        )
        from torchtitan.experiments.tpu.components import scan_backward_patch
        from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
            scan_with_remat_policy,
        )

        self.addCleanup(
            setattr,
            ScanAutogradImpl,
            "call_backward",
            ScanAutogradImpl.call_backward,
        )
        self.addCleanup(
            setattr,
            scan_backward_patch,
            "_UPSTREAM_CALL_BACKWARD",
            scan_backward_patch._UPSTREAM_CALL_BACKWARD,
        )
        self.addCleanup(torch._dynamo.reset)
        self.assertTrue(
            scan_backward_patch.apply_scan_reverse_backward_patch()
        )
        num_chunks = 4

        def layer_body(h, w):
            # Split tokens into `num_chunks` annotated chunks, mirroring
            # `TpuRoutedExperts._forward_ep` inside a scanned MoE layer.
            chunks = torch.chunk(h, num_chunks, dim=0)
            outs = []
            for cidx, chunk in enumerate(chunks):
                with annotate({
                    "ep_chunk_idx": cidx,
                    "ep_max_inflight_chunks": 2,
                }):
                    y = torch.relu(chunk @ w) @ w.T
                outs.append(y)
            out = h + torch.cat(outs, dim=0)
            return out, out.new_zeros(())

        def step(h, ws):
            h_out, _ = scan_with_remat_policy(layer_body, h, ws)
            loss = h_out.square().sum()
            grads = torch.autograd.grad(loss, (h, ws))
            return loss, grads[0], grads[1]

        fake_mode = FakeTensorMode()
        ctx = TracingContext(fake_mode)
        with (
            fake_mode,
            tracing(ctx),
            preserve_node_meta(),
            torch.autograd.set_multithreading_enabled(False),
        ):
            h = torch.randn(16, 8, requires_grad=True)
            ws = torch.randn(2, 8, 8, requires_grad=True)
            gm = make_fx(step, record_stack_traces=False)(h, ws)
        _copy_fwd_metadata_to_bw_nodes(gm)
        apply_ep_chunk_barrier_pass(gm)

        scan_nodes = list(
            gm.graph.find_nodes(
                op="call_function", target=torch.ops.higher_order.scan
            )
        )
        self.assertGreaterEqual(len(scan_nodes), 2, scan_nodes)
        fwd_total = 0
        bwd_total = 0
        for scan_node in scan_nodes:
            body_gm = getattr(gm, str(scan_node.args[0].target))
            barriers = [
                n
                for n in body_gm.graph.nodes
                if n.op == "call_function" and n.target is _optimization_barrier
            ]
            f_cnt = sum(1 for b in barriers if not _is_backward_node(b))
            b_cnt = sum(1 for b in barriers if _is_backward_node(b))
            fwd_total += f_cnt
            bwd_total += b_cnt
        self.assertEqual(fwd_total, num_chunks - 2)
        self.assertEqual(bwd_total, num_chunks - 2)


class DefaultNumTokenChunksTest(parameterized.TestCase):
    """Tests for default_num_token_chunks."""

    def test_default_num_token_chunks(self):
        assert default_num_token_chunks(1) == 1
        assert default_num_token_chunks(2) == 4
        assert default_num_token_chunks(8) == 8
        assert default_num_token_chunks(32) == 16


def _run_chunked_ep_capacity_overflow(device, rank, world_size):
    # 2 ranks, 4 experts (2/rank), top_k=2, 8 tokens/rank split into 2 chunks of 4.
    # Per-chunk balanced = 4 * 2 = 8; ep_capacity_factor = 0.75 -> cap = 6/chunk.
    num_experts, top_k, tokens_per_rank, num_chunks, dim, hidden = 4, 2, 8, 2, 8, 12
    local_e = num_experts // world_size
    torch.manual_seed(404)
    w1_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
    w3_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
    w2_full = 0.2 * torch.randn(num_experts, hidden, dim, device=device)
    global_x = torch.randn(tokens_per_rank * world_size, dim, device=device)
    global_scores = 0.1 + torch.rand(
        tokens_per_rank * world_size, top_k, device=device
    )
    # Chunk 0 on both ranks (tokens 0..3 and 8..11 -> 16 slots): all -> expert 0
    # (rank 0 keeps 6, drops 10). Chunk 1 (tokens 4..7 and 12..15 -> 16 slots):
    # 10 -> expert 1 on rank 0 (keeps 6, drops 4), 6 -> expert 2 on rank 1 (0 drops).
    # Total drops across 2 chunks: rank 0 = 10 + 4 = 14; rank 1 = 0.
    global_ids = torch.zeros(
        (tokens_per_rank * world_size, top_k), dtype=torch.long, device=device
    )
    global_ids[4:8, 0] = 1
    global_ids[4:8, 1] = 2
    global_ids[12:16, 0] = 1
    global_ids[12:14, 1] = 1
    global_ids[14:16, 1] = 2

    s = rank * tokens_per_rank
    e = s + tokens_per_rank
    local_ids = global_ids[s:e]
    local_routing_map = F.one_hot(local_ids, num_experts).sum(dim=-2)
    ep_mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("ep",))
    torch.manual_seed(600 + rank)
    local_grad = torch.randn(tokens_per_rank, dim, device=device)

    results = {}
    for transport in ("ring_of_experts", "ragged_all_to_all"):
        x_in = global_x[s:e].clone().requires_grad_()
        sc_in = global_scores[s:e].clone().requires_grad_()
        routed = TpuRoutedExperts.Config(
            inner_experts=GroupedExperts.Config(
                dim=dim, hidden_dim=hidden, num_experts=local_e
            ),
            token_dispatcher=ReferenceRoETokenDispatcher.Config(
                num_experts=num_experts,
                top_k=top_k,
                ep_transport=transport,
                ep_capacity_factor=0.75,
            ),
            scale_before_down_proj=True,
            num_token_chunks=num_chunks,
            max_inflight_chunks=2,
        ).build()
        experts = _CountingRaggedSwiGLUExperts(
            w1_full[rank * local_e : (rank + 1) * local_e].clone(),
            w3_full[rank * local_e : (rank + 1) * local_e].clone(),
            w2_full[rank * local_e : (rank + 1) * local_e].clone(),
        )
        routed.inner_experts = experts
        routed.token_dispatcher.ep_mesh = ep_mesh
        routed.register_buffer(
            "_ep_local_rank",
            torch.tensor([rank], dtype=torch.long, device=device),
            persistent=False,
        )
        routed.token_dispatcher.bind_ep_rank_holder(routed)
        routed._ep_mesh = ep_mesh  # As TpuRoutedExperts._parallelize does.
        assert configure_ep_drop_stats([routed], enabled=True)

        out = routed(x_in, sc_in, local_ids, local_routing_map)
        assert experts.unshard_calls == 1
        # The drop stats carry the sum over chunks (received on rank 0) and
        # this rank's sent routes, 8 tokens * top_k 2.
        assert collect_ep_drop_stat_tensors([routed])[0].tolist() == [
            [14 if rank == 0 else 0, tokens_per_rank * top_k]
        ]
        assert routed.token_dispatcher.last_dropped_count is not None
        assert int(routed.token_dispatcher.last_dropped_count.item()) == (
            14 if rank == 0 else 0
        )
        out.backward(local_grad)
        results[transport] = (
            out.detach(),
            x_in.grad.detach(),
            sc_in.grad.detach(),
            experts.w1_EDF.grad.detach(),
            experts.w2_EFD.grad.detach(),
        )

    for roe_t, ra2a_t in zip(
        results["ring_of_experts"], results["ragged_all_to_all"], strict=True
    ):
        torch.testing.assert_close(roe_t, ra2a_t, rtol=1e-5, atol=1e-5)


class ChunkedEpCapacityFactorTest(parameterized.TestCase):
    """Multi-process chunked EP with a capacity factor."""

    def test_chunked_ep_with_capacity_factor(self):
        distributed.run_distributed(
            2,
            device_type.AcceleratorDeviceType.CPU,
            _run_chunked_ep_capacity_overflow,
        )


def _run_ep_load_stats(device, rank, world_size):
    # The routing of _run_chunked_ep_capacity_overflow: 2 ranks, 4 experts
    # (2/rank), top_k=2, 8 tokens/rank. Chunk 0 (tokens 0..3 and 8..11) sends
    # all 16 routes to expert 0 on rank 0; chunk 1 sends 10 to expert 1 on
    # rank 0 and 6 to expert 2 on rank 1.
    num_experts, top_k, tokens_per_rank, dim, hidden = 4, 2, 8, 8, 12
    local_e = num_experts // world_size
    torch.manual_seed(404)
    w1_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
    w3_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
    w2_full = 0.2 * torch.randn(num_experts, hidden, dim, device=device)
    global_x = torch.randn(tokens_per_rank * world_size, dim, device=device)
    global_scores = 0.1 + torch.rand(
        tokens_per_rank * world_size, top_k, device=device
    )
    global_ids = torch.zeros(
        (tokens_per_rank * world_size, top_k), dtype=torch.long, device=device
    )
    global_ids[4:8, 0] = 1
    global_ids[4:8, 1] = 2
    global_ids[12:16, 0] = 1
    global_ids[12:14, 1] = 1
    global_ids[14:16, 1] = 2

    s = rank * tokens_per_rank
    e = s + tokens_per_rank
    local_ids = global_ids[s:e]
    local_routing_map = F.one_hot(local_ids, num_experts).sum(dim=-2)
    ep_mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("ep",))
    # [routed, balanced] rows of each rank's most-loaded chunk. Two chunks of 4
    # tokens (balanced 4 * 2 = 8): rank 0's worst chunk gets 16 routes, rank
    # 1's 6. One chunk (balanced 16): rank 0 gets 16 + 10, rank 1 gets 6. The
    # counts are taken before the capacity cap, so a cap doesn't change them.
    expected = {
        1: [26, 16] if rank == 0 else [6, 16],
        2: [16, 8] if rank == 0 else [6, 8],
    }

    cases = [
        (transport, num_chunks, capacity_factor, "drop")
        for transport in ("ring_of_experts", "ragged_all_to_all")
        for num_chunks in (1, 2)
        for capacity_factor in (None, 0.75)
    ] + [
        # Chunked overflow moves routes past cap to the tail (dropped=0);
        # load stats must still report the same pre-cap routed count.
        ("ring_of_experts", num_chunks, 0.75, "chunked")
        for num_chunks in (1, 2)
    ]
    for transport, num_chunks, capacity_factor, overflow_mode in cases:
        case = (transport, num_chunks, capacity_factor, overflow_mode)
        routed = TpuRoutedExperts.Config(
            inner_experts=GroupedExperts.Config(
                dim=dim, hidden_dim=hidden, num_experts=local_e
            ),
            token_dispatcher=ReferenceRoETokenDispatcher.Config(
                num_experts=num_experts,
                top_k=top_k,
                ep_transport=transport,
                ep_capacity_factor=capacity_factor,
                ep_overflow_mode=overflow_mode,
            ),
            scale_before_down_proj=True,
            num_token_chunks=num_chunks,
            max_inflight_chunks=2,
        ).build()
        routed.inner_experts = _CountingRaggedSwiGLUExperts(
            w1_full[rank * local_e : (rank + 1) * local_e].clone(),
            w3_full[rank * local_e : (rank + 1) * local_e].clone(),
            w2_full[rank * local_e : (rank + 1) * local_e].clone(),
        )
        # Off until a trainer turns it on.
        assert routed.collect_ep_load_stats is False
        routed.token_dispatcher.ep_mesh = ep_mesh
        routed.register_buffer(
            "_ep_local_rank",
            torch.tensor([rank], dtype=torch.long, device=device),
            persistent=False,
        )
        routed.token_dispatcher.bind_ep_rank_holder(routed)
        routed._ep_mesh = ep_mesh  # As TpuRoutedExperts.parallelize does.
        assert configure_ep_load_stats([routed], enabled=True), case

        with torch.no_grad():
            routed(
                global_x[s:e], global_scores[s:e], local_ids, local_routing_map
            )
        stats = collect_ep_load_stat_tensors([routed])
        assert stats[0].tolist() == [expected[num_chunks]], (case, stats)
        # Turned off, nothing is collected.
        assert not configure_ep_load_stats([routed], enabled=False)
        assert collect_ep_load_stat_tensors([routed]) == []


def _run_ep_load_stats_stacked(device, rank, world_size):
    """EP=2 on CPU: stacked (segmented, periodic) load stats equal unstacked."""
    from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
        LayerStack,
        LayerStackHolder,
        StackedLayers,
    )

    num_experts, top_k, tokens_per_rank, dim = 4, 2, 8, 8
    local_e = num_experts // world_size
    ep_mesh = init_device_mesh(
        device.type, (world_size,), mesh_dim_names=("ep",)
    )

    class _DenseLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(dim, dim, bias=False)

        def forward(self, x):
            return x + 0.1 * self.proj(x)

    class _MoeLayer(torch.nn.Module):
        def __init__(self, hidden_dim, transport, capacity_factor):
            super().__init__()
            self.gate = torch.nn.Linear(dim, num_experts, bias=False)
            self.routed = TpuRoutedExperts.Config(
                inner_experts=GroupedExperts.Config(
                    dim=dim, hidden_dim=hidden_dim, num_experts=local_e
                ),
                token_dispatcher=ReferenceRoETokenDispatcher.Config(
                    num_experts=num_experts,
                    top_k=top_k,
                    ep_transport=transport,
                    ep_capacity_factor=capacity_factor,
                ),
                scale_before_down_proj=True,
                num_token_chunks=2,
                max_inflight_chunks=2,
            ).build()
            self.routed.inner_experts = _CountingRaggedSwiGLUExperts(
                torch.empty(local_e, dim, hidden_dim, device=device),
                torch.empty(local_e, dim, hidden_dim, device=device),
                torch.empty(local_e, hidden_dim, dim, device=device),
            )
            self.routed.token_dispatcher.ep_mesh = ep_mesh
            self.routed.register_buffer(
                "_ep_local_rank",
                torch.tensor([rank], dtype=torch.long, device=device),
                persistent=False,
            )
            self.routed.token_dispatcher.bind_ep_rank_holder(self.routed)
            self.routed._ep_mesh = ep_mesh

        def forward(self, x):
            logits = self.gate(x)
            probs = torch.softmax(logits, dim=-1)
            scores, ids = torch.topk(probs, top_k, dim=-1)
            routing_map = F.one_hot(ids, num_experts).sum(dim=-2)
            return x + self.routed(x, scores, ids, routing_map)

    class _MiniDecoder(torch.nn.Module):
        def __init__(self, layers_dict):
            super().__init__()
            self.layers = torch.nn.ModuleDict(layers_dict)

        def init_states(self, **_kwargs):
            pass

        def forward(self, x):
            if isinstance(self.layers, StackedLayers):
                return self.layers(x)
            for layer in self.layers.values():
                x = layer(x)
            return x

    def _build_pair(layout, transport, capacity_factor):
        def _make_layers():
            if layout == "segmented":
                # 1 dense + 3 MoE layers (DSv3-like).
                return {
                    "0": _DenseLayer(),
                    "1": _MoeLayer(12, transport, capacity_factor),
                    "2": _MoeLayer(12, transport, capacity_factor),
                    "3": _MoeLayer(12, transport, capacity_factor),
                }
            # Periodic period=2: alternating MoE widths (Qwen3.5-like).
            return {
                "0": _MoeLayer(8, transport, capacity_factor),
                "1": _MoeLayer(12, transport, capacity_factor),
                "2": _MoeLayer(8, transport, capacity_factor),
                "3": _MoeLayer(12, transport, capacity_factor),
            }

        torch.manual_seed(777)
        unstacked = _MiniDecoder(_make_layers()).to(device)
        with torch.no_grad():
            for p in unstacked.parameters():
                p.normal_(std=0.2)
        stacked = _MiniDecoder(_make_layers()).to(device)
        stacked.load_state_dict(unstacked.state_dict())

        seg_lens = (1, 3) if layout == "segmented" else (4,)
        keys = list(stacked.layers.keys())
        stacks, start = [], 0
        for idx, length in enumerate(seg_lens):
            seg = torch.nn.ModuleDict(
                {k: stacked.layers[k] for k in keys[start : start + length]}
            )
            start += length
            holder = LayerStackHolder()
            setattr(stacked, f"layer_stacks_{idx}", holder)
            stack = LayerStack(seg, holder)
            stack.unregister_and_allocate()
            with stack.unrolled():
                # Copy initialized per-layer weights into the stack storage.
                for k, mod in seg.items():
                    mod.load_state_dict(unstacked.layers[k].state_dict())
            stacks.append(stack)
        stacked.layers = StackedLayers(stacked.layers, stacks, use_scan=False)
        return unstacked, stacked

    torch.manual_seed(123 + rank)
    x = torch.randn(tokens_per_rank, dim, device=device)

    for layout in ("segmented", "periodic"):
        for transport in ("ring_of_experts", "ragged_all_to_all"):
            for capacity_factor in (None, 0.75):
                case = (layout, transport, capacity_factor)
                unstacked, stacked = _build_pair(
                    layout, transport, capacity_factor
                )
                assert configure_ep_load_stats([unstacked], enabled=True), case
                assert configure_ep_load_stats([stacked], enabled=True), case
                with torch.no_grad():
                    y_ref = unstacked(x)
                    y_stk = stacked(x)
                torch.testing.assert_close(y_stk, y_ref, rtol=1e-5, atol=1e-5)
                (ref_stats,) = collect_ep_load_stat_tensors([unstacked])
                (stk_stats,) = collect_ep_load_stat_tensors([stacked])
                assert stk_stats.dtype == torch.int32, case
                assert stk_stats.tolist() == ref_stats.tolist(), (
                    case,
                    stk_stats.tolist(),
                    ref_stats.tolist(),
                )
                expected_n_moe = 3 if layout == "segmented" else 4
                assert stk_stats.shape == (expected_n_moe, 2), case
                if layout == "segmented":
                    # Dense segment records nothing.
                    dense_stack = stacked.layers.stacks[0]
                    assert dense_stack._last_ep_load_stats_L2 is None
                # Flag off collects nothing.
                assert not configure_ep_load_stats([stacked], enabled=False)
                with torch.no_grad():
                    y_off = stacked(x)
                torch.testing.assert_close(y_off, y_ref, rtol=1e-5, atol=1e-5)
                assert collect_ep_load_stat_tensors([stacked]) == []


class EpLoadStatsTest(parameterized.TestCase):
    """Multi-process EP load stats (the required capacity factor's input)."""

    def test_ep_load_stats_count_routes_before_the_cap(self):
        distributed.run_distributed(
            2,
            device_type.AcceleratorDeviceType.CPU,
            _run_ep_load_stats,
        )

    def test_ep_load_stats_stacked_segmented_and_periodic(self):
        distributed.run_distributed(
            2,
            device_type.AcceleratorDeviceType.CPU,
            _run_ep_load_stats_stacked,
        )

    def test_layers_without_ep_record_nothing(self):
        routed = TpuRoutedExperts.Config(
            inner_experts=GroupedExperts.Config(dim=8, hidden_dim=12, num_experts=4),
            token_dispatcher=ReferenceRoETokenDispatcher.Config(
                num_experts=4, top_k=2
            ),
        ).build()
        assert not routed.ep_load_stats_supported
        assert not configure_ep_load_stats([routed], enabled=True)
        assert routed.collect_ep_load_stats is False
        assert collect_ep_load_stat_tensors([routed]) == []


if __name__ == "__main__":
    mp.set_start_method("spawn")  # pyrefly: ignore[missing-attribute]
    absltest.main()
