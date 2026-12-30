"""Tests for Ring-of-Experts, ``ep_transport="auto"``, and EP ``scale_before_down_proj``.

Production Ring-of-Experts runs only on the Pallas TensorCore kernels, so the
multi-process CPU (gloo) tests use ``ReferenceRoETokenDispatcher``, which
swaps in the pure-PyTorch reference dispatch and combine and keeps the
production transport selection, capacity, dropped-route, row-scale, and
ragged all-to-all logic.

``RoeTokenLayoutTest`` instead runs the production
``TpuAllToAllTokenDispatcher`` Ring-of-Experts dispatch and combine (EP
all-gather, reduce-scatter, autograd) with the ``ragged_gather_tc`` entry
points replaced by pure-PyTorch fakes (``_fake_roe_kernels``, patched into
``sys.modules``; the dispatcher imports the kernels lazily). The fakes assert
the exact token layout they receive (``[G, D // 128, 128]`` for the 3D view,
``[G, D]`` for 2D) and the test records the tensors the EP collectives move,
so it checks the dispatcher's layout plumbing, the resolved
``roe_3d_tokens`` layout, autograd through the reshapes, and parity with the
EP = 1 dispatcher. It does not test the kernels' own 3D numerics: the fakes
treat both layouts alike, so 3D-vs-2D bit-exactness of the Pallas kernels is
covered on TPU by
``kernels/tests/test_ragged_gather_tc.py::test_3d_token_layout_matches_2d_bit_exactly``.
"""

from dataclasses import dataclass, replace
import sys
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
import torch.nn.functional as F
from torch.fx.experimental.proxy_tensor import make_fx

from torchtitan.experiments.tpu.components.expert_parallel import use_expert_parallel
from torchtitan.experiments.tpu.components.grouped_experts import TpuGroupedExperts
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRaggedDispatchMetadata,
    TpuRoEDispatchMetadata,
    TpuRoutedExperts,
    collect_ep_drop_stat_tensors,
    configure_ep_drop_stats,
    ep_capacity_bounded,
)
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.distributed import distributed
from torchtitan.experiments.tpu.testing.roe_reference import (
    ReferenceRoETokenDispatcher,
    RoEReferenceDispatchMetadata,
)
from torchtitan.models.common.moe import GroupedExperts, RoutedExperts
from torchtitan.models.common.token_dispatcher import (
    AllToAllTokenDispatcher,
    LocalDispatchMetadata,
)


class _RankHolder(torch.nn.Module):
    """Stands in for the TpuRoutedExperts that owns the EP rank buffer."""

    def __init__(self, rank: int, device=None):
        super().__init__()
        self.register_buffer(
            "_ep_local_rank", torch.tensor([rank], dtype=torch.long, device=device)
        )


class _RaggedSwiGLUExperts(torch.nn.Module):
    """Per-row SwiGLU experts that ignore rows past ``sum(counts)`` like Pallas GMMs."""

    def __init__(self, w1_EDF: torch.Tensor, w3_EDF: torch.Tensor, w2_EFD: torch.Tensor):
        super().__init__()
        self.w1_EDF = torch.nn.Parameter(w1_EDF)
        self.w3_EDF = torch.nn.Parameter(w3_EDF)
        self.w2_EFD = torch.nn.Parameter(w2_EFD)

    def forward(self, x_RD, num_tokens_per_expert_E, row_scale_R=None):
        valid_rows = int(num_tokens_per_expert_E.sum().item())
        if valid_rows == 0:
            zero = (
                x_RD * 0.0
                + (self.w1_EDF.sum() + self.w3_EDF.sum() + self.w2_EFD.sum()) * 0.0
            )
            if row_scale_R is not None:
                zero = zero + row_scale_R.unsqueeze(-1) * 0.0
            return zero.to(x_RD.dtype)
        counts = num_tokens_per_expert_E.to(torch.long)
        expert_R = torch.repeat_interleave(
            torch.arange(len(counts), device=x_RD.device), counts
        )
        x_valid = x_RD[:valid_rows]
        gate = F.silu(torch.einsum("rd,rdf->rf", x_valid, self.w1_EDF[expert_R]))
        up = torch.einsum("rd,rdf->rf", x_valid, self.w3_EDF[expert_R])
        hidden = gate * up
        if row_scale_R is not None:
            hidden = (hidden.float() * row_scale_R[:valid_rows].reshape(-1, 1)).to(
                hidden.dtype
            )
        out_valid = torch.einsum("rf,rfd->rd", hidden, self.w2_EFD[expert_R])
        if valid_rows < x_RD.shape[0]:
            return F.pad(out_valid, (0, 0, 0, x_RD.shape[0] - valid_rows))
        return out_valid


def _run_ep_roe_parity(device, rank, world_size, mode, fuse_score_bwd):
    bsz, seq_len, num_experts, top_k, dim = 2, 5, 8, 2, 16
    total_tokens = bsz * seq_len * world_size
    torch.manual_seed(42)
    global_x = torch.randn(total_tokens, dim, requires_grad=True, device=device)
    global_scores = (
        0.1 + torch.rand(total_tokens, top_k, device=device)
    ).requires_grad_()
    if mode == "skewed":
        # Route 100% of global tokens to rank 0's local experts (count == cap on rank 0, 0 elsewhere).
        global_expert_ids = torch.randint(0, 2, (total_tokens, top_k), device=device)
    else:
        global_expert_ids = torch.randint(
            0, num_experts, (total_tokens, top_k), device=device
        )
        if mode == "empty":
            global_expert_ids[global_expert_ids == 1] = 2

    local_start = rank * (bsz * seq_len)
    local_end = local_start + bsz * seq_len
    local_x = global_x[local_start:local_end].detach().clone().requires_grad_()
    local_scores = (
        global_scores[local_start:local_end].detach().clone().requires_grad_()
    )
    local_expert_ids = global_expert_ids[local_start:local_end]

    dispatcher = ReferenceRoETokenDispatcher.Config(
        num_experts=num_experts,
        top_k=top_k,
        ep_transport="ring_of_experts",
        fuse_route_score_backward=fuse_score_bwd,
    ).build()
    dispatcher.ep_mesh = init_device_mesh(
        device.type, (world_size,), mesh_dim_names=("ep",)
    )
    holder = _RankHolder(rank, device)
    dispatcher.bind_ep_rank_holder(holder)

    local_counts = torch.bincount(local_expert_ids.reshape(-1), minlength=num_experts)
    routed_input, num_global_tokens_e, metadata = dispatcher.dispatch(
        local_x, local_scores, local_expert_ids, local_counts
    )
    assert isinstance(metadata, RoEReferenceDispatchMetadata)

    global_counts = torch.bincount(
        global_expert_ids.reshape(-1), minlength=num_experts
    )
    local_e = num_experts // world_size
    expected_counts = global_counts[rank * local_e : (rank + 1) * local_e].to(
        torch.int32
    )
    torch.testing.assert_close(num_global_tokens_e, expected_counts)
    total_valid = int(expected_counts.sum().item())
    assert int(metadata.valid_count.item()) == total_valid

    # Inject NaNs past valid_count to ensure combine masks non-local / tail rows.
    if total_valid < routed_input.shape[0]:
        nan_tail = torch.full(
            (routed_input.shape[0] - total_valid, dim),
            float("nan"),
            dtype=routed_input.dtype,
            device=device,
        )
        routed_for_combine = torch.cat(
            [routed_input[:total_valid] * 2.0, nan_tail], dim=0
        )
    else:
        routed_for_combine = routed_input * 2.0
    combined = dispatcher.combine(routed_for_combine, metadata, local_x)

    torch.manual_seed(100 + rank)
    local_grad_out = torch.randn_like(combined)
    combined.backward(local_grad_out)

    ref_x = global_x.clone().detach().requires_grad_()
    ref_scores = global_scores.clone().detach().requires_grad_()
    ref_dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=num_experts,
        top_k=top_k,
        fuse_route_score_backward=fuse_score_bwd,
    ).build()
    ref_routed, _, ref_metadata = ref_dispatcher.dispatch(
        ref_x, ref_scores, global_expert_ids, global_counts
    )
    ref_combined = ref_dispatcher.combine(ref_routed * 2.0, ref_metadata, ref_x)
    global_grad_out = torch.zeros_like(ref_combined)
    global_grad_out[local_start:local_end] = local_grad_out
    dist.all_reduce(global_grad_out)
    ref_combined.backward(global_grad_out)

    assert torch.isfinite(combined).all()
    assert torch.isfinite(local_x.grad).all()
    assert torch.isfinite(local_scores.grad).all()
    torch.testing.assert_close(combined, ref_combined[local_start:local_end])
    torch.testing.assert_close(local_x.grad, ref_x.grad[local_start:local_end])
    torch.testing.assert_close(
        local_scores.grad, ref_scores.grad[local_start:local_end]
    )


class RoeEpParityTest(parameterized.TestCase):

    @parameterized.parameters(
        (2, "random", False),
        (2, "skewed", True),
        (2, "empty", False),
        (4, "random", True),
        (4, "skewed", False),
    )
    def test_roe_ep_matches_ep1(self, ep_size, mode, fuse_score_bwd):
        distributed.run_distributed(
            ep_size,
            device_type.AcceleratorDeviceType.CPU,
            _run_ep_roe_parity,
            mode,
            fuse_score_bwd,
        )


_RAGGED_GATHER_TC = "torchtitan.experiments.tpu.kernels.ragged_gather_tc"


def _token_shape(g: int, dim: int, tokens_3d: bool) -> tuple[int, ...]:
    """The Pallas kernels' token layout: ``[g, D // 128, 128]`` or ``[g, D]``."""
    return (g, dim // 128, 128) if tokens_3d else (g, dim)


def _fake_roe_kernels(layouts: list) -> types.ModuleType:
    """Pure-PyTorch stand-in for the Ring-of-Experts entry points of ``ragged_gather_tc``.

    Takes and returns the same tensors as the Pallas kernels, including the
    3D ``[G, D // 128, 128]`` token layout, so CPU (gloo) tests can run the
    production ``TpuAllToAllTokenDispatcher`` Ring-of-Experts dispatch and
    combine: its EP all-gather, reduce-scatter, token layouts and autograd.
    The gather asserts its input is exactly ``[G, D // 128, 128]`` (3D) or
    ``[G, D]`` (2D), with ``D`` the per-token element count of its input, so
    it rejects re-tiled views such as ``[G, 128, D // 128]``; which of the two
    layouts is expected is pinned by the callers' ordered ``layouts`` check.
    The kernels' own 3D-vs-2D bit-exactness is covered on TPU by
    ``test_ragged_gather_tc.test_3d_token_layout_matches_2d_bit_exactly``.
    ``layouts`` records the full shape of each gather input and reduce output.
    """
    fake = types.ModuleType(_RAGGED_GATHER_TC)
    fake.SCALE_DSCORE_BLOCK_ROWS = 1

    try:
        from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
            roe_3d_tokens_unpadded,
        )
    except ImportError:
        # Pure-PyTorch fallback when JAX / torch_tpu are unavailable; mirrors
        # `ragged_gather_tc._packed_row_tile` (8 rows for 32-bit, 16 for 16-bit).
        def roe_3d_tokens_unpadded(hidden_dim, itemsize):
            if hidden_dim <= 0 or hidden_dim % 128:
                return False
            return (hidden_dim // 128) % (8 * max(1, 4 // itemsize)) == 0

    def safe_gather_block_size(
        hidden_dim, itemsize, requested_block_size=1024, *, out_2d=False
    ):
        del hidden_dim, itemsize, out_2d
        return requested_block_size

    def safe_reduce_block_size(hidden_dim, itemsize, top_k, requested_block_size=896):
        del hidden_dim, itemsize, top_k
        return requested_block_size

    def roe_gather_out_2d(cap, itemsize, zero_pad_tail):
        del cap, itemsize, zero_pad_tail
        return False

    def roe_compute_routing(
        ids_flat_M,
        ep_rank_1,
        *,
        num_experts,
        ep_size,
        top_k,
        num_out_tokens,
        cap,
        reduce_block_size,
        scores_flat_M=None,
        rank_pad_rows=0,
    ):
        del reduce_block_size
        e = num_experts // ep_size
        rel_M = ids_flat_M.long() - ep_rank_1.long().reshape(()) * e
        local_M = (rel_M >= 0) & (rel_M < e)
        slots = local_M.nonzero(as_tuple=False).flatten()
        slots = slots[torch.argsort(rel_M[slots], stable=True)][:cap]
        count = slots.numel()
        window_slot_order_cap = F.pad(slots, (0, cap - count)).to(torch.int32)
        token_ids_sorted_cap = window_slot_order_cap // top_k
        if rank_pad_rows:
            # As the kernel: token t sits after the earlier ranks' pad rows.
            tokens_per_rank = ids_flat_M.numel() // (top_k * ep_size)
            assert num_out_tokens == ep_size * (tokens_per_rank + rank_pad_rows)
            token_ids_sorted_cap = (
                token_ids_sorted_cap
                + (token_ids_sorted_cap // tokens_per_rank) * rank_pad_rows
            )
        group_sizes_e = torch.bincount(rel_M[local_M], minlength=e).to(torch.int32)
        start_count_2 = torch.tensor(
            [0, count], dtype=torch.int32, device=ids_flat_M.device
        )
        empty = ids_flat_M.new_zeros(0, dtype=torch.int32)
        # The real `tokens` table is the reduce kernel's; the fakes need only
        # the sorted token ids, so `_roe_gather_bwd` reads them from it.
        tables = (
            group_sizes_e,
            token_ids_sorted_cap,
            window_slot_order_cap,
            start_count_2,
            empty,
            token_ids_sorted_cap,
            ids_flat_M.new_zeros(1, dtype=torch.int32),
        )
        if scores_flat_M is None:
            return tables
        return tables + (
            roe_gather_row_scales(
                scores_flat_M.float(), window_slot_order_cap, start_count_2
            ),
        )

    def roe_compute_routing_with_overflow(*args, **kwargs):
        raise AssertionError("uncapped dispatch has no overflow tail")

    def _valid_rows(n, start_count_2):
        return (
            torch.arange(n, device=start_count_2.device) < start_count_2[1]
        ).unsqueeze(-1)

    def roe_sort_gather(
        x_all_GD, token_ids_sorted_cap, start_count_2, *routing, cap, **kwargs
    ):
        del routing, kwargs
        layouts.append(("gather", tuple(x_all_GD.shape)))
        g = x_all_GD.shape[0]
        dim = x_all_GD[0].numel()
        # The real kernel needs exactly one of these two layouts; e.g. a
        # `[G, 128, D // 128]` or `[G, D // 256, 256]` view must not pass.
        assert tuple(x_all_GD.shape) in (
            _token_shape(g, dim, True),
            _token_shape(g, dim, False),
        ), tuple(x_all_GD.shape)
        rows = x_all_GD.reshape(g, -1).index_select(
            0, token_ids_sorted_cap.long()
        )
        valid = _valid_rows(cap, start_count_2)
        return torch.where(valid, rows, torch.zeros_like(rows))

    def _roe_gather_fwd(
        x_all_q, token_ids_sorted_cap, start_count_2, cap, block, zero_pad_tail
    ):
        # The quantized token gather: e4m3 rows in, e4m3 rows out, bit for bit.
        del block, zero_pad_tail
        layouts.append(("gather_q", tuple(x_all_q.shape)))
        assert x_all_q.dtype == torch.float8_e4m3fn, x_all_q.dtype
        g = x_all_q.shape[0]
        rows = x_all_q.reshape(g, -1)[token_ids_sorted_cap.long()]
        valid = _valid_rows(cap, start_count_2)
        return torch.where(valid, rows, torch.zeros_like(rows))

    def _roe_gather_bwd(
        grad_routed_RD, start_count_2, src_rows, tokens, blocks, num_indices,
        num_out_tokens, top_k, reduce_block_size, out_3d,
    ):
        # `tokens` holds the sorted token ids in this fake's routing tables.
        del src_rows, blocks, num_indices, top_k, reduce_block_size
        return _unsort(
            grad_routed_RD, None, tokens, start_count_2, num_out_tokens, out_3d
        )

    def _unsort(routed_RD, weight_R, token_ids_sorted_cap, start_count_2, g, out_3d):
        rows = routed_RD.float()
        if weight_R is not None:
            rows = rows * weight_R.float().unsqueeze(-1)
        valid = _valid_rows(rows.shape[0], start_count_2)
        rows = torch.where(valid, rows, torch.zeros_like(rows))
        out = rows.new_zeros(g, rows.shape[-1]).index_add(
            0, token_ids_sorted_cap.long(), rows
        )
        out = out.to(routed_RD.dtype).reshape(
            _token_shape(g, rows.shape[-1], out_3d)
        )
        layouts.append(("reduce", tuple(out.shape)))
        return out

    def roe_unsort_combine(
        routed_output_RD,
        scores_flat_M,
        token_ids_sorted_cap,
        window_slot_order_cap,
        start_count_2,
        *routing,
        num_out_tokens,
        out_3d=False,
        **kwargs,
    ):
        del routing, kwargs
        weight_R = scores_flat_M.index_select(0, window_slot_order_cap.long())
        return _unsort(
            routed_output_RD,
            weight_R,
            token_ids_sorted_cap,
            start_count_2,
            num_out_tokens,
            out_3d,
        )

    def roe_unsort_reduce(
        routed_output_RD,
        token_ids_sorted_cap,
        start_count_2,
        *routing,
        num_out_tokens,
        out_3d=False,
        **kwargs,
    ):
        del routing, kwargs
        return _unsort(
            routed_output_RD,
            None,
            token_ids_sorted_cap,
            start_count_2,
            num_out_tokens,
            out_3d,
        )

    def roe_gather_row_scales(scores_flat_M, window_slot_order_cap, start_count_2):
        scales = scores_flat_M.index_select(0, window_slot_order_cap.long())
        valid = _valid_rows(scales.shape[0], start_count_2).squeeze(-1)
        return torch.where(valid, scales, torch.zeros_like(scales))

    def roe_row_scales_from_window(
        scores_flat_M, window_scores_cap, window_slot_order_cap, start_count_2
    ):
        # Values from the routing's window scores; gradient as the gather's.
        layouts.append(("row_scales_from_window", ()))
        gathered = roe_gather_row_scales(
            scores_flat_M, window_slot_order_cap, start_count_2
        ).float()
        return window_scores_cap + (gathered - gathered.detach())

    for fn in (
        roe_3d_tokens_unpadded,
        safe_gather_block_size,
        safe_reduce_block_size,
        roe_gather_out_2d,
        roe_compute_routing,
        roe_compute_routing_with_overflow,
        roe_sort_gather,
        roe_unsort_combine,
        roe_unsort_reduce,
        roe_gather_row_scales,
        roe_row_scales_from_window,
        _roe_gather_fwd,
        _roe_gather_bwd,
    ):
        setattr(fake, fn.__name__, fn)
    return fake


class _CpuRoETokenDispatcher(TpuAllToAllTokenDispatcher):
    """The production dispatcher with Ring-of-Experts allowed off TPU (test only)."""

    @dataclass(kw_only=True, slots=True)
    class Config(TpuAllToAllTokenDispatcher.Config):
        pass

    def ring_of_experts_unsupported_reason(self, device_type, hidden_dim=None):
        del device_type, hidden_dim
        return None


def _run_roe_3d_vs_2d_tokens(
    device, rank, world_size, scale_before_down_proj, dim, auto_3d
):
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    num_experts, top_k, tokens_per_rank = 8, 2, 6
    total_tokens = tokens_per_rank * world_size
    g = total_tokens
    torch.manual_seed(11)
    global_x = torch.randn(total_tokens, dim, device=device)
    global_scores = 0.1 + torch.rand(total_tokens, top_k, device=device)
    global_ids = torch.randint(0, num_experts, (total_tokens, top_k), device=device)
    s = rank * tokens_per_rank
    e = s + tokens_per_rank
    local_ids = global_ids[s:e]
    local_counts = torch.bincount(local_ids.reshape(-1), minlength=num_experts)
    torch.manual_seed(300 + rank)
    local_grad = torch.randn(tokens_per_rank, dim, device=device)

    def recording(fn, name, layouts):
        def apply(t, *args):
            layouts.append((name, tuple(t.shape)))
            return fn.apply(t, *args)

        return mock.Mock(apply=apply)

    def run(roe_3d_tokens, roe_sorted_row_scales=False):
        layouts = []
        dispatcher = _CpuRoETokenDispatcher.Config(
            num_experts=num_experts,
            top_k=top_k,
            ep_transport="ring_of_experts",
            roe_3d_tokens=roe_3d_tokens,
            roe_sorted_row_scales=roe_sorted_row_scales,
        ).build()
        if scale_before_down_proj:
            dispatcher.enable_row_scale_dispatch()
        dispatcher.ep_mesh = init_device_mesh(
            device.type, (world_size,), mesh_dim_names=("ep",)
        )
        holder = _RankHolder(rank, device)
        dispatcher.bind_ep_rank_holder(holder)
        x = global_x[s:e].clone().requires_grad_()
        scores = global_scores[s:e].clone().requires_grad_()
        with (
            mock.patch.dict(
                sys.modules, {_RAGGED_GATHER_TC: _fake_roe_kernels(layouts)}
            ),
            mock.patch.object(
                td, "_EpAllGather", recording(td._EpAllGather, "ag", layouts)
            ),
            mock.patch.object(
                td,
                "_EpReduceScatter",
                recording(td._EpReduceScatter, "rs", layouts),
            ),
        ):
            routed, _, metadata = dispatcher.dispatch(
                x, scores, local_ids, local_counts
            )
            assert isinstance(metadata, TpuRoEDispatchMetadata)
            tokens_3d = auto_3d if roe_3d_tokens is None else roe_3d_tokens
            assert metadata.tokens_3d is tokens_3d, metadata.tokens_3d
            # Combine follows the layout dispatch resolved (carried on the
            # metadata), not the dispatcher's current setting.
            dispatcher.roe_3d_tokens = not tokens_3d
            assert tuple(routed.shape[1:]) == (dim,)
            routed = routed * 1.5
            if scale_before_down_proj:
                routed = routed * metadata.row_scale_R.unsqueeze(-1)
                metadata = replace(metadata, row_scale_applied=True)
            out = dispatcher.combine(routed, metadata, x)
            out.backward(local_grad)
        assert tuple(out.shape) == (tokens_per_rank, dim)
        assert tuple(x.grad.shape) == (tokens_per_rank, dim)
        # The EP all-gather moves the rank-local tokens in the kernels' layout
        # (then the scores), the gather kernel reads the all-gathered buffer
        # in it, and combine reduce-scatters the reduce kernel's output in it.
        # With `roe_sorted_row_scales`, the row scales come from the routing.
        sorted_scales = [("row_scales_from_window", ())] * roe_sorted_row_scales
        assert layouts == [
            ("ag", _token_shape(tokens_per_rank, dim, tokens_3d)),
            ("ag", (tokens_per_rank, top_k)),
            ("gather", _token_shape(g, dim, tokens_3d)),
            *sorted_scales,
            ("reduce", _token_shape(g, dim, tokens_3d)),
            ("rs", _token_shape(g, dim, tokens_3d)),
        ], layouts
        return out.detach(), x.grad, scores.grad

    out_3d, dx_3d, dscores_3d = run(True)
    out_2d, dx_2d, dscores_2d = run(False)
    out_auto, dx_auto, dscores_auto = run(None)
    # Pure layout change through the dispatcher's reshapes and collectives
    # (the fakes compute both layouts alike): bit-identical results.
    for got in ((out_2d, dx_2d, dscores_2d), (out_auto, dx_auto, dscores_auto)):
        torch.testing.assert_close(got[0], out_3d, rtol=0, atol=0)
        torch.testing.assert_close(got[1], dx_3d, rtol=0, atol=0)
        torch.testing.assert_close(got[2], dscores_3d, rtol=0, atol=0)
    if scale_before_down_proj:
        # Row scales from the routing sort: same values and gradients.
        got = run(True, roe_sorted_row_scales=True)
        torch.testing.assert_close(got[0], out_3d, rtol=0, atol=0)
        torch.testing.assert_close(got[1], dx_3d, rtol=0, atol=0)
        torch.testing.assert_close(got[2], dscores_3d, rtol=0, atol=0)

    # Both match the single-rank (EP = 1) dispatcher on the global batch.
    ref_x = global_x.clone().requires_grad_()
    ref_scores = global_scores.clone().requires_grad_()
    ref_disp = TpuAllToAllTokenDispatcher.Config(
        num_experts=num_experts, top_k=top_k
    ).build()
    ref_routed, _, ref_meta = ref_disp.dispatch(
        ref_x,
        ref_scores,
        global_ids,
        torch.bincount(global_ids.reshape(-1), minlength=num_experts),
    )
    ref_out = ref_disp.combine(ref_routed * 1.5, ref_meta, ref_x)
    global_grad = torch.zeros_like(ref_out)
    global_grad[s:e] = local_grad
    dist.all_reduce(global_grad)
    ref_out.backward(global_grad)
    torch.testing.assert_close(out_3d, ref_out[s:e].detach())
    torch.testing.assert_close(dx_3d, ref_x.grad[s:e])
    torch.testing.assert_close(dscores_3d, ref_scores.grad[s:e])


def _run_roe_quantized_token_ag(device, rank, world_size, roe_3d_tokens):
    """The production quantized token all-gather keeps the rows float8_e4m3fn.

    Runs the Ring-of-Experts dispatch with ``ep_quantize_token_all_gather``
    (kernels faked as in ``_run_roe_3d_vs_2d_tokens``) and checks that the
    tokens cross the EP all-gather and the row gather as ``float8_e4m3fn``,
    with no BF16 token all-gather, that the experts get the e4m3 rows and
    scales of the globally quantized tokens through the metadata next to a
    storage-free routed carrier, and that the token gradient matches the
    BF16 dispatch's (the backward stays BF16).
    """
    from torchtitan.experiments.tpu.components import token_dispatcher as td
    from torchtitan.experiments.tpu.kernels.fp8_expert_segment_matmul import (
        quantize_tokens_rowwise,
    )

    num_experts, top_k, tokens_per_rank, dim = 8, 2, 6, 256
    total_tokens = tokens_per_rank * world_size
    torch.manual_seed(13)
    global_x = torch.randn(total_tokens, dim, device=device).to(torch.bfloat16)
    global_scores = 0.1 + torch.rand(total_tokens, top_k, device=device)
    global_ids = torch.randint(0, num_experts, (total_tokens, top_k), device=device)
    s = rank * tokens_per_rank
    e = s + tokens_per_rank
    local_ids = global_ids[s:e]
    local_counts = torch.bincount(local_ids.reshape(-1), minlength=num_experts)
    torch.manual_seed(500 + rank)
    local_grad = torch.randn(tokens_per_rank, dim, device=device).to(torch.bfloat16)

    def run(quantize):
        layouts, gathered = [], []
        dispatcher = _CpuRoETokenDispatcher.Config(
            num_experts=num_experts,
            top_k=top_k,
            ep_transport="ring_of_experts",
            roe_3d_tokens=roe_3d_tokens,
            ep_quantize_token_all_gather=quantize,
        ).build()
        dispatcher.ep_mesh = init_device_mesh(
            device.type, (world_size,), mesh_dim_names=("ep",)
        )
        holder = _RankHolder(rank, device)
        dispatcher.bind_ep_rank_holder(holder)
        x = global_x[s:e].clone().requires_grad_()
        scores = global_scores[s:e].clone().requires_grad_()
        ep_all_gather = td._ep_all_gather_impl

        def recording_all_gather(t, *args):
            gathered.append((t.dtype, tuple(t.shape)))
            return ep_all_gather(t, *args)

        with (
            mock.patch.dict(
                sys.modules, {_RAGGED_GATHER_TC: _fake_roe_kernels(layouts)}
            ),
            mock.patch.object(td, "_ep_all_gather_impl", recording_all_gather),
        ):
            routed, _, metadata = dispatcher.dispatch(
                x, scores, local_ids, local_counts
            )
            # Only the dispatch's all-gathers: combine's backward all-gathers
            # the BF16 output gradient.
            dispatch_gathers = list(gathered)
            out = dispatcher.combine(routed * 1.5, metadata, x)
            out.backward(local_grad)
        return routed, metadata, layouts, dispatch_gathers, x.grad

    routed, metadata, layouts, gathered, dx = run(True)
    q_shape = _token_shape(tokens_per_rank, dim, roe_3d_tokens)
    # The tokens are all-gathered once, as e4m3 (plus their FP32 scales);
    # no BF16 (or int8) token all-gather.
    assert (torch.float8_e4m3fn, q_shape) in gathered, gathered
    assert (torch.float32, (tokens_per_rank,)) in gathered, gathered
    assert not any(
        dtype in (torch.bfloat16, torch.int8) for dtype, _ in gathered
    ), gathered
    assert ("gather_q", _token_shape(total_tokens, dim, roe_3d_tokens)) in layouts
    # The experts' rows: float8_e4m3fn, bit-equal to the globally quantized
    # tokens; the routed carrier has their shape and no storage.
    assert isinstance(metadata, TpuRoEDispatchMetadata)
    rows_q, rows_scale = metadata.lhs_q_RD, metadata.lhs_scale_R
    assert rows_q.dtype == torch.float8_e4m3fn, rows_q.dtype
    assert tuple(routed.shape) == tuple(rows_q.shape) == (rows_q.shape[0], dim)
    assert routed.stride() == (0, 0), routed.stride()
    count = int(metadata.valid_count)
    ids = metadata.token_indices_experts_sorted_N[:count].long()
    q_all, scale_all = quantize_tokens_rowwise(global_x)
    assert torch.equal(
        rows_q[:count].view(torch.uint8), q_all[ids].view(torch.uint8)
    )
    torch.testing.assert_close(
        rows_scale[:count, 0], scale_all[ids], rtol=0, atol=0
    )
    # The token gradient is the BF16 dispatch's: same combine backward, and the
    # carrier routes it through the gather-reduce and EP reduce-scatter.
    _, _, _, _, dx_bf16 = run(False)
    torch.testing.assert_close(dx, dx_bf16)


def _bf16_float_round_trip(t: torch.Tensor) -> torch.Tensor:
    """A BF16 -> FP32 -> BF16 trip with flush-to-zero and NaN canonicalization.

    Stands in for a TPU that handles a gathered BF16 buffer as floats rather
    than moving its bits.
    """
    if t.dtype != torch.bfloat16:
        return t
    exponent = (t.view(torch.int16).to(torch.int32) >> 7) & 0xFF
    out = t.float()
    out = torch.where(exponent == 0, torch.zeros_like(out), out)
    out = torch.where(torch.isnan(out), torch.full_like(out, float("nan")), out)
    return out.bfloat16()


def _run_roe_fused_routing_token_ag(
    device,
    rank,
    world_size,
    roe_3d_tokens,
    scores_dtype,
    scale_before_down_proj,
    float_round_trip=False,
):
    """``roe_fuse_routing_into_token_ag``: one all-gather, bit-identical results.

    Runs the production Ring-of-Experts dispatch and combine (kernels faked as
    in ``_run_roe_3d_vs_2d_tokens``) with and without the fused routing
    all-gather and checks that the fused dispatch all-gathers once (BF16
    tokens plus routing rows, no score or id all-gather), that the tables
    index the token rows around each rank's routing rows, and that the
    output, token gradient and score gradient are bit-identical.
    """
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    num_experts, top_k, tokens_per_rank, dim = 8, 2, 6, 2048
    total_tokens = tokens_per_rank * world_size
    torch.manual_seed(17)
    global_x = torch.randn(total_tokens, dim, device=device).to(torch.bfloat16)
    global_scores = (0.1 + torch.rand(total_tokens, top_k, device=device)).to(
        scores_dtype
    )
    global_ids = torch.randint(0, num_experts, (total_tokens, top_k), device=device)
    s = rank * tokens_per_rank
    e = s + tokens_per_rank
    local_ids = global_ids[s:e]
    local_counts = torch.bincount(local_ids.reshape(-1), minlength=num_experts)
    torch.manual_seed(700 + rank)
    local_grad = torch.randn(tokens_per_rank, dim, device=device).to(torch.bfloat16)
    pad = td.roe_routing_pad_rows(tokens_per_rank, dim, top_k, scores_dtype)
    rows_per_rank = tokens_per_rank + pad

    def run(fuse):
        layouts, gathered, scattered = [], [], []
        dispatcher = _CpuRoETokenDispatcher.Config(
            num_experts=num_experts,
            top_k=top_k,
            ep_transport="ring_of_experts",
            roe_3d_tokens=roe_3d_tokens,
            roe_fuse_routing_into_token_ag=fuse,
        ).build()
        if scale_before_down_proj:
            dispatcher.enable_row_scale_dispatch()
        dispatcher.ep_mesh = init_device_mesh(
            device.type, (world_size,), mesh_dim_names=("ep",)
        )
        holder = _RankHolder(rank, device)
        dispatcher.bind_ep_rank_holder(holder)
        x = global_x[s:e].clone().requires_grad_()
        scores = global_scores[s:e].clone().requires_grad_()
        ep_all_gather = td._ep_all_gather_impl
        ep_reduce_scatter = td._ep_reduce_scatter_sum_impl

        def recording_all_gather(t, *args):
            gathered.append((t.dtype, tuple(t.shape)))
            out = ep_all_gather(t, *args)
            # With `float_round_trip`, every gathered BF16 buffer (the tokens
            # in both runs, plus the routing rows when fused) takes a
            # flushing float trip.
            return _bf16_float_round_trip(out) if float_round_trip else out

        def recording_reduce_scatter(t, *args):
            scattered.append((t.dtype, tuple(t.shape)))
            return ep_reduce_scatter(t, *args)

        with (
            mock.patch.dict(
                sys.modules, {_RAGGED_GATHER_TC: _fake_roe_kernels(layouts)}
            ),
            mock.patch.object(td, "_ep_all_gather_impl", recording_all_gather),
            mock.patch.object(
                td, "_ep_reduce_scatter_sum_impl", recording_reduce_scatter
            ),
        ):
            routed, _, metadata = dispatcher.dispatch(
                x, scores, local_ids, local_counts
            )
            dispatch_gathers = list(gathered)
            routed = routed * 1.5
            if scale_before_down_proj:
                routed = routed * metadata.row_scale_R.unsqueeze(-1).to(
                    routed.dtype
                )
                metadata = replace(metadata, row_scale_applied=True)
            out = dispatcher.combine(routed, metadata, x)
            out.backward(local_grad)
        assert tuple(out.shape) == (tokens_per_rank, dim)
        return out.detach(), x.grad, scores.grad, metadata, dispatch_gathers, scattered

    out, dx, dscores, meta, gathers, scatters = run(True)
    ref_out, ref_dx, ref_dscores, ref_meta, ref_gathers, _ = run(False)
    token_rows = _token_shape(rows_per_rank, dim, roe_3d_tokens)
    # One all-gather: the BF16 tokens and their routing rows.
    assert gathers == [(torch.bfloat16, token_rows)], gathers
    assert ref_gathers == [
        (torch.bfloat16, _token_shape(tokens_per_rank, dim, roe_3d_tokens)),
        (scores_dtype, (tokens_per_rank, top_k)),
        (torch.int32, (tokens_per_rank, top_k)),
    ], ref_gathers
    # Combine reduce-scatters the padded buffer; backward reduce-scatters the
    # token gradient (padded) and the score gradient (in its own dtype).
    g_rows = world_size * rows_per_rank
    padded_rows = _token_shape(g_rows, dim, roe_3d_tokens)
    assert (torch.bfloat16, padded_rows) in scatters, scatters
    assert (scores_dtype, (total_tokens, top_k)) in scatters, scatters
    assert meta.num_global_tokens == g_rows
    assert ref_meta.num_global_tokens == total_tokens
    count = int(meta.valid_count)
    assert count == int(ref_meta.valid_count)
    ref_tok = ref_meta.token_indices_experts_sorted_N[:count]
    torch.testing.assert_close(
        meta.token_indices_experts_sorted_N[:count],
        ref_tok + (ref_tok // tokens_per_rank) * pad,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        meta.scores_flat_M, ref_meta.scores_flat_M, rtol=0, atol=0
    )
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
    torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0)
    torch.testing.assert_close(dscores, ref_dscores, rtol=0, atol=0)


def _run_roe_fused_routing_round_robin_recompute(
    device, rank, world_size, float_round_trip
):
    """Round-robin router, routing recomputed in backward: same values and grads.

    The balanced recipe's ``TpuRoundRobinTokenChoiceTopKRouter`` gives every
    rank the same input-independent ids (``arange % E``, small ids included),
    and it saves neither ``moe.routing`` nor ``moe.roe_routing``, so backward
    recomputes the router, the (fused) all-gather and the routing tables.
    ``torch.utils.checkpoint`` recomputes the router, dispatch and combine
    here the same way. The fused all-gather must give bit-identical outputs
    and token and router-gate gradients, also when the gathered BF16 buffer
    takes a flushing float trip (``float_round_trip``).
    """
    from torchtitan.experiments.tpu.components import token_dispatcher as td
    from torchtitan.experiments.tpu.components.router import (
        TpuRoundRobinTokenChoiceTopKRouter,
    )
    from torchtitan.models.common.activation import Softmax
    from torchtitan.models.common.linear import RouterGateLinear
    import torch.utils.checkpoint

    num_experts, top_k, tokens_per_rank, dim = 8, 2, 6, 2048
    torch.manual_seed(23)
    global_x = torch.randn(tokens_per_rank * world_size, dim, device=device)
    global_x = global_x.to(torch.bfloat16)
    gate_w = 0.05 * torch.randn(num_experts, dim, device=device)
    s = rank * tokens_per_rank
    e = s + tokens_per_rank
    torch.manual_seed(900 + rank)
    local_grad = torch.randn(tokens_per_rank, dim, device=device).to(torch.bfloat16)

    def run(fuse):
        router = TpuRoundRobinTokenChoiceTopKRouter.Config(
            num_experts=num_experts,
            top_k=top_k,
            gate=RouterGateLinear.Config(
                in_features=dim,
                out_features=num_experts,
                bias=False,
                param_init={"weight": torch.nn.init.zeros_},
            ),
            score_func=Softmax.Config(),
        ).build()
        router.eval()  # No load-balancing counters needed here.
        with torch.no_grad():
            router.gate.weight.copy_(gate_w)
        dispatcher = _CpuRoETokenDispatcher.Config(
            num_experts=num_experts,
            top_k=top_k,
            ep_transport="ring_of_experts",
            roe_3d_tokens=True,
            roe_fuse_routing_into_token_ag=fuse,
        ).build()
        dispatcher.enable_row_scale_dispatch()
        dispatcher.ep_mesh = init_device_mesh(
            device.type, (world_size,), mesh_dim_names=("ep",)
        )
        holder = _RankHolder(rank, device)
        dispatcher.bind_ep_rank_holder(holder)
        ep_all_gather = td._ep_all_gather_impl

        def maybe_flushing_all_gather(t, *args):
            out = ep_all_gather(t, *args)
            return _bf16_float_round_trip(out) if float_round_trip else out

        def moe(x):
            scores, ids, _ = router(x.float())
            assert torch.equal(
                ids, torch.arange(ids.numel()).reshape(ids.shape) % num_experts
            )
            counts = torch.bincount(ids.reshape(-1), minlength=num_experts)
            routed, _, metadata = dispatcher.dispatch(x, scores, ids, counts)
            routed = routed * 1.5 * metadata.row_scale_R.unsqueeze(-1).to(
                routed.dtype
            )
            metadata = replace(metadata, row_scale_applied=True)
            return dispatcher.combine(routed, metadata, x)

        x = global_x[s:e].clone().requires_grad_()
        with (
            mock.patch.dict(sys.modules, {_RAGGED_GATHER_TC: _fake_roe_kernels([])}),
            mock.patch.object(td, "_ep_all_gather_impl", maybe_flushing_all_gather),
        ):
            out = torch.utils.checkpoint.checkpoint(moe, x, use_reentrant=False)
            out.backward(local_grad)
        return out.detach(), x.grad, router.gate.weight.grad

    out, dx, dgate = run(True)
    ref_out, ref_dx, ref_dgate = run(False)
    assert dgate is not None and float(dgate.abs().sum()) > 0
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
    torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0)
    torch.testing.assert_close(dgate, ref_dgate, rtol=0, atol=0)


class RoeTokenLayoutTest(parameterized.TestCase):

    def test_roe_3d_tokens_defaults_to_auto(self):
        config = TpuAllToAllTokenDispatcher.Config(num_experts=8, top_k=2)
        assert config.roe_3d_tokens is None
        assert config.build().roe_3d_tokens is None

    @parameterized.parameters(
        # (setting, dtype, hidden_dim, expected 3D)
        (None, torch.bfloat16, 4096, True),  # 32 rows: 2 BF16 tiles.
        (None, torch.bfloat16, 2048, True),  # 16 rows: 1 BF16 tile.
        (None, torch.bfloat16, 3072, False),  # 24 rows: pads to 32.
        (None, torch.bfloat16, 1024, False),  # 8 rows: pads to 16.
        (None, torch.bfloat16, 128, False),
        (None, torch.float32, 1024, True),  # 8 rows: 1 FP32 tile.
        (None, torch.float32, 3072, True),  # 24 rows: 3 FP32 tiles.
        (None, torch.float32, 256, False),  # 2 rows: pads to 8.
        (None, torch.float32, 1152, False),  # 9 rows: pads to 16.
        (True, torch.bfloat16, 3072, True),
        (True, torch.float32, 256, True),
        (False, torch.bfloat16, 4096, False),
        (False, torch.float32, 1024, False),
    )
    def test_auto_layout_resolution(self, setting, dtype, hidden_dim, expected):
        try:
            from torchtitan.experiments.tpu.kernels import ragged_gather_tc as rgt
        except ImportError as exc:  # pragma: no cover
            self.skipTest(f"needs JAX: {exc}")
        itemsize = torch.empty((), dtype=dtype).element_size()
        dispatcher = TpuAllToAllTokenDispatcher.Config(
            num_experts=8, top_k=2, roe_3d_tokens=setting
        ).build()
        assert dispatcher._resolve_roe_3d_tokens(hidden_dim, itemsize) is expected
        if setting is None:
            assert rgt.roe_3d_tokens_unpadded(hidden_dim, itemsize) is expected
            # The CPU fake follows the same rule.
            fake = _fake_roe_kernels([])
            assert fake.roe_3d_tokens_unpadded(hidden_dim, itemsize) == expected

    @parameterized.parameters(
        # (ep_size, scale_before_down_proj, dim, auto picks 3D for FP32)
        (2, False, 256, False),
        (2, True, 256, False),
        (4, False, 256, False),
        (4, True, 256, False),
        (2, False, 1024, True),
        (4, True, 1024, True),
    )
    def test_roe_3d_tokens_matches_2d_bit_exactly(
        self, ep_size, scale_before_down_proj, dim, auto_3d
    ):
        distributed.run_distributed(
            ep_size,
            device_type.AcceleratorDeviceType.CPU,
            _run_roe_3d_vs_2d_tokens,
            scale_before_down_proj,
            dim,
            auto_3d,
        )

    @parameterized.parameters(True, False)
    def test_quantized_token_all_gather_keeps_float8_rows(self, roe_3d_tokens):
        distributed.run_distributed(
            2,
            device_type.AcceleratorDeviceType.CPU,
            _run_roe_quantized_token_ag,
            roe_3d_tokens,
        )

    @parameterized.parameters(
        # (ep_size, roe_3d_tokens, scores dtype, scale_before_down_proj,
        #  flushing float trip of the gathered BF16 buffers)
        (2, True, torch.float32, False, False),
        (2, False, torch.float32, True, False),
        (4, True, torch.float32, True, False),
        (2, True, torch.bfloat16, False, False),
        (2, True, torch.float32, True, True),
        (2, False, torch.bfloat16, False, True),
    )
    def test_fused_routing_token_all_gather_matches_separate_gathers(
        self,
        ep_size,
        roe_3d_tokens,
        scores_dtype,
        scale_before_down_proj,
        float_round_trip,
    ):
        distributed.run_distributed(
            ep_size,
            device_type.AcceleratorDeviceType.CPU,
            _run_roe_fused_routing_token_ag,
            roe_3d_tokens,
            scores_dtype,
            scale_before_down_proj,
            float_round_trip,
        )

    @parameterized.parameters((2, False), (2, True), (4, True))
    def test_fused_routing_round_robin_router_recompute_matches(
        self, ep_size, float_round_trip
    ):
        distributed.run_distributed(
            ep_size,
            device_type.AcceleratorDeviceType.CPU,
            _run_roe_fused_routing_round_robin_recompute,
            float_round_trip,
        )


def _run_auto_ep_transport(device, rank, world_size, top_k, expect_roe):
    num_experts, tokens_per_rank, dim = 8, 6, 8
    total_tokens = tokens_per_rank * world_size
    torch.manual_seed(77)
    global_x = torch.randn(total_tokens, dim, requires_grad=True, device=device)
    global_scores = torch.rand(
        total_tokens, top_k, requires_grad=True, device=device
    )
    global_ids = torch.randint(0, num_experts, (total_tokens, top_k), device=device)

    s = rank * tokens_per_rank
    e = s + tokens_per_rank
    local_x = global_x[s:e].detach().clone().requires_grad_()
    local_scores = global_scores[s:e].detach().clone().requires_grad_()
    local_ids = global_ids[s:e]
    local_counts = torch.bincount(local_ids.reshape(-1), minlength=num_experts)

    dispatcher = ReferenceRoETokenDispatcher.Config(
        num_experts=num_experts, top_k=top_k, ep_transport="auto"
    ).build()
    dispatcher.ep_mesh = init_device_mesh(
        device.type, (world_size,), mesh_dim_names=("ep",)
    )
    holder = _RankHolder(rank, device)
    dispatcher.bind_ep_rank_holder(holder)

    routed, _, metadata = dispatcher.dispatch(
        local_x, local_scores, local_ids, local_counts
    )
    expected_cls = (
        RoEReferenceDispatchMetadata if expect_roe else TpuRaggedDispatchMetadata
    )
    assert isinstance(metadata, expected_cls)
    combined = dispatcher.combine(routed * 1.5, metadata, local_x)

    torch.manual_seed(200 + rank)
    local_grad = torch.randn_like(combined)
    combined.backward(local_grad)

    ref_x = global_x.detach().clone().requires_grad_()
    ref_scores = global_scores.detach().clone().requires_grad_()
    ref_counts = torch.bincount(global_ids.reshape(-1), minlength=num_experts)
    ref_disp = TpuAllToAllTokenDispatcher.Config(
        num_experts=num_experts, top_k=top_k
    ).build()
    ref_routed, _, ref_meta = ref_disp.dispatch(
        ref_x, ref_scores, global_ids, ref_counts
    )
    ref_out = ref_disp.combine(ref_routed * 1.5, ref_meta, ref_x)
    global_grad = torch.zeros_like(ref_out)
    global_grad[s:e] = local_grad
    dist.all_reduce(global_grad)
    ref_out.backward(global_grad)

    torch.testing.assert_close(combined, ref_out[s:e])
    torch.testing.assert_close(local_x.grad, ref_x.grad[s:e])
    torch.testing.assert_close(local_scores.grad, ref_scores.grad[s:e])


class AutoEpTransportParityTest(parameterized.TestCase):

    @parameterized.parameters(
        (2, 2, True),
        (4, 2, False),
        (4, 4, True),
    )
    def test_auto_ep_transport_matches_ep1(self, ep_size, top_k, expect_roe):
        distributed.run_distributed(
            ep_size,
            device_type.AcceleratorDeviceType.CPU,
            _run_auto_ep_transport,
            top_k,
            expect_roe,
        )


def _run_ep_scale_before_down_proj(device, rank, world_size, ep_transport):
    num_experts, top_k, tokens_per_rank, dim, hidden = 8, 2, 6, 8, 12
    total_tokens = tokens_per_rank * world_size
    local_e = num_experts // world_size
    torch.manual_seed(123)
    w1_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
    w3_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
    w2_full = 0.2 * torch.randn(num_experts, hidden, dim, device=device)
    global_x = torch.randn(total_tokens, dim, device=device)
    global_scores = 0.1 + torch.rand(total_tokens, top_k, device=device)
    global_ids = torch.randint(0, num_experts, (total_tokens, top_k), device=device)
    # Include skewed routes on the first two tokens to exercise unbalanced ranks.
    global_ids[:2] = 0

    s = rank * tokens_per_rank
    e = s + tokens_per_rank
    local_x = global_x[s:e].clone().requires_grad_()
    local_scores = global_scores[s:e].clone().requires_grad_()
    local_ids = global_ids[s:e]
    local_counts = torch.bincount(local_ids.reshape(-1), minlength=num_experts)

    routed = TpuRoutedExperts.Config(
        inner_experts=GroupedExperts.Config(
            dim=dim, hidden_dim=hidden, num_experts=local_e
        ),
        token_dispatcher=ReferenceRoETokenDispatcher.Config(
            num_experts=num_experts, top_k=top_k, ep_transport=ep_transport
        ),
        scale_before_down_proj=True,
    ).build()
    routed.inner_experts = _RaggedSwiGLUExperts(
        w1_full[rank * local_e : (rank + 1) * local_e].clone(),
        w3_full[rank * local_e : (rank + 1) * local_e].clone(),
        w2_full[rank * local_e : (rank + 1) * local_e].clone(),
    )
    ep_mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("ep",))
    routed.token_dispatcher.ep_mesh = ep_mesh
    routed.register_buffer(
        "_ep_local_rank",
        torch.tensor([rank], dtype=torch.long, device=device),
        persistent=False,
    )
    routed.token_dispatcher.bind_ep_rank_holder(routed)

    out = routed(local_x, local_scores, local_ids, local_counts)
    torch.manual_seed(300 + rank)
    local_grad = torch.randn_like(out)
    out.backward(local_grad)

    ref_routed = TpuRoutedExperts.Config(
        inner_experts=GroupedExperts.Config(
            dim=dim, hidden_dim=hidden, num_experts=num_experts
        ),
        token_dispatcher=TpuAllToAllTokenDispatcher.Config(
            num_experts=num_experts, top_k=top_k
        ),
        scale_before_down_proj=True,
    ).build()
    ref_routed.inner_experts = _RaggedSwiGLUExperts(
        w1_full.clone(), w3_full.clone(), w2_full.clone()
    )
    ref_x = global_x.clone().requires_grad_()
    ref_scores = global_scores.clone().requires_grad_()
    ref_counts = torch.bincount(global_ids.reshape(-1), minlength=num_experts)
    ref_out = ref_routed(ref_x, ref_scores, global_ids, ref_counts)
    global_grad = torch.zeros_like(ref_out)
    global_grad[s:e] = local_grad
    dist.all_reduce(global_grad)
    ref_out.backward(global_grad)

    torch.testing.assert_close(out, ref_out[s:e], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(local_x.grad, ref_x.grad[s:e], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        local_scores.grad, ref_scores.grad[s:e], rtol=1e-5, atol=1e-5
    )
    es = rank * local_e
    ee = (rank + 1) * local_e
    torch.testing.assert_close(
        routed.inner_experts.w1_EDF.grad,
        ref_routed.inner_experts.w1_EDF.grad[es:ee],
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        routed.inner_experts.w3_EDF.grad,
        ref_routed.inner_experts.w3_EDF.grad[es:ee],
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        routed.inner_experts.w2_EFD.grad,
        ref_routed.inner_experts.w2_EFD.grad[es:ee],
        rtol=1e-5,
        atol=1e-5,
    )


class TokenDispatcherTest(parameterized.TestCase):

    @parameterized.parameters(
        (2, "ring_of_experts"),
        (4, "ring_of_experts"),
        (2, "ragged_all_to_all"),
        (4, "ragged_all_to_all"),
        (2, "auto"),
        (4, "auto"),
    )
    def test_ep_scale_before_down_proj_matches_ep1(self, ep_size, ep_transport):
        distributed.run_distributed(
            ep_size,
            device_type.AcceleratorDeviceType.CPU,
            _run_ep_scale_before_down_proj,
            ep_transport,
        )

    def test_auto_transport_resolution(self):
        x = torch.zeros(2, 128)
        reference = ReferenceRoETokenDispatcher.Config(
            num_experts=16, top_k=4, ep_transport="auto"
        ).build()
        assert reference._resolve_ep_transport(2, x) == "ring_of_experts"
        assert reference._resolve_ep_transport(4, x) == "ring_of_experts"
        assert reference._resolve_ep_transport(8, x) == "ragged_all_to_all"

        dispatcher = TpuAllToAllTokenDispatcher.Config(
            num_experts=16, top_k=4, ep_transport="auto"
        ).build()
        # Off TPU the Pallas Ring-of-Experts cannot run, so auto picks ragged.
        assert dispatcher._resolve_ep_transport(2, x) == "ragged_all_to_all"
        with mock.patch.object(
            dispatcher, "ring_of_experts_unsupported_reason", return_value=None
        ):
            assert dispatcher._resolve_ep_transport(4, x) == "ring_of_experts"
            assert dispatcher._resolve_ep_transport(8, x) == "ragged_all_to_all"

    def test_ring_of_experts_unsupported_reason(self):
        dispatcher = TpuAllToAllTokenDispatcher.Config(
            num_experts=16, top_k=4, ep_transport="ring_of_experts"
        ).build()
        assert dispatcher.ring_of_experts_unsupported_reason("tpu", 256) is None
        assert dispatcher.ring_of_experts_unsupported_reason("tpu") is None
        assert "needs a TPU" in dispatcher.ring_of_experts_unsupported_reason(
            "cpu", 256
        )
        assert "% 128" in dispatcher.ring_of_experts_unsupported_reason("tpu", 96)

    def test_explicit_ring_of_experts_raises_when_pallas_cannot_run(self):
        dispatcher = TpuAllToAllTokenDispatcher.Config(
            num_experts=4, top_k=2, ep_transport="ring_of_experts"
        ).build()
        ep_mesh = mock.Mock()
        ep_mesh.size.return_value = 2
        dispatcher.ep_mesh = ep_mesh
        holder = _RankHolder(0)  # bind_ep_rank_holder keeps only a weak reference
        dispatcher.bind_ep_rank_holder(holder)
        with self.assertRaisesRegex(ValueError, "ring_of_experts.*needs a TPU"):
            dispatcher.dispatch(
                torch.randn(2, 128),
                torch.randn(2, 2),
                torch.zeros(2, 2, dtype=torch.long),
                torch.tensor([4, 0, 0, 0]),
            )
        with mock.patch.object(
            dispatcher,
            "ring_of_experts_unsupported_reason",
            side_effect=lambda device_type, hidden_dim=None: (
                TpuAllToAllTokenDispatcher.ring_of_experts_unsupported_reason(
                    dispatcher, "tpu", hidden_dim
                )
            ),
        ):
            with self.assertRaisesRegex(ValueError, "hidden_dim % 128"):
                dispatcher.dispatch(
                    torch.randn(2, 96),
                    torch.randn(2, 2),
                    torch.zeros(2, 2, dtype=torch.long),
                    torch.tensor([4, 0, 0, 0]),
                )

    @parameterized.parameters(
        (None, 512, 4, 1024, 2048),  # dropless worst case, never rounded
        (2.0, 512, 4, 1024, 1024),  # already aligned
        (3.0, 512, 4, 1024, 2048),  # 1536 -> 2048, clamped to worst case
        (1.25, 2048, 2, 1024, 3072),  # 2560 -> 3072
        (0.01, 2048, 2, 1024, 1024),  # 20 -> 1024
        (1.5, 4096, 8, 1024, 6144),
        (0.75, 8, 4, 1, 6),  # no alignment (ragged all-to-all, reference)
        (3.0, 512, 4, 1, 1536),
        (2.0, 0, 4, 1024, 1),  # no routes
    )
    def test_ep_buffer_capacity_rounding(
        self, factor, num_routed, ep_size, align, expected
    ):
        dispatcher = TpuAllToAllTokenDispatcher.Config(
            num_experts=8, top_k=2, ep_capacity_factor=factor
        ).build()
        cap = dispatcher._ep_buffer_capacity(num_routed, ep_size, align_rows=align)
        assert cap == expected
        assert cap <= ep_size * max(num_routed, 1)
        if factor is not None and num_routed > 0 and cap < ep_size * num_routed:
            assert cap % align == 0

    def test_roe_metadata_is_not_local_metadata(self):
        assert not issubclass(TpuRoEDispatchMetadata, LocalDispatchMetadata)

    @parameterized.parameters("ring_of_experts", "auto")
    def test_roe_dispatch_without_rank_owner_raises(self, ep_transport):
        dispatcher = TpuAllToAllTokenDispatcher.Config(
            num_experts=4, top_k=2, ep_transport=ep_transport
        ).build()
        ep_mesh = mock.Mock()
        ep_mesh.size.return_value = 2
        dispatcher.ep_mesh = ep_mesh
        with self.assertRaisesRegex(RuntimeError, "bound to a"):
            dispatcher.dispatch(
                torch.randn(2, 4),
                torch.randn(2, 2),
                torch.zeros(2, 2, dtype=torch.long),
                torch.tensor([4, 0, 0, 0]),
            )

    def test_roe_tracing_off_tpu_raises_instead_of_repeating_shards(self):
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            _EpAllGather,
            _EpReduceScatter,
        )

        ep_mesh = mock.Mock()
        ep_mesh.size.return_value = 2
        ep_mesh.get_local_rank.return_value = 0
        ep_mesh.get_group.return_value = mock.Mock()

        with self.assertRaisesRegex(NotImplementedError, "Ring-of-Experts"):
            make_fx(lambda x: _EpAllGather.apply(x, ep_mesh, ep_mesh.get_group()))(
                torch.randn(2, 4)
            )
        with self.assertRaisesRegex(NotImplementedError, "Ring-of-Experts"):
            make_fx(
                lambda x: _EpReduceScatter.apply(x, ep_mesh, ep_mesh.get_group())
            )(torch.randn(4, 4))

        dispatcher = ReferenceRoETokenDispatcher.Config(
            num_experts=4, top_k=2, ep_transport="ring_of_experts"
        ).build()
        dispatcher.ep_mesh = ep_mesh
        holder = _RankHolder(0)
        dispatcher.bind_ep_rank_holder(holder)

        def step(x, scores, ids, counts):
            return dispatcher.dispatch(x, scores, ids, counts)

        with self.assertRaises(NotImplementedError):
            make_fx(step)(
                torch.randn(2, 4),
                torch.randn(2, 2),
                torch.zeros(2, 2, dtype=torch.long),
                torch.tensor([4, 0, 0, 0]),
            )

    @parameterized.parameters(
        ("ring_of_experts", False, True),
        ("ring_of_experts", True, False),
        ("auto", False, True),
        ("auto", True, False),
    )
    def test_parallelize_registers_rank_buffer_and_sets_tail_zero_pad(
        self, ep_transport, use_pallas, expected_zero_pad
    ):
        routed = TpuRoutedExperts.Config(
            inner_experts=TpuGroupedExperts.Config(
                dim=128,
                hidden_dim=128,
                num_experts=4,
                use_pallas_grouped_mm=use_pallas,
            ),
            token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                num_experts=4, top_k=2, ep_transport=ep_transport
            ),
        ).build()
        mesh = mock.Mock()
        mesh.device_type = "tpu"
        mesh.get_local_rank.return_value = 1
        parallelism_context = mock.Mock()
        parallelism_context.get_optional_mesh.side_effect = (
            lambda name: mesh if name == "ep" else None
        )
        with mock.patch("torchtitan.models.common.moe.RoutedExperts._parallelize"):
            routed._parallelize(parallelism_context)
        assert "_ep_local_rank" in dict(routed.named_buffers())
        assert int(routed._ep_local_rank.item()) == 1
        assert routed.token_dispatcher.roe_zero_pad_tail is expected_zero_pad

    @parameterized.parameters(
        ("ring_of_experts", True), ("auto", False), ("ragged_all_to_all", False)
    )
    def test_parallelize_rejects_explicit_ring_of_experts_off_tpu(
        self, ep_transport, raises
    ):
        routed = TpuRoutedExperts.Config(
            inner_experts=GroupedExperts.Config(dim=128, hidden_dim=128, num_experts=4),
            token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                num_experts=4, top_k=2, ep_transport=ep_transport
            ),
        ).build()
        mesh = mock.Mock()
        mesh.device_type = "cpu"
        mesh.get_local_rank.return_value = 0
        parallelism_context = mock.Mock()
        parallelism_context.get_optional_mesh.side_effect = (
            lambda name: mesh if name == "ep" else None
        )
        with mock.patch(
            "torchtitan.models.common.moe.RoutedExperts._parallelize"
        ) as parent_parallelize:
            if raises:
                with self.assertRaisesRegex(ValueError, "ring_of_experts.*needs a TPU"):
                    routed._parallelize(parallelism_context)
                parent_parallelize.assert_not_called()
            else:
                routed._parallelize(parallelism_context)
                parent_parallelize.assert_called_once()

    @parameterized.parameters(None, 1.5)
    def test_drop_stats_stay_off_until_configured(self, cap_factor):
        routed = TpuRoutedExperts.Config(
            inner_experts=GroupedExperts.Config(dim=16, hidden_dim=16, num_experts=4),
            token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                num_experts=4,
                top_k=2,
                ep_transport="ring_of_experts",
                ep_capacity_factor=cap_factor,
            ),
        ).build()
        mesh = mock.Mock()
        mesh.device_type = "tpu"
        mesh.get_local_rank.return_value = 0
        parallelism_context = mock.Mock()
        parallelism_context.get_optional_mesh.side_effect = (
            lambda name: mesh if name == "ep" else None
        )
        with mock.patch("torchtitan.models.common.moe.RoutedExperts._parallelize"):
            routed._parallelize(parallelism_context)

        # Off after parallelize: only a trainer that returns the counts from its
        # step turns them on, and only capacity-bounded layers have any.
        assert routed.collect_ep_drop_stats is False
        capacity_bounded = cap_factor is not None
        assert ep_capacity_bounded([routed]) is capacity_bounded
        assert configure_ep_drop_stats([routed], enabled=True) is capacity_bounded
        assert routed.collect_ep_drop_stats is capacity_bounded
        if capacity_bounded:
            with self.assertRaisesRegex(RuntimeError, "did not record"):
                collect_ep_drop_stat_tensors([routed])
        else:
            assert collect_ep_drop_stat_tensors([routed]) == []
        assert configure_ep_drop_stats([routed], enabled=False) is False
        assert routed.collect_ep_drop_stats is False

    def test_traced_dropped_count_is_kept_only_for_a_collecting_owner(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        dispatcher = TpuAllToAllTokenDispatcher.Config(
            num_experts=4,
            top_k=2,
            ep_transport="ring_of_experts",
            ep_capacity_factor=1.0,
        ).build()
        holder = _RankHolder(0)
        holder.collect_ep_drop_stats = False
        dispatcher.bind_ep_rank_holder(holder)
        with FakeTensorMode():
            x = torch.empty(2, 4)
            dropped = torch.zeros((), dtype=torch.int32)

        # A traced count must not outlive its trace unless the step returns it.
        dispatcher._record_dropped_count(x, dropped)
        assert dispatcher.last_dropped_count is None
        holder.collect_ep_drop_stats = True
        dispatcher._record_dropped_count(x, dropped)
        assert dispatcher.last_dropped_count is dropped

    def test_use_expert_parallel_defaults_to_auto_and_handles_scale_before_down_proj(
        self,
    ):
        class _ModelCfg:
            def __init__(self, routed):
                self.routed = routed

            def traverse(self, config_type):
                if isinstance(self.routed, config_type):
                    yield "routed", self.routed, self, "routed"
                if isinstance(self.routed.inner_experts, config_type):
                    yield (
                        "routed.inner_experts",
                        self.routed.inner_experts,
                        self.routed,
                        "inner_experts",
                    )
                if isinstance(self.routed.token_dispatcher, config_type):
                    yield (
                        "routed.token_dispatcher",
                        self.routed.token_dispatcher,
                        self.routed,
                        "token_dispatcher",
                    )

        cfg = _ModelCfg(
            RoutedExperts.Config(
                inner_experts=TpuGroupedExperts.Config(
                    dim=128,
                    hidden_dim=128,
                    num_experts=8,
                    use_pallas_grouped_mm=True,
                    use_pallas_paired_grouped_mm=True,
                ),
                token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                    num_experts=8, top_k=2, fuse_route_score_backward=True
                ),
            )
        )
        use_expert_parallel(
            cfg,
            ep_degree=2,
            scale_before_down_proj=True,
            ep_capacity_factor=1.5,
        )
        assert isinstance(cfg.routed, TpuRoutedExperts.Config)
        assert cfg.routed.scale_before_down_proj is True
        assert cfg.routed.token_dispatcher.ep_transport == "auto"
        assert cfg.routed.token_dispatcher.ep_capacity_factor == 1.5
        assert cfg.routed.token_dispatcher.fuse_route_score_backward is False
        # The paired W1+W3 kernel skips rows past the routed count, so it stays
        # on by default.
        assert cfg.routed.inner_experts.use_pallas_paired_grouped_mm is True
        use_expert_parallel(cfg, ep_degree=2, paired_grouped_mm=False)
        assert cfg.routed.inner_experts.use_pallas_paired_grouped_mm is False
        use_expert_parallel(cfg, ep_degree=2, roe_reduce_block_size=1792)
        assert cfg.routed.token_dispatcher.roe_reduce_block_size == 1792

        # Explicit non-default transport and capacity factor on dispatcher are
        # preserved when overrides are None.
        cfg2 = _ModelCfg(
            TpuRoutedExperts.Config(
                inner_experts=GroupedExperts.Config(
                    dim=16, hidden_dim=16, num_experts=8
                ),
                token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                    num_experts=8,
                    top_k=2,
                    ep_transport="ragged_all_to_all",
                    ep_capacity_factor=2.0,
                ),
            )
        )
        use_expert_parallel(cfg2, ep_degree=2)
        assert cfg2.routed.token_dispatcher.ep_transport == "ragged_all_to_all"
        assert cfg2.routed.token_dispatcher.ep_capacity_factor == 2.0

    @parameterized.parameters(
        # Stock experts: no TpuGroupedExperts.Config in the tree at all.
        GroupedExperts.Config(dim=16, hidden_dim=16, num_experts=8),
        TpuGroupedExperts.Config(
            dim=128, hidden_dim=128, num_experts=8, use_pallas_grouped_mm=False
        ),
    )
    def test_use_expert_parallel_scale_before_down_proj_needs_pallas_gmm(
        self, inner_experts
    ):
        cfg = _routed_model_cfg(
            TpuAllToAllTokenDispatcher.Config(num_experts=8, top_k=2)
        )
        cfg.routed.inner_experts = inner_experts
        with self.assertRaisesRegex(ValueError, "needs the Pallas grouped matmuls"):
            use_expert_parallel(cfg, ep_degree=2, scale_before_down_proj=True)


def _routed_model_cfg(token_dispatcher):
    class _ModelCfg:
        def __init__(self, routed):
            self.routed = routed

        def traverse(self, config_type):
            if isinstance(self.routed, config_type):
                yield "routed", self.routed, self, "routed"
            if isinstance(self.routed.token_dispatcher, config_type):
                yield (
                    "routed.token_dispatcher",
                    self.routed.token_dispatcher,
                    self.routed,
                    "token_dispatcher",
                )

    return _ModelCfg(
        RoutedExperts.Config(
            inner_experts=GroupedExperts.Config(dim=16, hidden_dim=16, num_experts=8),
            token_dispatcher=token_dispatcher,
        )
    )


class UseExpertParallelTransportTest(parameterized.TestCase):

    @parameterized.parameters(
        # Unset (None) on the TPU config, or no field on upstream's: "auto".
        (None, None, "auto"),
        ("upstream", None, "auto"),
        # Any explicit choice is kept, including upstream's "all_to_all".
        ("all_to_all", None, "all_to_all"),
        ("ring_of_experts", None, "ring_of_experts"),
        ("ragged_all_to_all", None, "ragged_all_to_all"),
        ("auto", None, "auto"),
        # An explicit override applies to every dispatcher.
        ("all_to_all", "ragged_all_to_all", "ragged_all_to_all"),
        (None, "all_to_all", "all_to_all"),
        ("upstream", "ring_of_experts", "ring_of_experts"),
    )
    def test_use_expert_parallel_keeps_explicit_transport(
        self, dispatcher_transport, override, expected
    ):
        if dispatcher_transport == "upstream":
            dispatcher = AllToAllTokenDispatcher.Config(num_experts=8, top_k=2)
        else:
            dispatcher = TpuAllToAllTokenDispatcher.Config(
                num_experts=8, top_k=2, ep_transport=dispatcher_transport
            )
        cfg = _routed_model_cfg(dispatcher)
        use_expert_parallel(cfg, ep_degree=2, ep_transport=override)
        assert isinstance(
            cfg.routed.token_dispatcher, TpuAllToAllTokenDispatcher.Config
        )
        assert cfg.routed.token_dispatcher.ep_transport == expected

    # None keeps the dispatcher's setting: automatic (None) by default.
    @parameterized.parameters((None, None), (True, True), (False, False))
    def test_use_expert_parallel_sets_roe_3d_tokens(self, override, expected):
        cfg = _routed_model_cfg(
            TpuAllToAllTokenDispatcher.Config(num_experts=8, top_k=2)
        )
        use_expert_parallel(cfg, ep_degree=2, roe_3d_tokens=override)
        assert cfg.routed.token_dispatcher.roe_3d_tokens is expected
        assert cfg.routed.token_dispatcher.build().roe_3d_tokens is expected

    @parameterized.parameters((None, False), (True, True), (False, False))
    def test_use_expert_parallel_sets_roe_sorted_row_scales(
        self, override, expected
    ):
        cfg = _routed_model_cfg(
            TpuAllToAllTokenDispatcher.Config(num_experts=8, top_k=2)
        )
        use_expert_parallel(cfg, ep_degree=2, roe_sorted_row_scales=override)
        assert cfg.routed.token_dispatcher.roe_sorted_row_scales is expected
        dispatcher = cfg.routed.token_dispatcher.build()
        assert dispatcher.roe_sorted_row_scales is expected

    @parameterized.parameters((None, False), (True, True), (False, False))
    def test_use_expert_parallel_sets_roe_fuse_routing_into_token_ag(
        self, override, expected
    ):
        cfg = _routed_model_cfg(
            TpuAllToAllTokenDispatcher.Config(num_experts=8, top_k=2)
        )
        use_expert_parallel(
            cfg, ep_degree=2, roe_fuse_routing_into_token_ag=override
        )
        dispatcher_cfg = cfg.routed.token_dispatcher
        assert dispatcher_cfg.roe_fuse_routing_into_token_ag is expected
        assert dispatcher_cfg.build().roe_fuse_routing_into_token_ag is expected

    def test_unset_ep_transport_runs_upstream_all_to_all(self):
        config = TpuAllToAllTokenDispatcher.Config(num_experts=8, top_k=2)
        assert config.ep_transport is None
        dispatcher = config.build()
        assert dispatcher.ep_transport == "all_to_all"
        with self.assertRaisesRegex(ValueError, "ep_transport must be"):
            TpuAllToAllTokenDispatcher.Config(
                num_experts=8, top_k=2, ep_transport="ring"  # type: ignore[arg-type]
            ).build()

    @parameterized.parameters(
        0.0, -1.0, float("nan"), float("inf"), -float("inf"), True, False
    )
    def test_invalid_ep_capacity_factor_raises(self, bad_factor):
        with self.assertRaisesRegex(ValueError, "ep_capacity_factor"):
            TpuAllToAllTokenDispatcher.Config(
                num_experts=8,
                top_k=2,
                ep_transport="ring_of_experts",
                ep_capacity_factor=bad_factor,  # type: ignore[arg-type]
            ).build()


def _run_ep_capacity_no_overflow(
    device, rank, world_size, ep_transport, scale_before_w2
):
    num_experts, top_k, tokens_per_rank, dim, hidden = 8, 2, 6, 8, 12
    total_tokens = tokens_per_rank * world_size
    local_e = num_experts // world_size
    balanced_rows = tokens_per_rank * top_k  # 12
    capacity_factor = 2.0
    expected_cap = int(balanced_rows * capacity_factor)  # 24 (< worst-case 48)

    torch.manual_seed(321)
    w1_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
    w3_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
    w2_full = 0.2 * torch.randn(num_experts, hidden, dim, device=device)
    global_x = torch.randn(total_tokens, dim, device=device)
    global_scores = 0.1 + torch.rand(total_tokens, top_k, device=device)
    # Deterministic balanced-enough routing: each rank gets <= 18 <= 24 slots.
    base_ids = torch.arange(total_tokens * top_k, device=device) % num_experts
    global_ids = base_ids.reshape(total_tokens, top_k)

    s = rank * tokens_per_rank
    e = s + tokens_per_rank
    local_x = global_x[s:e].clone().requires_grad_()
    local_scores = global_scores[s:e].clone().requires_grad_()
    local_ids = global_ids[s:e]
    local_counts = torch.bincount(local_ids.reshape(-1), minlength=num_experts)

    routed = TpuRoutedExperts.Config(
        inner_experts=GroupedExperts.Config(
            dim=dim, hidden_dim=hidden, num_experts=local_e
        ),
        token_dispatcher=ReferenceRoETokenDispatcher.Config(
            num_experts=num_experts,
            top_k=top_k,
            ep_transport=ep_transport,
            ep_capacity_factor=capacity_factor,
            fuse_route_score_backward=not scale_before_w2,
        ),
        scale_before_down_proj=scale_before_w2,
    ).build()
    routed.inner_experts = _RaggedSwiGLUExperts(
        w1_full[rank * local_e : (rank + 1) * local_e].clone(),
        w3_full[rank * local_e : (rank + 1) * local_e].clone(),
        w2_full[rank * local_e : (rank + 1) * local_e].clone(),
    )
    ep_mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("ep",))
    routed.token_dispatcher.ep_mesh = ep_mesh
    routed.register_buffer(
        "_ep_local_rank",
        torch.tensor([rank], dtype=torch.long, device=device),
        persistent=False,
    )
    routed.token_dispatcher.bind_ep_rank_holder(routed)
    # As TpuRoutedExperts._parallelize and TpuGraphTrainer do.
    routed._ep_mesh = ep_mesh
    assert configure_ep_drop_stats([routed], enabled=True)

    disp_in, _, disp_meta = routed.token_dispatcher.dispatch(
        local_x.detach(), local_scores.detach(), local_ids, local_counts
    )
    assert disp_in.shape == (expected_cap, dim)
    assert disp_meta.dropped_count is not None
    assert int(disp_meta.dropped_count.item()) == 0

    out = routed(local_x, local_scores, local_ids, local_counts)
    assert routed.token_dispatcher.last_dropped_count is not None
    assert int(routed.token_dispatcher.last_dropped_count.item()) == 0
    (stats,) = collect_ep_drop_stat_tensors([routed])
    assert stats.dtype == torch.int32
    assert stats.tolist() == [[0, tokens_per_rank * top_k]]  # [[0, 12]]
    torch.manual_seed(500 + rank)
    local_grad = torch.randn_like(out)
    out.backward(local_grad)

    ref_routed = TpuRoutedExperts.Config(
        inner_experts=GroupedExperts.Config(
            dim=dim, hidden_dim=hidden, num_experts=num_experts
        ),
        token_dispatcher=TpuAllToAllTokenDispatcher.Config(
            num_experts=num_experts,
            top_k=top_k,
            fuse_route_score_backward=not scale_before_w2,
        ),
        scale_before_down_proj=scale_before_w2,
    ).build()
    ref_routed.inner_experts = _RaggedSwiGLUExperts(
        w1_full.clone(), w3_full.clone(), w2_full.clone()
    )
    ref_x = global_x.clone().requires_grad_()
    ref_scores = global_scores.clone().requires_grad_()
    ref_counts = torch.bincount(global_ids.reshape(-1), minlength=num_experts)
    ref_out = ref_routed(ref_x, ref_scores, global_ids, ref_counts)
    global_grad = torch.zeros_like(ref_out)
    global_grad[s:e] = local_grad
    dist.all_reduce(global_grad)
    ref_out.backward(global_grad)

    torch.testing.assert_close(out, ref_out[s:e], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(local_x.grad, ref_x.grad[s:e], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        local_scores.grad, ref_scores.grad[s:e], rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        routed.inner_experts.w2_EFD.grad,
        ref_routed.inner_experts.w2_EFD.grad[rank * local_e : (rank + 1) * local_e],
        rtol=1e-5,
        atol=1e-5,
    )


class EpCapacityNoOverflowTest(parameterized.TestCase):

    @parameterized.product(
        ep_transport=["ring_of_experts", "ragged_all_to_all"],
        scale_before_w2=[False, True],
    )
    def test_ep_capacity_factor_no_overflow_matches_ep1(
        self, ep_transport, scale_before_w2
    ):
        distributed.run_distributed(
            4,
            device_type.AcceleratorDeviceType.CPU,
            _run_ep_capacity_no_overflow,
            ep_transport,
            scale_before_w2,
        )


def _run_ep_capacity_forced_overflow(device, rank, world_size, scale_before_w2):
    # 4 ranks, 8 experts (2 per rank), top_k=2, 4 tokens/rank -> balanced=8.
    # ep_capacity_factor=0.75 -> cap=6 rows per rank (vs 32 worst-case).
    num_experts, top_k, tokens_per_rank, dim, hidden = 8, 2, 4, 8, 12
    total_tokens = tokens_per_rank * world_size  # 16
    local_e = num_experts // world_size  # 2
    capacity_factor = 0.75
    expected_cap = 6

    torch.manual_seed(909)
    w1_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
    w3_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
    w2_full = 0.2 * torch.randn(num_experts, hidden, dim, device=device)
    global_x = torch.randn(total_tokens, dim, device=device)
    global_scores = 0.1 + torch.rand(total_tokens, top_k, device=device)
    # Route all 32 global slots to rank 0's experts (0 and 1):
    # 4 slots -> expert 0 (1 per rank: token 0 slot 0 on each rank),
    # 28 slots -> expert 1.
    # Rank 0 keeps all 4 of expert 0 + first 2 of expert 1 (both from rank 0!),
    # dropping 26 slots (2 from rank 0, and 6 from each of ranks 1..3).
    global_ids = torch.ones((total_tokens, top_k), dtype=torch.long, device=device)
    for r in range(world_size):
        global_ids[r * tokens_per_rank, 0] = 0

    s = rank * tokens_per_rank
    e = s + tokens_per_rank
    local_ids = global_ids[s:e]
    local_counts = torch.bincount(local_ids.reshape(-1), minlength=num_experts)

    ep_mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("ep",))
    torch.manual_seed(700 + rank)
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
                ep_capacity_factor=capacity_factor,
                fuse_route_score_backward=not scale_before_w2,
            ),
            scale_before_down_proj=scale_before_w2,
        ).build()
        routed.inner_experts = _RaggedSwiGLUExperts(
            w1_full[rank * local_e : (rank + 1) * local_e].clone(),
            w3_full[rank * local_e : (rank + 1) * local_e].clone(),
            w2_full[rank * local_e : (rank + 1) * local_e].clone(),
        )
        routed.token_dispatcher.ep_mesh = ep_mesh
        routed.register_buffer(
            "_ep_local_rank",
            torch.tensor([rank], dtype=torch.long, device=device),
            persistent=False,
        )
        routed.token_dispatcher.bind_ep_rank_holder(routed)
        routed._ep_mesh = ep_mesh
        assert configure_ep_drop_stats([routed], enabled=True)

        disp_in, counts_e, meta = routed.token_dispatcher.dispatch(
            x_in.detach(), sc_in.detach(), local_ids, local_counts
        )
        assert disp_in.shape == (expected_cap, dim)
        assert meta.valid_count is not None
        assert meta.dropped_count is not None
        if rank == 0:
            assert counts_e.tolist() == [4, 2]
            assert int(meta.valid_count.item()) == 6
            assert int(meta.dropped_count.item()) == 26
        else:
            assert counts_e.tolist() == [0, 0]
            assert int(meta.valid_count.item()) == 0
            assert int(meta.dropped_count.item()) == 0

        out = routed(x_in, sc_in, local_ids, local_counts)
        assert routed.token_dispatcher.last_dropped_count is not None
        assert int(routed.token_dispatcher.last_dropped_count.item()) == (
            26 if rank == 0 else 0
        )
        # Dropped routes are counted on the receiving rank (all on rank 0) and
        # the total on the sending rank, so only the EP-group sum, 26/32, is a
        # rate. Neither transport rounds this cap (the reference RoE has no
        # Pallas block alignment), so both drop the same routes.
        assert collect_ep_drop_stat_tensors([routed])[0].tolist() == [
            [26 if rank == 0 else 0, tokens_per_rank * top_k]
        ]
        out.backward(local_grad)

        # On ranks 1..3, only token 0 slot 0 (expert 0) was kept; tokens 1..3
        # had both expert-1 slots dropped, so their output, dX, and dScores are 0.
        if rank > 0:
            assert torch.equal(out[1:], torch.zeros_like(out[1:]))
            assert torch.equal(x_in.grad[1:], torch.zeros_like(x_in.grad[1:]))
            assert torch.equal(sc_in.grad[:, 1], torch.zeros_like(sc_in.grad[:, 1]))
            assert torch.equal(sc_in.grad[1:, 0], torch.zeros_like(sc_in.grad[1:, 0]))
        else:
            # On rank 0, tokens 2 and 3 had both expert-1 slots dropped
            # (rank 0 sent 7 expert-1 slots; only the first 2 were kept).
            assert torch.equal(out[2:], torch.zeros_like(out[2:]))
            assert torch.equal(x_in.grad[2:], torch.zeros_like(x_in.grad[2:]))
            assert torch.equal(sc_in.grad[2:], torch.zeros_like(sc_in.grad[2:]))

        results[transport] = (
            out.detach(),
            x_in.grad.detach(),
            sc_in.grad.detach(),
            routed.inner_experts.w1_EDF.grad.detach(),
            routed.inner_experts.w2_EFD.grad.detach(),
        )

    roe_res = results["ring_of_experts"]
    ra2a_res = results["ragged_all_to_all"]
    for roe_t, ra2a_t in zip(roe_res, ra2a_res, strict=True):
        torch.testing.assert_close(roe_t, ra2a_t, rtol=1e-5, atol=1e-5)


class EpCapacityForcedOverflowTest(parameterized.TestCase):

    @parameterized.parameters(False, True)
    def test_ep_capacity_factor_forced_overflow_roe_matches_ragged_a2a(
        self,
        scale_before_w2,
    ):
        distributed.run_distributed(
            4,
            device_type.AcceleratorDeviceType.CPU,
            _run_ep_capacity_forced_overflow,
            scale_before_w2,
        )


if __name__ == "__main__":
    mp.set_start_method("spawn")  # pyrefly: ignore[missing-attribute]
    absltest.main()
