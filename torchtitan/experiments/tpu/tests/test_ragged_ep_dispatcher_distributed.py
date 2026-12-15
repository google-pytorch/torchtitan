"""Tests for the ragged all-to-all EP transport of TpuAllToAllTokenDispatcher.

The multi-process tests run EP=2 and EP=4 on CPU (gloo), where the exchange
uses the slow eager reference built from all-gathers, and compare against the
EP=1 local path run on the whole batch.
"""

from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from absl.testing import absltest
from absl.testing import parameterized
from torch.distributed.device_mesh import init_device_mesh
from torch.fx.experimental.proxy_tensor import make_fx

from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
    run_traced,
)
from torchtitan.experiments.tpu.components import token_dispatcher
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
)
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.distributed import distributed
from torchtitan.models.common.moe import GroupedExperts


class _FakeEpMesh:
    def __init__(self, size: int):
        self._size = size

    def size(self):
        return self._size


class _RankHolder(torch.nn.Module):
    """Stands in for the TpuRoutedExperts that owns the EP rank buffer."""

    def __init__(self, rank: int, device=None):
        super().__init__()
        self.register_buffer(
            "_ep_local_rank", torch.tensor([rank], dtype=torch.long, device=device)
        )


def _test_ep_ragged_all_to_all(device, rank, world_size, ep_size, mode):
    del ep_size  # == world_size
    bsz, seq_len, num_experts, top_k, dim = 2, 5, 8, 2, 16
    total_tokens = bsz * seq_len * world_size
    torch.manual_seed(42)
    global_x = torch.randn(total_tokens, dim, requires_grad=True, device=device)
    global_scores = torch.rand(
        total_tokens, top_k, requires_grad=True, device=device
    )
    if mode == "skewed":
        # Every route goes to the first two experts (both on rank 0).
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

    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=num_experts, top_k=top_k, ep_transport="ragged_all_to_all"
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

    global_counts = torch.bincount(
        global_expert_ids.reshape(-1), minlength=num_experts
    )
    local_e = num_experts // world_size
    torch.testing.assert_close(
        num_global_tokens_e,
        global_counts[rank * local_e : (rank + 1) * local_e].to(torch.int32),
    )

    # Rows past the routed count are stale in a real receive buffer; make them
    # NaN so any read of them shows up in the outputs or gradients.
    total_valid = int(num_global_tokens_e.sum().item())
    routed_input_mod = routed_input.clone()
    if total_valid < routed_input_mod.shape[0]:
        routed_input_mod.data[total_valid:] = float("nan")
    routed_input_mod.requires_grad_()
    combined = dispatcher.combine(routed_input_mod * 2.0, metadata, local_x)

    torch.manual_seed(100 + rank)
    local_grad_out = torch.randn_like(combined)
    combined.backward(local_grad_out)

    # Reference: the EP=1 local path on the whole batch.
    ref_x = global_x.clone().detach().requires_grad_()
    ref_scores = global_scores.clone().detach().requires_grad_()
    ref_dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=num_experts, top_k=top_k
    ).build()
    ref_routed, _, ref_metadata = ref_dispatcher.dispatch(
        ref_x, ref_scores, global_expert_ids, global_counts
    )
    ref_combined = ref_dispatcher.combine(ref_routed * 2.0, ref_metadata, ref_x)
    global_grad_out = torch.zeros_like(ref_combined)
    global_grad_out[local_start:local_end] = local_grad_out
    dist.all_reduce(global_grad_out)
    ref_combined.backward(global_grad_out)

    torch.testing.assert_close(combined, ref_combined[local_start:local_end])
    torch.testing.assert_close(local_x.grad, ref_x.grad[local_start:local_end])
    torch.testing.assert_close(
        local_scores.grad, ref_scores.grad[local_start:local_end]
    )


_zero_or_empty_receive_buffer = token_dispatcher._receive_buffer


def _nan_receive_buffer(src, output_rows, uninitialized):
    """``_receive_buffer`` with the uninitialized buffers filled with NaN.

    Shows that nothing reads their unwritten rows (on any device).
    """
    if not uninitialized:
        return _zero_or_empty_receive_buffer(src, output_rows, uninitialized)
    return src.new_full((output_rows, *src.shape[1:]), float("nan"))


def _run_ragged_ep_step(
    device, rank, world_size, mode, capacity_factor, *, uninitialized, poison,
    tokens_3d=False,
):
    """One ragged EP dispatch, row-wise stand-in experts, combine, backward."""
    bsz, seq_len, num_experts, top_k, dim = 2, 5, 8, 2, 16
    tokens = bsz * seq_len
    torch.manual_seed(42 + rank)
    x = torch.randn(tokens, dim, device=device).requires_grad_()
    scores = torch.rand(tokens, top_k, device=device).requires_grad_()
    if mode == "skewed":
        expert_ids = torch.randint(0, 2, (tokens, top_k), device=device)
    else:
        expert_ids = torch.randint(0, num_experts, (tokens, top_k), device=device)
    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=num_experts,
        top_k=top_k,
        ep_transport="ragged_all_to_all",
        ep_capacity_factor=capacity_factor,
        ragged_uninitialized_buffers=uninitialized,
        ragged_3d_tokens=tokens_3d,
    ).build()
    dispatcher.ep_mesh = init_device_mesh(
        device.type, (world_size,), mesh_dim_names=("ep",)
    )
    # The dispatcher holds its rank owner by weakref: keep it alive.
    holder = _RankHolder(rank, device)
    dispatcher.bind_ep_rank_holder(holder)
    counts = torch.bincount(expert_ids.reshape(-1), minlength=num_experts)
    receive_buffer = (
        _nan_receive_buffer if poison else token_dispatcher._receive_buffer
    )
    with mock.patch.object(token_dispatcher, "_receive_buffer", receive_buffer):
        routed, counts_e, metadata = dispatcher.dispatch(
            x, scores, expert_ids, counts
        )
        # Row-wise, like the SwiGLU and routing-weight products on the buffer.
        combined = dispatcher.combine(
            torch.nn.functional.silu(routed) * 2.0, metadata, x
        )
        torch.manual_seed(100 + rank)
        combined.backward(torch.randn_like(combined))
    valid = int(counts_e.sum().item())
    return combined, x.grad, scores.grad, routed.detach(), valid, metadata


def _test_poisoned_receive_rows_match_zero_fill(
    device, rank, world_size, ep_size, mode, capacity_factor
):
    del ep_size  # == world_size
    zero = _run_ragged_ep_step(
        device, rank, world_size, mode, capacity_factor,
        uninitialized=False, poison=True,
    )
    poisoned = _run_ragged_ep_step(
        device, rank, world_size, mode, capacity_factor,
        uninitialized=True, poison=True,
    )
    zero_combined, zero_dx, zero_ds, zero_routed, valid, metadata = zero
    combined, dx, ds, routed, poisoned_valid, _ = poisoned
    assert valid == poisoned_valid
    # The poison reached the unwritten rows of the expert buffer...
    assert not torch.isnan(zero_routed).any()
    if valid < routed.shape[0]:
        assert torch.isnan(routed[valid:]).all()
    torch.testing.assert_close(routed[:valid], zero_routed[:valid], rtol=0, atol=0)
    # ...and nothing read them: bit-identical outputs and gradients.
    torch.testing.assert_close(combined, zero_combined, rtol=0, atol=0)
    torch.testing.assert_close(dx, zero_dx, rtol=0, atol=0)
    torch.testing.assert_close(ds, zero_ds, rtol=0, atol=0)
    assert metadata.is_capped == (capacity_factor is not None)


def _test_3d_tokens_match_2d(device, rank, world_size, ep_size, mode, poison):
    del ep_size  # == world_size
    flat = _run_ragged_ep_step(
        device, rank, world_size, mode, None,
        uninitialized=False, poison=False, tokens_3d=False,
    )
    tiled = _run_ragged_ep_step(
        device, rank, world_size, mode, None,
        uninitialized=poison, poison=poison, tokens_3d=True,
    )
    flat_combined, flat_dx, flat_ds, flat_routed, flat_valid, flat_meta = flat
    combined, dx, ds, routed, padded_valid, meta = tiled
    assert flat_meta.ragged_tile_rows == 1 and meta.ragged_tile_rows == 8
    # Every (source rank, local expert) segment is padded to 8 rows.
    assert (meta.disp_recv_sizes % 8 == 0).all()
    assert (meta.disp_send_sizes % 8 == 0).all()
    assert int(meta.valid_count) == flat_valid <= padded_valid
    assert routed.shape[0] % 8 == 0 and meta.routed_rows % 8 == 0
    # The padded expert buffer holds the same rows plus zero rows. It is laid
    # out expert-major, then by source rank; every (expert, source) segment
    # is padded on its own.
    sizes_flat = flat_meta.disp_recv_sizes.view(world_size, -1)
    sizes_tiled = meta.disp_recv_sizes.view(world_size, -1)
    f = t = 0
    for expert in range(sizes_flat.shape[1]):
        for src in range(world_size):
            n_flat = int(sizes_flat[src, expert])
            n_tiled = int(sizes_tiled[src, expert])
            assert n_tiled == -(-n_flat // 8) * 8
            torch.testing.assert_close(
                routed[t : t + n_flat], flat_routed[f : f + n_flat],
                rtol=0, atol=0,
            )
            assert not routed[t + n_flat : t + n_tiled].any()
            f += n_flat
            t += n_tiled
    # Same outputs and gradients, bit for bit.
    torch.testing.assert_close(combined, flat_combined, rtol=0, atol=0)
    torch.testing.assert_close(dx, flat_dx, rtol=0, atol=0)
    torch.testing.assert_close(ds, flat_ds, rtol=0, atol=0)


def _test_quantized_ragged_keeps_float8_rows(
    device, rank, world_size, mode, capacity_factor
):
    """``ep_quantize_ragged_all_to_all`` sends float8_e4m3fn rows.

    The quantized dispatch must deliver, next to a storage-free routed
    carrier, the e4m3 rows and scales of the rows the BF16 dispatch delivers
    (same routing, same receive layout), with zero rows nobody sends, and the
    same combine output, token gradients, and routing-score gradients.
    """
    from torchtitan.experiments.tpu.kernels.fp8_expert_segment_matmul import (
        quantize_tokens_rowwise,
    )

    tokens, num_experts, top_k, dim = 10, 8, 2, 16
    torch.manual_seed(42 + rank)
    x = torch.randn(tokens, dim, device=device).to(torch.bfloat16)
    scores = torch.rand(tokens, top_k, device=device)
    if mode == "skewed":
        expert_ids = torch.randint(0, 2, (tokens, top_k), device=device)
    else:
        expert_ids = torch.randint(0, num_experts, (tokens, top_k), device=device)
    counts = torch.bincount(expert_ids.reshape(-1), minlength=num_experts)
    torch.manual_seed(100 + rank)
    grad_out = torch.randn(tokens, dim, device=device).to(torch.bfloat16)
    torch.manual_seed(200 + rank)
    fake_expert_scale = torch.randn(
        world_size * tokens * top_k, dim, device=device
    ).to(torch.bfloat16)

    def run(quantize):
        dispatcher = TpuAllToAllTokenDispatcher.Config(
            num_experts=num_experts,
            top_k=top_k,
            ep_transport="ragged_all_to_all",
            ep_capacity_factor=capacity_factor,
            ep_quantize_ragged_all_to_all=quantize,
        ).build()
        dispatcher.ep_mesh = init_device_mesh(
            device.type, (world_size,), mesh_dim_names=("ep",)
        )
        holder = _RankHolder(rank, device)
        dispatcher.bind_ep_rank_holder(holder)
        x_in = x.clone().requires_grad_()
        scores_in = scores.clone().requires_grad_()
        routed, counts_e, metadata = dispatcher.dispatch(
            x_in, scores_in, expert_ids, counts
        )
        # Same forward values for combine (so score gradients are non-zero and
        # directly comparable) while keeping the identity gradient into routed.
        fake_out = fake_expert_scale[: routed.shape[0]]
        expert_out = (routed - routed.detach()) + fake_out
        combined = dispatcher.combine(expert_out, metadata, x_in)
        combined.backward(grad_out)
        return routed, counts_e, metadata, combined, x_in.grad, scores_in.grad

    ref_routed, ref_counts, _, ref_combined, ref_dx, ref_ds = run(False)
    routed, counts_e, metadata, combined, dx, ds = run(True)
    torch.testing.assert_close(counts_e, ref_counts, rtol=0, atol=0)
    assert routed.shape == ref_routed.shape, (routed.shape, ref_routed.shape)
    assert routed.stride() == (0, 0), routed.stride()
    rows_q, rows_scale = metadata.lhs_q_RD, metadata.lhs_scale_R
    assert rows_q.dtype == torch.float8_e4m3fn, rows_q.dtype
    assert rows_q.shape == ref_routed.shape
    valid = int(counts_e.sum().item())
    want_q, want_scale = quantize_tokens_rowwise(ref_routed[:valid])
    q_bytes = rows_q.view(torch.uint8)
    assert torch.equal(q_bytes[:valid], want_q.view(torch.uint8))
    torch.testing.assert_close(
        rows_scale[:valid, 0], want_scale, rtol=0, atol=0
    )
    assert bool((q_bytes[valid:] == 0).all())
    assert bool((rows_scale[valid:] == 0).all())
    torch.testing.assert_close(combined, ref_combined, rtol=0, atol=0)
    torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0)
    torch.testing.assert_close(ds, ref_ds, rtol=0, atol=0)


class RaggedEpDispatcherDistributedTest(parameterized.TestCase):

    @parameterized.parameters(
        (2, "random"), (2, "skewed"), (2, "empty"), (4, "random"), (4, "skewed")
    )
    def test_ragged_ep_matches_ep1(self, ep_size, mode):
        distributed.run_distributed(
            ep_size,
            device_type.AcceleratorDeviceType.CPU,
            _test_ep_ragged_all_to_all,
            ep_size,
            mode,
        )

    @parameterized.parameters(
        (2, "random", None), (2, "skewed", None), (4, "random", None),
        (2, "skewed", 1.0),
    )
    def test_quantized_ragged_keeps_float8_rows(
        self, ep_size, mode, capacity_factor
    ):
        distributed.run_distributed(
            ep_size,
            device_type.AcceleratorDeviceType.CPU,
            _test_quantized_ragged_keeps_float8_rows,
            mode,
            capacity_factor,
        )

    def test_quantized_ragged_rejects_3d_tokens(self):
        dispatcher = TpuAllToAllTokenDispatcher.Config(
            num_experts=8,
            top_k=2,
            ep_transport="ragged_all_to_all",
            ragged_3d_tokens=True,
            ep_quantize_ragged_all_to_all=True,
        ).build()
        dispatcher.ep_mesh = _FakeEpMesh(2)
        holder = _RankHolder(0)
        dispatcher.bind_ep_rank_holder(holder)
        x = torch.randn(4, 128)
        ids = torch.randint(0, 8, (4, 2))
        with self.assertRaisesRegex(NotImplementedError, "ragged_3d_tokens"):
            dispatcher.dispatch(
                x, torch.rand(4, 2), ids, torch.bincount(ids.reshape(-1), minlength=8)
            )

    def test_config_rejects_unknown_transport(self):
        with self.assertRaisesRegex(ValueError, "ep_transport must be"):
            TpuAllToAllTokenDispatcher.Config(
                num_experts=8, top_k=2, ep_transport="invalid"
            ).build()

    @parameterized.parameters(
        (2, "random", None),
        (2, "skewed", None),
        (4, "random", None),
        (4, "skewed", None),
        # Capped: dropped routes leave combine-output rows unwritten, which must
        # stay zero; only the expert buffer may be uninitialized.
        (2, "skewed", 1.0),
        (4, "skewed", 1.5),
    )
    def test_poisoned_receive_rows_match_zero_fill(
        self, ep_size, mode, capacity_factor
    ):
        distributed.run_distributed(
            ep_size,
            device_type.AcceleratorDeviceType.CPU,
            _test_poisoned_receive_rows_match_zero_fill,
            ep_size,
            mode,
            capacity_factor,
        )

    @parameterized.parameters(
        (2, "random", False),
        (2, "skewed", False),
        (2, "random", True),
        (4, "random", True),
        (4, "skewed", True),
    )
    def test_3d_tokens_match_2d(self, ep_size, mode, poison):
        distributed.run_distributed(
            ep_size,
            device_type.AcceleratorDeviceType.CPU,
            _test_3d_tokens_match_2d,
            ep_size,
            mode,
            poison,
        )


class RaggedTokens3dTest(parameterized.TestCase):

    def test_padding_maps_round_trip(self):
        counts = torch.tensor([3, 0, 9, 8], dtype=torch.int32)
        rows = int(counts.sum())
        padded_rows = token_dispatcher._tile_padded_rows(rows, 4, 8)
        self.assertEqual(padded_rows, 48)  # 20 + 7 * 4 = 48, a multiple of 8
        pos, src = token_dispatcher._tile_padding_maps(counts, rows, padded_rows, 8)
        # Expert segments start at 0, 8, 8, 24 (padded sizes 8, 0, 16, 8).
        expected_pos = [0, 1, 2] + list(range(8, 17)) + list(range(24, 32))
        self.assertEqual(pos.tolist(), expected_pos)
        self.assertEqual(src[pos].tolist(), list(range(rows)))
        self.assertEqual(int((src == rows).sum()), padded_rows - rows)
        x = torch.randn(rows, 3)
        padded = token_dispatcher._PadRows.apply(x, src, pos)
        self.assertEqual(padded.shape, (padded_rows, 3))
        self.assertFalse(padded[src == rows].any())
        torch.testing.assert_close(
            token_dispatcher._UnpadRows.apply(padded, pos, src), x
        )

    def test_pad_and_unpad_are_adjoint(self):
        counts = torch.tensor([5, 2, 0, 11], dtype=torch.int32)
        rows = int(counts.sum())
        padded_rows = token_dispatcher._tile_padded_rows(rows, 4, 8)
        pos, src = token_dispatcher._tile_padding_maps(counts, rows, padded_rows, 8)
        x = torch.randn(rows, 4, dtype=torch.float64, requires_grad=True)
        y = torch.randn(padded_rows, 4, dtype=torch.float64, requires_grad=True)
        torch.autograd.gradcheck(
            lambda t: token_dispatcher._PadRows.apply(t, src, pos), (x,)
        )
        torch.autograd.gradcheck(
            lambda t: token_dispatcher._UnpadRows.apply(t, pos, src), (y,)
        )

    def test_auto_is_off_on_cpu_and_true_rejects_a_capped_buffer(self):
        x = torch.randn(4, 128)
        auto = TpuAllToAllTokenDispatcher.Config(
            num_experts=2, top_k=1, ep_transport="ragged_all_to_all"
        ).build()
        self.assertEqual(auto._ragged_tile_rows(x, False, 4), 1)
        forced = TpuAllToAllTokenDispatcher.Config(
            num_experts=2,
            top_k=1,
            ep_transport="ragged_all_to_all",
            ragged_3d_tokens=True,
        ).build()
        # True ignores the padding limit (2 experts pad up to 14 of 4 rows).
        self.assertEqual(forced._ragged_tile_rows(x, False, 4), 8)
        with self.assertRaisesRegex(NotImplementedError, "dropless"):
            forced._ragged_tile_rows(x, True, 4)

    @parameterized.named_parameters(
        # DeepSeek-V3 EP 16 scan: 256 experts, 2048 tokens x top-8 per chunk.
        ("deepseek_v3", 16384, 256, True),
        # Qwen3.5-397B EP 16 scan: 512 experts, 1024 tokens x top-10 per chunk.
        ("qwen3_5_397b", 10240, 512, False),
        ("at_the_limit", 7 * 64 * 8, 64, True),
        ("just_over_the_limit", 7 * 64 * 8 - 1, 64, False),
    )
    def test_auto_padding_limit(self, num_rows, num_experts, expected):
        self.assertEqual(
            token_dispatcher._ragged_3d_padding_fits(num_rows, num_experts),
            expected,
        )


class UninitializedReceiveRowsTest(parameterized.TestCase):

    @parameterized.named_parameters(
        ("dropless", True, False, (True, True)),
        ("capped", True, True, (True, False)),
        ("off", False, False, (False, False)),
    )
    def test_buffers_skipping_the_fill(self, enabled, is_capped, expected):
        dispatcher = TpuAllToAllTokenDispatcher.Config(
            num_experts=2,
            top_k=1,
            ep_transport="ragged_all_to_all",
            ragged_uninitialized_buffers=enabled,
        ).build()
        self.assertEqual(
            dispatcher._uninitialized_receive_rows(is_capped), expected
        )

    def test_off_tpu_the_uninitialized_buffer_is_zeros(self):
        out = token_dispatcher._receive_buffer(
            torch.ones(3, 4, dtype=torch.bfloat16), 5, uninitialized=True
        )
        torch.testing.assert_close(out, torch.zeros(5, 4, dtype=torch.bfloat16))

    @parameterized.named_parameters(
        ("pallas_bf16", True, False, True),
        ("not_pallas", False, False, False),
        ("pallas_fp8", True, True, False),
    )
    def test_parallelize_keeps_the_fill_for_experts_reading_every_row(
        self, use_pallas, use_fp8, expected
    ):
        routed = TpuRoutedExperts.Config(
            inner_experts=GroupedExperts.Config(dim=4, hidden_dim=4, num_experts=2),
            token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                num_experts=2, top_k=1, ep_transport="ragged_all_to_all"
            ),
        ).build()
        routed.inner_experts.use_pallas_grouped_mm = use_pallas
        routed.inner_experts.use_fp8_grouped_mm = use_fp8
        mesh = mock.Mock()
        mesh.device_type = "cpu"
        mesh.get_local_rank.return_value = 0
        parallel_dims = mock.Mock()
        parallel_dims.get_optional_mesh.return_value = mesh
        routed.parallelize(parallel_dims)
        self.assertEqual(
            routed.token_dispatcher.ragged_uninitialized_buffers, expected
        )


def _ragged_dispatcher_with_fake_mesh():
    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=2, top_k=1, ep_transport="ragged_all_to_all"
    ).build()
    ep_mesh = mock.Mock()
    ep_mesh.size.return_value = 2
    dispatcher.ep_mesh = ep_mesh
    return dispatcher


def _inputs():
    return (
        torch.randn(2, 4),
        torch.randn(2, 1),
        torch.zeros(2, 1, dtype=torch.long),
        torch.tensor([2, 0]),
    )


class RaggedDispatcherRankOwnerTest(parameterized.TestCase):

    def test_tracing_off_tpu_raises_instead_of_returning_zeros(self):
        dispatcher = _ragged_dispatcher_with_fake_mesh()
        dispatcher._gather_expert_counts = mock.Mock(return_value=torch.zeros(2, 2))
        holder = _RankHolder(0)
        dispatcher.bind_ep_rank_holder(holder)

        def dispatch(x, scores, ids, counts):
            return dispatcher.dispatch(x, scores, ids, counts)

        with self.assertRaises(NotImplementedError):
            make_fx(dispatch)(*_inputs())

    def test_dispatch_without_a_rank_owner_raises(self):
        dispatcher = _ragged_dispatcher_with_fake_mesh()
        with self.assertRaisesRegex(RuntimeError, "bound to a"):
            dispatcher.dispatch(*_inputs())


def _traceable_dispatcher():
    """A fake-mesh dispatcher with local stand-ins for its two collectives."""
    dispatcher = _ragged_dispatcher_with_fake_mesh()
    dispatcher.ep_mesh.get_local_rank.return_value = 0

    def gather_counts(local_counts_E, pg, ep_size):
        # This rank's counts, then the reverse as the other rank's.
        del pg, ep_size
        return torch.cat([local_counts_E, local_counts_E.flip(0)])

    dispatcher._gather_expert_counts = mock.Mock(side_effect=gather_counts)
    dispatcher._ragged_all_to_all = mock.Mock(
        side_effect=lambda operand, rows, *_, **__: operand.new_zeros(
            rows, operand.shape[1]
        )
    )
    return dispatcher


class RaggedDispatcherTracingTest(parameterized.TestCase):

    @parameterized.named_parameters(
        ("missing", None, "real"),
        ("other_device", torch.zeros(1, dtype=torch.long, device="meta"), "real"),
        ("not_a_graph_input", torch.zeros(1, dtype=torch.long), "fake"),
    )
    def test_tracing_without_a_usable_rank_buffer_raises(
        self, rank_buffer, tracing_mode
    ):
        # Falling back to a constant would bake this rank's index into the graph.
        dispatcher = _traceable_dispatcher()
        owner = torch.nn.Module()
        if rank_buffer is not None:
            owner.register_buffer("_ep_local_rank", rank_buffer, persistent=False)
        dispatcher.bind_ep_rank_holder(owner)

        def dispatch(x, scores, ids, counts):
            return dispatcher.dispatch(x, scores, ids, counts)

        with self.assertRaisesRegex(RuntimeError, "_ep_local_rank"):
            make_fx(dispatch, tracing_mode=tracing_mode)(*_inputs())

    def test_graph_trainer_trace_reads_the_rank_from_the_owner_buffer(self):
        # TpuGraphTrainer's tracer makes module buffers graph inputs, so one traced
        # program computes each rank's offsets from that rank's own buffer.
        dispatcher = _traceable_dispatcher()
        owner = _RankHolder(0)
        dispatcher.bind_ep_rank_holder(owner)

        def send_sizes(x, scores, ids, counts):
            return dispatcher.dispatch(x, scores, ids, counts)[2].disp_send_sizes

        traced = minimal_fx_tracer(send_sizes, module=owner)(*_inputs())
        run = run_traced(traced, module=owner)
        torch.testing.assert_close(
            run(*_inputs()), torch.tensor([2, 0], dtype=torch.int32)
        )
        owner._ep_local_rank.fill_(1)
        torch.testing.assert_close(
            run(*_inputs()), torch.tensor([0, 2], dtype=torch.int32)
        )

    def test_eager_dispatch_without_a_rank_buffer_uses_the_mesh_rank(self):
        # Eagerly the index is data, not part of a graph, so the mesh's rank works.
        dispatcher = _ragged_dispatcher_with_fake_mesh()
        dispatcher.ep_mesh.get_local_rank.return_value = 1
        owner = torch.nn.Module()
        dispatcher.bind_ep_rank_holder(owner)
        torch.testing.assert_close(
            dispatcher._get_ep_local_rank_tensor(torch.randn(2, 4)),
            torch.tensor([1]),
        )

    @parameterized.parameters(
        (True, "ragged_all_to_all", True),
        (True, "all_to_all", False),
        (False, "ragged_all_to_all", False),
    )
    def test_parallelize_registers_the_rank_buffer_only_for_ragged_ep(
        self, has_ep, ep_transport, registers
    ):
        routed = TpuRoutedExperts.Config(
            inner_experts=GroupedExperts.Config(dim=4, hidden_dim=4, num_experts=2),
            token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                num_experts=2, top_k=1, ep_transport=ep_transport
            ),
        ).build()
        mesh = mock.Mock()
        mesh.device_type = "cpu"
        mesh.get_local_rank.return_value = 0
        parallel_dims = mock.Mock()
        parallel_dims.get_optional_mesh.return_value = mesh if has_ep else None
        routed.parallelize(parallel_dims)
        assert ("_ep_local_rank" in dict(routed.named_buffers())) == registers


if __name__ == "__main__":
    mp.set_start_method("spawn")  # pyrefly: ignore[missing-attribute]
    absltest.main()
