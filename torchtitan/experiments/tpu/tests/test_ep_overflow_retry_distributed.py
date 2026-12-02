"""Tests for ``ep_overflow_retry`` and for excluding padding from EP routing.

``ep_overflow_retry``: ``TpuGraphTrainer`` re-runs every micro-batch that
dropped an EP route on any rank with a dropless program and keeps only that
run's gradients. The multi-process CPU (gloo) tests drive the trainer's retry
and gradient accumulation with an eager forward / backward in place of the
traced step, on ``ReferenceRoETokenDispatcher`` (production capacity and
dropped-route logic, pure-PyTorch Ring-of-Experts kernels), and compare against
a dropless model.

Padding: the router gives padding tokens (``token_mask`` False) zero weight and
the id ``num_experts + 1``; they must take no expert-buffer slot on either
transport and leave the real tokens' outputs and gradients unchanged.
"""

import types

from absl.testing import absltest
from absl.testing import parameterized
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
    collect_ep_drop_stat_tensors,
    configure_ep_drop_stats,
    ep_dropless_context,
    ep_overflow_retry_requested,
)
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.distributed import distributed
from torchtitan.experiments.tpu.testing.roe_reference import ReferenceRoETokenDispatcher
from torchtitan.experiments.tpu.tests.test_roe_ep_dispatcher_distributed import (
    _RaggedSwiGLUExperts,
)
from torchtitan.models.common.moe import GroupedExperts, _tokens_per_expert

_NUM_EXPERTS, _TOP_K, _DIM, _HIDDEN = 8, 2, 8, 12


class _ScaledMoE(torch.nn.Module):
    """A learnable input scale in front of EP routed experts.

    The scale's gradient flows back through dispatch and combine, so it checks
    the token-side gradients as well as the expert weights'.
    """

    def __init__(self, routed: TpuRoutedExperts):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(_DIM))
        self.routed = routed

    def forward(self, x, scores, ids):
        counts = _tokens_per_expert(ids, _NUM_EXPERTS)
        return self.routed(x * self.scale, scores, ids, counts)


def _build_model(device, rank, world_size, capacity_factor, retry, transport):
    torch.manual_seed(123)
    local_e = _NUM_EXPERTS // world_size
    w1 = 0.2 * torch.randn(_NUM_EXPERTS, _DIM, _HIDDEN, device=device)
    w3 = 0.2 * torch.randn(_NUM_EXPERTS, _DIM, _HIDDEN, device=device)
    w2 = 0.2 * torch.randn(_NUM_EXPERTS, _HIDDEN, _DIM, device=device)
    routed = TpuRoutedExperts.Config(
        inner_experts=GroupedExperts.Config(
            dim=_DIM, hidden_dim=_HIDDEN, num_experts=local_e
        ),
        token_dispatcher=ReferenceRoETokenDispatcher.Config(
            num_experts=_NUM_EXPERTS,
            top_k=_TOP_K,
            ep_transport=transport,
            ep_capacity_factor=capacity_factor,
            ep_overflow_retry=retry,
        ),
    ).build()
    sl = slice(rank * local_e, (rank + 1) * local_e)
    routed.inner_experts = _RaggedSwiGLUExperts(
        w1[sl].clone(), w3[sl].clone(), w2[sl].clone()
    )
    routed.token_dispatcher.ep_mesh = init_device_mesh(
        device.type, (world_size,), mesh_dim_names=("ep",)
    )
    # What TpuRoutedExperts.parallelize does for the TPU transports.
    routed._ep_mesh = routed.token_dispatcher.ep_mesh
    routed.register_buffer(
        "_ep_local_rank",
        torch.tensor([rank], dtype=torch.long, device=device),
        persistent=False,
    )
    routed.token_dispatcher.bind_ep_rank_holder(routed)
    return _ScaledMoE(routed)


def _micro_batches(device, rank, world_size, tokens_per_rank):
    """Balanced, skewed, balanced, skewed micro-batches (this rank's share).

    Balanced: every expert gets the same number of routes, so each rank gets
    exactly ``T * top_k`` (capacity factor 1.0 drops nothing). Skewed: every
    route goes to rank 0's experts, which drops on rank 0 only; every rank
    must still re-run.
    """
    total = tokens_per_rank * world_size
    sl = slice(rank * tokens_per_rank, (rank + 1) * tokens_per_rank)
    mbs = []
    for i, skewed in enumerate((False, True, False, True)):
        gen = torch.Generator().manual_seed(1000 + i)
        x = torch.randn(total, _DIM, generator=gen)
        scores = 0.1 + torch.rand(total, _TOP_K, generator=gen)
        if skewed:
            ids = torch.randint(0, 2, (total, _TOP_K), generator=gen)
            ids[:, 1] = 1 - ids[:, 0]
        else:
            t = torch.arange(total).unsqueeze(1)
            ids = (t * _TOP_K + torch.arange(_TOP_K)) % _NUM_EXPERTS
        grad_out = torch.randn(total, _DIM, generator=gen)
        mbs.append(tuple(v[sl].to(device) for v in (x, scores, ids, grad_out)))
    return mbs


def _loss(model, mb):
    x, scores, ids, grad_out = mb
    return (model(x, scores, ids) * grad_out).sum()


def _make_retry_trainer(model, world_mesh):
    """A TpuGraphTrainer with only the state the retry path reads.

    ``_run_fx_forward_backward_step`` runs the step eagerly: forward, the
    drop stats a traced step returns, and explicit parameter gradients.
    """
    from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (  # pylint: disable=g-import-not-at-top
        TpuGraphTrainer,
    )

    trainer = object.__new__(TpuGraphTrainer)
    trainer.model_parts = [model]
    trainer.step = 1
    trainer._ep_overflow_retry = True
    trainer.ep_overflow_retries = 0
    trainer._ep_dropless_steps = {}
    trainer._ep_drop_stats_L2 = None
    capped_step = object()
    trainer._traced_step = capped_step
    trainer._graph_runner = None
    trainer.parallel_dims = types.SimpleNamespace(
        get_optional_mesh=lambda name: world_mesh if name == "loss" else None,
        ep_enabled=False,
    )
    trainer.dropless_traces = 0
    trainer.runs = []

    def run_step(model_, mb, _labels, _gvt, params, _extra):
        dispatcher = model_.routed.token_dispatcher
        if trainer._traced_step is None:
            # The first dropless run traces and compiles the dropless twin.
            assert dispatcher.force_dropless
            trainer.dropless_traces += 1
            trainer._traced_step = object()
        trainer.runs.append(
            (dispatcher.force_dropless, trainer._traced_step is capped_step)
        )
        loss = _loss(model_, mb)
        (stats_L2,) = collect_ep_drop_stat_tensors([model_])
        trainer._ep_drop_stats_L2 = stats_L2
        grads = [
            torch.zeros_like(p) if g is None else g
            for p, g in zip(
                params,
                torch.autograd.grad(loss, params, allow_unused=True),
                strict=True,
            )
        ]
        return loss.detach(), list(params), grads

    trainer._run_fx_forward_backward_step = run_step
    return trainer, capped_step


def _run_retry_matches_dropless(device, rank, world_size, transport):
    tokens_per_rank = 8
    mbs = _micro_batches(device, rank, world_size, tokens_per_rank)
    world_mesh = init_device_mesh(
        device.type, (world_size,), mesh_dim_names=("loss",)
    )

    # Dropless reference: plain gradient accumulation.
    ref = _build_model(device, rank, world_size, None, False, transport)
    ref_losses = []
    for mb in mbs:
        loss = _loss(ref, mb)
        loss.backward()
        ref_losses.append(loss.detach())

    # Capped, no retry: the skewed micro-batches drop routes on rank 0.
    drop = _build_model(device, rank, world_size, 1.0, False, transport)
    configure_ep_drop_stats([drop], True)
    dropped_per_mb = []
    for mb in mbs:
        _loss(drop, mb).backward()
        (stats_L2,) = collect_ep_drop_stat_tensors([drop])
        dropped = stats_L2[:, 0].sum().reshape(1).float()
        dist.all_reduce(dropped)
        dropped_per_mb.append(int(dropped.item()))
    assert dropped_per_mb[0] == 0 and dropped_per_mb[2] == 0, dropped_per_mb
    assert dropped_per_mb[1] > 0 and dropped_per_mb[3] > 0, dropped_per_mb
    assert not torch.allclose(drop.scale.grad, ref.scale.grad)

    # Capped with retry, through TpuGraphTrainer's retry and accumulation.
    model = _build_model(device, rank, world_size, 1.0, True, transport)
    assert ep_overflow_retry_requested([model])
    configure_ep_drop_stats([model], True)
    trainer, capped_step = _make_retry_trainer(model, world_mesh)
    params = [p for p in model.parameters() if p.requires_grad]
    losses = [
        trainer._make_fx_forward_backward_step(
            model, mb, None, None, params, {}
        )
        for mb in mbs
    ]

    # Skewed micro-batches re-ran dropless on every rank (rank 1 dropped
    # nothing itself); the twin was compiled once and the capped step kept.
    assert trainer.ep_overflow_retries == 2, trainer.ep_overflow_retries
    assert trainer.dropless_traces == 1, trainer.dropless_traces
    assert trainer._traced_step is capped_step
    assert trainer.runs == [
        (False, True),
        (False, True),
        (True, False),
        (False, True),
        (False, True),
        (True, False),
    ], trainer.runs
    assert not model.routed.token_dispatcher.force_dropless
    for loss, ref_loss in zip(losses, ref_losses, strict=True):
        torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-5)
    for (name, p), (_, ref_p) in zip(
        model.named_parameters(), ref.named_parameters(), strict=True
    ):
        torch.testing.assert_close(
            p.grad, ref_p.grad, rtol=1e-5, atol=1e-5, msg=name
        )


def _run_dropless_context(device, rank, world_size):
    model = _build_model(device, rank, world_size, 1.0, True, "ring_of_experts")
    configure_ep_drop_stats([model], True)
    mb = _micro_batches(device, rank, world_size, 8)[1]
    with ep_dropless_context([model]):
        assert model.routed.token_dispatcher.force_dropless
        assert model.routed.ep_capacity_bounded
        _loss(model, mb)
        (stats_L2,) = collect_ep_drop_stat_tensors([model])
        assert int(stats_L2[:, 0].sum()) == 0
    assert not model.routed.token_dispatcher.force_dropless
    _loss(model, mb)
    (stats_L2,) = collect_ep_drop_stat_tensors([model])
    dropped = stats_L2[:, 0].sum().reshape(1).float()
    dist.all_reduce(dropped)
    assert int(dropped.item()) > 0


def _run_padding_excluded(device, rank, world_size, transport):
    """Padding routes (id E + 1, weight 0) take no slot and change no output."""
    real, pad = 6, 10
    total_real = real * world_size
    gen = torch.Generator().manual_seed(7)
    x_real = torch.randn(total_real, _DIM, generator=gen)
    scores_real = 0.1 + torch.rand(total_real, _TOP_K, generator=gen)
    # Balanced real routes: each rank receives exactly real * top_k.
    t = torch.arange(total_real).unsqueeze(1)
    ids_real = (t * _TOP_K + torch.arange(_TOP_K)) % _NUM_EXPERTS
    grad_real = torch.randn(total_real, _DIM, generator=gen)
    sl = slice(rank * real, (rank + 1) * real)
    x_r, s_r, i_r, g_r = (
        v[sl].to(device) for v in (x_real, scores_real, ids_real, grad_real)
    )

    # Reference: real tokens only, dropless.
    ref = _build_model(device, rank, world_size, None, False, transport)
    ref_out = ref(x_r, s_r, i_r)
    (ref_out * g_r).sum().backward()

    # Real tokens plus padding: what the router emits for token_mask == False.
    x_p = torch.randn(pad, _DIM, generator=gen).to(device)
    x = torch.cat([x_r, x_p])
    scores = torch.cat([s_r, torch.zeros(pad, _TOP_K, device=device)])
    ids = torch.cat(
        [i_r, torch.full((pad, _TOP_K), _NUM_EXPERTS + 1, device=device)]
    )
    grad_out = torch.cat([g_r, torch.randn(pad, _DIM, device=device)])
    # The capacity is in multiples of all routes, padding included:
    # cap = (real + pad) * top_k * factor is exactly the real routes a rank
    # receives, so any slot a padding route took would drop a real one.
    factor = real / (real + pad)
    model = _build_model(device, rank, world_size, factor, False, transport)
    configure_ep_drop_stats([model], True)
    out = model(x, scores, ids)
    (out * grad_out).sum().backward()
    (stats_L2,) = collect_ep_drop_stat_tensors([model])
    dropped = stats_L2[:, 0].sum().reshape(1).float()
    dist.all_reduce(dropped)
    assert int(dropped.item()) == 0, int(dropped.item())

    torch.testing.assert_close(out[:real], ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        out[real:], torch.zeros_like(out[real:]), rtol=0, atol=0
    )
    for (name, p), (_, ref_p) in zip(
        model.named_parameters(), ref.named_parameters(), strict=True
    ):
        torch.testing.assert_close(
            p.grad, ref_p.grad, rtol=1e-5, atol=1e-5, msg=name
        )


class EpOverflowRetryTest(parameterized.TestCase):

    @parameterized.parameters(
        (2, "ring_of_experts"),
        (4, "ring_of_experts"),
        (2, "ragged_all_to_all"),
    )
    def test_retry_matches_dropless(self, ep_size, transport):
        distributed.run_distributed(
            ep_size,
            device_type.AcceleratorDeviceType.CPU,
            _run_retry_matches_dropless,
            transport,
        )

    def test_dropless_context(self):
        distributed.run_distributed(
            2, device_type.AcceleratorDeviceType.CPU, _run_dropless_context
        )

    def test_retry_requires_drop_mode(self):
        with self.assertRaisesRegex(ValueError, "ep_overflow_retry"):
            TpuAllToAllTokenDispatcher.Config(
                num_experts=_NUM_EXPERTS,
                top_k=_TOP_K,
                ep_capacity_factor=1.0,
                ep_overflow_mode="chunked",
                ep_overflow_retry=True,
            ).build()


class EpExcludePaddingTest(parameterized.TestCase):

    @parameterized.parameters(
        (2, "ring_of_experts"),
        (4, "ring_of_experts"),
        (2, "ragged_all_to_all"),
        (4, "ragged_all_to_all"),
    )
    def test_padding_takes_no_capacity(self, ep_size, transport):
        distributed.run_distributed(
            ep_size,
            device_type.AcceleratorDeviceType.CPU,
            _run_padding_excluded,
            transport,
        )


class RoeRoutingPaddingSentinelTest(absltest.TestCase):
    """The TPU Ring-of-Experts expert sort with padding ids (JAX on CPU)."""

    def test_padding_sorts_last_without_key_overflow(self):
        import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
        import numpy as np  # pylint: disable=g-import-not-at-top

        from torchtitan.experiments.tpu.kernels import ragged_gather_tc  # pylint: disable=g-import-not-at-top

        # 2**20 experts and 4096 slots: max_key = E - 1 fits the 32-bit packed
        # key (20 + 12 bits), but the padding id E + 1 needs 21 bits and, with
        # max_key = E - 1, wraps onto expert 1.
        num_experts = 1 << 20
        rng = np.random.default_rng(0)
        ids = rng.integers(0, num_experts, size=4096).astype(np.int32)
        ids[rng.random(4096) < 0.25] = num_experts + 1
        sorted_ids, order = ragged_gather_tc._sort_slots_by_expert(
            jnp.asarray(ids), num_experts
        )
        key = np.minimum(ids, num_experts)
        expected = np.argsort(key, kind="stable")
        np.testing.assert_array_equal(np.asarray(order), expected)
        np.testing.assert_array_equal(np.asarray(sorted_ids), key[expected])

    def test_window_routing_counts_no_padding(self):
        import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
        import numpy as np  # pylint: disable=g-import-not-at-top

        from torchtitan.experiments.tpu.kernels import ragged_gather_tc  # pylint: disable=g-import-not-at-top

        num_experts, ep_size, top_k, tokens = 8, 2, 2, 64
        rng = np.random.default_rng(1)
        ids = rng.integers(0, num_experts, size=(tokens, top_k)).astype(
            np.int32
        )
        pad = rng.random(tokens) < 0.5
        ids[pad] = num_experts + 1
        for rank in range(ep_size):
            local = (ids >= rank * 4) & (ids < (rank + 1) * 4)
            sizes, _, slots, start_count, *_ = (
                ragged_gather_tc._roe_window_routing_metadata(
                    jnp.asarray(ids.reshape(-1)),
                    jnp.asarray([rank], jnp.int32),
                    num_experts=num_experts,
                    ep_size=ep_size,
                    top_k=top_k,
                    num_out_tokens=tokens,
                    cap=tokens * top_k,
                    reduce_block_size=8,
                )
            )
            count = int(start_count[1])
            assert count == int(local.sum()), (count, int(local.sum()))
            np.testing.assert_array_equal(
                np.asarray(sizes),
                np.bincount(ids[local] - rank * 4, minlength=4),
            )
            # No padding token in this rank's window.
            assert not pad[np.asarray(slots)[:count] // top_k].any()


if __name__ == "__main__":
    mp.set_start_method("spawn")  # pyrefly: ignore[missing-attribute]
    absltest.main()
