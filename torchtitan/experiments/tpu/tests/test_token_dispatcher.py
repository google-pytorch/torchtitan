import dataclasses
import sys
import types
from unittest import mock

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
    run_traced,
)
from torchtitan.experiments.tpu.components.token_dispatcher import (
    RoEFp8TokenGather,
    TpuAllToAllTokenDispatcher,
    TpuLocalDispatchMetadata,
    TpuRaggedDispatchMetadata,
    TpuRoutedExperts,
    TpuTokenDispatcherConverter,
    _clone_repeated_tensors,
    _is_tracing,
    scale_route_weights,
    stable_grouped_reduce,
)
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.models.common.token_dispatcher import (
    AllToAllDispatchMetadata,
    AllToAllTokenDispatcher,
    LocalDispatchMetadata,
)


def test_scale_route_weights_matches_native_autograd():
    generator = torch.Generator().manual_seed(2468)
    routed = torch.randn(17, 11, dtype=torch.bfloat16, generator=generator)
    scores = torch.randn(17, dtype=torch.float32, generator=generator)
    grad_output = torch.randn(17, 11, dtype=torch.bfloat16, generator=generator)

    for routed_requires_grad, scores_require_grad in (
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    ):
        actual_routed = routed.detach().requires_grad_(routed_requires_grad)
        actual_scores = scores.detach().requires_grad_(scores_require_grad)
        actual = scale_route_weights(actual_routed, actual_scores)

        reference_routed = routed.detach().requires_grad_(routed_requires_grad)
        reference_scores = scores.detach().requires_grad_(scores_require_grad)
        reference = (
            reference_routed.float() * reference_scores.reshape(-1, 1)
        ).to(reference_routed.dtype)

        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        actual_inputs = tuple(
            value
            for value in (actual_routed, actual_scores)
            if value.requires_grad
        )
        if not actual_inputs:
            continue
        reference_inputs = tuple(
            value
            for value in (reference_routed, reference_scores)
            if value.requires_grad
        )
        actual_grads = torch.autograd.grad(actual, actual_inputs, grad_output)
        reference_grads = torch.autograd.grad(
            reference, reference_inputs, grad_output
        )
        for actual_grad, reference_grad in zip(
            actual_grads, reference_grads, strict=True
        ):
            torch.testing.assert_close(actual_grad, reference_grad, rtol=0, atol=0)


def test_scale_route_weights_validates_shapes():
    with pytest.raises(ValueError, match=r"routed\[N, D\] and scores\[N\]"):
        scale_route_weights(torch.ones(3), torch.ones(3))
    with pytest.raises(ValueError, match="row count must match"):
        scale_route_weights(torch.ones(3, 2), torch.ones(4))


def test_scale_route_weights_retains_native_dtype_fallback():
    routed = torch.randn(5, 3, dtype=torch.float32, requires_grad=True)
    scores = torch.randn(5, dtype=torch.float32, requires_grad=True)
    grad_output = torch.randn_like(routed)

    actual = scale_route_weights(routed, scores)
    expected = routed * scores.reshape(-1, 1)
    actual_grads = torch.autograd.grad(actual, (routed, scores), grad_output)
    expected_grads = torch.autograd.grad(expected, (routed, scores), grad_output)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual_grad, expected_grad in zip(
        actual_grads, expected_grads, strict=True
    ):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def test_scale_route_weights_traces_forward_and_backward():
    def step(routed, scores, grad_output):
        weighted = scale_route_weights(routed, scores)
        return torch.autograd.grad(
            weighted, (routed, scores), grad_output
        )

    generator = torch.Generator().manual_seed(9753)
    routed = torch.randn(
        17, 11, dtype=torch.bfloat16, generator=generator, requires_grad=True
    )
    scores = torch.randn(
        17, dtype=torch.float32, generator=generator, requires_grad=True
    )
    grad_output = torch.randn(17, 11, dtype=torch.bfloat16, generator=generator)
    expected = step(routed, scores, grad_output)
    traced = minimal_fx_tracer(step)(routed, scores, grad_output)
    actual = run_traced(traced)(routed, scores, grad_output)

    for actual_grad, expected_grad in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def test_local_reorder_matches_reference_forward_and_backward():
    generator = torch.Generator().manual_seed(1234)
    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=3, top_k=8
    ).build()
    x = torch.randn(5, 4, dtype=torch.bfloat16, generator=generator)
    x.requires_grad_()
    scores = torch.randn(5, 8, generator=generator, requires_grad=True)
    expert_ids = torch.randint(0, 3, (5, 8), generator=generator)
    grad_routed = torch.randn(40, 4, dtype=torch.bfloat16, generator=generator)
    grad_scores = torch.randn(40, generator=generator)

    actual_routed, actual_indices, actual_scores = dispatcher._local_reorder(
        x, scores, expert_ids
    )
    actual_grads = torch.autograd.grad(
        (actual_routed, actual_scores),
        (x, scores),
        (grad_routed, grad_scores),
    )

    reference_x = x.detach().requires_grad_()
    reference_scores = scores.detach().requires_grad_()
    permutation = torch.argsort(expert_ids.reshape(-1), stable=True)
    reference_indices = permutation // 8
    reference_routed = reference_x[reference_indices]
    reference_sorted_scores = reference_scores.reshape(-1)[permutation]
    reference_grads = torch.autograd.grad(
        (reference_routed, reference_sorted_scores),
        (reference_x, reference_scores),
        (grad_routed, grad_scores),
    )

    torch.testing.assert_close(actual_routed, reference_routed)
    torch.testing.assert_close(actual_indices, reference_indices)
    torch.testing.assert_close(actual_scores, reference_sorted_scores)
    torch.testing.assert_close(
        actual_grads[0], reference_grads[0], rtol=0.05, atol=0.125
    )
    torch.testing.assert_close(actual_grads[1], reference_grads[1])


def test_local_reorder_preserves_unused_gradients():
    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=2, top_k=2
    ).build()
    expert_ids = torch.tensor([[1, 0], [0, 1]])
    grad_routed = torch.tensor([[1.0], [0.0], [3.0], [0.0]])
    grad_scores = torch.tensor([1.0, 0.0, 3.0, 0.0])

    x = torch.tensor([[2.0], [4.0]], requires_grad=True)
    scores = torch.arange(4, dtype=torch.float32).reshape(2, 2).requires_grad_()
    routed, _, sorted_scores = dispatcher._local_reorder(x, scores, expert_ids)
    grad_x, grad_score_input = torch.autograd.grad(
        (routed, sorted_scores),
        (x, scores),
        (grad_routed, grad_scores),
    )
    permutation = torch.argsort(expert_ids.reshape(-1), stable=True)
    expected_x = torch.zeros_like(x).index_add(0, permutation // 2, grad_routed)
    expected_scores = torch.zeros_like(scores).reshape(-1)
    expected_scores[permutation] = grad_scores
    torch.testing.assert_close(grad_x, expected_x)
    torch.testing.assert_close(grad_score_input, expected_scores.reshape_as(scores))

    x = x.detach().requires_grad_()
    scores = scores.detach().requires_grad_()
    routed, _, _ = dispatcher._local_reorder(x, scores, expert_ids)
    routed_only = torch.autograd.grad(
        routed, (x, scores), grad_routed, allow_unused=True
    )
    assert routed_only[1] is None

    x = x.detach().requires_grad_()
    scores = scores.detach().requires_grad_()
    _, _, sorted_scores = dispatcher._local_reorder(x, scores, expert_ids)
    scores_only = torch.autograd.grad(
        sorted_scores, (x, scores), grad_scores, allow_unused=True
    )
    assert scores_only[0] is None


def test_local_combine_matches_standard_dispatcher():
    generator = torch.Generator().manual_seed(5678)
    actual_dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=3,
        top_k=2,
        fuse_route_score_backward=True,
    ).build()
    reference_dispatcher = AllToAllTokenDispatcher.Config(
        num_experts=3, top_k=2
    ).build()
    x = torch.randn(5, 4, dtype=torch.bfloat16, generator=generator)
    expert_ids = torch.randint(0, 3, (5, 2), generator=generator)
    counts = torch.bincount(expert_ids.reshape(-1), minlength=3)

    actual_scores = torch.randn(5, 2, generator=generator, requires_grad=True)
    reference_scores = actual_scores.detach().requires_grad_()
    _, _, actual_metadata = actual_dispatcher.dispatch(
        x, actual_scores, expert_ids, counts
    )
    _, _, reference_metadata = reference_dispatcher.dispatch(
        x, reference_scores, expert_ids, counts
    )

    actual_routed = torch.randn(
        10, 4, dtype=torch.bfloat16, generator=generator, requires_grad=True
    )
    reference_routed = actual_routed.detach().requires_grad_()
    actual = actual_dispatcher.combine(actual_routed, actual_metadata, x)
    reference = reference_dispatcher.combine(
        reference_routed, reference_metadata, x
    )
    grad_output = torch.randn(5, 4, dtype=torch.bfloat16, generator=generator)
    actual_grads = torch.autograd.grad(
        actual, (actual_routed, actual_scores), grad_output
    )
    reference_grads = torch.autograd.grad(
        reference, (reference_routed, reference_scores), grad_output
    )

    torch.testing.assert_close(actual, reference, rtol=0.05, atol=0.125)
    torch.testing.assert_close(
        actual_grads[0], reference_grads[0], rtol=0.05, atol=0.125
    )
    torch.testing.assert_close(actual_grads[1], reference_grads[1])


def test_scale_route_weights_zero_scores_mask_nan_rows():
    # Padded routes (padding_mask_T) have zero scores and uninitialized expert
    # rows.
    generator = torch.Generator().manual_seed(1357)
    routed = torch.randn(6, 5, dtype=torch.bfloat16, generator=generator)
    scores = torch.rand(6, dtype=torch.float32, generator=generator) + 0.1
    pad = torch.tensor([False, True, False, False, True, False])
    routed[pad] = float("nan")
    scores[pad] = 0.0
    routed.requires_grad_()
    scores.requires_grad_()
    grad_output = torch.randn(6, 5, dtype=torch.bfloat16, generator=generator)

    actual = scale_route_weights(routed, scores)
    grad_routed, grad_scores = torch.autograd.grad(
        actual, (routed, scores), grad_output
    )

    assert not actual.isnan().any()
    assert not grad_routed.isnan().any()
    assert not grad_scores.isnan().any()
    assert (actual[pad] == 0).all()
    assert (grad_routed[pad] == 0).all()
    assert (grad_scores[pad] == 0).all()
    real_routed = routed.detach()[~pad].requires_grad_()
    real_scores = scores.detach()[~pad].requires_grad_()
    reference = (real_routed.float() * real_scores.reshape(-1, 1)).to(
        torch.bfloat16
    )
    reference_grads = torch.autograd.grad(
        reference, (real_routed, real_scores), grad_output[~pad]
    )
    torch.testing.assert_close(actual[~pad], reference, rtol=0, atol=0)
    torch.testing.assert_close(grad_routed[~pad], reference_grads[0])
    torch.testing.assert_close(grad_scores[~pad], reference_grads[1])


def _local_dispatch_combine(dispatcher, x, scores, expert_ids):
    counts = torch.bincount(
        expert_ids.reshape(-1), minlength=dispatcher.num_experts + 2
    )[: dispatcher.num_experts]
    routed_input, _, metadata = dispatcher.dispatch(
        x, scores, expert_ids, counts
    )
    # Stand-in for the experts: any differentiable row-wise function.
    routed_output = (routed_input.float().sin() * 2).to(routed_input.dtype)
    return dispatcher.combine(routed_output, metadata, x), metadata


@pytest.mark.parametrize("reuse_inverse", [False, True])
@pytest.mark.parametrize("bf16_combine", [False, True])
def test_local_combine_options_match_default(reuse_inverse, bf16_combine):
    generator = torch.Generator().manual_seed(2025)
    x = torch.randn(7, 8, dtype=torch.bfloat16, generator=generator)
    scores = torch.rand(7, 2, generator=generator)
    expert_ids = torch.randint(0, 4, (7, 2), generator=generator)
    grad_output = torch.randn(7, 8, dtype=torch.bfloat16, generator=generator)

    def run(**options):
        dispatcher = TpuAllToAllTokenDispatcher.Config(
            num_experts=4, top_k=2, fuse_route_score_backward=True, **options
        ).build()
        x_in = x.detach().requires_grad_()
        scores_in = scores.detach().requires_grad_()
        out, metadata = _local_dispatch_combine(
            dispatcher, x_in, scores_in, expert_ids
        )
        grads = torch.autograd.grad(out, (x_in, scores_in), grad_output)
        return out, grads, metadata

    reference, reference_grads, reference_metadata = run()
    actual, actual_grads, actual_metadata = run(
        reuse_inverse_perm=reuse_inverse, bf16_combine=bf16_combine
    )

    # The default path keeps upstream's metadata and computes no inverse.
    assert not isinstance(reference_metadata, TpuLocalDispatchMetadata)
    assert isinstance(actual_metadata, LocalDispatchMetadata)
    if reuse_inverse:
        assert isinstance(actual_metadata, TpuLocalDispatchMetadata)
        torch.testing.assert_close(
            actual_metadata.inverse_permutation_N,
            torch.argsort(torch.argsort(expert_ids.reshape(-1), stable=True)),
        )
    else:
        assert not isinstance(actual_metadata, TpuLocalDispatchMetadata)
    # With top_k=2 the FP32 route sum is order-independent, so only the BF16
    # sum changes the result.
    tol = {"rtol": 0, "atol": 0}
    if bf16_combine:
        tol = {"rtol": 1.6e-2, "atol": 1e-2}
    torch.testing.assert_close(actual, reference, **tol)
    torch.testing.assert_close(actual_grads[0], reference_grads[0], **tol)
    torch.testing.assert_close(actual_grads[1], reference_grads[1], **tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_local_combine_reuse_inverse_top_k_8(dtype):
    # With top_k=8 (the 35B config), combine's argsort orders each token's
    # routes by expert id but the inverse permutation by top-k slot, so the FP32
    # route sum runs in a different order: equal up to FP32 rounding, not
    # bitwise.
    num_experts, top_k, num_tokens = 16, 8, 9
    generator = torch.Generator().manual_seed(2026)
    x = torch.randn(num_tokens, 8, generator=generator).to(dtype)
    scores = torch.rand(num_tokens, top_k, generator=generator)
    # Distinct expert ids per token, in descending router-score order like the
    # router's top-k (so slot order differs from expert-id order).
    expert_ids = torch.topk(
        torch.rand(num_tokens, num_experts, generator=generator), k=top_k
    ).indices
    grad_output = torch.randn(num_tokens, 8, generator=generator).to(dtype)

    def run(**options):
        dispatcher = TpuAllToAllTokenDispatcher.Config(
            num_experts=num_experts,
            top_k=top_k,
            fuse_route_score_backward=True,
            **options,
        ).build()
        x_in = x.detach().requires_grad_()
        scores_in = scores.detach().requires_grad_()
        out, metadata = _local_dispatch_combine(
            dispatcher, x_in, scores_in, expert_ids
        )
        grads = torch.autograd.grad(out, (x_in, scores_in), grad_output)
        return out, grads, metadata

    reference, reference_grads, _ = run()
    actual, actual_grads, metadata = run(reuse_inverse_perm=True)
    assert isinstance(metadata, TpuLocalDispatchMetadata)
    # FP32 tolerance on the FP32 sum; a BF16 output can additionally round the
    # FP32 sum to a neighboring BF16 value.
    tol = {"rtol": 1.3e-6, "atol": 1e-5}
    if dtype == torch.bfloat16:
        tol = {"rtol": 1.6e-2, "atol": 1e-2}
    torch.testing.assert_close(actual, reference, **tol)
    torch.testing.assert_close(actual_grads[0], reference_grads[0], **tol)
    torch.testing.assert_close(actual_grads[1], reference_grads[1], **tol)


def _has_fp32_values(fn, *args):
    graph = make_fx(fn)(*args).graph
    return any(
        getattr(node.meta.get("val"), "dtype", None) == torch.float32
        for node in graph.nodes
    )


def test_bf16_combine_reaches_reduce_and_reorder():
    # CPU BF16 sums accumulate internally in FP32, so check the traced graphs:
    # with bf16_combine neither the combine forward nor the local reorder's
    # token-gradient backward upcasts to FP32.
    src = torch.randn(6, 4, dtype=torch.bfloat16)
    index = torch.tensor([2, 0, 2, 1, 0, 1])
    for bf16_combine in (False, True):
        assert _has_fp32_values(
            lambda s, i: stable_grouped_reduce(
                s, i, top_k=2, bf16_combine=bf16_combine
            ),
            src,
            index,
        ) == (not bf16_combine)

    expert_ids = torch.tensor([[0, 1], [2, 0], [1, 2]])
    grad_routed = torch.randn(6, 4, dtype=torch.bfloat16)
    for bf16_combine in (False, True):
        dispatcher = TpuAllToAllTokenDispatcher.Config(
            num_experts=3, top_k=2, bf16_combine=bf16_combine
        ).build()

        def token_grad(x, g):
            x = x.detach().requires_grad_()
            routed, _, _ = dispatcher._local_reorder(
                x, torch.ones(3, 2, dtype=torch.bfloat16), expert_ids
            )
            return torch.autograd.grad(routed, (x,), g)[0]

        x = torch.randn(3, 4, dtype=torch.bfloat16)
        assert _has_fp32_values(token_grad, x, grad_routed) == (
            not bf16_combine
        )


def test_dispatch_options_override_sets_config():
    from torchtitan.config import apply_overrides
    from torchtitan.config.configurable import Configurable
    from torchtitan.config.override import OverrideConfig
    from torchtitan.experiments.tpu.components.router import (
        TpuTokenChoiceTopKRouter,
    )
    from torchtitan.experiments.tpu.components.token_dispatcher import (
        TPU_MOE_DISPATCH_OPTIONS_OVERRIDE,
        TPU_MOE_ROUTER_VPU_GATHER_BWD_OVERRIDE,
    )
    from torchtitan.models.common.activation import Sigmoid
    from torchtitan.models.common.linear import RouterGateLinear
    from torchtitan.models.common.moe import TokenChoiceTopKRouter

    @dataclasses.dataclass(kw_only=True, slots=True)
    class Root(Configurable.Config):
        dispatcher: TpuAllToAllTokenDispatcher.Config
        router: TokenChoiceTopKRouter.Config

    root = Root(
        dispatcher=TpuAllToAllTokenDispatcher.Config(num_experts=4, top_k=2),
        router=TokenChoiceTopKRouter.Config(
            num_experts=4,
            top_k=2,
            gate=RouterGateLinear.Config(in_features=8, out_features=4),
            score_func=Sigmoid.Config(),
        ),
    )
    apply_overrides(
        OverrideConfig(
            imports=[
                (
                    TPU_MOE_DISPATCH_OPTIONS_OVERRIDE,
                    {"reuse_inverse_perm": True, "bf16_combine": True},
                ),
                TPU_MOE_ROUTER_VPU_GATHER_BWD_OVERRIDE,
            ]
        ),
        root,
    )
    assert root.dispatcher.reuse_inverse_perm
    assert root.dispatcher.bf16_combine
    # The upstream router config becomes the TPU router's.
    assert isinstance(root.router, TpuTokenChoiceTopKRouter.Config)
    assert root.router.vpu_gather_bwd
    assert root.router.top_k == 2
    dispatcher = root.dispatcher.build()
    assert dispatcher.reuse_inverse_perm and dispatcher.bf16_combine
    router = root.router.build()
    assert isinstance(router, TpuTokenChoiceTopKRouter)
    assert router.vpu_gather_bwd

    # A TPU router config (from TpuRouterConverter) is updated in place of
    # being replaced again.
    apply_overrides(
        OverrideConfig(
            imports=[(TPU_MOE_ROUTER_VPU_GATHER_BWD_OVERRIDE, {"enabled": False})]
        ),
        root,
    )
    assert type(root.router) is TpuTokenChoiceTopKRouter.Config
    assert not root.router.vpu_gather_bwd


def test_router_one_hot_select_matches_gather():
    """``vpu_gather_fwd``'s one-hot forward and VPU backward equal ``gather``'s.

    Bitwise: every one-hot row sum adds one selected value to zeros.
    """
    from torchtitan.experiments.tpu.components import router as tpu_router

    torch.manual_seed(0)
    num_tokens, num_experts, top_k = 64, 32, 8
    scores = torch.rand(num_tokens, num_experts)
    idx = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(num_tokens)]
    )
    grad = torch.randn(num_tokens, top_k)
    ref_in = scores.clone().requires_grad_()
    ref = ref_in.gather(-1, idx)
    ref.backward(grad)
    for vpu_gather_fwd in (False, True):
        x = scores.clone().requires_grad_()
        with mock.patch.object(
            tpu_router, "_one_hot_select", wraps=tpu_router._one_hot_select
        ) as select:
            out = tpu_router._DistinctRowGather.apply(x, idx, vpu_gather_fwd)
        assert select.call_count == int(vpu_gather_fwd)
        out.backward(grad)
        assert torch.equal(out, ref)
        assert torch.equal(x.grad, ref_in.grad)


def test_use_expert_parallel_sets_router_vpu_gather():
    from torchtitan.config.configurable import Configurable
    from torchtitan.experiments.tpu.components.expert_parallel import (
        use_expert_parallel,
    )
    from torchtitan.experiments.tpu.components.router import (
        TpuTokenChoiceTopKRouter,
    )
    from torchtitan.models.common.activation import Sigmoid
    from torchtitan.models.common.linear import RouterGateLinear
    from torchtitan.models.common.moe import TokenChoiceTopKRouter

    @dataclasses.dataclass(kw_only=True, slots=True)
    class Root(Configurable.Config):
        router: TokenChoiceTopKRouter.Config

    root = Root(
        router=TokenChoiceTopKRouter.Config(
            num_experts=4,
            top_k=2,
            gate=RouterGateLinear.Config(in_features=8, out_features=4),
            score_func=Sigmoid.Config(),
        )
    )
    use_expert_parallel(root, ep_degree=2, router_vpu_gather=True)
    assert isinstance(root.router, TpuTokenChoiceTopKRouter.Config)
    router = root.router.build()
    assert router.vpu_gather_fwd and router.vpu_gather_bwd

    # `False` overrides a recipe that turned it on; `None` keeps the recipe's.
    use_expert_parallel(root, ep_degree=2, router_vpu_gather=None)
    assert root.router.vpu_gather_fwd
    use_expert_parallel(root, ep_degree=2, router_vpu_gather=False)
    assert isinstance(root.router, TpuTokenChoiceTopKRouter.Config)
    assert not root.router.vpu_gather_fwd


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("num_experts", [16, 512])
@pytest.mark.parametrize("top_k", [1, 2, 8, 10])
def test_router_iterative_topk_matches_topk(dtype, num_experts, top_k):
    """``_iterative_topk_indices`` matches ``torch.topk(sorted=True)``."""
    from torchtitan.experiments.tpu.components import router as tpu_router

    torch.manual_seed(0)
    num_tokens = 32
    scores = torch.randn(num_tokens, num_experts, dtype=dtype)
    ref_vals, ref_idx = torch.topk(scores, k=top_k, dim=-1, sorted=True)
    got_idx = tpu_router._iterative_topk_indices(scores, top_k)
    assert got_idx.dtype == torch.int64
    assert got_idx.shape == (num_tokens, top_k)
    got_vals = scores.gather(-1, got_idx)
    assert torch.equal(got_vals, ref_vals)
    if dtype == torch.float32:
        assert torch.equal(got_idx, ref_idx)
    for row in got_idx:
        assert len(set(row.tolist())) == top_k


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_router_iterative_topk_ties_and_backward(dtype):
    """Tie-breaking is deterministic (smallest index first) and router
    forward + backward gradients match ``TokenChoiceTopKRouter`` bitwise."""
    from torchtitan.experiments.tpu.components import router as tpu_router
    from torchtitan.experiments.tpu.components.router import (
        TpuTokenChoiceTopKRouter,
    )
    from torchtitan.models.common.activation import Softmax
    from torchtitan.models.common.linear import RouterGateLinear
    from torchtitan.models.common.moe import TokenChoiceTopKRouter

    tied = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0],
            [0.0, 2.0, 1.0, 2.0, 1.0, 2.0, 0.0, 0.0],
            [-5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0],
        ],
        dtype=dtype,
    )
    got = tpu_router._iterative_topk_indices(tied, 4)
    expected = torch.tensor(
        [
            [0, 1, 2, 3],
            [1, 3, 5, 2],
            [0, 1, 2, 3],
        ],
        dtype=torch.int64,
    )
    assert torch.equal(got, expected)

    # Full router forward + backward parity (with expert bias and route_norm).
    torch.manual_seed(7)
    num_tokens, dim, num_experts, top_k = 16, 12, 32, 8
    base_cfg = TokenChoiceTopKRouter.Config(
        num_experts=num_experts,
        top_k=top_k,
        gate=RouterGateLinear.Config(in_features=dim, out_features=num_experts),
        score_func=Softmax.Config(),
        route_norm=True,
        route_scale=1.5,
    )
    ref_router = base_cfg.build()
    with torch.no_grad():
        ref_router.gate.weight.normal_()
    tpu_router_mod = TpuTokenChoiceTopKRouter.Config(
        num_experts=num_experts,
        top_k=top_k,
        gate=RouterGateLinear.Config(in_features=dim, out_features=num_experts),
        score_func=Softmax.Config(),
        route_norm=True,
        route_scale=1.5,
        vpu_gather_fwd=True,
        iterative_topk=True,
    ).build()
    tpu_router_mod.load_state_dict(ref_router.state_dict())

    x_ref = torch.randn(num_tokens, dim, dtype=dtype, requires_grad=True)
    x_tpu = x_ref.detach().clone().requires_grad_(True)
    expert_bias = torch.randn(num_experts, dtype=torch.float32) * 0.1
    grad_out = torch.randn(num_tokens, top_k, dtype=torch.float32)

    ref_scores, ref_ids, _ = ref_router(x_ref, expert_bias)
    ref_scores.backward(grad_out)

    with mock.patch.object(
        tpu_router_mod, "_should_use_iterative_topk", return_value=True
    ), mock.patch.object(
        tpu_router,
        "_iterative_topk_indices",
        wraps=tpu_router._iterative_topk_indices,
    ) as iter_topk:
        tpu_scores, tpu_ids, _ = tpu_router_mod(x_tpu, expert_bias)
    assert iter_topk.call_count == 1
    tpu_scores.backward(grad_out)

    assert torch.equal(tpu_ids, ref_ids)
    assert torch.equal(tpu_scores, ref_scores)
    assert torch.equal(x_tpu.grad, x_ref.grad)
    assert torch.equal(tpu_router_mod.gate.weight.grad, ref_router.gate.weight.grad)


def test_use_expert_parallel_sets_router_iterative_topk():
    from torchtitan.config.configurable import Configurable
    from torchtitan.experiments.tpu.components.expert_parallel import (
        use_expert_parallel,
    )
    from torchtitan.experiments.tpu.components.router import (
        TpuDeepSeekV3Router,
        TpuRoundRobinTokenChoiceTopKRouter,
        TpuTokenChoiceTopKRouter,
    )
    from torchtitan.models.common.activation import Sigmoid
    from torchtitan.models.common.linear import RouterGateLinear
    from torchtitan.models.common.moe import (
        RoundRobinTokenChoiceTopKRouter,
        TokenChoiceTopKRouter,
    )
    from torchtitan.models.deepseek_v3.moe import DeepSeekV3Router

    @dataclasses.dataclass(kw_only=True, slots=True)
    class Root(Configurable.Config):
        router: TokenChoiceTopKRouter.Config

    root = Root(
        router=TokenChoiceTopKRouter.Config(
            num_experts=4,
            top_k=2,
            gate=RouterGateLinear.Config(in_features=8, out_features=4),
            score_func=Sigmoid.Config(),
        )
    )
    # Off by default; False on an upstream router keeps its type.
    use_expert_parallel(root, ep_degree=2, router_iterative_topk=False)
    assert type(root.router) is TokenChoiceTopKRouter.Config

    use_expert_parallel(
        root, ep_degree=2, router_vpu_gather=True, router_iterative_topk=True
    )
    assert type(root.router) is TpuTokenChoiceTopKRouter.Config
    router = root.router.build()
    assert router.vpu_gather_fwd and router.vpu_gather_bwd and router.iterative_topk

    # Turning iterative_topk off preserves vpu_gather_fwd; None preserves both.
    use_expert_parallel(root, ep_degree=2, router_iterative_topk=None)
    assert root.router.iterative_topk and root.router.vpu_gather_fwd
    use_expert_parallel(root, ep_degree=2, router_iterative_topk=False)
    assert root.router.vpu_gather_fwd and not root.router.iterative_topk

    # Round-robin and group-limited DeepSeek-V3 routers preserve their MRO
    # `_select_experts` even when iterative_topk is set.
    rr_root = Root(
        router=RoundRobinTokenChoiceTopKRouter.Config(
            num_experts=4,
            top_k=2,
            gate=RouterGateLinear.Config(in_features=8, out_features=4),
            score_func=Sigmoid.Config(),
        )
    )
    use_expert_parallel(rr_root, ep_degree=2, router_iterative_topk=True)
    assert type(rr_root.router) is TpuRoundRobinTokenChoiceTopKRouter.Config
    rr_router = rr_root.router.build()
    with mock.patch.object(
        rr_router, "_should_use_iterative_topk", return_value=True
    ):
        _, rr_ids, _ = rr_router(torch.randn(6, 8))
    expected_rr = torch.arange(12, dtype=torch.int64).reshape(6, 2) % 4
    assert torch.equal(rr_ids, expected_rr)

    ds_root = Root(
        router=DeepSeekV3Router.Config(
            num_experts=8,
            top_k=2,
            gate=RouterGateLinear.Config(in_features=8, out_features=8),
            score_func=Sigmoid.Config(),
            num_expert_groups=4,
            num_limited_groups=2,
        )
    )
    use_expert_parallel(ds_root, ep_degree=2, router_iterative_topk=True)
    assert type(ds_root.router) is TpuDeepSeekV3Router.Config
    ds_router = ds_root.router.build()
    assert ds_router.num_expert_groups == 4 and ds_router.iterative_topk
    with mock.patch.object(
        ds_router, "_should_use_iterative_topk", return_value=True
    ):
        _, ds_ids, _ = ds_router(torch.randn(6, 8))
    # Each token's experts span at most `num_limited_groups=2` groups.
    groups = ds_ids // 2
    assert max(len(set(row.tolist())) for row in groups) <= 2


@pytest.mark.parametrize("reuse_inverse", [False, True])
def test_local_dispatch_padding_mask_sentinel(reuse_inverse):
    num_experts, top_k = 3, 2
    generator = torch.Generator().manual_seed(4242)
    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=num_experts,
        top_k=top_k,
        fuse_route_score_backward=True,
        reuse_inverse_perm=reuse_inverse,
    ).build()
    padding_mask = torch.tensor([False, True, False, False, True, False])
    is_real = ~padding_mask
    x = torch.randn(6, 4, dtype=torch.bfloat16, generator=generator)
    x.requires_grad_()
    expert_ids = torch.randint(0, num_experts, (6, top_k), generator=generator)
    # `MoE.forward` with `skip_padding_tokens`: padded routes get the sentinel
    # expert id num_experts + 1 and a zero score.
    expert_ids = torch.where(is_real.reshape(-1, 1), expert_ids, num_experts + 1)
    scores = torch.rand(6, top_k, generator=generator)
    scores = torch.where(is_real.reshape(-1, 1), scores, 0.0)
    scores.requires_grad_()
    counts = torch.bincount(expert_ids.reshape(-1), minlength=num_experts + 2)[
        :num_experts
    ]

    routed_input, _, metadata = dispatcher.dispatch(
        x, scores, expert_ids, counts
    )
    num_real = int(counts.sum())
    assert num_real == int(is_real.sum()) * top_k
    token_indices = metadata.token_indices_experts_sorted_N
    # Padded routes sort after every real expert, to the tail that the
    # grouped matmuls skip.
    assert is_real[token_indices[:num_real]].all()
    assert not is_real[token_indices[num_real:]].any()
    # The skipped tail rows are uninitialized in the grouped matmul output.
    routed_output = torch.cat(
        [
            routed_input[:num_real] * 2,
            torch.full_like(routed_input[num_real:], float("nan")),
        ]
    )
    out = dispatcher.combine(routed_output, metadata, x)
    grad_x, grad_scores = torch.autograd.grad(
        out, (x, scores), torch.ones_like(out)
    )

    assert (out[~is_real] == 0).all()
    assert not out.isnan().any()
    assert not grad_x.isnan().any()
    assert not grad_scores.isnan().any()
    assert (grad_x[~is_real] == 0).all()
    assert (grad_scores[~is_real] == 0).all()
    expected = (
        (x.detach().float() * 2).unsqueeze(1) * scores.detach().unsqueeze(-1)
    ).sum(dim=1)
    torch.testing.assert_close(
        out[is_real].float(), expected[is_real], rtol=1.6e-2, atol=1e-2
    )


def test_ep_combine_delegates_to_standard_dispatcher():
    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=2, top_k=2
    ).build()
    expected = torch.tensor([1.0])

    with (
        mock.patch.object(
            TpuAllToAllTokenDispatcher,
            "ep_mesh",
            new_callable=mock.PropertyMock,
            return_value=object(),
        ),
        mock.patch.object(
            AllToAllTokenDispatcher, "combine", return_value=expected
        ) as combine,
    ):
        actual = dispatcher.combine(
            torch.empty(0), mock.sentinel.metadata, torch.empty(0)
        )

    assert actual is expected
    combine.assert_called_once()


class _FakeEpMesh:
    def __init__(self, size: int = 8):
        self._size = size

    def size(self):
        return self._size


@pytest.mark.parametrize(
    "ep_transport,ep_size,roe_reason,expected",
    [
        ("auto", 8, None, True),  # EP 8 <= top_k 10 and RoE can run -> RoE.
        ("auto", 16, None, False),  # EP 16 > top_k 10 -> ragged_all_to_all.
        ("ring_of_experts", 8, None, True),
        ("auto", 8, "it needs a TPU", False),  # Falls back to ragged.
        ("ragged_all_to_all", 8, None, False),
        ("all_to_all", 8, None, False),
    ],
)
def test_accepts_padding_sentinel_only_on_ring_of_experts(
    ep_transport, ep_size, roe_reason, expected
):
    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=16, top_k=10, ep_transport=ep_transport
    ).build()
    x = torch.zeros(4, 128)
    assert dispatcher.accepts_padding_sentinel(x)  # EP = 1: local dispatch.
    dispatcher.ep_mesh = _FakeEpMesh(ep_size)
    with mock.patch.object(
        TpuAllToAllTokenDispatcher,
        "ring_of_experts_unsupported_reason",
        return_value=roe_reason,
    ):
        assert dispatcher.accepts_padding_sentinel(x) is expected


def test_accepts_padding_sentinel_unmocked_constraints():
    # Explicit ring_of_experts on CPU raises ValueError (matching dispatch).
    roe_dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=16, top_k=10, ep_transport="ring_of_experts"
    ).build()
    roe_dispatcher.ep_mesh = _FakeEpMesh(8)
    with pytest.raises(ValueError, match="ring_of_experts"):
        roe_dispatcher.accepts_padding_sentinel(torch.zeros(4, 128))

    # With the device check patched out, the hidden size (the last dim, also
    # for 3D input) decides whether auto picks Ring-of-Experts.
    auto_dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=16, top_k=10, ep_transport="auto"
    ).build()
    auto_dispatcher.ep_mesh = _FakeEpMesh(8)
    unpatched = TpuAllToAllTokenDispatcher.ring_of_experts_unsupported_reason

    def _tpu_reason(self, device_type, hidden_dim=None):
        del device_type
        return unpatched(self, "tpu", hidden_dim)

    with mock.patch.object(
        TpuAllToAllTokenDispatcher,
        "ring_of_experts_unsupported_reason",
        autospec=True,
        side_effect=_tpu_reason,
    ):
        unaligned, aligned = torch.zeros(2, 4, 64), torch.zeros(2, 4, 128)
        assert not auto_dispatcher.accepts_padding_sentinel(unaligned)
        assert auto_dispatcher.resolve_ep_transport(unaligned) == (
            "ragged_all_to_all"
        )
        assert auto_dispatcher.accepts_padding_sentinel(aligned)
        assert auto_dispatcher.resolve_ep_transport(aligned) == (
            "ring_of_experts"
        )
    # Unpatched on CPU, auto falls back to ragged_all_to_all.
    assert not auto_dispatcher.accepts_padding_sentinel(torch.zeros(2, 4, 128))


def test_moe_forward_padding_mask_checks_accepts_padding_sentinel():
    from torchtitan.models.common.activation import Sigmoid
    from torchtitan.models.common.config_utils import (
        make_moe_config,
        make_router_config,
    )
    from torchtitan.models.common.moe import GroupedExperts, RoutedExperts
    from torchtitan.models.common.token_dispatcher import (
        AllToAllTokenDispatcher,
    )

    moe_config = make_moe_config(
        num_experts=16,
        router=make_router_config(
            dim=128,
            num_experts=16,
            gate_param_init={"weight": torch.nn.init.zeros_},
            score_func=Sigmoid.Config(),
            top_k=10,
        ),
        routed_experts=RoutedExperts.Config(
            inner_experts=GroupedExperts.Config(
                dim=128, hidden_dim=64, num_experts=16, param_init={}
            ),
            token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                num_experts=16, top_k=10, ep_transport="auto"
            ),
        ),
    )
    x = torch.randn(4, 128)
    padding_mask_T = torch.tensor([False, False, True, True])

    # Without `skip_padding_tokens` (the default) the mask only drops padding
    # from the router's counts: no padding-sentinel check, no sentinel ids,
    # and padded rows are still computed.
    counting = moe_config.build()
    counting.routed_experts.token_dispatcher.ep_mesh = _FakeEpMesh()
    with (
        mock.patch.object(
            TpuAllToAllTokenDispatcher, "accepts_padding_sentinel"
        ) as accepts_mock,
        mock.patch.object(
            counting.routed_experts, "forward", return_value=torch.ones_like(x)
        ) as routed_fwd,
    ):
        out = counting(x, padding_mask_T=padding_mask_T)
        accepts_mock.assert_not_called()
        _, _, topk_expert_ids_TK, _ = routed_fwd.call_args.args
        assert torch.all(topk_expert_ids_TK < 16)
        assert torch.all(out != 0)

    # The rest runs with the padding skip, which is opt-in.
    moe_config.skip_padding_tokens = True
    moe = moe_config.build()
    dispatcher = moe.routed_experts.token_dispatcher
    dispatcher.ep_mesh = _FakeEpMesh()

    # Without padding_mask_T (default), the padding-sentinel check is skipped.
    with (
        mock.patch.object(
            TpuAllToAllTokenDispatcher, "accepts_padding_sentinel"
        ) as accepts_mock,
        mock.patch.object(
            moe.routed_experts, "forward", return_value=torch.zeros_like(x)
        ),
    ):
        moe(x)
        accepts_mock.assert_not_called()

    # Non-RoE EP transport rejects padding_mask_T before running routed_experts
    # and includes the TPU-specific transport and tpu_config hint.
    with mock.patch.object(
        TpuAllToAllTokenDispatcher,
        "ring_of_experts_unsupported_reason",
        return_value="it needs a TPU",
    ):
        with pytest.raises(
            NotImplementedError,
            match=r"'ragged_all_to_all'.*tpu_config\.ep_transport='ring_of_experts'",
        ):
            moe(x, padding_mask_T=padding_mask_T)

    # RoE EP transport passes the guard, forwards sentinel ids for padded
    # tokens, and masks padded outputs back to zero.
    with (
        mock.patch.object(
            TpuAllToAllTokenDispatcher,
            "ring_of_experts_unsupported_reason",
            return_value=None,
        ),
        mock.patch.object(
            moe.routed_experts,
            "forward",
            return_value=torch.ones_like(x),
        ) as routed_fwd,
    ):
        out = moe(x, padding_mask_T=padding_mask_T)
        routed_fwd.assert_called_once()
        _, topk_scores_TK, topk_expert_ids_TK, _ = routed_fwd.call_args.args
        assert torch.all(topk_expert_ids_TK[2:] == 17)  # num_experts + 1
        assert torch.all(topk_scores_TK[2:] == 0.0)
        assert torch.all(out[:2] != 0)
        assert torch.all(out[2:] == 0)

    # Plain AllToAllTokenDispatcher (no accepts_padding_sentinel) rejects with
    # a generic dispatcher error carrying no TPU-specific text.
    plain_config = make_moe_config(
        num_experts=16,
        router=make_router_config(
            dim=128,
            num_experts=16,
            gate_param_init={"weight": torch.nn.init.zeros_},
            score_func=Sigmoid.Config(),
            top_k=10,
        ),
        routed_experts=RoutedExperts.Config(
            inner_experts=GroupedExperts.Config(
                dim=128, hidden_dim=64, num_experts=16, param_init={}
            ),
            token_dispatcher=AllToAllTokenDispatcher.Config(
                num_experts=16, top_k=10
            ),
        ),
    )
    plain_config.skip_padding_tokens = True
    plain_moe = plain_config.build()
    with (
        mock.patch.object(
            AllToAllTokenDispatcher,
            "ep_mesh",
            new_callable=mock.PropertyMock,
            return_value=_FakeEpMesh(),
        ),
        pytest.raises(
            NotImplementedError,
            match=r"EP dispatcher 'AllToAllTokenDispatcher' does not support padding_mask_T",
        ) as exc_info,
    ):
        plain_moe(x, padding_mask_T=padding_mask_T)
    assert "tpu_config" not in str(exc_info.value)
    assert "transport" not in str(exc_info.value)


@pytest.mark.parametrize("cap", [2, 4])
def test_roe_window_routing_excludes_padding_sentinel(cap):
    try:
        import jax.numpy as jnp
        from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
            _roe_window_routing_metadata,
        )
    except ImportError as exc:
        pytest.skip(f"needs JAX and torch_tpu: {exc}")

    num_experts, ep_size, top_k, num_tokens = 8, 2, 2, 6
    sentinel = num_experts + 1
    # Tokens 0..3 are real (4 routes per rank); tokens 4..5 are padded.
    # cap=2 forces clamping/overflow so both capped and overflow paths run.
    ids_partial = jnp.array(
        [0, 5, 1, 6, 2, 7, 3, 4, sentinel, sentinel, sentinel, sentinel],
        dtype=jnp.int32,
    )
    ids_all_pad = jnp.full((num_tokens * top_k,), sentinel, dtype=jnp.int32)

    for with_overflow in (False, True):
        for rank in range(ep_size):
            meta = _roe_window_routing_metadata(
                ids_partial,
                jnp.array([rank], dtype=jnp.int32),
                num_experts=num_experts,
                ep_size=ep_size,
                top_k=top_k,
                num_out_tokens=num_tokens,
                cap=cap,
                reduce_block_size=4,
                with_overflow=with_overflow,
            )
            group_sizes, token_ids_sorted, start_count = (
                meta[0],
                meta[1],
                meta[3],
            )
            expected_capped = min(4, cap)
            assert int(group_sizes.sum()) == expected_capped
            assert int(start_count[1]) == expected_capped
            # Only real tokens (0..3) appear in the rank's sorted window.
            assert set(int(t) for t in token_ids_sorted[:expected_capped]) <= {
                0,
                1,
                2,
                3,
            }
            if with_overflow:
                slot_order, unclamped_gs, overflow_sc = (
                    meta[7],
                    meta[8],
                    meta[9],
                )
                assert int(unclamped_gs.sum()) == 4
                assert int(overflow_sc[1]) == 4
                # All 4 unclamped slots (primary + overflow tail) are real
                # tokens (0..3); sentinel slots (tokens 4..5) sit past them.
                start = int(overflow_sc[0])
                rank_tokens = [
                    int(slot_order[i]) // top_k
                    for i in range(start, start + 4)
                ]
                assert set(rank_tokens) == {0, 1, 2, 3}

            # All-padded batch: zero routes, zero overflow for every rank.
            meta_pad = _roe_window_routing_metadata(
                ids_all_pad,
                jnp.array([rank], dtype=jnp.int32),
                num_experts=num_experts,
                ep_size=ep_size,
                top_k=top_k,
                num_out_tokens=num_tokens,
                cap=cap,
                reduce_block_size=4,
                with_overflow=with_overflow,
            )
            assert int(meta_pad[0].sum()) == 0
            assert int(meta_pad[3][1]) == 0
            if with_overflow:
                assert int(meta_pad[8].sum()) == 0
                assert int(meta_pad[9][1]) == 0


def test_grouped_reduce_saves_only_row_index():
    index = torch.tensor([2, 0, 2, 1, 0, 1])
    src = torch.arange(24, dtype=torch.float32).reshape(6, 4).requires_grad_()
    grad_output = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    saved_shapes = []

    def pack(tensor):
        saved_shapes.append(tensor.shape)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        actual = stable_grouped_reduce(src, index, top_k=2)
        (grad_src,) = torch.autograd.grad(actual, (src,), grad_output)

    reference = torch.zeros(3, 4).scatter_add(
        0, index.reshape(-1, 1).expand_as(src), src.detach()
    )
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(grad_src, torch.index_select(grad_output, 0, index))
    assert saved_shapes == [index.shape]


def test_converter_preserves_fields_and_is_idempotent():
    class RootConfig:
        def __init__(self):
            self.dispatcher = AllToAllTokenDispatcher.Config(
                num_experts=8, top_k=2
            )

        def traverse(self, config_type):
            if isinstance(self.dispatcher, config_type):
                yield "dispatcher", self.dispatcher, self, "dispatcher"

    root = RootConfig()
    converter = TpuTokenDispatcherConverter.Config().build()
    converted = converter.convert(root)

    assert converted is root
    assert isinstance(root.dispatcher, TpuAllToAllTokenDispatcher.Config)
    assert root.dispatcher.num_experts == 8
    assert root.dispatcher.top_k == 2
    assert not root.dispatcher.fuse_route_score_backward

    dispatcher = root.dispatcher
    converter.convert(root)
    assert root.dispatcher is dispatcher


class _SwiGLUExperts(torch.nn.Module):
  """Per-row SwiGLU experts that accept ``row_scale_R`` like TpuGroupedExperts."""

  def __init__(self, w1_EDF, w3_EDF, w2_EFD):
    super().__init__()
    self.w1_EDF, self.w3_EDF, self.w2_EFD = w1_EDF, w3_EDF, w2_EFD

  def forward(self, x_RD, num_tokens_per_expert_E, row_scale_R=None):
    expert_R = torch.repeat_interleave(
        torch.arange(len(num_tokens_per_expert_E)), num_tokens_per_expert_E
    )
    gate_RF = torch.einsum("rd,rdf->rf", x_RD, self.w1_EDF[expert_R])
    up_RF = torch.einsum("rd,rdf->rf", x_RD, self.w3_EDF[expert_R])
    hidden_RF = torch.nn.functional.silu(gate_RF) * up_RF
    if row_scale_R is not None:
      hidden_RF = hidden_RF * row_scale_R.reshape(-1, 1)
    return torch.einsum("rf,rfd->rd", hidden_RF, self.w2_EFD[expert_R])


def test_scale_before_down_proj_matches_scaling_the_output():
  generator = torch.Generator().manual_seed(1357)
  num_experts, top_k, dim, hidden = 3, 2, 4, 6
  weights = [
      torch.randn(num_experts, *shape, generator=generator, requires_grad=True)
      for shape in ((dim, hidden), (dim, hidden), (hidden, dim))
  ]
  x = torch.randn(5, dim, generator=generator, requires_grad=True)
  scores = torch.rand(5, top_k, generator=generator, requires_grad=True)
  expert_ids = torch.randint(0, num_experts, (5, top_k), generator=generator)
  counts = torch.bincount(expert_ids.reshape(-1), minlength=num_experts)

  def run(scale_before_down_proj):
    routed = TpuRoutedExperts.Config(
        inner_experts=GroupedExperts.Config(
            dim=dim, hidden_dim=hidden, num_experts=num_experts
        ),
        token_dispatcher=TpuAllToAllTokenDispatcher.Config(
            num_experts=num_experts, top_k=top_k
        ),
        scale_before_down_proj=scale_before_down_proj,
    ).build()
    routed.inner_experts = _SwiGLUExperts(*weights)
    out = routed(x, scores, expert_ids, counts)
    return out, torch.autograd.grad(out.square().sum(), (x, scores, *weights))

  actual, actual_grads = run(True)
  expected, expected_grads = run(False)
  torch.testing.assert_close(actual, expected)
  for actual_grad, expected_grad in zip(actual_grads, expected_grads):
    torch.testing.assert_close(actual_grad, expected_grad)

  with pytest.raises(ValueError, match="enable only one"):
    TpuRoutedExperts.Config(
        inner_experts=GroupedExperts.Config(
            dim=dim, hidden_dim=hidden, num_experts=num_experts
        ),
        token_dispatcher=TpuAllToAllTokenDispatcher.Config(
            num_experts=num_experts, top_k=top_k, fuse_route_score_backward=True
        ),
        scale_before_down_proj=True,
    ).build()


def _row_scaled_routed_experts(num_experts=3, top_k=2, dim=4, hidden=6):
  return TpuRoutedExperts.Config(
      inner_experts=GroupedExperts.Config(
          dim=dim, hidden_dim=hidden, num_experts=num_experts
      ),
      token_dispatcher=TpuAllToAllTokenDispatcher.Config(
          num_experts=num_experts, top_k=top_k
      ),
      scale_before_down_proj=True,
  ).build()


def _parallel_dims_with_ep(has_ep):
  parallelism_context = mock.Mock()
  parallelism_context.get_optional_mesh.side_effect = lambda name: (
      mock.sentinel.ep_mesh if has_ep and name == "ep" else None
  )
  return parallelism_context


def test_scale_before_down_proj_refuses_expert_parallelism_at_parallelize():
  routed = _row_scaled_routed_experts()
  with mock.patch(
      "torchtitan.models.common.moe.RoutedExperts._parallelize"
  ) as parent_parallelize:
    with pytest.raises(ValueError, match="expert_parallel_degree=1"):
      routed._parallelize(_parallel_dims_with_ep(has_ep=True))
  parent_parallelize.assert_not_called()


def _fp8_chunked_overflow_routed_experts():
  routed = TpuRoutedExperts.Config(
      inner_experts=GroupedExperts.Config(dim=4, hidden_dim=6, num_experts=4),
      token_dispatcher=TpuAllToAllTokenDispatcher.Config(
          num_experts=4,
          top_k=2,
          ep_transport="ring_of_experts",
          ep_overflow_mode="chunked",
      ),
  ).build()
  routed.inner_experts.use_fp8_grouped_mm = True
  return routed


def test_fp8_experts_refuse_chunked_overflow_under_ep_at_parallelize():
  routed = _fp8_chunked_overflow_routed_experts()
  with mock.patch(
      "torchtitan.models.common.moe.RoutedExperts._parallelize"
  ) as parent_parallelize:
    with pytest.raises(NotImplementedError, match="ep_overflow_mode='chunked'"):
      routed._parallelize(_parallel_dims_with_ep(has_ep=True))
  parent_parallelize.assert_not_called()


def test_fp8_experts_allow_chunked_overflow_without_ep_at_parallelize():
  routed = _fp8_chunked_overflow_routed_experts()
  with mock.patch(
      "torchtitan.models.common.moe.RoutedExperts._parallelize"
  ) as parent_parallelize:
    routed._parallelize(_parallel_dims_with_ep(has_ep=False))
  parent_parallelize.assert_called_once()


def test_scale_before_down_proj_allows_ep1_parallelize():
  routed = _row_scaled_routed_experts()
  with mock.patch(
      "torchtitan.models.common.moe.RoutedExperts._parallelize"
  ) as parent_parallelize:
    routed._parallelize(_parallel_dims_with_ep(has_ep=False))
  parent_parallelize.assert_called_once()


@pytest.mark.parametrize(
    "ep_transport", ["ring_of_experts", "ragged_all_to_all", "auto"]
)
def test_scale_before_down_proj_allows_tpu_ep_transports_at_parallelize(
    ep_transport,
):
  routed = TpuRoutedExperts.Config(
      inner_experts=GroupedExperts.Config(dim=4, hidden_dim=6, num_experts=4),
      token_dispatcher=TpuAllToAllTokenDispatcher.Config(
          num_experts=4, top_k=2, ep_transport=ep_transport
      ),
      scale_before_down_proj=True,
  ).build()
  with mock.patch(
      "torchtitan.models.common.moe.RoutedExperts._parallelize"
  ) as parent_parallelize:
    routed._parallelize(_parallel_dims_with_ep(has_ep=True))
  parent_parallelize.assert_called_once()


def test_scale_before_down_proj_rejects_all_to_all_metadata():
  # AllToAllDispatchMetadata subclasses LocalDispatchMetadata. Before the
  # explicit check, EP metadata passed the EP=1 guard and the forward reduced
  # the expert outputs locally, skipping the return all-to-all.
  generator = torch.Generator().manual_seed(97)
  num_experts, top_k, dim = 3, 2, 4
  routed = _row_scaled_routed_experts(num_experts, top_k, dim)
  x = torch.randn(5, dim, generator=generator)
  scores = torch.rand(5, top_k, generator=generator)
  expert_ids = torch.randint(0, num_experts, (5, top_k), generator=generator)
  counts = torch.bincount(expert_ids.reshape(-1), minlength=num_experts)
  metadata = AllToAllDispatchMetadata(
      token_indices_experts_sorted_N=torch.arange(10) // top_k,
      topk_scores_experts_sorted_N=scores.reshape(-1),
      input_shape=(10, dim),
      permuted_indices=torch.arange(10),
      input_splits=[10],
      output_splits=[10],
  )
  with mock.patch.object(
      routed.token_dispatcher,
      "dispatch",
      return_value=(torch.randn(10, dim, generator=generator), counts, metadata),
  ):
    with pytest.raises(ValueError, match="EP=1 local dispatch"):
      routed(x, scores, expert_ids, counts)


@pytest.mark.parametrize(
    "ep_transport", ["all_to_all", "ragged_all_to_all", "ring_of_experts", "auto"]
)
def test_ep1_combine_keeps_the_fixed_k_reduction(ep_transport):
  """Without an EP mesh, any transport uses the local fixed-K reduction."""
  generator = torch.Generator().manual_seed(11)
  num_experts, top_k, dim, tokens = 4, 2, 8, 6
  dispatcher = TpuAllToAllTokenDispatcher.Config(
      num_experts=num_experts, top_k=top_k, ep_transport=ep_transport
  ).build()
  x = torch.randn(tokens, dim, generator=generator)
  scores = torch.rand(tokens, top_k, generator=generator)
  expert_ids = torch.randint(0, num_experts, (tokens, top_k), generator=generator)
  counts = torch.bincount(expert_ids.reshape(-1), minlength=num_experts)

  routed, _, metadata = dispatcher.dispatch(x, scores, expert_ids, counts)
  assert isinstance(metadata, LocalDispatchMetadata)
  module = "torchtitan.experiments.tpu.components.token_dispatcher"
  with mock.patch(
      f"{module}.stable_grouped_reduce", wraps=stable_grouped_reduce
  ) as reduce:
    out = dispatcher.combine(routed * 2, metadata, x)
  reduce.assert_called_once()

  expected = torch.zeros_like(x)
  for t in range(tokens):
    for k in range(top_k):
      expected[t] += 2 * x[t] * scores[t, k]
  torch.testing.assert_close(out, expected)


def test_ragged_dispatch_metadata_is_not_local_metadata():
  # EP-1's guard in TpuRoutedExperts relies on this to refuse EP metadata.
  assert not issubclass(TpuRaggedDispatchMetadata, LocalDispatchMetadata)


def test_clone_repeated_tensors_clones_only_repeats():
    a, b, c = torch.zeros(2), torch.ones(2), torch.full((2,), 2.0)
    out = _clone_repeated_tensors(a, [b, a, c, b, b])
    assert out[0] is b and out[2] is c
    for i in (1, 3, 4):
        assert out[i] is not a and out[i] is not b
    assert all(x is not y for i, x in enumerate(out) for y in out[:i])
    for got, want in zip(out, [b, a, c, b, b]):
        torch.testing.assert_close(got, want)


class _SumInputs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, *sizes):
        return x + sum(s.sum() for s in sizes)

    @staticmethod
    def backward(ctx, grad):
        return (grad,) + (None,) * 3


def test_clone_repeated_tensors_compiles_fullgraph():
    """The `_RaggedAllToAll.apply` pattern: repeated size tensors, compiled."""

    def fn(x, sizes):
        offsets = sizes.cumsum(0)  # An intermediate, as the dispatcher's are.
        assert _is_tracing(x)
        args = _clone_repeated_tensors(x, [sizes, offsets, sizes])
        return _SumInputs.apply(x, *args)

    x = torch.randn(4, requires_grad=True)
    sizes = torch.tensor([1, 2, 3])
    compiled = torch.compile(fn, fullgraph=True, backend="aot_eager")
    out = compiled(x, sizes)
    out.sum().backward()
    torch.testing.assert_close(out.detach(), x.detach() + 22)
    torch.testing.assert_close(x.grad, torch.ones(4))
    assert not _is_tracing(x)



class _StubExperts(torch.nn.Module):
    """BF16 SwiGLU through the first local expert (static shapes)."""

    def __init__(self, dim=8, hidden=12, local_experts=2):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        for name, shape in (
            ("w1", (local_experts, dim, hidden)),
            ("w2", (local_experts, hidden, dim)),
            ("w3", (local_experts, dim, hidden)),
        ):
            w = (0.2 * torch.randn(*shape, generator=g)).bfloat16()
            setattr(self, name, torch.nn.Parameter(w))
        self.unshard_calls = 0

    def unshard_weights(self):
        self.unshard_calls += 1
        return self.w1, self.w2, self.w3

    def forward(self, x, counts, row_scale_R=None, *, pre_unsharded_weights=None):
        w1, w2, w3 = pre_unsharded_weights or self.unshard_weights()
        h = torch.nn.functional.silu(x @ w1[0]) * (x @ w3[0])
        if row_scale_R is not None:
            h = (h.float() * row_scale_R.reshape(-1, 1)).to(h.dtype)
        return h @ w2[0]


def _unchunked_ep_forward(routed, x, scores, ids, counts):
    """The unchunked EP forward before chunking: dispatch, experts, combine."""
    routed_input, counts_e, metadata = routed.token_dispatcher.dispatch(
        x, scores, ids, counts
    )
    out = routed.inner_experts(
        routed_input, counts_e, row_scale_R=metadata.row_scale_R
    )
    metadata = dataclasses.replace(metadata, row_scale_applied=True)
    return routed.token_dispatcher.combine(out, metadata, x)


def _joint_graph_signature(forward):
    """Traces EP = 2, C = 1 forward + backward on one CPU process, with local
    stand-ins for the EP collectives; returns each node's op, inputs and type."""
    from torchtitan.experiments.tpu.components import token_dispatcher as td
    from torchtitan.experiments.tpu.testing.roe_reference import (
        ReferenceRoETokenDispatcher,
    )

    routed = TpuRoutedExperts.Config(
        inner_experts=GroupedExperts.Config(dim=8, hidden_dim=12, num_experts=2),
        token_dispatcher=ReferenceRoETokenDispatcher.Config(
            num_experts=4, top_k=2, ep_transport="ring_of_experts"
        ),
        scale_before_down_proj=True,
    ).build()
    routed.inner_experts = _StubExperts()
    mesh = mock.Mock()
    mesh.size.return_value = 2
    mesh.get_local_rank.return_value = 0
    routed.token_dispatcher.ep_mesh = mesh
    routed.register_buffer("_ep_local_rank", torch.tensor([0]), persistent=False)
    routed.token_dispatcher.bind_ep_rank_holder(routed)
    params = list(routed.inner_experts.parameters())

    def step(x, scores, ids, counts):
        out = forward(routed, x, scores, ids, counts)
        return torch.autograd.grad(out.float().sum(), [x, scores, *params])

    g = torch.Generator().manual_seed(7)
    ids = torch.randint(0, 4, (5, 2), generator=g)
    inputs = (
        torch.randn(5, 8, generator=g).bfloat16().requires_grad_(),
        (0.1 + torch.rand(5, 2, generator=g)).requires_grad_(),
        ids,
        torch.bincount(ids.reshape(-1), minlength=4),
    )
    gather = lambda x, mesh, pg: torch.cat([x.detach()] * 2)
    scatter = lambda x, mesh, pg: x.detach().reshape(2, -1, *x.shape[1:]).sum(0)
    with mock.patch.object(td, "_ep_all_gather_impl", gather), mock.patch.object(
        td, "_ep_reduce_scatter_sum_impl", scatter
    ), torch.fx.traceback.preserve_node_meta():
        gm = make_fx(step)(*inputs)
    assert routed.inner_experts.unshard_calls == 1  # Its own, not chunking's.
    pos, sig = {}, []
    for i, n in enumerate(gm.graph.nodes):
        pos[n] = i
        # No chunk tags, so no chunk barriers or FP32 cross-chunk dW sums.
        assert not any(k.startswith("ep_chunk") for k in n.meta.get("custom", {}))
        val = n.meta.get("val")
        args = torch.fx.node.map_aggregate(
            (n.args, n.kwargs), lambda a: pos[a] if isinstance(a, torch.fx.Node) else a
        )
        sig.append((
            n.op,
            str(n.target) if n.op == "call_function" else None,
            None if n.op == "get_attr" else repr(args),
            (tuple(val.shape), val.dtype) if isinstance(val, torch.Tensor) else None,
        ))
    return sig


def test_single_chunk_ep_traces_the_unchunked_graph():
    """Unchunked EP is chunked EP with C = 1: the same graph, node for node."""
    got = _joint_graph_signature(lambda m, *a: m(*a))
    assert got == _joint_graph_signature(_unchunked_ep_forward)


@pytest.mark.parametrize(
    "shape, dim",
    [((1,), 0), ((7,), 0), ((513,), 0), ((3, 64), -1), ((4, 8, 33), -1), ((5, 6), 0)],
)
def test_int_cumsum_matches_torch_cumsum(shape, dim):
    from torchtitan.experiments.tpu.components.prefix_sum import int_cumsum

    x = torch.randint(0, 100_000, shape, generator=torch.Generator().manual_seed(7))
    out = int_cumsum(x, dim)
    assert out.dtype == torch.int32
    assert torch.equal(out, torch.cumsum(x, dim, dtype=torch.int32))


def test_int_cumsum_traces_without_cumsum():
    # The point of `int_cumsum`: no associative scan for XLA to lower.
    from torchtitan.experiments.tpu.components.prefix_sum import int_cumsum

    gm = make_fx(lambda x: int_cumsum(x, -1))(torch.ones(2, 64, dtype=torch.int64))
    assert not any("cumsum" in str(n.target) for n in gm.graph.nodes)


def test_ragged_dispatch_produces_row_scale_under_moe_ep_dispatch():
    """Ragged dispatch with scale_before_down_proj places row_scale_R in moe.ep_dispatch."""
    from torchtitan.experiments.tpu.components.remat_regions import (
        MOE_EP_DISPATCH,
        REMAT_REGION,
    )
    from torchtitan.experiments.tpu.components.token_dispatcher import (
        TpuAllToAllTokenDispatcher,
    )
    from torchtitan.experiments.tpu.graph_trainer.tpu_memory_policy import (
        select_ep_dispatch,
    )

    routed = TpuRoutedExperts.Config(
        inner_experts=GroupedExperts.Config(dim=8, hidden_dim=12, num_experts=2),
        token_dispatcher=TpuAllToAllTokenDispatcher.Config(
            num_experts=4,
            top_k=2,
            ep_transport="ragged_all_to_all",
            ep_capacity_factor=None,
        ),
        scale_before_down_proj=True,
    ).build()
    disp = routed.token_dispatcher
    mesh = mock.Mock()
    mesh.size.return_value = 2
    mesh.get_local_rank.return_value = 0
    mesh.get_group.return_value = None
    disp.ep_mesh = mesh
    routed.register_buffer("_ep_local_rank", torch.tensor([0]), persistent=False)
    disp.bind_ep_rank_holder(routed)

    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 8, generator=g).bfloat16()
    scores = 0.1 + torch.rand(4, 2, generator=g)
    ids = torch.randint(0, 4, (4, 2), generator=g)
    counts = torch.bincount(ids.reshape(-1), minlength=4).to(torch.int32)

    def _fake_gather_counts(local_counts, pg, ep_size):
        return torch.cat([local_counts] * ep_size)

    def _fake_ragged_a2a(x_nd, r_static, *args, **kwargs):
        if x_nd.shape[0] >= r_static:
            return x_nd[:r_static]
        pad = x_nd.new_zeros((r_static - x_nd.shape[0], *x_nd.shape[1:]))
        return torch.cat([x_nd, pad], dim=0)

    def _dispatch_step(x_in, scores_in, ids_in, counts_in):
        routed_in, counts_e, meta = disp.dispatch(
            x_in, scores_in, ids_in, counts_in
        )
        return routed_in, counts_e, meta.row_scale_R

    with mock.patch.object(
        disp, "_gather_expert_counts", side_effect=_fake_gather_counts
    ), mock.patch.object(
        disp, "_ragged_all_to_all", side_effect=_fake_ragged_a2a
    ), torch.fx.traceback.preserve_node_meta():
        gm = make_fx(_dispatch_step)(x, scores, ids, counts)

    ep_disp_nodes = select_ep_dispatch(gm)
    assert len(ep_disp_nodes) > 0
    for node in ep_disp_nodes:
        assert node.meta["custom"][REMAT_REGION] == MOE_EP_DISPATCH
    output_node = next(n for n in gm.graph.nodes if n.op == "output")
    routed_out_node, _, row_scale_node = output_node.args[0]
    assert routed_out_node in ep_disp_nodes
    assert row_scale_node in ep_disp_nodes


def test_pack_routing_all_gather_chunked_ep_matches_unpacked():
    """pack_routing_all_gather=True packs EP routing AGs once across chunks."""
    from torchtitan.experiments.tpu.components import token_dispatcher as td
    from torchtitan.experiments.tpu.testing.roe_reference import (
        ReferenceRoETokenDispatcher,
    )

    ep_size = 2
    num_chunks = 2
    num_tokens = 6
    num_experts = 4
    top_k = 2
    t_chunk = num_tokens // num_chunks

    def _run(pack_routing_all_gather: bool):
        routed = TpuRoutedExperts.Config(
            inner_experts=GroupedExperts.Config(
                dim=8, hidden_dim=12, num_experts=2
            ),
            token_dispatcher=ReferenceRoETokenDispatcher.Config(
                num_experts=num_experts,
                top_k=top_k,
                ep_transport="ring_of_experts",
            ),
            scale_before_down_proj=True,
            num_token_chunks=num_chunks,
            pack_routing_all_gather=pack_routing_all_gather,
        ).build()
        routed.inner_experts = _StubExperts()
        mesh = mock.Mock()
        mesh.size.return_value = ep_size
        mesh.get_local_rank.return_value = 0
        mesh.get_group.return_value = None
        routed.token_dispatcher.ep_mesh = mesh
        routed.register_buffer(
            "_ep_local_rank", torch.tensor([0]), persistent=False
        )
        routed.token_dispatcher.bind_ep_rank_holder(routed)

        g = torch.Generator().manual_seed(17)
        x = torch.randn(num_tokens, 8, generator=g).bfloat16().requires_grad_()
        scores = (
            0.1 + torch.rand(num_tokens, top_k, generator=g)
        ).requires_grad_()
        ids = torch.randint(0, num_experts, (num_tokens, top_k), generator=g)
        counts = torch.bincount(ids.reshape(-1), minlength=num_experts)

        ag_shapes: list[tuple[int, ...]] = []
        rs_shapes: list[tuple[int, ...]] = []
        dispatched_pre_ids: list[torch.Tensor | None] = []
        dispatched_pre_scores: list[torch.Tensor | None] = []

        def _fake_gather(tensor, _mesh, _pg):
            ag_shapes.append(tuple(tensor.shape))
            if tensor.dtype in (torch.int32, torch.int64):
                rank1 = (tensor.detach() + 1) % num_experts
            else:
                rank1 = tensor.detach() * 0.5
            return torch.cat([tensor.detach(), rank1], dim=0)

        def _fake_scatter(tensor, _mesh, _pg):
            rs_shapes.append(tuple(tensor.shape))
            return tensor.detach().reshape(ep_size, -1, *tensor.shape[1:]).sum(0)

        orig_dispatch = routed.token_dispatcher.dispatch

        def _spy_dispatch(*args, **kwargs):
            dispatched_pre_ids.append(kwargs.get("pre_gathered_ids_GK"))
            dispatched_pre_scores.append(kwargs.get("pre_gathered_scores_GK"))
            return orig_dispatch(*args, **kwargs)

        params = list(routed.inner_experts.parameters())
        with (
            mock.patch.object(td, "_ep_all_gather_impl", _fake_gather),
            mock.patch.object(td, "_ep_reduce_scatter_sum_impl", _fake_scatter),
            mock.patch.object(
                routed.token_dispatcher, "dispatch", side_effect=_spy_dispatch
            ),
        ):
            out = routed(x, scores, ids, counts)
            fwd_ag_shapes = list(ag_shapes)
            fwd_rs_count = len(rs_shapes)
            grads = torch.autograd.grad(out.float().sum(), [x, scores, *params])
            bwd_rs_shapes = rs_shapes[fwd_rs_count:]
        return (
            out,
            grads,
            fwd_ag_shapes,
            bwd_rs_shapes,
            dispatched_pre_ids,
            dispatched_pre_scores,
            ids,
            scores,
        )

    (
        out_unpacked,
        grads_unpacked,
        fwd_ag_unpacked,
        bwd_rs_unpacked,
        pre_ids_unpacked,
        pre_scores_unpacked,
        _,
        _,
    ) = _run(False)
    (
        out_packed,
        grads_packed,
        fwd_ag_packed,
        bwd_rs_packed,
        pre_ids_packed,
        pre_scores_packed,
        ids,
        scores,
    ) = _run(True)

    # Unpacked runs 3 AGs per chunk (ids, x, scores) = 6; packed runs 2 full
    # routing AGs (ids, scores) + 1 x AG per chunk = 4.
    assert len(fwd_ag_unpacked) == 6
    assert len(fwd_ag_packed) == 4
    assert fwd_ag_packed[:2] == [(num_tokens, top_k), (num_tokens, top_k)]
    assert fwd_ag_packed[2:] == [(t_chunk, 8)] * num_chunks

    # Backward reduce-scatters scores once across all chunks instead of per chunk.
    assert len(bwd_rs_unpacked) == 4
    assert len(bwd_rs_packed) == 3
    assert (ep_size * num_tokens, top_k) in bwd_rs_packed

    # Packed slices pre-gathered routing tensors per chunk as [ep_size * t_chunk, K].
    assert pre_ids_unpacked == [None, None]
    assert pre_scores_unpacked == [None, None]
    for c in range(num_chunks):
        ids_c = ids[c * t_chunk : (c + 1) * t_chunk].to(torch.int32)
        expected_ids_c = torch.cat([ids_c, (ids_c + 1) % num_experts], dim=0)
        scores_c = scores.detach()[c * t_chunk : (c + 1) * t_chunk]
        expected_scores_c = torch.cat([scores_c, scores_c * 0.5], dim=0)
        assert pre_ids_packed[c] is not None
        assert pre_scores_packed[c] is not None
        torch.testing.assert_close(
            pre_ids_packed[c], expected_ids_c, rtol=0, atol=0
        )
        torch.testing.assert_close(
            pre_scores_packed[c].detach(), expected_scores_c, rtol=0, atol=0
        )

    torch.testing.assert_close(out_packed, out_unpacked, rtol=0, atol=0)
    for g_packed, g_unpacked in zip(grads_packed, grads_unpacked, strict=True):
        torch.testing.assert_close(g_packed, g_unpacked, rtol=0, atol=0)


_RAGGED_GATHER_TC = "torchtitan.experiments.tpu.kernels.ragged_gather_tc"


def _fake_roe_gather_kernels(calls: list) -> types.ModuleType:
    """Pure-PyTorch ``_roe_gather_fwd``/``_roe_gather_bwd`` for CPU tests.

    The forward copies the routed rows bit for bit in the input's dtype and
    zeroes the rows past the count; the backward index-adds the valid rows'
    gradient back to their tokens, read from ``tokens`` (this fake's routing
    passes the sorted token ids there). ``calls`` records each call's input
    dtype and shape.
    """
    fake = types.ModuleType(_RAGGED_GATHER_TC)

    def _roe_gather_fwd(
        x_all, token_ids_sorted_cap, start_count_2, cap, block, zero_pad_tail
    ):
        del block, zero_pad_tail
        calls.append(("fwd", x_all.dtype, tuple(x_all.shape)))
        rows = x_all.reshape(x_all.shape[0], -1)[token_ids_sorted_cap.long()]
        valid = (torch.arange(cap) < start_count_2[1]).unsqueeze(-1)
        return torch.where(valid, rows, torch.zeros_like(rows))

    def _roe_gather_bwd(
        grad, start_count_2, src_rows, tokens, blocks, num_indices,
        num_out_tokens, top_k, reduce_block, out_3d,
    ):
        del src_rows, blocks, num_indices, top_k, reduce_block, out_3d
        calls.append(("bwd", grad.dtype, tuple(grad.shape)))
        valid = (torch.arange(grad.shape[0]) < start_count_2[1]).unsqueeze(-1)
        rows = torch.where(valid, grad.float(), torch.zeros(()))
        out = rows.new_zeros(num_out_tokens, grad.shape[-1])
        return out.index_add(0, tokens.long(), rows).to(grad.dtype)

    fake._roe_gather_fwd = _roe_gather_fwd
    fake._roe_gather_bwd = _roe_gather_bwd
    # `RoEFp8TokenGather.gather_rows` clamps its block with these.
    fake.roe_gather_out_2d = lambda cap, itemsize, zero_pad_tail: False
    fake.safe_gather_block_size = lambda **kwargs: kwargs["requested_block_size"]
    return fake


def _quantized_sort_gather(carrier, x_all_q, scale_G, ids, start_count_2):
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    empty = torch.zeros(0, dtype=torch.int32)
    return td._RoEQuantizedSortGather.apply(
        carrier, x_all_q, scale_G, ids, start_count_2, empty, ids, empty,
        RoEFp8TokenGather(), ids.shape[0], 2, 32, 32, False, False,
    )


def test_roe_quantized_sort_gather_keeps_float8_rows_and_a_storage_free_carrier():
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    g, d, cap, count = 12, 256, 16, 10
    torch.manual_seed(3)
    x = torch.randn(g, d, dtype=torch.bfloat16, requires_grad=True)
    carrier = td._EpGradReduceScatterCarrier.apply(x, None, None)
    x_q = torch.randn(g, d).to(torch.float8_e4m3fn)
    scale = torch.rand(g) + 0.5
    ids = torch.randint(0, g, (cap,), dtype=torch.int32)
    start_count_2 = torch.tensor([0, count], dtype=torch.int32)
    calls = []
    with mock.patch.dict(sys.modules, {_RAGGED_GATHER_TC: _fake_roe_gather_kernels(calls)}):
        routed, rows_q, rows_scale = _quantized_sort_gather(
            carrier, x_q, scale, ids, start_count_2
        )
        # The routed carrier has the routed rows' shape but no storage.
        assert routed.shape == (cap, d)
        assert routed.stride() == (0, 0)
        assert routed.dtype == torch.bfloat16
        assert routed.requires_grad
        # The gathered rows stay float8_e4m3fn: no int8 anywhere.
        assert rows_q.dtype == torch.float8_e4m3fn
        assert not rows_q.requires_grad and not rows_scale.requires_grad
        valid_ids = ids[:count].long()
        assert torch.equal(
            rows_q[:count].view(torch.uint8), x_q[valid_ids].view(torch.uint8)
        )
        assert bool((rows_q[count:].view(torch.uint8) == 0).all())
        assert rows_scale.shape == (cap, 1)
        torch.testing.assert_close(
            rows_scale[:count, 0], scale[valid_ids], rtol=0, atol=0
        )
        assert bool((rows_scale[count:] == 0).all())
        grad = torch.randn(cap, d, dtype=torch.bfloat16)
        routed.backward(grad)
    assert calls == [
        ("fwd", torch.float8_e4m3fn, (g, d)),
        ("bwd", torch.bfloat16, (cap, d)),
    ]
    expected = torch.zeros(g, d).index_add(0, valid_ids, grad[:count].float())
    torch.testing.assert_close(x.grad, expected.to(torch.bfloat16))


def test_roe_quantized_sort_gather_without_grad_skips_the_backward():
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    g, d, cap = 8, 128, 8
    x = torch.randn(g, d, dtype=torch.bfloat16)  # Needs no gradient.
    carrier = td._EpGradReduceScatterCarrier.apply(x, None, None)
    assert not carrier.requires_grad
    calls = []
    with mock.patch.dict(sys.modules, {_RAGGED_GATHER_TC: _fake_roe_gather_kernels(calls)}):
        routed, rows_q, _ = _quantized_sort_gather(
            carrier,
            torch.randn(g, d).to(torch.float8_e4m3fn),
            torch.ones(g),
            torch.arange(cap, dtype=torch.int32),
            torch.tensor([0, cap], dtype=torch.int32),
        )
    assert not routed.requires_grad
    assert routed.stride() == (0, 0)
    assert rows_q.dtype == torch.float8_e4m3fn
    assert [c[0] for c in calls] == ["fwd"]


def test_quantize_tokens_rowwise_returns_float8_rows_on_cpu():
    fp8 = pytest.importorskip(
        "torchtitan.experiments.tpu.kernels.fp8_expert_segment_matmul"
    )
    torch.manual_seed(4)
    x = torch.randn(6, 256, dtype=torch.bfloat16) * 3
    x[2] = 0  # An all-zero row gets the floored scale.
    x_q, scale = fp8.quantize_tokens_rowwise(x)
    assert x_q.dtype == torch.float8_e4m3fn
    assert x_q.shape == x.shape
    assert scale.dtype == torch.float32
    assert scale.shape == (6,)
    want = torch.clamp(
        x.float().abs().amax(dim=-1) / torch.finfo(torch.float8_e4m3fn).max,
        min=fp8.fp8_scale.MIN_SCALE,
    )
    torch.testing.assert_close(scale, want, rtol=0, atol=0)
    deq = x_q.float() * scale.unsqueeze(-1)
    assert float((deq - x.float()).norm() / x.float().norm()) < 0.05
    assert bool((x_q[2].float() == 0).all())


def test_pad_fp8_rows_keeps_float8_and_appends_zero_rows():
    fp8 = pytest.importorskip(
        "torchtitan.experiments.tpu.kernels.fp8_expert_segment_matmul"
    )
    x_q = torch.randn(6, 256).to(torch.float8_e4m3fn)
    assert fp8.pad_fp8_rows(x_q, 0) is x_q
    padded = fp8.pad_fp8_rows(x_q, 10)
    assert padded.dtype == torch.float8_e4m3fn
    assert padded.shape == (16, 256)
    assert torch.equal(padded[:6].view(torch.uint8), x_q.view(torch.uint8))
    assert bool((padded[6:].view(torch.uint8) == 0).all())


@pytest.mark.parametrize("ep_transport", ["all_to_all", "ragged_all_to_all"])
def test_quantize_token_all_gather_rejects_non_roe_transports(ep_transport):
    config = TpuAllToAllTokenDispatcher.Config(
        num_experts=8,
        top_k=2,
        ep_transport=ep_transport,
        ep_quantize_token_all_gather=True,
    )
    with pytest.raises(ValueError, match="ep_quantize_token_all_gather"):
        config.build()


@pytest.mark.parametrize("ep_transport", [None, "auto", "ring_of_experts"])
def test_quantize_token_all_gather_accepts_roe_capable_transports(ep_transport):
    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=8,
        top_k=2,
        ep_transport=ep_transport,
        ep_quantize_token_all_gather=True,
    ).build()
    assert dispatcher.ep_quantize_token_all_gather


def test_quantize_token_all_gather_warns_once_on_upstream_all_to_all():
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    # Unset transport, never passed through `use_expert_parallel`: upstream's
    # all-to-all dispatches BF16 tokens.
    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=8, top_k=2, ep_quantize_token_all_gather=True
    ).build()
    dispatcher.ep_mesh = _FakeEpMesh(2)
    x = torch.randn(4, 128)
    sentinel = object()
    with (
        mock.patch.object(
            AllToAllTokenDispatcher, "dispatch", return_value=sentinel
        ),
        mock.patch.object(td.logger, "warning") as warning,
    ):
        for _ in range(2):
            assert dispatcher.dispatch(x, None, None, None) is sentinel
    assert warning.call_count == 1
    assert "ep_quantize_token_all_gather has no effect" in warning.call_args[0][0]
    assert warning.call_args[0][2] == "all_to_all"


def test_quantize_token_all_gather_warns_when_auto_picks_ragged():
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=8,
        top_k=2,
        ep_transport="auto",
        ep_quantize_token_all_gather=True,
    ).build()
    dispatcher.ep_mesh = _FakeEpMesh(2)
    holder = torch.nn.Module()
    dispatcher.bind_ep_rank_holder(holder)
    x = torch.randn(4, 128)  # On CPU, "auto" cannot pick Ring-of-Experts.

    class _Stop(Exception):
        pass

    with (
        mock.patch.object(dispatcher, "_local_reorder", side_effect=_Stop),
        mock.patch.object(td.logger, "warning") as warning,
    ):
        for _ in range(2):
            with pytest.raises(_Stop):
                dispatcher.dispatch(x, None, None, None)
    assert warning.call_count == 1
    assert warning.call_args[0][1:] == ("auto", "ragged_all_to_all")

    # Without the flag there is nothing to warn about.
    dispatcher.ep_quantize_token_all_gather = False
    dispatcher._warned_unquantized_transport = False
    with mock.patch.object(td.logger, "warning") as warning:
        dispatcher._warn_unquantized_token_transport("ragged_all_to_all")
    warning.assert_not_called()


def test_dispatch_and_combine_carry_their_ep_annotations():
    """``dispatch``/``combine`` tag their FX nodes ``EP: dispatch``/``combine``.

    Graph passes (``is_ep_collective``) find the EP collectives by these tags,
    so they must stay on the methods themselves.
    """
    import torch.fx.traceback as fx_traceback

    # Unset transport under EP: both delegate to upstream's all-to-all.
    dispatcher = TpuAllToAllTokenDispatcher.Config(num_experts=8, top_k=2).build()
    dispatcher.ep_mesh = _FakeEpMesh(2)
    seen = {}

    def record(name):
        def fn(*args, **kwargs):
            del args, kwargs
            seen[name] = fx_traceback.current_meta.get("custom", {}).get("EP")
            return name

        return fn

    with (
        mock.patch.object(AllToAllTokenDispatcher, "dispatch", side_effect=record("dispatch")),
        mock.patch.object(AllToAllTokenDispatcher, "combine", side_effect=record("combine")),
    ):
        assert dispatcher.dispatch(None, None, None, None) == "dispatch"
        assert dispatcher.combine(None, None, None) == "combine"
    assert seen == {"dispatch": "dispatch", "combine": "combine"}
    assert not hasattr(
        TpuAllToAllTokenDispatcher._warn_unquantized_token_transport, "__wrapped__"
    )


def test_tpu_all_to_all_ep_mesh_fallback_pinning_and_clear():
    """``TpuAllToAllTokenDispatcher.ep_mesh`` falls back to SPMD unless pinned."""
    from types import SimpleNamespace
    from torchtitan.experiments.tpu.components import token_dispatcher as td
    from torchtitan.models.common.moe import GroupedExperts, RoutedExperts

    routed = TpuRoutedExperts.Config(
        inner_experts=GroupedExperts.Config(dim=8, hidden_dim=12, num_experts=2),
        token_dispatcher=TpuAllToAllTokenDispatcher.Config(num_experts=4, top_k=2),
    ).build()
    dispatcher = routed.token_dispatcher
    ambient_mesh = _FakeEpMesh(2)
    pinned_mesh = _FakeEpMesh(4)

    with mock.patch.object(
        td, "spmd_sparse_mesh", return_value={"ep": ambient_mesh}
    ):
        assert dispatcher.ep_mesh is ambient_mesh

    parallelism_context = SimpleNamespace(
        ep_enabled=True,
        get_optional_mesh=lambda name: pinned_mesh if name == "ep" else None,
    )
    with (
        mock.patch.object(td, "spmd_sparse_mesh", return_value=None),
        mock.patch.object(RoutedExperts, "_parallelize", return_value=routed),
    ):
        routed._parallelize(parallelism_context)
        assert dispatcher.ep_mesh is pinned_mesh

    dispatcher.ep_mesh = None
    with mock.patch.object(
        td, "spmd_sparse_mesh", return_value={"ep": ambient_mesh}
    ):
        assert dispatcher.ep_mesh is ambient_mesh


def _fake_ep_all_gather(calls=None, ep_size=2):
    """Stand-in for ``_ep_all_gather_impl``: ``ep_size`` copies along dim 0."""

    def gather(x, mesh, pg):
        del mesh, pg
        if calls is not None:
            calls.append((tuple(x.shape), x.dtype))
        return torch.cat([_bits(x.detach())] * ep_size).view(x.dtype)

    return gather


def _bits(t):
    """FP8 tensors as their raw bytes, for bit-exact compares; others as is."""
    return t.view(torch.uint8) if t.dtype.itemsize == 1 else t


def _fp8_tokens(num_tokens=6, hidden_dim=256, seed=11):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(num_tokens, hidden_dim, generator=g)
    # Rows spanning several decades, plus an all-zero row (scale floor).
    x = x * torch.logspace(-3, 3, num_tokens).unsqueeze(-1)
    x[1] = 0
    return x.bfloat16()


@pytest.mark.parametrize("rows_3d", [False, True])
def test_ep_all_gather_fp8_rows_default_is_the_e4m3_token_all_gather(rows_3d):
    from torchtitan.experiments.tpu.components import token_dispatcher as td
    from torchtitan.experiments.tpu.kernels.fp8_expert_segment_matmul import (
        quantize_tokens_rowwise,
    )

    x = _fp8_tokens().requires_grad_()
    calls = []
    with mock.patch.object(td, "_ep_all_gather_impl", _fake_ep_all_gather(calls)):
        q_all, scale_all = td.ep_all_gather_fp8_rows(x, object(), None, rows_3d=rows_3d)

    # The default format is today's token all-gather: float8_e4m3fn rows from
    # `quantize_tokens_rowwise`, then their 1D FP32 scales, bit for bit.
    q, scale = quantize_tokens_rowwise(x)
    if rows_3d:
        q = q.reshape(6, 2, 128)
    assert calls == [(tuple(q.shape), torch.float8_e4m3fn), ((6,), torch.float32)]
    assert q_all.dtype == torch.float8_e4m3fn
    assert torch.equal(_bits(q_all), torch.cat([_bits(q), _bits(q)]))
    assert torch.equal(scale_all, torch.cat([scale, scale]))
    assert not q_all.requires_grad and not scale_all.requires_grad
    expected_scale = (
        x.detach().float().abs().amax(-1) / torch.finfo(torch.float8_e4m3fn).max
    ).clamp(min=torch.finfo(torch.float32).tiny)
    assert torch.equal(scale, expected_scale)


def test_ep_all_gather_fp8_rows_e5m2_round_trips():
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    x = _fp8_tokens()
    with mock.patch.object(td, "_ep_all_gather_impl", _fake_ep_all_gather()):
        q_all, scale_all = td.ep_all_gather_fp8_rows(
            x, object(), None, fp8_dtype=torch.float8_e5m2
        )
        q_e4m3, _ = td.ep_all_gather_fp8_rows(x, object(), None)

    assert q_all.dtype == torch.float8_e5m2 and q_all.shape == (12, 256)
    assert scale_all.dtype == torch.float32 and scale_all.shape == (12,)
    xf = x.float()
    scale = (xf.abs().amax(-1) / torch.finfo(torch.float8_e5m2).max).clamp(
        min=torch.finfo(torch.float32).tiny
    )
    assert torch.equal(scale_all[:6], scale)
    # The bytes are e5m2's, not e4m3's.
    expected_q = (xf / scale.unsqueeze(-1)).to(torch.float8_e5m2)
    assert torch.equal(_bits(q_all[:6]), _bits(expected_q))
    assert q_e4m3.dtype == torch.float8_e4m3fn
    assert not torch.equal(_bits(q_all), _bits(q_e4m3))
    # Round trip within e5m2's rounding: half an ulp of a 2-bit mantissa
    # (2^-3 relative) for normals, half the subnormal step (2^-17 * scale).
    deq = q_all.float() * scale_all.unsqueeze(-1)
    bound = 2.0**-3 * xf.abs() + 2.0**-17 * scale.unsqueeze(-1)
    assert torch.all((deq[:6] - xf).abs() <= bound)
    assert torch.equal(deq[6:], deq[:6])
    assert torch.all(deq[1] == 0)


def test_ep_all_gather_fp8_rows_pad_rows_to():
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    # D = 7168 -> 56 blocks of 128, padded to 64 (e.g. SparseCore 64-block layout).
    g = torch.Generator().manual_seed(17)
    x = torch.randn(4, 7168, generator=g).bfloat16()
    x[1] = 0
    for fp8_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        calls = []
        with mock.patch.object(td, "_ep_all_gather_impl", _fake_ep_all_gather(calls)):
            q_pad, scale_pad = td.ep_all_gather_fp8_rows(
                x, object(), None, fp8_dtype=fp8_dtype, rows_3d=True, pad_rows_to=64
            )
            q_ref, scale_ref = td.ep_all_gather_fp8_rows(
                x, object(), None, fp8_dtype=fp8_dtype, rows_3d=True
            )
        assert calls[:2] == [((4, 64, 128), fp8_dtype), ((4,), torch.float32)]
        assert q_pad.shape == (8, 64, 128) and q_pad.dtype == fp8_dtype
        assert torch.equal(_bits(q_pad[:, :56, :]), _bits(q_ref))
        assert bool((_bits(q_pad[:, 56:, :]) == 0).all())
        assert torch.equal(scale_pad, scale_ref)

    # Already aligned: no padding added.
    x_small = _fp8_tokens()  # [6, 256] -> 2 blocks of 128
    with mock.patch.object(td, "_ep_all_gather_impl", _fake_ep_all_gather()):
        q_aligned, _ = td.ep_all_gather_fp8_rows(
            x_small, object(), None, rows_3d=True, pad_rows_to=2
        )
    assert q_aligned.shape == (12, 2, 128)

    with pytest.raises(ValueError, match="rows_3d"):
        td.ep_all_gather_fp8_rows(x_small, object(), None, rows_3d=False, pad_rows_to=64)
    for bad in (0, -4, True):
        with pytest.raises(ValueError, match="pad_rows_to"):
            td.ep_all_gather_fp8_rows(
                x_small, object(), None, rows_3d=True, pad_rows_to=bad
            )


def test_tpu_all_to_all_config_wires_fp8_token_gather():
    class _Custom(RoEFp8TokenGather):
        pass

    custom = _Custom()
    dispatcher = _quantized_roe_dispatcher(fp8_token_gather=custom)
    assert dispatcher.fp8_token_gather is custom

    default_dispatcher = _quantized_roe_dispatcher()
    assert type(default_dispatcher.fp8_token_gather) is RoEFp8TokenGather


def test_quantize_tokens_rowwise_rejects_other_dtypes():
    from torchtitan.experiments.tpu.kernels.fp8_expert_segment_matmul import (
        quantize_tokens_rowwise,
    )

    with pytest.raises(ValueError, match="float8_e5m2"):
        quantize_tokens_rowwise(torch.zeros(2, 128), torch.int8)


def _quantized_roe_dispatcher(**overrides):
    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=4,
        top_k=2,
        ep_transport="ring_of_experts",
        ep_quantize_token_all_gather=True,
        **overrides,
    ).build()
    mesh = mock.Mock()
    mesh.size.return_value = 2
    mesh.get_group.return_value = None
    dispatcher.ep_mesh = mesh
    return dispatcher


@pytest.mark.parametrize("roe_3d_tokens", [False, True])
def test_dispatch_roe_ag_quantized_token_all_gather_unchanged(roe_3d_tokens):
    from torchtitan.experiments.tpu.components import token_dispatcher as td
    from torchtitan.experiments.tpu.kernels.fp8_expert_segment_matmul import (
        quantize_tokens_rowwise,
    )

    dispatcher = _quantized_roe_dispatcher(roe_3d_tokens=roe_3d_tokens)
    x = _fp8_tokens().requires_grad_()
    scores = torch.rand(6, 2, requires_grad=True)
    ids = torch.randint(0, 4, (6, 2))
    calls = []
    with mock.patch.object(td, "_ep_all_gather_impl", _fake_ep_all_gather(calls)):
        (x_all_q, x_scale_G, carrier), scores_all, ids_all = (
            dispatcher.dispatch_roe_ag(x, scores, ids)
        )

    # Same collectives, in the same order, on the same bytes as the inline
    # quantize + all-gather that `ep_all_gather_fp8_rows` replaced.
    q, scale = quantize_tokens_rowwise(x)
    q_ep = q.reshape(6, 2, 128) if roe_3d_tokens else q
    assert calls[:2] == [
        (tuple(q_ep.shape), torch.float8_e4m3fn),
        ((6,), torch.float32),
    ]
    assert torch.equal(_bits(x_all_q), torch.cat([_bits(q_ep), _bits(q_ep)]))
    assert torch.equal(x_scale_G, torch.cat([scale, scale]))
    assert carrier.shape == ((12, 2, 128) if roe_3d_tokens else (12, 256))
    assert carrier.requires_grad
    assert scores_all.shape == (12, 2) and ids_all.shape == (12, 2)


def _recording_roe_gather_kernels(calls=None):
    """Pure-PyTorch ``ragged_gather_tc`` entry points of the FP8 token gather.

    ``_roe_gather_fwd`` gathers rows (zero past the count) and
    ``_roe_gather_bwd`` sums each routed row's gradient into its token, as the
    Pallas kernels do; ``safe_gather_block_size`` caps the block at 4 rows (below
    ``cap = 8``) so the tests see the clamp. When ``calls`` is given, every call
    is appended to it (pass ``None`` under ``torch.compile`` to avoid side effects).
    """
    import types

    fake = types.ModuleType(_RAGGED_GATHER_TC)

    def roe_3d_tokens_unpadded(hidden_dim, itemsize):
        if calls is not None:
            calls.append(("unpadded_3d", hidden_dim, itemsize))
        if hidden_dim <= 0 or hidden_dim % 128:
            return False
        packed_row_tile = max(8, 32 // itemsize)
        return (hidden_dim // 128) % packed_row_tile == 0

    def roe_gather_out_2d(cap, itemsize, zero_pad_tail):
        if calls is not None:
            calls.append(("out_2d", cap, itemsize, zero_pad_tail))
        return not zero_pad_tail

    def safe_gather_block_size(
        hidden_dim, itemsize, requested_block_size=1024, *, out_2d=False
    ):
        if calls is not None:
            calls.append(("block", hidden_dim, itemsize, requested_block_size, out_2d))
        return min(requested_block_size, 4)

    def _roe_gather_fwd(x_all, ids, start_count_2, cap, block, zero_pad_tail):
        if calls is not None:
            calls.append(("fwd", x_all, ids, start_count_2, cap, block, zero_pad_tail))
        rows = x_all.reshape(x_all.shape[0], -1)[ids.long()]
        valid = (torch.arange(cap) < start_count_2[1]).unsqueeze(-1)
        return torch.where(valid, rows, torch.zeros_like(rows))

    def _roe_gather_bwd(grad_RD, start_count_2, src_rows, tokens, blocks, *sizes):
        num_indices, num_out_tokens, top_k, reduce_block, out_3d = sizes
        if calls is not None:
            calls.append(("bwd", grad_RD, src_rows, tokens, blocks, *sizes))
        # `src_rows` holds each routed row's token id in these tests.
        valid = (torch.arange(grad_RD.shape[0]) < start_count_2[1]).unsqueeze(-1)
        rows = torch.where(valid, grad_RD.float(), 0)
        out = rows.new_zeros(num_out_tokens, grad_RD.shape[1])
        return out.index_add(0, src_rows.long(), rows).to(grad_RD.dtype)

    for fn in (
        roe_3d_tokens_unpadded,
        roe_gather_out_2d,
        safe_gather_block_size,
        _roe_gather_fwd,
        _roe_gather_bwd,
    ):
        setattr(fake, fn.__name__, fn)
    return fake


def _run_quantized_sort_gather(token_gather, *, zero_pad_tail=False):
    """``_RoEQuantizedSortGather`` on 2 x 6 tokens (EP 2, D = 256, cap = 8).

    Runs forward, then backward with a BF16 gradient on ``lhs_carrier``.
    Returns ``(lhs_q, lhs_scale, x.grad, calls, inputs)``.
    """
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    calls = []
    x = _fp8_tokens().requires_grad_()
    with mock.patch.object(td, "_ep_all_gather_impl", _fake_ep_all_gather()):
        x_all_q, x_scale_G = td.ep_all_gather_fp8_rows(x, object(), None)
    ids = torch.tensor([3, 0, 7, 7, 11, 5, 0, 0], dtype=torch.int32)
    start_count_2 = torch.tensor([0, 6], dtype=torch.int32)
    tokens_tbl = torch.tensor([11, 13], dtype=torch.int32)
    blocks_tbl = torch.tensor([22, 24], dtype=torch.int32)
    grad = torch.randn(8, 256, generator=torch.Generator().manual_seed(5))
    grad = grad.bfloat16()
    mesh = mock.Mock()
    mesh.size.return_value = 2
    scatter = lambda g, mesh, pg: g.reshape(2, 6, *g.shape[1:]).sum(0)
    with (
        mock.patch.dict(sys.modules, {_RAGGED_GATHER_TC: _recording_roe_gather_kernels(calls)}),
        mock.patch.object(td, "_ep_reduce_scatter_sum_impl", scatter),
    ):
        carrier = td._EpGradReduceScatterCarrier.apply(x, mesh, None)
        lhs_carrier, lhs_q, lhs_scale = td._RoEQuantizedSortGather.apply(
            carrier,
            x_all_q,
            x_scale_G,
            ids,
            start_count_2,
            ids,  # src_rows: the fake backward reads token ids from it.
            tokens_tbl,
            blocks_tbl,
            token_gather,
            8,  # cap
            2,  # top_k
            1024,  # requested gather block
            16,  # reduce block
            zero_pad_tail,
            False,  # bwd_out_3d
        )
        assert lhs_carrier.shape == (8, 256) and lhs_carrier.requires_grad
        assert not lhs_q.requires_grad and not lhs_scale.requires_grad
        lhs_carrier.backward(grad)
    return lhs_q, lhs_scale, x.grad, calls, (x_all_q, x_scale_G, ids, grad)


@pytest.mark.parametrize("zero_pad_tail", [False, True])
def test_quantized_sort_gather_default_path_unchanged(zero_pad_tail):
    lhs_q, lhs_scale, x_grad, calls, inputs = _run_quantized_sort_gather(
        RoEFp8TokenGather(), zero_pad_tail=zero_pad_tail
    )
    x_all_q, x_scale_G, ids, grad = inputs
    # Same kernel calls as before the hook: the 1-byte block clamp, then
    # `_roe_gather_fwd` on the float8 rows; `_roe_gather_bwd` in backward.
    assert [c[0] for c in calls] == ["out_2d", "block", "fwd", "bwd"]
    assert calls[0] == ("out_2d", 8, 1, zero_pad_tail)
    assert calls[1] == ("block", 256, 1, 1024, not zero_pad_tail)
    _, fwd_x, fwd_ids, _, fwd_cap, fwd_block, fwd_zpt = calls[2]
    assert fwd_x.dtype == torch.float8_e4m3fn
    assert torch.equal(_bits(fwd_x), _bits(x_all_q))
    assert fwd_ids is ids and (fwd_cap, fwd_block, fwd_zpt) == (8, 4, zero_pad_tail)
    assert calls[3][5:] == (8, 12, 2, 16, False)
    # The gathered rows and scales are the routed tokens', zero past count.
    rows = x_all_q[ids.long()]
    expected_q = torch.where(
        (torch.arange(8) < 6).unsqueeze(-1), rows, torch.zeros_like(rows)
    )
    assert lhs_q.dtype == torch.float8_e4m3fn
    assert torch.equal(_bits(lhs_q), _bits(expected_q))
    expected_scale = torch.where(torch.arange(8) < 6, x_scale_G[ids.long()], 0)
    assert torch.equal(lhs_scale, expected_scale.unsqueeze(-1))
    # dInput: each valid routed row's gradient summed into its token, then
    # reduce-scattered over the two ranks.
    g_all = torch.zeros(12, 256).index_add(0, ids[:6].long(), grad[:6].float())
    g_all = g_all.bfloat16()
    torch.testing.assert_close(x_grad, g_all[:6] + g_all[6:])


class _PackedBf16TokenGather(RoEFp8TokenGather):
    """Toy BF16-packed wire: two e4m3 bytes per BF16 lane, unpacked on gather.

    Pairs column ``j`` with column ``j + D // 2``, as a packed wire would (an
    elementwise pack: no relayout along the lanes). Pure PyTorch on the
    integer bits, for CPU tests only.
    """

    def __init__(self):
        self.calls = []

    def all_gather(self, x_TD, ep_mesh, pg, *, rows_3d):
        from torchtitan.experiments.tpu.components import token_dispatcher as td
        from torchtitan.experiments.tpu.kernels.fp8_expert_segment_matmul import (
            quantize_tokens_rowwise,
        )

        self.calls.append(("all_gather", rows_3d))
        q, scale = quantize_tokens_rowwise(x_TD)
        lo, hi = q.view(torch.uint8).to(torch.int32).chunk(2, dim=1)
        bits = lo + 256 * hi
        bits = torch.where(bits >= 32768, bits - 65536, bits).to(torch.int16)
        packed = bits.view(torch.bfloat16)
        if rows_3d:
            packed = packed.reshape(packed.shape[0], -1, 128)
        return (
            td._ep_all_gather_impl(packed, ep_mesh, pg),
            td._ep_all_gather_impl(scale, ep_mesh, pg),
        )

    def gather_rows(self, wire_all, ids, start_count_2, **kwargs):
        self.calls.append(("gather_rows", wire_all.dtype, kwargs))
        bits = wire_all.reshape(wire_all.shape[0], -1).view(torch.int16)
        rows = bits[ids.long()].to(torch.int32)
        lo, hi = rows & 0xFF, (rows >> 8) & 0xFF
        q = torch.cat([lo, hi], dim=1).to(torch.uint8).view(torch.float8_e4m3fn)
        valid = (torch.arange(kwargs["cap"]) < start_count_2[1]).unsqueeze(-1)
        return torch.where(valid, q, torch.zeros_like(q))


def test_quantized_sort_gather_uses_a_custom_wire():
    sentinel = torch.full((8, 256), 7.0).to(torch.float8_e4m3fn)

    class _Custom(RoEFp8TokenGather):
        def __init__(self):
            self.seen = []

        def gather_rows(self, wire_all, ids, start_count_2, **kwargs):
            self.seen.append((wire_all, ids, start_count_2, kwargs))
            return sentinel

    custom = _Custom()
    lhs_q, lhs_scale, x_grad, calls, (x_all_q, _, ids, _) = _run_quantized_sort_gather(
        custom
    )
    # The custom gather replaced the default one, and its rows reach the GEMM.
    assert lhs_q.dtype == torch.float8_e4m3fn
    assert torch.equal(_bits(lhs_q), _bits(sentinel))
    assert "fwd" not in [c[0] for c in calls]
    [(wire_all, seen_ids, seen_sc, kwargs)] = custom.seen
    assert torch.equal(_bits(wire_all), _bits(x_all_q))
    assert seen_ids is ids
    assert torch.equal(seen_sc, torch.tensor([0, 6], dtype=torch.int32))
    assert kwargs == dict(
        cap=8, hidden_dim=256, gather_block_size=1024, zero_pad_tail=False
    )
    assert lhs_scale.shape == (8, 1) and x_grad is not None


@pytest.mark.parametrize("roe_3d_tokens", [False, True])
def test_bf16_packed_wire_plugs_in_with_the_same_rows(roe_3d_tokens):
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    def dispatch(token_gather):
        dispatcher = _quantized_roe_dispatcher(roe_3d_tokens=roe_3d_tokens)
        if token_gather is not None:
            dispatcher.fp8_token_gather = token_gather
        x = _fp8_tokens().requires_grad_()
        scores = torch.rand(6, 2, generator=torch.Generator().manual_seed(1))
        ids = torch.randint(0, 4, (6, 2), generator=torch.Generator().manual_seed(2))
        with mock.patch.object(td, "_ep_all_gather_impl", _fake_ep_all_gather()):
            (wire_all, scale_all, carrier), _, _ = dispatcher.dispatch_roe_ag(
                x, scores, ids
            )
        token_ids = torch.tensor([3, 0, 7, 7, 11, 5, 0, 0], dtype=torch.int32)
        with mock.patch.dict(
            sys.modules, {_RAGGED_GATHER_TC: _recording_roe_gather_kernels(None)}
        ):
            _, lhs_q, lhs_scale = td._RoEQuantizedSortGather.apply(
                carrier,
                wire_all,
                scale_all,
                token_ids,
                torch.tensor([0, 6], dtype=torch.int32),
                token_ids,
                token_ids.new_zeros(1),
                token_ids.new_zeros(1),
                dispatcher.fp8_token_gather,
                8,
                2,
                dispatcher.roe_gather_block_size,
                16,
                False,
                roe_3d_tokens,
            )
        return wire_all, lhs_q, lhs_scale

    default_wire, default_q, default_scale = dispatch(None)
    packed = _PackedBf16TokenGather()
    packed_wire, packed_q, packed_scale = dispatch(packed)
    # BF16 on the wire, half as many elements per row, same bytes.
    assert default_wire.dtype == torch.float8_e4m3fn
    assert packed_wire.dtype == torch.bfloat16
    assert packed_wire.numel() * 2 == default_wire.numel()
    assert packed_wire.shape[1:] == ((1, 128) if roe_3d_tokens else (128,))
    # The unpacking gather hands the GEMM the same e4m3 rows and scales.
    assert packed_q.dtype == default_q.dtype == torch.float8_e4m3fn
    assert torch.equal(_bits(packed_q), _bits(default_q))
    assert torch.equal(packed_scale, default_scale)
    assert [c[0] for c in packed.calls] == ["all_gather", "gather_rows"]
    assert packed.calls[0] == ("all_gather", roe_3d_tokens)
    assert packed.calls[1][1] == torch.bfloat16


class _RecordingGatherBwd(RoEFp8TokenGather):
    """Default forward; ``gather_bwd`` records its inputs, returns ``result``."""

    def __init__(self, result):
        self.result = result
        self.seen = []

    def gather_bwd(self, grad_routed_RD, args):
        self.seen.append((grad_routed_RD, args))
        return self.result


def test_quantized_sort_gather_uses_a_custom_backward():
    from torchtitan.experiments.tpu.components.token_dispatcher import (
        RoEGatherBwdArgs,
    )

    token_grad = torch.arange(12 * 256, dtype=torch.float32).reshape(12, 256)
    custom = _RecordingGatherBwd(token_grad.bfloat16())
    _, _, x_grad, calls, (_, _, ids, grad) = _run_quantized_sort_gather(custom)

    # The custom backward replaced `_roe_gather_bwd`, got the routed rows'
    # gradient and the routing tables, and its output is what reaches x
    # (through the EP reduce-scatter).
    assert "bwd" not in [c[0] for c in calls]
    [(seen_grad, args)] = custom.seen
    assert isinstance(args, RoEGatherBwdArgs)
    assert torch.equal(seen_grad, grad) and seen_grad.is_contiguous()
    assert torch.equal(args.start_count_2, torch.tensor([0, 6], dtype=torch.int32))
    assert torch.equal(args.src_rows, ids)
    assert torch.equal(args.tokens, torch.tensor([11, 13], dtype=torch.int32))
    assert torch.equal(args.blocks, torch.tensor([22, 24], dtype=torch.int32))
    assert args[4:] == (8, 12, 2, 16, False)
    token_grad = token_grad.bfloat16()
    torch.testing.assert_close(x_grad, token_grad[:6] + token_grad[6:])


def test_dispatch_roe_ag_auto_3d_resolves_1byte_for_fp8():
    """With ``roe_3d_tokens=None``, FP8 rows resolve 3D with itemsize 1 (not BF16's 2)."""
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    # D = 2048 -> 16 blocks of 128: unpadded 3D for 2-byte BF16 (tile 16),
    # but 2D for 1-byte FP8 (tile 32).
    dispatcher = _quantized_roe_dispatcher(roe_3d_tokens=None)
    x = torch.randn(4, 2048, dtype=torch.bfloat16, requires_grad=True)
    scores = torch.rand(4, 2, requires_grad=True)
    ids = torch.randint(0, 4, (4, 2))
    calls = []
    kernel_calls = []
    with (
        mock.patch.dict(
            sys.modules,
            {_RAGGED_GATHER_TC: _recording_roe_gather_kernels(kernel_calls)},
        ),
        mock.patch.object(td, "_ep_all_gather_impl", _fake_ep_all_gather(calls)),
    ):
        (x_all_q, x_scale_G, carrier), _, _ = dispatcher.dispatch_roe_ag(
            x, scores, ids
        )
    assert ("unpadded_3d", 2048, 1) in kernel_calls
    assert ("unpadded_3d", 2048, 2) in kernel_calls
    assert calls[0] == ((4, 2048), torch.float8_e4m3fn)
    assert x_all_q.shape == (8, 2048)
    assert x_scale_G.shape == (8,)
    assert carrier.shape == (8, 16, 128)


@pytest.mark.parametrize("mode", ["default", "custom"])
def test_quantized_sort_gather_compiles_fullgraph(monkeypatch, mode):
    """``_RoEQuantizedSortGather.apply`` with ``RoEFp8TokenGather`` compiles under ``fullgraph=True``."""
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    fake_mod = _recording_roe_gather_kernels(None)
    monkeypatch.setitem(sys.modules, _RAGGED_GATHER_TC, fake_mod)
    monkeypatch.setattr(
        td,
        "_ep_reduce_scatter_sum_impl",
        lambda g, mesh, pg: g.reshape(2, 6, *g.shape[1:]).sum(0),
    )

    class _CustomGather(RoEFp8TokenGather):
        def gather_rows(
            self,
            wire_all,
            token_ids_sorted_cap,
            start_count_2,
            *,
            cap,
            hidden_dim,
            gather_block_size,
            zero_pad_tail,
        ):
            del start_count_2, cap, hidden_dim, gather_block_size, zero_pad_tail
            return wire_all[token_ids_sorted_cap.long()]

        def gather_bwd(self, grad_routed_RD, args):
            out = grad_routed_RD.new_zeros(
                args.num_out_tokens, grad_routed_RD.shape[1]
            )
            return out.index_add(0, args.src_rows.long(), grad_routed_RD)

    hook = {
        "default": RoEFp8TokenGather(),
        "custom": _CustomGather(),
    }[mode]

    class _Mesh:
        def size(self):
            return 2

    mesh = _Mesh()

    def fn(x, x_all_q, x_scale_G, ids, start_count_2, src_rows, tokens, blocks):
        carrier = td._EpGradReduceScatterCarrier.apply(x, mesh, None)
        lhs_carrier, lhs_q, lhs_scale = td._RoEQuantizedSortGather.apply(
            carrier,
            x_all_q,
            x_scale_G,
            ids,
            start_count_2,
            src_rows,
            tokens,
            blocks,
            hook,
            8,
            2,
            1024,
            16,
            False,
            False,
        )
        return lhs_carrier, lhs_q, lhs_scale

    x = _fp8_tokens().requires_grad_()
    with mock.patch.object(td, "_ep_all_gather_impl", _fake_ep_all_gather()):
        x_all_q, x_scale_G = td.ep_all_gather_fp8_rows(x, object(), None)
    ids = torch.tensor([3, 0, 7, 7, 11, 5, 0, 0], dtype=torch.int32)
    start_count_2 = torch.tensor([0, 6], dtype=torch.int32)
    src_rows = ids.clone()
    tokens_tbl = torch.tensor([11], dtype=torch.int32)
    blocks_tbl = torch.tensor([22], dtype=torch.int32)

    x_eager = x.detach().clone().requires_grad_()
    eager_carrier, eager_q, eager_scale = fn(
        x_eager,
        x_all_q,
        x_scale_G,
        ids,
        start_count_2,
        src_rows,
        tokens_tbl,
        blocks_tbl,
    )
    grad_out = torch.randn(
        8, 256, generator=torch.Generator().manual_seed(13)
    ).bfloat16()
    eager_carrier.backward(grad_out)

    compiled = torch.compile(fn, fullgraph=True, backend="aot_eager")
    lhs_carrier, lhs_q, lhs_scale = compiled(
        x, x_all_q, x_scale_G, ids, start_count_2, src_rows, tokens_tbl, blocks_tbl
    )
    lhs_carrier.backward(grad_out)

    assert lhs_q.dtype == torch.float8_e4m3fn and lhs_q.shape == (8, 256)
    assert lhs_scale.dtype == torch.float32 and lhs_scale.shape == (8, 1)
    assert torch.equal(_bits(lhs_q), _bits(eager_q))
    assert torch.equal(lhs_scale, eager_scale)
    assert x.grad is not None and x.grad.shape == x.shape
    assert x_eager.grad is not None
    torch.testing.assert_close(x.grad, x_eager.grad)
    assert float(x_eager.grad.abs().sum()) > 0


def _routing_bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32 if t.element_size() == 4 else torch.int16)


def _bf16_float_round_trip(t: torch.Tensor) -> torch.Tensor:
    """A BF16 -> FP32 -> BF16 trip as a TPU may run it on a BF16 buffer.

    Flushes subnormals to zero and canonicalizes NaNs, which a
    pure-data-movement path would not.
    """
    if t.dtype != torch.bfloat16:
        return t
    exponent = (t.view(torch.int16).to(torch.int32) >> 7) & 0xFF
    out = t.float()
    out = torch.where(exponent == 0, torch.zeros_like(out), out)
    out = torch.where(torch.isnan(out), torch.full_like(out, float("nan")), out)
    return out.bfloat16()


@pytest.mark.parametrize("scores_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("row_shape", [(2, 128), (256,)])
@pytest.mark.parametrize("float_round_trip", [False, True])
def test_pack_routing_rows_round_trips_bits(
    scores_dtype, row_shape, float_round_trip
):
    """Bit-exact round trip, also through a flushing BF16 -> FP32 -> BF16 trip.

    Every packed word is a normal BF16 number, so no subnormal, NaN or
    infinity reaches the buffer even for those score bits and small ids.
    """
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    num_ranks, num_tokens, top_k = 3, 7, 4
    generator = torch.Generator().manual_seed(31)
    scores = torch.randn(
        num_ranks * num_tokens, top_k, generator=generator
    ).to(scores_dtype)
    # Bit patterns a value-preserving path could change: signed zero,
    # subnormals, infinities and NaN payloads.
    specials = torch.tensor(
        [-0.0, 1e-40, -1e-45, float("inf"), float("-inf"), float("nan")]
    ).to(scores_dtype)
    scores.view(-1)[: specials.numel()] = specials
    if scores_dtype == torch.float32:
        scores.view(torch.int32).view(-1)[specials.numel()] = 0x7FC12345
    ids = torch.randint(0, 512, (num_ranks * num_tokens, top_k), generator=generator)
    ids.view(-1)[:3] = torch.tensor([0, 513, 2**12 - 1])

    row_elems = 256
    num_rows = td.roe_routing_pad_rows(num_tokens, row_elems, top_k, scores_dtype)
    assert (num_tokens + num_rows) % 16 == 0
    rows = torch.stack(
        [
            td.pack_routing_rows(
                scores[r * num_tokens : (r + 1) * num_tokens],
                ids[r * num_tokens : (r + 1) * num_tokens],
                num_rows,
                row_shape,
                torch.bfloat16,
            )
            for r in range(num_ranks)
        ]
    )
    assert rows.dtype == torch.bfloat16
    assert rows.shape == (num_ranks, num_rows, *row_shape)
    words = num_tokens * top_k
    num_fields = 4 if scores_dtype == torch.float32 else 3
    slab = -(-words // row_elems) * row_elems
    # Field-major: one slab of whole rows per 12-bit field.
    used = rows.reshape(num_ranks, -1)[:, : num_fields * slab]
    used = used.reshape(num_ranks, num_fields, slab)[..., :words].float()
    assert torch.isfinite(used).all()
    assert ((used.abs() >= 2**-15) & (used.abs() < 2)).all()
    if float_round_trip:
        rows = _bf16_float_round_trip(rows)
    got_scores, got_ids = td.unpack_routing_rows(
        rows, num_tokens=num_tokens, top_k=top_k, scores_dtype=scores_dtype
    )
    assert got_scores.dtype == scores_dtype and got_ids.dtype == torch.int32
    assert torch.equal(_routing_bits(got_scores), _routing_bits(scores))
    assert torch.equal(got_ids, ids.to(torch.int32))


@pytest.mark.parametrize(
    "num_tokens, row_elems, top_k, scores_dtype, expected",
    [
        # Qwen3.5-397B: 4096 tokens/microbatch, D = 4096, top-10, FP32 scores:
        # 40 rows of 4 * 10 words per token, rounded up to 4096 + 48 rows.
        (4096, 4096, 10, torch.float32, 48),
        (4096, 4096, 10, torch.bfloat16, 32),
        (6, 256, 2, torch.float32, 10),
        (16, 128, 8, torch.float32, 16),
    ],
)
def test_roe_routing_pad_rows(num_tokens, row_elems, top_k, scores_dtype, expected):
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    rows = td.roe_routing_pad_rows(num_tokens, row_elems, top_k, scores_dtype)
    assert rows == expected
    num_fields = 4 if scores_dtype == torch.float32 else 3
    assert rows >= num_fields * -(-num_tokens * top_k // row_elems)
    assert (num_tokens + rows) % 16 == 0


def test_fused_routing_all_gather_traces_with_same_width_bitcasts():
    """One rank: the fused all-gather returns the inputs, and traces.

    Its packing only bitcasts between same-width dtypes (no element-count
    changing ``view(dtype)``), and backward returns the token and score
    gradients unchanged with one rank.
    """
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    num_tokens, top_k = 6, 2
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(num_tokens, 2, 128, generator=generator).bfloat16()
    scores = torch.rand(num_tokens, top_k, generator=generator)
    ids = torch.randint(0, 64, (num_tokens, top_k), generator=generator)
    pad = td.roe_routing_pad_rows(num_tokens, 256, top_k, scores.dtype)

    def fn(x, scores, ids):
        return td._EpAllGatherWithRouting.apply(x, scores, ids, pad, None, None)

    x_eager = x.clone().requires_grad_()
    scores_eager = scores.clone().requires_grad_()
    gathered, scores_all, ids_all = fn(x_eager, scores_eager, ids)
    assert gathered.shape == (num_tokens + pad, 2, 128)
    assert torch.equal(gathered[:num_tokens], x)
    assert torch.equal(scores_all, scores)
    assert torch.equal(ids_all, ids.to(torch.int32))
    assert not ids_all.requires_grad
    grad = torch.randn(gathered.shape, generator=generator).bfloat16()
    grad_scores = torch.randn(scores.shape, generator=generator)
    torch.autograd.backward([gathered, scores_all], [grad, grad_scores])
    assert torch.equal(x_eager.grad, grad[:num_tokens])
    assert torch.equal(scores_eager.grad, grad_scores)

    graph = make_fx(fn)(x, scores, ids)
    widths = []
    for node in graph.graph.nodes:
        if node.target == torch.ops.aten.view.dtype:
            src = node.args[0].meta["val"]
            widths.append((src.element_size(), node.meta["val"].element_size()))
    assert widths and all(a == b for a, b in widths), widths
    # Lane-dense layout: no tensor has the 12-bit fields (4) as its minor
    # dimension, and the only [., top_k] tensors are the inputs and outputs.
    fields_minor = [
        tuple(node.meta["val"].shape)
        for node in graph.graph.nodes
        if isinstance(node.meta.get("val"), torch.Tensor)
        and node.meta["val"].dim() >= 2
        and node.meta["val"].shape[-1] == 4
    ]
    assert not fields_minor, fields_minor
    traced = graph(x, scores, ids)
    assert torch.equal(traced[0], gathered.detach())
    assert torch.equal(traced[1], scores)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(ep_quantize_token_all_gather=True), "ep_quantize_token_all_gather"),
        (dict(ep_overflow_mode="chunked"), "chunked"),
        (dict(num_experts=2**12), "12 bits"),
    ],
)
def test_fused_routing_token_all_gather_rejects_unsupported(kwargs, match):
    config = dict(num_experts=8, top_k=2, roe_fuse_routing_into_token_ag=True)
    config.update(kwargs)
    with pytest.raises(ValueError, match=match):
        TpuAllToAllTokenDispatcher.Config(**config).build()


def test_presort_routing_validation_and_autograd():
    """``roe_presort_routing`` validates prerequisites and preserves backward grads."""
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    with pytest.raises(ValueError, match="roe_fuse_routing_into_token_ag"):
        TpuAllToAllTokenDispatcher.Config(
            num_experts=8, top_k=2, roe_presort_routing=True
        ).build()

    # Valid config builds cleanly.
    disp = TpuAllToAllTokenDispatcher.Config(
        num_experts=16,
        top_k=4,
        roe_fuse_routing_into_token_ag=True,
        roe_presort_routing=True,
    ).build()
    assert disp.roe_presort_routing

    # Autograd parity for _EpAllGatherWithPresortedRouting (ep_size=1 on CPU).
    gen = torch.Generator().manual_seed(17)
    num_tokens, top_k, dim = 32, 4, 256
    x = torch.randn(num_tokens, 2, 128, generator=gen, dtype=torch.bfloat16)
    scores = torch.randn(num_tokens, top_k, generator=gen, dtype=torch.float32)
    ids = torch.randint(0, 16, (num_tokens, top_k), generator=gen)
    pad = td.roe_presort_routing_pad_rows(
        num_tokens, dim, top_k, ep_size=1, scores_dtype=scores.dtype
    )

    x_req = x.clone().requires_grad_()
    scores_req = scores.clone().requires_grad_()
    gathered, scores_carrier, routing_rows = (
        td._EpAllGatherWithPresortedRouting.apply(
            x_req, scores_req, ids, pad, 16, 1, None, None
        )
    )
    assert gathered.shape == (num_tokens + pad, 2, 128)
    assert torch.equal(gathered[:num_tokens], x)
    assert scores_carrier.shape == (num_tokens, top_k)
    assert routing_rows.shape == (1, pad, 2, 128)
    assert not routing_rows.requires_grad
    grad_g = torch.randn(gathered.shape, generator=gen, dtype=torch.bfloat16)
    grad_s = torch.randn(scores.shape, generator=gen, dtype=torch.float32)
    torch.autograd.backward([gathered, scores_carrier], [grad_g, grad_s])
    assert torch.equal(x_req.grad, grad_g[:num_tokens])
    assert torch.equal(scores_req.grad, grad_s)

    # Traced graph carries `MOE_ROUTING` even when nested inside
    # `MOE_EP_DISPATCH` (as in `dispatch_roe_ag`), so scan remat policies with
    # `save_regions=("moe.routing", ...)` match cleanly.
    from torchtitan.experiments.tpu.components.remat_regions import (
        annotate_region,
        MOE_EP_DISPATCH,
        MOE_ROUTING,
        REMAT_REGION,
    )

    def _traced_fn(x_in, s_in, i_in):
        with annotate_region(MOE_EP_DISPATCH):
            return td._EpAllGatherWithPresortedRouting.apply(
                x_in, s_in, i_in, pad, 16, 1, None, None
            )

    with torch.fx.traceback.preserve_node_meta():
        gm = make_fx(_traced_fn)(x, scores, ids)
    regions = {
        (node.meta.get("custom") or {}).get(REMAT_REGION)
        for node in gm.graph.nodes
    }
    assert MOE_ROUTING in regions, f"expected {MOE_ROUTING} in {regions}"
    assert MOE_EP_DISPATCH in regions, f"expected {MOE_EP_DISPATCH} in {regions}"


def test_use_expert_parallel_wires_approx_topk_and_presort_routing():
    """``use_expert_parallel`` wires ``router_approx_topk`` and ``roe_presort_routing``."""
    from dataclasses import dataclass
    from torchtitan.config import Configurable
    from torchtitan.experiments.tpu.components.expert_parallel import (
        use_expert_parallel,
    )
    from torchtitan.experiments.tpu.components.router import (
        TpuTokenChoiceTopKRouter,
    )
    from torchtitan.models.common.activation import Softmax
    from torchtitan.models.common.linear import RouterGateLinear
    from torchtitan.models.common.moe import (
        RoutedExperts,
        TokenChoiceTopKRouter,
    )

    @dataclass(kw_only=True, slots=True)
    class _ModelCfg(Configurable.Config):
        router: TokenChoiceTopKRouter.Config
        experts: RoutedExperts.Config

    def _make_cfg():
        from torchtitan.experiments.tpu.components.grouped_experts import (
            TpuGroupedExperts,
        )
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            TpuRoutedExperts,
        )

        return _ModelCfg(
            router=TokenChoiceTopKRouter.Config(
                num_experts=16,
                top_k=4,
                gate=RouterGateLinear.Config(in_features=16, out_features=16),
                score_func=Softmax.Config(),
            ),
            experts=TpuRoutedExperts.Config(
                inner_experts=TpuGroupedExperts.Config(
                    dim=16,
                    hidden_dim=16,
                    num_experts=16,
                    use_pallas_grouped_mm=True,
                ),
                token_dispatcher=AllToAllTokenDispatcher.Config(
                    num_experts=16, top_k=4
                ),
            ),
        )

    cfg = _make_cfg()
    use_expert_parallel(
        cfg,
        ep_degree=4,
        scale_before_down_proj=True,
        roe_fuse_routing_into_token_ag=True,
        roe_presort_routing=True,
        router_approx_topk=True,
        router_approx_topk_recall=0.90,
    )
    assert isinstance(cfg.router, TpuTokenChoiceTopKRouter.Config)
    assert cfg.router.approx_topk is True
    assert cfg.router.approx_topk_recall == pytest.approx(0.90)
    assert cfg.experts.token_dispatcher.roe_presort_routing is True

    # Mutually exclusive with iterative_topk.
    with pytest.raises(ValueError, match="mutually exclusive"):
        TpuTokenChoiceTopKRouter.Config(
            num_experts=16,
            top_k=4,
            gate=RouterGateLinear.Config(in_features=16, out_features=16),
            score_func=Softmax.Config(),
            iterative_topk=True,
            approx_topk=True,
        ).build()

    # Invalid recall raises.
    with pytest.raises(ValueError, match="approx_topk_recall"):
        TpuTokenChoiceTopKRouter.Config(
            num_experts=16,
            top_k=4,
            gate=RouterGateLinear.Config(in_features=16, out_features=16),
            score_func=Softmax.Config(),
            approx_topk=True,
            approx_topk_recall=0.0,
        ).build()

    # roe_presort_routing requires scale_before_down_proj=True.
    cfg_no_scale = _make_cfg()
    with pytest.raises(ValueError, match="scale_before_down_proj"):
        use_expert_parallel(
            cfg_no_scale,
            ep_degree=4,
            scale_before_down_proj=False,
            roe_fuse_routing_into_token_ag=True,
            roe_presort_routing=True,
        )


def test_router_approx_topk_jax_fn_and_router_backward():
    """``_approx_topk_indices_jax`` returns distinct high-recall top-k ids and exact grads."""
    import jax.numpy as jnp
    import numpy as np
    from torchtitan.experiments.tpu.components.router import (
        TpuTokenChoiceTopKRouter,
    )
    from torchtitan.experiments.tpu.kernels import approx_topk
    from torchtitan.models.common.activation import Softmax
    from torchtitan.models.common.linear import RouterGateLinear

    torch.manual_seed(3)
    scores_pt = torch.randn(64, 512, dtype=torch.float32)
    ref_vals, ref_idx = torch.topk(scores_pt, k=10, dim=-1, sorted=True)
    got_idx = torch.from_numpy(
        np.asarray(
            approx_topk._approx_topk_indices_jax(
                jnp.asarray(scores_pt.numpy()), top_k=10, recall_target_bp=9500
            )
        )
    ).to(torch.int64)
    assert got_idx.shape == (64, 10)
    # Every row has 10 distinct indices in descending score order.
    got_vals = scores_pt.gather(-1, got_idx)
    assert bool((got_vals[:, :-1] >= got_vals[:, 1:]).all())
    matches = 0
    for r in range(64):
        assert len(set(got_idx[r].tolist())) == 10
        matches += len(set(got_idx[r].tolist()) & set(ref_idx[r].tolist()))
    assert matches / (64 * 10) >= 0.95

    # Verify router dispatch hooks into approx_topk_indices with exact score grads.
    num_tokens, dim, num_experts, top_k = 16, 12, 32, 8
    router_mod = TpuTokenChoiceTopKRouter.Config(
        num_experts=num_experts,
        top_k=top_k,
        gate=RouterGateLinear.Config(in_features=dim, out_features=num_experts),
        score_func=Softmax.Config(),
        route_norm=True,
        vpu_gather_fwd=True,
        approx_topk=True,
        approx_topk_recall=0.95,
    ).build()
    x = torch.randn(num_tokens, dim, requires_grad=True)
    grad_out = torch.randn(num_tokens, top_k)

    def _cpu_approx(scores_TE, k, recall_target=0.95):
        bp = round(recall_target * 10000)
        return torch.from_numpy(
            np.asarray(
                approx_topk._approx_topk_indices_jax(
                    jnp.asarray(scores_TE.detach().float().numpy()), k, bp
                )
            )
        ).to(torch.int64)

    with mock.patch.object(
        router_mod, "_should_use_approx_topk", return_value=True
    ), mock.patch.object(
        approx_topk, "approx_topk_indices", side_effect=_cpu_approx
    ):
        top_scores, selected_idx, _ = router_mod(x)
        top_scores.backward(grad_out)
    assert selected_idx.shape == (num_tokens, top_k)
    assert x.grad is not None and torch.isfinite(x.grad).all()

