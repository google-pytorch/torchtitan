# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the TPU selective memory policies on traced toy graphs."""

import operator
from types import SimpleNamespace
import typing
import unittest
from unittest import mock

from absl.testing import absltest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch.utils.checkpoint import CheckpointPolicy

from torchtitan.experiments.graph_trainer import cpu_offload
from torchtitan.experiments.graph_trainer.common_utils import (
    _get_layer_id,
    _is_backward_node,
    _NOT_IN_LAYERS,
    annotate_module_fqns,
    compute_parameter_gradients,
)
from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
    run_traced,
)
from torchtitan.experiments.graph_trainer.memory_policy import (
    _find_fsdp_unshard_save_nodes,
    tag_with_memory_policy_pass,
)
from torchtitan.experiments.graph_trainer.registry import MEMORY_POLICY_REGISTRY
from torchtitan.experiments.graph_trainer.remove_noop_passes import (
    remove_parameter_gradient_markers_pass,
)
from torchtitan.experiments.graph_trainer.selective_activation_remat import (
    selective_activation_remat_pass,
)
from torchtitan.experiments.graph_trainer.simple_fsdp import (
    data_parallel,
    MixedPrecisionPolicy,
)
from torchtitan.experiments.tpu.graph_trainer.config import (
    TpuGraphTrainerCompileConfig,
    TpuGraphTrainerMemoryPolicy,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    _optimization_barrier,
    apply_tpu_remat_schedule,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_backend_pass import (
    construct_tpu_transform_passes,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_memory_policy import (
    _LOOP_HOPS,
    full_remat_with_saves,
    is_splash_forward_op_name,
    resolve_save_regions,
    ROE_ROUTING_REGION,
    ROUTING_REGION,
    save_loop_nodes_pass,
    SaveRegion,
    select_ffn_down_projection,
    select_roe_routing,
    select_route_permutations,
    select_routing,
    select_routing_decisions,
    select_saves,
    select_splash_attention,
    SPLASH_ATTENTION_REGION,
)
from torchtitan.experiments.tpu.components.remat_regions import (
    annotate_region,
    FEED_FORWARD_W2,
    MOE_EP_DISPATCH,
    MOE_ROE_ROUTING,
    MOE_ROUTING,
    REMAT_REGION,
)
from torchtitan.experiments.tpu.components.token_dispatcher import (
    local_reorder,
    stable_grouped_reduce,
)
from torchtitan.models.common.linear import RouterGateLinear
from torchtitan.models.common.moe import TokenChoiceTopKRouter

_TOKENS = 8
_DIM = 8
_EXPERTS = 4
_TOP_K = 2
_HEADS = 2


def _parallelism(reshard_after_forward: str) -> SimpleNamespace:
    return SimpleNamespace(
        fsdp_reshard_after_forward=reshard_after_forward,
        pipeline_parallel_degree=1,
    )


def _register_splash_like_op(name: str, model_layout: bool):
    """Register ``pallas::<name>``: (q, k, v) -> (output, LSE), like Splash.

    Like the real kernels, backward is a separate op that reads the saved
    output and LSE. The LSE is (batch, heads, seq); the output keeps the
    input layout, which is (batch, heads, seq, dim) for stock Splash and
    (batch, seq, heads, dim) for Tokamax.
    """

    def lse_of(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        lse = (q.float() * k.float()).sum(-1)
        return lse.transpose(1, 2).contiguous() if model_layout else lse

    @torch.library.custom_op(f"pallas::{name}", mutates_args=())
    def forward(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return q * k + v, lse_of(q, k)

    @forward.register_fake
    def _(q, k, v):
        return torch.empty_like(q), lse_of(q, k)

    backward_name = name.replace("_fwd", "_bwd")

    @torch.library.custom_op(f"pallas::{backward_name}", mutates_args=())
    def backward_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        output: torch.Tensor,
        lse: torch.Tensor,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del v, output, lse
        return grad_output * k, grad_output * q, grad_output.clone()

    @backward_op.register_fake
    def _(q, k, v, output, lse, grad_output):
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs, *output)

    def backward(ctx, grad_output, grad_lse):
        del grad_lse
        return backward_op(*ctx.saved_tensors, grad_output)

    forward.register_autograd(backward, setup_context=setup_context)
    return forward


_STOCK_STYLE_SPLASH = _register_splash_like_op(
    "splash_attn_fwd_0123456789abcdef", model_layout=False
)
# Same stock-style name pattern; returns Tokamax's model layout.
_MODEL_LAYOUT_SPLASH = _register_splash_like_op(
    "splash_attn_fwd_fedcba9876543210", model_layout=True
)


class _SplashCore:
    """Calls a Splash-like op the way ``layers.N.attention`` does."""

    def __init__(self, op, model_layout: bool) -> None:
        self.op = op
        self.model_layout = model_layout

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        tokens, dim = x.shape
        heads = x.reshape(1, tokens, _HEADS, dim // _HEADS)
        if not self.model_layout:
            heads = heads.transpose(1, 2)
        output, _ = self.op(heads, heads * 0.5, heads)
        if not self.model_layout:
            output = output.transpose(1, 2)
        return output.reshape(tokens, dim)


def _splash_cores():
    """Layers 0 and 2 use kernel layout, layer 1 model layout."""
    return (
        _SplashCore(_STOCK_STYLE_SPLASH, model_layout=False),
        _SplashCore(_MODEL_LAYOUT_SPLASH, model_layout=True),
        _SplashCore(_STOCK_STYLE_SPLASH, model_layout=False),
    )


class _DenseBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x @ self.weight.to(x.dtype))


class _DenseToy(nn.Module):
    def __init__(self, dim: int = 8, n_layers: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_DenseBlock(dim) for _ in range(n_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _Attention(nn.Module):
    """A projection, optionally followed by an attention-kernel stand-in."""

    def __init__(self, dim: int, core=None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = x @ self.weight.to(x.dtype)
        return q if self.core is None else self.core(q)


def _router(num_expert_groups: int | None) -> TokenChoiceTopKRouter:
    """Upstream's router: softmax top-2 of 4 experts, optionally in 2 groups.

    With groups, the router keeps the best of 2 groups and then takes the
    top-2 of its experts, so it runs three top-ks in all.
    """
    return TokenChoiceTopKRouter.Config(
        num_experts=_EXPERTS,
        gate=RouterGateLinear.Config(in_features=_DIM, out_features=_EXPERTS),
        num_expert_groups=num_expert_groups,
        num_limited_groups=None if num_expert_groups is None else 1,
        top_k=_TOP_K,
        score_func="softmax",
    ).build()


class _MoE(nn.Module):
    """Upstream routing, then the real TPU local reorder and grouped reduce."""

    def __init__(self, dim: int, num_expert_groups: int | None) -> None:
        super().__init__()
        self.router = _router(num_expert_groups)
        self.expert = nn.Parameter(torch.randn(dim, dim) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        top_scores, expert_ids, _ = self.router(x)
        routed, token_indices, routed_scores = local_reorder(
            x, top_scores, expert_ids, _TOP_K
        )
        expert_out = (routed @ self.expert.to(x.dtype)).float()
        weighted = (expert_out * routed_scores.reshape(-1, 1)).to(x.dtype)
        return stable_grouped_reduce(weighted, token_indices, _TOP_K)


class _Block(nn.Module):
    def __init__(self, dim: int, core, num_expert_groups: int | None) -> None:
        super().__init__()
        self.attention = _Attention(dim, core)
        self.moe = _MoE(dim, num_expert_groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(x)
        return x + self.moe(x)


class _MoEToy(nn.Module):
    def __init__(
        self, cores=(None, None), num_expert_groups: int | None = None
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            _Block(_DIM, core, num_expert_groups) for core in cores
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _Proj(nn.Module):
    """A bias-free linear layer in the input's dtype, traced as ``aten.linear``."""

    def __init__(self, dim_in: int, dim_out: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim_out, dim_in) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(x, self.weight.to(x.dtype))


class _SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.w1 = _Proj(dim, hidden)
        self.w2 = _Proj(hidden, dim)
        self.w3 = _Proj(dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(nn.functional.silu(self.w1(x)) * self.w3(x))


class _FFNBlock(nn.Module):
    """A dense block whose FFN output feeds a post-norm, as in Muse Glimmer.

    The norm's backward reads the w2 output, so under full recompute the
    backward re-runs the w2 matmul; that is the recompute the
    ``feed_forward.w2`` save removes.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.feed_forward = _SwiGLU(dim, 2 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + nn.functional.rms_norm(self.feed_forward(x), (x.shape[-1],))


class _FFNToy(nn.Module):
    def __init__(self, n_layers: int = 3) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_FFNBlock(_DIM) for _ in range(n_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


# CPU tracing decomposes ``F.linear`` into ``mm``; TPU traces keep ``linear``.
_MATMULS = (
    torch.ops.aten.linear.default,
    torch.ops.aten.mm.default,
    torch.ops.aten.addmm.default,
)


def _is_w2_matmul(node: torch.fx.Node) -> bool:
    return node.target in _MATMULS and node.meta.get("custom", {}).get(
        "module_fqn", ""
    ).endswith(".feed_forward.w2")


def _trace_toy(model: nn.Module):
    """Trace one training step of ``model``; returns (traced, input)."""
    annotate_module_fqns(model)

    def step(x: torch.Tensor) -> list[torch.Tensor]:
        loss = model(x).float().sum()
        named_params = [
            (name, parameter)
            for name, parameter in model.named_parameters(remove_duplicate=False)
            if parameter.requires_grad
        ]
        grads = compute_parameter_gradients(loss, named_params)
        updated = [
            parameter - 0.01 * grad
            for (_, parameter), grad in zip(named_params, grads, strict=True)
        ]
        return [loss, *updated]

    x = torch.randn(_TOKENS, _DIM, dtype=torch.bfloat16)
    return minimal_fx_tracer(step, module=model)(x), x


def _trace_simple_fsdp_graph() -> torch.fx.GraphModule:
    """Trace a two-rank SimpleFSDP toy on a fake process group."""
    assert not dist.is_initialized()
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        with torch._subclasses.FakeTensorMode(allow_non_fake_inputs=True):
            model = _DenseToy()
            annotate_module_fqns(model)
            model = data_parallel(
                model,
                device_mesh=mesh,
                mode="fully_shard",
                mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
            )
            inputs = torch.randn(2, 8, dtype=torch.bfloat16, requires_grad=True)

            def step(inputs: torch.Tensor) -> list[torch.Tensor]:
                loss = model(inputs).float().sum()
                named_params = list(model.named_parameters())
                return [loss, *compute_parameter_gradients(loss, named_params)]

            traced = minimal_fx_tracer(step, module=model)(inputs)
    finally:
        dist.destroy_process_group()
    return traced.gm


class TestFullRematWithSaves(unittest.TestCase):
    def test_zero2_keeps_all_gather_outputs_saved(self) -> None:
        for reshard_after_forward, expected in (
            ("never", CheckpointPolicy.MUST_SAVE),
            ("always", CheckpointPolicy.MUST_RECOMPUTE),
        ):
            with self.subTest(reshard_after_forward=reshard_after_forward):
                gm = _trace_simple_fsdp_graph()
                unshards = _find_fsdp_unshard_save_nodes(gm)
                self.assertTrue(unshards)

                # No policy saves of its own: only the FSDP contract applies.
                full_remat_with_saves(
                    gm,
                    SimpleNamespace(parallelism=_parallelism(reshard_after_forward)),
                    save_nodes=(),
                )

                self.assertEqual(
                    {node.meta["recompute"] for node in unshards}, {expected}
                )


def _router_topks(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    return [
        node
        for node in gm.graph.nodes
        if node.target is torch.ops.aten.topk.default
        and not _is_backward_node(node)
        and node.meta["custom"]["module_fqn"].endswith(".moe.router")
    ]


def _hand_built_routing_graph(
    with_topk: bool, with_routes: bool
) -> torch.fx.GraphModule:
    """A layer-0 graph with a router top-k, a marked route sort, or both."""
    graph = torch.fx.Graph()
    scores = graph.placeholder("scores")
    outputs = []
    if with_topk:
        topk = graph.call_function(torch.ops.aten.topk.default, args=(scores, 2))
        topk.meta["custom"] = {"module_fqn": "layers.0.moe.router"}
        ids = graph.call_function(operator.getitem, args=(topk, 1))
        ids.meta["custom"] = {"module_fqn": "layers.0.moe.router"}
        ids.meta["val"] = torch.empty(8, 2, dtype=torch.int64, device="meta")
        outputs.append(ids)
    if with_routes:
        routes = graph.call_function(torch.ops.aten.argsort.default, args=(scores,))
        routes.meta["custom"] = {
            "module_fqn": "layers.0.moe",
            REMAT_REGION: MOE_ROUTING,
        }
        routes.meta["val"] = torch.empty(16, dtype=torch.int64, device="meta")
        outputs.append(routes)
    graph.output(tuple(outputs))
    return torch.fx.GraphModule(nn.Module(), graph)


class TestRoutingRegion(unittest.TestCase):
    def test_selects_the_marked_sort_in_every_layer(self) -> None:
        torch.manual_seed(0)
        traced, _ = _trace_toy(_MoEToy())

        routes = select_route_permutations(traced.gm)

        # The hint is merged into the module FQN, not a replacement for it, so
        # each marked node still knows its layer.
        self.assertEqual(sorted({_get_layer_id(node) for node in routes}), [0, 1])
        for node in routes:
            self.assertEqual(node.meta["custom"][REMAT_REGION], MOE_ROUTING)

    def test_selects_the_last_topk_of_each_router(self) -> None:
        for num_expert_groups, topks_per_router in ((None, 1), (2, 3)):
            with self.subTest(num_expert_groups=num_expert_groups):
                torch.manual_seed(0)
                traced, _ = _trace_toy(_MoEToy(num_expert_groups=num_expert_groups))
                topks = _router_topks(traced.gm)
                self.assertEqual(len(topks), 2 * topks_per_router)

                decisions = select_routing_decisions(traced.gm)

                self.assertEqual(
                    [node.args for node in decisions],
                    [(topks[topks_per_router - 1], 1), (topks[-1], 1)],
                )
                self.assertEqual(
                    [node.meta["custom"]["module_fqn"] for node in decisions],
                    ["layers.0.moe.router", "layers.1.moe.router"],
                )
                for node in decisions:
                    self.assertEqual(node.meta["val"].shape, (_TOKENS, _TOP_K))
                    self.assertEqual(node.meta["val"].dtype, torch.int64)

    def test_unexpected_router_topk_raises(self) -> None:
        graph = torch.fx.Graph()
        scores = graph.placeholder("scores")
        topk = graph.call_function(torch.ops.aten.topk.default, args=(scores, 2))
        topk.meta["custom"] = {"module_fqn": "layers.0.moe.router"}
        indices = graph.call_function(operator.getitem, args=(topk, 1))
        # 1-D ids are not what the selector was written for.
        indices.meta["val"] = torch.empty(16, dtype=torch.int64, device="meta")
        graph.output(indices)
        gm = torch.fx.GraphModule(nn.Module(), graph)

        with self.assertRaisesRegex(ValueError, "does not have one 2-D integer"):
            select_routing_decisions(gm)

    def test_selects_top_k_ids_and_permutation_of_every_moe_layer(self) -> None:
        torch.manual_seed(0)
        traced, _ = _trace_toy(_MoEToy(num_expert_groups=2))

        routing = select_routing(traced.gm)

        self.assertEqual(
            set(routing),
            {
                *select_routing_decisions(traced.gm),
                *select_route_permutations(traced.gm),
            },
        )
        self.assertEqual(sorted({_get_layer_id(node) for node in routing}), [0, 1])

    def test_needs_both_in_the_same_layers(self) -> None:
        # A saved permutation next to recomputed top-k ids could disagree on a
        # tie, so finding only one of the two is an error.
        for with_topk, with_routes in ((False, True), (True, False)):
            with self.subTest(with_topk=with_topk, with_routes=with_routes):
                with self.assertRaisesRegex(ValueError, "every MoE layer needs both"):
                    select_routing(_hand_built_routing_graph(with_topk, with_routes))
        self.assertEqual(len(select_routing(_hand_built_routing_graph(True, True))), 2)


def _selective_config(
    save_regions: tuple[str, ...], last_n_layers: dict[str, int] | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        compile=SimpleNamespace(
            save_regions=save_regions,
            save_last_n_layers=last_n_layers or {},
            use_scan_layers=False,
            offload_gdn_layers=0,
        ),
        parallelism=_parallelism("always"),
    )


# Routing and Splash, both in every layer.
_ROUTING_SPLASH = ("moe.routing", "attention.inner_attention")


class TestSelectSaves(unittest.TestCase):
    def test_region_without_candidates_raises(self) -> None:
        traced, _ = _trace_toy(_DenseToy())

        with self.assertRaisesRegex(ValueError, "'moe.routing' matched no"):
            select_saves(traced.gm, [ROUTING_REGION], {})

    def test_last_n_layers_keeps_only_the_last_layers(self) -> None:
        torch.manual_seed(0)
        traced, _ = _trace_toy(_MoEToy(_splash_cores()))
        routing = select_routing(traced.gm)
        splash = select_splash_attention(traced.gm)
        regions = [ROUTING_REGION, SPLASH_ATTENTION_REGION]

        for n_layers, saved_layers in (
            (1, [2]),
            (2, [1, 2]),
            (3, [0, 1, 2]),
            (5, [0, 1, 2]),
        ):
            with self.subTest(n_layers=n_layers):
                chosen = select_saves(
                    traced.gm, regions, {"attention.inner_attention": n_layers}
                )
                # A region without a limit is saved in every layer.
                self.assertEqual(chosen - set(splash), set(routing))
                self.assertEqual(
                    sorted(_get_layer_id(node) for node in chosen & set(splash)),
                    saved_layers,
                )

    def test_limit_needs_values_inside_the_layers(self) -> None:
        traced, _ = _trace_toy(_DenseToy())
        outside = next(
            node
            for node in traced.gm.graph.nodes
            if node.op == "call_function" and _get_layer_id(node) == _NOT_IN_LAYERS
        )
        region = SaveRegion(name="test.outside", select=lambda gm: [outside])

        self.assertEqual(select_saves(traced.gm, [region], {}), {outside})
        with self.assertRaisesRegex(ValueError, "outside the transformer layers"):
            select_saves(traced.gm, [region], {"test.outside": 1})

    def test_config_values_are_checked(self) -> None:
        for save_regions, last_n_layers, expected in (
            (_ROUTING_SPLASH, {}, [ROUTING_REGION, SPLASH_ATTENTION_REGION]),
            (
                ("moe.routing",),
                {"attention.inner_attention": 2},
                [ROUTING_REGION, SPLASH_ATTENTION_REGION],
            ),
            # Listing a region only in last_n_layers is enough.
            ((), {"attention.inner_attention": 2}, [SPLASH_ATTENTION_REGION]),
        ):
            with self.subTest(save_regions=save_regions, last_n_layers=last_n_layers):
                self.assertEqual(
                    resolve_save_regions(save_regions, last_n_layers), expected
                )
        for save_regions, last_n_layers, message in (
            ((), {}, "needs a region"),
            (("moe.nope",), {}, "Unknown save regions"),
            ((), {"moe.nope": 1}, "Unknown save regions"),
            (("moe.routing",) * 2, {}, "Duplicate"),
            (
                ("attention.inner_attention",),
                {"attention.inner_attention": 2},
                "in both",
            ),
            ((), {"attention.inner_attention": 0}, "positive integer"),
            ((), {"attention.inner_attention": True}, "positive integer"),
            ((), {"attention.inner_attention": 2.0}, "positive integer"),
        ):
            with self.subTest(save_regions=save_regions, last_n_layers=last_n_layers):
                with self.assertRaisesRegex(ValueError, message):
                    resolve_save_regions(save_regions, last_n_layers)


class TestTpuSelectivePolicy(unittest.TestCase):
    def _run(
        self,
        model: nn.Module,
        save_regions: tuple[str, ...],
        last_n_layers: dict[str, int] | None = None,
    ) -> set[torch.fx.Node]:
        """Apply tpu_selective, remat and the TPU remat schedule to ``model``.

        Checks that the chosen values are saved rather than recomputed, that
        every layer still gets its entry barrier, and that the transformed
        graph computes exactly what the traced graph did. Returns the chosen
        nodes.
        """
        last_n_layers = last_n_layers or {}
        n_layers = len(model.layers)
        traced, x = _trace_toy(model)
        expected = [
            output.detach().clone()
            for output in run_traced(traced, module=model)(x)
        ]
        remove_parameter_gradient_markers_pass(traced.gm, traced.example_inputs)
        chosen = select_saves(
            traced.gm,
            resolve_save_regions(save_regions, last_n_layers),
            last_n_layers,
        )

        MEMORY_POLICY_REGISTRY["tpu_selective"](
            traced.gm, config=_selective_config(save_regions, last_n_layers)
        )
        for node in chosen:
            self.assertIs(node.meta["recompute"], CheckpointPolicy.MUST_SAVE)
        selective_activation_remat_pass(traced.gm)
        apply_tpu_remat_schedule(
            traced.gm,
            traced.example_inputs,
            num_static_inputs=traced.num_static_inputs,
        )

        names = {node.name for node in traced.gm.graph.nodes}
        self.assertTrue(any(name.endswith("_recomputed") for name in names))
        self.assertFalse({f"{node.name}_recomputed" for node in chosen} & names)
        barriers = [
            node
            for node in traced.gm.graph.nodes
            if node.op == "call_function" and node.target is _optimization_barrier
        ]
        self.assertEqual(len(barriers), n_layers)
        actual = run_traced(traced, module=model)(x)
        for actual_output, expected_output in zip(actual, expected, strict=True):
            torch.testing.assert_close(
                actual_output, expected_output, rtol=0, atol=0
            )
        return chosen

    def test_scan_layers_tag_the_outer_graph_like_full(self) -> None:
        # The regions live in the scan body, so the outer graph gets `full`,
        # even for a region it does not contain.
        config = _selective_config(("attention.inner_attention",))
        config.compile.use_scan_layers = True
        config.compile.full_recompute_save_ops = ""
        graphs = [_trace_toy(_DenseToy())[0].gm for _ in range(2)]
        MEMORY_POLICY_REGISTRY["tpu_selective"](graphs[0], config=config)
        MEMORY_POLICY_REGISTRY["full"](graphs[1], config=config)
        tags = [[n.meta.get("recompute") for n in gm.graph.nodes] for gm in graphs]
        self.assertIn(CheckpointPolicy.MUST_RECOMPUTE, tags[0])
        self.assertEqual(tags[0], tags[1])

    def test_saves_routing_in_every_layer(self) -> None:
        torch.manual_seed(0)
        chosen = self._run(_MoEToy(), ("moe.routing",))

        routes = {
            node
            for node in chosen
            if node.meta["custom"].get(REMAT_REGION) == MOE_ROUTING
        }
        self.assertEqual(sorted({_get_layer_id(node) for node in routes}), [0, 1])
        self.assertEqual(
            sorted(node.meta["custom"]["module_fqn"] for node in chosen - routes),
            ["layers.0.moe.router", "layers.1.moe.router"],
        )

    def test_saves_routing_and_every_splash_by_default(self) -> None:
        torch.manual_seed(0)
        chosen = self._run(_MoEToy(_splash_cores()), _ROUTING_SPLASH)

        splash = [node for node in chosen if _is_splash_node(node)]
        self.assertEqual(sorted(_get_layer_id(node) for node in splash), [0, 1, 2])
        # Plus the routing of every layer.
        routes = [
            node
            for node in chosen
            if node.meta["custom"].get(REMAT_REGION) == MOE_ROUTING
        ]
        self.assertEqual(sorted({_get_layer_id(node) for node in routes}), [0, 1, 2])

    def test_last_n_layers_saves_only_the_last_splash(self) -> None:
        # Recomputing layers 0-1 while layer 2's backward reads its saved
        # Splash output directly is the case the remat entry barrier must
        # handle.
        torch.manual_seed(0)
        chosen = self._run(
            _MoEToy(_splash_cores()),
            ("moe.routing",),
            last_n_layers={"attention.inner_attention": 1},
        )

        splash = [node for node in chosen if _is_splash_node(node)]
        self.assertEqual([_get_layer_id(node) for node in splash], [2])

    def test_selective_and_offload_keeps_saves_in_hbm(self) -> None:
        def tag(policy: str, last_n_layers: dict[str, int] | None = None):
            torch.manual_seed(0)
            traced, _ = _trace_toy(_MoEToy(_splash_cores()))
            remove_parameter_gradient_markers_pass(traced.gm, traced.example_inputs)
            config = _selective_config((), last_n_layers)
            config.compile.cpu_offload_budget_gb = 100.0
            config.compile.full_recompute_save_ops = ""
            # The toy's tensors are below the offload size floor.
            with mock.patch.object(cpu_offload, "_MIN_OFFLOAD_BYTES", 0):
                MEMORY_POLICY_REGISTRY[policy](traced.gm, config=config)
            return traced.gm

        def offloaded(gm: torch.fx.GraphModule) -> set[str]:
            return {
                node.name
                for node in gm.graph.nodes
                if node.meta.get("recompute") is CheckpointPolicy.MUST_CPU_OFFLOAD
            }

        # Splash is saved in layers 1 and 2 of 3. The offload tagger never
        # offloads the last layer, so layer 1 is the one that would catch the
        # save tags being overwritten.
        gm = tag("tpu_selective_and_offload", {"attention.inner_attention": 2})
        policies = {
            _get_layer_id(node): {user.meta.get("recompute") for user in node.users}
            for node in gm.graph.nodes
            if _is_splash_node(node)
        }
        self.assertEqual(policies[1], {CheckpointPolicy.MUST_SAVE})
        self.assertEqual(policies[2], {CheckpointPolicy.MUST_SAVE})
        # Everything else is offloaded exactly as full_and_offload does it.
        self.assertEqual(offloaded(gm), offloaded(tag("full_and_offload")))

    def test_saved_routing_skips_the_router_topk_recompute(self) -> None:
        # Backward needs each router's expert ids to scatter the gate-score
        # gradients. Unless they are saved, it re-runs every top-k behind
        # them: three per router with group-limited routing, three layers.
        for save_regions, last_n_layers, recomputed_topks in (
            (("attention.inner_attention",), {}, 9),
            (_ROUTING_SPLASH, {}, 0),
            # Routing saved in the last layer only: layers 0 and 1 re-run theirs.
            (("attention.inner_attention",), {"moe.routing": 1}, 6),
        ):
            with self.subTest(save_regions=save_regions, last_n_layers=last_n_layers):
                torch.manual_seed(0)
                chosen = self._run(
                    _MoEToy(_splash_cores(), num_expert_groups=2),
                    save_regions,
                    last_n_layers,
                )

                # The chosen nodes are in the graph that _run transformed.
                graph = next(iter(chosen)).graph
                recomputed = [
                    node
                    for node in graph.nodes
                    if node.target is torch.ops.aten.topk.default
                    and node.name.endswith("_recomputed")
                ]
                self.assertEqual(len(recomputed), recomputed_topks)

    def test_saved_w2_skips_the_down_projection_recompute(self) -> None:
        # Each layer's post-norm backward reads its w2 output; unless it is
        # saved, backward re-runs that matmul.
        for save_regions, last_n_layers, saved_layers in (
            ((FEED_FORWARD_W2,), {}, [0, 1, 2]),
            ((), {FEED_FORWARD_W2: 1}, [2]),
        ):
            with self.subTest(save_regions=save_regions, last_n_layers=last_n_layers):
                torch.manual_seed(0)
                chosen = self._run(_FFNToy(), save_regions, last_n_layers)

                self.assertTrue(all(_is_w2_matmul(node) for node in chosen))
                self.assertEqual(
                    sorted(_get_layer_id(node) for node in chosen), saved_layers
                )
                graph = next(iter(chosen)).graph
                recomputed = sorted(
                    _get_layer_id(node)
                    for node in graph.nodes
                    if _is_w2_matmul(node) and node.name.endswith("_recomputed")
                )
                self.assertEqual(
                    recomputed, sorted({0, 1, 2} - set(saved_layers))
                )


class TestFeedForwardW2Region(unittest.TestCase):
    def test_selects_one_w2_matmul_per_layer(self) -> None:
        torch.manual_seed(0)
        traced, _ = _trace_toy(_FFNToy())

        w2 = select_ffn_down_projection(traced.gm)

        self.assertEqual([_get_layer_id(node) for node in w2], [0, 1, 2])
        self.assertTrue(all(_is_w2_matmul(node) for node in w2))

    def test_w2_without_exactly_one_matmul_raises(self) -> None:
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        w = graph.placeholder("w")
        for _ in range(2):
            mm = graph.call_function(torch.ops.aten.linear.default, args=(x, w))
            mm.meta["custom"] = {"module_fqn": "layers.0.feed_forward.w2"}
        graph.output(mm)
        gm = torch.fx.GraphModule(nn.Module(), graph)

        with self.assertRaisesRegex(ValueError, "exactly one forward matmul"):
            select_ffn_down_projection(gm)


def _is_splash_node(node: torch.fx.Node) -> bool:
    return isinstance(node.target, torch._ops.OpOverload) and (
        is_splash_forward_op_name(node.target.name())
    )


class TestSplashAttentionRegion(unittest.TestCase):
    def test_matches_stock_and_tokamax_forward_ops_only(self) -> None:
        self.assertEqual(
            torch.ops.pallas.splash_attn_fwd_0123456789abcdef.default.name(),
            "pallas::splash_attn_fwd_0123456789abcdef",
        )
        for name, expected in (
            ("pallas::splash_attn_fwd_0123456789abcdef", True),
            ("pallas::tokamax_splash_attn_fwd", True),
            ("pallas::splash_attn_bwd_0123456789abcdef", False),
            ("pallas::tokamax_splash_attn_bwd", False),
            ("pallas::splash_attn_fwd_0123", False),
            ("other::tokamax_splash_attn_fwd", False),
        ):
            with self.subTest(name=name):
                self.assertEqual(is_splash_forward_op_name(name), expected)

    def test_selects_both_layouts_once_per_layer(self) -> None:
        torch.manual_seed(0)
        traced, _ = _trace_toy(_MoEToy(_splash_cores()))

        splash = select_splash_attention(traced.gm)

        self.assertEqual([_get_layer_id(node) for node in splash], [0, 1, 2])
        self.assertEqual(
            [node.target.name() for node in splash],
            [
                "pallas::splash_attn_fwd_0123456789abcdef",
                "pallas::splash_attn_fwd_fedcba9876543210",
                "pallas::splash_attn_fwd_0123456789abcdef",
            ],
        )
        # As on real Qwen3 traces, the op carries the attention module's FQN.
        self.assertEqual(
            [node.meta["custom"]["module_fqn"] for node in splash],
            [f"layers.{layer}.attention" for layer in range(3)],
        )

    def test_unexpected_splash_outputs_raise(self) -> None:
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        splash = graph.call_function(
            torch.ops.pallas.splash_attn_fwd_0123456789abcdef.default,
            args=(x, x, x),
        )
        # An FP32 output is not what the selector was written for.
        splash.meta["val"] = (
            torch.empty(1, 2, 8, 4, dtype=torch.float32, device="meta"),
            torch.empty(1, 2, 8, dtype=torch.float32, device="meta"),
        )
        graph.output(splash)
        gm = torch.fx.GraphModule(nn.Module(), graph)

        with self.assertRaisesRegex(ValueError, "does not return"):
            select_splash_attention(gm)

    def test_gated_delta_save_region(self) -> None:
        from torchtitan.experiments.tpu.graph_trainer import (
            tpu_memory_policy as policy_lib,
        )

        self.assertIn("gated_delta", policy_lib.SAVE_REGIONS)

        # A test-only namespace, so this fake schema never collides with the
        # real tt_qwen35 ops that tokamax_gated_delta registers in-process.
        lib = torch.library.Library("tt_qwen35_test_policy", "FRAGMENT")
        self.addCleanup(lib._destroy)
        lib.define("gdn_fwd_res(Tensor x) -> (Tensor, Tensor)")
        lib.define("rms_norm_gated_fwd(Tensor x) -> Tensor")
        ns = torch.ops.tt_qwen35_test_policy
        patcher = mock.patch.object(
            policy_lib,
            "GATED_DELTA_OP_PREFIXES",
            ("tt_qwen35_test_policy::gdn_",),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        nodes = []
        norms = []
        for layer_id in range(4):
            n = graph.call_function(ns.gdn_fwd_res.default, args=(x,))
            n.meta["custom"] = {"module_fqn": f"layers.{layer_id}.attn"}
            nodes.append(n)
            norm = graph.call_function(ns.rms_norm_gated_fwd.default, args=(x,))
            norm.meta["custom"] = {"module_fqn": f"layers.{layer_id}.attn.norm"}
            norms.append(norm)
        graph.output((*nodes, *norms))
        gm = torch.fx.GraphModule(nn.Module(), graph)

        found = policy_lib.select_gated_delta(gm)
        self.assertEqual(found, nodes)
        self.assertEqual([_get_layer_id(n) for n in found], [0, 1, 2, 3])
        offloaded = policy_lib._select_offload_gdn_nodes(
            gm, {found[3]}, num_offload_layers=2
        )
        # Layer 3 stays in HBM; of the rest, the evenly spaced first and last
        # are offloaded with their gated RMSNorm.
        self.assertEqual(offloaded, {nodes[0], nodes[2], norms[0], norms[2]})
        self.assertEqual(
            policy_lib._select_offload_gdn_nodes(gm, set(), 0), set()
        )

    def test_offload_gdn_layers_reaches_the_policy(self) -> None:
        from torchtitan.experiments.tpu.graph_trainer import (
            tpu_memory_policy as policy_lib,
        )

        torch.manual_seed(0)
        traced, _ = _trace_toy(_MoEToy(_splash_cores()))
        remove_parameter_gradient_markers_pass(traced.gm, traced.example_inputs)
        config = _selective_config((), {"attention.inner_attention": 2})
        config.compile.cpu_offload_budget_gb = 100.0
        config.compile.full_recompute_save_ops = ""
        config.compile.offload_gdn_layers = 3
        with (
            mock.patch.object(cpu_offload, "_MIN_OFFLOAD_BYTES", 0),
            mock.patch.object(
                policy_lib,
                "_select_offload_gdn_nodes",
                wraps=policy_lib._select_offload_gdn_nodes,
            ) as select_spy,
        ):
            MEMORY_POLICY_REGISTRY["tpu_selective_and_offload"](
                traced.gm, config=config
            )
        select_spy.assert_called_once()
        self.assertEqual(select_spy.call_args.args[2], 3)


class _RoeDispatchMoE(nn.Module):
    """Toy MoE with ``moe.roe_routing`` and ``moe.ep_dispatch`` regions."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Parameter(torch.randn(dim, dim) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with annotate_region(MOE_ROE_ROUTING):
            routing_table = torch.argsort(x[:, 0].detach())
        with annotate_region(MOE_EP_DISPATCH):
            dispatched = x * 2.0
        # Use both so neither region is dead-code-eliminated.
        scale = (routing_table[:1].to(x.dtype) * 0.0) + 1.0
        return (dispatched @ self.proj.to(x.dtype)) * scale


class _RoeDispatchBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.moe = _RoeDispatchMoE(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.moe(x)


class _RoeDispatchToy(nn.Module):
    def __init__(self, dim: int = _DIM, n_layers: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            _RoeDispatchBlock(dim) for _ in range(n_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class TestRoeRoutingRegion(unittest.TestCase):
    def test_selects_roe_routing_without_ep_dispatch(self) -> None:
        torch.manual_seed(0)
        traced, _ = _trace_toy(_RoeDispatchToy())

        selected = select_roe_routing(traced.gm)

        self.assertGreater(len(selected), 0)
        self.assertEqual(sorted({_get_layer_id(n) for n in selected}), [0, 1])
        for node in selected:
            self.assertEqual(node.meta["custom"][REMAT_REGION], MOE_ROE_ROUTING)

    def test_inert_unless_listed_in_save_regions(self) -> None:
        torch.manual_seed(0)
        traced, _ = _trace_toy(_RoeDispatchToy())
        roe_nodes = set(select_roe_routing(traced.gm))

        # Without `moe.roe_routing` in `save_regions`, `moe.roe_routing` nodes
        # are not selected (only `moe.ep_dispatch` is).
        without_roe = select_saves(
            traced.gm, resolve_save_regions(("moe.ep_dispatch",), {}), {}
        )
        self.assertGreater(len(without_roe), 0)
        self.assertEqual(without_roe & roe_nodes, set())

        # Listing `moe.roe_routing` resolves to ROE_ROUTING_REGION and saves
        # only the routing-table nodes, leaving `moe.ep_dispatch` unsaved.
        regions = resolve_save_regions(("moe.roe_routing",), {})
        self.assertEqual(regions, [ROE_ROUTING_REGION])
        with_roe = select_saves(traced.gm, regions, {})
        self.assertEqual(with_roe, roe_nodes)


def _lane_memory_policies(policy=TpuGraphTrainerMemoryPolicy) -> list[str]:
    """Every name in the TPU lane's memory-policy Literal, nested ones included."""
    names = []
    for arg in typing.get_args(policy):
        names.extend([arg] if isinstance(arg, str) else _lane_memory_policies(arg))
    return names


# One saved row per layer; big enough that the offload policies take it.
_ROW = (512, 256)


def _loop_graph() -> tuple[torch.fx.GraphModule, list[torch.fx.Node]]:
    """A joint graph with one forward node of each loop HOP; returns it and them.

    The scan pair is what scanned layers trace to: the forward loop saves a
    copy of its carry (the layer input) per layer and the backward loop reads
    that stack by index, which ``full_and_scan_offload`` needs. The other
    loops sit inside a layer, next to the ``feed_forward.w2`` matmuls that
    ``tpu_selective`` saves.
    """
    root = nn.Module()
    graph = torch.fx.Graph()

    def tensor(node, shape, fqn="", bwd=False):
        node.meta["val"] = torch.empty(shape)
        node.meta["autograd_backward"] = bwd
        if fqn:
            node.meta["custom"] = {"module_fqn": fqn}
        return node

    def mm(g, src, shape, fqn="", bwd=False):
        node = g.call_function(torch.ops.aten.mm.default, args=(src, src))
        return tensor(node, shape, fqn, bwd)

    def body(name, *placeholders, reads_row=False):
        g = torch.fx.Graph()
        nodes = [tensor(g.placeholder(p), shape) for p, shape in placeholders]
        if reads_row:
            row = g.call_function(
                torch.ops.aten.index_select.default, args=(nodes[2], 0, nodes[1])
            )
            g.output((mm(g, tensor(row, _ROW), (4, 4)),))
        else:
            saved = tensor(
                g.call_function(torch.ops.aten.clone.default, args=(nodes[0],)), _ROW
            )
            # The tag scan_remat_policy puts on the saved carry; scan offload
            # picks its value by this tag.
            saved.meta["custom"] = {REMAT_REGION: "layer_input"}
            g.output((mm(g, nodes[0], (4, 4)), saved))
        root.add_module(name, torch.fx.GraphModule(nn.Module(), g))
        return graph.get_attr(name)

    def getitems(loop, n, fqn=""):
        return [
            tensor(graph.call_function(operator.getitem, (loop, i)), (4, 4), fqn)
            for i in range(n)
        ]

    x = tensor(graph.placeholder("x"), (4, 4))
    outputs = [mm(graph, x, (4, 4), f"layers.{i}.feed_forward.w2") for i in (0, 1)]

    fwd = graph.call_function(
        torch.ops.higher_order.scan,
        (body("fwd_body", ("carry", (4, 4)), ("x", (4, 4))), [x], [x], ()),
    )
    tensor(fwd, (4, 4))
    carry, stack = getitems(fwd, 2)
    stack.meta["val"] = torch.empty(2, *_ROW)
    counter = mm(graph, x, (2,), bwd=True)
    bwd_body = body(
        "bwd_body", ("grad", (4, 4)), ("i", ()), ("stack", (2, *_ROW)), reads_row=True
    )
    bwd = graph.call_function(
        torch.ops.higher_order.scan, (bwd_body, [carry], [counter], (stack,))
    )
    outputs.append(tensor(bwd, (4, 4), bwd=True))

    loops = [fwd]
    for target, args in (
        (torch.ops.higher_order.while_loop, (None, None, (x,), ())),
        (torch.ops.higher_order.while_loop_stack_output, (None, None, (x,), ())),
        (torch.ops.higher_order.map_impl, (None, [x], ())),
    ):
        loop = tensor(graph.call_function(target, args), (4, 4), "layers.0.mixer")
        loops.append(loop)
        for item in getitems(loop, 1, "layers.0.mixer"):
            outputs.append(mm(graph, item, (4, 4), bwd=True))
    graph.output(tuple(outputs))
    return torch.fx.GraphModule(root, graph), loops


class TestLoopNodesAreSaved(unittest.TestCase):
    def test_no_policy_recomputes_a_loop(self) -> None:
        """Recomputing a loop node reruns the whole loop in backward.

        No symptom shows: the loss stays exact and the saved set shrinks, while
        the step does twice the forward work. So every policy the lane accepts
        runs through the lane's own pass list, and must leave each loop saved.
        """
        self.assertCountEqual(
            _LOOP_HOPS,
            [
                torch.ops.higher_order.scan,
                torch.ops.higher_order.while_loop,
                torch.ops.higher_order.while_loop_stack_output,
                torch.ops.higher_order.map_impl,
            ],
        )
        policies = [p for p in _lane_memory_policies() if p != "none"]
        self.assertIn("full_and_scan_offload", policies)
        for policy in policies:
            with self.subTest(policy=policy):
                selective = policy.startswith("tpu_selective")
                # The real config class, so a field a pass starts reading
                # comes with its default instead of an AttributeError.
                config = SimpleNamespace(
                    compile=TpuGraphTrainerCompileConfig(
                        memory_policy=policy,
                        cpu_offload_budget_gb=100.0,
                        save_regions=(FEED_FORWARD_W2,) if selective else (),
                    ),
                    parallelism=_parallelism("always"),
                )
                passes = construct_tpu_transform_passes(
                    SimpleNamespace(num_static_inputs=0), config
                )
                # Up to and including the re-tag, which must follow the policy.
                end = passes.index(save_loop_nodes_pass)
                self.assertIs(passes[end - 1].func, tag_with_memory_policy_pass)
                gm, loops = _loop_graph()
                for graph_pass in passes[: end + 1]:
                    graph_pass(gm, None)

                for loop in loops:
                    for node in (loop, *loop.users):
                        self.assertEqual(
                            node.meta["recompute"],
                            CheckpointPolicy.MUST_SAVE,
                            node.name,
                        )


if __name__ == "__main__":
    absltest.main()
