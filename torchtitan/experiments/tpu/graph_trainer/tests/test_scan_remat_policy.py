"""The scan body saves its policy's regions, and nothing else changes.

Checked against a plain budget-0.0 partition (recompute everything): the
gradients bit for bit, and the backward graph for what it stopped (and did
not stop) recomputing.
"""

import unittest
from unittest import mock

from absl.testing import absltest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch._functorch import config as functorch_config, partitioners
from torch._guards import tracing, TracingContext
from torch._higher_order_ops.scan import scan
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

# Imported for the same reason as in `test_layer_stack`: production scans run
# with it installed, so these do too.
from torchtitan.experiments.tpu.components import scan_backward_patch  # noqa: F401  pylint: disable=unused-import,g-bad-import-order
from torchtitan.experiments.tpu.graph_trainer import scan_remat_policy
from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
    scan_with_remat_policy,
)
from torchtitan.experiments.tpu.components.remat_regions import (
    annotate_region,
    ATTENTION_INDEXER_MASK,
    ATTENTION_INNER_ATTENTION,
    ATTENTION_QKV_A,
    ATTENTION_WO,
    FEED_FORWARD_W13,
    GATED_DELTA_CORE,
    GATED_DELTA_IN_PROJ,
    MOE_EXPERT_COUNTS,
    MOE_SHARED_EXPERTS_W13,
    REMAT_REGION,
)
from torchtitan.models.common.moe import _batch_wise_load_balance_loss

SEED = 1234
N_LAYERS = 3
TOKENS = 16
DIM = 8
EXPERTS = 4
TOP_K = 2


def _init_single_rank_gloo(port: int):
    if not dist.is_initialized():
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://localhost:{port}",
            world_size=1,
            rank=0,
        )


def _counts(scores: torch.Tensor) -> torch.Tensor:
    """The batch-wise aux loss's global counts, as `moe.py` computes them."""
    ids = scores.topk(TOP_K, dim=-1).indices
    counts = torch.histc(
        ids.reshape(-1).float(), bins=EXPERTS, min=0, max=EXPERTS
    ).to(scores.dtype)
    with annotate_region(MOE_EXPERT_COUNTS):
        return funcol.wait_tensor(funcol.all_reduce(counts, "sum", dist.group.WORLD))


def _aux_term(scores: torch.Tensor) -> torch.Tensor:
    """An aux-loss-like term, so the counts reach the gradient."""
    counts = _counts(scores)
    return (counts * scores.sum(dim=0)).sum() / counts.sum()


def _routing_counts(scores: torch.Tensor) -> torch.Tensor:
    """Expert parallelism's routing counts and their exchange.

    `_tokens_per_expert` and `_token_count_exchange`: a `histc` too, but
    exchanged with an `all_to_all_single`, not all-reduced.
    """
    ids = scores.topk(TOP_K, dim=-1).indices
    counts = torch.histc(
        ids.reshape(-1).float(), bins=EXPERTS, min=0, max=EXPERTS
    ).to(torch.int64)
    return funcol.all_to_all_single(
        counts.view(1, -1), None, None, dist.group.WORLD
    )


class _Mesh:
    """Just what `_all_reduce_expert_counts` asks of a `DeviceMesh`."""

    def __init__(self, group):
        self._group = group

    def get_group(self):
        return self._group

    def size(self):
        return dist.get_world_size(self._group)


def _real_aux_term(dp_group, cp_group):
    """The real batch-wise aux loss, its in-place all-reduces over two groups."""

    def term(scores: torch.Tensor) -> torch.Tensor:
        # As the router builds it: a one-hot [T, E] map of each token's experts.
        ids = scores.topk(TOP_K, dim=-1).indices
        routing_map = torch.zeros_like(scores, dtype=torch.bool).scatter_(
            -1, ids, True
        )
        return _batch_wise_load_balance_loss(
            scores.unsqueeze(0),
            routing_map.unsqueeze(0),
            TOP_K,
            0.01,
            dp_mesh=_Mesh(dp_group),
            cp_mesh=_Mesh(cp_group),
        )

    return term


def _attention_term(scores: torch.Tensor) -> torch.Tensor:
    """Stands in for splash: a region whose output its backward reads."""
    with annotate_region(ATTENTION_INNER_ATTENTION):
        return torch.sigmoid(scores).sum(dim=-1, keepdim=True)


def _sparse_attention_term(scores: torch.Tensor) -> torch.Tensor:
    """Stands in for V3.2: a top-k mask, built from detached scores, that the
    attention backward reads."""
    kept = scores.detach()
    threshold = kept.topk(TOP_K, dim=-1).values[..., -1:]
    with annotate_region(ATTENTION_INDEXER_MASK):
        mask = (kept >= threshold).to(scores.dtype)
    return (torch.sigmoid(scores) * mask).sum(dim=-1, keepdim=True)


def _body(h: torch.Tensor, w: torch.Tensor, *, extra):
    """A router, plus `extra(scores)` if given."""
    scores = torch.softmax(h @ w, dim=-1)
    out = torch.tanh(h + scores @ w.T)
    if extra is not None:
        out = out + extra(scores)
    return out, out.new_zeros(())


def _inputs():
    torch.manual_seed(SEED)
    h = torch.randn(TOKENS, DIM, requires_grad=True)
    w = torch.randn(N_LAYERS, DIM, EXPERTS, requires_grad=True)
    return h, w


def _capturing():
    """Patch min-cut to record (budget, backward graph) of each partition."""
    captured = []
    partition = partitioners.min_cut_rematerialization_partition

    def capture(joint, inputs, **kwargs):
        forward, backward = partition(joint, inputs, **kwargs)
        captured.append((functorch_config.activation_memory_budget, backward))
        return forward, backward

    patch = mock.patch.object(
        partitioners, "min_cut_rematerialization_partition", capture
    )
    return patch, captured


def _run(run_scan, *, extra=_aux_term):
    """Forward and backward one scan; returns grads and the body's partitions.

    ``run_scan(body, init, xs)`` runs the scan.
    """
    torch._dynamo.reset()
    h, w = _inputs()

    def body(carry, x):
        return _body(carry, x, extra=extra)

    patch, captured = _capturing()
    with patch:
        carry, _ = run_scan(body, h, w)
    carry.square().sum().backward()
    return (carry.detach(), h.grad, w.grad), captured


def _run_non_strict(run_scan, *, extra=_aux_term):
    """``_run``, traced as the graph trainer does: non-strict ``make_fx``."""
    torch._dynamo.reset()
    h, w = _inputs()

    def body(carry, x):
        return _body(carry, x, extra=extra)

    def step(h, w):
        carry, _ = run_scan(body, h, w)
        return (carry, *torch.autograd.grad(carry.square().sum(), (h, w)))

    fake = FakeTensorMode(allow_non_fake_inputs=True)
    patch, captured = _capturing()
    with (
        patch,
        fake,
        tracing(TracingContext(fake)),
        torch.compiler._non_strict_tracing_context(),
        torch.compiler._patch_autograd_grad(),
    ):
        gm = make_fx(step)(fake.from_tensor(h), fake.from_tensor(w))
    with torch.no_grad():
        return tuple(gm(h.detach(), w.detach())), captured


def _legacy(body, init, xs):
    with functorch_config.patch(activation_memory_budget=0.0):
        return scan(body, init, xs)


def _saving(*regions):
    return lambda body, init, xs: scan_with_remat_policy(
        body, init, xs, frozenset(regions)
    )


def _ops(graph_module) -> list[str]:
    return [str(n.target) for n in graph_module.graph.nodes if n.op == "call_function"]


def _both(*terms):
    return lambda scores: sum(t(scores) for t in terms)


@torch.library.custom_op("tt_test_scan::static_shapes_only", mutates_args=())
def _static_shapes_only(x: torch.Tensor) -> torch.Tensor:
    """Identity whose fake kernel refuses symbolic shapes, like the Pallas
    grouped matmul's (see ``test_a_second_scan_with_other_shapes_stays_static``)."""
    return x.clone()


@_static_shapes_only.register_fake
def _(x):
    if not all(isinstance(d, int) for d in x.shape):
        raise RuntimeError(f"traced with a symbolic shape: {x.shape}")
    return torch.empty_like(x)


class TestScanRematPolicy(unittest.TestCase):

    def setUp(self):
        _init_single_rank_gloo(12392)

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()

    def _check_same_grads(self, got, want):
        for name, g, w in zip(("out", "h.grad", "w.grad"), got, want):
            torch.testing.assert_close(g, w, rtol=0, atol=0, msg=name)

    def test_saves_the_counts_and_recomputes_the_rest(self):
        want, legacy = _run(_legacy)
        got, captured = _run(_saving())
        self.assertTrue(captured, "the scan body was never partitioned")
        self._check_same_grads(got, want)

        # Sanity: before, backward redid the histogram and its all-reduce.
        legacy_ops = _ops(legacy[0][1])
        self.assertIn("aten.histc.default", legacy_ops)
        self.assertIn("_c10d_functional.all_reduce.default", legacy_ops)

        budget, backward = captured[0]
        self.assertEqual(budget, 1.0)
        ops = _ops(backward)
        self.assertNotIn("_c10d_functional.all_reduce.default", ops)
        # ... while the rest of the body is still recomputed.
        self.assertIn("aten.mm.default", ops)
        self.assertIn("aten.tanh.default", ops)

    def test_the_real_aux_loss_over_two_groups(self):
        """The real MoE aux loss (`_batch_wise_load_balance_loss`), whose count all-reduces run in place, over two groups."""
        extra = _real_aux_term(dist.new_group([0]), dist.new_group([0]))
        want, legacy = _run(_legacy, extra=extra)
        got, captured = _run(_saving(), extra=extra)
        self.assertEqual(
            _ops(legacy[0][1]).count("_c10d_functional.all_reduce.default"),
            2,
            "expected one count all-reduce per group -- test is vacuous",
        )
        self.assertNotIn(
            "_c10d_functional.all_reduce.default", _ops(captured[0][1])
        )
        self._check_same_grads(got, want)

    def test_a_body_without_regions_recomputes_everything(self):
        want, legacy = _run(_legacy, extra=None)
        got, captured = _run(_saving(), extra=None)
        self.assertEqual(_ops(captured[0][1]), _ops(legacy[0][1]))
        self._check_same_grads(got, want)

    def test_the_expert_parallel_count_exchange_is_recomputed(self):
        """Only the aux loss's counts are saved, not EP's `all_to_all`."""
        def routing_scaled(scores):
            # Backward reads the exchanged counts, so it must get them somehow.
            return (_routing_counts(scores).sum().to(scores.dtype) * scores).sum()

        extra = _both(_aux_term, routing_scaled)
        want, _ = _run(_legacy, extra=extra)
        got, captured = _run(_saving(), extra=extra)
        ops = _ops(captured[0][1])
        self.assertIn("_c10d_functional.all_to_all_single.default", ops)
        self.assertNotIn("_c10d_functional.all_reduce.default", ops)
        self._check_same_grads(got, want)

    def test_a_selected_region_is_saved(self):
        """A region in `save_regions` is saved, at PyTorch's default memory budget."""
        self.assertEqual(functorch_config.activation_memory_budget, 1.0)
        want, _ = _run(_legacy, extra=_attention_term)
        _, unselected = _run(_saving(), extra=_attention_term)
        got, selected = _run(
            _saving(ATTENTION_INNER_ATTENTION), extra=_attention_term
        )
        self.assertIn("aten.sigmoid.default", _ops(unselected[0][1]))
        self.assertEqual({budget for budget, _ in selected}, {1.0})
        self.assertNotIn("aten.sigmoid.default", _ops(selected[0][1]))
        self._check_same_grads(got, want)

    def test_a_saved_indexer_mask_skips_the_top_k_in_backward(self):
        """With `attention.indexer_mask` saved, backward reads the mask instead of redoing the top-k."""
        want, _ = _run(_legacy, extra=_sparse_attention_term)
        _, unselected = _run(_saving(), extra=_sparse_attention_term)
        got, selected = _run(
            _saving(ATTENTION_INDEXER_MASK), extra=_sparse_attention_term
        )
        self.assertIn("aten.topk.default", _ops(unselected[0][1]))
        self.assertNotIn("aten.topk.default", _ops(selected[0][1]))
        self._check_same_grads(got, want)

    def test_the_policy_holds_under_non_strict_tracing(self):
        """Under the graph trainer's non-strict tracing, the policy's tags still reach the scan body."""
        extra = _both(_aux_term, _attention_term)
        want, legacy = _run(_legacy, extra=extra)
        got, captured = _run_non_strict(
            _saving(ATTENTION_INNER_ATTENTION), extra=extra
        )
        self.assertIn("_c10d_functional.all_reduce.default", _ops(legacy[0][1]))
        ops = _ops(captured[0][1])
        self.assertNotIn("_c10d_functional.all_reduce.default", ops)
        self.assertNotIn("aten.sigmoid.default", ops)
        self.assertIn("aten.mm.default", ops)
        self._check_same_grads(got, want)

    def test_raises_when_a_save_region_matches_nothing(self):
        # E.g. SDPA instead of Splash: the body has regions, but not this one.
        with self.assertRaisesRegex(ValueError, "attention.inner_attention"):
            _run(_saving(ATTENTION_INNER_ATTENTION))
        # ... or no region at all (no MoE, no FSDP).
        with self.assertRaisesRegex(ValueError, "matched no op"):
            _run(_saving(ATTENTION_INNER_ATTENTION), extra=None)

    def test_a_missing_indexer_mask_only_warns(self):
        """V3.2 at sequences within the top-k builds no mask: a warning, not an error."""
        want, _ = _run(_legacy)
        with self.assertWarnsRegex(UserWarning, "attention.indexer_mask"):
            got, _ = _run(_saving(ATTENTION_INDEXER_MASK))
        self._check_same_grads(got, want)

    def test_refuses_an_unknown_save_region(self):
        with self.assertRaisesRegex(ValueError, "cannot save regions"):
            _run(_saving("feed_forward.w2"))

    def test_without_grad_runs_plain_scan(self):
        """Validation runs the scan under no_grad: same result, and no region check."""
        torch._dynamo.reset()
        h, w = _inputs()

        def body(carry, x):
            return _body(carry, x, extra=_attention_term)

        with torch.no_grad():
            want, _ = scan(body, h, w)
            got, _ = scan_with_remat_policy(
                body, h, w, frozenset({ATTENTION_INNER_ATTENTION})
            )
        torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_a_second_scan_with_other_shapes_stays_static(self):
        """A model scanned in segments traces scans of different shapes.

        Without static shapes the second one is traced with symbolic shapes,
        which kernels without a symbolic fake kernel refuse.
        """
        torch._dynamo.reset()

        def body(carry, x):
            return carry + _static_shapes_only(x), carry.new_zeros(())

        with torch.no_grad():
            for width in (4, 8):
                xs = torch.randn(3, width)
                got, _ = scan_with_remat_policy(body, torch.zeros(width), xs)
                torch.testing.assert_close(got, xs.sum(0))

    def test_old_pytorch_falls_back_to_full_recompute(self):
        self.assertTrue(scan_remat_policy._torch_has_scan_sac_fixes())
        want, _ = _run(_saving())
        with mock.patch.object(
            scan_remat_policy, "_torch_has_scan_sac_fixes", return_value=False
        ):
            with self.assertWarnsRegex(UserWarning, "full recompute"):
                got, captured = _run(_saving(ATTENTION_INNER_ATTENTION))
        self._check_same_grads(got, want)
        # Budget 0: the partitioner saves nothing it can recompute.
        self.assertTrue(captured)
        self.assertTrue(all(budget == 0.0 for budget, _ in captured))

    def test_saves_gated_delta_regions_without_saving_weight_gather(self):
        """GatedDeltaNet scan regions save their ops while FSDP weight gathers stay recomputed."""
        for region in (GATED_DELTA_IN_PROJ, GATED_DELTA_CORE):
            def _term(scores: torch.Tensor, _r: str = region) -> torch.Tensor:
                with annotate_region(_r):
                    return torch.cos(scores).sum(dim=-1, keepdim=True)

            want, _ = _run(_legacy, extra=_term)
            got, captured = _run(_saving(region), extra=_term)
            ops = _ops(captured[0][1])
            self.assertNotIn("aten.cos.default", ops, msg=region)
            # The body's weight matmul (outside the region) is still recomputed.
            self.assertIn("aten.mm.default", ops, msg=region)
            self._check_same_grads(got, want)

    def test_tpu_gated_delta_net_annotates_in_proj_outside_weight_access(self):
        """TpuGatedDeltaNet tags the 6 in_proj linears, not weight reads or out_proj."""
        # pylint: disable=g-import-not-at-top
        from torchtitan.experiments.tpu.qwen3_5.config_registry import (
            graph_trainer_qwen35_moe_debugmodel,
        )
        from torchtitan.experiments.tpu.qwen3_5.gated_delta import TpuGatedDeltaNet

        cfg = graph_trainer_qwen35_moe_debugmodel()
        gdn_cfgs = [
            m for _, m, _, _ in cfg.model.traverse(TpuGatedDeltaNet.Config)
        ]
        self.assertTrue(gdn_cfgs)
        mod = gdn_cfgs[0].build()
        mod.reset_at_documents = False
        dim = mod.in_proj_q.in_features
        v_heads = mod.in_proj_v.out_features // mod.value_head_dim
        # Stub inner_gated_delta_net so CPU trace exercises only the projection plumbing.
        class _StubInner(torch.nn.Module):
            def forward(self, q, k, v, a, b, *args, **kwargs):
                return v.view(v.shape[0], v_heads, mod.value_head_dim)

        mod.inner_gated_delta_net = _StubInner()
        x = torch.randn(4, dim)
        with torch.fx.traceback.preserve_node_meta():
            gm = make_fx(lambda inp: mod(inp))(x)
        tagged_mm = [
            n for n in gm.graph.nodes
            if n.op == "call_function"
            and "mm" in str(n.target)
            and (n.meta.get("custom") or {}).get(REMAT_REGION) == GATED_DELTA_IN_PROJ
        ]
        untagged_mm = [
            n for n in gm.graph.nodes
            if n.op == "call_function"
            and "mm" in str(n.target)
            and (n.meta.get("custom") or {}).get(REMAT_REGION) != GATED_DELTA_IN_PROJ
        ]
        # 6 input projections tagged; 1 out_proj untagged.
        self.assertEqual(len(tagged_mm), 6)
        self.assertEqual(len(untagged_mm), 1)

    def test_saves_attention_wo_without_saving_weight_gather(self):
        """attention.wo scan region saves wo(o) matmul while keeping FSDP gathers recomputed."""
        from torchtitan.distributed.parallelism_context import MeshAxisName
        from torchtitan.distributed.spmd_types import spmd_mesh_group
        from torchtitan.experiments.tpu.deepseek_v3.mla_attention import (
            apply_wo_with_remat_region,
        )
        from torchtitan.models.common.linear import RowParallelLinear

        # Initialize thread-local SPMD mesh stack outside `scan` (as
        # `LayerStack._scan_spmd_mesh_window` does).
        spmd_mesh_group(MeshAxisName.TP)
        # Simulate SimpleFSDP's dynamic subclass wrapper on `RowParallelLinear`.
        wo = RowParallelLinear.Config(
            in_features=EXPERTS, out_features=EXPERTS, bias=False
        ).build()
        wo.__class__ = type("SimpleFSDPRowParallelLinear", (RowParallelLinear,), {})

        def _wo_term(scores: torch.Tensor) -> torch.Tensor:
            # Downstream nonlinear op (standing in for `ffn_norm(x + wo(o))`)
            # requires `wo(...)` output in backward unless `ATTENTION_WO` saves it.
            return torch.tanh(
                apply_wo_with_remat_region(wo, torch.sin(scores))
            ).sum(dim=-1, keepdim=True)

        want, legacy_captured = _run(_legacy, extra=_wo_term)
        got, captured = _run(_saving(ATTENTION_WO), extra=_wo_term)
        self._check_same_grads(got, want)
        # `_body` + `_wo_term` has 3 forward matmuls (each producing 2 backward
        # dgrad/wgrad matmuls = 6) + 3 recomputed forward matmuls = 9 under
        # `_legacy`; saving `ATTENTION_WO` eliminates `wo`'s forward recompute
        # (`9 -> 8` `aten.mm` ops in backward) while still recomputing `sin`.
        legacy_ops = _ops(legacy_captured[0][1])
        recomputed_ops = _ops(captured[0][1])
        self.assertEqual(legacy_ops.count("aten.mm.default"), 9)
        self.assertEqual(recomputed_ops.count("aten.mm.default"), 8)
        self.assertIn("aten.sin.default", recomputed_ops)

        # Verify FX trace tags only wo's mm (not the upstream sin op).
        x = torch.randn(4, EXPERTS)
        with torch.fx.traceback.preserve_node_meta():
            gm = make_fx(lambda inp: apply_wo_with_remat_region(wo, torch.sin(inp)))(x)
        tagged_mm = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function"
            and "mm" in str(n.target)
            and (n.meta.get("custom") or {}).get(REMAT_REGION) == ATTENTION_WO
        ]
        tagged_sin = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function"
            and "sin" in str(n.target)
            and (n.meta.get("custom") or {}).get(REMAT_REGION) == ATTENTION_WO
        ]
        self.assertEqual(len(tagged_mm), 1)
        self.assertEqual(len(tagged_sin), 0)

    def test_saves_qkv_a_and_ffn_w13_while_recomputing_norms_and_swiglu(self):
        """attention.qkv_a, feed_forward.w13, and moe.shared_experts.w13 save pre-act GEMMs only."""
        from torchtitan.distributed.parallelism_context import MeshAxisName
        from torchtitan.distributed.spmd_types import spmd_mesh_group
        from torchtitan.experiments.tpu.deepseek_v3.mla_attention import (
            apply_qkv_a_with_remat_region,
        )
        from torchtitan.models.common.feed_forward import FeedForward
        from torchtitan.models.common.linear import (
            ColumnParallelLinear,
            RowParallelLinear,
            SharedExpertRowParallelLinear,
        )

        spmd_mesh_group(MeshAxisName.TP)

        # 1. attention.qkv_a saves wq_a(x) while recomputing downstream nonlinear norm.
        wq_a = ColumnParallelLinear.Config(
            in_features=EXPERTS, out_features=EXPERTS, bias=False
        ).build()
        wq_a.__class__ = type("SimpleFSDPColumnParallelLinear", (ColumnParallelLinear,), {})

        def _qkv_a_term(scores: torch.Tensor) -> torch.Tensor:
            latent = apply_qkv_a_with_remat_region(wq_a, scores)
            return torch.tanh(latent).sum(dim=-1, keepdim=True)

        want_q, leg_q = _run(_legacy, extra=_qkv_a_term)
        got_q, cap_q = _run(_saving(ATTENTION_QKV_A), extra=_qkv_a_term)
        self._check_same_grads(got_q, want_q)
        self.assertEqual(
            _ops(leg_q[0][1]).count("aten.mm.default")
            - _ops(cap_q[0][1]).count("aten.mm.default"),
            1,
        )

        # 2. feed_forward.w13 & moe.shared_experts.w13 save pre-SwiGLU w13(x)
        #    while keeping SwiGLU (silu) recomputed in backward.
        for w2_cls, expected_region in (
            (RowParallelLinear, FEED_FORWARD_W13),
            (SharedExpertRowParallelLinear, MOE_SHARED_EXPERTS_W13),
        ):
            ffn = FeedForward.Config(
                w13=ColumnParallelLinear.Config(
                    in_features=EXPERTS,
                    out_features=EXPERTS,
                    num_linears=2,
                    bias=False,
                ),
                w2=w2_cls.Config(
                    in_features=EXPERTS, out_features=EXPERTS, bias=False
                ),
            ).build()
            self.assertEqual(ffn._w13_remat_region, expected_region)

            def _ffn_term(scores: torch.Tensor, _m=ffn) -> torch.Tensor:
                return _m(scores).sum(dim=-1, keepdim=True)

            want_f, leg_f = _run(_legacy, extra=_ffn_term)
            got_f, cap_f = _run(_saving(expected_region), extra=_ffn_term)
            self._check_same_grads(got_f, want_f)
            # Saving w13 eliminates 1 forward `aten.mm` replay in backward while
            # SwiGLU (`aten.silu`) is still recomputed in backward!
            self.assertEqual(
                _ops(leg_f[0][1]).count("aten.mm.default")
                - _ops(cap_f[0][1]).count("aten.mm.default"),
                1,
                msg=expected_region,
            )
            self.assertIn("aten.silu.default", _ops(cap_f[0][1]))


if __name__ == "__main__":
    absltest.main()
