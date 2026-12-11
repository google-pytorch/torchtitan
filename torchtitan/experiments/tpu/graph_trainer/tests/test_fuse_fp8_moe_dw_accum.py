"""Unit tests for `fuse_fp8_moe_dw_accum` FX pass."""

from __future__ import annotations

import operator

from absl.testing import absltest
from absl.testing import parameterized
import torch
import torch.fx as fx

from torchtitan.experiments.tpu.components.grouped_experts import (
    TpuGroupedExperts,
)
from torchtitan.experiments.tpu.graph_trainer.passes.fuse_fp8_moe_dw_accum import (
    apply_fuse_fp8_moe_dw_accum_pass,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    _optimization_barrier,
)
from torchtitan.experiments.tpu.kernels import fp8_expert_segment_matmul  # noqa: F401  # pylint: disable=unused-import


def _fake(shape, dtype=torch.bfloat16):
    return torch.empty(shape, dtype=dtype, device="meta")


def _bwd_op_and_args(g: fx.Graph, idx: int, *, fused: bool, shared: dict):
    if fused:
        op = torch.ops.tt_experts.fp8_moe_mlp_fused_bwd.default
        args = (
            g.placeholder(f"dout{idx}"),
            g.placeholder(f"xq{idx}"),
            g.placeholder(f"xs{idx}"),
            g.placeholder(f"rs{idx}"),
            shared["w13_q"],
            shared["w13_s"],
            shared["w2_q"],
            shared["w2_s"],
            g.placeholder(f"gs{idx}"),
            *([0] * 16),
        )
    else:
        op = torch.ops.tt_experts.fp8_moe_mlp_bwd.default
        args = (
            g.placeholder(f"dout{idx}"),
            g.placeholder(f"xq{idx}"),
            g.placeholder(f"xs{idx}"),
            g.placeholder(f"gu{idx}"),
            g.placeholder(f"rs{idx}"),
            g.placeholder(f"hq{idx}"),
            g.placeholder(f"hs{idx}"),
            shared["w13_q"],
            shared["w13_s"],
            shared["w2_q"],
            shared["w2_s"],
            g.placeholder(f"gs{idx}"),
            *([0] * 13),
        )
    return op, args


def _build_chunked_graph(
    *,
    num_chunks: int = 2,
    fused: bool = False,
    fp32_widened: bool = True,
    reverse_add: bool = False,
    extra_user_on_dw13: bool = False,
    alpha: int = 1,
    mixed_overflow_leaf: bool = False,
    with_c4_barriers: bool = False,
) -> fx.GraphModule:
    g = fx.Graph()
    shared = {
        "w13_q": g.placeholder("w13_q"),
        "w13_s": g.placeholder("w13_s"),
        "w2_q": g.placeholder("w2_q"),
        "w2_s": g.placeholder("w2_s"),
    }
    entry_inputs = [g.placeholder(f"entry_{i}") for i in range(num_chunks)]

    dw13_terms: list[fx.Node] = []
    dw2_terms: list[fx.Node] = []
    dw13_raw: list[fx.Node] = []
    dw2_raw: list[fx.Node] = []
    bwds: list[fx.Node] = []
    barriers: list[fx.Node] = []

    dw13_running: fx.Node | None = None
    dw2_running: fx.Node | None = None

    for c in range(num_chunks):
        # Model `insert_ep_chunk_barriers` (`max_inflight=2`) before chunk c >= 2:
        # dead-end operands are chunk (c - 2)'s exits (cast or running fp32 sum).
        if with_c4_barriers and c >= 2:
            if c == 2:
                prev_exit_w13 = dw13_terms[0]
                prev_exit_w2 = dw2_terms[0]
            else:
                assert dw13_running is not None and dw2_running is not None
                prev_exit_w13 = dw13_running
                prev_exit_w2 = dw2_running
            entry_in = entry_inputs[c]
            entry_in.meta["val"] = _fake((32, 128))
            b = g.call_function(
                _optimization_barrier,
                args=(entry_in, prev_exit_w13, prev_exit_w2),
            )
            b.meta["val"] = (
                entry_in.meta["val"],
                prev_exit_w13.meta["val"],
                prev_exit_w2.meta["val"],
            )
            b.meta["autograd_backward"] = True
            barriers.append(b)
            # Only slot 0 (`entry_in`) has a getitem consumer; slots 1, 2 are dead-end.
            _ = g.call_function(operator.getitem, args=(b, 0))

        op, args = _bwd_op_and_args(g, c, fused=fused, shared=shared)
        bwd = g.call_function(op, args=args)
        bwd.meta["autograd_backward"] = True
        bwd.meta["custom"] = {"ep_chunk_idx": num_chunks - 1 - c}
        bwds.append(bwd)

        dw13 = g.call_function(operator.getitem, args=(bwd, 1))
        dw13.meta["val"] = _fake((4, 64, 256))
        dw13.meta["autograd_backward"] = True
        dw2 = g.call_function(operator.getitem, args=(bwd, 2))
        dw2.meta["val"] = _fake((4, 128, 64))
        dw2.meta["autograd_backward"] = True
        dw13_raw.append(dw13)
        dw2_raw.append(dw2)

        if fp32_widened:
            t13 = g.call_function(
                torch.ops.aten._to_copy.default,
                args=(dw13,),
                kwargs={"dtype": torch.float32},
            )
            t13.meta["val"] = _fake((4, 64, 256), dtype=torch.float32)
            t2 = g.call_function(
                torch.ops.aten._to_copy.default,
                args=(dw2,),
                kwargs={"dtype": torch.float32},
            )
            t2.meta["val"] = _fake((4, 128, 64), dtype=torch.float32)
        else:
            t13, t2 = dw13, dw2
        dw13_terms.append(t13)
        dw2_terms.append(t2)

        # Accumulate running sum after chunk 1 for c=4 barrier realism.
        if c == 1 and with_c4_barriers:
            dw13_running = g.call_function(
                torch.ops.aten.add.Tensor, args=(dw13_terms[0], dw13_terms[1])
            )
            dw13_running.meta["val"] = t13.meta["val"]
            dw2_running = g.call_function(
                torch.ops.aten.add.Tensor, args=(dw2_terms[0], dw2_terms[1])
            )
            dw2_running.meta["val"] = t2.meta["val"]

    add_kwargs = {"alpha": alpha} if alpha != 1 else {}
    if with_c4_barriers:
        assert dw13_running is not None and dw2_running is not None
        s13, s2 = dw13_running, dw2_running
        for c in range(2, num_chunks):
            s13 = g.call_function(
                torch.ops.aten.add.Tensor, args=(s13, dw13_terms[c])
            )
            s13.meta["val"] = dw13_terms[c].meta["val"]
            s2 = g.call_function(
                torch.ops.aten.add.Tensor, args=(s2, dw2_terms[c])
            )
            s2.meta["val"] = dw2_terms[c].meta["val"]
    else:
        s13 = dw13_terms[0]
        s2 = dw2_terms[0]
        for c in range(1, num_chunks):
            pair13 = (dw13_terms[c], s13) if reverse_add else (s13, dw13_terms[c])
            pair2 = (dw2_terms[c], s2) if reverse_add else (s2, dw2_terms[c])
            s13 = g.call_function(
                torch.ops.aten.add.Tensor, args=pair13, kwargs=add_kwargs
            )
            s13.meta["val"] = dw13_terms[c].meta["val"]
            s2 = g.call_function(
                torch.ops.aten.add.Tensor, args=pair2, kwargs=add_kwargs
            )
            s2.meta["val"] = dw2_terms[c].meta["val"]

    if mixed_overflow_leaf:
        overflow_w13 = g.placeholder("overflow_w13")
        overflow_w13.meta["val"] = s13.meta["val"]
        s13 = g.call_function(
            torch.ops.aten.add.Tensor, args=(s13, overflow_w13)
        )
        s13.meta["val"] = dw13_terms[0].meta["val"]

    if fp32_widened:
        out13 = g.call_function(
            torch.ops.aten._to_copy.default,
            args=(s13,),
            kwargs={"dtype": torch.bfloat16},
        )
        out13.meta["val"] = _fake((4, 64, 256))
        out2 = g.call_function(
            torch.ops.aten._to_copy.default,
            args=(s2,),
            kwargs={"dtype": torch.bfloat16},
        )
        out2.meta["val"] = _fake((4, 128, 64))
    else:
        out13, out2 = s13, s2

    outs = [out13, out2]
    if extra_user_on_dw13:
        outs.append(dw13_raw[0])
    g.output(tuple(outs))
    return fx.GraphModule(torch.nn.Module(), g)


def _ancestors(node: fx.Node) -> set[fx.Node]:
    visited: set[fx.Node] = set()
    stack = list(node.all_input_nodes)
    while stack:
        cur = stack.pop()
        if cur not in visited:
            visited.add(cur)
            stack.extend(cur.all_input_nodes)
    return visited


class FuseFp8MoeDwAccumTest(parameterized.TestCase):

    def _op_names(self, gm: fx.GraphModule) -> list[str]:
        return [
            n.target.name()
            for n in gm.graph.nodes
            if n.op == "call_function"
            and isinstance(n.target, torch._ops.OpOverload)
        ]

    @parameterized.product(
        fused=(False, True),
        fp32_widened=(False, True),
        reverse_add=(False, True),
    )
    def test_folds_both_dw13_and_dw2_for_both_families(
        self, fused, fp32_widened, reverse_add
    ):
        gm = _build_chunked_graph(
            num_chunks=2,
            fused=fused,
            fp32_widened=fp32_widened,
            reverse_add=reverse_add,
        )
        apply_fuse_fp8_moe_dw_accum_pass(gm)
        names = self._op_names(gm)
        base = (
            "tt_experts::fp8_moe_mlp_fused_bwd"
            if fused
            else "tt_experts::fp8_moe_mlp_bwd"
        )
        accum = f"{base}_accum"
        self.assertEqual(names.count(base), 1)
        self.assertEqual(names.count(accum), 1)
        self.assertEqual(names.count("aten::add.Tensor"), 0)
        self.assertEqual(names.count("aten::_to_copy"), 0)
        accum_node = next(
            n
            for n in gm.graph.nodes
            if n.op == "call_function"
            and isinstance(n.target, torch._ops.OpOverload)
            and n.target.name() == accum
        )
        # Base args (including dx_first_barrier) + 2 partial_sum tensors.
        expected_args = 27
        self.assertLen(accum_node.args, expected_args)
        # Both partial_sum inputs must be single-consumer for in-place donation.
        self.assertLen(accum_node.args[-2].users, 1)
        self.assertLen(accum_node.args[-1].users, 1)

    def test_single_weight_upgrade_when_other_has_extra_user(self):
        gm = _build_chunked_graph(
            num_chunks=2,
            fused=True,
            fp32_widened=True,
            extra_user_on_dw13=True,
        )
        apply_fuse_fp8_moe_dw_accum_pass(gm)
        names = self._op_names(gm)
        # dW13 skipped due to extra user, while dW2 still fuses cleanly.
        self.assertEqual(
            names.count("tt_experts::fp8_moe_mlp_fused_bwd"), 1
        )
        self.assertEqual(
            names.count("tt_experts::fp8_moe_mlp_fused_bwd_accum_w2"), 1
        )
        self.assertEqual(names.count("aten::add.Tensor"), 1)

    def test_c4_with_ep_chunk_barriers_preserves_max_inflight_and_donation(
        self,
    ):
        gm = _build_chunked_graph(
            num_chunks=4,
            fused=True,
            fp32_widened=True,
            with_c4_barriers=True,
        )
        apply_fuse_fp8_moe_dw_accum_pass(gm)
        names = self._op_names(gm)
        self.assertEqual(
            names.count("tt_experts::fp8_moe_mlp_fused_bwd"), 1
        )
        self.assertEqual(
            names.count("tt_experts::fp8_moe_mlp_fused_bwd_accum"), 3
        )
        self.assertEqual(names.count("aten::add.Tensor"), 0)
        self.assertEqual(names.count("aten::_to_copy.default"), 0)

        bwd_nodes = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function"
            and isinstance(n.target, torch._ops.OpOverload)
            and n.target.name().startswith("tt_experts::fp8_moe_mlp_fused_bwd")
        ]
        self.assertLen(bwd_nodes, 4)

        # Every partial_sum operand passed to chunks 1..3 must have 1 user.
        for bwd in bwd_nodes[1:]:
            self.assertLen(bwd.args[-2].users, 1)
            self.assertLen(bwd.args[-1].users, 1)

        # Chunk barriers (3-arg barriers, distinct from 2-arg local token barriers):
        # chunk 2's barrier must depend on bwd[0] only (NOT bwd[1]);
        # chunk 3's barrier must depend on bwd[1] (NOT bwd[2]).
        chunk_barriers = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function"
            and n.target is _optimization_barrier
            and len(n.args) == 3
        ]
        self.assertLen(chunk_barriers, 2)
        b0_anc = _ancestors(chunk_barriers[0])
        self.assertIn(bwd_nodes[0], b0_anc)
        self.assertNotIn(bwd_nodes[1], b0_anc)
        b1_anc = _ancestors(chunk_barriers[1])
        self.assertIn(bwd_nodes[1], b1_anc)
        self.assertNotIn(bwd_nodes[2], b1_anc)

        # Barrier meta['val'] updated to BF16 slice-token tensors.
        for b in chunk_barriers:
            self.assertEqual(b.meta["val"][1].dtype, torch.bfloat16)
            self.assertEqual(b.meta["val"][1].shape, torch.Size([1, 1, 128]))
            self.assertEqual(b.meta["val"][2].dtype, torch.bfloat16)
            self.assertEqual(b.meta["val"][2].shape, torch.Size([1, 1, 64]))

    def test_mixed_overflow_leaf_skips_dw13_but_fuses_dw2(self):
        gm = _build_chunked_graph(
            num_chunks=2,
            fused=False,
            fp32_widened=True,
            mixed_overflow_leaf=True,
        )
        apply_fuse_fp8_moe_dw_accum_pass(gm)
        names = self._op_names(gm)
        self.assertEqual(names.count("tt_experts::fp8_moe_mlp_bwd"), 1)
        self.assertEqual(
            names.count("tt_experts::fp8_moe_mlp_bwd_accum_w2"), 1
        )
        # The 2 dW13 adds (chunk0+chunk1 + overflow) stay intact; dW2 add folded.
        self.assertEqual(names.count("aten::add.Tensor"), 2)

    def test_skips_non_unit_alpha(self):
        gm = _build_chunked_graph(
            num_chunks=2, fused=False, fp32_widened=False, alpha=2
        )
        apply_fuse_fp8_moe_dw_accum_pass(gm)
        names = self._op_names(gm)
        self.assertEqual(names.count("tt_experts::fp8_moe_mlp_bwd"), 2)
        self.assertEqual(names.count("aten::add.Tensor"), 2)

    def test_folds_inside_scan_subgraph(self):
        sub = _build_chunked_graph(num_chunks=2, fused=True, fp32_widened=True)
        root_mod = torch.nn.Module()
        root_mod.scan_body_0 = sub
        g = fx.Graph()
        body_attr = g.get_attr("scan_body_0")
        init = g.placeholder("init")
        xs = g.placeholder("xs")
        out = g.call_function(
            torch.ops.higher_order.scan, args=(body_attr, [init], [xs], ())
        )
        g.output(out)
        root = fx.GraphModule(root_mod, g)

        apply_fuse_fp8_moe_dw_accum_pass(root)
        names = self._op_names(root.scan_body_0)
        self.assertEqual(
            names.count("tt_experts::fp8_moe_mlp_fused_bwd_accum"), 1
        )
        self.assertEqual(names.count("aten::add.Tensor"), 0)

    def test_opt_in_config_defaults_are_false(self):
        cfg = TpuGroupedExperts.Config(dim=128, hidden_dim=256, num_experts=4)
        self.assertFalse(cfg.fp8_fuse_dw_accum)
        self.assertFalse(cfg.fp8_fused_w13_fwd)


if __name__ == "__main__":
    absltest.main()
