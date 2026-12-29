# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The all-gather bucketing pass on real forward and backward scan bodies.

The body all-gathers six weight shards with ``gather_slice``, and recomputes
all six in the backward scan body under ``scan_with_remat_policy``. Tests label
them with two layers, the way a body that runs several layers is labeled.
"""

from absl.testing import absltest, parameterized
import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.experiments.graph_trainer.make_fx_tracer import minimal_fx_tracer
from torchtitan.experiments.tpu.graph_trainer.passes.bucket_all_gathers import (
    apply_scan_all_gather_bucketing_pass,
    bucket_all_gathers,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    ScanFSDPSpec,
    gather_slice,
)
from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
    scan_with_remat_policy,
)

_AG = torch.ops._c10d_functional.all_gather_into_tensor.default
_WAIT = torch.ops._c10d_functional.wait_tensor.default
_LAYERS = 3


def _params(dim):
    """Parameter -> (per-layer shard shape on 2 ranks, layer label)."""
    return {
        "a": ((dim // 2, dim), "layers.0.a"),
        "b": ((dim // 2, dim), "layers.0.b"),
        "n": ((dim // 2,), "layers.1.n"),
        "m": ((dim // 2,), "layers.1.m"),
        "o": ((dim // 2,), "layers.1.o"),
        "p": ((dim // 2,), "layers.1.p"),
    }


def _trace(dtype, dim=64):
    """The traced step, its inputs, and its forward and backward scan bodies."""
    pg = dist.group.WORLD
    spec = ScanFSDPSpec(
        group_name=pg.group_name,
        group=pg,
        param_dtype=None,
        reduce_dtype=None,
        sharded=True,
    )

    params = _params(dim)

    def body(c, ws):
        a, b, n, m, o, p = (gather_slice(ws[k], spec) for k in params)
        # Use m*m (not +m) so all six weights are needed in backward remat.
        return torch.tanh(c @ a) @ b * n + m * m + o * p, c.new_zeros(())

    def step(h, ws):
        out, _ = scan_with_remat_policy(body, h, ws, frozenset())
        return torch.autograd.grad(out.square().sum(), (h, *ws.values()))

    torch._dynamo.reset()
    torch.manual_seed(dist.get_rank())
    h = torch.randn(4, dim, dtype=dtype, requires_grad=True)
    ws = {
        k: torch.randn(_LAYERS, *shape, dtype=dtype, requires_grad=True)
        for k, (shape, _) in params.items()
    }
    traced = minimal_fx_tracer(step)(h, ws)
    scans = traced.gm.graph.find_nodes(
        op="call_function", target=torch.ops.higher_order.scan
    )
    (fwd,) = [n for n in scans if not n.meta.get("autograd_backward")]
    (bwd,) = [n for n in scans if n.meta.get("autograd_backward")]
    fwd_gm = getattr(traced.gm, fwd.args[0].target)
    bwd_gm = getattr(traced.gm, bwd.args[0].target)
    # Label each all-gather with its parameter's layer in both scan bodies.
    for body_gm in (fwd_gm, bwd_gm):
        gathered = {}
        for ag in body_gm.graph.find_nodes(op="call_function", target=_AG):
            numel = ag.meta["val"].numel()
            label = [
                fqn
                for _, (shape, fqn) in params.items()
                if torch.Size(shape).numel() * 2 == numel and fqn not in gathered
            ][0]
            gathered[label] = ag
            ag.meta.setdefault("custom", {})["module_fqn"] = label
    return traced, (h, ws), fwd_gm, bwd_gm


def _all_gathers(body_gm):
    return body_gm.graph.find_nodes(op="call_function", target=_AG)


class BucketAllGathersTest(parameterized.TestCase):

    def setUp(self):
        super().setUp()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)

    def tearDown(self):
        dist.destroy_process_group()
        super().tearDown()

    def test_one_bucket_per_layer_fwd_and_bwd(self):
        traced, _, fwd_gm, bwd_gm = _trace(torch.float32)
        for body_gm in (fwd_gm, bwd_gm):
            self.assertLen(_all_gathers(body_gm), 6)
        apply_scan_all_gather_bucketing_pass(traced.gm, max_output_bytes=1 << 30)
        for body_gm in (fwd_gm, bwd_gm):
            buckets = _all_gathers(body_gm)
            self.assertLen(buckets, 2)
            # Each rank's shard is whole [8, 1024] f32 blocks; gathered is 2x.
            for ag in buckets:
                self.assertEqual(ag.args[0].meta["val"].shape[1], 1024)
                self.assertEqual(ag.args[0].meta["val"].shape[0] % 8, 0)
                self.assertEqual(ag.meta["val"].shape[1], 1024)
                self.assertEqual(
                    ag.meta["val"].shape[0], 2 * ag.args[0].meta["val"].shape[0]
                )

    @parameterized.parameters(64, 128)
    def test_parts_start_on_a_row_and_none_is_empty(self, dim):
        # At dim 128 layer 0's bucket is exactly two [8, 1024] blocks: no tail pad.
        traced, _, fwd_gm, bwd_gm = _trace(torch.float32, dim=dim)
        apply_scan_all_gather_bucketing_pass(traced.gm, max_output_bytes=1 << 30)
        for body_gm in (fwd_gm, bwd_gm):
            splits = body_gm.graph.find_nodes(
                op="call_function",
                target=torch.ops.aten.split_with_sizes.default,
            )
            self.assertLen(splits, 2)
            for split in splits:
                self.assertNotIn(0, split.args[1])
                self.assertTrue(all(n % 1024 == 0 for n in split.args[1]))

    def test_bucket_is_concatenated_along_rows(self):
        traced, _, fwd_gm, bwd_gm = _trace(torch.float32)
        apply_scan_all_gather_bucketing_pass(traced.gm, max_output_bytes=1 << 30)
        for body_gm in (fwd_gm, bwd_gm):
            for ag in _all_gathers(body_gm):
                cat = ag.args[0]
                self.assertIs(cat.target, torch.ops.aten.cat.default)
                self.assertEqual(cat.args[1], 0)
                rows, row = cat.meta["val"].shape
                self.assertEqual(row, 1024)
                self.assertEqual(ag.meta["val"].shape, (2 * rows, 1024))

    def test_bucket_cap_splits_a_layer(self):
        # float32 on 2 ranks: one tile is 2 x [8, 1024] x 4 B = 64 KiB.
        # At dim 256, a and b are 256 KiB each and the four norms 8 KiB each
        # (32 KiB, padded to 64 KiB).
        cap = 64 * 1024
        traced, _, fwd_gm, bwd_gm = _trace(torch.float32, dim=256)
        apply_scan_all_gather_bucketing_pass(
            traced.gm, max_output_bytes=1 << 30, max_bucket_bytes=cap
        )
        for body_gm in (fwd_gm, bwd_gm):
            buckets = [
                ag
                for ag in _all_gathers(body_gm)
                if ag.args[0].meta["val"].shape[-1] == 1024
            ]
            # Layer 0: a and b stay alone (over cap). Layer 1: four norms share
            # one bucket whose padded gathered size is exactly the cap.
            self.assertLen(_all_gathers(body_gm), 3)
            self.assertLen(buckets, 1)
            for ag in buckets:
                val = ag.meta["val"]
                self.assertLessEqual(val.numel() * val.element_size(), cap)

    def test_cap_below_one_tile_buckets_nothing(self):
        # Two 8 KiB norms fit a 16 KiB cap unpadded, but their bucket would be
        # padded to one 64 KiB tile, so nothing is bucketed.
        traced, _, fwd_gm, bwd_gm = _trace(torch.float32)
        apply_scan_all_gather_bucketing_pass(
            traced.gm, max_output_bytes=1 << 30, max_bucket_bytes=16 * 1024
        )
        for body_gm in (fwd_gm, bwd_gm):
            self.assertLen(_all_gathers(body_gm), 6)

    def test_large_outputs_stay_alone(self):
        traced, _, fwd_gm, bwd_gm = _trace(torch.float32)
        # a and b gathered outputs are 16 KiB each, norms are 256 B.
        apply_scan_all_gather_bucketing_pass(traced.gm, max_output_bytes=1024)
        for body_gm in (fwd_gm, bwd_gm):
            self.assertLen(_all_gathers(body_gm), 3)

    def test_activation_all_gathers_stay_alone(self):
        traced, _, fwd_gm, _ = _trace(torch.float32)
        # Replace layer 0's first all-gather input with a computed activation.
        ag = _all_gathers(fwd_gm)[0]
        x = ag.args[0]
        with fwd_gm.graph.inserting_before(ag):
            act = fwd_gm.graph.call_function(torch.ops.aten.add.Tensor, (x, x))
            act.meta["val"] = x.meta["val"]
        ag.update_arg(0, act)
        apply_scan_all_gather_bucketing_pass(traced.gm, max_output_bytes=1 << 30)
        self.assertIn(ag, _all_gathers(fwd_gm))
        # Layer 0 keeps activation ag + remaining single weight ag; layer 1 buckets.
        self.assertLen(_all_gathers(fwd_gm), 3)

    def test_non_contiguous_shard_is_cloned_contiguous(self):
        g = torch.fx.Graph()
        x1 = g.placeholder("x1")
        x1.meta["val"] = torch.empty(4, 8).transpose(0, 1)
        x2 = g.placeholder("x2")
        x2.meta["val"] = torch.empty(8, 4)
        ag1 = g.call_function(_AG, (x1, 2, "0"))
        ag1.meta["val"] = torch.empty(16, 4)
        w1 = g.call_function(_WAIT, (ag1,))
        w1.meta["val"] = ag1.meta["val"]
        ag2 = g.call_function(_AG, (x2, 2, "0"))
        ag2.meta["val"] = torch.empty(16, 4)
        w2 = g.call_function(_WAIT, (ag2,))
        w2.meta["val"] = ag2.meta["val"]
        g.output((w1, w2))

        done = bucket_all_gathers(g, max_output_bytes=1 << 30)
        self.assertLen(done, 1)
        self.assertLen(g.find_nodes(op="call_function", target=_AG), 1)
        # x1 was non-contiguous so an input clone(contiguous_format) was emitted.
        input_clones = [
            n
            for n in g.find_nodes(
                op="call_function", target=torch.ops.aten.clone.default
            )
            if n.args == (x1,)
        ]
        self.assertLen(input_clones, 1)

    def test_empty_tensor_is_skipped(self):
        g = torch.fx.Graph()
        x1 = g.placeholder("x1")
        x1.meta["val"] = torch.empty(0, 8)
        x2 = g.placeholder("x2")
        x2.meta["val"] = torch.empty(0, 8)
        ag1 = g.call_function(_AG, (x1, 2, "0"))
        ag1.meta["val"] = torch.empty(0, 8)
        w1 = g.call_function(_WAIT, (ag1,))
        w1.meta["val"] = ag1.meta["val"]
        ag2 = g.call_function(_AG, (x2, 2, "0"))
        ag2.meta["val"] = torch.empty(0, 8)
        w2 = g.call_function(_WAIT, (ag2,))
        w2.meta["val"] = ag2.meta["val"]
        g.output((w1, w2))

        done = bucket_all_gathers(g, max_output_bytes=1 << 30)
        self.assertEmpty(done)
        self.assertLen(g.find_nodes(op="call_function", target=_AG), 2)

    def test_chained_all_gather_is_not_bucketed(self):
        g = torch.fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = torch.empty(2, 8)
        ag1 = g.call_function(_AG, (x, 2, "0"))
        ag1.meta["val"] = torch.empty(4, 8)
        w1 = g.call_function(_WAIT, (ag1,))
        w1.meta["val"] = ag1.meta["val"]
        ag2 = g.call_function(_AG, (w1, 2, "0"))
        ag2.meta["val"] = torch.empty(8, 8)
        w2 = g.call_function(_WAIT, (ag2,))
        w2.meta["val"] = ag2.meta["val"]
        g.output((w2,))

        done = bucket_all_gathers(g, max_output_bytes=1 << 30)
        self.assertEmpty(done)
        self.assertLen(g.find_nodes(op="call_function", target=_AG), 2)

    def test_without_layer_labels_one_bucket_per_body(self):
        traced, _, fwd_gm, bwd_gm = _trace(torch.float32)
        for body_gm in (fwd_gm, bwd_gm):
            for ag in _all_gathers(body_gm):
                del ag.meta["custom"]["module_fqn"]
        apply_scan_all_gather_bucketing_pass(traced.gm, max_output_bytes=1 << 30)
        for body_gm in (fwd_gm, bwd_gm):
            self.assertLen(_all_gathers(body_gm), 1)


if __name__ == "__main__":
    absltest.main()
