# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The bucketing pass on a real scan backward body.

The body all-gathers six weight shards with ``gather_slice``, so its backward
has six FSDP reduce-scatters. Tests label them with two layers, the way a
body that runs several layers is labeled.
"""

from absl.testing import absltest, parameterized
import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.experiments.graph_trainer.make_fx_tracer import minimal_fx_tracer
from torchtitan.experiments.tpu.graph_trainer.passes.bucket_reduce_scatters import (
    apply_scan_reduce_scatter_bucketing_pass,
    bucket_reduce_scatters,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    ScanFSDPSpec,
    gather_slice,
)
from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
    scan_with_remat_policy,
)

_RS = torch.ops._c10d_functional.reduce_scatter_tensor.default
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
    """The traced step, its inputs, and its backward scan body."""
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
        return torch.tanh(c @ a) @ b * n + m + o * p, c.new_zeros(())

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
    (bwd,) = [
        n
        for n in traced.gm.graph.find_nodes(
            op="call_function", target=torch.ops.higher_order.scan
        )
        if n.meta.get("autograd_backward")
    ]
    body_gm = getattr(traced.gm, bwd.args[0].target)
    # Label each reduce-scatter with its parameter's layer.
    gathered = {}
    for rs in body_gm.graph.find_nodes(op="call_function", target=_RS):
        numel = rs.meta["val"].numel() * 2
        label = [
            fqn
            for k, (shape, fqn) in params.items()
            if torch.Size(shape).numel() * 2 == numel and fqn not in gathered
        ][0]
        gathered[label] = rs
        rs.meta.setdefault("custom", {})["module_fqn"] = label
    return traced, (h, ws), body_gm


def _reduce_scatters(body_gm):
    return body_gm.graph.find_nodes(op="call_function", target=_RS)


class BucketReduceScattersTest(parameterized.TestCase):

    def setUp(self):
        super().setUp()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)

    def tearDown(self):
        dist.destroy_process_group()
        super().tearDown()

    def test_one_bucket_per_layer(self):
        traced, _, body_gm = _trace(torch.float32)
        self.assertLen(_reduce_scatters(body_gm), 6)
        apply_scan_reduce_scatter_bucketing_pass(traced.gm, max_input_bytes=1 << 30)
        buckets = _reduce_scatters(body_gm)
        self.assertLen(buckets, 2)
        # Each rank's shard is whole [8, 1024] f32 blocks.
        for rs in buckets:
            self.assertEqual(rs.meta["val"].shape[1], 1024)
            self.assertEqual(rs.meta["val"].shape[0] % 8, 0)

    @parameterized.parameters(64, 128)
    def test_parts_start_on_a_row_and_none_is_empty(self, dim):
        # TorchTPU mis-lowers a view of the result that starts mid-row of
        # [rows, 1024], and aborts on an empty slice. At dim 128 layer 0's
        # bucket is exactly two [8, 1024] blocks: no tail pad.
        traced, _, body_gm = _trace(torch.float32, dim=dim)
        apply_scan_reduce_scatter_bucketing_pass(traced.gm, max_input_bytes=1 << 30)
        splits = body_gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.split_with_sizes.default
        )
        self.assertLen(splits, 2)
        for split in splits:
            self.assertNotIn(0, split.args[1])
            self.assertTrue(all(n % 1024 == 0 for n in split.args[1]))

    def test_bucket_is_concatenated_along_rows(self):
        # The concat must be [group, rows, 1024] along rows, so the reshape
        # that feeds the reduce-scatter only merges leading dims: a reshape of
        # a [group, K] bucket makes XLA copy all of it.
        traced, _, body_gm = _trace(torch.float32)
        apply_scan_reduce_scatter_bucketing_pass(traced.gm, max_input_bytes=1 << 30)
        for rs in _reduce_scatters(body_gm):
            (cat,) = rs.args[0].all_input_nodes
            self.assertIs(cat.target, torch.ops.aten.cat.default)
            self.assertEqual(cat.args[1], 1)
            group, rows, row = cat.meta["val"].shape
            self.assertEqual(row, 1024)
            self.assertEqual(rs.args[0].meta["val"].shape, (group * rows, 1024))

    def test_dense_bucket_takes_small_chunks(self):
        # dim 64 on 2 ranks: the four norms have 32-element chunks, a and b
        # 2048. With a 1024-element limit the norms (layer 1) go to one dense
        # all-reduce and a, b (layer 0) to the reduce-scatter bucket.
        traced, _, body_gm = _trace(torch.float32)
        apply_scan_reduce_scatter_bucketing_pass(
            traced.gm, max_input_bytes=1 << 30, dense_max_chunk_elems=1024
        )
        self.assertLen(_reduce_scatters(body_gm), 1)
        all_reduces = body_gm.graph.find_nodes(
            op="call_function", target=torch.ops._c10d_functional.all_reduce.default
        )
        self.assertLen(all_reduces, 1)
        (ar,) = all_reduces
        # Four 64-element norms take one row each, padded to one [8, 1024] tile.
        self.assertEqual(tuple(ar.meta["val"].shape), (8, 1024))
        (cat,) = ar.all_input_nodes
        self.assertIs(cat.target, torch.ops.aten.cat.default)
        self.assertEqual(cat.args[1], 0)

    def test_dense_single_gradient_stays_in_reduce_scatter_bucket(self):
        # Exactly one gradient qualifies for the dense limit (32 <= 32), while
        # the second is larger (2048 > 32): the single dense candidate must
        # fall back to the reduce-scatter bucket so both bundle together.
        group_name = dist.group.WORLD.group_name
        g = torch.fx.Graph()
        small = g.placeholder("small")
        small.meta["val"] = torch.empty(64, dtype=torch.float32)
        large = g.placeholder("large")
        large.meta["val"] = torch.empty(4096, dtype=torch.float32)
        rs1 = g.call_function(_RS, (small, "sum", 2, group_name))
        rs1.meta["val"] = torch.empty(32, dtype=torch.float32)
        w1 = g.call_function(torch.ops._c10d_functional.wait_tensor.default, (rs1,))
        w1.meta["val"] = rs1.meta["val"]
        rs2 = g.call_function(_RS, (large, "sum", 2, group_name))
        rs2.meta["val"] = torch.empty(2048, dtype=torch.float32)
        w2 = g.call_function(torch.ops._c10d_functional.wait_tensor.default, (rs2,))
        w2.meta["val"] = rs2.meta["val"]
        g.output((w1, w2))

        bucket_reduce_scatters(
            g, max_input_bytes=1 << 30, dense_max_chunk_elems=32
        )
        self.assertLen(g.find_nodes(op="call_function", target=_RS), 1)
        self.assertEmpty(
            g.find_nodes(
                op="call_function",
                target=torch.ops._c10d_functional.all_reduce.default,
            )
        )

    def test_dense_bucket_respects_max_bucket_bytes(self):
        # float32 dense tile is [8, 1024] x 4 B = 32 KiB. Four 4096-element
        # gradients take 4 rows (16 KiB) each: two fit in one 32 KiB bucket,
        # so a 32 KiB cap splits them into two dense all-reduces.
        group_name = dist.group.WORLD.group_name
        g = torch.fx.Graph()
        waits = []
        for i in range(4):
            x = g.placeholder(f"g{i}")
            x.meta["val"] = torch.empty(4096, dtype=torch.float32)
            rs = g.call_function(_RS, (x, "sum", 2, group_name))
            rs.meta["val"] = torch.empty(2048, dtype=torch.float32)
            w = g.call_function(
                torch.ops._c10d_functional.wait_tensor.default, (rs,)
            )
            w.meta["val"] = rs.meta["val"]
            waits.append(w)
        g.output(tuple(waits))

        cap = 32 * 1024
        bucket_reduce_scatters(
            g,
            max_input_bytes=1 << 30,
            max_bucket_bytes=cap,
            dense_max_chunk_elems=2048,
        )
        self.assertEmpty(g.find_nodes(op="call_function", target=_RS))
        ars = g.find_nodes(
            op="call_function",
            target=torch.ops._c10d_functional.all_reduce.default,
        )
        self.assertLen(ars, 2)
        for ar in ars:
            val = ar.meta["val"]
            self.assertLessEqual(val.numel() * val.element_size(), cap)

    def test_bucket_cap_splits_a_layer(self):
        # float32 on 2 ranks: one tile is 2 x [8, 1024] x 4 B = 64 KiB, so no
        # bucket is smaller. At dim 256, a and b are 256 KiB each and the four
        # norms 8 KiB each (32 KiB, padded to 64 KiB).
        cap = 64 * 1024
        traced, _, body_gm = _trace(torch.float32, dim=256)
        apply_scan_reduce_scatter_bucketing_pass(
            traced.gm, max_input_bytes=1 << 30, max_bucket_bytes=cap
        )
        buckets = [
            rs for rs in _reduce_scatters(body_gm)
            if rs.args[0].meta["val"].shape[-1] == 1024
        ]
        # Layer 0: a and b each alone (over the cap together). Layer 1: the
        # four norms in one bucket, whose padded size is exactly the cap.
        self.assertLen(_reduce_scatters(body_gm), 3)
        self.assertLen(buckets, 1)
        for rs in buckets:
            val = rs.args[0].meta["val"]
            self.assertLessEqual(val.numel() * val.element_size(), cap)

    def test_cap_below_one_tile_buckets_nothing(self):
        # Two 8 KiB norms fit a 16 KiB cap unpadded, but their bucket would be
        # padded to one 64 KiB tile, so nothing is bucketed.
        traced, _, body_gm = _trace(torch.float32)
        apply_scan_reduce_scatter_bucketing_pass(
            traced.gm, max_input_bytes=1 << 30, max_bucket_bytes=16 * 1024
        )
        self.assertLen(_reduce_scatters(body_gm), 6)

    def test_large_inputs_stay_alone(self):
        traced, _, body_gm = _trace(torch.float32)
        # a and b are 16 KiB each, n and m 256 B.
        apply_scan_reduce_scatter_bucketing_pass(traced.gm, max_input_bytes=1024)
        self.assertLen(_reduce_scatters(body_gm), 3)

    def test_activation_reduce_scatters_stay_alone(self):
        traced, _, body_gm = _trace(torch.float32)
        # A result that other compute reads is an activation, not a gradient.
        rs = _reduce_scatters(body_gm)[0]
        (wait,) = rs.users
        x = body_gm.graph.find_nodes(op="placeholder")[0]
        with body_gm.graph.inserting_after(wait):
            body_gm.graph.call_function(torch.ops.aten.add.Tensor, (wait, x))
        apply_scan_reduce_scatter_bucketing_pass(traced.gm, max_input_bytes=1 << 30)
        self.assertIn(rs, _reduce_scatters(body_gm))
        self.assertLen(_reduce_scatters(body_gm), 3)

    def test_an_input_that_reads_another_result_is_skipped(self):
        # rs2 reduces rs1's result: one bucket would read rs1 before it exists.
        g = torch.fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = torch.empty(4, 8)
        rs1 = g.call_function(_RS, (x, "sum", 2, "0"))
        rs1.meta["val"] = torch.empty(2, 8)
        w1 = g.call_function(torch.ops._c10d_functional.wait_tensor.default, (rs1,))
        w1.meta["val"] = rs1.meta["val"]
        rs2 = g.call_function(_RS, (w1, "sum", 2, "0"))
        rs2.meta["val"] = torch.empty(1, 8)
        w2 = g.call_function(torch.ops._c10d_functional.wait_tensor.default, (rs2,))
        w2.meta["val"] = rs2.meta["val"]
        g.output((w2,))
        (done,) = bucket_reduce_scatters(g, max_input_bytes=1 << 30).values()
        self.assertTrue(done.startswith("skipped"), done)
        self.assertLen(g.find_nodes(op="call_function", target=_RS), 2)

    def test_without_layer_labels_one_bucket_per_body(self):
        traced, _, body_gm = _trace(torch.float32)
        for rs in _reduce_scatters(body_gm):
            del rs.meta["custom"]["module_fqn"]
        apply_scan_reduce_scatter_bucketing_pass(traced.gm, max_input_bytes=1 << 30)
        self.assertLen(_reduce_scatters(body_gm), 1)

if __name__ == "__main__":
    absltest.main()
