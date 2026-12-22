# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU unit tests for `fuse_fp32_grad_accum`."""

from absl.testing import absltest
import torch
from torch import fx

from torchtitan.experiments.tpu.graph_trainer.passes import fuse_fp32_grad_accum as pass_mod


def _make_node(graph: fx.Graph, target, args, val, kwargs=None, custom=None):
  node = graph.call_function(target, args, kwargs or {})
  node.meta["val"] = val
  if custom is not None:
    node.meta["custom"] = custom
  return node


class FuseFp32GradAccumTest(absltest.TestCase):

  def test_fuse_bf16_add_view_cast_to_f32_add(self):
    g = fx.Graph()
    a = g.placeholder("a")
    b = g.placeholder("b")
    a.meta["val"] = torch.empty((4, 8, 16), dtype=torch.bfloat16, device="meta")
    b.meta["val"] = torch.empty((4, 8, 16), dtype=torch.bfloat16, device="meta")
    s = _make_node(g, torch.ops.aten.add.Tensor, (a, b), a.meta["val"])
    v = _make_node(
        g,
        torch.ops.aten.reshape.default,
        (s, [32, 16]),
        torch.empty((32, 16), dtype=torch.bfloat16, device="meta"),
    )
    c = _make_node(
        g,
        torch.ops.aten._to_copy.default,
        (v,),
        torch.empty((32, 16), dtype=torch.float32, device="meta"),
        kwargs={"dtype": torch.float32},
    )
    g.output(c)

    n = pass_mod.fuse_fp32_grad_accum(g, min_numel=1)
    g.lint()
    self.assertEqual(n, 1)
    adds = [nd for nd in g.nodes if nd.target is torch.ops.aten.add.Tensor]
    self.assertLen(adds, 1)
    self.assertEqual(adds[0].meta["val"].dtype, torch.float32)
    self.assertEqual(tuple(adds[0].meta["val"].shape), (32, 16))

  def test_fuse_bf16_add_view_copy_cast_to_f32_add(self):
    """Covers functionalized ``aten.view_copy`` emitted inside scan bodies for flattened stacks."""
    g = fx.Graph()
    a = g.placeholder("a")
    b = g.placeholder("b")
    a.meta["val"] = torch.empty((4, 8, 16), dtype=torch.bfloat16, device="meta")
    b.meta["val"] = torch.empty((4, 8, 16), dtype=torch.bfloat16, device="meta")
    s = _make_node(g, torch.ops.aten.add.Tensor, (a, b), a.meta["val"])
    v = _make_node(
        g,
        torch.ops.aten.view_copy.default,
        (s, [32, 16]),
        torch.empty((32, 16), dtype=torch.bfloat16, device="meta"),
    )
    c = _make_node(
        g,
        torch.ops.aten._to_copy.default,
        (v,),
        torch.empty((32, 16), dtype=torch.float32, device="meta"),
        kwargs={"dtype": torch.float32},
    )
    g.output(c)

    n = pass_mod.fuse_fp32_grad_accum(g, min_numel=1)
    g.lint()
    self.assertEqual(n, 1)
    adds = [nd for nd in g.nodes if nd.target is torch.ops.aten.add.Tensor]
    self.assertLen(adds, 1)
    self.assertEqual(adds[0].meta["val"].dtype, torch.float32)
    self.assertEqual(tuple(adds[0].meta["val"].shape), (32, 16))
    view_copies = [
        nd for nd in g.nodes if nd.target is torch.ops.aten.view_copy.default
    ]
    self.assertLen(view_copies, 2)

  def test_fuse_bf16_add_all_commutable_copy_and_view_ops(self):
    """Covers parametrized view/copy ops in ``_COMMUTABLE_VIEW_OPS``."""
    cases = (
        ("permute_copy", torch.ops.aten.permute_copy.default, ([2, 0, 1],), {}, (16, 4, 8)),
        ("transpose_copy", torch.ops.aten.transpose_copy.int, (0, 2), {}, (16, 8, 4)),
        ("squeeze_copy_dims", torch.ops.aten.squeeze_copy.dims, ([0],), {}, (4, 8, 16), (1, 4, 8, 16)),
        ("unsqueeze_copy", torch.ops.aten.unsqueeze_copy.default, (0,), {}, (1, 4, 8, 16)),
        ("alias_copy", torch.ops.aten.alias_copy.default, (), {}, (4, 8, 16)),
        ("detach_copy", torch.ops.aten.detach_copy.default, (), {}, (4, 8, 16)),
        ("unsafe_view", torch.ops.aten._unsafe_view.default, ([32, 16],), {}, (32, 16)),
        ("clone_kwarg", torch.ops.aten.clone.default, (), {"memory_format": torch.contiguous_format}, (4, 8, 16)),
    )
    for case in cases:
      name, op, extra_args, kwargs, out_shape = case[:5]
      in_shape = case[5] if len(case) == 6 else (4, 8, 16)
      with self.subTest(op=name):
        g = fx.Graph()
        a = g.placeholder("a")
        b = g.placeholder("b")
        a.meta["val"] = torch.empty(in_shape, dtype=torch.bfloat16, device="meta")
        b.meta["val"] = torch.empty(in_shape, dtype=torch.bfloat16, device="meta")
        s = _make_node(g, torch.ops.aten.add.Tensor, (a, b), a.meta["val"])
        v = _make_node(
            g,
            op,
            (s, *extra_args),
            torch.empty(out_shape, dtype=torch.bfloat16, device="meta"),
            kwargs=kwargs,
        )
        c = _make_node(
            g,
            torch.ops.aten._to_copy.default,
            (v,),
            torch.empty(out_shape, dtype=torch.float32, device="meta"),
            kwargs={"dtype": torch.float32},
        )
        g.output(c)

        n = pass_mod.fuse_fp32_grad_accum(g, min_numel=1)
        g.lint()
        self.assertEqual(n, 1)
        adds = [nd for nd in g.nodes if nd.target is torch.ops.aten.add.Tensor]
        self.assertLen(adds, 1)
        self.assertEqual(adds[0].meta["val"].dtype, torch.float32)
        self.assertEqual(tuple(adds[0].meta["val"].shape), out_shape)


if __name__ == "__main__":
  absltest.main()
