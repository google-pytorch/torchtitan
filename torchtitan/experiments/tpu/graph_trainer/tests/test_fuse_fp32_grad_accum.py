# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU unit tests for `fuse_fp32_grad_accum` and `fuse_tgmm_fp32_grad_accum`."""

import operator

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


def _build_combine_bwd_graph(
    *,
    with_view: bool = True,
    extra_dw13_user: bool = False,
    dup_active_getitem: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    use_prim_convert: bool = False,
):
  """Builds a minimal FX graph matching paired 2-MB `gmm_v2_swiglu_combine_bwd`."""
  # Ensure custom ops are registered.
  from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu as _  # noqa: F401

  bwd_op = torch.ops.tt_experts.gmm_v2_swiglu_combine_bwd.default
  g = fx.Graph()

  def _ph(name, shape, dt):
    n = g.placeholder(name)
    n.meta["val"] = torch.empty(shape, dtype=dt, device="meta")
    return n

  # Common dummy args for combine_bwd (8 positional args).
  x = _ph("x", (16, 8), dtype)
  w13 = _ph("w13", (4, 8, 16), dtype)
  w2 = _ph("w2", (4, 8, 8), dtype)
  gs = _ph("gs", (4,), torch.int32)
  rs = _ph("rs", (16,), torch.float32)
  tidx = _ph("tidx", (16,), torch.int32)
  sc = _ph("sc", (2,), torch.int32)
  dy0 = _ph("dy0", (16, 1, 8), dtype)
  dy1 = _ph("dy1", (16, 1, 8), dtype)

  bwd_vals = (
      torch.empty((16, 8), dtype=dtype, device="meta"),
      torch.empty((4, 8, 16), dtype=dtype, device="meta"),
      torch.empty((4, 8, 8), dtype=dtype, device="meta"),
      torch.empty((16,), dtype=torch.float32, device="meta"),
  )

  bwd0 = _make_node(
      g, bwd_op, (dy0, x, w13, w2, gs, rs, tidx, sc), bwd_vals,
      custom={"stage": "mb0"},
  )
  dx0 = _make_node(g, operator.getitem, (bwd0, 0), bwd_vals[0])
  dw13_0 = _make_node(g, operator.getitem, (bwd0, 1), bwd_vals[1])
  dw2_0 = _make_node(g, operator.getitem, (bwd0, 2), bwd_vals[2])
  drs0 = _make_node(g, operator.getitem, (bwd0, 3), bwd_vals[3])

  bwd1 = _make_node(
      g, bwd_op, (dy1, x, w13, w2, gs, rs, tidx, sc), bwd_vals,
      custom={"stage": "mb1"},
  )
  dx1 = _make_node(g, operator.getitem, (bwd1, 0), bwd_vals[0])
  dw13_1 = _make_node(g, operator.getitem, (bwd1, 1), bwd_vals[1])
  dw2_1 = _make_node(g, operator.getitem, (bwd1, 2), bwd_vals[2])
  drs1 = _make_node(g, operator.getitem, (bwd1, 3), bwd_vals[3])

  add13 = _make_node(
      g, torch.ops.aten.add.Tensor, (dw13_0, dw13_1), bwd_vals[1]
  )
  add2 = _make_node(
      g, torch.ops.aten.add.Tensor, (dw2_0, dw2_1), bwd_vals[2]
  )

  cur13, cur2 = add13, add2
  if with_view:
    cur13 = _make_node(
        g,
        torch.ops.aten.reshape.default,
        (cur13, [32, 16]),
        torch.empty((32, 16), dtype=dtype, device="meta"),
    )
    cur2 = _make_node(
        g,
        torch.ops.aten.view.default,
        (cur2, [32, 8]),
        torch.empty((32, 8), dtype=dtype, device="meta"),
    )

  if use_prim_convert:
    f13 = _make_node(
        g,
        torch.ops.prims.convert_element_type.default,
        (cur13, torch.float32),
        cur13.meta["val"].to(torch.float32),
    )
    f2 = _make_node(
        g,
        torch.ops.prims.convert_element_type.default,
        (cur2, torch.float32),
        cur2.meta["val"].to(torch.float32),
    )
  else:
    f13 = _make_node(
        g,
        torch.ops.aten._to_copy.default,
        (cur13,),
        cur13.meta["val"].to(torch.float32),
        kwargs={"dtype": torch.float32},
    )
    f2 = _make_node(
        g,
        torch.ops.aten._to_copy.default,
        (cur2,),
        cur2.meta["val"].to(torch.float32),
        kwargs={"dtype": torch.float32},
    )

  outs = [dx0, dx1, drs0, drs1, f13, f2]
  if extra_dw13_user:
    outs.append(dw13_0)
  if dup_active_getitem:
    dup = _make_node(g, operator.getitem, (bwd1, 1), bwd_vals[1])
    outs.append(dup)
  g.output(tuple(outs))
  g.lint()
  return g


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

  def test_fuse_tgmm_fp32_grad_accum_rewrites_pair_with_view_copy(self):
    """Covers ``fuse_tgmm_fp32_grad_accum`` through functionalized ``aten.view_copy``."""
    g = _build_combine_bwd_graph(with_view=False, use_prim_convert=False)
    # Insert aten.view_copy between add13/add2 and _to_copy (matching scan flatten_for).
    for add_nd, flat_shape in (
        (
            next(
                nd for nd in g.nodes
                if nd.target is torch.ops.aten.add.Tensor
                and tuple(nd.meta["val"].shape) == (4, 8, 16)
            ),
            [32, 16],
        ),
        (
            next(
                nd for nd in g.nodes
                if nd.target is torch.ops.aten.add.Tensor
                and tuple(nd.meta["val"].shape) == (4, 8, 8)
            ),
            [32, 8],
        ),
    ):
      cast_nd = next(iter(add_nd.users))
      with g.inserting_after(add_nd):
        vc = _make_node(
            g,
            torch.ops.aten.view_copy.default,
            (add_nd, flat_shape),
            torch.empty(flat_shape, dtype=torch.bfloat16, device="meta"),
        )
      cast_nd.replace_input_with(add_nd, vc)
      cast_nd.meta["val"] = torch.empty(
          flat_shape, dtype=torch.float32, device="meta"
      )
    g.lint()

    n = pass_mod.fuse_tgmm_fp32_grad_accum(g)
    g.lint()
    self.assertEqual(n, 1)
    self.assertEmpty(
        [nd for nd in g.nodes if nd.target is torch.ops.aten.add.Tensor]
    )
    self.assertEmpty(
        [nd for nd in g.nodes if nd.target is torch.ops.aten._to_copy.default]
    )
    vc_nodes = [
        nd for nd in g.nodes if nd.target is torch.ops.aten.view_copy.default
    ]
    self.assertLen(vc_nodes, 2)
    for vc in vc_nodes:
      self.assertEqual(vc.meta["val"].dtype, torch.float32)

  def test_fuse_tgmm_fp32_grad_accum_rewrites_pair_with_views(self):
    g = _build_combine_bwd_graph(with_view=True, use_prim_convert=False)
    n = pass_mod.fuse_tgmm_fp32_grad_accum(g)
    g.lint()
    self.assertEqual(n, 1)

    bwd_nodes = [
        nd for nd in g.nodes
        if nd.op == "call_function"
        and isinstance(nd.target, torch._ops.OpOverload)
        and "gmm_v2_swiglu_combine_bwd" in nd.target.name()
    ]
    names = [nd.target.name().split(".")[0] for nd in bwd_nodes]
    self.assertEqual(
        names,
        [
            "tt_experts::gmm_v2_swiglu_combine_bwd",
            "tt_experts::gmm_v2_swiglu_combine_bwd_accum",
        ],
    )
    accum_node = bwd_nodes[1]
    self.assertLen(accum_node.args, 10)
    self.assertEqual(accum_node.meta["val"][1].dtype, torch.float32)
    self.assertEqual(accum_node.meta["val"][2].dtype, torch.float32)
    self.assertEqual(accum_node.meta["custom"], {"stage": "mb1"})
    # Original BF16 add and f32 casts must be eliminated.
    self.assertEmpty(
        [nd for nd in g.nodes if nd.target is torch.ops.aten.add.Tensor]
    )
    self.assertEmpty(
        [nd for nd in g.nodes if nd.target is torch.ops.aten._to_copy.default]
    )

  def test_fuse_tgmm_supports_prims_convert_without_views(self):
    g = _build_combine_bwd_graph(with_view=False, use_prim_convert=True)
    n = pass_mod.fuse_tgmm_fp32_grad_accum(g)
    g.lint()
    self.assertEqual(n, 1)
    self.assertEmpty(
        [
            nd for nd in g.nodes
            if nd.target is torch.ops.prims.convert_element_type.default
        ]
    )

  def test_fuse_tgmm_skips_when_dw_has_multiple_users(self):
    g = _build_combine_bwd_graph(extra_dw13_user=True)
    n = pass_mod.fuse_tgmm_fp32_grad_accum(g)
    g.lint()
    self.assertEqual(n, 0)

  def test_fuse_tgmm_skips_when_duplicate_active_getitem_exists(self):
    g = _build_combine_bwd_graph(dup_active_getitem=True)
    n = pass_mod.fuse_tgmm_fp32_grad_accum(g)
    g.lint()
    self.assertEqual(n, 0)

  def test_fuse_tgmm_skips_non_bf16(self):
    g = _build_combine_bwd_graph(dtype=torch.float32)
    n = pass_mod.fuse_tgmm_fp32_grad_accum(g)
    g.lint()
    self.assertEqual(n, 0)

  def test_fuse_tgmm_rewrites_combine_dxc_bwd_pair(self):
    from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu as _  # noqa: F401

    dxc_op = torch.ops.tt_experts.gmm_v2_swiglu_combine_dxc_bwd.default
    g = fx.Graph()

    def _ph(name, shape, dt):
      nd = g.placeholder(name)
      nd.meta["val"] = torch.empty(shape, dtype=dt, device="meta")
      return nd

    dy0 = _ph("dy0", (16, 1, 8), torch.bfloat16)
    dy1 = _ph("dy1", (16, 1, 8), torch.bfloat16)
    xt = _ph("xt", (16, 1, 8), torch.bfloat16)
    w13 = _ph("w13", (4, 8, 16), torch.bfloat16)
    w2 = _ph("w2", (4, 8, 8), torch.bfloat16)
    gs = _ph("gs", (4,), torch.int32)
    rs = _ph("rs", (16,), torch.float32)
    tidx = _ph("tidx", (16,), torch.int32)
    sc = _ph("sc", (2,), torch.int32)
    sr = _ph("sr", (16,), torch.int32)
    tok = _ph("tok", (16,), torch.int32)
    blk = _ph("blk", (4,), torch.int32)

    bwd_vals = (
        torch.empty((16, 1, 8), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 8, 16), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 8, 8), dtype=torch.bfloat16, device="meta"),
        torch.empty((16,), dtype=torch.float32, device="meta"),
    )
    tail = (xt, w13, w2, gs, rs, tidx, sc, sr, tok, blk, 16, 16, 16, 2, 16)
    bwd0 = _make_node(g, dxc_op, (dy0, *tail), bwd_vals)
    dx0 = _make_node(g, operator.getitem, (bwd0, 0), bwd_vals[0])
    dw13_0 = _make_node(g, operator.getitem, (bwd0, 1), bwd_vals[1])
    dw2_0 = _make_node(g, operator.getitem, (bwd0, 2), bwd_vals[2])
    drs0 = _make_node(g, operator.getitem, (bwd0, 3), bwd_vals[3])

    bwd1 = _make_node(g, dxc_op, (dy1, *tail), bwd_vals)
    dx1 = _make_node(g, operator.getitem, (bwd1, 0), bwd_vals[0])
    dw13_1 = _make_node(g, operator.getitem, (bwd1, 1), bwd_vals[1])
    dw2_1 = _make_node(g, operator.getitem, (bwd1, 2), bwd_vals[2])
    drs1 = _make_node(g, operator.getitem, (bwd1, 3), bwd_vals[3])

    a13 = _make_node(g, torch.ops.aten.add.Tensor, (dw13_0, dw13_1), bwd_vals[1])
    a2 = _make_node(g, torch.ops.aten.add.Tensor, (dw2_0, dw2_1), bwd_vals[2])
    f13 = _make_node(
        g, torch.ops.aten._to_copy.default, (a13,),
        bwd_vals[1].to(torch.float32), kwargs={"dtype": torch.float32},
    )
    f2 = _make_node(
        g, torch.ops.aten._to_copy.default, (a2,),
        bwd_vals[2].to(torch.float32), kwargs={"dtype": torch.float32},
    )
    g.output((dx0, dx1, drs0, drs1, f13, f2))

    n = pass_mod.fuse_tgmm_fp32_grad_accum(g)
    g.lint()
    self.assertEqual(n, 1)
    names = [
        nd.target.name().split(".")[0]
        for nd in g.nodes
        if nd.op == "call_function"
        and isinstance(nd.target, torch._ops.OpOverload)
        and "combine_dxc_bwd" in nd.target.name()
    ]
    self.assertEqual(
        names,
        [
            "tt_experts::gmm_v2_swiglu_combine_dxc_bwd",
            "tt_experts::gmm_v2_swiglu_combine_dxc_bwd_accum",
        ],
    )


if __name__ == "__main__":
  absltest.main()
