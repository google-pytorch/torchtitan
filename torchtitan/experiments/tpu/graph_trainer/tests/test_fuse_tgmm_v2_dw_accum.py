"""Unit tests for `fuse_tgmm_v2_dw_accum` FX pass."""

from __future__ import annotations

import operator
from types import SimpleNamespace

from absl.testing import absltest
import torch
import torch.fx as fx

from torchtitan.experiments.tpu.graph_trainer.config import (
    TpuGraphTrainerCompileConfig,
)
from torchtitan.experiments.tpu.graph_trainer.passes.fuse_tgmm_v2_dw_accum import (
    apply_fuse_tgmm_v2_dw_accum_pass,
)
from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu  # noqa: F401  # pylint: disable=unused-import


def _fake(shape, dtype=torch.bfloat16):
  return torch.empty(shape, dtype=dtype, device="meta")


def _build_two_mb_graph(
    *,
    scaled: bool = True,
    reverse_add: bool = False,
    extra_user_on_early: bool = False,
    duplicate_late_dw13_getitem: bool = False,
    extra_tuple_user_on_late: bool = False,
    alpha: int = 1,
    late_getitem_before_early: bool = False,
    set_meta_val: bool = True,
) -> fx.GraphModule:
  g = fx.Graph()
  dout0 = g.placeholder("dout0")
  x0 = g.placeholder("x0")
  dout1 = g.placeholder("dout1")
  x1 = g.placeholder("x1")
  w13 = g.placeholder("w13")
  w2 = g.placeholder("w2")
  gs0 = g.placeholder("gs0")
  gs1 = g.placeholder("gs1")
  s0 = g.placeholder("s0") if scaled else None
  s1 = g.placeholder("s1") if scaled else None

  op = (
      torch.ops.tt_experts.gmm_v2_swiglu_scaled_bwd.default
      if scaled
      else torch.ops.tt_experts.gmm_v2_swiglu_bwd.default
  )
  args0 = (
      (dout0, x0, w13, w2, gs0, s0, "")
      if scaled
      else (dout0, x0, w13, w2, gs0, "")
  )
  args1 = (
      (dout1, x1, w13, w2, gs1, s1, "")
      if scaled
      else (dout1, x1, w13, w2, gs1, "")
  )

  bwd0 = g.call_function(op, args=args0)
  if not late_getitem_before_early:
    dw13_0 = g.call_function(operator.getitem, args=(bwd0, 1))
    if set_meta_val:
      dw13_0.meta["val"] = _fake((4, 64, 128))
  dw2_0 = g.call_function(operator.getitem, args=(bwd0, 2))
  if set_meta_val:
    dw2_0.meta["val"] = _fake((4, 64, 64))

  bwd1 = g.call_function(op, args=args1)
  if late_getitem_before_early:
    dw13_0 = g.call_function(operator.getitem, args=(bwd0, 1))
    if set_meta_val:
      dw13_0.meta["val"] = _fake((4, 64, 128))
  dw13_1 = g.call_function(operator.getitem, args=(bwd1, 1))
  if set_meta_val:
    dw13_1.meta["val"] = _fake((4, 64, 128))
  dw2_1 = g.call_function(operator.getitem, args=(bwd1, 2))
  if set_meta_val:
    dw2_1.meta["val"] = _fake((4, 64, 64))

  add_args = (dw13_1, dw13_0) if reverse_add else (dw13_0, dw13_1)
  add_kwargs = {"alpha": alpha} if alpha != 1 else {}
  dw13_sum = g.call_function(
      torch.ops.aten.add.Tensor, args=add_args, kwargs=add_kwargs
  )
  dw2_sum = g.call_function(torch.ops.aten.add.Tensor, args=(dw2_0, dw2_1))
  outs = [dw13_sum, dw2_sum]
  if extra_user_on_early:
    outs.append(dw13_0)
  if duplicate_late_dw13_getitem:
    dw13_1_dup = g.call_function(operator.getitem, args=(bwd1, 1))
    if set_meta_val:
      dw13_1_dup.meta["val"] = _fake((4, 64, 128))
    outs.append(dw13_1_dup)
  if extra_tuple_user_on_late:
    outs.append(bwd1)
  g.output(tuple(outs))
  return fx.GraphModule(torch.nn.Module(), g)


class FuseTgmmV2DwAccumTest(absltest.TestCase):

  def _op_names(self, gm: fx.GraphModule) -> list[str]:
    return [
        n.target.name()
        for n in gm.graph.nodes
        if n.op == "call_function"
        and isinstance(n.target, torch._ops.OpOverload)
    ]

  def test_folds_scaled_and_unscaled_both_add_orders(self):
    for scaled in (True, False):
      for reverse_add in (False, True):
        gm = _build_two_mb_graph(scaled=scaled, reverse_add=reverse_add)
        base = (
            "tt_experts::gmm_v2_swiglu_scaled_bwd"
            if scaled
            else "tt_experts::gmm_v2_swiglu_bwd"
        )
        accum = f"{base}_accum"
        bwd_nodes = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function"
            and isinstance(n.target, torch._ops.OpOverload)
            and n.target.name() == base
        ]
        early_bwd, late_bwd = bwd_nodes
        early_get = next(
            u for u in early_bwd.users if u.target is operator.getitem and u.args[1] == 1
        )
        late_get = next(
            u for u in late_bwd.users if u.target is operator.getitem and u.args[1] == 1
        )

        apply_fuse_tgmm_v2_dw_accum_pass(gm)
        names = self._op_names(gm)
        self.assertEqual(names.count(base), 1)
        self.assertEqual(names.count(accum), 1)
        # Only the dw2 add remains; the dw13 add was folded into accum.
        self.assertEqual(names.count("aten::add.Tensor"), 1)
        accum_node = next(
            n
            for n in gm.graph.nodes
            if n.op == "call_function"
            and isinstance(n.target, torch._ops.OpOverload)
            and n.target.name() == accum
        )
        expected_args = 8 if scaled else 7
        self.assertLen(accum_node.args, expected_args)
        # Verify exact wiring: accum's tile_spec is preserved and partial_sum
        # is early_get, and the add's former consumer (graph output[0]) reads
        # getitem(accum_node, 1).
        self.assertEqual(accum_node.args[-2], "")
        self.assertIs(accum_node.args[-1], early_get)
        output_node = next(n for n in gm.graph.nodes if n.op == "output")
        self.assertIs(output_node.args[0][0], late_get)
        self.assertIs(late_get.args[0], accum_node)
        self.assertEqual(late_get.args[1], 1)

  def test_moves_out_of_order_early_getitem_before_late_bwd(self):
    gm = _build_two_mb_graph(scaled=True, late_getitem_before_early=True)
    apply_fuse_tgmm_v2_dw_accum_pass(gm)
    # graph.lint() already ran inside the pass; verify accum op is present.
    names = self._op_names(gm)
    self.assertEqual(
        names.count("tt_experts::gmm_v2_swiglu_scaled_bwd_accum"), 1
    )

  def test_chains_three_chunks(self):
    g = fx.Graph()
    w13 = g.placeholder("w13")
    w2 = g.placeholder("w2")
    op = torch.ops.tt_experts.gmm_v2_swiglu_bwd.default
    dw13s = []
    for i in range(3):
      dout = g.placeholder(f"dout{i}")
      x = g.placeholder(f"x{i}")
      gs = g.placeholder(f"gs{i}")
      bwd = g.call_function(op, args=(dout, x, w13, w2, gs, ""))
      dw13 = g.call_function(operator.getitem, args=(bwd, 1))
      dw13.meta["val"] = _fake((4, 64, 128))
      dw13s.append(dw13)
    s01 = g.call_function(torch.ops.aten.add.Tensor, args=(dw13s[0], dw13s[1]))
    s01.meta["val"] = _fake((4, 64, 128))
    s012 = g.call_function(torch.ops.aten.add.Tensor, args=(s01, dw13s[2]))
    g.output(s012)
    gm = fx.GraphModule(torch.nn.Module(), g)

    apply_fuse_tgmm_v2_dw_accum_pass(gm)
    names = self._op_names(gm)
    self.assertEqual(names.count("tt_experts::gmm_v2_swiglu_bwd"), 1)
    self.assertEqual(names.count("tt_experts::gmm_v2_swiglu_bwd_accum"), 2)
    self.assertEqual(names.count("aten::add.Tensor"), 0)
    accum_nodes = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function"
        and isinstance(n.target, torch._ops.OpOverload)
        and n.target.name() == "tt_experts::gmm_v2_swiglu_bwd_accum"
    ]
    self.assertIs(accum_nodes[0].args[-1], dw13s[0])
    self.assertIs(accum_nodes[1].args[-1], dw13s[1])
    self.assertIs(dw13s[1].args[0], accum_nodes[0])
    self.assertIs(dw13s[2].args[0], accum_nodes[1])
    output_node = next(n for n in gm.graph.nodes if n.op == "output")
    self.assertIs(output_node.args[0], dw13s[2])

  def test_folds_inside_scan_subgraph(self):
    sub = _build_two_mb_graph(scaled=True)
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

    apply_fuse_tgmm_v2_dw_accum_pass(root)
    names = self._op_names(root.scan_body_0)
    self.assertEqual(
        names.count("tt_experts::gmm_v2_swiglu_scaled_bwd_accum"), 1
    )
    self.assertEqual(names.count("aten::add.Tensor"), 1)

  def test_skips_when_early_has_extra_user_or_non_unit_alpha(self):
    for kw in (
        {"extra_user_on_early": True},
        {"alpha": 2},
        {"duplicate_late_dw13_getitem": True},
        {"extra_tuple_user_on_late": True},
        {"set_meta_val": False},
    ):
      gm = _build_two_mb_graph(scaled=True, **kw)
      apply_fuse_tgmm_v2_dw_accum_pass(gm)
      names = self._op_names(gm)
      self.assertEqual(
          names.count("tt_experts::gmm_v2_swiglu_scaled_bwd_accum"),
          0,
          msg=f"unexpected fold for {kw}",
      )
      self.assertEqual(names.count("aten::add.Tensor"), 2, msg=f"for {kw}")

  def test_tensor_meta_fallback_and_dtype_mismatch_guard(self):
    gm = _build_two_mb_graph(scaled=True, set_meta_val=False)
    dw13_gets = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function"
        and n.target is operator.getitem
        and n.args[1] == 1
    ]
    for n in dw13_gets:
      n.meta["tensor_meta"] = SimpleNamespace(
          shape=torch.Size((4, 64, 128)), dtype=torch.bfloat16
      )
    apply_fuse_tgmm_v2_dw_accum_pass(gm)
    self.assertEqual(
        self._op_names(gm).count("tt_experts::gmm_v2_swiglu_scaled_bwd_accum"),
        1,
    )

    # Mismatched dtype (bf16 vs fp32) must not fold.
    gm_mismatch = _build_two_mb_graph(scaled=True, set_meta_val=False)
    dw13_gets = [
        n
        for n in gm_mismatch.graph.nodes
        if n.op == "call_function"
        and n.target is operator.getitem
        and n.args[1] == 1
    ]
    dw13_gets[0].meta["tensor_meta"] = SimpleNamespace(
        shape=torch.Size((4, 64, 128)), dtype=torch.bfloat16
    )
    dw13_gets[1].meta["tensor_meta"] = SimpleNamespace(
        shape=torch.Size((4, 64, 128)), dtype=torch.float32
    )
    apply_fuse_tgmm_v2_dw_accum_pass(gm_mismatch)
    self.assertEqual(
        self._op_names(gm_mismatch).count(
            "tt_experts::gmm_v2_swiglu_scaled_bwd_accum"
        ),
        0,
    )
    self.assertEqual(self._op_names(gm_mismatch).count("aten::add.Tensor"), 2)

  def test_config_default_is_off(self):
    self.assertFalse(TpuGraphTrainerCompileConfig().fuse_tgmm_v2_dw_accum)

  def test_accepts_example_inputs_arg(self):
    gm = _build_two_mb_graph(scaled=True)
    apply_fuse_tgmm_v2_dw_accum_pass(gm, ())
    self.assertEqual(
        self._op_names(gm).count("tt_experts::gmm_v2_swiglu_scaled_bwd_accum"),
        1,
    )


if __name__ == "__main__":
  absltest.main()
