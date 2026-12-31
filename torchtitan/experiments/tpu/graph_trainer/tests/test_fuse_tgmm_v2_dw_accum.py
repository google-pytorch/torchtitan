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
        # Verify exact wiring: accum's partial_sum is early_get, and the add's
        # former consumer (graph output[0]) reads getitem(accum_node, 1).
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

  def _chunked_bwd_args(self, g: fx.Graph, tag: str, *, fused_bwd: bool = True):
    grad_y = g.placeholder(f"grad_y_{tag}")
    grad_y.meta["val"] = _fake((64, 4, 128))
    x_all = g.placeholder(f"x_all_{tag}")
    x_all.meta["val"] = _fake((64, 4, 128))
    scores = g.placeholder(f"scores_{tag}")
    scores.meta["val"] = _fake((256,), dtype=torch.float32)
    w13 = g.placeholder(f"w13_{tag}")
    w13.meta["val"] = _fake((16, 512, 256))
    w2 = g.placeholder(f"w2_{tag}")
    w2.meta["val"] = _fake((16, 128, 512))
    gs = g.placeholder(f"gs_{tag}")
    gs.meta["val"] = _fake((16,), dtype=torch.int32)
    tok = g.placeholder(f"tok_{tag}")
    slot_cap = g.placeholder(f"slot_cap_{tag}")
    sc2 = g.placeholder(f"sc2_{tag}")
    src_rows = g.placeholder(f"src_rows_{tag}")
    tokens = g.placeholder(f"tokens_{tag}")
    blocks = g.placeholder(f"blocks_{tag}")
    ws_cap = g.placeholder(f"ws_cap_{tag}")
    slot_m = g.placeholder(f"slot_m_{tag}")
    ugs = g.placeholder(f"ugs_{tag}")
    ov_sc2 = g.placeholder(f"ov_sc2_{tag}")
    ss_m = g.placeholder(f"ss_m_{tag}")
    return (
        grad_y,
        x_all,
        scores,
        w13,
        w2,
        gs,
        tok,
        slot_cap,
        sc2,
        src_rows,
        tokens,
        blocks,
        ws_cap,
        slot_m,
        ugs,
        ov_sc2,
        ss_m,
        256,
        128,
        64,
        4,
        64,
        64,
        False,
        True,
        True,
        False,
        fused_bwd,
        True,
        "",
    )

  def _build_chunked_2mb_fp32_graph(
      self,
      *,
      reverse_add: bool = False,
      with_view: bool = True,
      with_splash_bwd: bool = True,
      non_gradient_consumer: bool = False,
      extra_user_on_dw2: bool = False,
      fused_bwd: bool = True,
  ) -> fx.GraphModule:
    g = fx.Graph()
    op = torch.ops.tt_experts.gmm_v2_swiglu_chunked_combine_bwd.default
    dxs, dss, dw13s, dw2s = [], [], [], []
    for i in range(2):
      bwd = g.call_function(
          op, args=self._chunked_bwd_args(g, f"mb{i}", fused_bwd=fused_bwd)
      )
      dx = g.call_function(operator.getitem, args=(bwd, 0))
      dx.meta["val"] = _fake((64, 4, 128))
      ds = g.call_function(operator.getitem, args=(bwd, 1))
      ds.meta["val"] = _fake((256,), dtype=torch.float32)
      dw13 = g.call_function(operator.getitem, args=(bwd, 2))
      dw13.meta["val"] = _fake((16, 512, 256))
      dw2 = g.call_function(operator.getitem, args=(bwd, 3))
      dw2.meta["val"] = _fake((16, 128, 512))
      bwd.meta["val"] = (
          dx.meta["val"],
          ds.meta["val"],
          dw13.meta["val"],
          dw2.meta["val"],
      )
      dxs.append(dx)
      dss.append(ds)
      dw13s.append(dw13)
      dw2s.append(dw2)

    extra_outs = []
    if with_splash_bwd:
      def pallas_mla_splash_attn_bwd(x):
        return x

      sp = g.call_function(pallas_mla_splash_attn_bwd, args=(dxs[1],))
      sp.meta["val"] = _fake((64, 4, 128))
      extra_outs.append(sp)

    args13 = (dw13s[1], dw13s[0]) if reverse_add else (dw13s[0], dw13s[1])
    args2 = (dw2s[1], dw2s[0]) if reverse_add else (dw2s[0], dw2s[1])
    dw13_sum = g.call_function(torch.ops.aten.add.Tensor, args=args13)
    dw13_sum.meta["val"] = _fake((16, 512, 256))
    dw2_sum = g.call_function(torch.ops.aten.add.Tensor, args=args2)
    dw2_sum.meta["val"] = _fake((16, 128, 512))

    if with_view:
      dw13_v = g.call_function(
          torch.ops.aten.view_copy.default, args=(dw13_sum, [16 * 512, 256])
      )
      dw13_v.meta["val"] = _fake((16 * 512, 256))
      dw2_v = g.call_function(
          torch.ops.aten.view_copy.default, args=(dw2_sum, [16 * 128, 512])
      )
      dw2_v.meta["val"] = _fake((16 * 128, 512))
      dw13_out_shape = (16 * 512, 256)
      dw2_out_shape = (16 * 128, 512)
    else:
      dw13_v, dw2_v = dw13_sum, dw2_sum
      dw13_out_shape, dw2_out_shape = (16, 512, 256), (16, 128, 512)

    dw13_f32 = g.call_function(
        torch.ops.aten._to_copy.default,
        args=(dw13_v,),
        kwargs={"dtype": torch.float32},
    )
    dw13_f32.meta["val"] = _fake(dw13_out_shape, dtype=torch.float32)
    dw2_f32 = g.call_function(
        torch.ops.aten._to_copy.default,
        args=(dw2_v,),
        kwargs={"dtype": torch.float32},
    )
    dw2_f32.meta["val"] = _fake(dw2_out_shape, dtype=torch.float32)

    outs = [*dxs, *dss, *extra_outs, dw13_f32, dw2_f32]
    if non_gradient_consumer:
      scaled = g.call_function(torch.ops.aten.mul.Tensor, args=(dw13_f32, 2.0))
      scaled.meta["val"] = _fake(dw13_out_shape, dtype=torch.float32)
      outs.append(scaled)
    if extra_user_on_dw2:
      outs.append(dw2s[0])
    g.output(tuple(outs))
    return fx.GraphModule(torch.nn.Module(), g)

  def test_folds_chunked_2mb_fp32_dw13_and_dw2_into_single_launch_tgmm_2mb(self):
    for reverse_add in (False, True):
      for with_view in (True, False):
        for with_splash_bwd in (True, False):
          gm = self._build_chunked_2mb_fp32_graph(
              reverse_add=reverse_add,
              with_view=with_view,
              with_splash_bwd=with_splash_bwd,
          )
          apply_fuse_tgmm_v2_dw_accum_pass(gm)
          gm.graph.lint()
          names = self._op_names(gm)
          self.assertEqual(
              names.count("tt_experts::gmm_v2_swiglu_chunked_combine_bwd"), 0
          )
          self.assertEqual(
              names.count(
                  "tt_experts::gmm_v2_swiglu_chunked_combine_dgrad_only_bwd"
              ),
              1,
          )
          self.assertEqual(
              names.count(
                  "tt_experts::gmm_v2_swiglu_chunked_combine_dgrad_only_bwd_ovf_accum"
              ),
              1,
          )
          self.assertEqual(
              names.count("tt_experts::bf16_tgmm_2mb_f32_fenced"), 2
          )
          self.assertEqual(names.count("aten::add.Tensor"), 0)
          self.assertEqual(names.count("aten::_to_copy.default"), 0)
          tgmms = [
              n
              for n in gm.graph.nodes
              if n.op == "call_function"
              and isinstance(n.target, torch._ops.OpOverload)
              and n.target.name() == "tt_experts::bf16_tgmm_2mb_f32_fenced"
          ]
          self.assertLen(tgmms[0].args, 9)
          self.assertLen(tgmms[1].args, 9)
          self.assertIs(tgmms[0].args[7], tgmms[1].args[7])
          if with_splash_bwd:
            self.assertEqual(
                tgmms[0].args[8].target.__name__, "pallas_mla_splash_attn_bwd"
            )
            self.assertIs(tgmms[0].args[8], tgmms[1].args[8])

  def test_chunked_2mb_overflow_and_zero_overflow_fp32_dw_parity(self):
    """Executes rewritten 2-MB FX graph on CPU across zero-overflow & multi-window overflow."""
    from unittest import mock
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    import jax.numpy as jnp
    import numpy as np
    from torchtitan.experiments.tpu.kernels import bf16_bwd_gather
    from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu
    from torchtitan.experiments.tpu.kernels import ragged_gather_tc

    class _FakeTpuInfo:
      vmem_capacity_bytes = 64 * 1024 * 1024
      generation = 7
      num_lanes = 128
      num_sublanes = 8
      mxu_column_size = 256

      def get_sublane_tiling(self, dtype):
        del dtype
        return 16

    def _cpu_gmm_v2(
        lhs,
        rhs,
        group_sizes,
        *,
        tile_info=None,
        preferred_element_type=jnp.bfloat16,
        fuse_act=None,
        transpose_rhs=False,
    ):
      del tile_info
      out_n = rhs.shape[1] if transpose_rhs else rhs.shape[2]
      if fuse_act == "silu":
        out_n //= 2
      ends = jnp.cumsum(group_sizes.astype(jnp.int32))
      starts = ends - group_sizes.astype(jnp.int32)
      rows = jnp.arange(lhs.shape[0], dtype=jnp.int32)
      lhs_f32 = lhs.astype(jnp.float32)
      out_f32 = jnp.zeros((lhs.shape[0], out_n), dtype=jnp.float32)
      for e_id in range(rhs.shape[0]):
        mask = ((starts[e_id] <= rows) & (rows < ends[e_id]))[:, None]
        w_e = (rhs[e_id].T if transpose_rhs else rhs[e_id]).astype(jnp.float32)
        mm = lhs_f32 @ w_e
        if fuse_act == "silu":
          mm = jax.nn.silu(mm[:, :out_n]) * mm[:, out_n:]
        out_f32 = jnp.where(mask, mm, out_f32)
      return out_f32.astype(preferred_element_type)

    def _cpu_tgmm_v2(
        lhs,
        rhs,
        group_sizes,
        *,
        num_actual_groups,
        tile_info=None,
        preferred_element_type=jnp.float32,
        partial_sum=None,
    ):
      del tile_info
      acc = (
          jnp.zeros(
              (num_actual_groups, lhs.shape[1], rhs.shape[1]),
              dtype=jnp.float32,
          )
          if partial_sum is None
          else partial_sum.astype(jnp.float32)
      )
      ends = jnp.cumsum(group_sizes.astype(jnp.int32))
      starts = ends - group_sizes.astype(jnp.int32)
      rows = jnp.arange(lhs.shape[0], dtype=jnp.int32)
      lhs_f32 = lhs.astype(jnp.float32)
      rhs_f32 = rhs.astype(jnp.float32)
      for e_id in range(num_actual_groups):
        mask = ((starts[e_id] <= rows) & (rows < ends[e_id]))[:, None]
        dw_e = jnp.where(mask, lhs_f32, 0.0).T @ jnp.where(mask, rhs_f32, 0.0)
        acc = acc.at[e_id].add(dw_e)
      return acc.astype(preferred_element_type)

    def _cpu_load_3d_chunk_as_2d(ref, m0: int, tm: int, tile_d0: int):
      return ref[pl.ds(m0, tm), :, :].reshape(tm, tile_d0 * 128)

    def _cpu_roe_gather_2d(
        x_all_gd,
        token_ids_sorted_cap,
        start,
        count,
        *,
        cap: int,
        gather_block_size: int,
        zero_pad_tail: bool,
    ):
      del gather_block_size
      x2d = x_all_gd.reshape(x_all_gd.shape[0], -1)
      idx = jax.lax.dynamic_slice_in_dim(
          token_ids_sorted_cap, jnp.asarray(start, jnp.int32), cap, axis=0
      )
      idx_safe = jnp.clip(idx, 0, x2d.shape[0] - 1)
      out = x2d[idx_safe]
      if zero_pad_tail:
        valid = jnp.arange(cap, dtype=jnp.int32) < jnp.asarray(count, jnp.int32)
        out = jnp.where(valid[:, None], out, jnp.zeros_like(out))
      return out

    def _cpu_ragged_gather_reduce_tc(
        x, metadata, *, num_out_tokens: int, top_k: int, weights=None
    ):
      del top_k, weights
      # In this test harness `metadata.src_rows` holds valid mask (1/0) and
      # `metadata.tokens` holds destination token ids for chunk 0 (`[cap]`).
      x3d_f32 = x.astype(jnp.float32)
      valid = metadata.src_rows > 0
      dst = jnp.where(valid, metadata.tokens, num_out_tokens)
      acc = (
          jnp.zeros(
              (num_out_tokens + 1, x.shape[1], x.shape[2]), dtype=jnp.float32
          )
          .at[dst]
          .add(
              jnp.where(valid[:, None, None], x3d_f32, 0.0),
              mode="drop",
          )[:num_out_tokens]
      )
      return acc.astype(x.dtype)

    orig_pallas_call = pl.pallas_call

    def _interp_call(*args, **kwargs):
      kwargs["interpret"] = pltpu.InterpretParams()
      return orig_pallas_call(*args, **kwargs)

    def _t2j(t: torch.Tensor) -> jax.Array:
      if t.dtype == torch.bfloat16:
        return jnp.asarray(t.float().numpy(), dtype=jnp.bfloat16)
      return jnp.asarray(t.numpy())

    def _j2t(a: jax.Array) -> torch.Tensor:
      arr = np.asarray(a)
      if a.dtype == jnp.bfloat16:
        return torch.from_numpy(np.asarray(a.astype(jnp.float32))).to(
            torch.bfloat16
        )
      return torch.from_numpy(arr.copy())

    op_map = {
        "tt_experts::gmm_v2_swiglu_chunked_combine_dgrad_only_bwd": (
            gmm_v2_swiglu._chunked_combine_dgrad_and_ovf_dw_impl
        ),
        "tt_experts::gmm_v2_swiglu_chunked_combine_dgrad_only_bwd_ovf_accum": (
            lambda *a: gmm_v2_swiglu._chunked_combine_dgrad_and_ovf_dw_impl(
                *a[:30],
                dw13_ovf_init=a[30],
                dw2_ovf_init=a[31],
                has_ovf_init=a[32],
            )
        ),
        "tt_experts::bf16_tgmm_2mb_f32_fenced": (
            gmm_v2_swiglu._bf16_tgmm_2mb_f32_fenced_impl
        ),
    }

    def _eval_fx(gm_exec: fx.GraphModule, ph_vals: dict):
      env: dict = {}
      for node in gm_exec.graph.nodes:
        if node.op == "placeholder":
          env[node] = ph_vals[node.name]
        elif node.op == "call_function":
          args = [env[a] if isinstance(a, fx.Node) else a for a in node.args]
          kwargs = {
              k: (env[v] if isinstance(v, fx.Node) else v)
              for k, v in node.kwargs.items()
          }
          oname = (
              node.target.name()
              if isinstance(node.target, torch._ops.OpOverload)
              else None
          )
          if oname in op_map:
            j_args = [
                _t2j(x) if isinstance(x, torch.Tensor) else x for x in args
            ]
            j_out = op_map[oname](*j_args, **kwargs)
            if isinstance(j_out, tuple):
              env[node] = tuple(_j2t(o) for o in j_out)
            else:
              env[node] = _j2t(j_out)
          else:
            env[node] = node.target(*args, **kwargs)
        elif node.op == "output":
          return tuple(env[o] for o in node.args[0])
      raise AssertionError("Missing output node")

    num_experts = 4
    num_tokens = 32
    top_k = 4
    m_slots = num_tokens * top_k  # 128 total slots
    d_model = 256
    f_dim = 128
    cap = 64
    tail_cap = 32  # count_total > 96 exercises >= 2 overflow windows!

    def _build_mb_inputs(seed: int, target_counts: list[int]):
      rng = np.random.default_rng(seed)
      count_total = sum(target_counts)
      assert count_total <= m_slots
      # Assign exact per-expert route counts across the 128 `(token, k)` slots.
      expert_for_slot = np.full((m_slots,), num_experts, dtype=np.int32)
      chosen_slots = rng.permutation(m_slots)[:count_total]
      cursor = 0
      for e_id, cnt in enumerate(target_counts):
        expert_for_slot[chosen_slots[cursor : cursor + cnt]] = e_id
        cursor += cnt
      # Sort routes by expert id (stable) to build `slot_order_M`.
      local_slots = []
      for e_id in range(num_experts):
        e_slots = np.where(expert_for_slot == e_id)[0]
        local_slots.extend(e_slots.tolist())
      slot_order = np.zeros((m_slots,), dtype=np.int32)
      if count_total > 0:
        slot_order[:count_total] = np.asarray(local_slots, dtype=np.int32)

      scores_f32 = (rng.uniform(0.15, 0.85, size=(m_slots,))).astype(np.float32)
      scores_sorted = np.zeros((m_slots,), dtype=np.float32)
      if count_total > 0:
        scores_sorted[:count_total] = scores_f32[slot_order[:count_total]]

      count_0 = min(count_total, cap)
      gs_clamped = np.zeros((num_experts,), dtype=np.int32)
      rem = cap
      for e_id, cnt in enumerate(target_counts):
        take = min(cnt, rem)
        gs_clamped[e_id] = take
        rem -= take

      tok_cap = np.zeros((cap,), dtype=np.int32)
      wslot_cap = np.zeros((cap,), dtype=np.int32)
      wscores_cap = np.zeros((cap,), dtype=np.float32)
      valid_mask_cap = np.zeros((cap,), dtype=np.int32)
      if count_0 > 0:
        wslot_cap[:count_0] = slot_order[:count_0]
        tok_cap[:count_0] = slot_order[:count_0] // top_k
        wscores_cap[:count_0] = scores_sorted[:count_0]
        valid_mask_cap[:count_0] = 1

      x_all = torch.from_numpy(
          rng.uniform(-0.4, 0.4, size=(num_tokens, d_model // 128, 128)).astype(
              np.float32
          )
      ).to(torch.bfloat16)
      grad_y = torch.from_numpy(
          rng.uniform(-0.4, 0.4, size=(num_tokens, d_model // 128, 128)).astype(
              np.float32
          )
      ).to(torch.bfloat16)
      return {
          "grad_y": grad_y,
          "x_all": x_all,
          "scores": torch.from_numpy(scores_f32),
          "gs": torch.from_numpy(gs_clamped),
          "tok": torch.from_numpy(tok_cap),
          "slot_cap": torch.from_numpy(wslot_cap),
          "sc2": torch.tensor([0, count_0], dtype=torch.int32),
          "src_rows": torch.from_numpy(valid_mask_cap),
          "tokens": torch.from_numpy(tok_cap),
          "blocks": torch.zeros((4,), dtype=torch.int32),
          "ws_cap": torch.from_numpy(wscores_cap),
          "slot_m": torch.from_numpy(slot_order),
          "ugs": torch.tensor(target_counts, dtype=torch.int32),
          "ov_sc2": torch.tensor([0, count_total], dtype=torch.int32),
          "ss_m": torch.from_numpy(scores_sorted),
          "expert_for_slot": expert_for_slot,
      }

    def _exact_fp32_ref(mb_list, w13_bf16: torch.Tensor, w2_bf16: torch.Tensor):
      w13_r = w13_bf16.detach().float().clone().requires_grad_(True)
      w2_r = w2_bf16.detach().float().clone().requires_grad_(True)
      dx_refs, ds_refs = [], []
      total_loss = torch.zeros((), dtype=torch.float32)
      for mb in mb_list:
        x_r = (
            mb["x_all"]
            .reshape(num_tokens, d_model)
            .detach()
            .float()
            .clone()
            .requires_grad_(True)
        )
        s_r = mb["scores"].detach().float().clone().requires_grad_(True)
        gy_f = mb["grad_y"].reshape(num_tokens, d_model).detach().float()
        out = torch.zeros_like(x_r)
        efs = mb["expert_for_slot"]
        for slot in range(m_slots):
          e_id = int(efs[slot])
          if 0 <= e_id < num_experts:
            tok = slot // top_k
            pre = x_r[tok] @ w13_r[e_id]
            hid = (
                torch.nn.functional.silu(pre[:f_dim]) * pre[f_dim:] * s_r[slot]
            )
            out[tok] = out[tok] + (hid @ w2_r[e_id])
        mb_loss = (out * gy_f).sum()
        dx_m, ds_m = torch.autograd.grad(
            mb_loss, (x_r, s_r), retain_graph=True
        )
        dx_refs.append(dx_m.reshape(num_tokens, d_model // 128, 128))
        ds_refs.append(ds_m)
        total_loss = total_loss + mb_loss
      dw13_r, dw2_r = torch.autograd.grad(total_loss, (w13_r, w2_r))
      return dx_refs, ds_refs, dw13_r, dw2_r

    def _build_exec_graph() -> fx.GraphModule:
      g = fx.Graph()
      op = torch.ops.tt_experts.gmm_v2_swiglu_chunked_combine_bwd.default
      w13_ph = g.placeholder("w13")
      w13_ph.meta["val"] = _fake((num_experts, d_model, 2 * f_dim))
      w2_ph = g.placeholder("w2")
      w2_ph.meta["val"] = _fake((num_experts, f_dim, d_model))
      dxs, dss, dw13s, dw2s = [], [], [], []
      for i in range(2):
        tag = f"mb{i}"
        ph = {}
        for k, shp, dt in (
            ("grad_y", (num_tokens, d_model // 128, 128), torch.bfloat16),
            ("x_all", (num_tokens, d_model // 128, 128), torch.bfloat16),
            ("scores", (m_slots,), torch.float32),
            ("gs", (num_experts,), torch.int32),
            ("tok", (cap,), torch.int32),
            ("slot_cap", (cap,), torch.int32),
            ("sc2", (2,), torch.int32),
            ("src_rows", (cap,), torch.int32),
            ("tokens", (cap,), torch.int32),
            ("blocks", (4,), torch.int32),
            ("ws_cap", (cap,), torch.float32),
            ("slot_m", (m_slots,), torch.int32),
            ("ugs", (num_experts,), torch.int32),
            ("ov_sc2", (2,), torch.int32),
            ("ss_m", (m_slots,), torch.float32),
        ):
          n = g.placeholder(f"{k}_{tag}")
          n.meta["val"] = _fake(shp, dtype=dt)
          ph[k] = n
        bwd = g.call_function(
            op,
            args=(
                ph["grad_y"],
                ph["x_all"],
                ph["scores"],
                w13_ph,
                w2_ph,
                ph["gs"],
                ph["tok"],
                ph["slot_cap"],
                ph["sc2"],
                ph["src_rows"],
                ph["tokens"],
                ph["blocks"],
                ph["ws_cap"],
                ph["slot_m"],
                ph["ugs"],
                ph["ov_sc2"],
                ph["ss_m"],
                cap,
                tail_cap,
                num_tokens,
                top_k,
                cap,
                cap,
                False,
                True,
                True,
                False,
                True,
                False,
                "",
            ),
        )
        dx = g.call_function(operator.getitem, args=(bwd, 0))
        dx.meta["val"] = _fake((num_tokens, d_model // 128, 128))
        ds = g.call_function(operator.getitem, args=(bwd, 1))
        ds.meta["val"] = _fake((m_slots,), dtype=torch.float32)
        dw13 = g.call_function(operator.getitem, args=(bwd, 2))
        dw13.meta["val"] = _fake((num_experts, d_model, 2 * f_dim))
        dw2 = g.call_function(operator.getitem, args=(bwd, 3))
        dw2.meta["val"] = _fake((num_experts, f_dim, d_model))
        bwd.meta["val"] = (
            dx.meta["val"],
            ds.meta["val"],
            dw13.meta["val"],
            dw2.meta["val"],
        )
        dxs.append(dx)
        dss.append(ds)
        dw13s.append(dw13)
        dw2s.append(dw2)

      dw13_sum = g.call_function(torch.ops.aten.add.Tensor, args=tuple(dw13s))
      dw13_sum.meta["val"] = _fake((num_experts, d_model, 2 * f_dim))
      dw2_sum = g.call_function(torch.ops.aten.add.Tensor, args=tuple(dw2s))
      dw2_sum.meta["val"] = _fake((num_experts, f_dim, d_model))
      dw13_f32 = g.call_function(
          torch.ops.aten._to_copy.default,
          args=(dw13_sum,),
          kwargs={"dtype": torch.float32},
      )
      dw13_f32.meta["val"] = _fake(
          (num_experts, d_model, 2 * f_dim), dtype=torch.float32
      )
      dw2_f32 = g.call_function(
          torch.ops.aten._to_copy.default,
          args=(dw2_sum,),
          kwargs={"dtype": torch.float32},
      )
      dw2_f32.meta["val"] = _fake(
          (num_experts, f_dim, d_model), dtype=torch.float32
      )
      g.output((*dxs, *dss, dw13_f32, dw2_f32))
      return fx.GraphModule(torch.nn.Module(), g)

    rng_w = np.random.default_rng(777)
    w13_t = torch.from_numpy(
        rng_w.uniform(-0.2, 0.2, size=(num_experts, d_model, 2 * f_dim)).astype(
            np.float32
        )
    ).to(torch.bfloat16)
    w2_t = torch.from_numpy(
        rng_w.uniform(-0.2, 0.2, size=(num_experts, f_dim, d_model)).astype(
            np.float32
        )
    ).to(torch.bfloat16)

    gm_fused = _build_exec_graph()
    apply_fuse_tgmm_v2_dw_accum_pass(gm_fused)
    gm_fused.graph.lint()

    scenarios = [
        # 1. Fast path: count_total <= cap (0 overflow iterations, identity cond)
        ("zero_overflow_fast_path", [19, 0, 22, 12], [0, 33, 15, 0], False),
        # 2. Single-microbatch multi-window overflow (109 > 64 + 32 = 3 windows)
        ("single_mb_multi_window_overflow", [45, 0, 37, 27], [14, 18, 0, 19], True),
        # 3. Dual-microbatch multi-window overflow (115 & 103 routes -> 3 windows each)
        ("dual_mb_multi_window_overflow", [50, 11, 35, 19], [0, 44, 31, 28], True),
    ]

    with (
        mock.patch.object(pltpu, "get_tpu_info", return_value=_FakeTpuInfo()),
        mock.patch.object(pl, "pallas_call", side_effect=_interp_call),
        mock.patch.object(
            bf16_bwd_gather,
            "_load_3d_chunk_as_2d",
            side_effect=_cpu_load_3d_chunk_as_2d,
        ),
        mock.patch.object(
            ragged_gather_tc,
            "_roe_gather_2d_impl",
            side_effect=_cpu_roe_gather_2d,
        ),
        mock.patch.object(
            ragged_gather_tc,
            "ragged_gather_reduce_tc",
            side_effect=_cpu_ragged_gather_reduce_tc,
        ),
        mock.patch.object(
            gmm_v2_swiglu, "_call_gmm_v2", side_effect=_cpu_gmm_v2
        ),
        mock.patch.object(
            gmm_v2_swiglu, "_call_tgmm_v2", side_effect=_cpu_tgmm_v2
        ),
    ):
      for sc_name, c0, c1, has_overflow in scenarios:
        with self.subTest(scenario=sc_name):
          mb0 = _build_mb_inputs(101, c0)
          mb1 = _build_mb_inputs(202, c1)
          ph_vals = {"w13": w13_t, "w2": w2_t}
          for i, mb in enumerate((mb0, mb1)):
            for k, v in mb.items():
              if k != "expert_for_slot":
                ph_vals[f"{k}_mb{i}"] = v

          dx0_got, dx1_got, ds0_got, ds1_got, dw13_got, dw2_got = _eval_fx(
              gm_fused, ph_vals
          )
          dx_refs, ds_refs, dw13_ref, dw2_ref = _exact_fp32_ref(
              (mb0, mb1), w13_t, w2_t
          )

          self.assertEqual(dw13_got.dtype, torch.float32)
          self.assertEqual(dw2_got.dtype, torch.float32)
          for got_t, ref_t, tol in (
              (dx0_got.float(), dx_refs[0], 1.5e-2),
              (dx1_got.float(), dx_refs[1], 1.5e-2),
              (ds0_got, ds_refs[0], 1.5e-2),
              (ds1_got, ds_refs[1], 1.5e-2),
              (dw13_got, dw13_ref, 8e-3),
              (dw2_got, dw2_ref, 8e-3),
          ):
            rel = float((got_t - ref_t).norm() / ref_t.norm().clamp_min(1e-6))
            self.assertLess(rel, tol, msg=(sc_name, rel))

          if has_overflow:
            # Verify chunk-0-only dW (clamping counts to cap) would lose > 25% of
            # dW norm, proving overflow tail windows contributed in FP32.
            mb0_trunc = dict(mb0)
            mb1_trunc = dict(mb1)
            for mb_tr in (mb0_trunc, mb1_trunc):
              cnt0 = int(mb_tr["sc2"][1].item())
              kept = set(mb_tr["slot_m"][:cnt0].numpy().tolist())
              efs_tr = mb_tr["expert_for_slot"].copy()
              for s_idx in range(m_slots):
                if s_idx not in kept:
                  efs_tr[s_idx] = num_experts
              mb_tr["expert_for_slot"] = efs_tr
            _, _, dw13_chunk0_only, dw2_chunk0_only = _exact_fp32_ref(
                (mb0_trunc, mb1_trunc), w13_t, w2_t
            )
            trunc_err_13 = float(
                (dw13_chunk0_only - dw13_ref).norm() / dw13_ref.norm()
            )
            trunc_err_2 = float(
                (dw2_chunk0_only - dw2_ref).norm() / dw2_ref.norm()
            )
            self.assertGreater(trunc_err_13, 0.25)
            self.assertGreater(trunc_err_2, 0.25)

  def test_chunked_2mb_skips_unsafe_graphs(self):
    for kwargs in (
        {"non_gradient_consumer": True},
        {"extra_user_on_dw2": True},
        {"fused_bwd": False},
    ):
      gm = self._build_chunked_2mb_fp32_graph(**kwargs)
      apply_fuse_tgmm_v2_dw_accum_pass(gm)
      names = self._op_names(gm)
      self.assertEqual(
          names.count("tt_experts::gmm_v2_swiglu_chunked_combine_bwd"), 2
      )
      self.assertEqual(
          names.count("tt_experts::bf16_tgmm_2mb_f32_fenced"), 0
      )


if __name__ == "__main__":
  absltest.main()
