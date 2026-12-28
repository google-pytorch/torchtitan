# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU unit tests for `fuse_fp32_grad_accum`."""

import functools
import logging
from types import SimpleNamespace

from absl.testing import absltest
import torch
from torch import fx

from torchtitan.experiments.tpu.graph_trainer.config import (
    TpuGraphTrainerCompileConfig,
)
from torchtitan.experiments.tpu.graph_trainer.passes import (
    fuse_fp32_grad_accum as pass_mod,
)
from torchtitan.experiments.tpu.graph_trainer.passes.bucket_reduce_scatters import (
    apply_scan_reduce_scatter_bucketing_pass,
)
from torchtitan.experiments.tpu.graph_trainer.passes.fuse_tgmm_v2_dw_accum import (
    apply_fuse_tgmm_v2_dw_accum_pass,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_backend_pass import (
    construct_tpu_transform_passes,
)


def _make_node(graph: fx.Graph, target, args, val, kwargs=None, custom=None):
  node = graph.call_function(target, args, kwargs or {})
  node.meta["val"] = val
  if custom is not None:
    node.meta["custom"] = custom
  return node


def _add_view_cast_graph() -> fx.Graph:
  """Builds `add(bf16, bf16) -> permute([2, 0, 1]) -> reshape([40, 192]) -> f32`."""
  g = fx.Graph()
  a = g.placeholder("a")
  b = g.placeholder("b")
  a.meta["val"] = torch.empty((3, 64, 40), dtype=torch.bfloat16, device="meta")
  b.meta["val"] = torch.empty((3, 64, 40), dtype=torch.bfloat16, device="meta")
  s = _make_node(g, torch.ops.aten.add.Tensor, (a, b), a.meta["val"])
  p = _make_node(
      g,
      torch.ops.aten.permute.default,
      (s, [2, 0, 1]),
      torch.empty((40, 3, 64), dtype=torch.bfloat16, device="meta"),
  )
  r = _make_node(
      g,
      torch.ops.aten.reshape.default,
      (p, [40, 192]),
      torch.empty((40, 192), dtype=torch.bfloat16, device="meta"),
  )
  c = _make_node(
      g,
      torch.ops.aten._to_copy.default,
      (r,),
      torch.empty((40, 192), dtype=torch.float32, device="meta"),
      kwargs={"dtype": torch.float32},
  )
  g.output(c)
  return g


def _wrap_in_bwd_scan(body_graph: fx.Graph) -> fx.GraphModule:
  """Wraps ``body_graph`` inside a minimal backward ``higher_order.scan``."""
  body_gm = fx.GraphModule({}, body_graph)
  root_g = fx.Graph()
  get_body = root_g.get_attr("scan_body")
  init = root_g.placeholder("init")
  xs = root_g.placeholder("xs")
  scan = root_g.call_function(
      torch.ops.higher_order.scan, (get_body, [init], [xs], [])
  )
  scan.meta["autograd_backward"] = True
  root_g.output(scan)
  root = fx.GraphModule({"scan_body": body_gm}, root_g)
  return root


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

  def test_rewritten_graph_sums_in_fp32_and_matches_reference(self):
    gm_before = fx.GraphModule({}, _add_view_cast_graph())
    gm_after = fx.GraphModule({}, _add_view_cast_graph())
    n = pass_mod.fuse_fp32_grad_accum(gm_after.graph, min_numel=1)
    gm_after.graph.lint()
    gm_after.recompile()
    self.assertEqual(n, 1)

    gen = torch.Generator().manual_seed(0)
    a = torch.randn((3, 64, 40), generator=gen, dtype=torch.bfloat16)
    b = torch.randn((3, 64, 40), generator=gen, dtype=torch.bfloat16)
    # Plant 256.0 + 0.75 pairs (ULP at 256.0 in BF16 is 2.0, so BF16 rounds
    # 256.75 -> 256.0 while FP32 preserves exact 256.75).
    a[1, 17, 29] = 256.0
    b[1, 17, 29] = 0.75
    a[2, 63, 39] = 0.75
    b[2, 63, 39] = 256.0

    before_out = gm_before(a, b)
    after_out = gm_after(a, b)
    ref_bf16 = (a + b).permute(2, 0, 1).reshape(40, 192).float()
    ref_fp32 = (a.float() + b.float()).permute(2, 0, 1).reshape(40, 192)

    torch.testing.assert_close(before_out, ref_bf16, rtol=0, atol=0)
    torch.testing.assert_close(after_out, ref_fp32, rtol=0, atol=0)
    self.assertEqual(before_out[29, 1 * 64 + 17].item(), 256.0)
    self.assertEqual(after_out[29, 1 * 64 + 17].item(), 256.75)
    self.assertEqual(before_out[39, 2 * 64 + 63].item(), 256.0)
    self.assertEqual(after_out[39, 2 * 64 + 63].item(), 256.75)

  def test_skips_multi_user_add(self):
    g = fx.Graph()
    a = g.placeholder("a")
    b = g.placeholder("b")
    meta = torch.empty((4, 8, 16), dtype=torch.bfloat16, device="meta")
    a.meta["val"] = meta
    b.meta["val"] = meta
    s = _make_node(g, torch.ops.aten.add.Tensor, (a, b), meta)
    c = _make_node(
        g,
        torch.ops.aten._to_copy.default,
        (s,),
        meta.to(torch.float32),
        kwargs={"dtype": torch.float32},
    )
    g.output((c, s))

    self.assertEqual(pass_mod.fuse_fp32_grad_accum(g, min_numel=1), 0)
    adds = [nd for nd in g.nodes if nd.target is torch.ops.aten.add.Tensor]
    self.assertLen(adds, 1)
    self.assertEqual(adds[0].meta["val"].dtype, torch.bfloat16)

  def test_skips_fp32_and_mixed_dtype_inputs(self):
    for dtypes in (
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ):
      with self.subTest(dtypes=dtypes):
        g = fx.Graph()
        a = g.placeholder("a")
        b = g.placeholder("b")
        a.meta["val"] = torch.empty((4, 8, 16), dtype=dtypes[0], device="meta")
        b.meta["val"] = torch.empty((4, 8, 16), dtype=dtypes[1], device="meta")
        s = _make_node(
            g,
            torch.ops.aten.add.Tensor,
            (a, b),
            torch.empty((4, 8, 16), dtype=torch.float32, device="meta"),
        )
        c = _make_node(
            g,
            torch.ops.aten._to_copy.default,
            (s,),
            torch.empty((4, 8, 16), dtype=torch.float32, device="meta"),
            kwargs={"dtype": torch.float32},
        )
        g.output(c)
        self.assertEqual(pass_mod.fuse_fp32_grad_accum(g, min_numel=1), 0)

  def test_skips_below_min_numel(self):
    g = fx.Graph()
    a = g.placeholder("a")
    b = g.placeholder("b")
    meta = torch.empty((8, 16), dtype=torch.bfloat16, device="meta")
    a.meta["val"] = meta
    b.meta["val"] = meta
    s = _make_node(g, torch.ops.aten.add.Tensor, (a, b), meta)
    c = _make_node(
        g,
        torch.ops.aten._to_copy.default,
        (s,),
        meta.to(torch.float32),
        kwargs={"dtype": torch.float32},
    )
    g.output(c)

    self.assertEqual(pass_mod.fuse_fp32_grad_accum(g, min_numel=256), 0)
    adds = [nd for nd in g.nodes if nd.target is torch.ops.aten.add.Tensor]
    self.assertEqual(adds[0].meta["val"].dtype, torch.bfloat16)

  def test_skips_recomputed_activation_add_feeding_rmsnorm_f32_upcast(self):
    """A residual ``x + attn_out`` feeding RMSNorm's FP32 upcast must NOT match."""
    g = fx.Graph()
    x = g.placeholder("x")
    attn_out = g.placeholder("attn_out")
    norm_w = g.placeholder("norm_w")
    meta_bf16 = torch.empty((16, 64), dtype=torch.bfloat16, device="meta")
    meta_f32 = torch.empty((16, 64), dtype=torch.float32, device="meta")
    x.meta["val"] = meta_bf16
    attn_out.meta["val"] = meta_bf16
    norm_w.meta["val"] = torch.empty((64,), dtype=torch.bfloat16, device="meta")

    # Single-user residual add feeding RMSNorm's FP32 cast.
    h = _make_node(g, torch.ops.aten.add.Tensor, (x, attn_out), meta_bf16)
    h_f32 = _make_node(
        g,
        torch.ops.aten._to_copy.default,
        (h,),
        meta_f32,
        kwargs={"dtype": torch.float32},
    )
    sq = _make_node(g, torch.ops.aten.mul.Tensor, (h_f32, h_f32), meta_f32)
    mean = _make_node(
        g,
        torch.ops.aten.mean.dim,
        (sq, [-1], True),
        torch.empty((16, 1), dtype=torch.float32, device="meta"),
    )
    inv_rms = _make_node(
        g,
        torch.ops.aten.rsqrt.default,
        (mean,),
        torch.empty((16, 1), dtype=torch.float32, device="meta"),
    )
    normed = _make_node(g, torch.ops.aten.mul.Tensor, (h_f32, inv_rms), meta_f32)
    normed_bf16 = _make_node(
        g,
        torch.ops.aten._to_copy.default,
        (normed,),
        meta_bf16,
        kwargs={"dtype": torch.bfloat16},
    )
    scaled = _make_node(
        g, torch.ops.aten.mul.Tensor, (normed_bf16, norm_w), meta_bf16
    )
    g.output(scaled)

    self.assertEqual(pass_mod.fuse_fp32_grad_accum(g, min_numel=1), 0)
    adds = [nd for nd in g.nodes if nd.target is torch.ops.aten.add.Tensor]
    self.assertLen(adds, 1)
    self.assertEqual(adds[0].meta["val"].dtype, torch.bfloat16)

  def test_rewrites_reduce_scatter_gradient_and_skips_rmsnorm_in_same_graph(
      self,
  ):
    """Mixed backward scan body: rewrites FSDP gradient sum, skips RMSNorm add."""
    g = fx.Graph()
    x = g.placeholder("x")
    attn_out = g.placeholder("attn_out")
    dw0 = g.placeholder("dw0")
    dw1 = g.placeholder("dw1")
    act_bf16 = torch.empty((16, 64), dtype=torch.bfloat16, device="meta")
    act_f32 = torch.empty((16, 64), dtype=torch.float32, device="meta")
    dw_bf16 = torch.empty((4, 16, 32), dtype=torch.bfloat16, device="meta")
    dw_2d_bf16 = torch.empty((64, 32), dtype=torch.bfloat16, device="meta")
    dw_2d_f32 = torch.empty((64, 32), dtype=torch.float32, device="meta")
    dw_shard_f32 = torch.empty((32, 32), dtype=torch.float32, device="meta")
    x.meta["val"] = act_bf16
    attn_out.meta["val"] = act_bf16
    dw0.meta["val"] = dw_bf16
    dw1.meta["val"] = dw_bf16

    # 1. Recomputed activation add feeding RMSNorm (must NOT be rewritten).
    h = _make_node(g, torch.ops.aten.add.Tensor, (x, attn_out), act_bf16)
    h_f32 = _make_node(
        g,
        torch.ops.aten._to_copy.default,
        (h,),
        act_f32,
        kwargs={"dtype": torch.float32},
    )
    sq = _make_node(g, torch.ops.aten.mul.Tensor, (h_f32, h_f32), act_f32)

    # 2. 2-microbatch weight-gradient add feeding view -> cast(f32) -> RS -> wait -> output.
    dw = _make_node(g, torch.ops.aten.add.Tensor, (dw0, dw1), dw_bf16)
    dw_v = _make_node(
        g, torch.ops.aten.view_copy.default, (dw, [64, 32]), dw_2d_bf16
    )
    dw_f32 = _make_node(
        g,
        torch.ops.aten._to_copy.default,
        (dw_v,),
        dw_2d_f32,
        kwargs={"dtype": torch.float32},
    )
    rs = _make_node(
        g,
        torch.ops._c10d_functional.reduce_scatter_tensor.default,
        (dw_f32, "sum", 2, "dp"),
        dw_shard_f32,
    )
    wait = _make_node(
        g, torch.ops._c10d_functional.wait_tensor.default, (rs,), dw_shard_f32
    )
    g.output((sq, wait))

    details: list[str] = []
    n = pass_mod.fuse_fp32_grad_accum(g, min_numel=1, fused_details=details)
    g.lint()
    self.assertEqual(n, 1)
    self.assertLen(details, 1)
    self.assertIn("(4, 16, 32)", details[0])
    adds = [nd for nd in g.nodes if nd.target is torch.ops.aten.add.Tensor]
    self.assertLen(adds, 2)
    dtypes = sorted(str(nd.meta["val"].dtype) for nd in adds)
    self.assertEqual(dtypes, ["torch.bfloat16", "torch.float32"])

  def test_logs_zero_count_when_nothing_matches(self):
    g = fx.Graph()
    a = g.placeholder("a")
    a.meta["val"] = torch.empty((4, 8), dtype=torch.bfloat16, device="meta")
    g.output(a)
    root = _wrap_in_bwd_scan(g)

    with self.assertLogs(pass_mod.logger, level=logging.INFO) as cm:
      pass_mod.apply_scan_fuse_fp32_grad_accum_pass(root, min_numel=1)
    self.assertTrue(
        any("Total: fused 0 chain(s) across 1 backward scan(s)" in m for m in cm.output),
        f"Expected zero-match total log, got: {cm.output}",
    )

  def test_construct_tpu_transform_passes_gates_and_orders_passes(self):
    traced = SimpleNamespace(num_static_inputs=0)
    cfg_off = SimpleNamespace(
        compile=TpuGraphTrainerCompileConfig(
            memory_policy="none",
            scan_fuse_fp32_grad_accum=False,
        )
    )
    cfg_on = SimpleNamespace(
        compile=TpuGraphTrainerCompileConfig(
            memory_policy="none",
            fuse_tgmm_v2_dw_accum=True,
            scan_fuse_fp32_grad_accum=True,
            scan_bucket_reduce_scatter_max_input_bytes=64 * 1024**2,
        )
    )
    passes_off = construct_tpu_transform_passes(traced, cfg_off)
    passes_on = construct_tpu_transform_passes(traced, cfg_on)
    self.assertNotIn(
        pass_mod.apply_scan_fuse_fp32_grad_accum_pass, passes_off
    )
    self.assertIn(pass_mod.apply_scan_fuse_fp32_grad_accum_pass, passes_on)

    # Verify ordering: fuse_tgmm_v2_dw_accum -> scan_fuse_fp32_grad_accum ->
    # bucket_reduce_scatters (so dW13 folds into tgmm_v2 first, and remaining
    # gradient sums upgrade to FP32 before reduce-scatter bucketing packs them).
    def _idx(target_fn):
      for i, p in enumerate(passes_on):
        fn = p.func if isinstance(p, functools.partial) else p
        if fn is target_fn:
          return i
      self.fail(f"{target_fn} not found in {passes_on}")

    idx_tgmm = _idx(apply_fuse_tgmm_v2_dw_accum_pass)
    idx_fp32 = _idx(pass_mod.apply_scan_fuse_fp32_grad_accum_pass)
    idx_bucket = _idx(apply_scan_reduce_scatter_bucketing_pass)
    self.assertLess(idx_tgmm, idx_fp32)
    self.assertLess(idx_fp32, idx_bucket)

  def test_fuse_noncontiguous_operands_with_strict_view_ops(self):
    """Non-contiguous (transposed / expanded / sliced) operands materialize contiguous clones before strict views."""
    from torch._subclasses.fake_tensor import FakeTensorMode  # pylint: disable=g-import-not-at-top

    view_ops = (
        ("view", torch.ops.aten.view.default),
        ("view_copy", torch.ops.aten.view_copy.default),
        ("unsafe_view", torch.ops.aten._unsafe_view.default),
    )
    gen = torch.Generator().manual_seed(7)
    base_t = torch.randn((8, 4, 16), generator=gen, dtype=torch.bfloat16)
    base_t[3, 2, 5] = 256.0
    base_e = torch.randn((1, 8, 16), generator=gen, dtype=torch.bfloat16)
    base_e[0, 3, 5] = 0.75
    base_s = torch.randn((4, 16, 16), generator=gen, dtype=torch.bfloat16)
    base_s[2, 3, 5] = 256.0
    contig_b = torch.randn((4, 8, 16), generator=gen, dtype=torch.bfloat16)
    contig_b[2, 3, 5] = 0.75

    # In each case, ``add(a, b)`` yields a contiguous output (so downstream
    # strict views succeed on the original graph), while one or both operands
    # are non-contiguous and incompatible with ``view([32, 16])``.
    operand_cases = (
        ("contig_and_transpose", contig_b, base_t.transpose(0, 1), 1, True),
        ("expand_and_contig", base_e.expand(4, 8, 16), contig_b, 1, False),
        (
            "slice_and_expand",
            base_s[:, :8, :],
            base_e.expand(4, 8, 16),
            2,
            True,
        ),
    )
    for meta_kind in ("fake", "meta"):
      for op_name, view_op in view_ops:
        for (
            case_name,
            a_real,
            b_real,
            expected_clones,
            check_fp32_ulp,
        ) in operand_cases:
          with self.subTest(
              meta=meta_kind, op=op_name, operands=case_name
          ):
            if meta_kind == "fake":
              with FakeTensorMode() as fake_mode:
                a_meta = fake_mode.from_tensor(a_real)
                b_meta = fake_mode.from_tensor(b_real)
                s_meta = torch.ops.aten.add.Tensor(a_meta, b_meta)
                v_meta = view_op(s_meta, [32, 16])
                c_meta = torch.ops.aten._to_copy.default(
                    v_meta, dtype=torch.float32
                )
            else:
              a_meta = torch.empty_strided(
                  a_real.shape,
                  a_real.stride(),
                  dtype=torch.bfloat16,
                  device="meta",
              )
              b_meta = torch.empty_strided(
                  b_real.shape,
                  b_real.stride(),
                  dtype=torch.bfloat16,
                  device="meta",
              )
              s_meta = torch.ops.aten.add.Tensor(a_meta, b_meta)
              v_meta = view_op(s_meta, [32, 16])
              c_meta = torch.ops.aten._to_copy.default(
                  v_meta, dtype=torch.float32
              )

            g = fx.Graph()
            a = g.placeholder("a")
            b = g.placeholder("b")
            a.meta["val"] = a_meta
            b.meta["val"] = b_meta
            s = _make_node(g, torch.ops.aten.add.Tensor, (a, b), s_meta)
            v = _make_node(g, view_op, (s, [32, 16]), v_meta)
            c = _make_node(
                g,
                torch.ops.aten._to_copy.default,
                (v,),
                c_meta,
                kwargs={"dtype": torch.float32},
            )
            g.output(c)

            gm = fx.GraphModule({}, g)
            n = pass_mod.fuse_fp32_grad_accum(gm.graph, min_numel=1)
            gm.graph.lint()
            gm.recompile()

            self.assertEqual(n, 1)
            clones = [
                nd
                for nd in gm.graph.nodes
                if nd.target is torch.ops.aten.clone.default
            ]
            self.assertLen(clones, expected_clones)
            views = [nd for nd in gm.graph.nodes if nd.target is view_op]
            self.assertLen(views, 2)
            adds = [
                nd
                for nd in gm.graph.nodes
                if nd.target is torch.ops.aten.add.Tensor
            ]
            self.assertLen(adds, 1)
            self.assertEqual(adds[0].meta["val"].dtype, torch.float32)

            actual = gm(a_real, b_real)
            expected = (a_real.float() + b_real.float()).reshape(32, 16)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if check_fp32_ulp:
              # Verify FP32 accumulation precision on non-contiguous path too:
              # 256.0 + 0.75 = 256.75 (BF16 would have rounded to 256.0).
              self.assertEqual(actual[2 * 8 + 3, 5].item(), 256.75)

  def test_skips_candidate_without_mutating_graph_on_unrecoverable_replay_error(
      self,
  ):
    """If dry-run replay raises RuntimeError on an op, skip cleanly with zero graph mutation."""
    g = fx.Graph()
    a = g.placeholder("a")
    b = g.placeholder("b")
    meta = torch.empty((4, 8, 16), dtype=torch.bfloat16, device="meta")
    a.meta["val"] = meta
    b.meta["val"] = meta
    s = _make_node(g, torch.ops.aten.add.Tensor, (a, b), meta)
    # Invalid reshape shape (element count mismatch) triggers RuntimeError on dry-run.
    bad_r = _make_node(
        g,
        torch.ops.aten.reshape.default,
        (s, [7, 7]),
        torch.empty((7, 7), dtype=torch.bfloat16, device="meta"),
    )
    c = _make_node(
        g,
        torch.ops.aten._to_copy.default,
        (bad_r,),
        torch.empty((7, 7), dtype=torch.float32, device="meta"),
        kwargs={"dtype": torch.float32},
    )
    g.output(c)
    before_nodes = [nd.name for nd in g.nodes]

    n = pass_mod.fuse_fp32_grad_accum(g, min_numel=1)
    g.lint()
    self.assertEqual(n, 0)
    self.assertEqual([nd.name for nd in g.nodes], before_nodes)


if __name__ == "__main__":
  absltest.main()
