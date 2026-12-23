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

from types import SimpleNamespace

from absl.testing import absltest
import torch
from torch import fx

from torchtitan.experiments.tpu.graph_trainer.config import (
    TpuGraphTrainerCompileConfig,
)
from torchtitan.experiments.tpu.graph_trainer.passes import fuse_fp32_grad_accum as pass_mod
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

  def test_construct_tpu_transform_passes_gates_on_config_flag(self):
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
            scan_fuse_fp32_grad_accum=True,
        )
    )
    passes_off = construct_tpu_transform_passes(traced, cfg_off)
    passes_on = construct_tpu_transform_passes(traced, cfg_on)
    self.assertNotIn(
        pass_mod.apply_scan_fuse_fp32_grad_accum_pass, passes_off
    )
    self.assertIn(pass_mod.apply_scan_fuse_fp32_grad_accum_pass, passes_on)


if __name__ == "__main__":
  absltest.main()
