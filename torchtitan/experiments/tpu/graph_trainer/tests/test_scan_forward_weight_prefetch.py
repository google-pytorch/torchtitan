# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The forward weight prefetch pass on a real traced scan step.

The body gathers two weights with ``gather_slice`` (cast to bf16 first, as the
recipe's param dtype does) and one activation. The pass should carry both
weight gathers one step ahead, scan over a row index instead of the stacks,
and leave the activation gather in the body.
"""

from absl.testing import absltest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch_tpu._internal.compile.scan import SCAN_REVERSE_ANNOTATION

from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
    run_traced,
)
from torchtitan.experiments.tpu.components.scan_backward_patch import (
    apply_scan_reverse_backward_patch,
)
from torchtitan.experiments.tpu.graph_trainer.passes.expert_all_gathers_under_splash import (
    apply_scan_expert_all_gathers_under_attn,
)
from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_weight_prefetch import (
    apply_scan_backward_weight_prefetch,
)
from torchtitan.experiments.tpu.graph_trainer.passes.scan_forward_weight_prefetch import (
    apply_scan_forward_weight_prefetch,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    ScanFSDPSpec,
    gather_slice,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    _optimization_barrier,
)
from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
    scan_with_remat_policy,
)
from torchtitan.experiments.tpu.graph_trainer.tests.fake_splash_ops import (
    _splash_cores,
)

_AG = torch.ops._c10d_functional.all_gather_into_tensor.default
_MM = torch.ops.aten.mm.default
_SCAN = torch.ops.higher_order.scan
_ADD = torch.ops.aten.add.Tensor
_SUM = torch.ops.aten.sum.default
_LAYERS = 4
_DIM = 8


def _trace(sharded=True, norm=False, splash=False):
    """The traced step, its inputs, and its forward scan node.

    ``norm`` adds a 1-D weight (a norm scale) gathered in the body. ``splash``
    runs a Splash-like attention between the two matmuls, so only the second
    weight is read after it.
    """
    attention = _splash_cores()[0]
    pg = dist.group.WORLD
    spec = ScanFSDPSpec(
        group_name=pg.group_name,
        group=pg,
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        sharded=sharded,
    )

    def body(c, ws):
        first = gather_slice(ws["first"], spec)
        second = gather_slice(ws["second"], spec)
        h = torch.tanh(c.to(torch.bfloat16) @ first)
        if splash:
            h = attention(h)
        if norm:
            h = h * gather_slice(ws["norm"], spec)
        h = funcol.all_gather_tensor(h, 0, pg)
        return (h @ second).float(), c.new_zeros(())

    def step(h, ws):
        out, _ = scan_with_remat_policy(body, h, ws, frozenset())
        return torch.autograd.grad(out.square().sum(), (h, *ws.values()))

    torch._dynamo.reset()
    torch.manual_seed(0)
    h = torch.randn(4, _DIM, requires_grad=True)
    ws = {
        k: torch.randn(_LAYERS, _DIM, _DIM, requires_grad=True)
        for k in ("first", "second")
    }
    if norm:
        ws["norm"] = torch.randn(_LAYERS, _DIM, requires_grad=True)
    traced = minimal_fx_tracer(step)(h, ws)
    (fwd,) = [
        n
        for n in traced.gm.graph.find_nodes(op="call_function", target=_SCAN)
        if not n.meta.get("autograd_backward")
    ]
    return traced, (h, ws), fwd


def _ancestors(node):
    seen, stack = set(), [node]
    while stack:
        n = stack.pop()
        if n not in seen:
            seen.add(n)
            stack.extend(n.all_input_nodes)
    return seen


def _body(scan):
    body_gm = scan.graph.owning_module.get_submodule(scan.args[0].target)
    return body_gm, body_gm.graph.find_nodes(op="placeholder")


def _weight_stack_inputs(traced):
    """The step inputs holding the two weight stacks (the forward's old xs)."""
    return [
        p
        for p in traced.gm.graph.find_nodes(op="placeholder")
        if p.meta["val"].shape == (_LAYERS, _DIM, _DIM)
    ]


class ScanForwardWeightPrefetchTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.assertTrue(apply_scan_reverse_backward_patch())
    dist.init_process_group(
        "gloo", init_method="tcp://localhost:12392", rank=0, world_size=1
    )

  def tearDown(self):
    dist.destroy_process_group()
    super().tearDown()

  def test_weights_are_carried_and_gathered_one_row_ahead(self):
    traced, _, fwd = _trace()
    body_gm, placeholders = _body(fwd)
    n_init = len(fwd.args[1])
    slices = placeholders[n_init : n_init + len(fwd.args[2])]
    # Before: the body gathers the rows the scan hands it, and the matmuls
    # wait on those gathers.
    mms = body_gm.graph.find_nodes(op="call_function", target=_MM)
    for s in slices:
      self.assertTrue(
          any(s in _ancestors(mm) for mm in mms), f"{s} feeds no matmul"
      )
    n_out = len(fwd.meta["val"])

    apply_scan_forward_weight_prefetch(traced.gm)

    body_gm, placeholders = _body(fwd)
    mms = body_gm.graph.find_nodes(op="call_function", target=_MM)
    init, xs, additional = fwd.args[1:4]
    # The scan now walks an int64 row index; the stacks come in whole.
    (index,) = xs
    self.assertEqual(index.meta["val"].dtype, torch.int64)
    self.assertEqual(index.meta["val"].shape, (_LAYERS,))
    self.assertCountEqual(additional, _weight_stack_inputs(traced))
    carries = [p for p in placeholders if p.name.startswith("prefetched")]
    self.assertLen(carries, 2)
    self.assertLen(init, n_init + 2)
    self.assertLen(fwd.meta["val"], n_out + 2)
    row = placeholders[n_init + 2]
    prefetches = [
        ag
        for ag in body_gm.graph.find_nodes(op="call_function", target=_AG)
        if row in _ancestors(ag)
    ]
    self.assertLen(prefetches, 2)
    for ag in prefetches:
      # Reads row + 1 and neither feeds nor waits on this step's matmuls.
      (add,) = [n for n in _ancestors(ag) if n.target is _ADD]
      self.assertEqual(add.args, (row, 1))
      for mm in mms:
        self.assertNotIn(ag, _ancestors(mm))
        self.assertNotIn(mm, _ancestors(ag))
    self.assertTrue(all(set(carries) & _ancestors(mm) for mm in mms))
    # The activation gather stays.
    self.assertLen(
        body_gm.graph.find_nodes(op="call_function", target=_AG), 3
    )

  def test_vector_weight_gathers_stay_in_the_body(self):
    # As in the backward pass: XLA lowers a 1-D gather to a synchronous
    # all-reduce, so only the matrix weights are carried.
    traced, (h, ws), fwd = _trace(norm=True)
    body_gm, _ = _body(fwd)
    (vector,) = [
        ag
        for ag in body_gm.graph.find_nodes(op="call_function", target=_AG)
        if ag.meta["val"].dim() == 1
    ]
    expected = run_traced(traced)(h, ws)

    apply_scan_forward_weight_prefetch(traced.gm)

    body_gm, placeholders = _body(fwd)
    self.assertLen([p for p in placeholders if p.name.startswith("prefetched")], 2)
    self.assertIn(vector, body_gm.graph.nodes)
    self.assertFalse(any(n.target is _ADD for n in _ancestors(vector)))
    # Its row is still read, so the norm stack stays in xs, next to the index.
    norm_stack, index = fwd.args[2]
    self.assertEqual(norm_stack.meta["val"].shape, (_LAYERS, _DIM))
    self.assertEqual(index.meta["val"].dtype, torch.int64)
    actual = run_traced(traced)(h, ws)
    for a, e in zip(actual, expected, strict=True):
      torch.testing.assert_close(a, e, rtol=0, atol=0)

  def test_a_stack_whose_row_has_another_reader_is_passed_once(self):
    # Another reader of a gathered row must read it from the stack, so the
    # stack is not passed in both xs and additional_inputs.
    traced, (h, ws), fwd = _trace()
    body_gm, placeholders = _body(fwd)
    row_of_first = placeholders[len(fwd.args[1])]
    with body_gm.graph.inserting_after(placeholders[-1]):
      reader = body_gm.graph.call_function(_SUM, (row_of_first,))
    reader.meta = {"val": row_of_first.meta["val"].sum()}
    body_gm.recompile()
    expected = run_traced(traced)(h, ws)

    apply_scan_forward_weight_prefetch(traced.gm)

    xs, additional = fwd.args[2:4]
    self.assertFalse(set(xs) & set(additional))
    self.assertNotIn(reader.args[0], _body(fwd)[1])
    actual = run_traced(traced)(h, ws)
    for a, e in zip(actual, expected, strict=True):
      torch.testing.assert_close(a, e, rtol=0, atol=0)

  def test_gradients_are_unchanged(self):
    traced, (h, ws), _ = _trace()
    expected = run_traced(traced)(h, ws)
    apply_scan_forward_weight_prefetch(traced.gm)
    actual = run_traced(traced)(h, ws)
    for a, e in zip(actual, expected, strict=True):
      torch.testing.assert_close(a, e, rtol=0, atol=0)

  def test_gradients_are_unchanged_with_both_directions(self):
    traced, (h, ws), _ = _trace()
    expected = run_traced(traced)(h, ws)
    apply_scan_forward_weight_prefetch(traced.gm)
    apply_scan_backward_weight_prefetch(traced.gm)
    actual = run_traced(traced)(h, ws)
    for a, e in zip(actual, expected, strict=True):
      torch.testing.assert_close(a, e, rtol=0, atol=0)

  def test_runs_after_the_expert_gathers_under_attention_pass(self):
    # scan_expert_all_gathers_under_attn runs first (tpu_backend_pass.py) and
    # joins the second weight's gather with the Splash output in a barrier.
    # This pass must still carry that gather: the barrier then joins the
    # carry, and the gather moves to the next row, outside the barrier.
    traced, (h, ws), fwd = _trace(splash=True)
    expected = run_traced(traced)(h, ws)
    apply_scan_expert_all_gathers_under_attn(traced.gm, min_bytes=0)
    body_gm, _ = _body(fwd)
    (barrier,) = body_gm.graph.find_nodes(
        op="call_function", target=_optimization_barrier
    )
    splash_output, joined = barrier.args
    self.assertTrue(any(n.target is _AG for n in _ancestors(joined)))

    apply_scan_forward_weight_prefetch(traced.gm)

    body_gm, placeholders = _body(fwd)
    (barrier,) = body_gm.graph.find_nodes(
        op="call_function", target=_optimization_barrier
    )
    carries = [p for p in placeholders if p.name.startswith("prefetched")]
    self.assertLen(carries, 2)
    self.assertEqual(barrier.args[0], splash_output)
    self.assertIn(barrier.args[1], carries)
    self.assertFalse(any(n.target is _AG for n in _ancestors(barrier)))
    actual = run_traced(traced)(h, ws)
    for a, e in zip(actual, expected, strict=True):
      torch.testing.assert_close(a, e, rtol=0, atol=0)

  def test_skips_a_body_shared_by_two_scans(self):
    # New carries for one scan only would leave the other scan passing too
    # few inputs to the shared body.
    traced, _, fwd = _trace()
    with traced.gm.graph.inserting_after(fwd):
      twin = traced.gm.graph.node_copy(fwd)
    body_gm, placeholders = _body(fwd)
    n_init = len(fwd.args[1])

    with self.assertRaisesRegex(ValueError, "no forward scan"):
      apply_scan_forward_weight_prefetch(traced.gm)

    for scan in (fwd, twin):
      self.assertLen(scan.args[1], n_init)
    self.assertEqual(body_gm.graph.find_nodes(op="placeholder"), placeholders)
    self.assertLen(
        body_gm.graph.find_nodes(op="call_function", target=_AG), 3
    )

  def test_skips_a_loop_that_runs_in_reverse(self):
    # torch_tpu reverses any scan whose body carries the key; the carried
    # weight would then be another layer's.
    traced, _, fwd = _trace()
    body_gm, placeholders = _body(fwd)
    for node in body_gm.graph.nodes:
      node.meta.setdefault("custom", {})[SCAN_REVERSE_ANNOTATION] = True
    n_init = len(fwd.args[1])

    with self.assertRaisesRegex(ValueError, "no forward scan"):
      apply_scan_forward_weight_prefetch(traced.gm)

    self.assertLen(fwd.args[1], n_init)
    self.assertEqual(body_gm.graph.find_nodes(op="placeholder"), placeholders)

  def test_raises_without_a_weight_gather(self):
    traced, _, _ = _trace(sharded=False)
    with self.assertRaisesRegex(ValueError, "no forward scan"):
      apply_scan_forward_weight_prefetch(traced.gm)

  def test_copy_view_and_large_1d_gathers_opt_in(self):
    pg = dist.group.WORLD
    spec0 = ScanFSDPSpec(
        group_name=pg.group_name,
        group=pg,
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        sharded=True,
        gather_dim=0,
    )
    spec1 = ScanFSDPSpec(
        group_name=pg.group_name,
        group=pg,
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        sharded=True,
        gather_dim=1,
    )

    def _trace_shapes():
      def body(c, ws):
        w_plain = gather_slice(ws["plain"], spec0)
        w_fold = gather_slice(ws["fold"], spec0)
        w_dim1 = gather_slice(ws["dim1"], spec1)
        w_dim1_fold = gather_slice(ws["dim1_fold"], spec1)
        w_gate_1d = gather_slice(ws["gate_1d"], spec0)
        w_norm_1d = gather_slice(ws["norm_1d"], spec0)
        x = c.to(torch.bfloat16)
        h = (
            (x @ w_plain[:, :16])
            + (x @ w_fold.reshape(16, 192)[:, :16])
            + (x @ w_dim1[:16, :])
            + (x @ w_dim1_fold.reshape(16, 896)[:, :16])
            + (x * w_gate_1d[:16])
            + (x * w_norm_1d)
        )
        return h.float(), c.new_zeros(())

      def step(h, ws):
        out, _ = scan_with_remat_policy(body, h, ws, frozenset())
        return torch.autograd.grad(out.square().sum(), (h, *ws.values()))

      torch._dynamo.reset()
      torch.manual_seed(7)
      h = torch.randn(4, 16, requires_grad=True)
      ws = {
          "plain": torch.randn(_LAYERS, 16, 256, requires_grad=True),
          "fold": torch.randn(_LAYERS, 3, 1024, requires_grad=True),
          "dim1": torch.randn(_LAYERS, 128, 16, requires_grad=True),
          "dim1_fold": torch.randn(_LAYERS, 1024, 14, requires_grad=True),
          "gate_1d": torch.randn(_LAYERS, 1024, requires_grad=True),
          "norm_1d": torch.randn(_LAYERS, 16, requires_grad=True),
      }
      traced = minimal_fx_tracer(step)(h, ws)
      (fwd,) = [
          n
          for n in traced.gm.graph.find_nodes(op="call_function", target=_SCAN)
          if not n.meta.get("autograd_backward")
      ]
      return traced, (h, ws), fwd

    # Default off: only the plain dim=0 weight is carried (1/6).
    traced_off, _, fwd_off = _trace_shapes()
    apply_scan_forward_weight_prefetch(traced_off.gm)
    _, phs_off = _body(fwd_off)
    self.assertLen([p for p in phs_off if p.name.startswith("prefetched")], 1)

    # include_copy_views=True, min_1d_bytes=0: all 4 matrix weights carried, both 1D skipped.
    traced_views, _, fwd_views = _trace_shapes()
    apply_scan_forward_weight_prefetch(
        traced_views.gm, include_copy_views=True, min_1d_bytes=0
    )
    _, phs_views = _body(fwd_views)
    self.assertLen([p for p in phs_views if p.name.startswith("prefetched")], 4)

    # include_copy_views=True, min_1d_bytes=1024: 4 matrix + 2048 B gate_1d carried (5/6),
    # tiny 32 B norm_1d still skipped; gradients bit-exact.
    traced_both, (h, ws), fwd_both = _trace_shapes()
    expected = run_traced(traced_both)(h, ws)
    apply_scan_forward_weight_prefetch(
        traced_both.gm, include_copy_views=True, min_1d_bytes=1024
    )
    _, phs_both = _body(fwd_both)
    self.assertLen([p for p in phs_both if p.name.startswith("prefetched")], 5)
    actual = run_traced(traced_both)(h, ws)
    for a, e in zip(actual, expected, strict=True):
      torch.testing.assert_close(a, e, rtol=0, atol=0)


if __name__ == "__main__":
  absltest.main()
