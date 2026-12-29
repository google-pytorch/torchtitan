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

"""The backward pipeline-tie pass on a real traced scan step.

The body ties two forward values with ``layer_stack._pipeline_barrier_tie``
in mode 2 (forward tie + mirrored backward tie). The backward scan body then
holds the recomputed forward tie (on ``tanh``/``sin``) and the mirror tie (on
their gradients). The pass should drop only the recomputed one and keep the
forward body's tie. CPU has no TorchTPU barrier, so a test op that copies its
inputs stands in for ``torch.tpu.ops.optimization_barrier``. With
``token_gather`` the tied ``sin`` is also all-gathered (single-rank gloo), as
the MoE dispatch gathers its tied local shard; ``before_gather`` puts an op
between the tie and the gather; ``native_gather`` gathers with TorchTPU's
``tpu::_all_gather_dim``, as Ring-of-Experts does on TPU.
"""

import operator
import types
from unittest import mock

from absl.testing import absltest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol

from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
    run_traced,
)
from torchtitan.experiments.tpu.components.scan_backward_patch import (
    apply_scan_reverse_backward_patch,
)
from torchtitan.experiments.tpu.graph_trainer import layer_stack
from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_pipeline_ties import (
    apply_scan_backward_drop_pipeline_ties,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    _optimization_barrier,
)
from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
    scan_with_remat_policy,
)

_LIB = torch.library.Library("scan_pipeline_ties_test", "DEF")
_LIB.define("optimization_barrier(Tensor[] xs) -> Tensor[]")


@torch.library.impl(_LIB, "optimization_barrier", "CompositeExplicitAutograd")
def _barrier(xs):
  return [x.clone() for x in xs]


@torch.library.register_fake("scan_pipeline_ties_test::optimization_barrier")
def _barrier_fake(xs):
  return [torch.empty_like(x) for x in xs]


if not hasattr(torch.ops.tpu, "_all_gather_dim"):
  # CPU stand-in with TorchTPU's schema (as in test_graph_split.py).
  def _all_gather_dim(
      shard: torch.Tensor, dim: int, group_size: int, group_name: str
  ) -> torch.Tensor:
    return torch.cat([shard] * group_size, dim)

  torch.library.custom_op("tpu::_all_gather_dim", mutates_args=())(
      _all_gather_dim
  ).register_fake(_all_gather_dim)


class _NativeGather(torch.autograd.Function):
  """``tpu::_all_gather_dim`` on one rank; the op has no autograd of its own."""

  @staticmethod
  def forward(ctx, shard):
    return torch.ops.tpu._all_gather_dim(shard, 0, 1, "0")

  @staticmethod
  def backward(ctx, grad):
    return grad


_BARRIER = torch.ops.scan_pipeline_ties_test.optimization_barrier.default
_AG = torch.ops._c10d_functional.all_gather_into_tensor.default
_AG_DIM = torch.ops.tpu._all_gather_dim.default
_SCAN = torch.ops.higher_order.scan
_TANH = torch.ops.aten.tanh.default
_SIN = torch.ops.aten.sin.default
_CLONE = torch.ops.aten.clone.default
_LAYERS = 3
_DIM = 8


def _trace(mode=2, token_gather=False, before_gather=None, native_gather=False):
  """The traced step and its inputs."""

  def body(c, ws):
    a = torch.tanh(c @ ws["a"])
    b = torch.sin(c @ ws["b"])
    a, b = layer_stack._pipeline_barrier_tie(mode, a, b)
    if token_gather:
      shard = b if before_gather is None else before_gather(b)
      if native_gather:
        b = _NativeGather.apply(shard.view(-1)).view_as(b)
      else:
        b = funcol.all_gather_tensor(
            shard.view(-1), 0, dist.group.WORLD
        ).view_as(b)
    return a * b + c, c.new_zeros(())

  def step(h, ws):
    out, _ = scan_with_remat_policy(body, h, ws, frozenset())
    return torch.autograd.grad(out.square().sum(), (h, *ws.values()))

  torch._dynamo.reset()
  torch.manual_seed(0)
  h = torch.randn(4, _DIM, requires_grad=True)
  ws = {
      k: torch.randn(_LAYERS, _DIM, _DIM, requires_grad=True)
      for k in ("a", "b")
  }
  tpu = types.SimpleNamespace(
      ops=types.SimpleNamespace(
          optimization_barrier=torch.ops.scan_pipeline_ties_test.optimization_barrier
      )
  )
  with (
      mock.patch.object(torch, "tpu", tpu, create=True),
      # A plain function: dynamo cannot trace a MagicMock.
      mock.patch.object(layer_stack, "_can_emit_tpu_barrier", lambda t: True),
  ):
    traced = minimal_fx_tracer(step)(h, ws)
  return traced, (h, ws)


def _body(traced, backward):
  """The backward (or forward) scan body."""
  (scan,) = [
      n
      for n in traced.gm.graph.find_nodes(op="call_function", target=_SCAN)
      if bool(n.meta.get("autograd_backward")) == backward
  ]
  return traced.gm.get_submodule(scan.args[0].target)


def _barriers(traced, backward):
  """The barrier nodes of the backward (or forward) scan body."""
  body = _body(traced, backward)
  return body.graph.find_nodes(op="call_function", target=_BARRIER)


def _ancestors(node):
  seen, stack = set(), [node]
  while stack:
    n = stack.pop()
    if n not in seen:
      seen.add(n)
      stack.extend(n.all_input_nodes)
  return seen


def _input_targets(barrier):
  return {x.target for x in barrier.args[0]}


class ScanBackwardPipelineTiesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.assertTrue(apply_scan_reverse_backward_patch())
    dist.init_process_group(
        "gloo", init_method="tcp://localhost:12393", rank=0, world_size=1
    )

  def tearDown(self):
    dist.destroy_process_group()
    super().tearDown()

  def test_drops_only_the_recomputed_forward_tie(self):
    traced, _ = _trace()
    # Before: the backward body recomputes the forward tie and adds the mirror.
    before = _barriers(traced, backward=True)
    self.assertLen(before, 2)
    self.assertEqual(
        sorted(_input_targets(b) == {_TANH, _SIN} for b in before),
        [False, True],
    )

    apply_scan_backward_drop_pipeline_ties(traced.gm)

    (kept,) = _barriers(traced, backward=True)
    self.assertNotEqual(_input_targets(kept), {_TANH, _SIN})
    (forward_tie,) = _barriers(traced, backward=False)
    self.assertEqual(_input_targets(forward_tie), {_TANH, _SIN})

  def test_gradients_are_unchanged(self):
    traced, (h, ws) = _trace()
    expected = run_traced(traced)(h, ws)
    apply_scan_backward_drop_pipeline_ties(traced.gm)
    actual = run_traced(traced)(h, ws)
    for a, e in zip(actual, expected, strict=True):
      torch.testing.assert_close(a, e, rtol=0, atol=0)

  def test_fences_only_the_gathered_tie_input(self):
    traced, _ = _trace(token_gather=True)
    apply_scan_backward_drop_pipeline_ties(traced.gm, fence_gather_inputs=True)

    body = _body(traced, backward=True)
    (fence,) = body.graph.find_nodes(
        op="call_function", target=_optimization_barrier
    )
    # One operand, the recomputed sin; the recomputed gather reads it and no
    # tie joins it to tanh any more.
    (value,) = fence.args
    self.assertEqual(value.target, _SIN)
    gathers = body.graph.find_nodes(op="call_function", target=_AG)
    self.assertTrue(gathers)
    self.assertTrue(all(fence in _ancestors(ag) for ag in gathers))
    (kept,) = _barriers(traced, backward=True)
    self.assertNotEqual(_input_targets(kept), {_TANH, _SIN})

  def test_gradients_are_unchanged_with_fence(self):
    traced, (h, ws) = _trace(token_gather=True)
    expected = run_traced(traced)(h, ws)
    apply_scan_backward_drop_pipeline_ties(traced.gm, fence_gather_inputs=True)
    actual = run_traced(traced)(h, ws)
    for a, e in zip(actual, expected, strict=True):
      torch.testing.assert_close(a, e, rtol=0, atol=0)

  def test_fences_a_cloned_gather_input(self):
    # `.contiguous()` on a non-contiguous shard traces as a clone.
    traced, _ = _trace(token_gather=True, before_gather=torch.clone)
    apply_scan_backward_drop_pipeline_ties(traced.gm, fence_gather_inputs=True)

    body = _body(traced, backward=True)
    (fence,) = body.graph.find_nodes(
        op="call_function", target=_optimization_barrier
    )
    (value,) = fence.args
    self.assertEqual(value.target, _SIN)
    clones = body.graph.find_nodes(op="call_function", target=_CLONE)
    self.assertTrue(any(fence in _ancestors(c) for c in clones))
    gathers = body.graph.find_nodes(op="call_function", target=_AG)
    self.assertTrue(gathers)
    self.assertTrue(all(fence in _ancestors(ag) for ag in gathers))

  def test_fences_a_native_gather_input(self):
    traced, _ = _trace(token_gather=True, native_gather=True)
    apply_scan_backward_drop_pipeline_ties(traced.gm, fence_gather_inputs=True)

    body = _body(traced, backward=True)
    (fence,) = body.graph.find_nodes(
        op="call_function", target=_optimization_barrier
    )
    (value,) = fence.args
    self.assertEqual(value.target, _SIN)
    gathers = body.graph.find_nodes(op="call_function", target=_AG_DIM)
    self.assertTrue(gathers)
    self.assertTrue(all(fence in _ancestors(ag) for ag in gathers))

  def test_keeps_an_untagged_forward_barrier(self):
    # `expert_all_gathers_under_splash` barriers a recomputed forward op with
    # `_optimization_barrier(*values)` and copies its meta: the forward
    # partitioner tag, but no MOE_PIPELINE_TIE.
    traced, _ = _trace()
    body = _body(traced, backward=True)
    (anchor,) = body.graph.find_nodes(op="call_function", target=_TANH)
    with body.graph.inserting_after(anchor):
      barrier = body.graph.call_function(_optimization_barrier, (anchor,))
    with body.graph.inserting_after(barrier):
      fenced = body.graph.call_function(operator.getitem, (barrier, 0))
    barrier.meta = {**anchor.meta, "val": (anchor.meta["val"],)}
    fenced.meta = {**anchor.meta}
    anchor.replace_all_uses_with(fenced, lambda user: user is not barrier)
    self.assertEqual(barrier.meta.get("partitioner_tag"), "is_forward")

    apply_scan_backward_drop_pipeline_ties(traced.gm)

    (kept,) = body.graph.find_nodes(
        op="call_function", target=_optimization_barrier
    )
    self.assertIs(kept, barrier)
    self.assertEqual(kept.args, (anchor,))

  def test_fence_raises_when_a_non_view_op_feeds_the_gather(self):
    traced, _ = _trace(token_gather=True, before_gather=torch.neg)
    with self.assertRaisesRegex(ValueError, "no tied value that feeds"):
      apply_scan_backward_drop_pipeline_ties(
          traced.gm, fence_gather_inputs=True
      )

  def test_fence_raises_without_a_gathered_tie_input(self):
    traced, _ = _trace()
    with self.assertRaisesRegex(ValueError, "no tied value that feeds"):
      apply_scan_backward_drop_pipeline_ties(
          traced.gm, fence_gather_inputs=True
      )

  def test_raises_without_a_pipeline_tie(self):
    traced, _ = _trace(mode=0)
    with self.assertRaisesRegex(ValueError, "no recomputed MoE pipeline tie"):
      apply_scan_backward_drop_pipeline_ties(traced.gm)


if __name__ == "__main__":
  absltest.main()
