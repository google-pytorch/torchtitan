# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The backward pipeline-tie pass on a real traced scan step.

The body ties two forward values with ``layer_stack._pipeline_barrier_tie``
in mode 2 (forward tie + mirrored backward tie). The backward scan body then
holds the recomputed forward tie (on ``tanh``/``sin``) and the mirror tie (on
their gradients). The pass should drop only the recomputed one and keep the
forward body's tie. CPU has no TorchTPU barrier, so a test op that copies its
inputs stands in for ``torch.tpu.ops.optimization_barrier``.
"""

import types
from unittest import mock

from absl.testing import absltest
import torch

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


_BARRIER = torch.ops.scan_pipeline_ties_test.optimization_barrier.default
_SCAN = torch.ops.higher_order.scan
_TANH = torch.ops.aten.tanh.default
_SIN = torch.ops.aten.sin.default
_LAYERS = 3
_DIM = 8


def _trace(mode=2):
  """The traced step and its inputs."""

  def body(c, ws):
    a = torch.tanh(c @ ws["a"])
    b = torch.sin(c @ ws["b"])
    a, b = layer_stack._pipeline_barrier_tie(mode, a, b)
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


def _barriers(traced, backward):
  """The barrier nodes of the backward (or forward) scan body."""
  (scan,) = [
      n
      for n in traced.gm.graph.find_nodes(op="call_function", target=_SCAN)
      if bool(n.meta.get("autograd_backward")) == backward
  ]
  body = traced.gm.get_submodule(scan.args[0].target)
  return body.graph.find_nodes(op="call_function", target=_BARRIER)


def _input_targets(barrier):
  return {x.target for x in barrier.args[0]}


class ScanBackwardPipelineTiesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.assertTrue(apply_scan_reverse_backward_patch())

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

  def test_raises_without_a_pipeline_tie(self):
    traced, _ = _trace(mode=0)
    with self.assertRaisesRegex(ValueError, "no recomputed MoE pipeline tie"):
      apply_scan_backward_drop_pipeline_ties(traced.gm)


if __name__ == "__main__":
  absltest.main()
