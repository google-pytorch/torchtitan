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

"""The backward weight prefetch pass on a real traced scan step.

The body gathers two weights with ``gather_slice`` (the first is read at the
very top of the body, as ``wo`` is in the bf16 DeepSeek backward) and two
activations, the way the MoE token gathers do. The backward scan body
recomputes all of them. The pass should carry both weight gathers one step
ahead and leave the activation gathers in the body, including one of the
layer input, which the backward reads from the forward's saved stack.
"""

import contextlib
from unittest import mock

from absl.testing import absltest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch_tpu._internal.compile.scan import SCAN_REVERSE_ANNOTATION

from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
    run_traced,
)
from torchtitan.experiments.tpu.components import scan_backward_patch
from torchtitan.experiments.tpu.components.scan_backward_patch import (
    apply_scan_reverse_backward_patch,
)
from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_weight_prefetch import (
    apply_scan_backward_weight_prefetch,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    ScanFSDPSpec,
    gather_slice,
)
from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
    scan_with_remat_policy,
)

_AG = torch.ops._c10d_functional.all_gather_into_tensor.default
_MM = torch.ops.aten.mm.default
_SCAN = torch.ops.higher_order.scan
_SUB = torch.ops.aten.sub.Tensor
_CLAMP_MIN = torch.ops.aten.clamp_min.default
_LAYERS = 4
_DIM = 8


def _trace(sharded=True, norm=False, reverse=False, regather=False):
    """The traced step, its inputs, and its backward scan node.

    ``norm`` adds a 1-D weight (a norm scale) gathered in the body.
    ``regather`` adds a weight gathered from the first gathered weight, so the
    two weights share that gather (a gather over two mesh axes). ``reverse``
    traces the backward TPU runs, whose body asks torch_tpu to reverse the
    loop; CPU does not honour that, so that step is for its graph only.
    """
    pg = dist.group.WORLD
    spec = ScanFSDPSpec(
        group_name=pg.group_name,
        group=pg,
        param_dtype=None,
        reduce_dtype=None,
        sharded=sharded,
    )

    def body(c, ws):
        first = gather_slice(ws["first"], spec)
        second = gather_slice(ws["second"], spec)
        h = torch.tanh(c @ first)
        if regather:
            h = h @ funcol.all_gather_tensor(first, 0, pg)
        if norm:
            h = h * gather_slice(ws["norm"], spec)
        # An activation gather (like a token gather): reads the carry.
        h = funcol.all_gather_tensor(h, 0, pg)
        # A gather of the layer input, which the backward reads from the
        # forward's saved stack: loop-invariant, but not a parameter.
        c_all = funcol.all_gather_tensor(c, 0, pg)
        return torch.tanh(h @ second) * c_all, c.new_zeros(())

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
    with (
        mock.patch.object(scan_backward_patch, "_REVERSE_SCAN_DEVICE_TYPE", "cpu")
        if reverse
        else contextlib.nullcontext()
    ):
      traced = minimal_fx_tracer(step)(h, ws)
    (bwd,) = [
        n
        for n in traced.gm.graph.find_nodes(op="call_function", target=_SCAN)
        if n.meta.get("autograd_backward")
    ]
    return traced, (h, ws), bwd


def _ancestors(node):
    seen, stack = set(), [node]
    while stack:
        n = stack.pop()
        if n not in seen:
            seen.add(n)
            stack.extend(n.all_input_nodes)
    return seen


def _body(bwd):
    body_gm = bwd.graph.owning_module.get_submodule(bwd.args[0].target)
    placeholders = body_gm.graph.find_nodes(op="placeholder")
    return body_gm, placeholders, body_gm.graph.find_nodes(
        op="call_function", target=_MM
    )


def _weight_gathers_in_body(bwd):
    """The body's all-gathers of this step's row of a step input (a parameter)."""
    body_gm, placeholders, _ = _body(bwd)
    n_init, additional = len(bwd.args[1]), bwd.args[3]
    outer = dict(zip(placeholders[n_init + 1 :], additional))
    return [
        ag
        for ag in body_gm.graph.find_nodes(op="call_function", target=_AG)
        if ag.args[0].target is torch.ops.aten.squeeze.dim
        and ag.args[0].args[0].target is torch.ops.aten.index_select.default
        and outer[ag.args[0].args[0].args[0]].op == "placeholder"
    ]


class ScanBackwardWeightPrefetchTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.assertTrue(apply_scan_reverse_backward_patch())
    dist.init_process_group(
        "gloo", init_method="tcp://localhost:12391", rank=0, world_size=1
    )

  def tearDown(self):
    dist.destroy_process_group()
    super().tearDown()

  def test_weights_are_carried_and_gathered_one_row_ahead(self):
    traced, _, bwd = _trace()
    # Before: both weights are gathered in the body from this step's row, and
    # the matmuls wait on those gathers.
    before = _weight_gathers_in_body(bwd)
    self.assertLen(before, 2)
    _, _, mms = _body(bwd)
    self.assertTrue(all(any(ag in _ancestors(mm) for ag in before) for mm in mms))
    n_init, n_out = len(bwd.args[1]), len(bwd.meta["val"])

    apply_scan_backward_weight_prefetch(traced.gm)

    body_gm, placeholders, mms = _body(bwd)
    row = placeholders[len(bwd.args[1])]
    carries = [p for p in placeholders if p.name.startswith("prefetched")]
    self.assertLen(carries, 2)
    prefetches = [
        ag
        for ag in body_gm.graph.find_nodes(op="call_function", target=_AG)
        if any(n.target is _SUB for n in _ancestors(ag))
    ]
    self.assertLen(prefetches, 2)
    for ag in prefetches:
      # Reads row - 1, the next row the reverse loop visits ...
      (sub,) = [n for n in _ancestors(ag) if n.target is _SUB]
      self.assertEqual(sub.args, (row, 1))
      # ... and neither feeds nor waits on any of this step's matmuls.
      for mm in mms:
        self.assertNotIn(ag, _ancestors(mm))
        self.assertNotIn(mm, _ancestors(ag))
    # The matmuls read the carried weights.
    self.assertTrue(all(set(carries) & _ancestors(mm) for mm in mms))
    # The gathered rows are the next carries, right after the old carries.
    outputs = body_gm.graph.output_node().args[0]
    for out in outputs[n_init : n_init + 2]:
      self.assertTrue(set(prefetches) & _ancestors(out))
    self.assertLen(bwd.args[1], n_init + 2)
    self.assertLen(bwd.meta["val"], n_out + 2)
    # The activation gather stays in the body.
    activation_gathers = [
        ag
        for ag in body_gm.graph.find_nodes(op="call_function", target=_AG)
        if ag not in prefetches
    ]
    self.assertLen(activation_gathers, 2)

  def test_vector_weight_gathers_stay_in_the_body(self):
    # XLA lowers a 1-D gather to a synchronous all-reduce; carried, it moves
    # from the top of the body to the end. Only the matrix weights are carried.
    traced, _, bwd = _trace(norm=True)
    gathers = _weight_gathers_in_body(bwd)
    self.assertLen(gathers, 3)
    (vector,) = [ag for ag in gathers if ag.meta["val"].dim() == 1]

    apply_scan_backward_weight_prefetch(traced.gm)

    body_gm, placeholders, _ = _body(bwd)
    self.assertLen([p for p in placeholders if p.name.startswith("prefetched")], 2)
    self.assertIn(vector, body_gm.graph.nodes)
    self.assertFalse(any(n.target is _SUB for n in _ancestors(vector)))

  def test_gradients_are_unchanged(self):
    traced, (h, ws), _ = _trace()
    expected = run_traced(traced)(h, ws)
    apply_scan_backward_weight_prefetch(traced.gm)
    actual = run_traced(traced)(h, ws)
    self.assertLen(actual, len(expected))
    for a, e in zip(actual, expected, strict=True):
      torch.testing.assert_close(a, e, rtol=0, atol=0)

  def test_first_gathers_are_not_a_checkpoint_region(self):
    # torch_tpu's step compile gates each backward remat region through one
    # barrier. The first rows' gathers before the loop are not a recompute,
    # so the rewrite must not add a barrier there.
    from torch_tpu._internal.compile.fx_passes import (  # pylint: disable=g-import-not-at-top
        mark_activation_checkpoints,
    )

    traced, _, _ = _trace()
    apply_scan_backward_weight_prefetch(traced.gm)
    mark_activation_checkpoints.apply(traced.gm)
    self.assertEmpty(
        traced.gm.graph.find_nodes(
            op="call_function", target=torch.ops.tpu._optimization_barrier.default
        )
    )

  def test_reverse_annotation_stays_in_the_body(self):
    # The new row - 1 nodes join the reverse loop's body; the gathers copied
    # in front of the loop and the carries the body reads are not part of it.
    traced, _, bwd = _trace(reverse=True)
    outer_before = set(traced.gm.graph.nodes)

    apply_scan_backward_weight_prefetch(traced.gm)

    first_gathers = [n for n in traced.gm.graph.nodes if n not in outer_before]
    self.assertNotEmpty(first_gathers)

    body_gm, placeholders, _ = _body(bwd)
    next_row = body_gm.graph.find_nodes(
        op="call_function", target=_SUB
    ) + body_gm.graph.find_nodes(op="call_function", target=_CLAMP_MIN)
    self.assertLen(next_row, 2)
    for node in next_row:
      self.assertIn(SCAN_REVERSE_ANNOTATION, (node.meta.get("custom") or {}))
    carries = [p for p in placeholders if p.name.startswith("prefetched")]
    self.assertLen(carries, 2)
    for node in (*carries, *first_gathers):
      self.assertNotIn(SCAN_REVERSE_ANNOTATION, (node.meta.get("custom") or {}))

  def test_skips_a_loop_that_does_not_visit_rows_backwards(self):
    # Ascending index without the reverse key, or descending with it: the
    # loop visits rows 0, ..., L-1 and the carried weight would be another
    # layer's.
    for reverse in (True, False):
      with self.subTest(reverse=reverse):
        traced, _, bwd = _trace(reverse=reverse)
        body_gm, placeholders, _ = _body(bwd)
        for node in body_gm.graph.nodes:
          custom = node.meta.setdefault("custom", {})
          if reverse:
            custom.pop(SCAN_REVERSE_ANNOTATION, None)
          else:
            custom[SCAN_REVERSE_ANNOTATION] = True
        n_init = len(bwd.args[1])

        with self.assertRaisesRegex(ValueError, "no backward scan"):
          apply_scan_backward_weight_prefetch(traced.gm)

        self.assertLen(bwd.args[1], n_init)
        self.assertEqual(body_gm.graph.find_nodes(op="placeholder"), placeholders)
        self.assertLen(_weight_gathers_in_body(bwd), 2)

  def test_a_shared_gather_is_copied_once(self):
    # Both weights' chains hold the first weight's gather. It is copied once
    # in front of the loop and once at the end of the body, not per chain.
    traced, _, bwd = _trace(regather=True)
    body_gm, _, _ = _body(bwd)
    gathers = body_gm.graph.find_nodes(op="call_function", target=_AG)
    # first, regathered first, second, and the two activation gathers.
    self.assertLen(gathers, 5)
    outer_before = set(traced.gm.graph.nodes)

    apply_scan_backward_weight_prefetch(traced.gm)

    body_gm, placeholders, _ = _body(bwd)
    self.assertLen([p for p in placeholders if p.name.startswith("prefetched")], 3)
    first_gathers = [
        n
        for n in traced.gm.graph.find_nodes(op="call_function", target=_AG)
        if n not in outer_before
    ]
    prefetches = [
        ag
        for ag in body_gm.graph.find_nodes(op="call_function", target=_AG)
        if any(n.target is _SUB for n in _ancestors(ag))
    ]
    self.assertLen(first_gathers, 3)
    self.assertLen(prefetches, 3)

  def test_skips_a_body_shared_by_two_scans(self):
    # New carries for one scan only would leave the other scan passing too
    # few inputs to the shared body.
    traced, _, bwd = _trace()
    with traced.gm.graph.inserting_after(bwd):
      twin = traced.gm.graph.node_copy(bwd)
    body_gm, placeholders, _ = _body(bwd)
    n_init = len(bwd.args[1])

    with self.assertRaisesRegex(ValueError, "no backward scan"):
      apply_scan_backward_weight_prefetch(traced.gm)

    for scan in (bwd, twin):
      self.assertLen(scan.args[1], n_init)
    self.assertEqual(body_gm.graph.find_nodes(op="placeholder"), placeholders)
    self.assertLen(_weight_gathers_in_body(bwd), 2)

  def test_raises_without_a_weight_gather(self):
    # Unsharded weights: the body has only the activation gather.
    traced, _, bwd = _trace(sharded=False)
    self.assertEmpty(_weight_gathers_in_body(bwd))
    with self.assertRaisesRegex(ValueError, "no backward scan"):
      apply_scan_backward_weight_prefetch(traced.gm)


if __name__ == "__main__":
  absltest.main()
