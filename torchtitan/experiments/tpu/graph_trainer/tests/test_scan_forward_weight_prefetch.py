# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The forward weight prefetch pass on a real traced scan step.

The body gathers two weights with ``gather_slice`` (cast to bf16 first, as the
recipe's param dtype does) and one activation. The pass should carry both
weight gathers one step ahead, scan over a row index instead of the stacks,
and leave the activation gather in the body.
"""

import typing

from absl.testing import absltest
import torch
from torch import fx
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol

from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
    run_traced,
)
from torchtitan.experiments.tpu.components.scan_backward_patch import (
    apply_scan_reverse_backward_patch,
)
from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_weight_prefetch import (
    apply_scan_backward_weight_prefetch,
)
from torchtitan.experiments.tpu.graph_trainer.config import (
    ScanForwardPrefetchMode,
)
from torchtitan.experiments.tpu.graph_trainer.passes.scan_forward_weight_prefetch import (
    FORWARD_PREFETCH_MODES,
    apply_scan_forward_weight_prefetch,
    select_forward_prefetch_gathers,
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
_ADD = torch.ops.aten.add.Tensor
_LAYERS = 4
_DIM = 8


def _trace(sharded=True, norm=False):
    """The traced step, its inputs, and its forward scan node.

    ``norm`` adds a 1-D weight (a norm scale) gathered in the body.
    """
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

  def test_raises_without_a_weight_gather(self):
    traced, _, _ = _trace(sharded=False)
    with self.assertRaisesRegex(ValueError, "no forward scan"):
      apply_scan_forward_weight_prefetch(traced.gm)

  def test_prefetch_mode_keeps_values(self):
    traced, (h, ws), fwd = _trace()
    expected = run_traced(traced)(h, ws)
    # No expert (3-D) weights: p0_dense keeps both 2-D weight gathers.
    apply_scan_forward_weight_prefetch(traced.gm, mode="p0_dense")
    _, placeholders = _body(fwd)
    self.assertLen([p for p in placeholders if p.name.startswith("prefetched")], 2)
    actual = run_traced(traced)(h, ws)
    for a, e in zip(actual, expected, strict=True):
      torch.testing.assert_close(a, e, rtol=0, atol=0)

  def test_prefetch_mode_raises(self):
    traced, _, _ = _trace()
    with self.assertRaisesRegex(ValueError, "scan_forward_weight_prefetch_mode"):
      apply_scan_forward_weight_prefetch(traced.gm, mode="plast")
    # Selecting nothing (no expert weights) leaves no scan to rewrite.
    traced, _, _ = _trace()
    with self.assertRaisesRegex(ValueError, "no forward scan"):
      apply_scan_forward_weight_prefetch(traced.gm, mode="experts")


class SelectForwardPrefetchGathersTest(absltest.TestCase):
  """The period-position filter on a synthetic gather list, in graph order."""

  def _select(self, mode):
    # A forward body of a period-2 stack: position 0 runs first (dense, then
    # its two expert weights), then position 1.
    graph = fx.Graph()
    nodes = []
    for name, ndim in (
        ("d0", 2), ("e0a", 3), ("e0b", 3), ("d1", 2), ("e1a", 3), ("e1b", 3),
    ):
      node = graph.placeholder(name)
      node.meta["val"] = torch.empty((2,) * ndim)
      nodes.append(node)
    weights, _ = select_forward_prefetch_gathers(
        graph, nodes, [[n] for n in nodes], mode
    )
    return [w.name for w in weights]

  def test_modes(self):
    self.assertEqual(
        self._select("all"), ["d0", "e0a", "e0b", "d1", "e1a", "e1b"]
    )
    self.assertEqual(self._select("experts"), ["e0a", "e0b", "e1a", "e1b"])
    self.assertEqual(self._select("p0"), ["d0", "e0a", "e0b"])
    self.assertEqual(self._select("p0_experts"), ["e0a", "e0b"])
    self.assertEqual(self._select("p0_dense"), ["d0"])

  def test_config_literal_lists_every_mode(self):
    self.assertEqual(
        typing.get_args(ScanForwardPrefetchMode),
        tuple(FORWARD_PREFETCH_MODES),
    )


if __name__ == "__main__":
  absltest.main()
