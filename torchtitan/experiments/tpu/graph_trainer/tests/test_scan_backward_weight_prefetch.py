# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The backward weight prefetch pass on a real traced scan step.

The body gathers two weights with ``gather_slice`` (the first is read at the
very top of the body, as ``wo`` is in the bf16 DeepSeek backward) and two
activations, the way the MoE token gathers do. The backward scan body
recomputes all of them. The pass should carry both weight gathers one step
ahead and leave the activation gathers in the body, including one of the
layer input, which the backward reads from the forward's saved stack.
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
from torchtitan.experiments.tpu.graph_trainer.config import (
    ScanBackwardPrefetchMode,
)
from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_weight_prefetch import (
    BACKWARD_PREFETCH_MODES,
    apply_scan_backward_weight_prefetch,
    select_backward_prefetch_gathers,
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
_LAYERS = 4
_DIM = 8


def _trace(sharded=True, norm=False, experts=False):
    """The traced step, its inputs, and its backward scan node.

    ``norm`` adds a 1-D weight (a norm scale) gathered in the body, and
    ``experts`` a 3-D one (a routed-expert stack).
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
        if norm:
            h = h * gather_slice(ws["norm"], spec)
        if experts:
            h = h @ gather_slice(ws["experts"], spec).sum(0)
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
    if experts:
        ws["experts"] = torch.randn(_LAYERS, 2, _DIM, _DIM, requires_grad=True)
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

  def test_raises_without_a_weight_gather(self):
    # Unsharded weights: the body has only the activation gather.
    traced, _, bwd = _trace(sharded=False)
    self.assertEmpty(_weight_gathers_in_body(bwd))
    with self.assertRaisesRegex(ValueError, "no backward scan"):
      apply_scan_backward_weight_prefetch(traced.gm)

  def test_prefetch_mode_keeps_values(self):
    for mode, experts, n_carried in (
        ("all", True, 3),
        ("experts", True, 1),
        ("p0_experts", True, 1),
        ("plast_experts", True, 1),
        ("plast", False, 2),
        ("p0_dense", False, 2),
    ):
      with self.subTest(mode=mode):
        traced, (h, ws), bwd = _trace(experts=experts)
        expected = run_traced(traced)(h, ws)
        apply_scan_backward_weight_prefetch(traced.gm, mode=mode)
        _, placeholders, _ = _body(bwd)
        carries = [p for p in placeholders if p.name.startswith("prefetched")]
        self.assertLen(carries, n_carried)
        if mode.endswith("experts"):
          self.assertEqual(carries[0].meta["val"].dim(), 3)
        actual = run_traced(traced)(h, ws)
        for a, e in zip(actual, expected, strict=True):
          torch.testing.assert_close(a, e, rtol=0, atol=0)

  def test_prefetch_mode_raises(self):
    traced, _, _ = _trace()
    with self.assertRaisesRegex(
        ValueError, "scan_backward_weight_prefetch_mode"
    ):
      apply_scan_backward_weight_prefetch(traced.gm, mode="bogus")
    # Selecting nothing (no expert weights) leaves no scan to rewrite.
    traced, _, _ = _trace()
    with self.assertRaisesRegex(ValueError, "no backward scan"):
      apply_scan_backward_weight_prefetch(traced.gm, mode="experts")


class SelectBackwardPrefetchGathersTest(absltest.TestCase):
  """The period-position filter on a synthetic gather list, in graph order."""

  def _gathers(self):
    # A reverse-scan body of a period-2 stack: position 1 runs first (its
    # dense weights, then its two expert weights), then position 0 (dense,
    # experts, and a dense weight read after them).
    graph = fx.Graph()
    names_and_ndims = (
        ("d1", 2), ("e1a", 3), ("e1b", 3),
        ("d0", 2), ("e0a", 3), ("e0b", 3), ("d0_tail", 2),
    )
    nodes = []
    for name, ndim in names_and_ndims:
      node = graph.placeholder(name)
      node.meta["val"] = torch.empty((2,) * ndim)
      nodes.append(node)
    return graph, nodes

  def _select(self, mode):
    graph, nodes = self._gathers()
    chains = [[n] for n in nodes]
    weights, kept_chains = select_backward_prefetch_gathers(
        graph, nodes, chains, mode
    )
    self.assertEqual(kept_chains, [[w] for w in weights])
    return [w.name for w in weights]

  def test_modes(self):
    self.assertEqual(
        self._select("all"),
        ["d1", "e1a", "e1b", "d0", "e0a", "e0b", "d0_tail"],
    )
    self.assertEqual(self._select("experts"), ["e1a", "e1b", "e0a", "e0b"])
    self.assertEqual(self._select("plast"), ["d1", "e1a", "e1b"])
    self.assertEqual(self._select("plast_experts"), ["e1a", "e1b"])
    self.assertEqual(self._select("plast_dense"), ["d1"])
    self.assertEqual(self._select("p0"), ["d0", "e0a", "e0b", "d0_tail"])
    self.assertEqual(self._select("p0_experts"), ["e0a", "e0b"])
    self.assertEqual(self._select("p0_dense"), ["d0", "d0_tail"])
    with self.assertRaisesRegex(
        ValueError, "scan_backward_weight_prefetch_mode"
    ):
      self._select("p1")

  def test_config_literal_lists_every_mode(self):
    self.assertEqual(
        typing.get_args(ScanBackwardPrefetchMode),
        tuple(BACKWARD_PREFETCH_MODES),
    )


if __name__ == "__main__":
  absltest.main()
