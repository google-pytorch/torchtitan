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

from absl.testing import absltest
import torch
from torch import fx
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol

from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
    run_traced,
)
from torchtitan.experiments.tpu.components.remat_regions import (
    LAYER_OUTPUT,
    annotate_region,
)
from torchtitan.experiments.tpu.components.scan_backward_patch import (
    apply_scan_reverse_backward_patch,
)
from torchtitan.experiments.tpu.graph_trainer.passes.bucket_all_gathers import (
    apply_scan_all_gather_bucketing_pass,
)
from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_weight_prefetch import (
    _select_backward_prefetch_gathers,
    apply_scan_backward_weight_prefetch,
    is_step_input,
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


def _trace(sharded=True, norm=False):
    """The traced step, its inputs, and its backward scan node.

    ``norm`` adds a 1-D weight (a norm scale) gathered in the body.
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
    traced = minimal_fx_tracer(step)(h, ws)
    (bwd,) = [
        n
        for n in traced.gm.graph.find_nodes(op="call_function", target=_SCAN)
        if n.meta.get("autograd_backward")
    ]
    return traced, (h, ws), bwd


def _trace_periodic():
    """A period-2 traced scan with distinct dense + fused w13/w2 per sublayer.

    Saves ``LAYER_OUTPUT`` between position 0 and position 1 so the backward
    scan runs position 1 (``plast``) first and position 0 second, matching
    periodic hybrid recipes (e.g. Qwen3.5). Position 1's expert hidden dim
    ``f1=6`` differs from position 0's ``f0=5`` so tests can assert exact
    carried shapes.
    """
    pg = dist.group.WORLD
    spec = ScanFSDPSpec(
        group_name=pg.group_name,
        group=pg,
        param_dtype=None,
        reduce_dtype=None,
        sharded=True,
    )

    def _sublayer(h, dense, norm, w13, w2):
        h = torch.tanh(h @ gather_slice(dense, spec))
        h = h * gather_slice(norm, spec)
        w13_g = gather_slice(w13, spec)  # [E, D, 2*F]
        w2_g = gather_slice(w2, spec)  # [E, F, D]
        gate, up = (h @ w13_g.sum(0)).chunk(2, dim=-1)
        return h + (torch.nn.functional.silu(gate) * up) @ w2_g.sum(0)

    def body(c, ws):
        h = _sublayer(c, ws["d0"], ws["n0"], ws["w13_0"], ws["w2_0"])
        with annotate_region(LAYER_OUTPUT):
            h = h.clone()
        h = _sublayer(h, ws["d1"], ws["n1"], ws["w13_1"], ws["w2_1"])
        return h, c.new_zeros(())

    def step(h, ws):
        out, _ = scan_with_remat_policy(
            body, h, ws, frozenset({LAYER_OUTPUT})
        )
        return torch.autograd.grad(out.square().sum(), (h, *ws.values()))

    torch._dynamo.reset()
    torch.manual_seed(0)
    h = torch.randn(4, _DIM, requires_grad=True)
    ws = {
        "d0": torch.randn(_LAYERS, _DIM, _DIM, requires_grad=True),
        "n0": torch.randn(_LAYERS, _DIM, requires_grad=True),
        "w13_0": torch.randn(_LAYERS, 2, _DIM, 10, requires_grad=True),
        "w2_0": torch.randn(_LAYERS, 2, 5, _DIM, requires_grad=True),
        "d1": torch.randn(_LAYERS, _DIM, _DIM, requires_grad=True),
        "n1": torch.randn(_LAYERS, _DIM, requires_grad=True),
        "w13_1": torch.randn(_LAYERS, 2, _DIM, 12, requires_grad=True),
        "w2_1": torch.randn(_LAYERS, 2, 6, _DIM, requires_grad=True),
    }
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

  def test_periodic_modes_select_expected_shapes_and_keep_gradients(self):
    cases = (
        ("all", [(8, 8), (2, 8, 12), (2, 6, 8), (8, 8), (2, 8, 10), (2, 5, 8)]),
        ("plast", [(8, 8), (2, 8, 12), (2, 6, 8)]),
        ("plast_dense", [(8, 8)]),
        ("plast_experts", [(2, 8, 12), (2, 6, 8)]),
        ("plast_w13", [(2, 8, 12)]),
    )
    for mode, expected_shapes in cases:
      with self.subTest(mode=mode):
        traced, (h, ws), bwd = _trace_periodic()
        expected = run_traced(traced)(h, ws)

        apply_scan_backward_weight_prefetch(traced.gm, mode=mode)

        _, placeholders, _ = _body(bwd)
        carries = [p for p in placeholders if p.name.startswith("prefetched")]
        actual_shapes = sorted(tuple(p.meta["val"].shape) for p in carries)
        self.assertEqual(actual_shapes, sorted(expected_shapes))

        actual = run_traced(traced)(h, ws)
        self.assertLen(actual, len(expected))
        for a, e in zip(actual, expected, strict=True):
          torch.testing.assert_close(a, e, rtol=0, atol=0)

  def test_bucketed_weight_gathers_prefetched_and_preserve_gradients(self):
    # Bundle dense + 1-D norm weights into a single bucketed small-weight AG
    # (max_output_bytes=512 catches 8x8 f32=256B and 8 f32=32B, leaving the
    # 3-D expert weights >= 320B/480B unbucketed when threshold is 300B).
    for mode, expected_n_carries in (
        ("bucketed", 1),
        ("plast_dense", 1),
        ("plast", 3),
        ("plast_experts", 2),
        ("plast_w13", 1),
        ("all", 5),
    ):
      with self.subTest(mode=mode):
        traced, (h, ws), bwd = _trace_periodic()
        expected = run_traced(traced)(h, ws)
        apply_scan_all_gather_bucketing_pass(traced.gm, max_output_bytes=300)

        apply_scan_backward_weight_prefetch(traced.gm, mode=mode)

        _, placeholders, _ = _body(bwd)
        carries = [p for p in placeholders if p.name.startswith("prefetched")]
        self.assertLen(carries, expected_n_carries)
        if mode == "bucketed":
          # Bucketed AG has shape [group_size * rows, 1024] (2-D).
          self.assertEqual(carries[0].meta["val"].dim(), 2)
          self.assertEqual(carries[0].meta["val"].shape[1], 1024)
        elif mode == "plast_w13":
          self.assertEqual(tuple(carries[0].meta["val"].shape), (2, 8, 12))

        actual = run_traced(traced)(h, ws)
        for a, e in zip(actual, expected, strict=True):
          torch.testing.assert_close(a, e, rtol=0, atol=0)

  def test_bucketed_first_gather_is_not_a_checkpoint_region(self):
    from torch_tpu._internal.compile.fx_passes import (  # pylint: disable=g-import-not-at-top
        mark_activation_checkpoints,
    )

    traced, _, _ = _trace_periodic()
    apply_scan_all_gather_bucketing_pass(traced.gm, max_output_bytes=300)
    apply_scan_backward_weight_prefetch(traced.gm, mode="bucketed")
    mark_activation_checkpoints.apply(traced.gm)
    self.assertEmpty(
        traced.gm.graph.find_nodes(
            op="call_function", target=torch.ops.tpu._optimization_barrier.default
        )
    )

  def test_mode_errors(self):
    traced, _, _ = _trace()
    with self.assertRaisesRegex(
        ValueError, "scan_backward_weight_prefetch_mode"
    ):
      apply_scan_backward_weight_prefetch(traced.gm, mode="bogus")

    # No 3-D experts in `_trace()` -> plast_w13 / plast_experts fail cleanly.
    for mode in ("plast_w13", "plast_experts", "bucketed"):
      with self.subTest(mode=mode):
        traced, _, _ = _trace()
        with self.assertRaisesRegex(ValueError, f"mode={mode!r}"):
          apply_scan_backward_weight_prefetch(traced.gm, mode=mode)


class SelectBackwardPrefetchGathersTest(absltest.TestCase):
  """Unit tests for `_select_backward_prefetch_gathers` and `is_step_input`."""

  def _make_graph(self, specs):
    """Builds a synthetic graph of candidate gathers.

    ``specs`` is a list of ``(name, shape, is_bucketed)``.
    """
    graph = fx.Graph()
    nodes = []
    chains = []
    for name, shape, is_bucketed in specs:
      p = graph.placeholder(f"{name}_in")
      p.meta["val"] = torch.empty(shape)
      if is_bucketed:
        cat = graph.create_node(
            "call_function",
            torch.ops.aten.cat.default,
            args=([p], 0),
            name=name,
        )
        cat.meta["val"] = torch.empty(shape)
        nodes.append(cat)
        chains.append([cat])
      else:
        nodes.append(p)
        chains.append([p])
    return graph, nodes, chains

  def _select(self, specs, mode):
    graph, nodes, chains = self._make_graph(specs)
    kept_w, kept_c = _select_backward_prefetch_gathers(
        graph, nodes, chains, mode
    )
    self.assertLen(kept_c, len(kept_w))
    return [w.name.removesuffix("_in") for w in kept_w]

  def test_modes_with_w13_first_and_w2_first(self):
    # w2 before w13 in position 1 (matches Qwen3.5 bwd trace order).
    specs_w2_first = [
        ("bucket", (32, 1024), True),
        ("wq_p1", (16, 8), False),
        ("wo_p1", (8, 16), False),
        ("w2_p1", (4, 6, 8), False),
        ("w13_p1", (4, 8, 12), False),
        ("wq_p0", (16, 8), False),
        ("w2_p0", (4, 6, 8), False),
        ("w13_p0", (4, 8, 12), False),
    ]
    self.assertEqual(
        self._select(specs_w2_first, "all"),
        [
            "bucket",
            "wq_p1",
            "wo_p1",
            "w2_p1",
            "w13_p1",
            "wq_p0",
            "w2_p0",
            "w13_p0",
        ],
    )
    self.assertEqual(self._select(specs_w2_first, "bucketed"), ["bucket"])
    self.assertEqual(
        self._select(specs_w2_first, "plast"),
        ["bucket", "wq_p1", "wo_p1", "w2_p1", "w13_p1"],
    )
    self.assertEqual(
        self._select(specs_w2_first, "plast_dense"),
        ["bucket", "wq_p1", "wo_p1"],
    )
    self.assertEqual(
        self._select(specs_w2_first, "plast_experts"),
        ["w2_p1", "w13_p1"],
    )
    self.assertEqual(self._select(specs_w2_first, "plast_w13"), ["w13_p1"])

    # w13 before w2 in position 1: plast_w13 still picks w13_p1.
    specs_w13_first = [
        ("wq_p1", (16, 8), False),
        ("w13_p1", (4, 8, 12), False),
        ("w2_p1", (4, 6, 8), False),
        ("wq_p0", (16, 8), False),
        ("w13_p0", (4, 8, 12), False),
        ("w2_p0", (4, 6, 8), False),
    ]
    self.assertEqual(self._select(specs_w13_first, "plast_w13"), ["w13_p1"])
    self.assertEqual(
        self._select(specs_w13_first, "plast_experts"), ["w13_p1", "w2_p1"]
    )
    self.assertEqual(
        self._select(specs_w13_first, "plast"), ["wq_p1", "w13_p1", "w2_p1"]
    )

  def test_plast_w13_tie_breaks_by_earliest_graph_order(self):
    specs = [
        ("e1_first", (4, 8, 8), False),
        ("e1_second", (4, 8, 8), False),
        ("e0_first", (4, 8, 8), False),
    ]
    self.assertEqual(self._select(specs, "plast_w13"), ["e1_first"])

  def test_bucketed_anchored_late_still_included_in_plast_and_plast_dense(self):
    specs = [
        ("wq_p1", (16, 8), False),
        ("w13_p1", (4, 8, 12), False),
        ("w2_p1", (4, 6, 8), False),
        ("wq_p0", (16, 8), False),
        ("late_bucket", (32, 1024), True),
    ]
    self.assertEqual(self._select(specs, "bucketed"), ["late_bucket"])
    self.assertEqual(
        self._select(specs, "plast_dense"), ["wq_p1", "late_bucket"]
    )
    self.assertEqual(
        self._select(specs, "plast"),
        ["wq_p1", "w13_p1", "w2_p1", "late_bucket"],
    )

  def test_is_step_input_handles_cat_node(self):
    graph = fx.Graph()
    a = graph.placeholder("a")
    b = graph.placeholder("b")
    cat = graph.call_function(torch.ops.aten.cat.default, ([a, b], 0))
    self.assertFalse(is_step_input(cat))


if __name__ == "__main__":
  absltest.main()
