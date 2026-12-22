"""The opt-in async pair filter of the max-async-overlap pass.

``AsyncPairFilter`` / ``select_async_starts`` pick which async collectives the
pass moves; ``reschedule(moved_starts=..., move_dones=...)`` leaves the rest in
XLA's positions. Synthetic schedules; no HLO is built.
"""

import logging
from unittest import mock

from absl.testing import absltest

from torchtitan.experiments.tpu.graph_trainer.config import (
    TpuGraphTrainerCompileConfig,
)
from torchtitan.experiments.tpu.graph_trainer.mlir_passes import (
    max_async_overlap_transform as mao,
)


def _graph(queues=None, glue=None):
  """p, x0, s0, s1, d0, d1, x1, x2, root.

  ``s0``/``s1`` read only the parameter, so they can be hoisted above ``x0``;
  ``d0``/``d1`` are read only by ``x2``, so they can sink below ``x1``.
  """
  order = ["p", "x0", "s0", "s1", "d0", "d1", "x1", "x2", "root"]
  opcodes = {
      "p": "kParameter",
      "x0": "kFusion",
      "s0": "kAsyncStart",
      "s1": "kAsyncStart",
      "d0": "kAsyncDone",
      "d1": "kAsyncDone",
      "x1": "kFusion",
      "x2": "kFusion",
      "root": "kTuple",
  }
  operands = {
      "x0": ["p"],
      "s0": ["p"],
      "s1": ["p"],
      "d0": ["s0"],
      "d1": ["s1"],
      "x1": ["x0"],
      "x2": ["x1", "d0", "d1"],
      "root": ["x2"],
  }
  return mao.make_schedule_graph(
      order=order,
      opcodes=opcodes,
      operands=operands,
      queues=queues if queues is not None else {"s0": "sc:0", "s1": "sc:1"},
      glue=glue,
  )


class AsyncPairFilterTest(absltest.TestCase):

  def test_parse(self):
    self.assertIsNone(mao.AsyncPairFilter.parse(None))
    self.assertIsNone(mao.AsyncPairFilter.parse(" , "))
    self.assertEqual(
        mao.AsyncPairFilter.parse("core=0, host:h2d").tokens,
        ("core=0", "host:h2d"),
    )
    with self.assertRaisesRegex(ValueError, "core="):
      mao.AsyncPairFilter.parse("core=sc0")

  def test_core_tokens_match_exact_core_sets(self):
    sc0 = 'backend_config={"sparse_core_config":{"core_ids": [0]}}'
    sc0_json = 'backend_config={"sparse_core_config":{"core_ids":["0"]}}'
    sc1 = 'backend_config={"sparse_core_config":{"core_ids": [1]}}'
    both = 'backend_config={"sparse_core_config":{"core_ids": [0, 1]}}'
    only0 = mao.AsyncPairFilter.parse("core=0")
    only1 = mao.AsyncPairFilter.parse("core=1")
    mutable = mao.AsyncPairFilter.parse("core=0+1")
    self.assertTrue(only0.matches("sc:0", sc0))
    self.assertTrue(only0.matches(None, sc0_json))
    self.assertFalse(only0.matches("sc:1", sc1))
    self.assertFalse(only0.matches("sc:0, 1", both))
    self.assertFalse(only0.matches(None, "no core ids"))
    self.assertTrue(only1.matches("sc:1", sc1))
    self.assertFalse(only1.matches("sc:0", sc0))
    self.assertTrue(mutable.matches("sc:0, 1", both))
    self.assertFalse(mutable.matches("sc:0", sc0))

  def test_substring_tokens_match_queue_or_text(self):
    f = mao.AsyncPairFilter.parse("host:h2d,tt_sc0_")
    self.assertTrue(f.matches("host:h2d", ""))
    self.assertTrue(f.matches(None, "calls=%tt_sc0_ag_3.clone"))
    self.assertFalse(f.matches("host:d2h", "calls=%tt_sc1_ag_3"))

  def test_selection_widens_to_queue_and_glue(self):
    order = ["p", "a", "b", "c", "r", "s", "da", "db", "dc", "dr", "ds", "root"]
    opcodes = {n: "kAsyncStart" for n in ("a", "b", "c", "r", "s")}
    opcodes.update({n: "kAsyncDone" for n in ("da", "db", "dc", "dr", "ds")})
    opcodes.update({"p": "kParameter", "root": "kTuple"})
    operands = {
        "a": ["p"], "b": ["p"], "c": ["p"], "r": ["p"], "s": ["p"],
        "da": ["a"], "db": ["b"], "dc": ["c"], "dr": ["r"], "ds": ["s"],
        "root": ["da", "db", "dc", "dr", "ds"],
    }
    graph = mao.make_schedule_graph(
        order=order,
        opcodes=opcodes,
        operands=operands,
        queues={
            "a": "t:0", "b": "t:0", "c": "t:1",
            "r": "dcn:recv", "s": "dcn:send",
        },
        glue={"r": "s"},
    )
    texts = {"a": "calls=%tt_sc0_ag_0", "b": "", "c": "", "r": "", "s": ""}
    # `b` shares `a`'s queue.
    self.assertEqual(
        mao.select_async_starts(
            graph, texts, mao.AsyncPairFilter.parse("tt_sc0_")
        ),
        {"a", "b"},
    )
    # The recv is glued to the send.
    self.assertEqual(
        mao.select_async_starts(
            graph, texts, mao.AsyncPairFilter.parse("dcn:send")
        ),
        {"r", "s"},
    )
    self.assertEqual(
        mao.select_async_starts(graph, texts, mao.AsyncPairFilter.parse("t:1")),
        {"c"},
    )


class RescheduleFilterTest(absltest.TestCase):

  def _check(self, graph, result):
    mao.validate_order(graph, result.order)
    return {name: i for i, name in enumerate(result.order)}

  def test_default_moves_every_pair(self):
    graph = _graph()
    result = mao.reschedule(graph)
    pos = self._check(graph, result)
    for start in ("s0", "s1"):
      self.assertLess(pos[start], pos["x0"])
    for done in ("d0", "d1"):
      self.assertGreater(pos[done], pos["x1"])
    self.assertEqual(result.skipped_pairs, ())
    self.assertLen(result.pairs, 2)

  def test_unselected_pairs_keep_their_positions(self):
    graph = _graph()
    result = mao.reschedule(graph, moved_starts={"s0"})
    pos = self._check(graph, result)
    self.assertLess(pos["s0"], pos["x0"])
    self.assertGreater(pos["d0"], pos["x1"])
    # s1/d1 stay between x0 and x1, where XLA put them.
    self.assertGreater(pos["s1"], pos["x0"])
    self.assertLess(pos["d1"], pos["x1"])
    self.assertEqual(
        [p.start for p in result.pairs], ["s0"]
    )
    self.assertEqual(
        [p.start for p in result.skipped_pairs], ["s1"]
    )

  def test_starts_only(self):
    graph = _graph()
    result = mao.reschedule(graph, move_dones=False)
    pos = self._check(graph, result)
    for start in ("s0", "s1"):
      self.assertLess(pos[start], pos["x0"])
    for done in ("d0", "d1"):
      self.assertLess(pos[done], pos["x1"])
    self.assertEqual(result.done_bubble_order, ())

  def test_starts_only_keeps_queue_fifo(self):
    # Both on one queue: hoisted, they still issue in their completion order.
    graph = _graph(queues={"s0": "sc:0", "s1": "sc:0"})
    result = mao.reschedule(graph, move_dones=False)
    pos = self._check(graph, result)
    self.assertLess(pos["s0"], pos["s1"])
    self.assertLess(pos["s1"], pos["x0"])
    self.assertEqual(
        mao.fifo_violations(
            result.order, result.pairs, lambda p: graph.queues.get(p.start)
        ),
        [],
    )


class PostSchedPassFilterTest(absltest.TestCase):

  def _transform(self, **compile_fields):
    # pylint: disable=g-import-not-at-top
    import jax.extend.xla as jex_xla
    from torchtitan.experiments.tpu.graph_trainer.mlir_passes import post_sched_pass
    # pylint: enable=g-import-not-at-top

    compile_config = TpuGraphTrainerCompileConfig(
        max_async_overlap=True, **compile_fields
    )
    with mock.patch.object(
        jex_xla, "register_hlo_module_transformation"
    ) as register:
      post_sched_pass.maybe_register(compile_config)
    transform = register.call_args.args[0]
    module = mock.Mock()
    module.name = "tt_jit_step"
    result = mock.Mock(pairs=(mock.Mock(),) * 3, skipped_pairs=(mock.Mock(),))
    with mock.patch(
        "jax._src.lib.hlo.HloModule.from_serialized_hlo_module_proto",
        return_value=module,
    ), mock.patch.object(
        mao, "async_issuing_body_names", return_value={"body"}
    ), mock.patch.object(
        mao, "transform_module", return_value=[("body", None, result)]
    ) as transform_module, mock.patch.object(
        mao, "restamp_send_recv_aggregation", return_value=b"rescheduled"
    ), self.assertLogs(
        "torchtitan.experiments.tpu.graph_trainer.mlir_passes.post_sched_pass",
        level=logging.INFO,
    ) as logs:
      self.assertEqual(transform(b""), b"rescheduled")
    return transform_module, logs.output

  def test_unset_calls_the_pass_unfiltered(self):
    transform_module, _ = self._transform()
    self.assertEqual(transform_module.call_args.kwargs, {})

  def test_queues_and_starts_only(self):
    transform_module, logs = self._transform(
        max_async_overlap_queues=("core=0",), max_async_overlap_move_dones=False
    )
    kwargs = transform_module.call_args.kwargs
    self.assertEqual(kwargs["pair_filter"].tokens, ("core=0",))
    self.assertFalse(kwargs["move_dones"])
    self.assertTrue(
        any("moved 3 async pairs, kept 1 in place" in line for line in logs),
        logs,
    )


if __name__ == "__main__":
  absltest.main()
