from unittest import mock

from absl.testing import absltest
from jax._src.lib import hlo as _hlo
import jax.extend.xla as jex_xla

from torchtitan.experiments.tpu.graph_trainer.config import (
    TpuGraphTrainerCompileConfig,
)
from torchtitan.experiments.tpu.graph_trainer.mlir_passes import (
    max_async_overlap_transform as mao,
)
from torchtitan.experiments.tpu.graph_trainer.mlir_passes import post_sched_pass


class MaybeRegisterTest(absltest.TestCase):

  def _register(self, **compile_fields):
    compile_config = TpuGraphTrainerCompileConfig(**compile_fields)
    with mock.patch.object(
        jex_xla, "register_hlo_module_transformation"
    ) as register:
      post_sched_pass.maybe_register(compile_config)
    return register

  def test_off_by_default(self):
    register = self._register()
    register.assert_not_called()

  def test_on_registers_post_scheduler_transform_for_tpu(self):
    register = self._register(max_async_overlap=True)
    register.assert_called_once()
    kwargs = register.call_args.kwargs
    self.assertEqual(kwargs["stage"], jex_xla.PipelineStage.POST_SCHEDULER)
    self.assertEqual(kwargs["platforms"], "tpu")

  def test_skips_modules_not_named_in_max_async_overlap_modules(self):
    register = self._register(
        max_async_overlap=True,
        max_async_overlap_modules=("forward_to_copy", "other"),
    )
    transform = register.call_args.args[0]
    module = mock.Mock()
    module.name = "jit_unrelated"
    with mock.patch(
        "jax._src.lib.hlo.HloModule.from_serialized_hlo_module_proto",
        return_value=module,
    ):
      self.assertIsNone(transform(b""))

  def _default_transform(self, module_name, async_bodies):
    """Runs the unfiltered transform; async_bodies: its async loop bodies."""
    register = self._register(max_async_overlap=True)
    transform = register.call_args.args[0]
    module = mock.Mock()
    module.name = module_name
    result = mock.Mock(pairs=(mock.Mock(),) * 2)
    with mock.patch(
        "jax._src.lib.hlo.HloModule.from_serialized_hlo_module_proto",
        return_value=module,
    ), mock.patch.object(
        mao, "async_issuing_body_names", return_value=async_bodies
    ), mock.patch.object(
        mao, "transform_module", return_value=[("entry", None, result)]
    ), mock.patch.object(
        mao, "restamp_send_recv_aggregation", return_value=b"rescheduled"
    ):
      return transform(b"")

  def test_default_reschedules_scan_step_module_whatever_its_name(self):
    # A step module name on main's DeepSeek proxy recipe (no forward_to_copy).
    name = "tt_jit_export_L282C0_dispatch_fx_node_cat"
    self.assertEqual(self._default_transform(name, {"b"}), b"rescheduled")

  def test_default_skips_loop_free_module_with_a_step_like_name(self):
    # A loop-free pass-through module with 2 async pairs. Its name looks like
    # the best stack's step module, so a name rule picks it.
    name = (
        "tt_jit_tpu_backend_pass_L380C0__rewriting_traverse_and_compile_"
        "traverse_and_compile_compile_mlir_as_strided"
    )
    self.assertIsNone(self._default_transform(name, set()))

  def test_with_trainer_clears_after_first_step(self):
    trainer = mock.Mock()
    step = trainer.train_step
    with mock.patch.object(
        jex_xla, "register_hlo_module_transformation"
    ) as register, mock.patch.object(
        jex_xla, "clear_hlo_module_transformation"
    ) as clear, mock.patch.object(
        post_sched_pass.faulthandler, "dump_traceback_later"
    ) as arm, mock.patch.object(
        post_sched_pass.faulthandler, "cancel_dump_traceback_later"
    ) as cancel:
      post_sched_pass.maybe_register(
          TpuGraphTrainerCompileConfig(max_async_overlap=True), trainer
      )
      register.assert_called_once()
      arm.assert_called_once()
      clear.assert_not_called()
      trainer.train_step("batch")
    step.assert_called_once_with("batch")
    clear.assert_called_once()
    self.assertEqual(
        clear.call_args.kwargs["stage"], jex_xla.PipelineStage.POST_SCHEDULER
    )
    cancel.assert_called_once()
    self.assertIs(trainer.train_step, step)

  def test_while_body_caps_carry_reading_async_done_before_next_producer(self):
    # Reproduces loop-carried async-done copy hazard: `rs_start` reads modified carry
    # slot 1 (`copy_p1 = copy(gte1)`), `conv_add` produces next iter's slot 1,
    # and `mao.reschedule` must retire `rs_done` BEFORE `conv_add` (even if XLA
    # initially placed `rs_done` after `conv_add`), while `ag_done` (prefetch
    # reading invariant stack slot 0, writing slot 2) still sinks past `conv_add`.
    # Also includes `late_start` immediately before `late_prod` (0 intervening
    # slots) to verify infeasible caps are skipped without `ScheduleTransformError`.
    order = [
        "param0",
        "gte0",
        "gte1",
        "gte2",
        "gte3",
        "copy_p1",
        "compute0",
        "rs_start",
        "ag_start",
        "compute1",
        "conv_add",
        "late_start",
        "late_prod",
        "rs_done",
        "dus_grad",
        "ag_done",
        "late_done",
        "root",
    ]
    opcodes = {
        "param0": "kParameter",
        "gte0": "kGetTupleElement",
        "gte1": "kGetTupleElement",
        "gte2": "kGetTupleElement",
        "gte3": "kGetTupleElement",
        "copy_p1": "kCopy",
        "compute0": "kFusion",
        "rs_start": "kAsyncStart",
        "ag_start": "kAsyncStart",
        "compute1": "kFusion",
        "conv_add": "kFusion",
        "late_start": "kAsyncStart",
        "late_prod": "kFusion",
        "rs_done": "kAsyncDone",
        "dus_grad": "kFusion",
        "ag_done": "kAsyncDone",
        "late_done": "kAsyncDone",
        "root": "kTuple",
    }
    operands = {
        "param0": (),
        "gte0": ("param0",),
        "gte1": ("param0",),
        "gte2": ("param0",),
        "gte3": ("param0",),
        "copy_p1": ("gte1",),
        "compute0": ("gte0", "gte2"),
        "rs_start": ("copy_p1",),
        "ag_start": ("gte0",),
        "compute1": ("compute0",),
        "conv_add": ("compute1",),
        "late_start": ("gte3",),
        "late_prod": ("compute1",),
        "rs_done": ("rs_start",),
        "dus_grad": ("rs_done",),
        "ag_done": ("ag_start",),
        "late_done": ("late_start",),
        "root": ("gte0", "conv_add", "ag_done", "late_prod", "dus_grad", "late_done"),
    }
    inst_texts = {
        "gte0": "%gte0 = get-tuple-element(%param0), index=0",
        "gte1": "%gte1 = get-tuple-element(%param0), index=1",
        "gte2": "%gte2 = get-tuple-element(%param0), index=2",
        "gte3": "%gte3 = get-tuple-element(%param0), index=3",
    }
    control_preds: dict[str, tuple[str, ...]] = {n: () for n in order}
    mao._cap_modified_carry_async_dones(
        order, opcodes, operands, inst_texts, control_preds
    )
    self.assertIn("rs_done", control_preds["conv_add"])
    self.assertNotIn("late_done", control_preds["late_prod"])
    graph = mao.make_schedule_graph(
        order=order,
        opcodes=opcodes,
        operands=operands,
        control_preds=control_preds,
        data_formatting=("gte0", "gte1", "gte2", "gte3", "copy_p1"),
        queues={"rs_start": "sc:1", "ag_start": "sc:1", "late_start": "sc:0"},
    )
    res = mao.reschedule(graph)
    mao.validate_order(graph, res.order)
    pos = {name: i for i, name in enumerate(res.order)}
    self.assertLess(pos["rs_done"], pos["conv_add"])
    self.assertGreater(pos["ag_done"], pos["conv_add"])

  def test_async_queue_skips_empty_consumer_core_ids_and_tracks_dual_sc_fifo(self):
    sc0_inst = (
        '%s0 = () async-start(%p), async_execution_thread="sparsecore",'
        ' backend_config={"sparse_core_config":{"consumers":[{"core_ids":[],'
        '"core_type":"CORE_TYPE_TC"}],"core_ids":["0"],"core_type":"CORE_TYPE_SC"}}'
    )
    sc1_inst = sc0_inst.replace('"core_ids":["0"]', '"core_ids":["1"]')
    dual_inst = sc0_inst.replace('"core_ids":["0"]', '"core_ids":["0","1"]')
    self.assertEqual(mao.async_queue("kAsyncStart", sc0_inst), 'sparsecore:"0"')
    self.assertEqual(mao.async_queue("kAsyncStart", sc1_inst), 'sparsecore:"1"')
    self.assertEqual(mao.async_queue("kAsyncStart", dual_inst), 'sparsecore:"0","1"')
    pairs = [
        mao.AsyncPair("s0", "d0"),
        mao.AsyncPair("s1", "d1"),
        mao.AsyncPair("sboth", "dboth"),
    ]
    qmap = {
        "s0": 'sparsecore:"0"',
        "s1": 'sparsecore:"1"',
        "sboth": 'sparsecore:"0","1"',
    }
    # SC0 and SC1 may invert relative to each other, as long as `sboth` stays
    # FIFO-consistent with both.
    valid_order = ("s0", "s1", "d1", "d0", "sboth", "dboth")
    self.assertEqual(
        mao.fifo_violations(valid_order, pairs, lambda p: qmap[p.start]), []
    )
    bad_dual = ("s0", "sboth", "d0", "s1", "dboth", "d1")
    # `sboth` started before `s1` on SC1, so `dboth` must precede `d1`: valid;
    # swap `d1` and `dboth` to trigger an SC1 violation.
    bad_dual2 = ("s0", "sboth", "d0", "s1", "d1", "dboth")
    viols = mao.fifo_violations(bad_dual2, pairs, lambda p: qmap[p.start])
    self.assertEqual(len(viols), 1)
    self.assertEqual(viols[0].group, 'sparsecore:"1"')

  def test_while_body_issues_loop_top_sc0_carry_rs_in_gap_before_midloop_ep(self):
    # On SC0 inside a while body, loop-top-ready transfers (`dy_a` EP AG
    # and loop-carried deferred `fsdp_rs` `sw2`, `sw13`, `wkvb`) must issue in
    # SC0's early compute gap ahead of mid-loop-produced `dxb` / `dxa` EP RS,
    # with `dy_a` still first and SC1 (`sc1_ag`) unaffected.
    order = [
        "param0",
        "gte_dya",
        "gte_sw2",
        "gte_sw13",
        "gte_wkvb",
        "gte_sc1",
        "dya_start",
        "sc1_start",
        "moe_c0",
        "dxb_start",
        "moe_c1",
        "dya_done",
        "dxa_start",
        "dxb_done",
        "sw2_start",
        "sw13_start",
        "wkvb_start",
        "mla_bwd1",
        "sw2_done",
        "sw13_done",
        "dxa_done",
        "wkvb_done",
        "mla_bwd2",
        "prod_sw2",
        "prod_sw13",
        "prod_wkvb",
        "sc1_done",
        "root",
    ]
    opcodes = {
        "param0": "kParameter",
        "gte_dya": "kGetTupleElement",
        "gte_sw2": "kGetTupleElement",
        "gte_sw13": "kGetTupleElement",
        "gte_wkvb": "kGetTupleElement",
        "gte_sc1": "kGetTupleElement",
        "dya_start": "kAsyncStart",
        "sc1_start": "kAsyncStart",
        "moe_c0": "kWhile",
        "dxb_start": "kAsyncStart",
        "moe_c1": "kWhile",
        "dya_done": "kAsyncDone",
        "dxa_start": "kAsyncStart",
        "dxb_done": "kAsyncDone",
        "sw2_start": "kAsyncStart",
        "sw13_start": "kAsyncStart",
        "wkvb_start": "kAsyncStart",
        "mla_bwd1": "kCustomCall",
        "sw2_done": "kAsyncDone",
        "sw13_done": "kAsyncDone",
        "dxa_done": "kAsyncDone",
        "wkvb_done": "kAsyncDone",
        "mla_bwd2": "kCustomCall",
        "prod_sw2": "kFusion",
        "prod_sw13": "kFusion",
        "prod_wkvb": "kFusion",
        "sc1_done": "kAsyncDone",
        "root": "kTuple",
    }
    operands = {
        "param0": (),
        "gte_dya": ("param0",),
        "gte_sw2": ("param0",),
        "gte_sw13": ("param0",),
        "gte_wkvb": ("param0",),
        "gte_sc1": ("param0",),
        "dya_start": ("gte_dya",),
        "sc1_start": ("gte_sc1",),
        "moe_c0": ("gte_dya",),
        "dxb_start": ("moe_c0",),
        "moe_c1": ("dya_done",),
        "dya_done": ("dya_start",),
        "dxa_start": ("moe_c1",),
        "dxb_done": ("dxb_start",),
        "sw2_start": ("gte_sw2",),
        "sw13_start": ("gte_sw13",),
        "wkvb_start": ("gte_wkvb",),
        "mla_bwd1": ("dxb_done",),
        "sw2_done": ("sw2_start",),
        "sw13_done": ("sw13_start",),
        "dxa_done": ("dxa_start",),
        "wkvb_done": ("wkvb_start",),
        "mla_bwd2": ("dxa_done", "mla_bwd1"),
        "prod_sw2": ("mla_bwd2",),
        "prod_sw13": ("mla_bwd2",),
        "prod_wkvb": ("mla_bwd2",),
        "sc1_done": ("sc1_start",),
        "root": ("gte_dya", "prod_sw2", "prod_sw13", "prod_wkvb", "sc1_done", "sw2_done", "sw13_done", "wkvb_done"),
    }
    inst_texts = {
        "gte_dya": "%gte_dya = get-tuple-element(%param0), index=0",
        "gte_sw2": "%gte_sw2 = get-tuple-element(%param0), index=1",
        "gte_sw13": "%gte_sw13 = get-tuple-element(%param0), index=2",
        "gte_wkvb": "%gte_wkvb = get-tuple-element(%param0), index=3",
        "gte_sc1": "%gte_sc1 = get-tuple-element(%param0), index=4",
    }
    control_preds: dict[str, tuple[str, ...]] = {n: () for n in order}
    mao._cap_modified_carry_async_dones(
        order, opcodes, operands, inst_texts, control_preds
    )
    queues = {
        "dya_start": 'sparsecore:"0"',
        "dxb_start": 'sparsecore:"0"',
        "dxa_start": 'sparsecore:"0"',
        "sw2_start": 'sparsecore:"0"',
        "sw13_start": 'sparsecore:"0"',
        "wkvb_start": 'sparsecore:"0"',
        "sc1_start": 'sparsecore:"1"',
    }
    collectives = {
        "dya_start": mao.AsyncCollectiveInfo("ag", "bf16", 16),
        "dxb_start": mao.AsyncCollectiveInfo("rs", "bf16", 16),
        "dxa_start": mao.AsyncCollectiveInfo("rs", "bf16", 16),
        "sw2_start": mao.AsyncCollectiveInfo("rs", "f32", 512),
        "sw13_start": mao.AsyncCollectiveInfo("rs", "f32", 512),
        "wkvb_start": mao.AsyncCollectiveInfo("rs", "f32", 512),
        "sc1_start": mao.AsyncCollectiveInfo("ag", "bf16", 32),
    }
    graph = mao.make_schedule_graph(
        order=order,
        opcodes=opcodes,
        operands=operands,
        control_preds=control_preds,
        data_formatting=("gte_dya", "gte_sw2", "gte_sw13", "gte_wkvb", "gte_sc1"),
        queues=queues,
        collectives=collectives,
        is_while_body=True,
    )
    res = mao.reschedule(graph)
    mao.validate_order(graph, res.order)
    self.assertEqual(
        mao.fifo_violations(res.order, res.pairs, lambda p: queues.get(p.start)),
        [],
    )
    pos = {name: i for i, name in enumerate(res.order)}
    self.assertLess(pos["dya_start"], pos["sw2_start"])
    for carry_st in ("sw2_start", "sw13_start", "wkvb_start"):
      self.assertLess(pos[carry_st], pos["dxb_start"])
    self.assertLess(pos["dxb_start"], pos["dxa_start"])
    for carry_dn in ("sw2_done", "sw13_done", "wkvb_done"):
      self.assertLess(pos[carry_dn], pos["dxb_done"])

  def test_while_body_does_not_hoist_fwd_sc0_bf16_fsdp_ag_ahead_of_stage2_ep(self):
    # In Forward MoE on SC0, loop-top-ready `router.gate` 512-way
    # BF16 FSDP `all-gather` (`gate_ag_start`, consumed late before `moe_c0`)
    # must NOT enter `tier=0` ahead of mid-loop `ep_s2_start` (`call-start.196`
    # Stage-2 EP Dispatch AG), while `ep_s1_start` (Stage-1 EP Combine RS)
    # stays first on SC0.
    order = [
        "param0",
        "gte_ep1",
        "gte_gate",
        "ep_s1_start",
        "attn_fwd",
        "ep_s1_done",
        "mla_out",
        "ep_s2_start",
        "gate_ag_start",
        "ep_s2_done",
        "gate_ag_done",
        "moe_c0",
        "root",
    ]
    opcodes = {
        "param0": "kParameter",
        "gte_ep1": "kGetTupleElement",
        "gte_gate": "kGetTupleElement",
        "ep_s1_start": "kAsyncStart",
        "attn_fwd": "kCustomCall",
        "ep_s1_done": "kAsyncDone",
        "mla_out": "kFusion",
        "ep_s2_start": "kAsyncStart",
        "gate_ag_start": "kAsyncStart",
        "ep_s2_done": "kAsyncDone",
        "gate_ag_done": "kAsyncDone",
        "moe_c0": "kWhile",
        "root": "kTuple",
    }
    operands = {
        "param0": (),
        "gte_ep1": ("param0",),
        "gte_gate": ("param0",),
        "ep_s1_start": ("gte_ep1",),
        "attn_fwd": ("gte_ep1",),
        "ep_s1_done": ("ep_s1_start",),
        "mla_out": ("attn_fwd", "ep_s1_done"),
        "ep_s2_start": ("mla_out",),
        "gate_ag_start": ("gte_gate",),
        "ep_s2_done": ("ep_s2_start",),
        "gate_ag_done": ("gate_ag_start",),
        "moe_c0": ("ep_s2_done", "gate_ag_done"),
        "root": ("moe_c0",),
    }
    queues = {
        "ep_s1_start": 'sparsecore:"0"',
        "ep_s2_start": 'sparsecore:"0"',
        "gate_ag_start": 'sparsecore:"0"',
    }
    collectives = {
        "ep_s1_start": mao.AsyncCollectiveInfo("rs", "bf16", 16),
        "ep_s2_start": mao.AsyncCollectiveInfo("ag", "bf16", 16),
        "gate_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 512),
    }
    graph = mao.make_schedule_graph(
        order=order,
        opcodes=opcodes,
        operands=operands,
        data_formatting=("gte_ep1", "gte_gate"),
        queues=queues,
        collectives=collectives,
        is_while_body=True,
    )
    res = mao.reschedule(graph)
    mao.validate_order(graph, res.order)
    self.assertEqual(
        mao.fifo_violations(res.order, res.pairs, lambda p: queues.get(p.start)),
        [],
    )
    pos = {name: i for i, name in enumerate(res.order)}
    self.assertLess(pos["ep_s1_start"], pos["ep_s2_start"])
    self.assertLess(pos["ep_s2_start"], pos["gate_ag_start"])
    self.assertLess(pos["ep_s2_done"], pos["gate_ag_done"])

  def test_while_body_orders_sc1_bf16_weight_ags_ahead_of_full_fsdp_f32_rs(self):
    # On SC1 in Backward, 32-way eFSDP XxZ `dw2`/`dw13` RSs run first,
    # then 32-way eFSDP XxZ `w13_ag`/`w2_ag` + 512-way `wo_ag` BF16 weight
    # prefetches run BEFORE 512-way Y-sharing `wqb_rs`/`dwo_rs` FP32 RSs (while
    # still retiring `wqb_done`/`dwo_done` before `prod_wqb`/`prod_dwo` and
    # keeping late dual-SC `ar47_start` last).
    order = [
        "param0",
        "gte_dw2",
        "gte_dw13",
        "gte_wqb",
        "gte_dwo",
        "gte_wo_w",
        "gte_w13_w",
        "gte_w2_w",
        "dw2_start",
        "dw13_start",
        "wqb_start",
        "dwo_start",
        "wo_ag_start",
        "w13_ag_start",
        "w2_ag_start",
        "moe_bwd",
        "dw2_done",
        "prod_dw2",
        "dw13_done",
        "prod_dw13",
        "mla_bwd",
        "ar47_start",
        "wqb_done",
        "prod_wqb",
        "dwo_done",
        "prod_dwo",
        "wo_ag_done",
        "w13_ag_done",
        "w2_ag_done",
        "ar47_done",
        "root",
    ]
    opcodes = {n: "kFusion" for n in order}
    opcodes["param0"] = "kParameter"
    for g in (
        "gte_dw2",
        "gte_dw13",
        "gte_wqb",
        "gte_dwo",
        "gte_wo_w",
        "gte_w13_w",
        "gte_w2_w",
    ):
      opcodes[g] = "kGetTupleElement"
    for s in (
        "dw2_start",
        "dw13_start",
        "wqb_start",
        "dwo_start",
        "wo_ag_start",
        "w13_ag_start",
        "w2_ag_start",
        "ar47_start",
    ):
      opcodes[s] = "kAsyncStart"
    for d in (
        "dw2_done",
        "dw13_done",
        "wqb_done",
        "dwo_done",
        "wo_ag_done",
        "w13_ag_done",
        "w2_ag_done",
        "ar47_done",
    ):
      opcodes[d] = "kAsyncDone"
    opcodes["root"] = "kTuple"

    operands = {
        "param0": (),
        "gte_dw2": ("param0",),
        "gte_dw13": ("param0",),
        "gte_wqb": ("param0",),
        "gte_dwo": ("param0",),
        "gte_wo_w": ("param0",),
        "gte_w13_w": ("param0",),
        "gte_w2_w": ("param0",),
        "dw2_start": ("gte_dw2",),
        "dw13_start": ("gte_dw13",),
        "wqb_start": ("gte_wqb",),
        "dwo_start": ("gte_dwo",),
        "wo_ag_start": ("gte_wo_w",),
        "w13_ag_start": ("gte_w13_w",),
        "w2_ag_start": ("gte_w2_w",),
        "moe_bwd": ("gte_wo_w",),
        "dw2_done": ("dw2_start",),
        "prod_dw2": ("moe_bwd",),
        "dw13_done": ("dw13_start",),
        "prod_dw13": ("prod_dw2",),
        "mla_bwd": ("prod_dw13",),
        "ar47_start": ("mla_bwd",),
        "wqb_done": ("wqb_start",),
        "prod_wqb": ("mla_bwd",),
        "dwo_done": ("dwo_start",),
        "prod_dwo": ("prod_wqb",),
        "wo_ag_done": ("wo_ag_start",),
        "w13_ag_done": ("w13_ag_start",),
        "w2_ag_done": ("w2_ag_start",),
        "ar47_done": ("ar47_start",),
        "root": (
            "param0",
            "prod_dw2",
            "prod_dw13",
            "prod_wqb",
            "prod_dwo",
            "wo_ag_done",
            "w13_ag_done",
            "w2_ag_done",
            "dw2_done",
            "dw13_done",
            "wqb_done",
            "dwo_done",
            "ar47_done",
        ),
    }
    inst_texts = {
        "gte_dw2": "%gte_dw2 = get-tuple-element(%param0), index=1",
        "gte_dw13": "%gte_dw13 = get-tuple-element(%param0), index=2",
        "gte_wqb": "%gte_wqb = get-tuple-element(%param0), index=3",
        "gte_dwo": "%gte_dwo = get-tuple-element(%param0), index=4",
        "gte_wo_w": "%gte_wo_w = get-tuple-element(%param0), index=5",
        "gte_w13_w": "%gte_w13_w = get-tuple-element(%param0), index=6",
        "gte_w2_w": "%gte_w2_w = get-tuple-element(%param0), index=7",
    }
    control_preds: dict[str, tuple[str, ...]] = {n: () for n in order}
    mao._cap_modified_carry_async_dones(
        order, opcodes, operands, inst_texts, control_preds
    )
    queues = {
        "dw2_start": 'sparsecore:"1"',
        "dw13_start": 'sparsecore:"1"',
        "wqb_start": 'sparsecore:"1"',
        "dwo_start": 'sparsecore:"1"',
        "wo_ag_start": 'sparsecore:"1"',
        "w13_ag_start": 'sparsecore:"1"',
        "w2_ag_start": 'sparsecore:"1"',
        "ar47_start": 'sparsecore:"0","1"',
    }
    collectives = {
        "dw2_start": mao.AsyncCollectiveInfo("rs", "f32", 32),
        "dw13_start": mao.AsyncCollectiveInfo("rs", "f32", 32),
        "wqb_start": mao.AsyncCollectiveInfo("rs", "f32", 512),
        "dwo_start": mao.AsyncCollectiveInfo("rs", "f32", 512),
        "wo_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 512),
        "w13_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 32),
        "w2_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 32),
    }
    graph = mao.make_schedule_graph(
        order=order,
        opcodes=opcodes,
        operands=operands,
        control_preds=control_preds,
        data_formatting=(
            "gte_dw2",
            "gte_dw13",
            "gte_wqb",
            "gte_dwo",
            "gte_wo_w",
            "gte_w13_w",
            "gte_w2_w",
        ),
        queues=queues,
        collectives=collectives,
        is_while_body=True,
    )
    res = mao.reschedule(graph)
    mao.validate_order(graph, res.order)
    self.assertEqual(
        mao.fifo_violations(res.order, res.pairs, lambda p: queues.get(p.start)),
        [],
    )
    pos = {name: i for i, name in enumerate(res.order)}
    # Early-Window Sandwich when 2 XxZ RSs (`dw2`, `dw13`) are present:
    # `dw2` (lead XxZ RS) -> 512-way `wo_ag` -> 512-way `wqb`, `dwo` ->
    # `dw13` (tail XxZ RS) -> 32-way `w13_ag`, `w2_ag` -> late `[0,1]` `ar47`.
    self.assertLess(pos["dw2_start"], pos["wo_ag_start"])
    self.assertLess(pos["wo_ag_start"], pos["wqb_start"])
    self.assertLess(pos["wqb_start"], pos["dwo_start"])
    self.assertLess(pos["dwo_start"], pos["dw13_start"])
    self.assertLess(pos["dw13_start"], pos["w13_ag_start"])
    self.assertLess(pos["w13_ag_start"], pos["ar47_start"])
    self.assertLess(pos["w2_ag_start"], pos["ar47_start"])
    # Carry-overwrite caps remain intact (0 back-edge copy regression).
    self.assertLess(pos["dw2_done"], pos["prod_dw2"])
    self.assertLess(pos["dw13_done"], pos["prod_dw13"])
    self.assertLess(pos["wqb_done"], pos["prod_wqb"])
    self.assertLess(pos["dwo_done"], pos["prod_dwo"])

  def test_while_body_orders_all_sc1_xz_ops_ahead_of_early_due_512way_gate_ag(self):
    # Even when 512-way `gate_ag` (`router.gate` `ag.329` on SC1) has an
    # earlier `done_slot` than `dw2_done`/`dw13_done`, ALL four 32-way eFSDP
    # XxZ-disjoint ops (`dw2`, `dw13`, `w13_ag`, `w2_ag`) must issue BEFORE
    # 512-way `gate_ag` + `wo_ag`, which in turn issue BEFORE 512-way `wqb` +
    # `dwo`, with late `[0,1]` `ar47` last and 0 FIFO violations.
    order = [
        "param0",
        "gte_gate",
        "gte_dw2",
        "gte_dw13",
        "gte_wqb",
        "gte_dwo",
        "gte_wo_w",
        "gte_w13_w",
        "gte_w2_w",
        "gate_ag_start",
        "dw2_start",
        "dw13_start",
        "wqb_start",
        "dwo_start",
        "wo_ag_start",
        "w13_ag_start",
        "w2_ag_start",
        "moe_bwd",
        "gate_ag_done",
        "use_gate",
        "dw2_done",
        "prod_dw2",
        "dw13_done",
        "prod_dw13",
        "mla_bwd",
        "ar47_start",
        "wqb_done",
        "prod_wqb",
        "dwo_done",
        "prod_dwo",
        "wo_ag_done",
        "w13_ag_done",
        "w2_ag_done",
        "ar47_done",
        "root",
    ]
    opcodes = {n: "kFusion" for n in order}
    opcodes["param0"] = "kParameter"
    for g in (
        "gte_gate",
        "gte_dw2",
        "gte_dw13",
        "gte_wqb",
        "gte_dwo",
        "gte_wo_w",
        "gte_w13_w",
        "gte_w2_w",
    ):
      opcodes[g] = "kGetTupleElement"
    for s in (
        "gate_ag_start",
        "dw2_start",
        "dw13_start",
        "wqb_start",
        "dwo_start",
        "wo_ag_start",
        "w13_ag_start",
        "w2_ag_start",
        "ar47_start",
    ):
      opcodes[s] = "kAsyncStart"
    for d in (
        "gate_ag_done",
        "dw2_done",
        "dw13_done",
        "wqb_done",
        "dwo_done",
        "wo_ag_done",
        "w13_ag_done",
        "w2_ag_done",
        "ar47_done",
    ):
      opcodes[d] = "kAsyncDone"
    opcodes["root"] = "kTuple"

    operands = {
        "param0": (),
        "gte_gate": ("param0",),
        "gte_dw2": ("param0",),
        "gte_dw13": ("param0",),
        "gte_wqb": ("param0",),
        "gte_dwo": ("param0",),
        "gte_wo_w": ("param0",),
        "gte_w13_w": ("param0",),
        "gte_w2_w": ("param0",),
        "gate_ag_start": ("gte_gate",),
        "dw2_start": ("gte_dw2",),
        "dw13_start": ("gte_dw13",),
        "wqb_start": ("gte_wqb",),
        "dwo_start": ("gte_dwo",),
        "wo_ag_start": ("gte_wo_w",),
        "w13_ag_start": ("gte_w13_w",),
        "w2_ag_start": ("gte_w2_w",),
        "moe_bwd": ("gte_wo_w",),
        "gate_ag_done": ("gate_ag_start",),
        "use_gate": ("moe_bwd", "gate_ag_done"),
        "dw2_done": ("dw2_start",),
        "prod_dw2": ("use_gate",),
        "dw13_done": ("dw13_start",),
        "prod_dw13": ("prod_dw2",),
        "mla_bwd": ("prod_dw13",),
        "ar47_start": ("mla_bwd",),
        "wqb_done": ("wqb_start",),
        "prod_wqb": ("mla_bwd",),
        "dwo_done": ("dwo_start",),
        "prod_dwo": ("prod_wqb",),
        "wo_ag_done": ("wo_ag_start",),
        "w13_ag_done": ("w13_ag_start",),
        "w2_ag_done": ("w2_ag_start",),
        "ar47_done": ("ar47_start",),
        "root": (
            "param0",
            "prod_dw2",
            "prod_dw13",
            "prod_wqb",
            "prod_dwo",
            "wo_ag_done",
            "w13_ag_done",
            "w2_ag_done",
            "dw2_done",
            "dw13_done",
            "wqb_done",
            "dwo_done",
            "ar47_done",
        ),
    }
    inst_texts = {
        "gte_gate": "%gte_gate = get-tuple-element(%param0), index=0",
        "gte_dw2": "%gte_dw2 = get-tuple-element(%param0), index=1",
        "gte_dw13": "%gte_dw13 = get-tuple-element(%param0), index=2",
        "gte_wqb": "%gte_wqb = get-tuple-element(%param0), index=3",
        "gte_dwo": "%gte_dwo = get-tuple-element(%param0), index=4",
        "gte_wo_w": "%gte_wo_w = get-tuple-element(%param0), index=5",
        "gte_w13_w": "%gte_w13_w = get-tuple-element(%param0), index=6",
        "gte_w2_w": "%gte_w2_w = get-tuple-element(%param0), index=7",
    }
    control_preds: dict[str, tuple[str, ...]] = {n: () for n in order}
    mao._cap_modified_carry_async_dones(
        order, opcodes, operands, inst_texts, control_preds
    )
    queues = {
        "gate_ag_start": 'sparsecore:"1"',
        "dw2_start": 'sparsecore:"1"',
        "dw13_start": 'sparsecore:"1"',
        "wqb_start": 'sparsecore:"1"',
        "dwo_start": 'sparsecore:"1"',
        "wo_ag_start": 'sparsecore:"1"',
        "w13_ag_start": 'sparsecore:"1"',
        "w2_ag_start": 'sparsecore:"1"',
        "ar47_start": 'sparsecore:"0","1"',
    }
    collectives = {
        "gate_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 512, 1835008),
        "dw2_start": mao.AsyncCollectiveInfo("rs", "f32", 32, 7340032),
        "dw13_start": mao.AsyncCollectiveInfo("rs", "f32", 32, 14680064),
        "wqb_start": mao.AsyncCollectiveInfo("rs", "f32", 512, 73728),
        "dwo_start": mao.AsyncCollectiveInfo("rs", "f32", 512, 229376),
        "wo_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 512, 117440512),
        "w13_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 32, 469762048),
        "w2_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 32, 234881024),
    }
    graph = mao.make_schedule_graph(
        order=order,
        opcodes=opcodes,
        operands=operands,
        control_preds=control_preds,
        data_formatting=(
            "gte_gate",
            "gte_dw2",
            "gte_dw13",
            "gte_wqb",
            "gte_dwo",
            "gte_wo_w",
            "gte_w13_w",
            "gte_w2_w",
        ),
        queues=queues,
        collectives=collectives,
        is_while_body=True,
    )
    res = mao.reschedule(graph)
    mao.validate_order(graph, res.order)
    self.assertEqual(
        mao.fifo_violations(res.order, res.pairs, lambda p: queues.get(p.start)),
        [],
    )
    pos = {name: i for i, name in enumerate(res.order)}
    # Early-Window Sandwich:
    # `dw2` (7.34M XxZ) -> `gate_ag` + `wo_ag` (512-way BF16 AGs) -> `wqb` + `dwo`
    # (512-way f32 RSs) -> `dw13` (14.68M XxZ) -> `w13_ag` + `w2_ag` (XxZ) -> `ar47`.
    self.assertLess(pos["dw2_start"], pos["gate_ag_start"])
    self.assertLess(pos["gate_ag_start"], pos["wo_ag_start"])
    self.assertLess(pos["wo_ag_start"], pos["wqb_start"])
    self.assertLess(pos["wqb_start"], pos["dwo_start"])
    self.assertLess(pos["dwo_start"], pos["dw13_start"])
    self.assertLess(pos["dw13_start"], pos["w13_ag_start"])
    self.assertLess(pos["dw13_start"], pos["w2_ag_start"])
    self.assertLess(pos["w13_ag_start"], pos["ar47_start"])
    self.assertLess(pos["w2_ag_start"], pos["ar47_start"])
    self.assertLess(pos["dw2_done"], pos["prod_dw2"])
    self.assertLess(pos["dw13_done"], pos["prod_dw13"])
    self.assertLess(pos["wqb_done"], pos["prod_wqb"])
    self.assertLess(pos["dwo_done"], pos["prod_dwo"])

  def test_while_body_fwd_moe_defers_512way_sc1_ags_past_sc0_ep_ags_smallest_first(
      self,
  ):
    # Forward MoE (`0` SC1 RSs, `32`-way eFSDP XxZ AGs + `512`-way FSDP AGs
    # on SC1, `16`-way EP RS/AGs on SC0):
    # 1. `32`-way `w13_ag` + `w2_ag` stay hoisted at loop top (overlapping SC0's
    #    `ep_rs1` and `ep_ag1` link-disjointly).
    # 2. All `512`-way SC1 BF16 AG starts (`gate_ag`, `wqa_ag`, `wqb_ag`,
    #    `wo_ag`) defer past `use_ep_ag2` (the compute consumer of SC0's last
    #    in-layer EP AG `ep_ag2_done`) without holding back `ep_ag2_done`, and
    #    issue in ascending `out_numel` order (`gate -> wqa -> wqb -> wo`) under
    #    `moe_gmm1` / `moe_gmm2` cover with 0 FIFO violations.
    for early_dones in (False, True):
      with self.subTest(early_dones=early_dones):
        base_order = [
            "param0",
            "gte_ep1",
            "gte_w13",
            "gte_w2",
            "gte_wo",
            "gte_wqb",
            "gte_wqa",
            "gte_gate",
            "ep_rs1_start",
            "wo_ag_start",
            "wqb_ag_start",
            "wqa_ag_start",
            "gate_ag_start",
            "w13_ag_start",
            "w2_ag_start",
        ]
        if early_dones:
          base_order += [
              "wo_ag_done",
              "wqb_ag_done",
              "wqa_ag_done",
              "gate_ag_done",
          ]
        base_order += [
            "mla_fwd0",
            "ep_rs1_done",
            "ep_ag1_start",
            "mla_fwd1",
            "ep_ag1_done",
            "moe_gmm0",
            "ep_ag2_start",
            "ep_rs2_start",
            "ep_ag2_done",
            "use_ep_ag2",
            "moe_gmm1",
            "moe_gmm2",
            "ep_rs2_done",
            "use_ep_rs2",
            "w13_ag_done",
            "w2_ag_done",
        ]
        if not early_dones:
          base_order += [
              "wo_ag_done",
              "wqb_ag_done",
              "wqa_ag_done",
              "gate_ag_done",
          ]
        base_order.append("root")

        opcodes = {n: "kCustomCall" for n in base_order}
        opcodes["param0"] = "kParameter"
        for g in (
            "gte_ep1",
            "gte_w13",
            "gte_w2",
            "gte_wo",
            "gte_wqb",
            "gte_wqa",
            "gte_gate",
        ):
          opcodes[g] = "kGetTupleElement"
        for s in (
            "ep_rs1_start",
            "ep_ag1_start",
            "ep_ag2_start",
            "ep_rs2_start",
            "w13_ag_start",
            "w2_ag_start",
            "wo_ag_start",
            "wqb_ag_start",
            "wqa_ag_start",
            "gate_ag_start",
        ):
          opcodes[s] = "kAsyncStart"
        for d in (
            "ep_rs1_done",
            "ep_ag1_done",
            "ep_ag2_done",
            "ep_rs2_done",
            "w13_ag_done",
            "w2_ag_done",
            "wo_ag_done",
            "wqb_ag_done",
            "wqa_ag_done",
            "gate_ag_done",
        ):
          opcodes[d] = "kAsyncDone"
        opcodes["root"] = "kTuple"

        operands = {
            "param0": (),
            "gte_ep1": ("param0",),
            "gte_w13": ("param0",),
            "gte_w2": ("param0",),
            "gte_wo": ("param0",),
            "gte_wqb": ("param0",),
            "gte_wqa": ("param0",),
            "gte_gate": ("param0",),
            "ep_rs1_start": ("gte_ep1",),
            "w13_ag_start": ("gte_w13",),
            "w2_ag_start": ("gte_w2",),
            "wo_ag_start": ("gte_wo",),
            "wqb_ag_start": ("gte_wqb",),
            "wqa_ag_start": ("gte_wqa",),
            "gate_ag_start": ("gte_gate",),
            "mla_fwd0": ("gte_ep1",),
            "ep_rs1_done": ("ep_rs1_start",),
            "ep_ag1_start": ("mla_fwd0", "ep_rs1_done"),
            "mla_fwd1": ("ep_rs1_done",),
            "ep_ag1_done": ("ep_ag1_start",),
            "moe_gmm0": ("ep_ag1_done", "mla_fwd1"),
            "ep_ag2_start": ("mla_fwd1",),
            "ep_rs2_start": ("moe_gmm0",),
            "ep_ag2_done": ("ep_ag2_start",),
            "use_ep_ag2": ("ep_ag2_done",),
            "moe_gmm1": ("use_ep_ag2",),
            "moe_gmm2": ("moe_gmm1",),
            "ep_rs2_done": ("ep_rs2_start",),
            "use_ep_rs2": ("moe_gmm2", "ep_rs2_done"),
            "w13_ag_done": ("w13_ag_start",),
            "w2_ag_done": ("w2_ag_start",),
            "wo_ag_done": ("wo_ag_start",),
            "wqb_ag_done": ("wqb_ag_start",),
            "wqa_ag_done": ("wqa_ag_start",),
            "gate_ag_done": ("gate_ag_start",),
            "root": (
                "use_ep_rs2",
                "w13_ag_done",
                "w2_ag_done",
                "wo_ag_done",
                "wqb_ag_done",
                "wqa_ag_done",
                "gate_ag_done",
            ),
        }
        queues = {
            "ep_rs1_start": 'sparsecore:"0"',
            "ep_ag1_start": 'sparsecore:"0"',
            "ep_ag2_start": 'sparsecore:"0"',
            "ep_rs2_start": 'sparsecore:"0"',
            "w13_ag_start": 'sparsecore:"1"',
            "w2_ag_start": 'sparsecore:"1"',
            "wo_ag_start": 'sparsecore:"1"',
            "wqb_ag_start": 'sparsecore:"1"',
            "wqa_ag_start": 'sparsecore:"1"',
            "gate_ag_start": 'sparsecore:"1"',
        }
        collectives = {
            "ep_rs1_start": mao.AsyncCollectiveInfo("rs", "bf16", 16, 29360128),
            "ep_ag1_start": mao.AsyncCollectiveInfo("ag", "bf16", 16, 469762048),
            "ep_ag2_start": mao.AsyncCollectiveInfo("ag", "bf16", 16, 469762048),
            "ep_rs2_start": mao.AsyncCollectiveInfo("rs", "bf16", 16, 29360128),
            "w13_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 32, 469762048),
            "w2_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 32, 234881024),
            "wo_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 512, 117440512),
            "wqb_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 512, 37748736),
            "wqa_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 512, 11010048),
            "gate_ag_start": mao.AsyncCollectiveInfo("ag", "bf16", 512, 1835008),
        }
        graph = mao.make_schedule_graph(
            order=base_order,
            opcodes=opcodes,
            operands=operands,
            data_formatting=(
                "gte_ep1",
                "gte_w13",
                "gte_w2",
                "gte_wo",
                "gte_wqb",
                "gte_wqa",
                "gte_gate",
            ),
            queues=queues,
            collectives=collectives,
            is_while_body=True,
        )
        res = mao.reschedule(graph)
        mao.validate_order(graph, res.order)
        self.assertEqual(
            mao.fifo_violations(
                res.order, res.pairs, lambda p: queues.get(p.start)
            ),
            [],
        )
        pos = {name: i for i, name in enumerate(res.order)}
        # 32-way XxZ AGs stay hoisted at loop top before MLA / EP AG waits.
        self.assertLess(pos["w13_ag_start"], pos["mla_fwd0"])
        self.assertLess(pos["w2_ag_start"], pos["mla_fwd0"])
        # SC0 EP AG done still sinks to just before `use_ep_ag2`.
        self.assertEqual(pos["ep_ag2_done"], pos["use_ep_ag2"] - 1)
        # All 512-way SC1 BF16 AG starts launch strictly AFTER `use_ep_ag2`
        # and BEFORE `moe_gmm1`, ordered smallest-first (`gate -> wqa -> wqb -> wo`).
        self.assertLess(pos["use_ep_ag2"], pos["gate_ag_start"])
        self.assertLess(pos["gate_ag_start"], pos["wqa_ag_start"])
        self.assertLess(pos["wqa_ag_start"], pos["wqb_ag_start"])
        self.assertLess(pos["wqb_ag_start"], pos["wo_ag_start"])
        self.assertLess(pos["wo_ag_start"], pos["moe_gmm1"])


_SPLIT_INT64_PREFETCH_HLO = """
HloModule split_int64_prefetch, is_scheduled=true

%slice_row (stack: bf16[4,8,16], idx: s32[]) -> bf16[8,16] {
  %stack = bf16[4,8,16]{2,1,0} parameter(0)
  %idx = s32[] parameter(1)
  %zero = s32[] constant(0)
  %slice = bf16[1,8,16]{2,1,0} dynamic-slice(%stack, %idx, %zero, %zero), dynamic_slice_sizes={1,8,16}
  ROOT %row = bf16[8,16]{1,0} bitcast(%slice)
}

%ag_comp (x: bf16[8,16]) -> bf16[16,16] {
  %x = bf16[8,16]{1,0} parameter(0)
  ROOT %ag = bf16[16,16]{1,0} all-gather(%x), channel_id=1, replica_groups={{0,1}}, dimensions={0}, use_global_device_ids=true
}

%loop_body (state: (bf16[16,16], bf16[16,16], bf16[4,8,16], u32[], u32[])) -> (bf16[16,16], bf16[16,16], bf16[4,8,16], u32[], u32[]) {
  %state = (bf16[16,16]{1,0}, bf16[16,16]{1,0}, bf16[4,8,16]{2,1,0}, u32[], u32[]) parameter(0)
  %act = bf16[16,16]{1,0} get-tuple-element(%state), index=0
  %cur_w = bf16[16,16]{1,0} get-tuple-element(%state), index=1
  %dot = bf16[16,16]{1,0} dot(%act, %cur_w), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %w_stack = bf16[4,8,16]{2,1,0} get-tuple-element(%state), index=2
  %row_hi = u32[] get-tuple-element(%state), index=3
  %row_lo = u32[] get-tuple-element(%state), index=4
  %one = u32[] constant(1)
  %zero_u32 = u32[] constant(0)
  %max_lo = u32[] constant(3)
  %next_lo = u32[] add(%row_lo, %one)
  %carry = pred[] compare(%next_lo, %row_lo), direction=LT
  %next_hi = u32[] select(%carry, %one, %zero_u32)
  %hi_lt = pred[] compare(%zero_u32, %next_hi), direction=LT
  %hi_eq = pred[] compare(%zero_u32, %next_hi), direction=EQ
  %lo_lt = pred[] compare(%max_lo, %next_lo), direction=LT
  %eq_and_lt = pred[] and(%hi_eq, %lo_lt)
  %clamp_or = pred[] or(%hi_lt, %eq_and_lt)
  %clamped_lo = u32[] select(%clamp_or, %max_lo, %next_lo)
  %next_idx = s32[] convert(%clamped_lo)
  %next_shard = bf16[8,16]{1,0} fusion(%w_stack, %next_idx), kind=kLoop, calls=%slice_row
  %ag_start = ((bf16[8,16]{1,0}), bf16[16,16]{1,0}) async-start(%next_shard), async_execution_thread="sparsecore", calls=%ag_comp, backend_config={"core_ids":["1"]}
  %ag_done = bf16[16,16]{1,0} async-done(%ag_start), async_execution_thread="sparsecore"
  ROOT %out = (bf16[16,16]{1,0}, bf16[16,16]{1,0}, bf16[4,8,16]{2,1,0}, u32[], u32[]) tuple(%dot, %ag_done, %w_stack, %next_hi, %next_lo)
}

%loop_cond (state: (bf16[16,16], bf16[16,16], bf16[4,8,16], u32[], u32[])) -> pred[] {
  %state = (bf16[16,16]{1,0}, bf16[16,16]{1,0}, bf16[4,8,16]{2,1,0}, u32[], u32[]) parameter(0)
  %row_lo = u32[] get-tuple-element(%state), index=4
  %limit = u32[] constant(4)
  ROOT %lt = pred[] compare(%row_lo, %limit), direction=LT
}

ENTRY %main (init: (bf16[16,16], bf16[16,16], bf16[4,8,16], u32[], u32[])) -> (bf16[16,16], bf16[16,16], bf16[4,8,16], u32[], u32[]) {
  %init = (bf16[16,16]{1,0}, bf16[16,16]{1,0}, bf16[4,8,16]{2,1,0}, u32[], u32[]) parameter(0)
  ROOT %loop = (bf16[16,16]{1,0}, bf16[16,16]{1,0}, bf16[4,8,16]{2,1,0}, u32[], u32[]) while(%init), condition=%loop_cond, body=%loop_body
}
"""


class SplitInt64PrefetchHoistTest(absltest.TestCase):

  def _reschedule_loop_body(self, **kwargs):
    module = _hlo.hlo_module_from_text(_SPLIT_INT64_PREFETCH_HLO)
    results = {
        name: (graph, res)
        for name, graph, res in mao.transform_module(module, **kwargs)
    }
    self.assertIn("loop_body", results)
    return results["loop_body"]

  def test_default_blocks_prefetched_all_gather_at_clamp_or(self):
    self.assertNotIn("kOr", mao._DATA_FORMATTING_OPCODES)
    _, result = self._reschedule_loop_body()
    order = list(result.order)
    self.assertNotIn("clamp_or", result.start_bundles["ag_start"])
    self.assertEqual(result.start_probes["ag_start"].blocker, "clamp_or")
    self.assertLess(order.index("dot"), order.index("ag_start"))

  def test_allow_kor_hoists_prefetched_all_gather_across_clamp_or(self):
    _, result = self._reschedule_loop_body(allow_kor=True)
    order = list(result.order)
    self.assertIn("clamp_or", result.start_bundles["ag_start"])
    self.assertIsNone(result.start_probes["ag_start"].blocker)
    self.assertLess(order.index("clamp_or"), order.index("dot"))
    self.assertLess(order.index("ag_start"), order.index("dot"))
    self.assertGreater(order.index("ag_done"), order.index("dot"))

  def test_maybe_register_forwards_allow_kor(self):
    for allow_kor in (False, True):
      cfg = TpuGraphTrainerCompileConfig(
          max_async_overlap=True, max_async_overlap_allow_kor=allow_kor
      )
      with mock.patch.object(
          jex_xla, "register_hlo_module_transformation"
      ) as register:
        post_sched_pass.maybe_register(cfg)
      transform = register.call_args.args[0]
      module = mock.Mock(name="step_mod")
      module.name = "step_mod"
      res = mock.Mock(pairs=(mock.Mock(),))
      with mock.patch(
          "jax._src.lib.hlo.HloModule.from_serialized_hlo_module_proto",
          return_value=module,
      ), mock.patch.object(
          mao, "async_issuing_body_names", return_value={"b"}
      ), mock.patch.object(
          mao, "transform_module", return_value=[("b", None, res)]
      ) as tm, mock.patch.object(
          mao, "restamp_send_recv_aggregation", return_value=b"ok"
      ):
        self.assertEqual(transform(b""), b"ok")
      tm.assert_called_once_with(module, allow_kor=allow_kor)


if __name__ == "__main__":
  absltest.main()
