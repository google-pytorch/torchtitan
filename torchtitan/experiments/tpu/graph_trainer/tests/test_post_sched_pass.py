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

# Scheduled while-body HLO mirroring scan_{forward,backward}_weight_prefetch on
# TPU: XLA legalizes int64 clamp_{max,min}(row +/- 1, bound) into split-u32
# compare/and/or/select ops scheduled near the bottom of the loop body next to
# the prefetched SparseCore weight all-gather.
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


class SplitInt64PrefetchHoistTest(absltest.TestCase):

  def _reschedule_loop_body(self):
    module = _hlo.hlo_module_from_text(_SPLIT_INT64_PREFETCH_HLO)
    results = {
        name: (graph, res) for name, graph, res in mao.transform_module(module)
    }
    self.assertIn("loop_body", results)
    return results["loop_body"]

  def test_hoists_prefetched_all_gather_across_split_u32_int64_clamp_or(self):
    _, result = self._reschedule_loop_body()
    order = list(result.order)
    self.assertIn("clamp_or", result.start_bundles["ag_start"])
    self.assertIsNone(result.start_probes["ag_start"].blocker)
    self.assertLess(order.index("clamp_or"), order.index("dot"))
    self.assertLess(order.index("ag_start"), order.index("dot"))
    self.assertGreater(order.index("ag_done"), order.index("dot"))

  def test_without_kor_prefetched_all_gather_is_blocked_by_clamp_or(self):
    # Negative control: without kOr in _DATA_FORMATTING_OPCODES, the split-u32
    # int64 clamp's `or` pins the prefetched weight all-gather behind `dot`.
    without_or = mao._DATA_FORMATTING_OPCODES - {"kOr"}
    with mock.patch.object(mao, "_DATA_FORMATTING_OPCODES", without_or):
      _, result = self._reschedule_loop_body()
    order = list(result.order)
    self.assertNotIn("clamp_or", result.start_bundles["ag_start"])
    self.assertEqual(result.start_probes["ag_start"].blocker, "clamp_or")
    self.assertLess(order.index("dot"), order.index("ag_start"))


if __name__ == "__main__":
  absltest.main()
