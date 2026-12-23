from unittest import mock

from absl.testing import absltest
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


if __name__ == "__main__":
  absltest.main()
