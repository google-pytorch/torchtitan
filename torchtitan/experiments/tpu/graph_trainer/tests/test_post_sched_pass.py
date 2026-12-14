import os
from unittest import mock

from absl.testing import absltest
import jax.extend.xla as jex_xla

from torchtitan.experiments.tpu.graph_trainer import post_sched_pass


class MaybeRegisterTest(absltest.TestCase):

  def _register(self, env):
    with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
        jex_xla, "register_hlo_module_transformation"
    ) as register:
      post_sched_pass.maybe_register()
    return register

  def test_off_by_default(self):
    with mock.patch.dict(os.environ):
      os.environ.pop("TT_MAO_PASS", None)
      register = self._register({})
    register.assert_not_called()

  def test_on_registers_post_scheduler_transform_for_tpu(self):
    register = self._register({"TT_MAO_PASS": "1"})
    register.assert_called_once()
    kwargs = register.call_args.kwargs
    self.assertEqual(kwargs["stage"], jex_xla.PipelineStage.POST_SCHEDULER)
    self.assertEqual(kwargs["platforms"], "tpu")

  def test_skips_modules_not_named_in_tt_mao_modules(self):
    register = self._register(
        {"TT_MAO_PASS": "1", "TT_MAO_MODULES": "forward_to_copy,other"}
    )
    transform = register.call_args.args[0]
    module = mock.Mock()
    module.name = "jit_unrelated"
    with mock.patch(
        "jax._src.lib.hlo.HloModule.from_serialized_hlo_module_proto",
        return_value=module,
    ):
      self.assertIsNone(transform(b""))

  def test_with_trainer_clears_after_first_step(self):
    trainer = mock.Mock()
    step = trainer.train_step
    with mock.patch.dict(os.environ, {"TT_MAO_PASS": "1"}), mock.patch.object(
        jex_xla, "register_hlo_module_transformation"
    ) as register, mock.patch.object(
        jex_xla, "clear_hlo_module_transformation"
    ) as clear, mock.patch.object(
        post_sched_pass.faulthandler, "dump_traceback_later"
    ) as arm, mock.patch.object(
        post_sched_pass.faulthandler, "cancel_dump_traceback_later"
    ) as cancel:
      post_sched_pass.maybe_register(trainer)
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
