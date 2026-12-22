"""Tests for torchtitan.experiments.tpu.profiling.step_marker."""

from unittest import mock

from absl.testing import absltest
import torch
from torchtitan.experiments.tpu.profiling import profiler_workaround  # pylint: disable=unused-import
from torchtitan.experiments.tpu.profiling import step_marker as step_marker_lib
import torchtitan.observability.profiler as torchtitan_profiler


class StepMarkerTest(absltest.TestCase):

  def tearDown(self):
    super().tearDown()
    step_marker_lib.set_torch_profiler_records_steps(False)

  def test_records_step_span_when_torch_profiler_does_not(self):
    with mock.patch.object(
        torch.profiler, "record_function", wraps=torch.profiler.record_function
    ) as record_function:
      with step_marker_lib.training_step_marker(7):
        pass

    record_function.assert_called_once_with("ProfilerStep#7")

  def test_records_nothing_when_torch_profiler_records_steps(self):
    step_marker_lib.set_torch_profiler_records_steps(True)
    with mock.patch.object(
        torch.profiler, "record_function"
    ) as record_function:
      with step_marker_lib.training_step_marker(7):
        pass

    record_function.assert_not_called()

  def test_torchtitan_profiler_owns_steps_only_while_entered(self):
    profiler = torchtitan_profiler.Profiler(
        torchtitan_profiler.Profiler.Config(
            trace=torchtitan_profiler.KinetoTraceProfiler.Config(
                freq=4,
                warmup=1,
                active=1,
            ),
        ),
        global_step=0,
        base_folder=self.create_tempdir().full_path,
    )
    with mock.patch.object(
        torch.profiler, "record_function", wraps=torch.profiler.record_function
    ) as record_function:
      with mock.patch("torch.distributed.get_rank", return_value=0):
        with profiler:
          with step_marker_lib.training_step_marker(1):
            pass
      with step_marker_lib.training_step_marker(2):
        pass

    # torch.profiler records its own ProfilerStep spans while it runs.
    self.assertNotIn(
        mock.call("ProfilerStep#1"), record_function.call_args_list
    )
    self.assertIn(mock.call("ProfilerStep#2"), record_function.call_args_list)


if __name__ == "__main__":
  absltest.main()
