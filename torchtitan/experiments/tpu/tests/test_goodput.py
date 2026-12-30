"""Tests for goodput recording and monitoring in the TPU trainers."""

import contextlib
import dataclasses
import datetime
import inspect
import os
from unittest import mock

from absl.testing import absltest
from torchtitan.components import checkpointer as checkpointer_lib
from torchtitan.experiments.tpu import config_manager
from torchtitan.experiments.tpu import goodput
from torchtitan.experiments.tpu.checkpointer.mtc_dcp import MTCCheckpointManager
from torchtitan.experiments.tpu.goodput import checkpointer as goodput_checkpointer
from torchtitan.experiments.tpu.goodput import goodput as goodput_module

_GoodputConfig = goodput.GoodputConfig


class _GoodputTestCase(absltest.TestCase):
  """Runs each test as global rank 0 of a fresh, uninitialized job."""

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "8"})
    )
    self.enter_context(
        mock.patch.object(
            goodput_module.dist, "is_initialized", return_value=False
        )
    )
    self.goodput_lib = mock.MagicMock()
    self.monitoring_lib = mock.MagicMock()
    self.enter_context(
        mock.patch.object(
            goodput_module,
            "_import_goodput",
            return_value=(self.goodput_lib, self.monitoring_lib),
        )
    )
    self.addCleanup(goodput.shutdown)
    self.sleep = self.enter_context(
        mock.patch.object(goodput_module.time, "sleep")
    )
    self.enter_context(
        mock.patch.object(goodput_module, "_warned_unknown_rank", False)
    )

  @property
  def recorder(self):
    return self.goodput_lib.GoodputRecorder.return_value

  @property
  def monitor(self):
    return self.monitoring_lib.GoodputMonitor.return_value


class InitializeTest(_GoodputTestCase):

  def test_disabled_by_default(self):
    goodput.initialize(goodput.GoodputConfig())
    self.assertFalse(goodput.enabled())
    goodput.record_start(goodput.GoodputEvent.JOB)
    self.goodput_lib.GoodputRecorder.assert_not_called()

  def test_creates_recorder_on_lead_process(self):
    goodput.initialize(
        goodput.GoodputConfig(enable_goodput_recording=True, job_name="run")
    )
    self.assertTrue(goodput.enabled())
    self.assertEqual(goodput_module._job_name, "run")  # pylint: disable=protected-access
    self.goodput_lib.GoodputRecorder.assert_called_once_with(
        job_name="run", logger_name="goodput_run", logging_enabled=True
    )

  def test_no_recorder_on_other_ranks(self):
    with mock.patch.dict(os.environ, {"RANK": "3"}):
      goodput.initialize(
          goodput.GoodputConfig(enable_goodput_recording=True, job_name="run")
      )
    self.assertFalse(goodput.enabled())
    self.goodput_lib.GoodputRecorder.assert_not_called()

  def test_no_recorder_when_multi_process_rank_is_unknown(self):
    with mock.patch.dict(os.environ, {"WORLD_SIZE": "8"}), mock.patch.object(
        goodput_module.logger, "warning"
    ) as warning:
      del os.environ["RANK"]
      goodput.initialize(goodput.GoodputConfig(enable_goodput_recording=True))
      self.assertFalse(goodput_module._is_lead_process())  # pylint: disable=protected-access
    self.assertFalse(goodput.enabled())
    # Warned once, although the rank was checked twice.
    warning.assert_called_once()
    self.assertIn("RANK is unset", warning.call_args.args[0])
    self.assertIn("disabled for this run", warning.call_args.args[0])

  def test_default_job_name_is_timestamped(self):
    goodput.initialize(goodput.GoodputConfig(enable_goodput_recording=True))
    self.assertStartsWith(goodput_module._job_name, "torchtitan_")  # pylint: disable=protected-access

  def test_missing_library_disables_recording(self):
    with mock.patch.object(
        goodput_module, "_import_goodput", return_value=None
    ):
      goodput.initialize(goodput.GoodputConfig(enable_goodput_recording=True))
    self.assertFalse(goodput.enabled())

  def test_recorder_construction_failure_is_swallowed(self):
    self.goodput_lib.GoodputRecorder.side_effect = RuntimeError("no creds")
    goodput.initialize(goodput.GoodputConfig(enable_goodput_recording=True))
    self.assertFalse(goodput.enabled())

  def test_training_preparation_drops_recorder_of_other_ranks(self):
    goodput.initialize(goodput.GoodputConfig(enable_goodput_recording=True))
    recorder = self.recorder
    with mock.patch.object(
        goodput_module.dist, "is_initialized", return_value=True
    ), mock.patch.object(goodput_module.dist, "get_rank", return_value=2):
      goodput.start_training_preparation()
    self.assertFalse(goodput.enabled())
    recorder.record_training_preparation_start_time.assert_not_called()

  def test_shutdown_flushes(self):
    goodput.initialize(goodput.GoodputConfig(enable_goodput_recording=True))
    recorder = self.recorder
    goodput.shutdown()
    recorder.flush.assert_called_once()
    self.assertFalse(goodput.enabled())


class RecordTest(_GoodputTestCase):

  def setUp(self):
    super().setUp()
    goodput.initialize(
        goodput.GoodputConfig(enable_goodput_recording=True, job_name="run")
    )

  def test_record_start_and_end(self):
    goodput.record_start(goodput.GoodputEvent.TPU_INIT)
    goodput.record_end(goodput.GoodputEvent.TPU_INIT)
    self.recorder.record_tpu_init_start_time.assert_called_once()
    self.recorder.record_tpu_init_end_time.assert_called_once()

  def test_recorder_errors_are_swallowed(self):
    self.recorder.record_job_start_time.side_effect = RuntimeError("quota")
    goodput.record_start(goodput.GoodputEvent.JOB)

  def test_maybe_record_skips_end_on_exception(self):
    with self.assertRaises(ValueError):
      with goodput.maybe_record(goodput.GoodputEvent.TRAINING_PREPARATION):
        raise ValueError()
    self.recorder.record_training_preparation_start_time.assert_called_once()
    self.recorder.record_training_preparation_end_time.assert_not_called()

  def test_record_step_start(self):
    goodput.record_step_start(7)
    self.recorder.record_step_start_time.assert_called_once_with(7)
    # Training preparation was never started, so it is not ended either.
    self.recorder.record_training_preparation_end_time.assert_not_called()

  def test_first_step_ends_training_preparation(self):
    goodput.start_training_preparation()
    self.recorder.record_training_preparation_start_time.assert_called_once()
    goodput.record_step_start(1)
    goodput.record_step_start(2)
    self.recorder.record_training_preparation_end_time.assert_called_once()
    self.assertEqual(self.recorder.record_step_start_time.call_count, 2)

  def test_data_loading_wraps_each_batch(self):
    batches = list(goodput.record_data_loading(iter([1, 2])))
    self.assertEqual(batches, [1, 2])
    # One start per fetch, including the final one that hits StopIteration.
    self.assertEqual(self.recorder.record_data_loading_start_time.call_count, 3)
    self.assertEqual(self.recorder.record_data_loading_end_time.call_count, 2)

  def test_data_loading_propagates_errors(self):
    def failing():
      yield 1
      raise RuntimeError("dataloader exhausted")

    iterator = goodput.record_data_loading(failing())
    self.assertEqual(next(iterator), 1)
    with self.assertRaisesRegex(RuntimeError, "exhausted"):
      next(iterator)

  def test_custom_badput_wrapper(self):
    fn = mock.Mock(return_value="saved")
    wrapped = goodput.wrap_with_custom_badput(
        fn,
        goodput.EVAL_BADPUT,
        should_record=lambda curr_step, last_step=False: curr_step % 5 == 0,
    )
    self.assertEqual(wrapped(3), "saved")
    self.recorder.record_custom_badput_event_start_time.assert_not_called()
    self.assertEqual(wrapped(5, last_step=True), "saved")
    fn.assert_called_with(5, last_step=True)
    self.recorder.record_custom_badput_event_start_time.assert_called_once_with(
        custom_badput_event_type="eval"
    )
    self.recorder.record_custom_badput_event_end_time.assert_called_once_with(
        custom_badput_event_type="eval"
    )

  def test_custom_badput_wrapper_is_passthrough_when_disabled(self):
    goodput.shutdown()
    fn = mock.Mock(return_value=1)
    wrapped = goodput.wrap_with_custom_badput(fn, goodput.EVAL_BADPUT)
    self.assertEqual(wrapped(), 1)
    self.recorder.record_custom_badput_event_start_time.assert_not_called()


class _FakeCheckpointer:
  """Mimics the parts of TorchTitan's DCP checkpointer that are wrapped."""

  def __init__(self, async_mode="disabled", interval=5):
    self.enable = True
    self.folder = "/tmp/ckpt"
    self.async_mode = async_mode
    self.interval = interval
    self.staging_future = None
    self.calls = []
    self.restore_step = None

  def _should_save(self, curr_step, last_step=False):
    return last_step or curr_step % self.interval == 0

  def maybe_wait_for_saving(self):
    self.calls.append("wait_for_saving")

  def _purge_stale_checkpoints(self, saving_step):
    self.calls.append(f"purge_{saving_step}")

  def save(self, curr_step, last_step=False):
    if not self._should_save(curr_step, last_step):
      return False
    self.maybe_wait_for_saving()
    self._purge_stale_checkpoints(saving_step=curr_step)
    if self.async_mode == "async_with_pinned_mem":
      self.staging_future = object()
    self.calls.append(f"save_{curr_step}")
    return True

  def maybe_wait_for_staging(self):
    self.staging_future = None
    self.calls.append("wait_for_staging")

  def load(self, step=-1):
    self.calls.append("load")
    return self.restore_step is not None

  def close(self):
    self.maybe_wait_for_staging()
    self.calls.append("close")


class CheckpointerTest(_GoodputTestCase):

  def setUp(self):
    super().setUp()
    goodput.initialize(
        goodput.GoodputConfig(enable_goodput_recording=True, job_name="run")
    )
    self.step = 0
    goodput.start_training_preparation()

  def _wrap(self, checkpointer):
    goodput.wrap_checkpointer(checkpointer, get_step=lambda: self.step)
    return checkpointer

  def _entries(self) -> list[dict[str, object]]:
    event_types = {
        "record_checkpoint_save_stats": "save",
        "record_checkpoint_restore_stats": "restore",
    }
    return [
        {"event_type": event_types[name], **kwargs}
        for name, _, kwargs in self.recorder.mock_calls
        if name in event_types
    ]

  def test_save_writes_native_entry_only_on_saving_steps(self):
    checkpointer = self._wrap(_FakeCheckpointer())
    self.assertFalse(checkpointer.save(3))
    self.assertEqual(self._entries(), [])
    self.assertTrue(checkpointer.save(5))
    (entry,) = self._entries()
    self.assertEqual(entry["event_type"], "save")
    self.assertEqual(entry["step"], 5)
    self.assertEqual(entry["directory"], "/tmp/ckpt")
    self.assertTrue(entry["synchronous"])
    # Every key expected by GoodputRecorder.record_checkpoint_save_stats.
    for key in (
        "checkpoint_manager_blocking_duration_secs",
        "wait_for_prev_duration_secs",
        "get_old_steps_duration_secs",
        "checkpointer_blocking_duration_secs",
        "checkpoint_manager_blocking_start_time",
    ):
      self.assertIn(key, entry)
    self.assertAlmostEqual(
        entry["checkpoint_manager_blocking_duration_secs"],
        entry["wait_for_prev_duration_secs"]
        + entry["get_old_steps_duration_secs"]
        + entry["checkpointer_blocking_duration_secs"],
    )
    self.assertEqual(
        checkpointer.calls, ["wait_for_saving", "purge_5", "save_5"]
    )
    # No custom badput for checkpoints any more.
    self.recorder.record_custom_badput_event_start_time.assert_not_called()

  def test_async_save_is_not_synchronous(self):
    checkpointer = self._wrap(_FakeCheckpointer(async_mode="async"))
    checkpointer.save(5)
    (entry,) = self._entries()
    self.assertFalse(entry["synchronous"])

  def test_last_step_save_is_recorded(self):
    checkpointer = self._wrap(_FakeCheckpointer())
    self.assertTrue(checkpointer.save(7, last_step=True))
    (entry,) = self._entries()
    self.assertEqual(entry["step"], 7)
    self.assertTrue(entry["synchronous"])
    self.assertIn("save_7", checkpointer.calls)

  def test_backup_save_is_forwarded_and_recorded(self):
    seen_calls = []

    class _BackupCheckpointer(_FakeCheckpointer):

      def _should_save(self, curr_step, last_step=False, backup=False):
        return backup or super()._should_save(curr_step, last_step)

      def save(self, curr_step, last_step=False, backup=False):
        seen_calls.append((curr_step, last_step, backup))
        return super().save(curr_step, last_step=last_step or backup)

    checkpointer = self._wrap(_BackupCheckpointer(interval=10))
    self.assertTrue(checkpointer.save(3, backup=True))
    self.assertEqual(seen_calls, [(3, False, True)])
    (entry,) = self._entries()
    self.assertEqual(entry["event_type"], "save")
    self.assertEqual(entry["step"], 3)

    # Without backup=True, step 4 (off-interval) is not saved or recorded.
    self.assertFalse(checkpointer.save(4))
    self.assertLen(self._entries(), 1)

  def test_last_step_async_and_pinned_saves_are_synchronous(self):
    for mode in ("async", "async_with_pinned_mem"):
      with self.subTest(async_mode=mode):
        self.recorder.reset_mock()
        checkpointer = self._wrap(_FakeCheckpointer(async_mode=mode))
        checkpointer.save(5, last_step=False)
        checkpointer.save(7, last_step=True)
        mid, final = self._entries()
        self.assertFalse(mid["synchronous"])
        self.assertTrue(final["synchronous"])

  def test_non_saving_step_flushes_pending_staging_immediately(self):
    checkpointer = self._wrap(
        _FakeCheckpointer(async_mode="async_with_pinned_mem")
    )
    checkpointer.save(5)
    self.step = 6
    checkpointer.maybe_wait_for_staging()  # held for step 6
    self.assertEqual([e["step"] for e in self._entries()], [5])
    self.assertFalse(checkpointer.save(6, last_step=False))
    save, staging = self._entries()
    self.assertEqual(save["step"], 5)
    self.assertEqual(staging["step"], 6)
    self.assertEqual(staging["wait_for_prev_duration_secs"], 0.0)
    self.assertFalse(staging["synchronous"])

  def test_pinned_staging_wait_gets_its_own_step(self):
    checkpointer = self._wrap(
        _FakeCheckpointer(async_mode="async_with_pinned_mem")
    )
    checkpointer.save(5)
    self.step = 6
    checkpointer.maybe_wait_for_staging()  # in flight: held for step 6
    checkpointer.maybe_wait_for_staging()  # nothing in flight
    self.assertEqual([e["step"] for e in self._entries()], [5])
    self.step = 7
    checkpointer.maybe_wait_for_staging()  # next step: step 6's wait is written
    save, staging = self._entries()
    self.assertEqual(save["step"], 5)
    self.assertEqual(staging["step"], 6)
    self.assertEqual(staging["wait_for_prev_duration_secs"], 0.0)
    self.assertFalse(staging["synchronous"])

  def test_finished_staging_is_not_recorded(self):
    fake = _FakeCheckpointer(async_mode="async_with_pinned_mem")
    checkpointer = self._wrap(fake)
    checkpointer.save(5)
    fake.staging_future = mock.Mock(done=mock.Mock(return_value=True))
    self.step = 6
    checkpointer.maybe_wait_for_staging()
    self.step = 7
    checkpointer.maybe_wait_for_staging()
    self.assertEqual([e["step"] for e in self._entries()], [5])

  def test_staging_wait_folds_into_same_step_save(self):
    checkpointer = self._wrap(
        _FakeCheckpointer(async_mode="async_with_pinned_mem", interval=1)
    )
    checkpointer.save(5)
    self.step = 6
    with mock.patch.object(
        goodput_checkpointer, "_utc_now", side_effect=[10.0, 12.5]
    ):
      checkpointer.maybe_wait_for_staging()  # 2.5 s wait on step 6
    checkpointer.save(6)
    entries = self._entries()
    self.assertEqual([e["step"] for e in entries], [5, 6])
    self.assertEqual(entries[1]["checkpoint_manager_blocking_start_time"], 10.0)
    self.assertGreaterEqual(entries[1]["wait_for_prev_duration_secs"], 2.5)

  def test_pending_staging_wait_is_written_at_close(self):
    checkpointer = self._wrap(
        _FakeCheckpointer(async_mode="async_with_pinned_mem")
    )
    checkpointer.save(5)
    self.step = 6
    checkpointer.maybe_wait_for_staging()
    checkpointer.close()
    self.assertEqual([e["step"] for e in self._entries()], [5, 6])

  def test_staging_wait_at_close_is_not_recorded(self):
    checkpointer = self._wrap(
        _FakeCheckpointer(async_mode="async_with_pinned_mem")
    )
    checkpointer.save(5)
    checkpointer.close()
    self.assertEqual([e["step"] for e in self._entries()], [5])
    self.assertEqual(checkpointer.calls[-2:], ["wait_for_staging", "close"])

  def test_restore_entry_uses_restored_step(self):
    fake = _FakeCheckpointer()

    def load(step=-1):
      del step
      self.step = 50  # The trainer's step is restored from the checkpoint.
      return True

    fake.load = load
    checkpointer = self._wrap(fake)
    self.assertTrue(checkpointer.load())
    # Load ends training preparation, so the two don't overlap.
    self.recorder.record_training_preparation_end_time.assert_called_once()
    (entry,) = self._entries()
    self.assertEqual(entry["event_type"], "restore")
    self.assertEqual(entry["step"], 50)
    self.assertEqual(
        entry["checkpoint_manager_duration_secs"],
        entry["checkpointer_duration_secs"],
    )

  def test_separate_staging_step_folds_into_save_and_keeps_restore_step(self):
    num_completed_steps = 0
    fake = _FakeCheckpointer(
        async_mode="async_with_pinned_mem", interval=1
    )

    def load(step=-1):
      del step
      nonlocal num_completed_steps
      num_completed_steps = 50
      return True

    fake.load = load
    goodput.wrap_checkpointer(
        fake,
        get_step=lambda: num_completed_steps,
        get_staging_step=lambda: num_completed_steps + 1,
    )

    self.assertTrue(fake.load())
    fake.save(50)
    # In optimizer_step() for step 51, maybe_wait_for_staging() runs before
    # num_completed_steps increments from 50 to 51.
    with mock.patch.object(
        goodput_checkpointer, "_utc_now", side_effect=[10.0, 12.5]
    ):
      fake.maybe_wait_for_staging()
    num_completed_steps = 51
    fake.save(51)

    entries = self._entries()
    self.assertEqual([e["event_type"] for e in entries], ["restore", "save", "save"])
    self.assertEqual([e["step"] for e in entries], [50, 50, 51])
    self.assertEqual(entries[2]["checkpoint_manager_blocking_start_time"], 10.0)
    self.assertGreaterEqual(entries[2]["wait_for_prev_duration_secs"], 2.5)

  def test_restore_directory_captured_from_load_checkpoint(self):
    fake = _FakeCheckpointer()
    fake.folder = "/local/ckpt"
    invoke_load_checkpoint = True

    def load_checkpoint(states, checkpoint_id, *, from_hf, from_quantized):
      del states, checkpoint_id, from_hf, from_quantized

    def load(step=-1):
      del step
      if invoke_load_checkpoint:
        fake._load_checkpoint(  # pylint: disable=protected-access
            {}, "gs://bucket/init", from_hf=False, from_quantized=False
        )
      self.step = 50
      return True

    fake._load_checkpoint = load_checkpoint  # pylint: disable=protected-access
    fake.load = load
    checkpointer = self._wrap(fake)
    self.assertTrue(checkpointer.load())
    (first,) = self._entries()
    self.assertEqual(first["directory"], "gs://bucket/init")

    # A subsequent load on the same wrapper that does not invoke
    # `_load_checkpoint` must fall back to `folder` without leaking
    # `gs://bucket/init`.
    invoke_load_checkpoint = False
    self.assertTrue(checkpointer.load())
    self.assertEqual(self._entries()[-1]["directory"], "/local/ckpt")

  def test_load_checkpoint_call_is_forwarded_unchanged(self):
    fake = _FakeCheckpointer()
    fake.folder = "/local/ckpt"
    calls = []
    load_args = [((), {})]

    def load():
      args, kwargs = load_args[0]
      fake._load_checkpoint(*args, **kwargs)  # pylint: disable=protected-access
      return True

    fake._load_checkpoint = (  # pylint: disable=protected-access
        lambda *args, **kwargs: calls.append((args, kwargs))
    )
    fake.load = load
    checkpointer = self._wrap(fake)

    # The id passed by keyword is captured.
    by_keyword = (({},), {"checkpoint_id": "gs://bucket/ft", "from_hf": False})
    load_args[0] = by_keyword
    self.assertTrue(checkpointer.load())
    self.assertEqual(self._entries()[-1]["directory"], "gs://bucket/ft")
    # A call shape without the id still loads and falls back to `folder`.
    renamed = ((), {"path": "gs://bucket/renamed"})
    load_args[0] = renamed
    self.assertTrue(checkpointer.load())
    self.assertEqual(self._entries()[-1]["directory"], "/local/ckpt")
    self.assertEqual(calls, [by_keyword, renamed])

  def test_no_restore_entry_without_a_checkpoint(self):
    checkpointer = self._wrap(_FakeCheckpointer())
    self.assertFalse(checkpointer.load())
    self.recorder.record_training_preparation_end_time.assert_called_once()
    self.assertEqual(self._entries(), [])

  def test_failed_save_writes_nothing(self):
    fake = _FakeCheckpointer()

    def broken_save(curr_step, last_step=False):
      raise OSError("disk full")

    fake.save = broken_save
    checkpointer = self._wrap(fake)
    with self.assertRaises(OSError):
      checkpointer.save(5)
    self.assertEqual(self._entries(), [])

  def test_passthrough_on_other_ranks(self):
    goodput.shutdown()
    checkpointer = self._wrap(_FakeCheckpointer())
    self.assertTrue(checkpointer.save(5))
    self.assertEqual(self._entries(), [])

  def test_write_failure_is_swallowed(self):
    self.recorder.record_checkpoint_save_stats.side_effect = RuntimeError(
        "quota"
    )
    checkpointer = self._wrap(_FakeCheckpointer())
    self.assertTrue(checkpointer.save(5))

  def test_non_positive_checkpoint_durations_are_dropped(self):
    goodput_module.record_checkpoint_save_stats(
        step=6,
        directory="/tmp/ckpt",
        checkpoint_manager_blocking_start_time=30.0,
        checkpoint_manager_blocking_duration_secs=0.0,
    )
    goodput_module.record_checkpoint_restore_stats(
        step=6,
        directory="/tmp/ckpt",
        checkpoint_manager_start_time=30.0,
        checkpoint_manager_duration_secs=-1.0,
    )
    self.assertEqual(self._entries(), [])

  def test_missing_checkpoint_api_warns_once(self):
    with (
        mock.patch.object(goodput_module, "_recorder", object()),
        mock.patch.object(goodput_module.logger, "warning") as warning,
    ):
      goodput_module.record_checkpoint_save_stats(
          step=6,
          directory="/tmp/ckpt",
          checkpoint_manager_blocking_start_time=30.0,
          checkpoint_manager_blocking_duration_secs=1.5,
      )
      goodput_module.record_checkpoint_restore_stats(
          step=6,
          directory="/tmp/ckpt",
          checkpoint_manager_start_time=30.0,
          checkpoint_manager_duration_secs=2.0,
      )
    warning.assert_called_once()
    self.assertIn("ml-goodput-measurement>=0.3.0", warning.call_args.args[0])
    self.assertEqual(
        warning.call_args.args[1], "record_checkpoint_save_stats"
    )

  def test_real_recorder_and_calculator_integration(self):
    # Exercises GoodputCheckpointer through the real 0.3.0 GoodputRecorder and
    # GoodputCalculator across sync, async, pinned (step N + N+1) and restore.
    try:
      from ml_goodput_measurement import goodput as goodput_lib  # pylint: disable=g-import-not-at-top
    except ImportError:
      self.skipTest("ml-goodput-measurement is not installed")

    class _InMemoryCloudLogger:

      def __init__(self):
        self.entries = []

      def write_cloud_logging_entry(self, entry):
        self.entries.append(entry)

      def read_new_entries(
          self, last_entry_info, end_time, overlap_seconds, known_entry_ids,
          start_time=None,
      ):
        del last_entry_info, end_time, overlap_seconds, known_entry_ids
        del start_time
        ts = datetime.datetime.now(datetime.timezone.utc)
        ids = [(f"id-{i}", ts) for i in range(len(self.entries))]
        return list(self.entries), (ts, ids[-1][0]), ids

    mem_logger = _InMemoryCloudLogger()
    recorder = goodput_lib.GoodputRecorder(
        job_name="run",
        logger_name="goodput_run",
        logging_enabled=True,
        cloud_logger=mem_logger,
    )
    t0 = 1_700_000_000.0
    dt = lambda offset: datetime.datetime.fromtimestamp(
        t0 + offset, tz=datetime.timezone.utc
    )
    with mock.patch.object(goodput_module, "_recorder", recorder):
      recorder.record_job_start_time(dt(0))
      # Restore (3 s) inside [1, 4].
      fake_load = _FakeCheckpointer()
      fake_load.load = lambda step=-1: (setattr(self, "step", 1) or True)
      wrapped_load = self._wrap(fake_load)
      with mock.patch.object(
          goodput_checkpointer, "_utc_now", side_effect=[t0 + 1.0, t0 + 4.0]
      ):
        self.assertTrue(wrapped_load.load())
      # Step 1 [5, 17]: sync save of 2 s inside [10, 12].
      recorder.record_step_start_time(1, dt(5))
      sync_ckpt = self._wrap(
          _FakeCheckpointer(async_mode="disabled", interval=1)
      )
      with mock.patch.object(
          goodput_checkpointer,
          "_utc_now",
          side_effect=[t0 + 10.0] * 5 + [t0 + 12.0],
      ):
        self.assertTrue(sync_ckpt.save(1))
      # Step 2 [17, 29]: async save of 1 s inside [22, 23].
      recorder.record_step_start_time(2, dt(17))
      async_ckpt = self._wrap(_FakeCheckpointer(async_mode="async", interval=2))
      with mock.patch.object(
          goodput_checkpointer,
          "_utc_now",
          side_effect=[t0 + 22.0] * 5 + [t0 + 23.0],
      ):
        self.assertTrue(async_ckpt.save(2))
      # Step 3 [29, 41]: pinned save of 0.5 s inside [34, 34.5].
      recorder.record_step_start_time(3, dt(29))
      pinned_ckpt = self._wrap(
          _FakeCheckpointer(async_mode="async_with_pinned_mem", interval=3)
      )
      with mock.patch.object(
          goodput_checkpointer,
          "_utc_now",
          side_effect=[t0 + 34.0] * 5 + [t0 + 34.5],
      ):
        self.assertTrue(pinned_ckpt.save(3))
      # Step 4 [41, 55]: pinned staging wait of 1.5 s inside [45, 46.5],
      # flushed immediately by non-saving save(4).
      recorder.record_step_start_time(4, dt(41))
      self.step = 4
      with mock.patch.object(
          goodput_checkpointer, "_utc_now", side_effect=[t0 + 45.0, t0 + 46.5]
      ):
        pinned_ckpt.maybe_wait_for_staging()
      self.assertFalse(pinned_ckpt.save(4))
      recorder.record_job_end_time(dt(55))

    calc = goodput_lib.GoodputCalculator(
        job_name="run",
        logger_name="goodput_run",
        cloud_logger=mem_logger,
        cache_dir=self.create_tempdir().full_path,
    )
    _, badput, last_step = calc.get_job_goodput(include_badput_breakdown=True)
    self.assertEqual(last_step, 4)
    # Total job time = 55 s; saves = 5.0 s (2+1+0.5+1.5); restore = 3.0 s.
    self.assertAlmostEqual(
        badput[goodput_lib.BadputType.UNPRODUCTIVE_CHECKPOINT_SAVE_TIME],
        5.0 / 55.0 * 100.0,
        delta=0.1,
    )
    self.assertAlmostEqual(
        badput[goodput_lib.BadputType.UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME],
        3.0 / 55.0 * 100.0,
        delta=0.1,
    )

  def test_missing_method_warns_and_rest_still_records(self):
    fake = _FakeCheckpointer()
    # As if upstream renamed it.
    fake.maybe_wait_for_saving = None
    with mock.patch.object(goodput_checkpointer.logger, "warning") as warning:
      checkpointer = self._wrap(fake)
    warning.assert_called_once()
    self.assertIn("maybe_wait_for_saving", warning.call_args.args)
    # The original attribute is left alone; saves are still recorded.
    self.assertIsNone(checkpointer.maybe_wait_for_saving)
    fake.maybe_wait_for_saving = lambda: None
    self.assertTrue(checkpointer.save(5))
    (entry,) = self._entries()
    self.assertEqual(entry["wait_for_prev_duration_secs"], 0.0)

  def test_no_warning_when_all_methods_exist(self):
    with mock.patch.object(goodput_checkpointer.logger, "warning") as warning:
      self._wrap(_FakeCheckpointer())
    warning.assert_not_called()

  def test_checkpointer_without_should_save_is_not_wrapped(self):

    class NoShouldSave:

      def save(self, curr_step, last_step=False):
        del curr_step, last_step

    fake = NoShouldSave()
    with mock.patch.object(goodput_checkpointer.logger, "warning") as warning:
      self.assertIsNone(
          goodput.wrap_checkpointer(fake, get_step=lambda: self.step)
      )
    warning.assert_called_once()
    self.assertIn("_should_save", warning.call_args.args[0])
    self.assertNotIn("save", vars(fake))

  def test_real_checkpointer_has_wrapped_api(self):
    # An upstream rename should fail here instead of silently dropping a
    # checkpoint badput bucket at runtime.
    for manager in (checkpointer_lib.CheckpointManager, MTCCheckpointManager):
      for name in goodput_checkpointer.WRAPPED_METHODS:
        self.assertTrue(callable(getattr(manager, name, None)), name)
      annotations = {}
      for cls in reversed(manager.__mro__):
        annotations.update(getattr(cls, "__annotations__", {}))
      for name in goodput_checkpointer.READ_ATTRIBUTES:
        self.assertIn(name, annotations)
      # `_should_save` binds both (curr_step, last_step) and backup=True.
      inspect.signature(manager._should_save).bind(None, 5, False)  # pylint: disable=protected-access
      # `_load_checkpoint` accepts `(states, checkpoint_id, from_hf=, ...)`.
      inspect.signature(manager._load_checkpoint).bind(  # pylint: disable=protected-access
          None, {}, "/tmp/ckpt", from_hf=False, from_quantized=False
      )
    inspect.signature(MTCCheckpointManager._should_save).bind(
        None, 5, False, backup=True
    )  # pylint: disable=protected-access

  def test_should_save_signature_change_falls_back_to_plain_save(self):
    fake = _FakeCheckpointer()
    fake._should_save = lambda curr_step: True  # pylint: disable=protected-access

    def save(curr_step, last_step=False):
      del last_step
      fake.calls.append(f"save_{curr_step}")
      return True

    fake.save = save
    checkpointer = self._wrap(fake)
    with mock.patch.object(goodput_checkpointer.logger, "warning") as warning:
      self.assertTrue(checkpointer.save(5))
      self.assertTrue(checkpointer.save(10))
    self.assertEqual(self._entries(), [])
    self.assertIn("save_5", fake.calls)
    warning.assert_called_once()


class MonitorTest(_GoodputTestCase):

  def _config(self, **kwargs):
    return goodput.GoodputConfig(
        enable_goodput_recording=True,
        enable_goodput_monitoring=True,
        job_name="run",
        **kwargs,
    )

  def test_disabled_monitoring_does_nothing(self):
    with goodput.maybe_monitor_goodput(goodput.GoodputConfig(), "/tmp/tb"):
      pass
    self.monitoring_lib.GoodputMonitor.assert_not_called()

  def test_starts_and_stops_cumulative_uploader(self):
    config = self._config(tensorboard_dir="gs://bucket/tb")
    goodput.initialize(config)
    with goodput.maybe_monitor_goodput(config, "/tmp/tb"):
      self.monitor.start_goodput_uploader.assert_called_once()
      self.monitor.stop_goodput_uploader.assert_not_called()
    self.monitor.stop_goodput_uploader.assert_called_once()
    self.monitor.start_rolling_window_goodput_uploader.assert_not_called()
    kwargs = self.monitoring_lib.GoodputMonitor.call_args.kwargs
    self.assertEqual(kwargs["job_name"], "run")
    self.assertEqual(kwargs["logger_name"], "goodput_run")
    self.assertEqual(kwargs["tensorboard_dir"], "gs://bucket/tb")
    self.assertTrue(kwargs["include_badput_breakdown"])
    # Deprecated step-deviation uploader options are not passed; step time
    # deviation comes from the cumulative / rolling-window uploaders.
    self.assertNotIn("include_step_deviation", kwargs)
    self.assertNotIn("step_deviation_interval_seconds", kwargs)
    self.monitor.start_step_deviation_uploader.assert_not_called()
    self.monitoring_lib.GCPOptions.assert_called_once_with(
        enable_gcp_goodput_metrics=True
    )

  def test_no_wait_before_final_flush_by_default(self):
    config = self._config(enable_rolling_window_goodput=True)
    goodput.initialize(config)
    with goodput.maybe_monitor_goodput(config, "/tmp/tb"):
      pass
    self.sleep.assert_not_called()
    self.monitor.stop_goodput_uploader.assert_called_once()

  def test_waits_for_last_entries_before_final_flush(self):
    config = self._config(
        enable_rolling_window_goodput=True, final_flush_delay_seconds=7
    )
    goodput.initialize(config)
    order = mock.Mock()
    order.attach_mock(self.sleep, "sleep")
    order.attach_mock(self.monitor.stop_rolling_window_goodput_uploader, "roll")
    order.attach_mock(self.monitor.stop_goodput_uploader, "cumulative")
    with goodput.maybe_monitor_goodput(config, "/tmp/tb"):
      self.sleep.assert_not_called()
    self.assertEqual(
        order.mock_calls,
        [mock.call.sleep(7), mock.call.roll(), mock.call.cumulative()],
    )

  def test_no_wait_without_monitor(self):
    with goodput.maybe_monitor_goodput(goodput.GoodputConfig(), "/tmp/tb"):
      pass
    self.sleep.assert_not_called()

  def test_default_tensorboard_dir(self):
    config = self._config()
    goodput.initialize(config)
    with goodput.maybe_monitor_goodput(config, "/tmp/tb"):
      pass
    kwargs = self.monitoring_lib.GoodputMonitor.call_args.kwargs
    self.assertEqual(kwargs["tensorboard_dir"], "/tmp/tb")

  def test_rolling_window_uploader(self):
    config = self._config(
        enable_rolling_window_goodput=True, rolling_windows_seconds=(60, 120)
    )
    goodput.initialize(config)
    with goodput.maybe_monitor_goodput(config, "/tmp/tb"):
      self.monitor.start_rolling_window_goodput_uploader.assert_called_once_with(
          [60, 120]
      )
    self.monitor.stop_rolling_window_goodput_uploader.assert_called_once()
    self.monitor.stop_goodput_uploader.assert_called_once()

  def test_stops_uploader_when_training_fails(self):
    config = self._config()
    goodput.initialize(config)
    with self.assertRaises(ValueError):
      with goodput.maybe_monitor_goodput(config, "/tmp/tb"):
        raise ValueError()
    self.monitor.stop_goodput_uploader.assert_called_once()

  def test_start_failure_does_not_interrupt_training(self):
    self.monitor.start_goodput_uploader.side_effect = RuntimeError("no creds")
    config = self._config()
    goodput.initialize(config)
    ran = False
    with goodput.maybe_monitor_goodput(config, "/tmp/tb"):
      ran = True
    self.assertTrue(ran)
    self.monitor.stop_goodput_uploader.assert_not_called()

  def test_no_monitor_on_other_ranks(self):
    with mock.patch.dict(os.environ, {"RANK": "1"}):
      with goodput.maybe_monitor_goodput(self._config(), "/tmp/tb"):
        pass
    self.monitoring_lib.GoodputMonitor.assert_not_called()


class TPUTrainerHooksTest(_GoodputTestCase):
  """The goodput hooks of the regular TPUTrainer and its engine (train.py)."""

  def setUp(self):
    super().setUp()
    from torchtitan.experiments.tpu import train as train_module  # pylint: disable=g-import-not-at-top

    self.train_module = train_module
    # Skips the heavy Trainer.__init__; the hooks only use `engine` and
    # `validator`.
    self.trainer = train_module.TPUTrainer.__new__(train_module.TPUTrainer)
    self.trainer.engine = mock.Mock(num_completed_steps=0)
    self.trainer.validator = None
    # A clock that advances 1 s per read, so every timed call has a duration.
    self.enter_context(
        mock.patch.object(
            goodput_checkpointer,
            "_utc_now",
            side_effect=(100.0 + i for i in range(1000)),
        )
    )
    goodput.initialize(
        goodput.GoodputConfig(enable_goodput_recording=True, job_name="run")
    )

  def test_engine_records_tpu_init_then_starts_preparation(self):
    engine_cls = self.train_module.TpuTrainingEngine
    engine = engine_cls.__new__(engine_cls)
    order = mock.Mock()
    order.attach_mock(self.recorder.record_tpu_init_start_time, "init_start")
    order.attach_mock(self.recorder.record_tpu_init_end_time, "init_end")
    order.attach_mock(
        self.recorder.record_training_preparation_start_time, "prep_start"
    )
    base_init = mock.Mock()
    order.attach_mock(base_init, "base_init")
    with mock.patch.object(
        self.train_module.TrainingEngine,
        "_initialize_distributed_runtime",
        base_init,
    ):
      engine._initialize_distributed_runtime()  # pylint: disable=protected-access
    self.assertEqual(
        order.mock_calls,
        [
            mock.call.init_start(),
            mock.call.base_init(),
            mock.call.init_end(),
            mock.call.prep_start(),
        ],
    )

  def test_staging_wait_is_folded_into_the_next_save_step(self):
    checkpointer = _FakeCheckpointer(async_mode="async_with_pinned_mem")
    self.trainer.engine.checkpointer = checkpointer
    goodput.wrap_trainer_badput(self.trainer)
    engine = self.trainer.engine
    engine.num_completed_steps = 5
    self.assertTrue(checkpointer.save(5))  # Leaves a staging copy in flight.
    self.recorder.reset_mock()
    # Step 6: optimizer_step() waits for staging before the step counter
    # increments, then save() runs on the completed step.
    checkpointer.maybe_wait_for_staging()
    engine.num_completed_steps = 6
    self.assertFalse(checkpointer.save(6))
    self.recorder.record_checkpoint_save_stats.assert_called_once()
    self.assertEqual(
        self.recorder.record_checkpoint_save_stats.call_args.kwargs["step"], 6
    )

  def test_nothing_is_wrapped_when_goodput_is_off(self):
    goodput.shutdown()
    fake = _FakeCheckpointer()
    self.trainer.engine.checkpointer = fake
    validator = mock.Mock()
    original_validate = validator.validate
    self.trainer.validator = validator
    goodput.wrap_trainer_badput(self.trainer)
    self.assertNotIn("save", vars(fake))
    self.assertIs(validator.validate, original_validate)


class TrainerInitTest(_GoodputTestCase):
  """Both TPU trainers wrap the checkpointer that is used, after the MTC swap."""

  def setUp(self):
    super().setUp()
    goodput.initialize(
        goodput.GoodputConfig(enable_goodput_recording=True, job_name="run")
    )

  def _build(self, trainer_name, stack):
    """Builds a trainer with MTC on; returns (trainer, old, new checkpointer).

    Args:
      trainer_name: "TPUTrainer" or "TpuGraphTrainer".
      stack: An `ExitStack` that holds the patches.
    """
    from torchtitan.experiments.tpu import train as train_module  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.checkpointer import mtc_dcp  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.components import loss as loss_module  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.graph_trainer import tpu_graph_trainer  # pylint: disable=g-import-not-at-top

    old, new = _FakeCheckpointer(), _FakeCheckpointer()

    def base_init(trainer, config):
      del config
      trainer.engine = mock.Mock(
          checkpointer=old, num_completed_steps=0, _optimizer_in_graph=False
      )
      trainer.validator = None

    @contextlib.contextmanager
    def defer_checkpointer(config):
      del config
      yield True

    def build_mtc_checkpointer(trainer):
      trainer.engine.checkpointer = new
      return new

    if trainer_name == "TPUTrainer":
      trainer_cls = train_module.TPUTrainer
      base_cls = train_module.torchtitan.trainer.Trainer
      # Not a TPUTrainerConfig and no model: skips the vocab/FFN setup.
      config = mock.Mock(model=None)
    else:
      trainer_cls = train_module.TpuGraphTrainer
      base_cls = tpu_graph_trainer.GraphTrainer
      config = mock.Mock()
      config.tpu_config.enable_mfu_benchmark = False
      stack.enter_context(
          mock.patch.object(
              tpu_graph_trainer, "apply_tpu_graph_trainer_model_transforms"
          )
      )
      stack.enter_context(
          mock.patch.object(loss_module, "set_global_vocab_size")
      )
    stack.enter_context(
        mock.patch.object(base_cls, "__init__", autospec=True,
                          side_effect=base_init)
    )
    stack.enter_context(
        mock.patch.object(
            mtc_dcp, "defer_checkpointer_if_mtc", side_effect=defer_checkpointer
        )
    )
    stack.enter_context(
        mock.patch.object(
            mtc_dcp,
            "build_trainer_mtc_checkpointer",
            side_effect=build_mtc_checkpointer,
        )
    )
    return trainer_cls(config), old, new

  def test_wraps_the_mtc_checkpointer(self):
    for trainer_name in ("TPUTrainer", "TpuGraphTrainer"):
      with self.subTest(trainer_name):
        with contextlib.ExitStack() as stack:
          trainer, old, new = self._build(trainer_name, stack)
        self.assertIs(trainer.engine.checkpointer, new)
        self.assertIn("save", vars(new))
        self.assertNotIn("save", vars(old))


class CommandLineTest(absltest.TestCase):

  @dataclasses.dataclass
  class _Config:
    goodput: _GoodputConfig = dataclasses.field(default_factory=_GoodputConfig)

  def test_flags(self):
    config = config_manager.apply_cli_overrides(
        self._Config(),
        [
            "--goodput.enable-goodput-recording",
            "--goodput.enable-goodput-monitoring",
            "--goodput.job-name=my_run",
            "--goodput.tensorboard-dir=gs://bucket/tb",
            "--goodput.enable-rolling-window-goodput",
            "--goodput.rolling-windows-seconds",
            "60",
            "300",
        ],
    )
    self.assertTrue(config.goodput.enable_goodput_recording)
    self.assertTrue(config.goodput.enable_goodput_monitoring)
    self.assertEqual(config.goodput.job_name, "my_run")
    self.assertEqual(config.goodput.tensorboard_dir, "gs://bucket/tb")
    self.assertTrue(config.goodput.enable_rolling_window_goodput)
    self.assertEqual(config.goodput.rolling_windows_seconds, (60, 300))

  def test_goodput_is_part_of_tpu_trainer_config(self):
    from torchtitan.experiments.tpu import tpu_job_config  # pylint: disable=g-import-not-at-top

    fields = {
        f.name for f in dataclasses.fields(tpu_job_config.TPUTrainerConfig)
    }
    self.assertIn("goodput", fields)


class TrainTeardownTest(_GoodputTestCase):
  """Verifies train.start_trainer closes the trainer before goodput.shutdown."""

  def _run_start_trainer(
      self, *, train_exc=None, create_seed=False, trainer_kind="graph"
  ):
    """Runs start_trainer with a fake trainer of `trainer_kind`.

    Args:
      train_exc: Raised by the fake trainer's `train()`, if set.
      create_seed: The config's `create_seed_checkpoint`.
      trainer_kind: "graph" (TpuGraphTrainer), "tpu" (TPUTrainer) or "flux".

    Returns:
      The recorded events and the fake trainer. The configs passed to the
      monitor are in `self.monitor_configs`.
    """
    from torchtitan.experiments.tpu import train as train_module  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu import tpu_job_config  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.distributed import cloud_distributed_utils  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu import workarounds  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.components import unflatten_shim  # pylint: disable=g-import-not-at-top
    from torchtitan.models.flux import FluxModel  # pylint: disable=g-import-not-at-top

    events = []
    self.monitor_configs = []
    real_config_cls = train_module.TpuGraphTrainer.Config
    if trainer_kind == "graph":
      cfg = mock.MagicMock(spec=real_config_cls)
    else:
      cfg = mock.MagicMock(spec=tpu_job_config.TPUTrainerConfig)
    cfg.model = mock.MagicMock(name="llama3")
    if trainer_kind == "flux":
      cfg.model = mock.MagicMock(spec=FluxModel.Config)
      cfg.compile.compile_grad_norm = False
      cfg.mtc.enable = False
    cfg.training.max_context_length = 128
    cfg.goodput = goodput.GoodputConfig(
        enable_goodput_recording=True,
        enable_goodput_monitoring=True,
        job_name="run",
    )
    cfg.debug.seed = 42
    cfg.dump_folder = "/tmp/out"
    cfg.metrics.save_tb_folder = "tb"
    cfg.compile.use_scan_layers = False
    cfg.compile.enable = False
    cfg.compile.components = []
    cfg.compile.max_async_overlap = False
    cfg.create_seed_checkpoint = create_seed
    cfg.checkpointer = mock.Mock()
    cfg.to_dict.return_value = {}

    class _FakeTrainer:

      Config = real_config_cls

      def __init__(self, config):
        del config
        self.engine = mock.Mock(model_parts=[])
        self.close_count = 0

      def train(self):
        events.append("trainer.train")
        if train_exc is not None:
          raise train_exc

      def close(self):
        self.close_count += 1
        events.append(f"trainer.close(enabled={goodput.enabled()})")

    created = []

    class _TrainerFactory:
      Config = real_config_cls

      def __new__(cls, config):
        t = _FakeTrainer(config)
        created.append(t)
        return t

    @contextlib.contextmanager
    def fake_monitor(config, default_tensorboard_dir):
      del default_tensorboard_dir
      self.monitor_configs.append(config)
      events.append("monitor.start")
      try:
        yield
      finally:
        events.append("monitor.stop")

    orig_shutdown = goodput.shutdown
    orig_record_end = goodput.record_end

    def tracked_shutdown():
      if goodput.enabled():
        events.append("goodput.shutdown")
      orig_shutdown()

    def tracked_record_end(event):
      events.append(f"record_end({event.value})")
      orig_record_end(event)

    # Process group is initialized during trainer construction, not before.
    dist_init = mock.MagicMock(side_effect=lambda: bool(created))
    dist_barrier = mock.MagicMock(
        side_effect=lambda: events.append("dist.barrier")
    )
    dist_destroy = mock.MagicMock(
        side_effect=lambda: events.append("dist.destroy_process_group")
    )

    with (
        mock.patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "1"}),
        mock.patch.object(train_module, "init_logger"),
        mock.patch.object(
            train_module.tpu_job_config_module, "align_model_context_length"
        ),
        mock.patch.object(train_module, "profiler_workaround"),
        mock.patch.object(workarounds, "raise_dynamo_recompile_limits"),
        mock.patch.object(
            cloud_distributed_utils, "maybe_validate_multislice_parallelism"
        ),
        mock.patch.object(
            cloud_distributed_utils, "is_multi_slice", return_value=False
        ),
        mock.patch.object(train_module, "TpuGraphTrainer", _TrainerFactory),
        mock.patch.object(train_module, "TPUTrainer", _TrainerFactory),
        mock.patch.object(
            train_module, "_with_tpu_model_patches",
            return_value=_TrainerFactory,
        ),
        mock.patch.object(train_module, "_apply_flux_img_size"),
        mock.patch.object(
            train_module.torchtitan.train, "_maybe_enable_min_cost_redistribute"
        ),
        mock.patch.object(
            unflatten_shim,
            "set_unflatten_seq_len",
            return_value=contextlib.nullcontext(),
        ),
        mock.patch.object(
            train_module.goodput, "maybe_monitor_goodput", fake_monitor
        ),
        mock.patch.object(train_module.goodput, "shutdown", tracked_shutdown),
        mock.patch.object(
            train_module.goodput, "record_end", tracked_record_end
        ),
        mock.patch.object(
            train_module.torch.distributed, "is_initialized", dist_init
        ),
        mock.patch.object(
            train_module.torch.distributed, "barrier", dist_barrier
        ),
        mock.patch.object(
            train_module.torch.distributed,
            "destroy_process_group",
            dist_destroy,
        ),
    ):
      if train_exc is not None:
        with self.assertRaises(type(train_exc)):
          train_module.start_trainer(cfg)
      else:
        train_module.start_trainer(cfg)
    return events, created[0]

  def test_tpu_trainer_records_the_job_and_monitors(self):
    events, trainer = self._run_start_trainer(trainer_kind="tpu")
    self.assertEqual(trainer.close_count, 1)
    self.goodput_lib.GoodputRecorder.assert_called_once()
    self.recorder.record_job_start_time.assert_called_once()
    self.recorder.record_job_end_time.assert_called_once()
    (config,) = self.monitor_configs
    self.assertTrue(config.enable_goodput_recording)
    self.assertTrue(config.enable_goodput_monitoring)
    self.assertIn("goodput.shutdown", events)

  def test_flux_disables_goodput_with_a_warning(self):
    from torchtitan.experiments.tpu import train as train_module  # pylint: disable=g-import-not-at-top

    with self.assertLogs(train_module.logger, level="WARNING") as logs:
      events, trainer = self._run_start_trainer(trainer_kind="flux")
    self.assertTrue(
        any("not supported with FluxTrainer" in line for line in logs.output)
    )
    self.assertEqual(trainer.close_count, 1)
    self.goodput_lib.GoodputRecorder.assert_not_called()
    (config,) = self.monitor_configs
    self.assertFalse(config.enable_goodput_recording)
    self.assertFalse(config.enable_goodput_monitoring)
    # Nothing is recorded, so there is no recorder to shut down.
    self.assertNotIn("goodput.shutdown", events)

  def test_normal_exit_records_job_end_before_close_and_shutdown(self):
    events, trainer = self._run_start_trainer()
    self.assertEqual(trainer.close_count, 1)
    self.assertEqual(
        events,
        [
            "monitor.start",
            "trainer.train",
            "record_end(job)",
            "trainer.close(enabled=True)",
            "goodput.shutdown",
            "monitor.stop",
            "dist.barrier",
            "dist.destroy_process_group",
        ],
    )

  def test_exception_exit_closes_trainer_while_enabled_and_skips_job_end(self):
    events, trainer = self._run_start_trainer(train_exc=RuntimeError("boom"))
    self.assertEqual(trainer.close_count, 1)
    self.assertEqual(
        events,
        [
            "monitor.start",
            "trainer.train",
            "trainer.close(enabled=True)",
            "goodput.shutdown",
            "monitor.stop",
        ],
    )

  def test_seed_checkpoint_closes_trainer_and_skips_record_end(self):
    events, trainer = self._run_start_trainer(create_seed=True)
    self.assertEqual(trainer.close_count, 1)
    self.assertEqual(
        events,
        [
            "monitor.start",
            "trainer.close(enabled=True)",
            "goodput.shutdown",
            "monitor.stop",
            "dist.barrier",
            "dist.destroy_process_group",
        ],
    )


if __name__ == "__main__":
  absltest.main()
