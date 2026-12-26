# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from types import SimpleNamespace
from unittest import mock

from torchtitan.experiments.tpu.graph_trainer import mfu_benchmark, tpu_graph_trainer


class TestMfuBenchmark(unittest.TestCase):
    def setUp(self):
        self.metrics = SimpleNamespace(
            should_log=lambda step: True,
            parallelism_context=SimpleNamespace(non_data_parallel_size=1),
            num_flops_per_token=2e9,
            gpu_peak_flops=100e12,
        )

    def _trainer(self, restored_step):
        trainer = tpu_graph_trainer.TpuGraphTrainer.__new__(
            tpu_graph_trainer.TpuGraphTrainer
        )
        trainer.engine = SimpleNamespace(
            num_completed_steps=restored_step,
            ntokens_seen=restored_step * 100,
            _ep_load_stats_enabled=False,
            _maybe_log_ep_drop_stats=mock.Mock(),
        )
        trainer.config = SimpleNamespace(training=SimpleNamespace(steps=31))
        trainer.metrics_processor = self.metrics
        trainer._mfu_benchmark = mfu_benchmark.MfuBenchmark(self.metrics, 10, 31)
        trainer._mfu_window_set = False
        return trainer

    def _run(self, trainer):
        def advance(_):
            trainer.engine.num_completed_steps += 1
            trainer.engine.ntokens_seen += 100

        with (
            mock.patch.object(
                tpu_graph_trainer.GraphTrainer, "train_step", side_effect=advance
            ),
            mock.patch.object(tpu_graph_trainer.goodput, "record_step_start"),
            mock.patch.object(tpu_graph_trainer, "training_step_marker"),
        ):
            for _ in range(trainer.engine.num_completed_steps, 31):
                trainer.train_step(iter(()))
        self.assertEqual(trainer.engine.num_completed_steps, 31)

    def test_window_starts_after_warmup_of_this_process(self):
        for restored_step, start_step in ((0, 10), (9, 19), (10, 20), (20, 30)):
            with self.subTest(restored_step=restored_step):
                trainer = self._trainer(restored_step)
                measured_steps = 31 - start_step
                tokens = measured_steps * 100
                with (
                    mock.patch.object(mfu_benchmark, "time") as clock,
                    self.assertLogs(mfu_benchmark.logger, level="INFO") as logs,
                ):
                    clock.perf_counter.side_effect = (1, 1 + measured_steps)
                    self._run(trainer)
                self.assertEqual(len(logs.records), 1)
                self.assertIn(f"start_step={start_step} ", logs.output[0])
                self.assertIn(f"measured_steps={measured_steps} ", logs.output[0])
                self.assertIn(f"tokens_per_rank={tokens} ", logs.output[0])
                self.assertIn("mfu=0.200000%", logs.output[0])

    def test_resume_without_steps_left_after_warmup_skips(self):
        for restored_step in (21, 30):
            with self.subTest(restored_step=restored_step):
                trainer = self._trainer(restored_step)
                with (
                    self.assertLogs(tpu_graph_trainer.logger, level="INFO") as logs,
                    self.assertNoLogs(mfu_benchmark.logger, level="INFO"),
                ):
                    self._run(trainer)
                self.assertIsNone(trainer._mfu_benchmark)
                self.assertEqual(len(logs.records), 1)
                self.assertIn(f"from step {restored_step} ", logs.output[0])

    def test_resumed_start_rounds_up_to_a_log_step(self):
        self.metrics.should_log = lambda step: step == 1 or step % 5 == 0
        for restored_step, start_step in ((0, 10), (5, 15), (7, 20), (24, 35)):
            with self.subTest(restored_step=restored_step):
                benchmark = mfu_benchmark.MfuBenchmark(self.metrics, 10, 40)
                self.assertTrue(benchmark.start_after(restored_step))
                self.assertEqual(benchmark.start_step, start_step)
        # 26 + 10 rounds up to the final step, so nothing is left to measure.
        benchmark = mfu_benchmark.MfuBenchmark(self.metrics, 10, 40)
        self.assertFalse(benchmark.start_after(26))

    def test_missing_start_during_normal_training_is_an_error(self):
        trainer = self._trainer(0)
        record = trainer._mfu_benchmark.record

        def miss_start(step, tokens):
            if step != 10:
                record(step, tokens)

        with (
            mock.patch.object(trainer._mfu_benchmark, "record", side_effect=miss_start),
            self.assertRaisesRegex(RuntimeError, "final step reached before start step"),
        ):
            self._run(trainer)


if __name__ == "__main__":
    unittest.main()
