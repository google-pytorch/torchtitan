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
        trainer._mfu_resume_checked = False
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

    def test_resume_at_or_after_start_skips_incomplete_window(self):
        for restored_step in (10, 20, 30):
            with self.subTest(restored_step=restored_step):
                trainer = self._trainer(restored_step)
                with self.assertLogs(tpu_graph_trainer.logger, level="INFO") as logs:
                    self._run(trainer)
                self.assertIsNone(trainer._mfu_benchmark)
                self.assertEqual(len(logs.records), 1)
                self.assertIn(f"step {restored_step}", logs.output[0])
                self.assertNotIn("mfu=", logs.output[0])

    def test_fresh_and_early_resume_measure_the_same_window(self):
        for restored_step in (0, 5, 9):
            with self.subTest(restored_step=restored_step):
                trainer = self._trainer(restored_step)
                with (
                    mock.patch.object(mfu_benchmark, "time") as clock,
                    self.assertLogs(mfu_benchmark.logger, level="INFO") as logs,
                ):
                    clock.perf_counter.side_effect = (1, 22)
                    self._run(trainer)
                self.assertEqual(len(logs.records), 1)
                self.assertIn("measured_steps=21", logs.output[0])
                self.assertIn("tokens_per_rank=2100", logs.output[0])
                self.assertIn("mfu=0.200000%", logs.output[0])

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
