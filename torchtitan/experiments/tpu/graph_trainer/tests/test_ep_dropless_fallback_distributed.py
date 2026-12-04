"""Tests for TpuGraphTrainer's per-step dropless EP fallback (Qwen3.5 MoE, EP=2)."""

import json
import math
import os
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import torch.multiprocessing as mp
from torchtitan.components import metrics
from torchtitan.experiments.tpu.graph_trainer.tests.test_tpu_graph_trainer_distributed import (
    _QWEN35_MOE_EP2,
    _train_args,
)
from torchtitan.experiments.tpu.testing import base_distributed_device_test
import torchtitan.experiments.tpu.train


class _RecordEpFallback:
  """Runs the trainer, saving rank 0's losses and each step's fallback counts.

  Wraps ``MetricsProcessor.log``, which every step's reduced loss passes
  through, and ``TpuGraphTrainer._log_ep_fallback``, which returns the step's
  ``(reruns, overflows)``. Spawned workers get this by pickle, so it has to be
  a module-level class with the name attributes ``torchrun`` looks for.
  """

  def __init__(self, output_path: str):
    self.output_path = output_path
    self.__name__ = "_RecordEpFallback"
    self.__qualname__ = "_RecordEpFallback"

  def __call__(self, config):
    from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import TpuGraphTrainer  # pylint: disable=g-import-not-at-top

    losses = []
    fallback = []
    original_log = metrics.MetricsProcessor.log
    original_log_fallback = TpuGraphTrainer._log_ep_fallback

    def log(processor, step, global_avg_loss, global_max_loss, *args, **kwargs):
      losses.append([step, global_avg_loss])
      return original_log(
          processor, step, global_avg_loss, global_max_loss, *args, **kwargs
      )

    def log_fallback(trainer):
      counts = original_log_fallback(trainer)
      fallback.append([trainer.step, *counts])
      return counts

    with mock.patch.object(metrics.MetricsProcessor, "log", log):
      with mock.patch.object(
          TpuGraphTrainer, "_log_ep_fallback", log_fallback
      ):
        torchtitan.experiments.tpu.train.start_trainer(config)

    if int(os.environ.get("RANK", "0")) == 0:
      with open(self.output_path, "w") as f:
        json.dump({"losses": losses, "fallback": fallback}, f)


# Step 2's loss also checks the update step 1 applied. Logging every step
# records every step's loss.
_STEPS = ["--training.steps=2", "--metrics.log_freq=1"]
_FALLBACK = ["--tpu_config.ep_dropless_fallback=step"]


class EpDroplessFallbackDistributedTest(
    base_distributed_device_test.BaseDistributedDeviceTest
):
  """Qwen3.5 MoE EP=2 under TpuGraphTrainer with ep_dropless_fallback="step".

  One training run per arm, as in test_tpu_graph_trainer_distributed: every
  arm compiles its own programs.
  """

  def _train(self, extra_args: list[str]) -> dict:
    path = os.path.join(self.create_tempdir().full_path, "record.json")
    self._test_train_distributed(
        config_args=_train_args(
            "torchtitan.experiments.tpu.qwen3_5",
            "graph_trainer_qwen35_moe_debugmodel",
            use_splash_attention_kernel=False,
        )
        + _QWEN35_MOE_EP2
        + _STEPS
        + extra_args,
        data_parallel_shard_degree=-1,
        tensor_parallel_degree=1,
        start_trainer=_RecordEpFallback(path),  # pyrefly: ignore[bad-argument-type]
        enable_compile=True,
    )
    with open(path) as f:
      return json.load(f)

  @parameterized.named_parameters(
      # `auto` picks Ring-of-Experts at EP=2, which rounds the 512-row cap up
      # to 1024 rows, the balanced load: an uneven router drops a few routes
      # on every step, and every step re-runs with the same chunks.
      dict(
          testcase_name="roe",
          capped_args=["--tpu_config.ep_capacity_factor=0.5"],
          dropless_args=[],
      ),
      # Ragged all-to-all with 4 token chunks capped at 128 rows each drops at
      # least half the routes; the fallback re-runs with 2 dropless chunks.
      dict(
          testcase_name="ragged_chunks",
          capped_args=[
              "--tpu_config.ep_transport=ragged_all_to_all",
              "--tpu_config.ep_token_chunks=4",
              "--tpu_config.ep_capacity_factor=0.5",
              "--tpu_config.ep_fallback_token_chunks=2",
          ],
          dropless_args=[
              "--tpu_config.ep_transport=ragged_all_to_all",
              "--tpu_config.ep_token_chunks=2",
          ],
      ),
  )
  def test_overflowing_steps_match_a_dropless_run(
      self, capped_args, dropless_args
  ):
    """When every step overflows, the run is the dropless run bit for bit.

    Each capped pass drops routes, so each step applies the fallback step's
    gradients, and the fallback step is the program the dropless run traces.
    """
    fallback = self._train(capped_args + _FALLBACK)
    dropless = self._train(dropless_args)
    logging.info("fallback run: %s; dropless run: %s", fallback, dropless)

    # [step, reruns, overflows]: one microbatch per step, which overflowed.
    self.assertEqual(fallback["fallback"], [[1, 1, 1], [2, 1, 1]])
    self.assertLen(dropless["losses"], 2)
    for step, loss in dropless["losses"]:
      self.assertTrue(math.isfinite(loss), msg=f"step {step}")
    self.assertEqual(fallback["losses"], dropless["losses"])

  def test_balanced_steps_rerun_only_to_warm_up(self):
    """No overflow: only step 1 re-runs, to compile the fallback up front.

    2.0 is the EP=2 worst case, so the capped buffer never drops a route.
    """
    record = self._train(["--tpu_config.ep_capacity_factor=2.0"] + _FALLBACK)
    logging.info("fallback run at the worst-case factor: %s", record)

    self.assertEqual(record["fallback"], [[1, 1, 0], [2, 0, 0]])
    self.assertLen(record["losses"], 2)
    for step, loss in record["losses"]:
      self.assertTrue(math.isfinite(loss), msg=f"step {step}")


if __name__ == "__main__":
  mp.set_start_method("spawn")  # pyrefly: ignore[missing-attribute]
  absltest.main()
