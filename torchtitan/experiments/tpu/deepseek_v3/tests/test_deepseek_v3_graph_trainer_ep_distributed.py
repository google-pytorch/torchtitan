"""TPU expert parallelism on DeepSeek-V3 under TpuGraphTrainer (EP=2 vs EP=1).

Trains `graph_trainer_deepseek_v3_debugmodel_tokamax` at EP=1 and EP=2 and
compares every step's loss across Ring-of-Experts (auto), chunked RoE, and
ragged all-to-all. TPU only (Tokamax Splash + GraphTrainer compile).
"""

import json
import math
import os
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import torch.multiprocessing as mp
from torchtitan.observability import metrics
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu.testing import base_distributed_device_test
import torchtitan.experiments.tpu.train


def _train_args() -> list[str]:
  return [
      "--module=torchtitan.experiments.tpu.deepseek_v3",
      "--config=graph_trainer_deepseek_v3_debugmodel_tokamax",
      "--optimizer.implementation=foreach",
      "--dataloader.dataset_path=tests/assets/c4_test",
      "--dataloader.dataset=c4_test",
      "--hf_assets_path=tests/assets/tokenizer",
      "--model.max_context_length=128",
      "--training.steps=3",
      "--precision.param_dtype=float32",
      "--precision.reduce_dtype=float32",
      "--training.num_tokens_per_microbatch_per_dp_rank=512",
  ]


class _RecordLosses:
  """Runs the trainer, saving rank 0's reported loss for every step."""

  def __init__(self, output_path: str):
    self.output_path = output_path
    self.__name__ = "_RecordLosses"
    self.__qualname__ = "_RecordLosses"

  def __call__(self, config):
    # `_test_train_distributed` bypasses `gmain._start_trainer`, so apply the
    # recipe's XLA/libtpu flags (e.g. `xla_enable_hlo_sharding_v3=false`) here
    # before compilation.
    tpu_flags.apply_init_flags(config)
    history = []
    original = metrics.MetricsProcessor.log_async

    def log_async(processor, step, global_avg_loss, global_max_loss, *args, **kwargs):
      loss_val = (
          global_avg_loss.item()
          if hasattr(global_avg_loss, "item")
          else global_avg_loss
      )
      history.append([step, loss_val])
      return original(
          processor, step, global_avg_loss, global_max_loss, *args, **kwargs
      )

    with mock.patch.object(metrics.MetricsProcessor, "log_async", log_async):
      torchtitan.experiments.tpu.train.start_trainer(config)

    if int(os.environ.get("RANK", "0")) == 0:
      with open(self.output_path, "w") as f:
        json.dump(history, f)


class DeepSeekV3GraphTrainerExpertParallelTest(
    base_distributed_device_test.BaseDistributedDeviceTest
):
  """GraphTrainer DeepSeek-V3 debugmodel at EP=2 matches EP=1."""

  @parameterized.named_parameters(
      # `auto` at EP=2 <= top_k=3: Ring-of-Experts.
      dict(testcase_name="roe", ep2_args=[]),
      dict(
          testcase_name="roe_chunk4",
          ep2_args=["--tpu_config.ep_token_chunks=4"],
      ),
      dict(
          testcase_name="ragged",
          ep2_args=["--tpu_config.ep_transport=ragged_all_to_all"],
      ),
  )
  def test_deepseek_v3_graph_trainer_ep2_matches_ep1(self, ep2_args):
    """EP=2 trains to EP=1's losses over 3 steps."""
    tempdir = self.create_tempdir().full_path
    losses = {}
    for arm, extra_args in (
        ("ep1", []),
        ("ep2", ["--parallelism.expert_parallel_degree=2"] + ep2_args),
    ):
      path = os.path.join(tempdir, f"{arm}.json")
      self._test_train_distributed(
          config_args=_train_args() + extra_args,
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          start_trainer=_RecordLosses(path),  # pyrefly: ignore[bad-argument-type]
          enable_compile=True,
      )
      with open(path) as f:
        losses[arm] = dict(json.load(f))
    logging.info("deepseek_v3 GraphTrainer losses by arm: %s", losses)
    self.assertEqual(sorted(losses["ep2"]), [1, 2, 3])
    for step in (1, 2, 3):
      self.assertTrue(math.isfinite(losses["ep2"][step]), msg=f"step {step}")
      self.assertLess(
          abs(losses["ep2"][step] - losses["ep1"][step]),
          abs(losses["ep1"][step]) * 1e-3,
          msg=f"step {step}",
      )


if __name__ == "__main__":
  mp.set_start_method("spawn")  # pyrefly: ignore[missing-attribute]
  absltest.main()
