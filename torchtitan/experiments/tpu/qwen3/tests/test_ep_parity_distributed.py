# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TPU EP transports vs a reference transport for Qwen3 MoE (regular trainer).

Trains `qwen3_moe_testmodel` for 3 steps at the same EP degree twice, on a
reference transport and on the transport the EP flags select, and compares
every step's loss. The reference is upstream's all-to-all on CPU (gloo; pass
`--num_devices`) and the ragged all-to-all on TPU, where upstream's can't run
eagerly. Same EP degree on both arms because this path doesn't match EP = 1
exactly even with upstream's all-to-all.
"""

import json
import os
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import torch.multiprocessing as mp
from torchtitan.observability import metrics
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.testing import base_distributed_device_test
import torchtitan.experiments.tpu.train

_TRAIN_ARGS = [
    "--module=torchtitan.experiments.tpu.qwen3",
    "--config=qwen3_moe_testmodel",
    # foreach AdamW can't mix the dense (fsdp) and expert (edp_shard, ep) meshes
    # in one parameter group; the per-parameter loop can.
    "--optimizer.implementation=for-loop",
    "--hf_assets_path=tests/assets/tokenizer",
    "--dataloader.dataset_path=tests/assets/c4_test",
    "--dataloader.dataset=c4_test",
    "--model.max_context_length=128",
    "--training.steps=3",
    "--precision.param_dtype=float32",
    "--precision.reduce_dtype=float32",
    "--training.num_tokens_per_microbatch_per_dp_rank=256",
    "--parallelism.use_simple_fsdp",
]


class _RecordLosses:
  """Runs the trainer, saving rank 0's reported loss for every step.

  As in the GraphTrainer distributed tests: wraps ``MetricsProcessor.log_async``, and
  is a module-level class with the name attributes ``torchrun`` looks for, so
  spawned workers get it by pickle.
  """

  def __init__(self, output_path: str):
    self.output_path = output_path
    self.__name__ = "_RecordLosses"
    self.__qualname__ = "_RecordLosses"

  def __call__(self, config):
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


class Qwen3EpLossParityDistributedTest(
    base_distributed_device_test.BaseDistributedDeviceTest
):

  def _losses(self, extra_args: list[str], path: str) -> dict[int, float]:
    self._test_train_distributed(
        config_args=_TRAIN_ARGS + extra_args,
        data_parallel_shard_degree=-1,
        tensor_parallel_degree=1,
        start_trainer=_RecordLosses(path),  # pyrefly: ignore[bad-argument-type]
    )
    with open(path) as f:
      return dict(json.load(f))

  @parameterized.named_parameters(
      ("_ep2_auto", 2, []),
      ("_ep2_ragged", 2, ["--tpu_config.ep_transport=ragged_all_to_all"]),
      ("_ep2_chunk4", 2, ["--tpu_config.ep_token_chunks=4"]),
      ("_ep4_chunk4", 4, ["--tpu_config.ep_token_chunks=4"]),
  )
  def test_qwen3_moe_tpu_ep_matches_reference_transport(
      self, ep_degree: int, extra_args: list[str]
  ):
    if self.num_devices % ep_degree:
      self.skipTest(f"EP={ep_degree} needs a multiple of {ep_degree} devices.")
    on_cpu = (
        self.accelerator_device_type == device_type.AcceleratorDeviceType.CPU
    )
    if on_cpu and ep_degree > 2:
      # gloo's all_to_all rejects the uneven splits upstream's all-to-all
      # sends at EP = 4 ("invalid tensor size").
      self.skipTest("gloo cannot run upstream's all-to-all at EP = 4.")
    reference = "all_to_all" if on_cpu else "ragged_all_to_all"
    tempdir = self.create_tempdir().full_path
    ep_flag = f"--parallelism.expert_parallel_degree={ep_degree}"
    reference_losses = self._losses(
        [ep_flag, f"--tpu_config.ep_transport={reference}"],
        os.path.join(tempdir, "reference.json"),
    )
    tpu = self._losses(
        [ep_flag, *extra_args], os.path.join(tempdir, "tpu.json")
    )
    logging.info(
        "qwen3 MoE losses at EP=%d: %s %s, %s %s",
        ep_degree,
        reference,
        reference_losses,
        extra_args or "auto",
        tpu,
    )
    self.assertEqual(sorted(tpu), [1, 2, 3])
    for step in (1, 2, 3):
      self.assertAlmostEqual(
          tpu[step],
          reference_losses[step],
          delta=abs(reference_losses[step]) * 1e-3,
          msg=f"step {step}",
      )


if __name__ == "__main__":
  mp.set_start_method("spawn")  # pyrefly: ignore[missing-attribute]
  absltest.main()
