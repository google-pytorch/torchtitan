# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TPU expert parallelism on Qwen3 MoE under TpuGraphTrainer (EP=2 vs EP=1).

Trains `graph_trainer_qwen3_moe_debugmodel` at EP=1 and at EP=2 and compares
the losses, and the routing metrics. TPU only: the recipe uses the Pallas
expert kernels, and the GraphTrainer compiles. A module of its own so the
GraphTrainer suite stays within the CI per-module time limit.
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
from torchtitan.experiments.tpu.testing import base_distributed_device_test
import torchtitan.experiments.tpu.train


def _train_args(config: str) -> list[str]:
  """Flags shared by every run (as the GraphTrainer suite's, without Splash)."""
  return [
      "--module=torchtitan.experiments.tpu.qwen3",
      f"--config={config}",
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
  """Runs the trainer, saving rank 0's reported loss for every step.

  Spawned workers get this by pickle, so it is a module-level class with the
  name attributes ``torchrun`` looks for.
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


class _RecordMoeRouting:
  """Like `_RecordLosses`, also saving the global aux loss and route counts."""

  def __init__(self, output_path: str):
    self.output_path = output_path
    self.__name__ = "_RecordMoeRouting"
    self.__qualname__ = "_RecordMoeRouting"

  def __call__(self, config):
    history = []
    original = metrics.MetricsProcessor.log_async

    def log_async(
        processor,
        step,
        global_avg_loss,
        global_max_loss,
        grad_norm,
        extra_metrics=None,
        *args,
        **kwargs,
    ):
      extra = extra_metrics or {}
      aux_loss = extra.get("moe/global_aux_loss_normalized")
      counts = extra.get("moe/route_counts_json")
      loss_val = (
          global_avg_loss.item()
          if hasattr(global_avg_loss, "item")
          else global_avg_loss
      )
      history.append({
          "step": step,
          "loss": loss_val,
          "aux_loss": None if aux_loss is None else float(aux_loss),
          "route_counts": None if counts is None else json.loads(counts),
      })
      return original(
          processor,
          step,
          global_avg_loss,
          global_max_loss,
          grad_norm,
          extra_metrics=extra_metrics,
          *args,
          **kwargs,
      )

    with mock.patch.object(metrics.MetricsProcessor, "log_async", log_async):
      torchtitan.experiments.tpu.train.start_trainer(config)

    if int(os.environ.get("RANK", "0")) == 0:
      with open(self.output_path, "w") as f:
        json.dump(history, f)


class Qwen3GraphTrainerExpertParallelTest(
    base_distributed_device_test.BaseDistributedDeviceTest
):
  """GraphTrainer Qwen3 MoE at EP=2 matches EP=1."""

  def _train_qwen3_moe(
      self, start_trainer, extra_args: list[str], config: str
  ) -> None:
    """Trains a Qwen3 MoE GraphTrainer debug recipe with ``extra_args``."""
    self._test_train_distributed(
        config_args=_train_args(config) + extra_args,
        data_parallel_shard_degree=-1,
        tensor_parallel_degree=1,
        start_trainer=start_trainer,  # pyrefly: ignore[bad-argument-type]
        enable_compile=True,
    )

  # One EP=2 arm per test method (each compiles its own programs). The debug
  # recipe already splits by layer with an eager grad norm, so
  # `--parallelism.expert_parallel_degree` alone turns on TPU EP.
  @parameterized.named_parameters(
      # `auto` at EP=2 <= top_k=2: Ring-of-Experts.
      dict(testcase_name="roe", ep2_args=[]),
      dict(
          testcase_name="roe_chunk4",
          ep2_args=["--tpu_config.ep_token_chunks=4"],
      ),
      dict(
          testcase_name="ragged",
          ep2_args=["--tpu_config.ep_transport=ragged_all_to_all"],
      ),
      # The Qwen3-30B/235B EP recipes' combination: Ring-of-Experts in 4
      # chunks with routing weights before W2, on the topology-aware mesh.
      dict(
          testcase_name="roe_chunk4_w2_topo_mesh",
          ep2_args=[
              "--tpu_config.ep_token_chunks=4",
              "--tpu_config.ep_scale_before_down_proj=True",
              "--parallelism.enable_tpu_topo_mesh",
          ],
      ),
  )
  def test_qwen3_moe_graph_trainer_ep2_matches_ep1(self, ep2_args):
    """GraphTrainer Qwen3 MoE at EP=2 trains to EP=1's losses (3 steps).

    The debug recipe runs the Qwen3 MoE recipes' Pallas paired grouped
    matmuls in both arms.
    """
    tempdir = self.create_tempdir().full_path
    losses = {}
    for arm, extra_args in (
        ("ep1", []),
        ("ep2", ["--parallelism.expert_parallel_degree=2"] + ep2_args),
    ):
      path = os.path.join(tempdir, f"{arm}.json")
      self._train_qwen3_moe(
          _RecordLosses(path), extra_args, "graph_trainer_qwen3_moe_debugmodel"
      )
      with open(path) as f:
        losses[arm] = dict(json.load(f))
    logging.info("qwen3 MoE GraphTrainer losses by arm: %s", losses)
    self.assertEqual(sorted(losses["ep2"]), [1, 2, 3])
    for step in (1, 2, 3):
      self.assertTrue(math.isfinite(losses["ep2"][step]), msg=f"step {step}")
      self.assertLess(
          abs(losses["ep2"][step] - losses["ep1"][step]),
          abs(losses["ep1"][step]) * 1e-3,
          msg=f"step {step}",
      )

  def test_qwen3_moe_graph_trainer_ep2_routing_metrics_match_ep1(self):
    """Routing metrics and the global aux loss under EP=2 match EP=1.

    The first MoE layer sees identical inputs, so its route counts must match
    exactly. Deeper layers can move a few percent of routes (BF16 expert
    outputs round differently; the fresh router is near-uniform), so they
    only check the totals; the aux loss must agree to 1%.
    """
    tempdir = self.create_tempdir().full_path
    records = {}
    for arm, extra_args in (
        ("ep1", []),
        ("ep2", ["--parallelism.expert_parallel_degree=2"]),
    ):
      path = os.path.join(tempdir, f"{arm}.json")
      self._train_qwen3_moe(
          _RecordMoeRouting(path),
          ["--metrics.enable_moe_routing", "--training.steps=2"] + extra_args,
          "graph_trainer_qwen3_moe_debugmodel",
      )
      with open(path) as f:
        records[arm] = json.load(f)
    logging.info("qwen3 MoE GraphTrainer routing by arm: %s", records)

    tokens_per_rank = 512  # _train_args' per-rank token budget.
    top_k = 2
    self.assertLen(records["ep2"], 2)
    for ep1, ep2 in zip(records["ep1"], records["ep2"], strict=True):
      msg = f"step {ep2['step']}"
      self.assertIsNotNone(ep2["aux_loss"], msg=msg)
      self.assertIsNotNone(ep2["route_counts"], msg=msg)
      self.assertTrue(math.isfinite(ep2["loss"]), msg=msg)
      self.assertLess(
          abs(ep2["loss"] - ep1["loss"]), abs(ep1["loss"]) * 1e-3, msg=msg
      )
      self.assertLess(
          abs(ep2["aux_loss"] - ep1["aux_loss"]),
          abs(ep1["aux_loss"]) * 1e-2,
          msg=msg,
      )
      self.assertLen(ep2["route_counts"], 3, msg=msg)  # One row per layer.
      total = self.num_devices * tokens_per_rank * top_k
      for counts1, counts2 in zip(
          ep1["route_counts"], ep2["route_counts"], strict=True
      ):
        self.assertEqual(sum(counts2), total, msg=msg)
        self.assertEqual(sum(counts1), total, msg=msg)
    self.assertEqual(
        records["ep2"][0]["route_counts"][0],
        records["ep1"][0]["route_counts"][0],
    )


if __name__ == "__main__":
  mp.set_start_method("spawn")  # pyrefly: ignore[missing-attribute]
  absltest.main()
