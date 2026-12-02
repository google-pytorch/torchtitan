# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU test for SimpleFSDP's ``TT_REPLICATE_SMALL_PARAMS_BYTES`` knob."""

import os
import socket
import unittest
from unittest import mock

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard

from torchtitan.experiments.graph_trainer import simple_fsdp


def _free_port() -> int:
  with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    return s.getsockname()[1]


class _Model(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.big = nn.Linear(64, 64, bias=False)  # 16 KiB in FP32
    self.small = nn.Linear(4, 4, bias=False)  # 64 B
    self.norm = nn.Parameter(torch.ones(16))  # 64 B

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    y = self.big(x)
    return self.small(y[:, :4]).sum() + (y[:, :16] * self.norm).sum()


class ReplicateSmallParamsTest(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_free_port())
    dist.init_process_group("gloo", rank=0, world_size=1)
    cls.mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("fsdp",))

  @classmethod
  def tearDownClass(cls):
    dist.destroy_process_group()

  def _placements(self, env: str | None) -> dict[str, object]:
    env_vars = {} if env is None else {"TT_REPLICATE_SMALL_PARAMS_BYTES": env}
    with mock.patch.dict(os.environ, env_vars, clear=False):
      if env is None:
        os.environ.pop("TT_REPLICATE_SMALL_PARAMS_BYTES", None)
      model = simple_fsdp.data_parallel(_Model(), self.mesh, mode="fully_shard")
    return {name: p.placements[0] for name, p in model.named_parameters()}

  def test_default_shards_everything(self):
    placements = self._placements(None)
    self.assertTrue(all(isinstance(p, Shard) for p in placements.values()))

  def test_threshold_replicates_only_small_params(self):
    placements = self._placements("1024")
    self.assertIsInstance(placements["big.weight"], Shard)
    self.assertIsInstance(placements["small.weight"], Replicate)
    self.assertIsInstance(placements["norm"], Replicate)

  def test_replicated_param_gets_gradient(self):
    with mock.patch.dict(
      os.environ, {"TT_REPLICATE_SMALL_PARAMS_BYTES": "1024"}
    ):
      model = simple_fsdp.data_parallel(_Model(), self.mesh, mode="fully_shard")
    model(torch.randn(3, 64)).backward()
    small = dict(model.named_parameters())["small.weight"]
    self.assertIsInstance(small.placements[0], Replicate)
    self.assertIsNotNone(small.grad)
    self.assertIsInstance(small.grad.placements[0], Replicate)


if __name__ == "__main__":
  unittest.main()
