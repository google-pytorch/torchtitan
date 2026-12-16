# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-EP-group expert counts summed over the loss mesh only (CPU, gloo).

``_ep_group_and_global_sums`` must give each rank its own EP group's counts
and the job's, using collectives over the loss mesh and never over the EP
group (an eager EP-group all-reduce between compiled steps corrupts training
on TPU with the 2-microbatch MoE pipeline).
"""

from unittest import mock

from absl.testing import absltest
import torch
from torch.distributed import _functional_collectives as funcol
from torch.distributed.device_mesh import init_device_mesh

from torchtitan.experiments.tpu.distributed import (
    accelerator_device_type as device_type,
)
from torchtitan.experiments.tpu.distributed import distributed
from torchtitan.experiments.tpu.graph_trainer import tpu_graph_trainer


def _counts(rank: int) -> torch.Tensor:
  # [L=2, E=4]: distinct per rank so every slot is checked.
  return torch.arange(8, dtype=torch.int32).reshape(2, 4) + 10 * rank


def _run_sums(device, rank, world_size):
  ep = 2
  mesh = init_device_mesh(
      device.type, (world_size // ep, ep), mesh_dim_names=("dp", "ep")
  )
  ep_mesh = mesh["ep"]
  # Every rank holds distinct tokens: the loss mesh spans the job.
  loss_mesh = init_device_mesh(
      device.type, (world_size,), mesh_dim_names=("loss",)
  )
  ep_group = ep_mesh.get_group()
  real_all_reduce = funcol.all_reduce
  groups_used = []

  def spy(x, reduceOp, group):  # pylint: disable=invalid-name
    groups_used.append(group)
    return real_all_reduce(x, reduceOp=reduceOp, group=group)

  with mock.patch.object(funcol, "all_reduce", spy):
    group_LE, global_LE = tpu_graph_trainer._ep_group_and_global_sums(  # pylint: disable=protected-access
        _counts(rank).to(device), ep_mesh, loss_mesh
    )
  my_group = [r for r in range(world_size) if r // ep == rank // ep]
  assert group_LE.dtype == torch.int64 and global_LE.dtype == torch.int64
  torch.testing.assert_close(
      group_LE, sum(_counts(r) for r in my_group).to(torch.int64)
  )
  torch.testing.assert_close(
      global_LE, sum(_counts(r) for r in range(world_size)).to(torch.int64)
  )
  assert len(groups_used) == 2, groups_used
  for g in groups_used:
    assert g is loss_mesh, g
    assert g is not ep_group and g is not ep_mesh


class EpExpertLoadSumsDistributedTest(absltest.TestCase):

  def test_group_and_global_sums_use_only_the_loss_mesh(self):
    distributed.run_distributed(
        4, device_type.AcceleratorDeviceType.CPU, _run_sums
    )


if __name__ == "__main__":
  absltest.main()
