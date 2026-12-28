# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lane-dense EP all-gather of routing arrays matches the plain gather (2 gloo ranks)."""

import os
import socket

from absl.testing import absltest, parameterized
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
import torch.multiprocessing as mp

from torchtitan.experiments.tpu.components.token_dispatcher import (
    _EpAllGather,
    _ep_all_gather_impl,
    _lane_dense_ep_all_gather,
)


def _check(rank, port, num_tokens, k):
  os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
  dist.init_process_group("gloo", rank=rank, world_size=2)
  try:
    mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("ep",))
    pg = mesh.get_group()
    torch.manual_seed(rank)
    scores = torch.randn(num_tokens, k, dtype=torch.float64, requires_grad=True)
    ids = torch.randint(0, 512, (num_tokens, k), dtype=torch.int32)
    weight = torch.randn(2 * num_tokens, k, dtype=torch.float64)

    ref = _EpAllGather.apply(scores, mesh, pg)
    (ref * weight).sum().backward()
    ref_grad = scores.grad.clone()
    scores.grad = None

    out = _lane_dense_ep_all_gather(scores, mesh, pg, differentiable=True)
    (out * weight).sum().backward()
    assert out.shape == ref.shape, (out.shape, ref.shape)
    assert torch.equal(out, ref)
    assert torch.equal(scores.grad, ref_grad)

    ids_ref = _ep_all_gather_impl(ids, mesh, pg)
    ids_out = _lane_dense_ep_all_gather(ids, mesh, pg, differentiable=False)
    assert torch.equal(ids_out, ids_ref)
  finally:
    dist.destroy_process_group()


class LaneDenseRoutingAllGatherTest(parameterized.TestCase):

  # 64 x 10 = 640 = 5 rows of 128 per rank (lane-dense path); 12 x 10 = 120
  # is not a multiple of 128 (falls back to the plain gather).
  @parameterized.parameters((64, 10), (12, 10), (256, 8))
  def test_matches_plain_gather(self, num_tokens, k):
    with socket.socket() as s:
      s.bind(("127.0.0.1", 0))
      port = s.getsockname()[1]
    mp.spawn(_check, args=(port, num_tokens, k), nprocs=2)


if __name__ == "__main__":
  absltest.main()
