# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The small parameter-gradient bucketing pass leaves gradients unchanged.

Runs on two gloo ranks; kept apart from ``test_bucket_small_param_grads.py``
because it spawns processes, like the repo's other ``*_distributed.py`` tests.
"""

import os
import socket

from absl.testing import absltest, parameterized
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchtitan.experiments.tpu.graph_trainer.passes.bucket_small_param_grads import (
    apply_small_param_grad_bucketing_pass,
)
from torchtitan.experiments.tpu.graph_trainer.tests.test_bucket_small_param_grads import (
    build_backward,
)

_AR = torch.ops._c10d_functional.all_reduce.default
_RS = torch.ops._c10d_functional.reduce_scatter_tensor.default


def _check_values(rank, port, dim, layers, max_input_bytes, n_rs):
  os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
  dist.init_process_group("gloo", rank=rank, world_size=2)
  try:
    kwargs = dict(
        dim=dim,
        layers=layers,
        dtype=torch.float64,
        group_name=dist.group.WORLD.group_name,
        fake=False,
    )
    before, placeholders = build_backward(**kwargs)
    after, _ = build_backward(**kwargs)
    apply_small_param_grad_bucketing_pass(
        after, max_input_bytes=max_input_bytes
    )
    assert len(after.graph.find_nodes(op="call_function", target=_AR)) == 1
    assert (
        len(after.graph.find_nodes(op="call_function", target=_RS)) == n_rs
    ), after.graph
    torch.manual_seed(rank)
    inputs = [
        torch.randn(p.meta["val"].shape, dtype=torch.float64)
        for p in placeholders
    ]
    for x, y in zip(before(*inputs), after(*inputs), strict=True):
      assert x.shape == y.shape, (x.shape, y.shape)
      assert torch.equal(x, y), (x - y).abs().max()
  finally:
    dist.destroy_process_group()


class BucketSmallParamGradsValuesTest(parameterized.TestCase):

  # dim 16: norms and gates (128 B in f64) are deferred, wq (16 KiB) stays,
  # unless the threshold takes it too. dim 2500: each norm and gate spans
  # three rows of 1024, the last one partial; wq (2.4 MiB) stays.
  @parameterized.parameters(
      (16, 2, 1024, 2), (16, 3, 1 << 30, 0), (2500, 2, 64 * 1024, 2)
  )
  def test_float64_gradients_are_unchanged(
      self, dim, layers, max_input_bytes, n_rs
  ):
    # Two ranks: this proves the concat / pad / slice / rank-chunk indexing,
    # not that a larger group adds in the same order.
    with socket.socket() as s:
      s.bind(("127.0.0.1", 0))
      port = s.getsockname()[1]
    mp.spawn(
        _check_values,
        args=(port, dim, layers, max_input_bytes, n_rs),
        nprocs=2,
    )


if __name__ == "__main__":
  absltest.main()
