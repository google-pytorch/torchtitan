# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Deferring a scan body's small gradient reductions leaves values unchanged.

Runs on two gloo ranks; kept apart from
``test_bucket_small_param_grads_scan.py`` because it spawns processes, like
the repo's other ``*_distributed.py`` tests.
"""

import os
import socket

from absl.testing import absltest, parameterized
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchtitan.experiments.graph_trainer.make_fx_tracer import run_traced
from torchtitan.experiments.tpu.graph_trainer.passes.bucket_reduce_scatters import (
    apply_scan_reduce_scatter_bucketing_pass,
)
from torchtitan.experiments.tpu.graph_trainer.passes.bucket_small_param_grads import (
    apply_small_param_grad_bucketing_pass,
)
from torchtitan.experiments.tpu.graph_trainer.tests.test_bucket_small_param_grads_scan import (
    calls,
    trace_scan_step,
)

_AR = torch.ops._c10d_functional.all_reduce.default


def _check_values(rank, port, dim, reduce_dtype, max_input_bytes, rs_bucket):
  os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
  dist.init_process_group("gloo", rank=rank, world_size=2)
  try:
    traced, inputs, _, body = trace_scan_step(
        torch.float64, dim=dim, reduce_dtype=reduce_dtype
    )
    before = run_traced(traced)(*inputs)
    apply_small_param_grad_bucketing_pass(
        traced.gm, max_input_bytes=max_input_bytes
    )
    if rs_bucket:
      apply_scan_reduce_scatter_bucketing_pass(
          traced.gm, max_input_bytes=1 << 30
      )
    assert not calls(body, _AR), body.graph
    assert len(calls(traced.gm, _AR)) == 1, traced.gm.graph
    after = run_traced(traced)(*inputs)
    for x, y in zip(before, after, strict=True):
      assert x.shape == y.shape, (x.shape, y.shape)
      assert torch.equal(x, y), (x - y).abs().max()
  finally:
    dist.destroy_process_group()


class BucketSmallParamGradsScanValuesTest(parameterized.TestCase):

  # dim 32: the norms, bias and conv kernel are deferred, a stays in the
  # body. reduce_dtype float32: the body casts each reduced gradient back to
  # float64, which the bucket replays on the stack. dim 2500: each deferred
  # layer gradient spans several rows of 1024, the last one partial. Last:
  # scan reduce-scatter bucketing then takes a and the conv kernel.
  @parameterized.parameters(
      (32, None, 1024, False),
      (32, torch.float32, 1024, False),
      (2500, None, 64 * 1024, False),
      (64, None, 512, True),
  )
  def test_float64_gradients_are_unchanged(
      self, dim, reduce_dtype, max_input_bytes, rs_bucket
  ):
    # Two ranks: this proves the stacking, concat / pad / slice and per-layer
    # rank-chunk indexing, not that a larger group adds in the same order.
    with socket.socket() as s:
      s.bind(("127.0.0.1", 0))
      port = s.getsockname()[1]
    mp.spawn(
        _check_values,
        args=(port, dim, reduce_dtype, max_input_bytes, rs_bucket),
        nprocs=2,
    )


if __name__ == "__main__":
  absltest.main()
