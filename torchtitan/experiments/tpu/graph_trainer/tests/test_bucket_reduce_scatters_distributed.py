# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The bucketing pass leaves gradients unchanged, on two gloo ranks.

Kept apart from ``test_bucket_reduce_scatters.py`` because it spawns
processes, like the repo's other ``*_distributed.py`` tests.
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
from torchtitan.experiments.tpu.graph_trainer.tests.test_bucket_reduce_scatters import (
    _reduce_scatters,
    _trace,
)


def _check_values(
    rank, port, dim, max_bucket_bytes, n_reduce_scatters, dense_max_chunk_elems=0
):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        traced, (h, ws), body_gm = _trace(torch.float64, dim)
        before = run_traced(traced)(h, ws)
        apply_scan_reduce_scatter_bucketing_pass(
            traced.gm,
            max_input_bytes=1 << 30,
            max_bucket_bytes=max_bucket_bytes,
            dense_max_chunk_elems=dense_max_chunk_elems,
        )
        assert len(_reduce_scatters(body_gm)) == n_reduce_scatters, body_gm.graph
        after = run_traced(traced)(h, ws)
        for x, y in zip(before, after, strict=True):
            assert torch.equal(x, y), (x - y).abs().max()
    finally:
        dist.destroy_process_group()


class BucketReduceScattersValuesTest(parameterized.TestCase):

    # At dim 128, layer 0's bucket is exactly two [8, 1024] blocks: no pad.
    # At dim 256 in float64 with a 128 KiB cap (one tile on 2 ranks), a and b
    # (512 KiB each) stay alone and layer 1's four norms share one bucket.
    @parameterized.parameters((64, 0, 2), (128, 0, 2), (256, 128 * 1024, 3))
    def test_float64_gradients_are_unchanged(
        self, dim, max_bucket_bytes, n_reduce_scatters
    ):
        # Two ranks: this proves the concat / pad / split slicing, not that a
        # larger group adds in the same order.
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.spawn(
            _check_values,
            args=(port, dim, max_bucket_bytes, n_reduce_scatters),
            nprocs=2,
        )


    @parameterized.parameters(64, 256)
    def test_dense_bucket_gradients_are_unchanged(self, dim):
        # The norms' chunks (dim // 2 elements) go to the dense all-reduce; a
        # and b stay in the reduce-scatter bucket.
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.spawn(
            _check_values,
            args=(port, dim, 0, 1, dim),
            nprocs=2,
        )

if __name__ == "__main__":
    absltest.main()
