# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The all-gather bucketing pass leaves outputs & gradients bit-identical on two gloo ranks.

Kept apart from ``test_bucket_all_gathers.py`` because it spawns processes,
like the repo's other ``*_distributed.py`` tests.
"""

import os
import socket

from absl.testing import absltest, parameterized
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchtitan.experiments.graph_trainer.make_fx_tracer import run_traced
from torchtitan.experiments.tpu.graph_trainer.passes.bucket_all_gathers import (
    apply_scan_all_gather_bucketing_pass,
)
from torchtitan.experiments.tpu.graph_trainer.tests.test_bucket_all_gathers import (
    _all_gathers,
    _trace,
)


def _check_values(rank, port, dim, max_bucket_bytes, n_all_gathers):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        traced, (h, ws), fwd_gm, bwd_gm = _trace(torch.float64, dim)
        before = run_traced(traced)(h, ws)
        apply_scan_all_gather_bucketing_pass(
            traced.gm,
            max_output_bytes=1 << 30,
            max_bucket_bytes=max_bucket_bytes,
        )
        assert len(_all_gathers(fwd_gm)) == n_all_gathers, fwd_gm.graph
        assert len(_all_gathers(bwd_gm)) == n_all_gathers, bwd_gm.graph
        after = run_traced(traced)(h, ws)
        for x, y in zip(before, after, strict=True):
            assert torch.equal(x, y), (x - y).abs().max()
    finally:
        dist.destroy_process_group()


class BucketAllGathersValuesTest(parameterized.TestCase):

    # At dim 128, layer 0's bucket is exactly two [8, 1024] blocks: no tail pad.
    # At dim 256 in float64 with a 128 KiB cap (one tile on 2 ranks), a and b
    # (512 KiB each) stay alone and layer 1's four norms share one bucket.
    @parameterized.parameters((64, 0, 2), (128, 0, 2), (256, 128 * 1024, 3))
    def test_float64_gradients_are_bit_identical(
        self, dim, max_bucket_bytes, n_all_gathers
    ):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.spawn(
            _check_values,
            args=(port, dim, max_bucket_bytes, n_all_gathers),
            nprocs=2,
        )


if __name__ == "__main__":
    absltest.main()
