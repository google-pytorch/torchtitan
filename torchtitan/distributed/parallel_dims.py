# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fork divergence from upstream pytorch/torchtitan: compatibility re-export.

Upstream renamed this module to ``parallelism_context`` (and ``ParallelDims``
to ``ParallelismContext``, #4905). The TPU lane still imports the old names;
``ParallelDims`` is an alias of ``ParallelismContext``.
"""

from torchtitan.distributed.parallelism_context import (
    DistributedTopology,
    MeshAxisName,
    ParallelDims,
    ParallelismContext,
    init_device_mesh,
    register_logical_spmd_axes,
    unfold_dp_axes,
    unfold_dp_axis,
)

__all__ = [
    "DistributedTopology",
    "MeshAxisName",
    "ParallelDims",
    "ParallelismContext",
    "init_device_mesh",
    "register_logical_spmd_axes",
    "unfold_dp_axes",
    "unfold_dp_axis",
]
