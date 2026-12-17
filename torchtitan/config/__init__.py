# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch

TORCH_DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}

from .configs import CommConfig, DebugConfig, TrainingConfig
from .configurable import Configurable
from .function import Function
from .loader import ConfigLoader
from .override import (
    apply_overrides,
    clear_overrides,
    derive,
    Override,
    override,
    OverrideConfig,
)
def __getattr__(name: str):
    # Fork divergence from upstream pytorch/torchtitan: lazy-import parallelism
    # to avoid a circular import when torchtitan.distributed.context_parallel
    # is imported before torchtitan.config.
    if name in ("FSDPSymmMemScope", "ParallelismConfig"):
        from . import parallelism

        return getattr(parallelism, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ConfigLoader",
    "Configurable",
    "Function",
    "TORCH_DTYPE_MAP",
    # Config dataclasses
    "CommConfig",
    "TrainingConfig",
    "DebugConfig",
    "FSDPSymmMemScope",
    "ParallelismConfig",
    # Override mechanism
    "OverrideConfig",
    "Override",
    "override",
    "derive",
    "apply_overrides",
    "clear_overrides",
]
