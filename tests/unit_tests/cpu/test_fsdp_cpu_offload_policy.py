# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from unittest import mock

import pytest
import torch
import torch.nn as nn
from torch.distributed.fsdp import CPUOffloadPolicy

from torchtitan.distributed.fsdp import (
    apply_fsdp_to_decoder,
    apply_fsdp_to_vision_encoder,
)


class _DummyDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enable_weight_tying = False
        self.tok_embeddings = None
        self.norm = None
        self.lm_head = None
        self.layers = nn.ModuleDict({"0": nn.Linear(4, 4, bias=False)})


@pytest.mark.parametrize(
    ("dev_type", "expected_pin_memory"),
    [("tpu", False), ("cuda", True)],
)
def test_cpu_offload_policy_disables_pin_memory_on_tpu(
    dev_type: str, expected_pin_memory: bool
) -> None:
    encoder = nn.Sequential(nn.Linear(4, 4, bias=False))
    model = _DummyDecoder()
    dp_mesh = mock.MagicMock(device_type=dev_type, mesh_dim_names=("dp_shard",))

    with mock.patch("torchtitan.distributed.fsdp.fully_shard") as fully_shard:
        apply_fsdp_to_vision_encoder(
            encoder,
            dp_mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            cpu_offload=True,
        )
        apply_fsdp_to_decoder(
            model,
            dp_mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            pp_enabled=False,
            cpu_offload=True,
        )

    assert fully_shard.call_count == 3
    for call in fully_shard.call_args_list:
        policy = call.kwargs["offload_policy"]
        assert isinstance(policy, CPUOffloadPolicy)
        assert policy.pin_memory is expected_pin_memory
