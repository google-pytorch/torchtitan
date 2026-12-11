# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from unittest import mock

import pytest
import torch
import torch.nn as nn

from torchtitan.distributed.fsdp import apply_fsdp_to_decoder


class _DummyDecoder(nn.Module):
    def __init__(self, *, enable_weight_tying: bool) -> None:
        super().__init__()
        self.enable_weight_tying = enable_weight_tying
        self.tok_embeddings = nn.Embedding(16, 4)
        self.norm = nn.LayerNorm(4)
        self.lm_head = nn.Linear(4, 16, bias=False)
        self.layers = nn.ModuleDict({"0": nn.Linear(4, 4, bias=False)})


@pytest.mark.parametrize("dev_type", ["tpu", "cuda"])
@pytest.mark.parametrize("enable_weight_tying", [True, False])
def test_apply_fsdp_to_decoder_keeps_final_norm_in_root_on_tpu(
    dev_type: str, enable_weight_tying: bool
) -> None:
    model = _DummyDecoder(enable_weight_tying=enable_weight_tying)
    block = model.layers["0"]
    dp_mesh = mock.MagicMock(device_type=dev_type, mesh_dim_names=("dp_shard",))

    sharded_units: list[list[nn.Module]] = []
    forward_prefetches: dict[nn.Module, list[nn.Module]] = {}
    backward_prefetches: dict[nn.Module, list[nn.Module]] = {}

    def fake_fully_shard(module, **kwargs):
        unit = list(module) if isinstance(module, list) else [module]
        sharded_units.append(unit)
        for m in unit:
            m.set_modules_to_forward_prefetch = (
                lambda targets, _m=m: forward_prefetches.__setitem__(_m, list(targets))
            )
            m.set_modules_to_backward_prefetch = (
                lambda targets, _m=m: backward_prefetches.__setitem__(_m, list(targets))
            )
            m.set_unshard_in_backward = lambda *_a, **_kw: None

    with mock.patch("torchtitan.distributed.fsdp.fully_shard", side_effect=fake_fully_shard):
        apply_fsdp_to_decoder(
            model,
            dp_mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            pp_enabled=False,
            ep_degree=2,
            edp_mesh=mock.MagicMock(device_type=dev_type, mesh_dim_names=("efsdp",)),
        )

    sharded_modules = {m for unit in sharded_units for m in unit}
    if dev_type == "tpu":
        assert model.norm not in sharded_modules
        expected_head_unit = (
            [model.tok_embeddings, model.lm_head]
            if enable_weight_tying
            else [model.lm_head]
        )
        assert expected_head_unit in sharded_units
        assert forward_prefetches[block] == [model.lm_head]
    else:
        assert model.norm in sharded_modules
        expected_head_unit = (
            [model.tok_embeddings, model.norm, model.lm_head]
            if enable_weight_tying
            else [model.norm, model.lm_head]
        )
        assert expected_head_unit in sharded_units
        assert forward_prefetches[block] == [model.norm, model.lm_head]

    # Every module passed to forward/backward prefetch must itself be an FSDP unit.
    for prefetched in forward_prefetches.values():
        assert all(m in sharded_modules for m in prefetched)
    assert backward_prefetches[model.lm_head] == [block]
    assert [model] == sharded_units[-1]
