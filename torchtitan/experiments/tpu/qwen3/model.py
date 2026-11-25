# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
from dataclasses import dataclass

import torch.nn as nn

from torchtitan.experiments.tpu.components.expert_parallel import (
    use_expert_parallel_from_config,
)
from torchtitan.experiments.tpu.profiling.mfu_flops import (
    get_maxtext_decoder_nparams_and_flops,
)
from torchtitan.models.qwen3.model import Qwen3Model


@dataclass(kw_only=True, slots=True)
class TpuQwen3Config(Qwen3Model.Config):
    """Qwen3 config that builds the upstream model and applies TPU EP.

    ``update_from_config`` runs upstream's, then ``use_expert_parallel`` with
    ``parallelism.expert_parallel_degree`` and the ``tpu_config.ep_*`` fields,
    as ``TpuQwen35Model.Config`` does for Qwen3.5. That is a no-op at EP = 1
    and on dense models (no MoE layers). It adds no fields and keeps
    ``Qwen3Model`` as the built module, so state dicts, ``ModelSpec`` names and
    FLOPs are unchanged. The TPU Qwen3 ``model_registry`` returns this class,
    and ``MaxTextQwen3Config`` derives from it.
    """

    @classmethod
    def from_qwen3(cls, config: Qwen3Model.Config):
        """Copies ``config``'s fields into ``cls`` (a no-op if already one)."""
        if isinstance(config, cls):
            return config
        return cls(
            **{
                field.name: getattr(config, field.name)
                for field in dataclasses.fields(Qwen3Model.Config)
                if field.init
            }
        )

    def update_from_config(self, *, config, **kwargs) -> None:
        Qwen3Model.Config.update_from_config(self, config=config, **kwargs)
        use_expert_parallel_from_config(self, config)


@dataclass(kw_only=True, slots=True)
class MaxTextQwen3Config(TpuQwen3Config):
    """Qwen3 config that builds the upstream model but uses MaxText FLOPs.

    TPU Qwen3 configs report upstream torchtitan FLOPs by default. Only the
    ``*maxtext*`` recipes wrap their model config in this class, so their FLOPs
    and MFU are comparable with MaxText's. The TPU GraphTrainer config
    conversion carries it over (``graph_trainer.qwen3.with_maxtext_flops``).
    """

    def get_nparams_and_flops(
        self, model: nn.Module, seq_len: int
    ) -> tuple[int, int]:
        return get_maxtext_decoder_nparams_and_flops(self, model, seq_len)
