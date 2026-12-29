# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
from dataclasses import dataclass

from torchtitan.experiments.tpu.components.expert_parallel import (
    use_expert_parallel_from_config,
)
from torchtitan.models.deepseek_v3 import DeepSeekV3Model


@dataclass(kw_only=True, slots=True)
class TpuDeepSeekV3Config(DeepSeekV3Model.Config):
  """DeepSeek-V3 config that applies TPU expert parallelism, like Qwen3's.

  `update_from_config` runs upstream's, then
  `use_expert_parallel_from_config` (a no-op at EP = 1). It adds no fields and
  still builds upstream `DeepSeekV3Model`.
  """

  @classmethod
  def from_dsv3(cls, config: DeepSeekV3Model.Config):
    """Copies ``config``'s fields into ``cls`` (a no-op if already one)."""
    if isinstance(config, cls):
      return config
    return cls(
        **{
            field.name: getattr(config, field.name)
            for field in dataclasses.fields(DeepSeekV3Model.Config)
            if field.init
        }
    )

  def update_from_config(self, *, config, **kwargs) -> None:
    del kwargs
    # Upstream #4908 removed ``DeepSeekV3Model.Config.update_from_config``.
    self.set_sharding_(config.parallelism)
    use_expert_parallel_from_config(self, config)
