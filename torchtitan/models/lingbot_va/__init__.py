# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LingBot-VA: a video-action flow-matching transformer initialized from Wan2.2.

Reference implementation: https://github.com/Robbyant/lingbot-va
"""

from torchtitan.config.transform import (
    ModelConfigConverter,
    validate_converter_compatibility,
)
from torchtitan.protocols.model_spec import ModelSpec

from .model import LingBotVAModel
from .parallelize import parallelize_lingbot_va
from .state_dict_adapter import LingBotVAStateDictAdapter

__all__ = ["LingBotVAModel", "lingbot_va_configs", "parallelize_lingbot_va"]


def _lingbot_va_base() -> LingBotVAModel.Config:
    """`transformer/config.json` of robbyant/lingbot-va-base (about 5.09B parameters)."""
    return LingBotVAModel.Config()


def _lingbot_va_debug() -> LingBotVAModel.Config:
    """Two narrow blocks with the full model's input and output shapes."""
    return LingBotVAModel.Config(
        num_attention_heads=4,
        attention_head_dim=24,
        ffn_dim=256,
        num_layers=2,
    )


# flavor -> (config builder, nominal sequence length used for FLOP accounting)
lingbot_va_configs = {
    "base": (_lingbot_va_base, 4096),
    "debug": (_lingbot_va_debug, 4096),
}


def model_registry(
    flavor: str,
    converters: list[ModelConfigConverter.Config] | None = None,
    *,
    seq_len: int | None = None,
) -> ModelSpec:
    get_config, default_seq_len = lingbot_va_configs[flavor]
    config = get_config()
    if converters is not None:
        validate_converter_compatibility(converters)
        for c in converters:
            config = c.build().convert(config)
    return ModelSpec(
        name="lingbot_va",
        flavor=flavor,
        model=config,
        # Positions are computed per batch, so there is no cache to size; this
        # only sets the sequence length assumed by the FLOP estimate.
        max_context_length=seq_len or default_seq_len,
        parallelize_fn=parallelize_lingbot_va,
        pipelining_fn=None,
        post_optimizer_build_fn=None,
        state_dict_adapter=LingBotVAStateDictAdapter,
    )
