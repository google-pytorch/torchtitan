"""Qwen3.5 (text-only Dense and MoE) on TPU.

Wraps upstream ``torchtitan.models.qwen3_5`` for the TPU lane
(``use_tpu_modules``):

* Drops the vision encoder (text-only training).
* Swaps every GatedDeltaNet's inner module for ``TpuInnerGatedDeltaNet`` and
  its output norm for ``TpuRMSNormGated``; upstream's inner module runs
  CUDA/Triton ``attn_gym`` kernels.
* Swaps every layer for ``TpuQwen35TransformerBlock`` and every GatedDeltaNet
  for ``TpuGatedDeltaNet``, which pass ``positions`` down to
  ``TpuInnerGatedDeltaNet``, so packed documents restart the causal
  convolution and the delta-rule state (upstream: ``cu_seqlens``, built only
  for the flex and varlen backends), unless ``document_resets.enabled=False``
  (the pretraining benchmark recipes).
* Swaps every full-attention layer for ``TpuQwen35Attention`` with a
  ``SlidingWindowScaledDotProductInnerAttention`` without a window, so packed
  documents are masked on SDPA and the Splash patch sees ``positions``.
* Uses ``TpuQwen35Model``, whose context-parallel input sharding goes through
  the CP inner attention's ``cp_shard`` (as core ``Decoder`` does). CP recipes
  also run the GatedDeltaNet head-parallel (``cp_gated_delta``; see
  ``config_registry._qwen35_cp``).
* Turns off the expert-bias balancer (``load_balance_coeff=None``): HF
  checkpoints, and so ``Qwen35StateDictAdapter``, have no ``expert_bias``.
* Gives the GatedDeltaNet's depthwise convolutions a ``param_init`` (the
  ``nn.Conv1d`` default): their ``reset_parameters()`` would initialize
  SimpleFSDP's all-gathered copy, not the sharded weight.
* Parallelizes with ``infra.parallelize.parallelize_qwen3_5``.
"""

from functools import partial
import math

from torch import nn
from torchtitan.config import derive
from torchtitan.experiments.tpu.muse_glimmer.attention import SlidingWindowScaledDotProductInnerAttention

# Before `torchtitan.models.qwen3_5`, which imports the CUDA-only `attn_gym`.
from torchtitan.experiments.tpu.qwen3_5 import attn_gym_stub  # pylint: disable=unused-import

# Registers the GatedDeltaNet CP validator and reverter
# (validate_tpu_context_parallel / revert_tpu_context_parallel).
from torchtitan.experiments.tpu.qwen3_5 import cp_gated_delta  # pylint: disable=unused-import
from torchtitan.experiments.tpu.qwen3_5.gated_delta import (
    TpuGatedDeltaKernel,
    TpuGatedDeltaNet,
    TpuInnerGatedDeltaNet,
    TpuRMSNormGated,
)
from torchtitan.experiments.tpu.qwen3_5.infra.parallelize import parallelize_qwen3_5
from torchtitan.experiments.tpu.qwen3_5.model import TpuQwen35Attention, TpuQwen35Model, TpuQwen35TransformerBlock
from torchtitan.models.common.attention.gdn import GDN as GatedDeltaNet
import torchtitan.models.qwen3_5 as upstream_qwen3_5
from torchtitan.models.qwen3_5 import Qwen35Model
from torchtitan.models.qwen3_5.flavors import MODEL_FLAVORS as qwen3_5_configs
from torchtitan.models.qwen3_5.model import Qwen35Attention
from typing import Any
from torchtitan.experiments.tpu.components.attention import apply_tpu_converters

__all__ = [
    "model_registry",
    "to_tpu_model_config",
    "qwen3_5_configs",
    "use_tpu_modules",
]

# `nn.Conv1d.reset_parameters`'s initializer (the convolutions have no bias).
_CONV1D_INIT = {"weight": partial(nn.init.kaiming_uniform_, a=math.sqrt(5))}


def use_tpu_modules(config: Qwen35Model.Config) -> TpuQwen35Model.Config:
  """Returns ``config`` as a text-only TPU config (see the module docstring).

  Args:
    config: An upstream Qwen3.5 model config; its layer configs are modified in
      place.

  Returns:
    A ``TpuQwen35Model.Config`` without a vision encoder.
  """
  for i, layer in enumerate(config.layers):
    if isinstance(layer.attention, GatedDeltaNet.Config):
      inner_cfg = derive(
          layer.attention.inner_attention,
          TpuInnerGatedDeltaNet.Config,
          kernel=TpuGatedDeltaKernel.Config(),
      )
      if getattr(inner_cfg, "sharding_config", None) is not None:
        from dataclasses import replace  # pylint: disable=g-import-not-at-top

        in_shardings = dict(inner_cfg.sharding_config.input_shardings or {})
        proj = in_shardings.pop("mixed_qkv_TC", None)
        if proj is not None:
          in_shardings.setdefault("query_TC", proj)
          in_shardings.setdefault("key_TC", proj)
          in_shardings.setdefault("value_TC", proj)
        in_shardings.pop("attention_metadata", None)
        inner_cfg = replace(
            inner_cfg,
            sharding_config=replace(
                inner_cfg.sharding_config, input_shardings=in_shardings
            ),
        )
      layer.attention = derive(
          layer.attention,
          TpuGatedDeltaNet.Config,
          inner_attention=inner_cfg,
          norm=derive(layer.attention.norm, TpuRMSNormGated.Config),
      )
      # TPU: SimpleFSDP-safe init; reset_parameters() inits a gathered copy.
      for conv in (
          layer.attention.conv_q,
          layer.attention.conv_k,
          layer.attention.conv_v,
      ):
        conv.param_init = _CONV1D_INIT
    elif isinstance(layer.attention, Qwen35Attention.Config):
      layer.attention = derive(
          layer.attention,
          TpuQwen35Attention.Config,
          inner_attention=SlidingWindowScaledDotProductInnerAttention.Config(),
      )
    if hasattr(layer.feed_forward, "load_balance_coeff"):
      layer.feed_forward.load_balance_coeff = None
    config.layers[i] = derive(layer, TpuQwen35TransformerBlock.Config)
  return derive(config, TpuQwen35Model.Config)


def model_registry(
    flavor: str,
    *,
    seq_len: int | None = None,
    attn_backend: str = "sdpa",
    converters: list[Any] | None = None,
    parallelism=None,
) -> Qwen35Model.Config:
  """Returns a TPU ``Qwen35Model.Config`` for a text-only Qwen3.5 flavor."""
  if attn_backend != "sdpa":
    raise ValueError(
        "Qwen3.5 on TPU supports only attn_backend='sdpa', got "
        f"{attn_backend!r}"
    )
  if parallelism is None:
    from torchtitan.config.parallelism import ParallelismConfig
    parallelism = ParallelismConfig()
  config = upstream_qwen3_5.build_model_config(
      flavor,
      seq_len=seq_len,
      attn_backend="flex",
      parallelism=parallelism,
  )
  config = apply_tpu_converters(config, converters)
  return to_tpu_model_config(config)


def to_tpu_model_config(model_config: Qwen35Model.Config) -> TpuQwen35Model.Config:
  """Returns ``model_config`` with TPU modules and ``TpuQwen35Model.Config``."""
  return use_tpu_modules(model_config)


from .config_registry import *  # pylint: disable=wildcard-import,g-import-not-at-top,g-bad-import-order
