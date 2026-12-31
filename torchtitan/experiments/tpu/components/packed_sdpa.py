# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Packed-document-aware SDPA for TPU recipes that run without Splash.

This is a temporary stopgap (see
https://github.com/google-pytorch/torchtitan/issues/522). Upstream removed
``ScaledDotProductInnerAttention`` in pytorch/torchtitan#5296 in favor of
Flex/Varlen; TPU keeps SDPA only as a SplashAttention hook and CPU/debug
fallback. Retire this path once TPU hooks FlexAttention / SplashAttention
directly and parity tests compare TPU Splash vs. GPU Flex.

The dataloader packs several documents into each row and restarts
``positions`` at 0 for every document. Upstream
``ScaledDotProductInnerAttention`` only supports plain causal attention and
ignores ``positions``, so it attends across documents. On TPU the Splash /
Tokamax Splash patches replace it with a kernel that masks documents, but they
are only applied when a recipe enables them. Recipes that leave them off (debug
and small models) should use ``SlidingWindowScaledDotProductInnerAttention``
instead, which masks documents itself and is still picked up by the Splash
patches if a run enables them.
"""

from torchtitan.config import derive
from torchtitan.experiments.tpu.muse_glimmer.attention import SlidingWindowScaledDotProductInnerAttention
from torchtitan.experiments.tpu.components.attention import ScaledDotProductInnerAttention
from torchtitan.models.base.module import Module

__all__ = ["use_packed_document_sdpa"]


def use_packed_document_sdpa(model_config: Module.Config) -> Module.Config:
  """Replaces plain SDPA inner attention with a packed-document-aware SDPA.

  Only exact ``ScaledDotProductInnerAttention`` configs are replaced (with
  ``window_size=None``, i.e. full causal attention within each document); other
  inner attentions, including subclasses that already handle ``positions``, are
  left unchanged. Modifies ``model_config`` in place and returns it.

  Args:
    model_config: A model config whose attention layers pass ``positions`` (or
      ``segment_ids``) to their inner attention.

  Returns:
    The same config.
  """
  for _, inner, parent, field_name in model_config.traverse(
      ScaledDotProductInnerAttention.Config
  ):
    is_plain_sdpa = type(inner) is ScaledDotProductInnerAttention.Config
    if parent is None or not is_plain_sdpa:
      continue
    setattr(
        parent,
        field_name,
        derive(inner, SlidingWindowScaledDotProductInnerAttention.Config),
    )
  return model_config
