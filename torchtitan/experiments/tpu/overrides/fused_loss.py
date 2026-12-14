# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Output-projection override for fused linear cross entropy on TPU."""

from dataclasses import dataclass
from typing import cast

import torch

from torchtitan.components.lora import _frozen_config_class_cache
from torchtitan.components.lora import _make_frozen_config
from torchtitan.config import derive, override
from torchtitan.models.common import Linear
from torchtitan.models.muse_glimmer.model import SoftCappedLinear


class FusedLossLinearWrapper(Linear):
  """LM-head replacement that supplies operands to a fused loss.

  This module owns the same ``lm_head.weight`` as an ordinary ``Linear``, but
  its forward does not execute the projection or the loss. Instead, it returns
  ``(hidden_states, weight.T)``. ``PallasCrossEntropyLoss`` consumes that pair
  and performs the deferred linear projection, softmax, and cross entropy in a
  single fused kernel without materializing the full logits tensor.

  Constructing the wrapper from ``Linear.Config`` preserves the normal weight
  initialization, sharding, optimizer ownership, and checkpoint key.

  When the replaced head was a ``SoftCappedLinear`` (Muse Glimmer), its
  ``soft_cap`` / ``output_multiplier`` are recorded on the wrapper so the head
  it stands in for is auditable; the transform itself is applied by
  ``PallasCrossEntropyLoss`` (configured with the same two values), since the
  wrapper never sees the logits.
  """

  # Tells workarounds.use_output_projection_patch that forward already returns
  # the fused-loss operands, so the overridden forward is safe to bypass.
  returns_loss_operands = True

  @dataclass(kw_only=True, slots=True)
  class Config(Linear.Config):
    soft_cap: float | None = None
    output_multiplier: float = 1.0

  def __init__(self, config: Config):
    if config.bias:
      raise ValueError("Fused linear loss does not support a biased LM head")
    super().__init__(config)
    self.soft_cap = config.soft_cap
    self.output_multiplier = config.output_multiplier

  def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x, self.weight.t()


def _derive_fused_loss_config(
    cfg: Linear.Config,
    expected_config_cls: type[Linear.Config],
    **deltas: object,
) -> FusedLossLinearWrapper.Config:
  """Derive a fused-loss LM-head config, preserving LoRA frozen wrappers."""
  frozen_cls = _frozen_config_class_cache.get(expected_config_cls)
  # Exact type checks are intentional: subclasses with different owners
  # (e.g. LoRALinear.Config or SoftCappedLinear.Config under Linear.Config)
  # must not be silently replaced by FusedLossLinearWrapper.
  is_frozen = frozen_cls is not None and type(cfg) is frozen_cls  # pylint: disable=unidiomatic-typecheck
  if type(cfg) is not expected_config_cls and not is_frozen:  # pylint: disable=unidiomatic-typecheck
    owner = getattr(cfg, "_owner", None)
    actual_name = (
        f"{owner.__name__}.Config"
        if owner is not None
        else type(cfg).__qualname__
    )
    raise ValueError(
        f"Expected {expected_config_cls.__qualname__} (or its LoRA-frozen"
        f" subclass), got {actual_name}; custom or LoRA-adapted lm_head"
        " modules are incompatible with FusedLossLinearWrapper."
    )
  derived = derive(cfg, FusedLossLinearWrapper.Config, **deltas)
  if is_frozen:
    return cast(FusedLossLinearWrapper.Config, _make_frozen_config(derived))
  return derived


@override(
    # Upstream d771abb0 made `override()` keyword-only and removed the separate
    # name argument: an override is now identified by the decorated factory's
    # import path, which is what `override.imports` lists.
    # `exact=False` lets LoRAConverter's FrozenConfig subclass match;
    # `_derive_fused_loss_config` rejects any other subclass and preserves
    # parameter freezing.
    target=Linear.Config,
    fqns=["model_spec.model.lm_head"],
    exact=False,
    description="Defer the Qwen LM-head projection to TPU fused cross entropy.",
)
def fused_loss_lm_head(cfg: Linear.Config) -> FusedLossLinearWrapper.Config:
  """Replace a plain or LoRA-frozen Linear lm_head with FusedLossLinearWrapper."""
  return _derive_fused_loss_config(cfg, Linear.Config)


@override(
    target=SoftCappedLinear.Config,
    fqns=["model_spec.model.lm_head"],
    exact=False,
    description=(
        "Defer the Muse Glimmer soft-capped LM-head projection to TPU fused"
        " cross entropy (the cap is re-applied inside the loss kernel)."
    ),
)
def fused_loss_soft_capped_lm_head(
    cfg: SoftCappedLinear.Config,
) -> FusedLossLinearWrapper.Config:
  """Replace a plain or LoRA-frozen SoftCappedLinear lm_head for fused loss."""
  return _derive_fused_loss_config(
      cfg,
      SoftCappedLinear.Config,
      soft_cap=cfg.output_soft_cap_temp,
      output_multiplier=cfg.output_multiplier,
  )


__all__ = [
    "FusedLossLinearWrapper",
    "fused_loss_lm_head",
    "fused_loss_soft_capped_lm_head",
]
