"""Sends the router's `tokens_per_expert_E` accumulation to a throwaway tensor.

The counter only ever feeds the expert-bias update, so with no
`load_balance_coeff` nothing reads it -- but `TokenChoiceTopKRouter.forward`
writes it anyway, and a scan body cannot write to a tensor it closed over.

The override claims exact `MoE.Config` nodes only; MoE subclasses (Gemma4MoE,
GptOssMoE, KimiLatentMoE) are not claimed and keep writing their counter. In a
claimed MoE the router is replaced when its exact type is a key of
`_DISCARDING_ROUTER_CONFIGS`; for any other router the override logs a warning
and the counter is still written.
"""

from dataclasses import dataclass, replace
import logging

import torch

from torchtitan.config import derive, override
from torchtitan.experiments.tpu.components.router import (
    TpuDeepSeekV3Router,
    TpuRoundRobinTokenChoiceTopKRouter,
    TpuTokenChoiceTopKRouter,
)
from torchtitan.models.common.moe import (
    MoE,
    RoundRobinTokenChoiceTopKRouter,
    TokenChoiceTopKRouter,
)
from torchtitan.models.deepseek_v3.moe import DeepSeekV3Router

logger = logging.getLogger(__name__)

class _DiscardedAuxLossMixin:
  """Avoid mutating aux_loss accumulator buffers inside scan."""

  def _accumulate_expert_counts(self, counts_E: torch.Tensor) -> torch.Tensor:
    return self._reduce_token_partials(counts_E, include_dp_axis=True)

  def __getattr__(self, name: str):
    value = super().__getattr__(name)
    if name != "instance_acc":
      return value
    return torch.zeros_like(value)


_DISCARDED_AUX_LOSS_SUBCLASSES: dict[type, type] = {}



class _DiscardedTokenCounterMixin:
  """Hands out a throwaway in place of a router's `tokens_per_expert_E`.

  Mixed in ahead of a router class. Only the `tokens_per_expert_E` attribute
  differs: every parameter, buffer, and checkpoint key is inherited unchanged,
  and the output is bit-identical to the router class.
  """

  def __init__(self, config):
    super().__init__(config)
    if self.aux_loss is not None:
      cls = type(self.aux_loss)
      if not issubclass(cls, _DiscardedAuxLossMixin):
        sub_cls = _DISCARDED_AUX_LOSS_SUBCLASSES.get(cls)
        if sub_cls is None:
          sub_cls = type(
              f"TpuDiscarded{cls.__name__}",
              (_DiscardedAuxLossMixin, cls),
              {},
          )
          _DISCARDED_AUX_LOSS_SUBCLASSES[cls] = sub_cls
        self.aux_loss.__class__ = sub_cls

  def __getattr__(self, name: str):
    value = super().__getattr__(name)
    if name != "tokens_per_expert_E":
      return value
    # The router's `add_` has to land on a tensor allocated *inside* the scan
    # body. Swapping `_buffers` around the call instead would not do: that is
    # a mutation of state the body closed over, which is the very thing a
    # higher-order op rejects. A plain property cannot do this either --
    # `register_buffer` probes `hasattr` and would refuse the name.
    return torch.zeros_like(value)


class TpuDiscardedTokenCounterRouter(
    _DiscardedTokenCounterMixin, TokenChoiceTopKRouter
):
  """`TokenChoiceTopKRouter` that discards its token counter."""

  @dataclass(kw_only=True, slots=True)
  class Config(TokenChoiceTopKRouter.Config):
    pass


class TpuDiscardedTokenCounterDeepSeekV3Router(
    _DiscardedTokenCounterMixin, DeepSeekV3Router
):
  """`DeepSeekV3Router` that discards its token counter.

  The counter write DeepSeek-V3's router subclass inherits is the same one.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(DeepSeekV3Router.Config):
    pass


class TpuDiscardedTokenCounterTpuRouter(
    _DiscardedTokenCounterMixin, TpuTokenChoiceTopKRouter
):
  """`TpuTokenChoiceTopKRouter` that discards its token counter.

  For the TPU router that `TpuRouterConverter` selects (the Qwen3.5 and
  Qwen3.8 MoE recipes): it only changes the top-k score gather, which this
  class and its `vpu_gather_bwd` config field keep.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(TpuTokenChoiceTopKRouter.Config):
    pass


class TpuDiscardedTokenCounterTpuDeepSeekV3Router(
    _DiscardedTokenCounterMixin, TpuDeepSeekV3Router
):
  """`TpuDeepSeekV3Router` that discards its token counter.

  For DeepSeek-V3 with `--tpu_config.ep_router_vpu_gather`, which swaps in the
  TPU router before this override runs.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(TpuDeepSeekV3Router.Config):
    pass


class TpuDiscardedTokenCounterRoundRobinRouter(
    _DiscardedTokenCounterMixin, RoundRobinTokenChoiceTopKRouter
):
  """``RoundRobinTokenChoiceTopKRouter`` that discards its token counter."""

  @dataclass(kw_only=True, slots=True)
  class Config(RoundRobinTokenChoiceTopKRouter.Config):
    pass


class TpuDiscardedTokenCounterTpuRoundRobinRouter(
    _DiscardedTokenCounterMixin, TpuRoundRobinTokenChoiceTopKRouter
):
  """``TpuRoundRobinTokenChoiceTopKRouter`` that discards its token counter."""

  @dataclass(kw_only=True, slots=True)
  class Config(TpuRoundRobinTokenChoiceTopKRouter.Config):
    pass


# Router config type -> its counter-discarding replacement. Exact types only: a
# subclass may read the counter or change how it is written.
_DISCARDING_ROUTER_CONFIGS = {
    TokenChoiceTopKRouter.Config: TpuDiscardedTokenCounterRouter.Config,
    TpuTokenChoiceTopKRouter.Config: TpuDiscardedTokenCounterTpuRouter.Config,
    RoundRobinTokenChoiceTopKRouter.Config: (
        TpuDiscardedTokenCounterRoundRobinRouter.Config
    ),
    TpuRoundRobinTokenChoiceTopKRouter.Config: (
        TpuDiscardedTokenCounterTpuRoundRobinRouter.Config
    ),
    DeepSeekV3Router.Config: TpuDiscardedTokenCounterDeepSeekV3Router.Config,
    TpuDeepSeekV3Router.Config: (
        TpuDiscardedTokenCounterTpuDeepSeekV3Router.Config
    ),
}


class TpuDiscardedTokenCounterMoE(MoE):
  """`MoE` whose router discards the token counter when nothing reads it.

  Kept as the override's target type so recipes and tests can detect it; the
  behavior lives in the routers of `_DISCARDING_ROUTER_CONFIGS`.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(MoE.Config):
    pass


@override(
    # Upstream d771abb0 made `override()` keyword-only and removed the separate
    # name argument: an override is now identified by the decorated factory's
    # import path (`...overrides.discarded_token_counter.tpu_discarded_token_counter`),
    # which is what `override.imports` lists.
    target=MoE.Config,
    exact=True,
    description=(
        "Send the router's dead token-counter accumulation to a throwaway so a"
        " decoder layer can be traced inside scan."
    ),
)
def tpu_discarded_token_counter(
    config: MoE.Config,
) -> TpuDiscardedTokenCounterMoE.Config:
  config = derive(config, TpuDiscardedTokenCounterMoE.Config)
  # With a coefficient the expert-bias hook reads the counter, so it must
  # accumulate; the counter moved from MoE to the router upstream (d34a13fd).
  if config.load_balance_coeff is None:
    discarding = _DISCARDING_ROUTER_CONFIGS.get(type(config.router))
    if discarding is None:
      # The router keeps writing its counter, which a scan body rejects.
      logger.warning(
          "tpu_discarded_token_counter does not know router %s; its token"
          " counter is still written",
          type(config.router).__qualname__,
      )
    else:
      config = replace(config, router=derive(config.router, discarding))
  return config


__all__ = [
    "TpuDiscardedTokenCounterDeepSeekV3Router",
    "TpuDiscardedTokenCounterMoE",
    "TpuDiscardedTokenCounterRoundRobinRouter",
    "TpuDiscardedTokenCounterRouter",
    "TpuDiscardedTokenCounterTpuDeepSeekV3Router",
    "TpuDiscardedTokenCounterTpuRoundRobinRouter",
    "TpuDiscardedTokenCounterTpuRouter",
    "tpu_discarded_token_counter",
]
