"""Sends the router's `tokens_per_expert_E` accumulation to a throwaway tensor.

The counter only ever feeds the expert-bias update, so with no
`load_balance_coeff` nothing reads it -- but `TokenChoiceTopKRouter.forward`
writes it anyway, and a scan body cannot write to a tensor it closed over.
"""

from dataclasses import dataclass, replace
import logging

import torch

from torchtitan.config import derive, override
from torchtitan.experiments.tpu.components.router import TpuTokenChoiceTopKRouter
from torchtitan.models.common.moe import MoE, TokenChoiceTopKRouter
from torchtitan.models.deepseek_v3.moe import DeepSeekV3Router

logger = logging.getLogger(__name__)


def _counter_or_throwaway(name: str, value):
  """Returns `value`, or a throwaway of its shape for `tokens_per_expert_E`."""
  if name != "tokens_per_expert_E":
    return value
  # The base class's `add_` has to land on a tensor allocated *inside* the
  # scan body. Swapping `_buffers` around the call instead would not do: that
  # is a mutation of state the body closed over, which is the very thing a
  # higher-order op rejects. A plain property cannot do this either --
  # `register_buffer` probes `hasattr` and would refuse the name.
  return torch.zeros_like(value)


class TpuDiscardedTokenCounterRouter(TokenChoiceTopKRouter):
  """`TokenChoiceTopKRouter` that hands out a throwaway in place of its counter.

  Only the `tokens_per_expert_E` attribute differs. Every parameter, buffer, and
  checkpoint key is inherited unchanged, and the output is bit-identical to the
  base class.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(TokenChoiceTopKRouter.Config):
    pass

  def __getattr__(self, name: str):
    return _counter_or_throwaway(name, super().__getattr__(name))


class TpuDiscardedTokenCounterDeepSeekV3Router(DeepSeekV3Router):
  """`DeepSeekV3Router` that hands out a throwaway in place of its counter.

  As `TpuDiscardedTokenCounterRouter`, for DeepSeek-V3's router subclass: the
  counter write it inherits is the same one.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(DeepSeekV3Router.Config):
    pass

  def __getattr__(self, name: str):
    return _counter_or_throwaway(name, super().__getattr__(name))


class TpuDiscardedTokenCounterTpuRouter(TpuTokenChoiceTopKRouter):
  """`TpuTokenChoiceTopKRouter` that hands out a throwaway in place of its counter.

  As `TpuDiscardedTokenCounterRouter`, for the TPU router that
  `TpuRouterConverter` selects (the Qwen3.5 and Qwen3.8 MoE recipes): it only
  changes the top-k score gather, which this class and its `vpu_gather_bwd`
  config field keep.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(TpuTokenChoiceTopKRouter.Config):
    pass

  def __getattr__(self, name: str):
    return _counter_or_throwaway(name, super().__getattr__(name))


# Router config type -> its counter-discarding replacement. Exact types only: a
# subclass may read the counter or change how it is written.
_DISCARDING_ROUTER_CONFIGS = {
    TokenChoiceTopKRouter.Config: TpuDiscardedTokenCounterRouter.Config,
    TpuTokenChoiceTopKRouter.Config: TpuDiscardedTokenCounterTpuRouter.Config,
    DeepSeekV3Router.Config: TpuDiscardedTokenCounterDeepSeekV3Router.Config,
}


class TpuDiscardedTokenCounterMoE(MoE):
  """`MoE` whose router discards the token counter when nothing reads it.

  Kept as the override's target type so recipes and tests can detect it; the
  behavior lives in `TpuDiscardedTokenCounterRouter`.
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
    "TpuDiscardedTokenCounterRouter",
    "TpuDiscardedTokenCounterTpuRouter",
    "tpu_discarded_token_counter",
]
