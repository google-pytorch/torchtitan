"""Tests for the discarded MoE token-counter override."""

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import nn

from torchtitan.experiments.tpu.components.router import (
    TpuDeepSeekV3Router,
    TpuTokenChoiceTopKRouter,
)
from torchtitan.experiments.tpu.overrides.discarded_token_counter import (
    TpuDiscardedTokenCounterDeepSeekV3Router,
    TpuDiscardedTokenCounterMoE,
    TpuDiscardedTokenCounterRouter,
    TpuDiscardedTokenCounterTpuDeepSeekV3Router,
    TpuDiscardedTokenCounterTpuRouter,
    tpu_discarded_token_counter,
)
from torchtitan.models.common.activation import Softmax
from torchtitan.models.common.config_utils import make_aux_loss_config, make_moe_config
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import (
    GroupedExperts,
    MoE,
    RoutedExperts,
    TokenChoiceTopKRouter,
)
from torchtitan.models.common.token_dispatcher import LocalTokenDispatcher
from torchtitan.models.deepseek_v3.moe import DeepSeekV3Router


_NUM_EXPERTS, _TOP_K, _DIM = 4, 2, 8
# Upstream d771abb0 folds `[B, S]` into one packed `[T]` token stream, so the
# MoE sees `[T, D]`. `_SEQ` is only kept around because the fork's
# sequence-wise aux loss still needs to know where the sequences are; it
# learns that from the TT-UNFLATTEN-SHIM context, not from the input's shape.
_BATCH, _SEQ = 2, 6
_TOKENS = _BATCH * _SEQ


def _moe_config(
    *,
    load_balance_coeff: float | None,
    router_cls=TokenChoiceTopKRouter,
    aux_loss: bool | None = None,
) -> MoE.Config:
  """An MoE config; by default with the fork's aux loss iff there is no coeff."""
  aux = load_balance_coeff is None if aux_loss is None else aux_loss
  config = make_moe_config(
      num_experts=_NUM_EXPERTS,
      load_balance_coeff=load_balance_coeff,
      router=router_cls.Config(
          num_experts=_NUM_EXPERTS,
          top_k=_TOP_K,
          score_func=Softmax.Config(),
          gate=Linear.Config(
              in_features=_DIM, out_features=_NUM_EXPERTS, bias=False
          ),
      ),
      routed_experts=RoutedExperts.Config(
          inner_experts=GroupedExperts.Config(
              dim=_DIM,
              hidden_dim=_DIM,
              num_experts=_NUM_EXPERTS,
          ),
          token_dispatcher=LocalTokenDispatcher.Config(
              num_experts=_NUM_EXPERTS, top_k=_TOP_K
          ),
      ),
  )
  if aux:
    # Upstream d771abb0 dropped `make_moe_config(aux_loss_type=...)`; its
    # `aux_loss_coeff` only builds the microbatch-wise loss. The sequence-wise
    # variant this test exercises is a fork addition set as
    # `TokenChoiceTopKRouter.Config.aux_loss`.
    config.router.aux_loss = make_aux_loss_config(
        type="sequence_wise", coeff=1e-3, top_k=_TOP_K
    )
    config.router.aux_loss.global_batch_size = _BATCH
    config.router.aux_loss.seq_len = _SEQ
  return config


class TpuDiscardedTokenCounterMoETest(parameterized.TestCase):

  @parameterized.parameters(1e-3, None)
  def test_counter_accumulates_only_for_the_bias_scheme(self, coeff):
    """The counter must stay untouched under the aux loss, so scan can trace it."""
    torch.manual_seed(0)
    moe = tpu_discarded_token_counter(_moe_config(load_balance_coeff=coeff)).build()
    for p in moe.parameters():
      nn.init.normal_(p, std=0.02)

    moe(torch.randn(_TOKENS, _DIM))

    expected = _TOKENS * _TOP_K if coeff is not None else 0
    self.assertEqual(moe.router.tokens_per_expert_E.sum().item(), expected)

  def test_output_matches_the_base_class(self):
    torch.manual_seed(0)
    base = _moe_config(load_balance_coeff=None).build()
    for p in base.parameters():
      nn.init.normal_(p, std=0.02)
    overridden = tpu_discarded_token_counter(_moe_config(load_balance_coeff=None)).build()
    overridden.load_state_dict(base.state_dict())

    x = torch.randn(_TOKENS, _DIM)
    torch.testing.assert_close(overridden(x), base(x), rtol=0, atol=0)


  @parameterized.parameters(
      (TokenChoiceTopKRouter, TpuDiscardedTokenCounterRouter),
      # DeepSeek-V3's router subclass, which the 671B scan recipes use.
      (DeepSeekV3Router, TpuDiscardedTokenCounterDeepSeekV3Router),
      # The TPU router of `TpuRouterConverter`, which the Qwen3.5 and Qwen3.8
      # MoE recipes use.
      (TpuTokenChoiceTopKRouter, TpuDiscardedTokenCounterTpuRouter),
      # DeepSeek-V3 under `--tpu_config.ep_router_vpu_gather`.
      (TpuDeepSeekV3Router, TpuDiscardedTokenCounterTpuDeepSeekV3Router),
  )
  def test_router_counter_is_discarded_for_each_router(
      self, router_cls, discarding_cls
  ):
    """Under scan no router may write the counter it closed over."""
    torch.manual_seed(0)
    base = _moe_config(load_balance_coeff=None, router_cls=router_cls).build()
    for p in base.parameters():
      nn.init.normal_(p, std=0.02)
    config = tpu_discarded_token_counter(
        _moe_config(load_balance_coeff=None, router_cls=router_cls)
    )
    self.assertIs(type(config.router), discarding_cls.Config)
    overridden = config.build()
    self.assertIs(type(overridden.router), discarding_cls)
    overridden.load_state_dict(base.state_dict())

    x = torch.randn(_TOKENS, _DIM)
    torch.testing.assert_close(overridden(x), base(x), rtol=0, atol=0)
    # Read the buffer itself: the attribute hands out a throwaway.
    counter = overridden.router._buffers["tokens_per_expert_E"]  # pylint: disable=protected-access
    self.assertEqual(counter.sum().item(), 0)
    self.assertEqual(
        base.router.tokens_per_expert_E.sum().item(), _TOKENS * _TOP_K
    )

  @parameterized.product(
      router_cls=(
          TokenChoiceTopKRouter,
          DeepSeekV3Router,
          TpuTokenChoiceTopKRouter,
          TpuDeepSeekV3Router,
      ),
      aux_loss=(False, True),
  )
  def test_router_counter_is_discarded_with_a_padding_mask(
      self, router_cls, aux_loss
  ):
    """Also without an aux loss (counts by `histc`) and with padded tokens."""
    torch.manual_seed(0)
    base = _moe_config(
        load_balance_coeff=None, router_cls=router_cls, aux_loss=aux_loss
    ).build()
    for p in base.parameters():
      nn.init.normal_(p, std=0.02)
    overridden = tpu_discarded_token_counter(
        _moe_config(
            load_balance_coeff=None, router_cls=router_cls, aux_loss=aux_loss
        )
    ).build()
    overridden.load_state_dict(base.state_dict())
    self.assertEqual(base.router.build_routing_map, aux_loss)

    x = torch.randn(_TOKENS, _DIM)
    padding_mask = torch.zeros(_TOKENS, dtype=torch.bool)
    padding_mask[-3:] = True
    torch.testing.assert_close(
        overridden(x, padding_mask_T=padding_mask),
        base(x, padding_mask_T=padding_mask),
        rtol=0,
        atol=0,
    )
    counter = overridden.router._buffers["tokens_per_expert_E"]  # pylint: disable=protected-access
    self.assertEqual(counter.sum().item(), 0)
    # The base router counts the tokens that are not padding.
    self.assertEqual(
        base.router.tokens_per_expert_E.sum().item(), (_TOKENS - 3) * _TOP_K
    )

  def test_tpu_router_keeps_its_gather_option(self):
    """The discarding TPU router is still a TPU router with its TPU options."""
    moe_config = _moe_config(
        load_balance_coeff=None, router_cls=TpuTokenChoiceTopKRouter
    )
    moe_config.router.vpu_gather_bwd = True
    moe_config.router.iterative_topk = True
    config = tpu_discarded_token_counter(moe_config)
    self.assertIsInstance(config.router, TpuTokenChoiceTopKRouter.Config)
    self.assertTrue(config.router.vpu_gather_bwd)
    self.assertTrue(config.router.iterative_topk)
    router = config.build().router
    self.assertIsInstance(router, TpuTokenChoiceTopKRouter)
    self.assertTrue(router.vpu_gather_bwd)
    self.assertTrue(router.iterative_topk)

    moe_approx = _moe_config(
        load_balance_coeff=None, router_cls=TpuTokenChoiceTopKRouter
    )
    moe_approx.router.approx_topk = True
    moe_approx.router.approx_topk_recall = 0.90
    cfg_approx = tpu_discarded_token_counter(moe_approx)
    self.assertTrue(cfg_approx.router.approx_topk)
    self.assertAlmostEqual(cfg_approx.router.approx_topk_recall, 0.90)
    r_approx = cfg_approx.build().router
    self.assertTrue(r_approx.approx_topk)
    self.assertAlmostEqual(r_approx.approx_topk_recall, 0.90)

  def test_bias_scheme_keeps_the_router(self):
    """With a coefficient the expert-bias hook reads the counter."""
    config = tpu_discarded_token_counter(
        _moe_config(load_balance_coeff=1e-3, router_cls=DeepSeekV3Router)
    )
    self.assertIs(type(config.router), DeepSeekV3Router.Config)


if __name__ == "__main__":
  absltest.main()
