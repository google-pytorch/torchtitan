# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import dataclasses
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torchtitan.components.lora import LoRAConverter
from torchtitan.experiments.tpu.components.qkv import (
    TpuPackedQKVConverter,
    TpuPackedQKVLinear,
)
from torchtitan.experiments.tpu.examples.gemma4.model import fused_qk_param_init
from torchtitan.experiments.tpu.examples.gemma4.model import FusedQKVLinearKeqV
from torchtitan.models.common.attention import FusedQKVLinear, ScaledDotProductInnerAttention
from torchtitan.models.common.config_utils import make_gqa_config
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.rope import CosSinRoPE

DIM = 16
N_HEADS = 4
N_KV_HEADS = 2
HEAD_DIM = 8


def _attention_config():
  init = {"weight": torch.nn.init.normal_}
  return make_gqa_config(
      dim=DIM,
      n_heads=N_HEADS,
      n_kv_heads=N_KV_HEADS,
      head_dim=HEAD_DIM,
      wqkv_param_init=init,
      wo_param_init=init,
      inner_attention=ScaledDotProductInnerAttention.Config(),
      fuse_qkv=True,
      rope=CosSinRoPE.Config(dim=HEAD_DIM, max_context_length=16, theta=10000.0),
  )


def _build_fused_and_packed():
  config = _attention_config().qkv_linear
  fused = config.build()
  packed = (
      TpuPackedQKVConverter.Config()
      .build()
      .convert(copy.deepcopy(config))
      .build()
  )
  for module in (fused, packed):
    torch.manual_seed(1234)
    module.init_states()
  return fused, packed


def _assert_state_equal(actual, expected):
  assert actual.keys() == expected.keys()
  for key in actual:
    if isinstance(actual[key], torch.Tensor):
      torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    else:
      assert actual[key] == expected[key]


def test_converter_validates_supported_config():
  config = cast(FusedQKVLinear.Config, _attention_config().qkv_linear)
  converter = TpuPackedQKVConverter.Config().build()
  converted = converter.convert(config)
  assert isinstance(converted, TpuPackedQKVLinear.Config)
  assert (converted.n_heads, converted.n_kv_heads, converted.head_dim) == (
      N_HEADS,
      N_KV_HEADS,
      HEAD_DIM,
  )
  assert converter.convert(converted) is converted

  missing_init = replace(config, wqkv=replace(config.wqkv, param_init=None))
  with pytest.raises(
      ValueError, match="explicit fused QKV parameter initializer"
  ):
    converter.convert(missing_init)

  invalid_rows = replace(
      config,
      wqkv=replace(config.wqkv, out_features=config.wqkv.out_features + 1),
  )
  with pytest.raises(ValueError, match="wqkv.out_features"):
    converter.convert(invalid_rows).build()

  with pytest.raises(ValueError, match="supports TP=1 only"):
    converted.build().parallelize(SimpleNamespace(tp=2))


def test_packed_qkv_matches_fused_semantics_and_checkpoint():
  fused, packed = _build_fused_and_packed()
  fused_state = fused.state_dict()
  packed_state = packed.state_dict()
  _assert_state_equal(packed_state, fused_state)
  packed.load_state_dict(fused_state)
  fused.load_state_dict(packed.state_dict())
  assert [name for name, _ in packed.named_parameters()] == [
      "wqkv_packed.weight"
  ]

  fused_input = torch.randn(6, DIM, requires_grad=True)
  packed_input = fused_input.detach().clone().requires_grad_()
  fused_outputs = fused(fused_input)
  packed_outputs = packed(packed_input)
  for actual, expected in zip(packed_outputs, fused_outputs, strict=True):
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected)

  grads = tuple(torch.randn_like(output) for output in fused_outputs)
  torch.autograd.backward(fused_outputs, grads)
  torch.autograd.backward(packed_outputs, grads)
  torch.testing.assert_close(packed_input.grad, fused_input.grad)
  interleaved_grad = fused.wqkv.weight.grad.reshape(
      N_KV_HEADS, N_HEADS // N_KV_HEADS + 2, HEAD_DIM, -1
  )
  expected_grad = torch.cat((
      interleaved_grad[:, : N_HEADS // N_KV_HEADS].reshape(-1, DIM),
      interleaved_grad[:, N_HEADS // N_KV_HEADS].reshape(-1, DIM),
      interleaved_grad[:, N_HEADS // N_KV_HEADS + 1].reshape(-1, DIM),
  ))
  torch.testing.assert_close(packed.wqkv_packed.weight.grad, expected_grad)


def test_packed_qkv_backward_concatenates_one_gradient():
  _, packed = _build_fused_and_packed()
  x = torch.randn(6, DIM)

  def loss(weight):
    outputs = torch.func.functional_call(
        packed, {"wqkv_packed.weight": weight}, (x,)
    )
    return sum(output.sum() for output in outputs)

  graph = make_fx(torch.func.grad(loss))(packed.wqkv_packed.weight.detach())
  targets = [
      node.target for node in graph.graph.nodes if node.op == "call_function"
  ]
  assert targets.count(torch.ops.aten.split_with_sizes.default) == 1
  assert targets.count(torch.ops.aten.cat.default) == 1
  assert not any("slice_backward" in str(target) for target in targets)


def test_packed_qkv_supports_k_eq_v():
  init = {"weight": torch.nn.init.normal_}
  out_features = (N_HEADS + N_KV_HEADS) * HEAD_DIM
  config = FusedQKVLinearKeqV.Config(
      head_dim=HEAD_DIM,
      n_heads=N_HEADS,
      n_kv_heads=N_KV_HEADS,
      wqkv=Linear.Config(
          in_features=DIM,
          out_features=out_features,
          param_init=fused_qk_param_init(
              init, n_heads=N_HEADS, n_kv_heads=N_KV_HEADS, head_dim=HEAD_DIM
          ),
      ),
  )
  converter = TpuPackedQKVConverter.Config().build()
  converted = converter.convert(copy.deepcopy(config))
  assert isinstance(converted, TpuPackedQKVLinear.Config)
  assert converted.k_eq_v is True

  fused = config.build()
  packed = converted.build()
  for module in (fused, packed):
    torch.manual_seed(1234)
    module.init_states()

  fused_state = fused.state_dict()
  packed_state = packed.state_dict()
  assert set(packed_state) == {"wq.weight", "wk.weight"}
  _assert_state_equal(packed_state, fused_state)
  packed.load_state_dict(fused_state)
  fused.load_state_dict(packed.state_dict())

  fused_input = torch.randn(6, DIM, requires_grad=True)
  packed_input = fused_input.detach().clone().requires_grad_()
  fq, fk, fv = fused(fused_input)
  pq, pk, pv = packed(packed_input)
  assert fk is fv and pk is pv
  assert pq.is_contiguous() and pk.is_contiguous()
  torch.testing.assert_close(pq, fq)
  torch.testing.assert_close(pk, fk)

  gq, gk = torch.randn_like(fq), torch.randn_like(fk)
  torch.autograd.backward((fq, fk), (gq, gk))
  torch.autograd.backward((pq, pk), (gq, gk))
  torch.testing.assert_close(packed_input.grad, fused_input.grad)


def _pack_interleaved_rows(
    tensor: torch.Tensor, *, k_eq_v: bool = False
) -> torch.Tensor:
  """Permutes interleaved FusedQKVLinear rows into packed [Q; K(; V)] order."""
  heads_per_kv = N_HEADS // N_KV_HEADS
  r_dim = heads_per_kv + (1 if k_eq_v else 2)
  tail = tensor.shape[1:]
  interleaved = tensor.reshape(N_KV_HEADS, r_dim, HEAD_DIM, *tail)
  slices = [
      interleaved[:, :heads_per_kv].reshape(-1, *tail),
      interleaved[:, heads_per_kv].reshape(-1, *tail),
  ]
  if not k_eq_v:
    slices.append(interleaved[:, heads_per_kv + 1].reshape(-1, *tail))
  return torch.cat(tuple(slices), dim=0)


def _fused_qkv_config(*, k_eq_v: bool) -> FusedQKVLinear.Config:
  if not k_eq_v:
    return cast(FusedQKVLinear.Config, _attention_config().qkv_linear)
  init = {"weight": torch.nn.init.normal_}
  return FusedQKVLinearKeqV.Config(
      head_dim=HEAD_DIM,
      n_heads=N_HEADS,
      n_kv_heads=N_KV_HEADS,
      wqkv=Linear.Config(
          in_features=DIM,
          out_features=(N_HEADS + N_KV_HEADS) * HEAD_DIM,
          param_init=fused_qk_param_init(
              init, n_heads=N_HEADS, n_kv_heads=N_KV_HEADS, head_dim=HEAD_DIM
          ),
      ),
  )


@pytest.mark.parametrize("k_eq_v", [False, True])
@pytest.mark.parametrize("order", ["pack_then_lora", "lora_then_pack"])
def test_packed_qkv_honors_lora_in_both_converter_orders(
    k_eq_v: bool, order: str
):
  """Checks TpuPackedQKVLinear matches FusedQKVLinear with LoRA adapters."""
  base_cfg = _fused_qkv_config(k_eq_v=k_eq_v)
  lora = LoRAConverter.Config(
      rank=4, alpha=8.0, target_modules=["wqkv"]
  ).build()
  packer = TpuPackedQKVConverter.Config().build()

  fused_lora = lora.convert(copy.deepcopy(base_cfg)).build()
  if order == "pack_then_lora":
    packed_cfg = lora.convert(packer.convert(copy.deepcopy(base_cfg)))
  else:
    packed_cfg = packer.convert(lora.convert(copy.deepcopy(base_cfg)))
  assert isinstance(packed_cfg, TpuPackedQKVLinear.Config)
  assert packed_cfg.k_eq_v is k_eq_v
  packed_lora = packed_cfg.build()

  for module in (fused_lora, packed_lora):
    torch.manual_seed(1234)
    module.init_states()

  assert not packed_lora.wqkv_packed.weight.requires_grad
  assert packed_lora.wqkv_packed.lora_a.weight.requires_grad
  assert packed_lora.wqkv_packed.lora_b.weight.requires_grad

  x_base = torch.randn(6, DIM)
  with torch.no_grad():
    zero_lora_outputs = packed_lora(x_base)
    torch.manual_seed(5678)
    torch.nn.init.normal_(fused_lora.wqkv.lora_b.weight, std=0.25)
    packed_lora.wqkv_packed.lora_a.weight.copy_(
        fused_lora.wqkv.lora_a.weight
    )
    packed_lora.wqkv_packed.lora_b.weight.copy_(
        _pack_interleaved_rows(fused_lora.wqkv.lora_b.weight, k_eq_v=k_eq_v)
    )

  fused_input = x_base.clone().requires_grad_()
  packed_input = x_base.clone().requires_grad_()
  fused_outputs = fused_lora(fused_input)
  packed_outputs = packed_lora(packed_input)
  if k_eq_v:
    assert packed_outputs[1] is packed_outputs[2]
  for actual, expected, base_out in zip(
      packed_outputs, fused_outputs, zero_lora_outputs, strict=True
  ):
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(actual, base_out)

  grads = tuple(torch.randn_like(output) for output in fused_outputs)
  if k_eq_v:
    torch.autograd.backward(fused_outputs[:2], grads[:2])
    torch.autograd.backward(packed_outputs[:2], grads[:2])
  else:
    torch.autograd.backward(fused_outputs, grads)
    torch.autograd.backward(packed_outputs, grads)

  assert packed_lora.wqkv_packed.weight.grad is None
  assert packed_lora.wqkv_packed.lora_a.weight.grad is not None
  assert packed_lora.wqkv_packed.lora_b.weight.grad is not None
  torch.testing.assert_close(packed_input.grad, fused_input.grad)
  torch.testing.assert_close(
      packed_lora.wqkv_packed.lora_a.weight.grad,
      fused_lora.wqkv.lora_a.weight.grad,
  )
  torch.testing.assert_close(
      packed_lora.wqkv_packed.lora_b.weight.grad,
      _pack_interleaved_rows(fused_lora.wqkv.lora_b.weight.grad, k_eq_v=k_eq_v),
  )

  saved = packed_lora.state_dict()
  assert "wqkv_packed.lora_a.weight" in saved
  assert "wqkv_packed.lora_b.weight" in saved
  reloaded = packed_cfg.build()
  reloaded.load_state_dict(saved)
  _assert_state_equal(reloaded.state_dict(), saved)


@pytest.mark.parametrize("k_eq_v", [False, True])
@pytest.mark.parametrize("order", ["pack_then_lora", "lora_then_pack"])
def test_packed_qkv_non_target_lora_stays_frozen_in_both_orders(
    k_eq_v: bool, order: str
):
  """Checks non-target wqkv stays frozen and keeps the fast Linear path."""
  base_cfg = _fused_qkv_config(k_eq_v=k_eq_v)
  lora = LoRAConverter.Config(rank=4, alpha=8.0, target_modules=["wo"]).build()
  packer = TpuPackedQKVConverter.Config().build()

  if order == "pack_then_lora":
    packed_cfg = lora.convert(packer.convert(copy.deepcopy(base_cfg)))
  else:
    packed_cfg = packer.convert(lora.convert(copy.deepcopy(base_cfg)))
  assert isinstance(packed_cfg, TpuPackedQKVLinear.Config)
  packed = packed_cfg.build()
  assert not packed.wqkv_packed.weight.requires_grad
  assert type(packed.wqkv_packed).forward is Linear.forward


def test_packed_qkv_honors_custom_linear_forward_override():
  """Checks TpuPackedQKVLinear delegates to any custom Linear.forward."""

  class ScaledLinear(Linear):

    @dataclasses.dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
      scale: float = 2.0

    def __init__(self, config: Config):
      super().__init__(config)
      self.scale = config.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      return super().forward(x) * self.scale

  base_cfg = _fused_qkv_config(k_eq_v=False)
  plain = TpuPackedQKVConverter.Config().build().convert(
      copy.deepcopy(base_cfg)
  ).build()
  scaled_cfg = replace(
      base_cfg,
      wqkv=ScaledLinear.Config(
          in_features=base_cfg.wqkv.in_features,
          out_features=base_cfg.wqkv.out_features,
          bias=base_cfg.wqkv.bias,
          param_init=base_cfg.wqkv.param_init,
          scale=2.5,
      ),
  )
  scaled = TpuPackedQKVConverter.Config().build().convert(scaled_cfg).build()
  for module in (plain, scaled):
    torch.manual_seed(1234)
    module.init_states()

  x = torch.randn(6, DIM)
  for actual, expected in zip(scaled(x), plain(x), strict=True):
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected * 2.5)
