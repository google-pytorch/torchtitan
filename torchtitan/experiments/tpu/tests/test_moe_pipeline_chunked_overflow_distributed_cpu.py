# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``ep_overflow_mode="chunked"`` under the 2-microbatch MoE pipeline.

Multi-process CPU (gloo) tests: a block with the stock ``MoE.forward`` and a
real ``TpuRoutedExperts`` on ``ReferenceRoETokenDispatcher`` (the PyTorch
Ring-of-Experts, including its staged ``dispatch_roe_gather`` /
``_roe_unsort_only``) runs through ``_run_moe_pipelined_layers`` in every
pipeline mode (``TT_SCAN_MOE_PIPELINE`` 1, 2 and 3), with a capacity small
enough that rank 0's experts overflow by several windows. The pipelined
chunked run must match the unpipelined dropless run in forward and backward:
no route is dropped, and the overflow tail's weight gradients reach the same
expert weights as the chunk-0 grouped matmuls'.
"""

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
import torch.nn.functional as F

from torchtitan.experiments.tpu.components import token_dispatcher as td
from torchtitan.experiments.tpu.components.ep_overflow import (
    _dequantize_straight_through,
    overflow_route_count,
)
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuRoutedExperts,
)
from torchtitan.experiments.tpu.components.unflatten_shim import (
    set_unflatten_seq_len,
)
from torchtitan.experiments.tpu.distributed import (
    accelerator_device_type as device_type,
)
from torchtitan.experiments.tpu.distributed import distributed
from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
    _prepare_moe_pipeline,
    _run_moe_pipelined_layers,
)
from torchtitan.experiments.tpu.testing.roe_reference import (
    ReferenceRoETokenDispatcher,
)
from torchtitan.models.common.moe import GroupedExperts, MoE

_NUM_EXPERTS, _TOP_K, _DIM, _HIDDEN = 8, 2, 8, 12
_SEQ_LEN = 8
# Two sequences per microbatch; the pipeline splits the rank's tokens in two.
_TOKENS_PER_RANK = 4 * _SEQ_LEN


class _SwiGLUExperts(nn.Module):
  """Per-row SwiGLU experts over ``[e, D, F]`` / ``[e, F, D]`` weights."""

  def __init__(self, w1_EDF, w3_EDF, w2_EFD):
    super().__init__()
    self.w1_EDF = nn.Parameter(w1_EDF)
    self.w3_EDF = nn.Parameter(w3_EDF)
    self.w2_EFD = nn.Parameter(w2_EFD)

  def _weights(self, pre_unsharded_weights):
    del pre_unsharded_weights
    return self.w1_EDF, self.w3_EDF, self.w2_EFD

  def overflow_tail_weights(self, pre_unsharded_weights=None):
    return self._weights(pre_unsharded_weights)

  def forward(
      self,
      x_RD,
      num_tokens_per_expert_E,
      row_scale_R=None,
      *,
      pre_unsharded_weights=None,
  ):
    w1, w3, w2 = self._weights(pre_unsharded_weights)
    counts = num_tokens_per_expert_E.to(torch.long)
    valid_rows = int(counts.sum().item())
    expert_R = torch.repeat_interleave(
        torch.arange(len(counts), device=x_RD.device), counts
    )
    x_valid = x_RD[:valid_rows]
    gate = F.silu(torch.einsum("rd,rdf->rf", x_valid, w1[expert_R]))
    hidden = gate * torch.einsum("rd,rdf->rf", x_valid, w3[expert_R])
    if row_scale_R is not None:
      hidden = (hidden.float() * row_scale_R[:valid_rows].reshape(-1, 1)).to(
          hidden.dtype
      )
    out_valid = torch.einsum("rf,rfd->rd", hidden, w2[expert_R])
    # Touch every weight so all of them get (possibly zero) gradients.
    zero = (w1.sum() + w3.sum() + w2.sum()) * 0.0
    return F.pad(out_valid, (0, 0, 0, x_RD.shape[0] - valid_rows)) + zero


class _UnshardingSwiGLUExperts(_SwiGLUExperts):
  """``_SwiGLUExperts`` with ``unshard_weights``, like ``TpuGroupedExperts``.

  ``unshard_weights`` returns transposed views (a stand-in for a
  kernel-native layout) and counts its calls; ``forward`` and
  ``overflow_tail_weights`` read ``pre_unsharded_weights`` when given, so the
  chunk-0 rows and the overflow tail share one unshard.
  """

  def __init__(self, *args):
    super().__init__(*args)
    self.unshard_calls = 0

  def unshard_weights(self):
    self.unshard_calls += 1
    return (
        self.w1_EDF.transpose(-2, -1),
        self.w3_EDF.transpose(-2, -1),
        self.w2_EFD.transpose(-2, -1),
    )

  def _weights(self, pre_unsharded_weights):
    if pre_unsharded_weights is None:
      return self.w1_EDF, self.w3_EDF, self.w2_EFD
    w1_EFD, w3_EFD, w2_EDF = pre_unsharded_weights
    return (
        w1_EFD.transpose(-2, -1),
        w3_EFD.transpose(-2, -1),
        w2_EDF.transpose(-2, -1),
    )


class _PrequantSwiGLUExperts(_UnshardingSwiGLUExperts):
  """Experts reading FP8 pre-quantized weights, like FP8 ``TpuGroupedExperts``.

  The ``fp8_w13_*`` / ``fp8_w2_*`` buffers are empty placeholders that the
  scan body fills per layer through ``experts_params`` (as
  ``fp8_gather_quantized_weights`` does). When filled, ``forward`` runs on
  their dequantized values, and ``overflow_tail_prequantized_weights`` hands
  them to the overflow tail; gradients go straight to the BF16 weights.
  """

  def __init__(self, *args):
    super().__init__(*args)
    for key in ("fp8_w13", "fp8_w2"):
      self.register_buffer(
          f"{key}_q", torch.empty(0, dtype=torch.float8_e4m3fn), persistent=False
      )
      self.register_buffer(
          f"{key}_scale", torch.empty(0, dtype=torch.float32), persistent=False
      )

  def overflow_tail_prequantized_weights(self):
    if self.fp8_w13_q.numel() == 0:
      return None
    return self.fp8_w13_q, self.fp8_w13_scale, self.fp8_w2_q, self.fp8_w2_scale

  def overflow_tail_weights(self, pre_unsharded_weights=None):
    # The BF16 weights, as `TpuGroupedExperts` returns them: the tail matches
    # the dequantized forward only if it also gets the pre-quantized weights.
    return _UnshardingSwiGLUExperts._weights(self, pre_unsharded_weights)

  def _weights(self, pre_unsharded_weights):
    weights = super()._weights(pre_unsharded_weights)
    prequant = self.overflow_tail_prequantized_weights()
    if prequant is None:
      return weights
    return _dequantize_straight_through(weights, prequant)

  def prequantized(self) -> dict[str, torch.Tensor]:
    """Per-column e4m3 quantization of the weights, keyed like the buffers."""

    def quantize(w):
      scale = (w.detach().abs().amax(dim=(0, 1)) / 448.0).clamp_min(1e-12)
      return (w.detach() / scale).to(torch.float8_e4m3fn), scale.reshape(1, -1)

    w13_q, w13_scale = quantize(torch.cat([self.w1_EDF, self.w3_EDF], dim=-1))
    w2_q, w2_scale = quantize(self.w2_EFD)
    return {
        "fp8_w13_q": w13_q,
        "fp8_w13_scale": w13_scale,
        "fp8_w2_q": w2_q,
        "fp8_w2_scale": w2_scale,
    }


class _SkewedRouter(nn.Module):
  """Softmax top-k router whose logits favor rank 0's experts.

  The bias puts most routes on experts ``[0, local_e)``, so a capacity
  factor of 0.5 overflows rank 0 by several windows of ``cap`` slots.
  """

  def __init__(self, dim: int, num_experts: int, top_k: int, hot: int):
    super().__init__()
    self.num_experts = num_experts
    self.top_k = top_k
    self.gate = nn.Linear(dim, num_experts, bias=False)
    bias = torch.zeros(num_experts)
    bias[:hot] = 3.0
    self.register_buffer("skew_E", bias)

  def forward(self, x_TD, _expert_bias_E=None, *, padding_mask_T=None):
    del padding_mask_T
    probs = torch.softmax(self.gate(x_TD) + self.skew_E, dim=-1)
    scores, ids = torch.topk(probs, k=self.top_k, dim=-1)
    return scores, ids, None


class _StockMoE(MoE):
  """``MoE`` with the stock ``MoE.forward``, built without its Config."""

  def __init__(self, router, routed_experts):
    nn.Module.__init__(self)
    self.router = router
    self.routed_experts = routed_experts
    self.shared_experts = None
    self.expert_bias_E = None
    self.skip_padding_tokens = False
    self.load_balance_coeff = None


class _Block(nn.Module):

  def __init__(self, dim, moe):
    super().__init__()
    self.attn_proj = nn.Linear(dim, dim, bias=False)
    self.moe = moe

  def forward(self, x):
    x = x + self.attn_proj(x)
    return x + self.moe(x)


def _build_block(
    device,
    rank,
    world_size,
    *,
    capacity_factor,
    scale_before_w2,
    unsharding,
    layer_seed,
    fp8_prequant=False,
):
  local_e = _NUM_EXPERTS // world_size
  gen = torch.Generator().manual_seed(1000 + layer_seed)
  w1 = 0.2 * torch.randn(_NUM_EXPERTS, _DIM, _HIDDEN, generator=gen)
  w3 = 0.2 * torch.randn(_NUM_EXPERTS, _DIM, _HIDDEN, generator=gen)
  w2 = 0.2 * torch.randn(_NUM_EXPERTS, _HIDDEN, _DIM, generator=gen)
  gate_w = 0.5 * torch.randn(_NUM_EXPERTS, _DIM, generator=gen)
  attn_w = 0.1 * torch.randn(_DIM, _DIM, generator=gen)
  es, ee = rank * local_e, (rank + 1) * local_e

  routed = TpuRoutedExperts.Config(
      inner_experts=GroupedExperts.Config(
          dim=_DIM, hidden_dim=_HIDDEN, num_experts=local_e
      ),
      token_dispatcher=ReferenceRoETokenDispatcher.Config(
          num_experts=_NUM_EXPERTS,
          top_k=_TOP_K,
          ep_transport="ring_of_experts",
          ep_capacity_factor=capacity_factor,
          ep_overflow_mode="chunked",
      ),
      scale_before_down_proj=scale_before_w2,
  ).build()
  experts_cls = _UnshardingSwiGLUExperts if unsharding else _SwiGLUExperts
  if fp8_prequant:
    experts_cls = _PrequantSwiGLUExperts
  routed.inner_experts = experts_cls(
      w1[es:ee].clone(), w3[es:ee].clone(), w2[es:ee].clone()
  )
  ep_mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("ep",))
  routed.token_dispatcher.ep_mesh = ep_mesh
  routed.register_buffer(
      "_ep_local_rank",
      torch.tensor([rank], dtype=torch.long, device=device),
      persistent=False,
  )
  routed.token_dispatcher.bind_ep_rank_holder(routed)
  routed._ep_mesh = ep_mesh  # As TpuRoutedExperts.parallelize does.

  router = _SkewedRouter(_DIM, _NUM_EXPERTS, _TOP_K, hot=local_e)
  with torch.no_grad():
    router.gate.weight.copy_(gate_w)
  block = _Block(_DIM, _StockMoE(router, routed))
  with torch.no_grad():
    block.attn_proj.weight.copy_(attn_w)
  return block.to(device)


def _grads(blocks):
  return [
      {
          name: p.grad.detach().clone()
          for name, p in block.named_parameters()
          if p.grad is not None
      }
      for block in blocks
  ]


def _run_pipeline_chunked_overflow(
    device,
    rank,
    world_size,
    mode,
    period,
    scale_before_w2,
    unsharding,
    fp8_prequant=False,
):
  torch.manual_seed(7 + rank)
  x = torch.randn(_TOKENS_PER_RANK, _DIM, device=device)
  grad_out = torch.randn(_TOKENS_PER_RANK, _DIM, device=device)

  def build(capacity_factor):
    return [
        _build_block(
            device,
            rank,
            world_size,
            capacity_factor=capacity_factor,
            scale_before_w2=scale_before_w2,
            unsharding=unsharding,
            layer_seed=pos,
            fp8_prequant=fp8_prequant,
        )
        for pos in range(period)
    ]

  inner_prefix = "moe.routed_experts.inner_experts."

  def prequant_of(block):
    if not fp8_prequant:
      return {}
    inner = block.moe.routed_experts.inner_experts
    return {f"{inner_prefix}{k}": v for k, v in inner.prequantized().items()}

  # Reference: unpipelined and dropless. With FP8 pre-quantized weights the
  # reference experts hold them in their own buffers.
  ref_blocks = build(None)
  for block in ref_blocks:
    for name, value in prequant_of(block).items():
      setattr(
          block.moe.routed_experts.inner_experts,
          name[len(inner_prefix):],
          value,
      )
  x_ref = x.clone().requires_grad_()
  h = x_ref
  for block in ref_blocks:
    h = block(h)
  ref_out = h
  (ref_out * grad_out).sum().backward()
  ref_dx = x_ref.grad.clone()
  ref_grads = _grads(ref_blocks)

  # Pipelined with a capacity that overflows (cap = 0.5 * T_mb * top_k). The
  # FP8 pre-quantized weights reach the experts only through
  # `experts_params`, as the scan body passes them; the module's own buffers
  # stay empty, so a tail that missed them would run the BF16 weights.
  blocks = build(0.5)
  layer_params = [
      {**dict(block.named_parameters()), **prequant_of(block)}
      for block in blocks
  ]
  windows = []
  real_tail = td.overflow_tail

  def counting_tail(partial_G, routing, *args, **kwargs):
    windows.append(int(overflow_route_count(routing)))
    return real_tail(partial_G, routing, *args, **kwargs)

  x_test = x.clone().requires_grad_()
  with (
      set_unflatten_seq_len(_SEQ_LEN),
      mock.patch.dict(
          os.environ,
          {"TT_SCAN_MOE_PIPELINE": str(mode), "TT_SCAN_MOE_PIPELINE_BARRIERS": "0"},
      ),
      mock.patch.object(td, "overflow_tail", counting_tail),
  ):
    plan = _prepare_moe_pipeline(blocks, x_test, ())
    assert plan is not None, "chunked overflow must keep the pipeline on"
    out = _run_moe_pipelined_layers(
        x_test,
        (),
        blocks,
        lambda pos: layer_params[pos],
        plan,
        save_outputs=False,
    )
  (out * grad_out).sum().backward()
  if fp8_prequant:
    for block in blocks:
      inner = block.moe.routed_experts.inner_experts
      assert inner.fp8_w13_q.numel() == 0, "experts_params must be unbound"

  # Every dispatch ran the tail (it is a no-op without overflow), and rank 0
  # (the hot experts) overflowed.
  dispatches_per_layer = {1: 2, 2: 4, 3: 2}[mode]
  assert len(windows) == dispatches_per_layer * period, windows
  if rank == 0:
    assert sum(windows) > 0, windows
  for block in blocks:
    dispatcher = block.moe.routed_experts.token_dispatcher
    assert int(dispatcher.last_dropped_count) == 0
    if unsharding:
      inner = block.moe.routed_experts.inner_experts
      # One unshard per dispatch: chunk 0 and the tail share it.
      assert inner.unshard_calls == dispatches_per_layer, inner.unshard_calls

  tol = dict(rtol=1e-5, atol=1e-5)
  msg = (
      f"mode={mode} period={period} scale_before_w2={scale_before_w2}"
      f" fp8_prequant={fp8_prequant}"
  )
  torch.testing.assert_close(out, ref_out, **tol, msg=msg)
  torch.testing.assert_close(x_test.grad, ref_dx, **tol, msg=msg)
  for pos, (got, want) in enumerate(zip(_grads(blocks), ref_grads)):
    assert set(got) == set(want), (set(got) ^ set(want), msg)
    for name in want:
      torch.testing.assert_close(
          got[name], want[name], **tol, msg=f"{msg} pos={pos} {name}"
      )


class PipelineChunkedOverflowParityTest(parameterized.TestCase):

  @parameterized.parameters(
      # (mode, period, scale_before_w2, unsharding)
      (3, 1, True, False),
      (3, 2, True, True),
      (3, 1, False, True),
      (1, 1, True, True),
      (1, 2, False, False),
      (2, 1, True, True),
  )
  def test_pipelined_chunked_overflow_matches_unpipelined_dropless(
      self, mode, period, scale_before_w2, unsharding
  ):
    distributed.run_distributed(
        2,
        device_type.AcceleratorDeviceType.CPU,
        _run_pipeline_chunked_overflow,
        mode,
        period,
        scale_before_w2,
        unsharding,
    )

  @parameterized.parameters((3, 1), (3, 2), (1, 1))
  def test_fp8_prequantized_weights_reach_the_overflow_tail(self, mode, period):
    distributed.run_distributed(
        2,
        device_type.AcceleratorDeviceType.CPU,
        _run_pipeline_chunked_overflow,
        mode,
        period,
        True,  # scale_before_w2
        True,  # unsharding
        True,  # fp8_prequant
    )


class PipelineGatingTest(absltest.TestCase):

  def test_chunked_overflow_needs_routed_experts_that_attach_tail_weights(
      self,
  ):
    """A capped chunked layer pipelines only with the new staged method."""
    from torchtitan.experiments.tpu.graph_trainer.layer_stack import (  # pylint: disable=g-import-not-at-top
        _find_pipeline_routed_experts,
    )

    dispatcher = mock.MagicMock()
    dispatcher.ep_overflow_mode = "chunked"
    dispatcher.ep_capacity_factor = 0.5

    class _Routed(nn.Module):

      def __init__(self):
        super().__init__()
        self.token_dispatcher = dispatcher

      def ep_dispatch_stage(self, *args):
        raise NotImplementedError

    block = _Block(_DIM, _StockMoE(nn.Identity(), _Routed()))
    block.moe.router.aux_loss = None
    x = torch.zeros(_TOKENS_PER_RANK, _DIM)
    self.assertIsNone(_find_pipeline_routed_experts(block, x, pure_sc_tc=False))
    _Routed.ep_experts_stage_with_metadata = lambda self, *a, **k: None
    self.assertIsNotNone(
        _find_pipeline_routed_experts(block, x, pure_sc_tc=False)
    )


if __name__ == "__main__":
  absltest.main()
