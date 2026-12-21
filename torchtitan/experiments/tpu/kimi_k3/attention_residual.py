"""Kimi K3's block attention residual, written for XLA on TPU.

Upstream ``_apply_attention_residual`` (``torchtitan/models/kimi_k3/model.py``)
concatenates the block values into ``[T, N, D]``, copies them to fp32 and mixes
them with ``matmul(probs[T, 1, N], values[T, N, D])``. On TPU that matmul is a
batched dot with M = 1 and K = N (2..10), which runs at a fraction of HBM
bandwidth and, at the default fp32 matmul precision, rounds the probabilities
to bf16.

``attention_residual`` computes the same function as elementwise passes that
XLA fuses into reductions over the bf16 values: per value an RMS-normalized
fp32 score, a softmax over the N + 1 values, and the mix as an unrolled fp32
multiply-add. Nothing is concatenated or lowered to a dot, and the fp32
conversions fuse into the reductions; autograd's backward compiles the same
way (measured: same memory as a hand-written backward). It is opt-in (``use_tpu_attention_residual``) and not bitwise equal to upstream.

Shape suffixes: T = tokens, N = earlier block values, V = N + 1 values mixed,
D = model dim.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torchtitan.models.common import Linear
from torchtitan.models.common.nn_modules import RMSNorm

# Before `torchtitan.models.kimi_k3`, which imports the CUDA-only `attn_gym`.
from torchtitan.experiments.tpu import attn_gym_stub  # pylint: disable=unused-import
from torchtitan.config.override import derive
from torchtitan.models.kimi_k3.model import KimiK3TransformerBlock


def attention_residual(
    prefix_sum_TD: torch.Tensor,
    block_values_TD: tuple[torch.Tensor, ...],
    projection: Linear,
    norm: RMSNorm,
) -> torch.Tensor:
  """Upstream ``_apply_attention_residual`` with ``block_residual_TND``
  passed as its N ``[T, D]`` values.

  The norm weight is folded into the projection, so each score is
  ``<rms_norm(value), w>`` with ``w = norm.weight * projection.weight``: one
  reduction per value instead of a ``[D] -> 1`` matmul. Each value is
  converted to fp32 once and used by both its score and the mix, so autograd
  sums the two gradient paths in fp32 and rounds to bf16 once.
  """
  values_float_TD = [v.float() for v in (*block_values_TD, prefix_sum_TD)]
  score_weight_D = norm.weight.float() * projection.weight.squeeze(0).float()
  scores_TV = torch.stack(
      [
          (F.rms_norm(v, (v.shape[-1],), eps=norm.eps) * score_weight_D).sum(-1)
          for v in values_float_TD
      ],
      dim=-1,
  )
  probs_TV = torch.softmax(scores_TV, dim=-1)
  output_TD = probs_TV[:, 0:1] * values_float_TD[0]
  for i in range(1, len(values_float_TD)):
    output_TD = output_TD + probs_TV[:, i : i + 1] * values_float_TD[i]
  return output_TD.to(prefix_sum_TD.dtype)


class TpuKimiK3TransformerBlock(KimiK3TransformerBlock):
  """Upstream's block with ``attention_residual`` in place of
  ``_apply_attention_residual``.

  A subclass because upstream's forward calls that module-level function
  directly. TODO: drop it and ``use_tpu_attention_residual`` once upstream
  adopts this form or makes the residual pluggable.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(KimiK3TransformerBlock.Config):
    pass

  def forward(
      self,
      x_TD: torch.Tensor,
      block_residual_TND: torch.Tensor,
      attention_masks=None,
      positions: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    prefix_sum_TD = x_TD

    if block_residual_TND.shape[1] > 0:
      assert self.attention_res_proj is not None
      assert self.attention_res_norm is not None
      x_TD = attention_residual(
          prefix_sum_TD,
          block_residual_TND.unbind(1),
          self.attention_res_proj,
          self.attention_res_norm,
      )

    opens_block = self.layer_id % self.attn_res_block_size == 0
    if opens_block:
      block_residual_TND = torch.cat(
          (block_residual_TND, prefix_sum_TD.unsqueeze(1)), dim=1
      )

    h_TD = self.attention_norm(x_TD)
    layer_mask = (
        attention_masks[self.attn_mask_key]
        if attention_masks is not None
        else None
    )
    if self.attention is not None:
      h_TD = self.attention(h_TD, layer_mask, positions)
    else:
      assert self.delta_attention is not None
      h_TD = self.delta_attention(h_TD, layer_mask, positions)
    prefix_sum_TD = h_TD if opens_block else prefix_sum_TD + h_TD

    h_TD = attention_residual(
        prefix_sum_TD,
        block_residual_TND.unbind(1),
        self.ffn_res_proj,
        self.ffn_res_norm,
    )
    h_TD = self.ffn_norm(h_TD)
    if self.moe is not None:
      h_TD = self.moe(h_TD)
    else:
      assert self.feed_forward is not None
      h_TD = self.feed_forward(h_TD)
    return prefix_sum_TD + h_TD, block_residual_TND


def use_tpu_attention_residual(model_cfg):
  """``model_cfg`` with every layer built as ``TpuKimiK3TransformerBlock``.

  Called by recipes at config build time rather than as an override: the
  block config is the parent of the KDA / MLA / MoE configs that the layer
  overrides replace, and nested overrides are rejected.
  """
  return derive(
      model_cfg,
      type(model_cfg),
      layers=[
          derive(layer, TpuKimiK3TransformerBlock.Config)
          for layer in model_cfg.layers
      ],
  )
