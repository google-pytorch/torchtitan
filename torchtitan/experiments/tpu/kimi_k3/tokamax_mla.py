"""Kimi K3's gated MLA on TPU with Tokamax's Splash attention kernels.

The ``tokamax_mla_attention`` override swaps every ``KimiMLAAttention`` for
``TpuKimiMLAAttention``: upstream's projections, norms, output gate and
parameters, with causal attention per packed document in Splash. It copies
upstream's forward because upstream deletes ``positions`` and passes a
FlexAttention ``BlockMask``; here that slot carries static ``[T]`` document ids.

TODO: drop this fork once upstream passes documents to the inner attention as a
static segment-id mask derived from positions.
"""

from dataclasses import dataclass

import torch
from torchtitan.config.override import derive, override

# Before `torchtitan.models.kimi_k3`, which imports the CUDA-only `attn_gym`.
from torchtitan.experiments.tpu import attn_gym_stub  # pylint: disable=unused-import
from torchtitan.experiments.tpu.components import unflatten_shim
from torchtitan.experiments.tpu.kernels import tokamax_splash_attention
from torchtitan.models.common.attention import segment_ids_from_positions
from torchtitan.models.kimi_k3.model import KimiMLAAttention
from torchtitan.protocols.module import Module

# Shape suffixes:
# T = packed tokens, B = rows, S = tokens per row, D = model dimension,
# H = heads, K = query/key head dimension, V = value head dimension.


class TokamaxSplashInnerAttention(Module):
  """Causal attention within packed documents on ``[T, H, *]`` tokens.

  Rows are ``[B, S]`` (``unflatten_shim``; one row without it); a document
  that crosses a row boundary is split there. Tiling comes from the recipe's
  Splash config (``TokamaxConfig``).
  """

  @dataclass(kw_only=True, slots=True)
  class Config(Module.Config):
    pass

  def __init__(self, config: Config):
    del config  # No fields.
    super().__init__()

  def forward(
      self,
      q_THK: torch.Tensor,
      k_THK: torch.Tensor,
      v_THV: torch.Tensor,
      *,
      attention_masks: torch.Tensor | None,
      scale: float,
  ) -> torch.Tensor:
    """``attention_masks``: optional ``[T]`` document ids, non-decreasing per row."""
    if q_THK.device.type != "tpu":
      raise ValueError(
          "TokamaxSplashInnerAttention runs on TPU only, got device"
          f" {q_THK.device.type}."
      )
    num_tokens = q_THK.shape[0]
    # TT-UNFLATTEN-SHIM: unflatten [T, ...] to [B, S, ...] for Splash.
    rows = [
        unflatten_shim.unflatten_tensor(x, expected_flat_ndim=3)
        for x in (q_THK, k_THK, v_THV)
    ]
    if rows[0].ndim == 3:
      # Without set_unflatten_seq_len, the [T] token stream is one row.
      rows = [x.unsqueeze(0) for x in rows]
    # `jax_op` reads its operands by shape alone, so they must be dense.
    q_BSHK, k_BSHK, v_BSHV = (x.contiguous() for x in rows)
    seq_len = q_BSHK.shape[1]
    config = tokamax_splash_attention.TokamaxConfig
    for block in (config.block_q, config.block_kv):
      if seq_len % min(block, seq_len) or seq_len % 128:
        raise ValueError(
            "TokamaxSplashInnerAttention needs rows of a multiple of"
            f" {block} tokens (or of 128 tokens up to {block}), got"
            f" {seq_len}."
        )
    segment_ids_BS = None
    if attention_masks is not None:
      if attention_masks.shape != (num_tokens,):
        raise ValueError(
            "TokamaxSplashInnerAttention takes one document id per token, got"
            f" shape {tuple(attention_masks.shape)} for {num_tokens} tokens."
        )
      segment_ids_BS = attention_masks.reshape(q_BSHK.shape[:2]).contiguous()
    # `scale` is upstream's (qk_nope + qk_rope) ** -0.5; Splash multiplies q by
    # it in q's dtype (bf16: 0.13% high), FlexAttention scales fp32 scores.
    out_BSHV, _ = tokamax_splash_attention.splash_op(
        q_BSHK,
        k_BSHK,
        v_BSHV,
        segment_ids_BS,
        None,  # cp_rank
        True,  # is_causal
        -1,  # no local window
        scale,
        *tokamax_splash_attention._kernel_config_args(),
    )
    # TT-UNFLATTEN-SHIM: fold [B, S, ...] back to [T, ...].
    return out_BSHV.reshape(num_tokens, *out_BSHV.shape[2:])


class TpuKimiMLAAttention(KimiMLAAttention):
  """``KimiMLAAttention`` whose inner attention gets ``[T]`` document ids from
  ``positions`` in place of the ``BlockMask``."""

  @dataclass(kw_only=True, slots=True)
  class Config(KimiMLAAttention.Config):
    pass

  def forward(
      self,
      x_TD: torch.Tensor,
      attention_masks=None,
      positions: torch.Tensor | None = None,
  ) -> torch.Tensor:
    del attention_masks  # Documents come from `positions`.
    document_ids_T = None
    if positions is not None:
      if positions.numel() != x_TD.shape[0]:
        raise ValueError(
            "TpuKimiMLAAttention needs one position per token, got positions"
            f" of shape {tuple(positions.shape)} for {x_TD.shape[0]} tokens."
        )
      document_ids_T = segment_ids_from_positions(positions.reshape(-1))
    return super().forward(x_TD, attention_masks=document_ids_T)


@override(
    target=KimiMLAAttention.Config,
    exact=True,
    description="Run Kimi K3's gated MLA layers with Tokamax Splash on TPU.",
)
def tokamax_mla_attention(
    cfg: KimiMLAAttention.Config,
) -> TpuKimiMLAAttention.Config:
  """``TpuKimiMLAAttention.Config`` for an upstream ``KimiMLAAttention.Config``."""
  return derive(
      cfg,
      TpuKimiMLAAttention.Config,
      inner_attention=TokamaxSplashInnerAttention.Config(),
  )
