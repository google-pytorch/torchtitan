"""DeepSeek MLA attention on the packed-q MLA Splash kernel (TPU).

Same parameters, state dict and math as the upstream ``Attention``; only the
attention core changes. Upstream splits q into nope/pe, ropes q_pe, concats
q and k (broadcasting k_pe to every head), splits kv, and the Splash path then
transposes q, k and v to ``[B, H, S, D]`` (about 22 ms of copies per 236B layer
at 32K tokens per rank). Here ``wq_b``'s and ``wkv_b``'s outputs go to the
kernel as they are; q_pe is roped inside the kernel and only the tiny shared
k_pe is roped outside.

Legend: T tokens (B * S), B batch, S sequence, H heads, D model dim,
Dr rope head dim, Q = H * (128 + Dr) (q), L = kv_lora_rank + Dr (wkv_a out),
C kv_lora_rank, R = Dr, K = H * 256 (per head [k_nope | v]), V = H * 128 (o).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import spmd_types as spmd
import torch

from torchtitan.config import derive
from torchtitan.config.transform import ModelConfigConverter
from torchtitan.experiments.tpu.components.unflatten_shim import (
    get_unflatten_seq_len,
)
from torchtitan.experiments.tpu.distributed.cp_attention import (
    register_tpu_cp_validator,
)
from torchtitan.models.common.attention import AttentionMasksType
from torchtitan.models.common.rope import ComplexRoPE
from torchtitan.models.deepseek_v3.model import Attention


class TpuMLAAttention(Attention):
  """``Attention`` whose core is ``kernels.mla_attention.mla_attention``."""

  @dataclass(kw_only=True, slots=True)
  class Config(Attention.Config):
    save_output_fp8: bool = False
    """Keep o for backward in e4m3 (``kernels.mla_attention``); pair with the
    ``attention.inner_attention`` save region to skip the Splash forward replay
    at half the saved bytes. Rounds ``wo``'s input to e4m3."""
    fused_output_quant: bool = False
    """With ``save_output_fp8``: the kernel epilogue writes the e4m3 o and its
    scales, so the BF16 o is never written and XLA runs no quantize pass."""
    requant_output: bool = False
    """Feed the FP8 ``wo`` o's per-token e4m3 requantization, made in one
    Pallas pass from the saved e4m3 o (``requantize_output``), instead of the
    BF16 dequantized o that ``wo`` quantizes again. Same bits."""

  def __init__(self, config: Config):
    super().__init__(config)
    self.save_output_fp8 = config.save_output_fp8
    self.fused_output_quant = config.fused_output_quant
    if self.fused_output_quant and not self.save_output_fp8:
      raise ValueError("fused_output_quant needs save_output_fp8=True")
    self.requant_output = config.requant_output
    if self.requant_output:
      # pylint: disable-next=g-import-not-at-top
      from torchtitan.experiments.tpu.kernels.fp8_linear import TpuFp8Linear
      if not (self.save_output_fp8 and isinstance(self.wo, TpuFp8Linear)
              and self.wo.fp8_grad_input and self.wo.fp8_grad_weight):
        raise ValueError(
            "requant_output needs save_output_fp8 and wo as a TpuFp8Linear "
            "with fp8_grad_input and fp8_grad_weight")
    if self.q_lora_rank == 0:
      raise ValueError("TpuMLAAttention needs q_lora_rank > 0 (wq_a / wq_b)")
    if self.qk_nope_head_dim != 128 or self.v_head_dim != 128:
      raise ValueError(
          "TpuMLAAttention needs qk_nope_head_dim == v_head_dim == 128, got "
          f"{self.qk_nope_head_dim} / {self.v_head_dim}")
    if not isinstance(self.rope, ComplexRoPE):
      raise ValueError(
          "TpuMLAAttention needs ComplexRoPE (its forward reads the complex "
          f"rope cache), got {type(self.rope).__name__}")

  def forward(
      self,
      x: torch.Tensor,
      attention_masks: AttentionMasksType,
      positions: torch.Tensor | None = None,
      segment_ids: torch.Tensor | None = None,
  ):
    from torchtitan.experiments.tpu.kernels.mla_attention import (  # pylint: disable=g-import-not-at-top
        mla_attention,
        rope_pair_tables,
    )

    if attention_masks is not None:
      raise ValueError("TpuMLAAttention takes segment_ids, not attention_masks")
    if positions is None or segment_ids is None:
      raise ValueError("TpuMLAAttention needs per-token positions and segment_ids")
    num_tokens = x.shape[0]
    seq = get_unflatten_seq_len() or segment_ids.shape[-1]
    if num_tokens % seq:
      raise ValueError(
          f"{num_tokens} tokens do not split into sequences of {seq}")
    batch = num_tokens // seq

    q_TQ = self.wq_b(self.q_norm(self.wq_a(x)))       # Q = H * (128 + Dr)
    kv_a_TL = self.wkv_a(x)                          # L = kv_lora_rank + Dr
    c_kv_TC, k_pe_TR = torch.split(
        kv_a_TL, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)

    cis_T1R = self.rope._reshape_cache(k_pe_TR.unsqueeze(1), positions)
    k_pe_TR = self.rope.apply_rotary_emb(
        k_pe_TR.unsqueeze(1), None, cis_T1R).squeeze(1)

    kv_TK = self.wkv_b(self.kv_norm(c_kv_TC))        # K = H * 256
    # The reshapes and the Pallas op have no spmd_types rule: run them
    # unchecked, then give the output its type for wo (as upstream Attention
    # asserts its q view's type, models/deepseek_v3/model.py).
    with spmd.no_typecheck():
      cos_BSR, sin_BSR = rope_pair_tables(cis_T1R.squeeze(1), batch, seq)
      o_BSV = mla_attention(
          q_TQ.view(batch, seq, -1),
          kv_TK.view(batch, seq, -1),
          k_pe_TR.view(batch, seq, -1),
          cos_BSR,
          sin_BSR,
          segment_ids.reshape(batch, seq).to(torch.int32),
          scale=self.softmax_scale,
          save_output_fp8=self.save_output_fp8,
          fused_output_quant=self.fused_output_quant,
          requantize_output=self.requant_output,
      )
      x_quantized = None
      if self.requant_output:
        o_BSV, *x_quantized = o_BSV
      o_TV = o_BSV.view(num_tokens, -1)
    if spmd.is_type_checking():
      spmd.assert_type(o_TV, spmd.V, spmd.PartitionSpec(("dp", "cp"), "tp"))
    if x_quantized is None:
      return self.wo(o_TV)
    # The requant op's int8 rows and scales carry no spmd_types type.
    with spmd.no_typecheck():
      return self.wo(o_TV, x_quantized=tuple(x_quantized))


@register_tpu_cp_validator
def validate_mla_context_parallel(model: Any, parallelism: Any) -> None:
  """Rejects CP: the kernel needs q_len == kv_len and returns no lse."""
  if parallelism.context_parallel_degree > 1 and any(
      model.traverse(TpuMLAAttention.Config)):
    raise NotImplementedError(
        "TpuMLAAttention (the `_mla` recipes) does not support context "
        "parallelism: it would attend only each rank's local tokens. Set "
        "parallelism.context_parallel_degree=1, or use a recipe without `_mla`.")


class TpuMLAAttentionConverter(ModelConfigConverter):
  """Select ``TpuMLAAttention`` for every DeepSeek ``Attention`` block."""

  @dataclass(kw_only=True, slots=True)
  class Config(ModelConfigConverter.Config):
    save_output_fp8: bool = False
    """``TpuMLAAttention.Config.save_output_fp8`` for every block."""

  def __init__(self, config: Config):
    self.save_output_fp8 = config.save_output_fp8

  def convert(self, model_config):
    for _, config, parent, field_name in list(
        model_config.traverse(Attention.Config)
    ):
      if type(config) is not Attention.Config:
        continue
      replacement = derive(
          config, TpuMLAAttention.Config, save_output_fp8=self.save_output_fp8)
      if parent is None:
        model_config = replacement
      elif isinstance(parent, list):
        parent[field_name] = replacement
      else:
        setattr(parent, field_name, replacement)
    return model_config


__all__ = ["TpuMLAAttention", "TpuMLAAttentionConverter"]
