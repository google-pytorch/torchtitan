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
import torch.nn.functional as F

from torchtitan.config import derive
from torchtitan.config.transform import ModelConfigConverter
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_dense_sp_enabled, spmd_mesh_group
from torchtitan.experiments.tpu.components.remat_regions import (
    ATTENTION_QKV_A,
    ATTENTION_WO,
    annotate_region,
)
from torchtitan.experiments.tpu.components.unflatten_shim import (
    get_unflatten_seq_len,
)
from torchtitan.experiments.tpu.distributed.cp_attention import (
    register_tpu_cp_validator,
)
from torchtitan.models.common.attention import AttentionMasksType
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    Linear,
    RowParallelLinear,
)
from torchtitan.models.common.rope import ComplexRoPE
from torchtitan.models.deepseek_v3.model import Attention


def _is_plain_single_linear(proj: torch.nn.Module) -> bool:
  """Whether ``proj`` is a single-projection Linear (including SimpleFSDP dynamic subclasses)."""
  if not isinstance(proj, torch.nn.Linear):
    return False
  if getattr(proj, "num_linears", 1) != 1:
    return False
  forward = type(proj).forward
  if forward is torch.nn.Linear.forward:
    return True
  return (
      forward in (Linear.forward, ColumnParallelLinear.forward, RowParallelLinear.forward)
      and type(proj)._linear is Linear._linear
  )


def apply_qkv_a_with_remat_region(
    proj: torch.nn.Module, x_TD: torch.Tensor
) -> torch.Tensor:
  """Runs ``wq_a(x)`` / ``wkv_a(x)`` tagging only the GEMM as ``ATTENTION_QKV_A``."""
  if _is_plain_single_linear(proj):
    tp_group = (
        spmd_mesh_group(MeshAxisName.TP)
        if isinstance(proj, ColumnParallelLinear)
        else None
    )
    if tp_group is not None:
      x_TD = spmd.redistribute(
          x_TD,
          tp_group,
          src=spmd.S(0) if spmd_dense_sp_enabled() else spmd.I,
          dst=spmd.R,
          backward_options={"op_dtype": x_TD.dtype},
      )
    weight, bias = proj.weight, proj.bias
    with annotate_region(ATTENTION_QKV_A):
      return F.linear(x_TD, weight, bias)
  return proj(x_TD)


def apply_wo_with_remat_region(
    wo: torch.nn.Module, o_TV: torch.Tensor
) -> torch.Tensor:
  """Runs ``wo(o_TV)`` tagging only the projection compute as ``ATTENTION_WO``.

  Reads ``wo.weight`` / ``wo.bias`` outside ``annotate_region`` (as
  ``GATED_DELTA_IN_PROJ`` does) so an FSDP all-gather on parameter access is
  never tagged ``MUST_SAVE``. Uses ``type(wo).forward`` rather than ``type(wo)``
  so SimpleFSDP's dynamic parameter-subclass wrapper is handled transparently.
  """
  if _is_plain_single_linear(wo):
    tp_group = (
        spmd_mesh_group(MeshAxisName.TP)
        if isinstance(wo, RowParallelLinear)
        else None
    )
    if tp_group is None:
      weight, bias = wo.weight, wo.bias
      with annotate_region(ATTENTION_WO):
        return F.linear(o_TV, weight, bias)
    if wo.bias is None:
      weight = wo.weight
      with annotate_region(ATTENTION_WO):
        output = F.linear(o_TV, weight, None)
        return spmd.redistribute(
            output,
            tp_group,
            src=spmd.P,
            dst=spmd.S(0) if spmd_dense_sp_enabled() else spmd.I,
            backward_options={"op_dtype": output.dtype},
        )
  return wo(o_TV)


def mla_kernel_inputs(
    attention: Attention,
    x: torch.Tensor,
    q_latent: torch.Tensor,
    attention_masks: AttentionMasksType,
    positions: torch.Tensor | None,
    segment_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
  """``mla_attention``'s ``(q, kv, k_pe, cos, sin, segment_ids)``, each ``[B, S, ...]``.

  Args:
    attention: The MLA block whose projections run (``wq_b``, ``wkv_a``,
      ``kv_norm``, ``wkv_b``, ``rope``).
    x: Attention input ``[T, D]``.
    q_latent: ``q_norm(wq_a(x))``, the query latent.
    attention_masks: Must be None; the kernel masks by ``segment_ids``.
    positions, segment_ids: Per-token position and document ids ``[T]``.
  """
  from torchtitan.experiments.tpu.kernels.mla_attention import (  # pylint: disable=g-import-not-at-top
      rope_pair_tables,
  )

  if attention_masks is not None:
    raise ValueError("MLA Splash attention takes segment_ids, not attention_masks")
  if positions is None or segment_ids is None:
    raise ValueError("MLA Splash attention needs per-token positions and segment_ids")
  num_tokens = x.shape[0]
  seq = get_unflatten_seq_len() or segment_ids.shape[-1]
  if num_tokens % seq:
    raise ValueError(
        f"{num_tokens} tokens do not split into sequences of {seq}")
  batch = num_tokens // seq

  q_TQ = attention.wq_b(q_latent)                  # Q = H * (128 + Dr)
  kv_a_TL = apply_qkv_a_with_remat_region(attention.wkv_a, x)  # L = kv_lora_rank + Dr
  c_kv_TC, k_pe_TR = torch.split(
      kv_a_TL, [attention.kv_lora_rank, attention.qk_rope_head_dim], dim=-1)

  cis_T1R = attention.rope._reshape_cache(k_pe_TR.unsqueeze(1), positions)
  k_pe_TR = attention.rope.apply_rotary_emb(
      k_pe_TR.unsqueeze(1), None, cis_T1R).squeeze(1)

  kv_TK = attention.wkv_b(attention.kv_norm(c_kv_TC))  # K = H * 256
  # The reshapes have no spmd_types rule; callers run the kernel unchecked too.
  with spmd.no_typecheck():
    cos_BSR, sin_BSR = rope_pair_tables(cis_T1R.squeeze(1), batch, seq)
    return (
        q_TQ.view(batch, seq, -1),
        kv_TK.view(batch, seq, -1),
        k_pe_TR.view(batch, seq, -1),
        cos_BSR,
        sin_BSR,
        segment_ids.reshape(batch, seq).to(torch.int32),
    )


def check_mla_kernel_shapes(attention: Attention, name: str) -> None:
  """Raises unless ``attention`` has the head dims and rope the kernel takes."""
  if attention.qk_nope_head_dim != 128 or attention.v_head_dim != 128:
    raise ValueError(
        f"{name} needs qk_nope_head_dim == v_head_dim == 128, got "
        f"{attention.qk_nope_head_dim} / {attention.v_head_dim}")
  if not isinstance(attention.rope, ComplexRoPE):
    raise ValueError(
        f"{name} needs ComplexRoPE (the kernel reads the complex rope cache), "
        f"got {type(attention.rope).__name__}")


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

  def __init__(self, config: Config):
    super().__init__(config)
    self.save_output_fp8 = config.save_output_fp8
    self.fused_output_quant = config.fused_output_quant
    if self.fused_output_quant and not self.save_output_fp8:
      raise ValueError("fused_output_quant needs save_output_fp8=True")
    if self.q_lora_rank == 0:
      raise ValueError("TpuMLAAttention needs q_lora_rank > 0 (wq_a / wq_b)")
    check_mla_kernel_shapes(self, "TpuMLAAttention")

  def forward(
      self,
      x: torch.Tensor,
      attention_masks: AttentionMasksType,
      positions: torch.Tensor | None = None,
      segment_ids: torch.Tensor | None = None,
  ):
    from torchtitan.experiments.tpu.kernels.mla_attention import (  # pylint: disable=g-import-not-at-top
        mla_attention,
    )

    x = self._gather_tp_input(x)
    q_latent = self.q_norm(apply_qkv_a_with_remat_region(self.wq_a, x))
    inputs = mla_kernel_inputs(
        self, x, q_latent, attention_masks, positions, segment_ids)
    # The Pallas op has no spmd_types rule: run it unchecked, then give the
    # output its type for wo (as upstream Attention asserts its q view's type,
    # models/deepseek_v3/model.py).
    with spmd.no_typecheck():
      o_BSV = mla_attention(
          *inputs,
          scale=self.softmax_scale,
          save_output_fp8=self.save_output_fp8,
          fused_output_quant=self.fused_output_quant,
      )
      o_TV = o_BSV.view(x.shape[0], -1)
    if spmd.is_type_checking():
      spmd.assert_type(o_TV, spmd.V, spmd.PartitionSpec(("dp", "cp"), "tp"))
    return apply_wo_with_remat_region(self.wo, o_TV)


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


__all__ = [
    "TpuMLAAttention",
    "TpuMLAAttentionConverter",
    "check_mla_kernel_shapes",
    "mla_kernel_inputs",
]
