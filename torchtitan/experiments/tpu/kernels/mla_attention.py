"""Torch op for the packed-q MLA Splash kernels (``mla_splash.py``).

``mla_attention(q, kv, k_pe, cos, sin, segment_ids, scale=...)`` takes the
tensors DeepSeek MLA produces before any split, rope, concat or transpose:

* ``q [B, S, H * (128 + Dr)]``: ``wq_b``'s output, q_pe not yet roped.
* ``kv [B, S, H * 256]``: ``wkv_b``'s output, per head ``[k_nope | v]``.
* ``k_pe [B, S, Dr]``: roped (shared by every head, so roping it is cheap).
* ``cos, sin [B, S, Dr]`` f32: per-token pair tables, see ``rope_pair_tables``.

and returns ``o [B, S, H * 128]``, which feeds ``wo`` directly. An optional
``mask_bits`` (``pack_mask_bits`` of a ``[B, S, S]`` keep-mask, such as
DeepSeek-V3.2's top-k keys) restricts attention further. The backward
returns dq in q's layout (through the rope), dkv in kv's layout and dk_pe for
the roped k_pe. Tiles, and fused vs split backward, follow the shape
(``mla_splash.forward_tiles`` / ``backward_tiles``).
"""

import jax
import spmd_types as spmd
import torch
from torch_tpu._internal import pallas

from torchtitan.experiments.tpu.components.remat_regions import (
    ATTENTION_INNER_ATTENTION,
    annotate_region,
)
from torchtitan.experiments.tpu.kernels import mla_splash


def _jax_mla_fwd(q: jax.Array, kv: jax.Array, k_pe: jax.Array, cos: jax.Array,
                 sin: jax.Array, segment_ids: jax.Array,
                 mask_bits: jax.Array | None, scale: float,
                 block_q: int, block_kv: int,
                 heads_per_step: int) -> tuple[jax.Array, jax.Array]:
  return mla_splash.mla_splash_fwd(
      q, kv, k_pe, cos, sin, segment_ids, scale=scale, mask_bits=mask_bits,
      block_q=block_q, block_kv=block_kv, heads_per_step=heads_per_step)


def _jax_mla_bwd(q: jax.Array, kv: jax.Array, k_pe: jax.Array, cos: jax.Array,
                 sin: jax.Array, segment_ids: jax.Array,
                 mask_bits: jax.Array | None, o: jax.Array, lse: jax.Array,
                 do: jax.Array, scale: float, block_q: int, block_kv: int,
                 heads_per_step: int,
                 split: bool) -> tuple[jax.Array, jax.Array, jax.Array]:
  return mla_splash.mla_splash_bwd(
      q, kv, k_pe, cos, sin, segment_ids, o, lse, do, scale=scale,
      mask_bits=mask_bits, block_q=block_q, block_kv=block_kv,
      heads_per_step=heads_per_step, split=split)


def _jax_pack_mask_bits(mask: jax.Array) -> jax.Array:
  return mla_splash.pack_mask_bits(mask)


mla_attn_op: torch._library.custom_ops.CustomOpDef = pallas.jax_op(
    "pallas::mla_splash_attn_fwd", _jax_mla_fwd
)
mla_attn_op_backward: torch._library.custom_ops.CustomOpDef = pallas.jax_op(
    "pallas::mla_splash_attn_bwd", _jax_mla_bwd
)
pack_mask_bits_op: torch._library.custom_ops.CustomOpDef = pallas.jax_op(
    "pallas::mla_splash_pack_mask_bits", _jax_pack_mask_bits
)

def _setup_context(ctx, inputs, output, **kwargs):
  del kwargs
  q, kv, k_pe, cos, sin, segment_ids, mask_bits, scale = inputs[:8]
  o, lse = output
  ctx.save_for_backward(q, kv, k_pe, cos, sin, segment_ids, mask_bits, o, lse)
  ctx.scale = scale


def _backward(ctx, grad_o, grad_lse):
  del grad_lse
  q, kv, k_pe, cos, sin, segment_ids, mask_bits, o, lse = ctx.saved_tensors
  tiles = mla_splash.backward_tiles(
      q.shape[1], o.shape[-1] // 128, k_pe.shape[-1], q.dtype.itemsize)
  # Pallas ops have no spmd_types rule (as kernels/rms_norm_gated.py).
  with spmd.no_typecheck():
    dq, dkv, dk_pe = mla_attn_op_backward(
        q, kv, k_pe, cos, sin, segment_ids, mask_bits, o, lse,
        grad_o.contiguous(), ctx.scale, *tiles)
  return (dq, dkv, dk_pe) + (None,) * 8


mla_attn_op.register_autograd(_backward, setup_context=_setup_context)


def rope_pair_tables(
    cis: torch.Tensor, batch: int, seq: int
) -> tuple[torch.Tensor, torch.Tensor]:
  """``(cos, sin)`` pair tables ``[B, S, Dr]`` f32 from complex ``cis [B*S, Dr/2]``.

  ``cos = [c0, c0, c1, c1, ...]`` and ``sin = [-s0, s0, -s1, s1, ...]``, so the
  interleaved complex-pair rope is ``x * cos + pair_swap(x) * sin``.
  """
  c, s = cis.real.float(), cis.imag.float()
  cos = torch.stack([c, c], dim=-1).flatten(-2)
  sin = torch.stack([-s, s], dim=-1).flatten(-2)
  return cos.view(batch, seq, -1), sin.view(batch, seq, -1)


def pack_mask_bits(mask: torch.Tensor) -> torch.Tensor:
  """``mask_bits`` for ``mla_attention`` from a ``[B, S, S]`` bool keep-mask.

  Every query must keep at least one causal, same-document key; this is not
  checked, and a query that keeps none gets a meaningless output. Layout:
  ``mla_splash.pack_mask_bits``.
  """
  return pack_mask_bits_op(mask)


def mla_attention(
    q: torch.Tensor,
    kv: torch.Tensor,
    k_pe: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    segment_ids: torch.Tensor,
    *,
    scale: float,
    mask_bits: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
  """MLA attention on unsplit projections; see the module docstring.

  With ``return_lse``, returns ``(o, lse)``: lse is each head's log-sum-exp
  over the keys a query attends to, ``[B, H, 1, S]`` f32, with no gradient
  (DeepSeek-V3.2's indexer loss reads it).
  """
  tiles = mla_splash.forward_tiles(
      q.shape[1], kv.shape[-1] // 256, k_pe.shape[-1])
  inputs = (t.contiguous() for t in (q, kv, k_pe, cos, sin, segment_ids))
  # The region lets a scan body's memory policy keep the output and LSE.
  with annotate_region(ATTENTION_INNER_ATTENTION):
    o, lse = mla_attn_op(*inputs, mask_bits, scale, *tiles)
  return (o, lse.detach()) if return_lse else o


__all__ = ["mla_attention", "pack_mask_bits", "rope_pair_tables"]
