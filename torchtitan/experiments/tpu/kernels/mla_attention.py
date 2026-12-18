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

``mla_attention(..., save_output_fp8=True)`` keeps o for backward in e4m3
(one FP32 scale per token and head) instead of BF16, so a memory policy that
saves the Splash forward (save region ``attention.inner_attention``) stores
half the bytes. ``wo`` and the Splash backward both read the dequantized o, so
backward needs neither the BF16 o nor a Splash forward replay.
"""

import math

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import spmd_types as spmd
import torch
from torch_tpu._internal import pallas

from torchtitan.experiments.tpu.components.remat_regions import (
    ATTENTION_INNER_ATTENTION,
    annotate_region,
)
from torchtitan.experiments.tpu.kernels import fp8_linear
from torchtitan.experiments.tpu.kernels import fp8_scale
from torchtitan.experiments.tpu.kernels import mla_splash

# e4m3 with one scale per token and head (over v's 128 dims), as the e4m3
# operands of MaxText's ``fp8_full`` recipe.
SAVED_OUTPUT_DTYPE = jnp.float8_e4m3fn
_V_HEAD_DIM = 128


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


def quantize_output(o: jax.Array) -> tuple[jax.Array, jax.Array]:
  """``o [B, S, H * 128]`` -> e4m3 bits as int8, scales ``[B, S, H, 1]`` f32."""
  b, s, v = o.shape
  o_heads = o.reshape(b, s, v // _V_HEAD_DIM, _V_HEAD_DIM).astype(jnp.float32)
  amax = jnp.max(jnp.abs(o_heads), axis=-1, keepdims=True)
  scale = fp8_scale.scale_from_amax(amax, SAVED_OUTPUT_DTYPE)
  o_q = (o_heads / scale).astype(SAVED_OUTPUT_DTYPE)
  # int8 carries the e4m3 bits across the torch boundary.
  return lax.bitcast_convert_type(o_q, jnp.int8).reshape(o.shape), scale


def dequantize_output(o_q: jax.Array, scale: jax.Array,
                      dtype: jnp.dtype) -> jax.Array:
  """Inverse of ``quantize_output``, back to ``[B, S, H * 128]`` in ``dtype``."""
  b, s, v = o_q.shape
  o_heads = lax.bitcast_convert_type(o_q, SAVED_OUTPUT_DTYPE).reshape(
      b, s, v // _V_HEAD_DIM, _V_HEAD_DIM)
  # In ``dtype``, not FP32: e4m3 converts to BF16 exactly, the scale's BF16
  # rounding (2^-9) is far below e4m3's (2^-4), and an FP32 dequantize made XLA
  # keep an FP32 copy of o per layer (+0.7 GiB peak on a v6e EP 4 proxy).
  return (o_heads.astype(dtype) * scale.astype(dtype)).reshape(b, s, v)


def _requant_kernel(o_q_ref, scale_ref, expand_ref, x_q_ref, x_scale_ref,
                    o_ref):
  # One token block: o = bf16(e4m3 o_q * bf16 scale[t, h]) (what
  # ``dequantize_output`` writes), kept in VMEM, then quantized per token row
  # as ``fp8_linear.row_quantize`` does. o never goes to HBM.
  # Per chunk of G heads, the scales are widened to the chunk's lanes on the
  # MXU: [tm, G] @ 0/1 [G, G * 128]. Each output is one BF16 scale times 1
  # plus zeros in FP32, so exact. (A per-head loop of lane broadcasts took
  # 4.71 ms vs 1.80 ms for the XLA dequant + row quant it replaces at
  # [8192, 16384] on v6e; this takes 1.32 ms.)
  g = expand_ref.shape[0]
  width = g * _V_HEAD_DIM
  s = scale_ref[...].astype(jnp.bfloat16)
  amax = jnp.zeros((o_ref.shape[0], 1), jnp.float32)
  for c in range(o_ref.shape[1] // width):  # static
    cols = slice(c * width, (c + 1) * width)
    s_c = jnp.dot(s[:, c * g:(c + 1) * g], expand_ref[...],
                  preferred_element_type=jnp.float32)
    x = lax.bitcast_convert_type(o_q_ref[:, cols], SAVED_OUTPUT_DTYPE)
    o_c = (x.astype(jnp.float32) * s_c).astype(jnp.bfloat16)
    o_ref[:, cols] = o_c
    amax = jnp.maximum(
        amax, jnp.max(jnp.abs(o_c.astype(jnp.float32)), axis=1, keepdims=True))
  x_scale = fp8_scale.scale_from_amax(amax, x_q_ref.dtype)
  for c in range(o_ref.shape[1] // width):
    cols = slice(c * width, (c + 1) * width)
    x_q_ref[:, cols] = (o_ref[:, cols].astype(jnp.float32) / x_scale).astype(
        x_q_ref.dtype)
  x_scale_ref[...] = x_scale


# Heads per MXU scale-widening chunk (2048 lanes at 128 per head).
_REQUANT_HEADS_PER_CHUNK = 16
# Rows per block: scratch o is [tile, H * 128] BF16 (4 MiB at 128 heads).
_REQUANT_MAX_TILE = 128


def requantize_output(o_q: jax.Array, scale: jax.Array,
                      interpret: bool = False) -> tuple[jax.Array, jax.Array]:
  """``row_quantize(dequantize_output(o_q, scale, bf16))`` in one Pallas pass.

  ``o_q [B, S, H * 128]`` (int8 e4m3 bits) and ``scale [B, S, H, 1]`` -> e4m3
  bits as int8 ``[B * S, H * 128]`` and the FP32 row scale ``[B * S, 1]``: what
  an FP8 ``wo`` would compute from the BF16 o, without o in HBM (6 -> 2 bytes
  per element moved). Same ops in the same order, so the same bits.
  """
  b, s, v = o_q.shape
  heads = v // _V_HEAD_DIM
  rows = b * s
  tile_m = min(fp8_linear._row_tile_m(rows, v), _REQUANT_MAX_TILE)  # pylint: disable=protected-access
  g = math.gcd(heads, _REQUANT_HEADS_PER_CHUNK)
  expand = jnp.repeat(jnp.eye(g, dtype=jnp.bfloat16), _V_HEAD_DIM, axis=1)
  x_q, x_scale = pl.pallas_call(
      _requant_kernel,
      grid=(pl.cdiv(rows, tile_m),),
      in_specs=[
          pl.BlockSpec((tile_m, v), lambda i: (i, 0)),
          pl.BlockSpec((tile_m, heads), lambda i: (i, 0)),
          pl.BlockSpec((g, g * _V_HEAD_DIM), lambda i: (0, 0)),
      ],
      out_specs=[
          pl.BlockSpec((tile_m, v), lambda i: (i, 0)),
          pl.BlockSpec((tile_m, 1), lambda i: (i, 0)),
      ],
      out_shape=[
          jax.ShapeDtypeStruct((rows, v), fp8_linear.FWD_DTYPE),
          jax.ShapeDtypeStruct((rows, 1), jnp.float32),
      ],
      scratch_shapes=[pltpu.VMEM((tile_m, v), jnp.bfloat16)],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
      interpret=interpret,
      name="mla_output_requant",
  )(o_q.reshape(rows, v), scale.reshape(rows, heads).astype(jnp.float32),
    expand)
  return lax.bitcast_convert_type(x_q, jnp.int8), x_scale


def _jax_mla_fwd_fp8_output(
    q: jax.Array, kv: jax.Array, k_pe: jax.Array, cos: jax.Array,
    sin: jax.Array, segment_ids: jax.Array, scale: float, block_q: int,
    block_kv: int, heads_per_step: int, fused_output_quant: bool
) -> tuple[jax.Array, jax.Array, jax.Array]:
  if fused_output_quant:
    # The kernel epilogue quantizes o: no BF16 o in HBM, no XLA quantize pass.
    o_q, o_scale, lse = mla_splash.mla_splash_fwd(
        q, kv, k_pe, cos, sin, segment_ids, scale=scale, block_q=block_q,
        block_kv=block_kv, heads_per_step=heads_per_step,
        quantize_output=True)
    o_q = lax.bitcast_convert_type(o_q, jnp.int8)
    # [B, H, 1, S] -> [B, S, H, 1], quantize_output's scale layout.
    return o_q, jnp.transpose(o_scale, (0, 3, 1, 2)), lse
  o, lse = _jax_mla_fwd(q, kv, k_pe, cos, sin, segment_ids, None, scale,
                        block_q, block_kv, heads_per_step)
  o_q, o_scale = quantize_output(o)
  return o_q, o_scale, lse


def _jax_mla_output(q: jax.Array, kv: jax.Array, k_pe: jax.Array,
                    cos: jax.Array, sin: jax.Array, segment_ids: jax.Array,
                    o_q: jax.Array, o_scale: jax.Array, lse: jax.Array,
                    scale: float) -> jax.Array:
  # Takes every Splash backward input, so its autograd can save them.
  del kv, k_pe, cos, sin, segment_ids, lse, scale
  return dequantize_output(o_q, o_scale, q.dtype)


def _jax_mla_output_requant(o_q: jax.Array,
                            o_scale: jax.Array) -> tuple[jax.Array, jax.Array]:
  return requantize_output(o_q, o_scale)


def _jax_mla_bwd_fp8_output(
    q: jax.Array, kv: jax.Array, k_pe: jax.Array, cos: jax.Array,
    sin: jax.Array, segment_ids: jax.Array, o_q: jax.Array,
    o_scale: jax.Array, lse: jax.Array, do: jax.Array, scale: float,
    block_q: int, block_kv: int, heads_per_step: int,
    split: bool) -> tuple[jax.Array, jax.Array, jax.Array]:
  o = dequantize_output(o_q, o_scale, q.dtype)
  return _jax_mla_bwd(q, kv, k_pe, cos, sin, segment_ids, None, o, lse, do,
                      scale, block_q, block_kv, heads_per_step, split)


# The Splash forward with o in e4m3. No autograd (called on detached inputs):
# ``mla_output_op`` owns the backward, so backward reads only this op's
# outputs (e4m3 o, scales, LSE), never a BF16 o.
mla_attn_fp8_output_op: torch._library.custom_ops.CustomOpDef = pallas.jax_op(
    "pallas::mla_splash_attn_fwd_fp8_output", _jax_mla_fwd_fp8_output
)
# Dequantizes o. Cheap, so a full-recompute policy reruns it in backward from
# the saved e4m3 o rather than storing its BF16 output for ``wo``.
mla_output_op: torch._library.custom_ops.CustomOpDef = pallas.jax_op(
    "pallas::mla_splash_attn_output", _jax_mla_output
)
# ``wo``'s FP8 input straight from the saved e4m3 o (``requantize_output``).
# No autograd: dx reaches ``wo``'s BF16 input, ``mla_output_op``'s output.
mla_output_requant_op: torch._library.custom_ops.CustomOpDef = pallas.jax_op(
    "pallas::mla_splash_attn_output_requant", _jax_mla_output_requant
)
mla_attn_op_backward_fp8_output: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op("pallas::mla_splash_attn_bwd_fp8_output",
                  _jax_mla_bwd_fp8_output)
)


def _output_setup_context(ctx, inputs, output, **kwargs):
  del output, kwargs
  ctx.save_for_backward(*inputs[:9])
  ctx.scale = inputs[9]


def _output_backward(ctx, grad_o):
  q, kv, k_pe, cos, sin, segment_ids, o_q, o_scale, lse = ctx.saved_tensors
  tiles = mla_splash.backward_tiles(
      q.shape[1], o_q.shape[-1] // _V_HEAD_DIM, k_pe.shape[-1],
      q.dtype.itemsize)
  with spmd.no_typecheck():
    dq, dkv, dk_pe = mla_attn_op_backward_fp8_output(
        q, kv, k_pe, cos, sin, segment_ids, o_q, o_scale, lse,
        grad_o.contiguous(), ctx.scale, *tiles)
  return (dq, dkv, dk_pe) + (None,) * 7


mla_output_op.register_autograd(
    _output_backward, setup_context=_output_setup_context)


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
    save_output_fp8: bool = False,
    fused_output_quant: bool = False,
    requantize_output: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """MLA attention on unsplit projections; see the module docstring.

  ``fused_output_quant`` (with ``save_output_fp8``): the Splash forward's
  epilogue writes the e4m3 o and its scales, so no BF16 o reaches HBM.

  ``requantize_output`` (needs ``save_output_fp8``): returns ``(o, o_rq, s)``,
  o's per-token e4m3 requantization for an FP8 ``wo`` (``requantize_output``
  above). Only o's gradient is then used, so XLA drops its dequantize.
  """
  if mask_bits is not None and save_output_fp8:
    raise ValueError("mask_bits needs save_output_fp8=False")
  if requantize_output and not save_output_fp8:
    raise ValueError("requantize_output needs save_output_fp8")
  tiles = mla_splash.forward_tiles(
      q.shape[1], kv.shape[-1] // 256, k_pe.shape[-1])
  q, kv, k_pe, cos, sin, segment_ids = (
      t.contiguous() for t in (q, kv, k_pe, cos, sin, segment_ids))
  if not save_output_fp8:
    # The region lets a scan body's memory policy keep the output and LSE.
    with annotate_region(ATTENTION_INNER_ATTENTION):
      o, _ = mla_attn_op(q, kv, k_pe, cos, sin, segment_ids, mask_bits, scale,
                         *tiles)
    return o
  # Detached outside the region, so the region saves only the op's outputs
  # (e4m3 o, scales, LSE).
  q_const, kv_const, k_pe_const = q.detach(), kv.detach(), k_pe.detach()
  with annotate_region(ATTENTION_INNER_ATTENTION):
    o_q, o_scale, lse = mla_attn_fp8_output_op(
        q_const, kv_const, k_pe_const, cos, sin, segment_ids, scale, *tiles,
        fused_output_quant)
  # Outside the region: backward reruns this dequantize instead of saving it.
  o = mla_output_op(
      q, kv, k_pe, cos, sin, segment_ids, o_q, o_scale, lse, scale)
  if not requantize_output:
    return o
  return (o, *mla_output_requant_op(o_q, o_scale))


__all__ = [
    "dequantize_output", "mla_attention", "pack_mask_bits", "quantize_output",
    "requantize_output", "rope_pair_tables",
]
