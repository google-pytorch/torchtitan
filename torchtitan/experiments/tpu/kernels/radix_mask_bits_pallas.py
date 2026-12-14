"""2D Base-128 Radix MXU Pallas kernel reconstructing packed 1-bit ``mask_bits``.

Directly converts ``topk_indices [B, Q, K]`` int32 into the bit-packed
``mask_bits [B, Q, 128 * ceil(kv_len / 4096)]`` int32 layout expected by
``mla_splash.mla_splash_fwd`` / ``mla_splash_bwd`` (``torchtitan#392``),
eliminating both the ``[B, Q, kv_len]`` int8/bool intermediate HBM tensor (8x
smaller HBM write) and XLA's slow scatter + ``pack_mask_bits`` pass.

Inspired by the 2D base-128 radix MXU decomposition in ``maxtext#6638``:
every valid key index ``k`` in ``[0, kv_len)`` splits into ``tile = k >> 7``
and ``off = k & 127``. For each 4096-key word block ``g`` (32 tiles x 128
lanes), one-hot indicators ``[32, k_sub]`` and ``[128, k_sub]`` contract on
the MXU into ``[32, 128]`` hit counts and are bit-packed in VMEM via ``uint32``
bitwise OR (safe for bit 31) and bitcast to ``int32``. Invalid slots
(``< 0`` or ``>= kv_len``) map to ``tile = -1`` and never wrap or leak.
"""

from __future__ import annotations

import functools
import math

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

# With torch_tpu, torch must be imported before spmd_types to avoid a circular
# import when torch autoloads torch_tpu -> torch.distributed.fsdp -> spmd_types.
import spmd_types as spmd

_NUM_LANES = 128
_BITS_PER_WORD = 32
_KEYS_PER_WORD_BLOCK = _BITS_PER_WORD * _NUM_LANES


def _reconstruct_mask_bits_radix_xla(
    topk_indices: jax.Array,
    kv_len: int,
    *,
    block_q: int | None = None,
) -> jax.Array:
  """Pure-JAX base-128 radix contraction emitting bit-packed ``mask_bits``."""
  b, q_len, k_len = topk_indices.shape
  groups = math.ceil(kv_len / _KEYS_PER_WORD_BLOCK) if kv_len > 0 else 0
  if b == 0 or q_len == 0 or kv_len == 0 or k_len == 0:
    return jnp.zeros((b, q_len, groups * _NUM_LANES), dtype=jnp.int32)

  num_tiles = groups * _BITS_PER_WORD
  if block_q is None:
    bytes_per_q = 2 * k_len * (num_tiles + _NUM_LANES)
    block_q = 1
    for cand in (64, 32, 16, 8, 4, 2, 1):
      if cand * bytes_per_q <= 8 * 1024 * 1024:
        block_q = cand
        break

  tile_ids = jnp.arange(num_tiles, dtype=jnp.int32)
  tile_offs = jnp.arange(_NUM_LANES, dtype=jnp.int32)
  shifts = jnp.arange(_BITS_PER_WORD, dtype=jnp.uint32)[:, None]

  def _chunk(idx_c: jax.Array) -> jax.Array:
    idx_raw = idx_c.astype(jnp.int32)
    valid = (idx_raw >= jnp.int32(0)) & (idx_raw < jnp.int32(kv_len))
    idx = jnp.where(valid, idx_raw, jnp.int32(-1))
    tile_idx = idx >> jnp.int32(7)
    off_idx = idx & jnp.int32(127)
    tile_oh = (tile_idx[..., None, :] == tile_ids[:, None]).astype(jnp.bfloat16)
    off_oh = (off_idx[..., None, :] == tile_offs[:, None]).astype(jnp.bfloat16)
    hits = jnp.einsum(
        "...tk,...ok->...to",
        tile_oh,
        off_oh,
        precision=lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    planes = (hits > jnp.float32(0.0)).reshape(
        *idx_c.shape[:-1], groups, _BITS_PER_WORD, _NUM_LANES
    )
    bit_vals = jnp.where(planes, jnp.uint32(1) << shifts, jnp.uint32(0))
    words_u32 = lax.reduce(
        bit_vals, jnp.uint32(0), lax.bitwise_or, (bit_vals.ndim - 2,)
    )
    return lax.bitcast_convert_type(words_u32, jnp.int32).reshape(
        *idx_c.shape[:-1], groups * _NUM_LANES
    )

  q_blk = min(block_q, q_len)
  n_chunks = math.ceil(q_len / q_blk)
  pad_q = n_chunks * q_blk - q_len
  idx_p = (
      jnp.pad(
          topk_indices,
          ((0, 0), (0, pad_q), (0, 0)),
          constant_values=jnp.int32(-1),
      )
      if pad_q
      else topk_indices
  )
  chunks = idx_p.reshape(b, n_chunks, q_blk, k_len).swapaxes(0, 1)
  out = (
      lax.map(_chunk, chunks)
      .swapaxes(0, 1)
      .reshape(b, n_chunks * q_blk, groups * _NUM_LANES)
  )
  return out[:, :q_len, :] if pad_q else out


def _radix_mask_bits_pallas_kernel(
    idx_ref,        # [bq, K] int32
    mask_bits_ref,  # [bq, 128] int32 (one 4096-key word block g)
    *,
    kv_len: int,
    k_sub: int,
) -> None:
  """VMEM-resident base-128 radix MXU kernel emitting one ``[bq, 128]`` word block."""
  g = pl.program_id(2)
  bq, k_len = idx_ref.shape
  tile_base = g * jnp.int32(_BITS_PER_WORD)
  tile_ids = tile_base + lax.broadcasted_iota(
      jnp.int32, (_BITS_PER_WORD, k_sub), 0
  )
  off_ids = lax.broadcasted_iota(jnp.int32, (_NUM_LANES, k_sub), 0)
  shifts = lax.broadcasted_iota(
      jnp.int32, (_BITS_PER_WORD, _NUM_LANES), 0
  ).astype(jnp.uint32)
  bit_masks = lax.bitcast_convert_type(
      jnp.left_shift(jnp.uint32(1), shifts), jnp.int32
  )

  idx_raw = idx_ref[...]
  valid = (idx_raw >= jnp.int32(0)) & (idx_raw < jnp.int32(kv_len))
  idx_safe = jnp.where(valid, idx_raw, jnp.int32(-1))
  # Signed arithmetic right shift keeps -1 invalid entries at -1 (< tile_base).
  tile_all = idx_safe >> jnp.int32(7)
  off_all = idx_safe & jnp.int32(127)

  out_rows = []
  for qi in range(bq):
    acc = jnp.zeros((_BITS_PER_WORD, _NUM_LANES), dtype=jnp.float32)
    for k0 in range(0, k_len, k_sub):
      t_row = jnp.broadcast_to(
          tile_all[qi : qi + 1, k0 : k0 + k_sub], (_BITS_PER_WORD, k_sub)
      )
      o_row = jnp.broadcast_to(
          off_all[qi : qi + 1, k0 : k0 + k_sub], (_NUM_LANES, k_sub)
      )
      t_oh = (t_row == tile_ids).astype(jnp.bfloat16)
      o_oh = (o_row == off_ids).astype(jnp.bfloat16)
      acc = acc + lax.dot_general(
          t_oh,
          o_oh,
          (((1,), (1,)), ((), ())),
          preferred_element_type=jnp.float32,
      )
    bit_vals = jnp.where(acc > jnp.float32(0.0), bit_masks, jnp.int32(0))
    # Fold 32 bit planes -> 8 sublanes with 8-sublane-aligned bitwise OR, then
    # sum the 8 distinct-bit sublanes (sum of bits 0..30 <= 2^31-1 and bit 31 =
    # -2^31, so every partial sum stays in [INT32_MIN, INT32_MAX] with zero
    # overflow and matches bitwise OR bit-for-bit).
    folded = (bit_vals[0:8] | bit_vals[8:16]) | (
        bit_vals[16:24] | bit_vals[24:32]
    )
    out_rows.append(jnp.sum(folded, axis=0, keepdims=True, dtype=jnp.int32))
  mask_bits_ref[...] = jnp.concatenate(out_rows, axis=0)


def reconstruct_mask_bits_radix_pallas(
    topk_indices: jax.Array,  # [B, Q, K] int32
    kv_len: int,
    *,
    bq: int = 32,
    k_sub: int = 512,
    interpret: bool = False,
) -> jax.Array:
  """Reconstructs ``torchtitan#392`` int32 ``mask_bits [B, Q, 128*ceil(kv_len/4096)]``.

  Uses a VMEM-resident base-128 radix MXU Pallas kernel when ``Q`` and ``K``
  satisfy TPU tiling constraints, falling back to a bit-identical pure-JAX
  base-128 radix contraction otherwise. Negative ``-1`` padding slots and
  indices ``>= kv_len`` are strictly ignored (never wrapped).
  """
  if topk_indices.ndim != 3:
    raise ValueError(
        f"Expected 3D topk_indices [B, Q, K], got {topk_indices.shape}."
    )
  b, q_len, k_len = topk_indices.shape
  groups = math.ceil(kv_len / _KEYS_PER_WORD_BLOCK) if kv_len > 0 else 0
  if b == 0 or q_len == 0 or kv_len == 0 or k_len == 0:
    return jnp.zeros((b, q_len, groups * _NUM_LANES), dtype=jnp.int32)

  eff_bq = min(bq, q_len)
  while eff_bq > 8 and q_len % eff_bq != 0:
    eff_bq //= 2
  if (
      eff_bq >= 8
      and eff_bq % 8 == 0
      and q_len % eff_bq == 0
      and k_len >= _NUM_LANES
      and k_len % _NUM_LANES == 0
  ):
    eff_k_sub = min(k_sub, k_len)
    while eff_k_sub > _NUM_LANES and k_len % eff_k_sub != 0:
      eff_k_sub //= 2
    if k_len % eff_k_sub == 0:
      return pl.pallas_call(
          functools.partial(
              _radix_mask_bits_pallas_kernel,
              kv_len=kv_len,
              k_sub=eff_k_sub,
          ),
          grid=(b, q_len // eff_bq, groups),
          in_specs=[
              pl.BlockSpec((None, eff_bq, k_len), lambda bi, qi, g: (bi, qi, 0))
          ],
          out_specs=pl.BlockSpec(
              (None, eff_bq, _NUM_LANES), lambda bi, qi, g: (bi, qi, g)
          ),
          out_shape=jax.ShapeDtypeStruct(
              (b, q_len, groups * _NUM_LANES), jnp.int32
          ),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=("parallel", "parallel", "parallel")
          ),
          interpret=interpret,
          name=f"reconstruct_mask_bits_radix_bq{eff_bq}_ks{eff_k_sub}",
      )(topk_indices.astype(jnp.int32))
  return _reconstruct_mask_bits_radix_xla(topk_indices, kv_len)


# -----------------------------------------------------------------------------
# PyTorch jax_op registration & detached wrapper.
# -----------------------------------------------------------------------------


def _jax_reconstruct_mask_bits_radix(
    topk_indices: jax.Array,
    kv_len: int,
) -> jax.Array:
  return reconstruct_mask_bits_radix_pallas(topk_indices, kv_len)


reconstruct_mask_bits_radix_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::reconstruct_mask_bits_radix",
        _jax_reconstruct_mask_bits_radix,
    )
)


def tpu_reconstruct_mask_bits_radix(
    topk_indices: torch.Tensor,
    kv_len: int,
) -> torch.Tensor:
  """Detached base-128 radix MXU reconstruction of packed int32 ``mask_bits``."""
  with torch.no_grad(), spmd.no_typecheck():
    return reconstruct_mask_bits_radix_op(
        topk_indices.detach().to(torch.int32).contiguous(),
        int(kv_len),
    )


__all__ = [
    "reconstruct_mask_bits_radix_op",
    "reconstruct_mask_bits_radix_pallas",
    "tpu_reconstruct_mask_bits_radix",
]
