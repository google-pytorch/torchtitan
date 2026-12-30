"""Absorbed MQA-mode SparseMLA + Single-Pass Fused KL Pallas TPU kernels & Torch ops.

Wraps the vendored Apache-2.0 Tokamax TPU7x training SparseMLA stack:
  - Bitonic / radix union-metadata construction with optional SparseCore
    metadata compaction (``sc_compact``).
  - SparseCore multi-stream indirect gather into ``[c_kv | k_rope]`` (or
    piggybacked ``[c_kv | k_rope | k_idx]``) packed rows.
  - TensorCore streaming online-softmax forward (``fwd_staged``), backward
    (``bwd_staged``), and single-pass fused SparseMLA + Indexer KL backward
    (``bwd_staged_joint_kl``) with zero teacher HBM materialization and
    deterministic fenced SparseCore scatter-add.
"""

from __future__ import annotations

import math
from typing import Any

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

from torchtitan.experiments.tpu.components.remat_regions import (
    ATTENTION_INNER_ATTENTION,
    annotate_region,
)
from torchtitan.experiments.tpu.kernels import fp8_scale
from torchtitan.experiments.tpu.kernels import mla_attention
from torchtitan.experiments.tpu.kernels._tokamax_sparse_mla import (
    training_pallas_mosaic_tpu_kernel as fwd_k,
    training_pallas_mosaic_tpu_vjp_kernel as vjp_k,
)


def quantize_output_bshd(o_bshd: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Quantizes ``o_bshd [..., H, D_v]`` to e4m3 bits as int8 + fp32 scales.

  Matches ``mla_attention.quantize_output`` layout: returns
  ``(o_q_i8 [..., H * D_v] int8, o_scale [..., H, 1] f32)`` so ``int8`` carries
  the e4m3 bit pattern across the PyTorch/XLA custom-op boundary.
  """
  o_f32 = o_bshd.astype(jnp.float32)
  amax = jnp.max(jnp.abs(o_f32), axis=-1, keepdims=True)
  scale = fp8_scale.scale_from_amax(amax, mla_attention.SAVED_OUTPUT_DTYPE)
  o_q = (o_f32 / scale).astype(mla_attention.SAVED_OUTPUT_DTYPE)
  flat_shape = o_bshd.shape[:-2] + (o_bshd.shape[-2] * o_bshd.shape[-1],)
  return lax.bitcast_convert_type(o_q, jnp.int8).reshape(flat_shape), scale


def dequantize_output_bshd(
    o_q_i8: jax.Array,
    o_scale: jax.Array,
    dtype: jnp.dtype,
    *,
    use_pallas: bool = False,
    interpret: bool = False,
) -> jax.Array:
  """Inverse of ``quantize_output_bshd``, back to ``[..., H * D_v]`` in ``dtype``.

  When ``use_pallas=True`` and shapes align with TPU Mosaic 8-bit tiles
  (``bt % 32 == 0``, ``H % 128 == 0``, ``D_v % 128 == 0``), runs a streaming
  Pallas TC dequantize kernel that reads ``int8`` directly without copying
  ``o_scale`` in HBM and avoids TPU7x ``Large2ndMinor`` ``fusion_emitter``
  window-selection failures on ``[32768, 16384]`` (128K ``B=2``).
  """
  h = o_scale.shape[-2]
  d_v = o_q_i8.shape[-1] // h
  bt = math.prod(o_q_i8.shape[:-1])
  if (
      use_pallas
      and h % 128 == 0
      and d_v % 128 == 0
      and bt >= 32
      and bt % 32 == 0
  ):
    max_block_bt = 128 if (h * d_v) <= 16384 else 64
    block_bt = max_block_bt
    while block_bt > 32 and (bt % block_bt != 0):
      block_bt //= 2
    if bt % block_bt == 0:
      oq2 = o_q_i8.reshape(bt, h * d_v)
      os2 = o_scale.reshape(bt, h)

      def _deq_kern(oq_ref, os_ref, out_ref):
        q_e4m3 = lax.bitcast_convert_type(
            oq_ref[...], mla_attention.SAVED_OUTPUT_DTYPE
        )
        q = q_e4m3.reshape(block_bt, h, d_v).astype(dtype)
        s = os_ref[...].astype(dtype)[:, :, None]
        out_ref[...] = (q * s).reshape(block_bt, h * d_v)

      out2 = pl.pallas_call(
          _deq_kern,
          out_shape=jax.ShapeDtypeStruct((bt, h * d_v), dtype),
          grid=(bt // block_bt,),
          in_specs=[
              pl.BlockSpec((block_bt, h * d_v), lambda i: (i, 0)),
              pl.BlockSpec((block_bt, h), lambda i: (i, 0)),
          ],
          out_specs=pl.BlockSpec((block_bt, h * d_v), lambda i: (i, 0)),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=("parallel",)
          ),
          interpret=interpret,
          name="dequantize_output_bshd",
      )(oq2, os2)
      return out2.reshape(o_q_i8.shape)

  head_shape = o_q_i8.shape[:-1] + (h, d_v)
  o_heads = lax.bitcast_convert_type(
      o_q_i8, mla_attention.SAVED_OUTPUT_DTYPE
  ).reshape(head_shape)
  o_nd = o_heads.astype(dtype) * o_scale.astype(dtype)
  if use_pallas:
    # Keep 4D mul separate from downstream 2D flatten on non-aligned shapes so
    # XLA does not emit a Large2ndMinor 2D bitcast_multiply_fusion.
    o_nd = lax.optimization_barrier(o_nd)
  return o_nd.reshape(o_q_i8.shape)


def delta_from_fp8_output_bshd(
    o_q_i8: jax.Array,
    o_scale: jax.Array,
    do_bshd_flat: jax.Array,
    dtype: jnp.dtype,
    *,
    use_pallas: bool = False,
    interpret: bool = False,
) -> jax.Array:
  """Computes ``sum_d(dO * dequant(o_q, o_scale))`` in FP32 without HBM ``o_deq``.

  Returns shape ``o_q_i8.shape[:-1] + (H,)`` in FP32. When ``use_pallas=True``
  and shapes align with TPU Mosaic tiles, streams ``(o_q_i8, o_scale, dO)``
  through VMEM with ``0 MiB`` temp HBM (eliminating ~4 GiB FP32 materialization
  at 128K ``B=2``).
  """
  h = o_scale.shape[-2]
  d_v = o_q_i8.shape[-1] // h
  bt = math.prod(o_q_i8.shape[:-1])
  if (
      use_pallas
      and h % 128 == 0
      and d_v % 128 == 0
      and bt >= 32
      and bt % 32 == 0
  ):
    max_block_bt = 64 if (h * d_v) <= 16384 else 32
    block_bt = max_block_bt
    while block_bt > 32 and (bt % block_bt != 0):
      block_bt //= 2
    if bt % block_bt == 0:
      oq2 = o_q_i8.reshape(bt, h * d_v)
      os2 = o_scale.reshape(bt, h)
      do2 = do_bshd_flat.reshape(bt, h * d_v).astype(jnp.bfloat16)

      def _delta_kern(oq_ref, os_ref, do_ref, out_ref):
        q_e4m3 = lax.bitcast_convert_type(
            oq_ref[...], mla_attention.SAVED_OUTPUT_DTYPE
        )
        # f8e4m3fn -> bf16 is exact (lossless); promote to f32 in VMEM before
        # multiplying by f32 per-(token, head) scale and reducing along D_v.
        o_f32 = (
            q_e4m3.reshape(block_bt, h, d_v).astype(jnp.bfloat16).astype(jnp.float32)
            * os_ref[...][:, :, None]
        )
        d_f32 = do_ref[...].reshape(block_bt, h, d_v).astype(jnp.float32)
        out_ref[...] = jnp.sum(d_f32 * o_f32, axis=-1)

      out2 = pl.pallas_call(
          _delta_kern,
          out_shape=jax.ShapeDtypeStruct((bt, h), jnp.float32),
          grid=(bt // block_bt,),
          in_specs=[
              pl.BlockSpec((block_bt, h * d_v), lambda i: (i, 0)),
              pl.BlockSpec((block_bt, h), lambda i: (i, 0)),
              pl.BlockSpec((block_bt, h * d_v), lambda i: (i, 0)),
          ],
          out_specs=pl.BlockSpec((block_bt, h), lambda i: (i, 0)),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=("parallel",)
          ),
          interpret=interpret,
          name="delta_from_fp8_output_bshd",
      )(oq2, os2, do2)
      return out2.reshape(o_q_i8.shape[:-1] + (h,))

  o_deq = dequantize_output_bshd(o_q_i8, o_scale, dtype).reshape(
      o_q_i8.shape[:-1] + (h, d_v)
  )
  do_nd = do_bshd_flat.reshape(o_q_i8.shape[:-1] + (h, d_v)).astype(
      jnp.bfloat16
  )
  return jnp.sum(
      do_nd.astype(jnp.float32) * o_deq.astype(jnp.float32), axis=-1
  )


def delta_from_bf16_output_bshd(
    o_bf16_flat: jax.Array,
    do_bshd_flat: jax.Array,
    *,
    h: int,
    d_v: int,
    use_pallas: bool = False,
    interpret: bool = False,
) -> jax.Array:
  """Computes ``sum_d(dO * O)`` in FP32 from saved BF16 ``O``.

  When ``use_pallas=True`` and shapes align with TPU Mosaic tiles
  (``h % 128 == 0``, ``d_v % 128 == 0``, ``bt % 32 == 0``), streams
  ``(o_bf16_flat, do_bshd_flat)`` through VMEM in 32-token blocks with
  0 MiB temp HBM; otherwise falls back to standard FP32 materialization.
  """
  bt = math.prod(o_bf16_flat.shape[:-1])
  if (
      use_pallas
      and h % 128 == 0
      and d_v % 128 == 0
      and bt >= 32
      and bt % 32 == 0
  ):
    max_block_bt = 32 if (h * d_v) >= 16384 else 64
    block_bt = max_block_bt
    while block_bt > 32 and (bt % block_bt != 0):
      block_bt //= 2
    if bt % block_bt == 0:
      o2 = o_bf16_flat.reshape(bt, h * d_v).astype(jnp.bfloat16)
      do2 = do_bshd_flat.reshape(bt, h * d_v).astype(jnp.bfloat16)

      def _delta_bf16_kern(o_ref, do_ref, out_ref):
        o_f32 = o_ref[...].reshape(block_bt, h, d_v).astype(jnp.float32)
        d_f32 = do_ref[...].reshape(block_bt, h, d_v).astype(jnp.float32)
        out_ref[...] = jnp.sum(d_f32 * o_f32, axis=-1)

      out2 = pl.pallas_call(
          _delta_bf16_kern,
          out_shape=jax.ShapeDtypeStruct((bt, h), jnp.float32),
          grid=(bt // block_bt,),
          in_specs=[
              pl.BlockSpec((block_bt, h * d_v), lambda i: (i, 0)),
              pl.BlockSpec((block_bt, h * d_v), lambda i: (i, 0)),
          ],
          out_specs=pl.BlockSpec((block_bt, h), lambda i: (i, 0)),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=("parallel",)
          ),
          interpret=interpret,
          name="delta_from_bf16_output_bshd",
      )(o2, do2)
      return out2.reshape(o_bf16_flat.shape[:-1] + (h,))

  o_h = o_bf16_flat.reshape(*o_bf16_flat.shape[:-1], h, d_v).astype(jnp.float32)
  do_h = do_bshd_flat.reshape(*do_bshd_flat.shape[:-1], h, d_v).astype(
      jnp.float32
  )
  return jnp.sum(o_h * do_h, axis=-1)


def select_sparse_mla_config(
    seq_len: int,
    n_heads: int,
    topk: int,
    d_nope: int,
    d_rope: int,
    *,
    num_keys: int | None = None,
    qb_override: int | None = None,
    seg_override: int | None = None,
) -> tuple[int, int]:
  """Selects valid ``(qb, seg)`` for training SparseMLA.

  For long contexts (``S >= 16384`` with ``H >= 64``), prefers ``qb = 4`` over
  ``qb = 8`` so block-union bloat ``U / K`` stays low while ``row_split = 2``
  still hits exact 256-row TPU7x MXU tiles.
  """
  del d_nope, d_rope
  if qb_override is not None and seg_override is not None:
    return qb_override, seg_override
  eff_s = seq_len if num_keys is None else num_keys
  qb_h, seg_h = fwd_k.select_heuristic_qb_seg(seq_len, n_heads, topk)
  if (
      qb_override is None
      and eff_s >= 16384
      and n_heads >= 64
      and seq_len % 4 == 0
      and (4 * n_heads) % 16 == 0
  ):
    qb_h = 4
    if topk >= 1024 and 4 * n_heads <= 512:
      seg_h = 1024
    else:
      seg_h = next(
          (c for c in fwd_k.SEG_CANDIDATES if c <= max(128, qb_h * topk)), 128
      )
  qb = qb_h if qb_override is None else qb_override
  seg = seg_h if seg_override is None else seg_override
  return qb, seg


def _resolve_num_chunks(
    t_len: int,
    s_len: int,
    qb: int,
    topk: int,
    seg: int,
    d_nope: int,
    d_rope: int,
    *,
    for_bwd: bool = True,
    d_idx: int = 0,
    max_unique_keys: int | None = None,
    aligned_split: bool = False,
) -> int:
  nb = t_len // qb
  if aligned_split and d_rope > 0:
    _, w_pad = fwd_k.aligned_split_row_width(d_nope, d_rope, d_idx)
  else:
    _, w_pad = fwd_k.packed_row_width(d_nope, d_rope + d_idx)
  if for_bwd:
    dlw = vjp_k.dl_row_width(d_nope, d_rope)
    row_bytes = max(dlw * 4, w_pad * 4)
  else:
    row_bytes = w_pad * 4
  eff_bound = s_len if max_unique_keys is None else min(s_len, max_unique_keys)
  nc = fwd_k.min_num_chunks(
      nb, qb, topk, seg, num_keys=eff_bound, partial_row_bytes=row_bytes
  )
  if nc is None:
    raise ValueError(
        f"No valid num_chunks for T={t_len}, S={s_len}, qb={qb}, K={topk}, "
        f"seg={seg}, d_nope={d_nope}, d_rope={d_rope}."
    )
  return nc


def _resolve_scatter_key_tile(
    s: int,
    use_sc: bool,
    scatter_key_tile: int | None = None,
) -> int:
  """Resolves SparseCore scatter key_tile (default: min(2048, align_up(s, 128)))."""
  if scatter_key_tile is None or scatter_key_tile <= 0:
    tile = min(2048, fwd_k.align_up(s, 128))
  else:
    tile = min(int(scatter_key_tile), fwd_k.align_up(s, 128))
  if use_sc:
    _, _, nsub = vjp_k._sc_geometry()  # pylint: disable=protected-access
    tile = max(nsub, (tile // nsub) * nsub)
  return tile


def _should_pack_batch(
    b: int, s: int, qb: int, *, for_bwd: bool = False
) -> bool:
  """Returns True when flattening ``B > 1`` into one sequence stays compact.

  Forward packs up to ``256K`` keys; backward caps packed ``S_flat`` at
  ``64K`` so SparseCore ``dkv_acc`` and scatter tile tables stay compact
  (unpacked ``B > 1`` backward still batches meta across ``B``).
  """
  if b <= 1:
    return False
  s_flat = b * s
  max_s_flat = 65536 if for_bwd else 262144
  r_bits = max(1, (qb - 1).bit_length())
  return s_flat <= max_s_flat and ((s_flat + 1) << r_bits) < 2**31


def _pack_batch_topk(topk_indices: jax.Array, s: int) -> jax.Array:
  """Offsets valid ``[B, T, K]`` key indices by ``b * S`` and flattens to ``[B*T, K]``."""
  b, t, k_top = topk_indices.shape
  b_off = (jnp.arange(b, dtype=jnp.int32) * jnp.int32(s))[:, None, None]
  valid = (topk_indices >= 0) & (topk_indices < s)
  return jnp.where(valid, topk_indices + b_off, jnp.int32(-1)).reshape(
      b * t, k_top
  )


_SC_COMPACT_MIN_T = 2048


def _should_use_sc_compact(
    t_eff: int, *, use_sparse_core: bool | None, interpret: bool
) -> bool:
  """Uses SparseCore meta compaction on non-vmap shapes (T_eff >= 2K)."""
  if interpret or t_eff < _SC_COMPACT_MIN_T:
    return False
  return (
      fwd_k.has_sparse_core()
      if use_sparse_core is None
      else bool(use_sparse_core)
  )


def _select_subt_bwd(qb: int, h: int, seg: int) -> int:
  # Unlock sub=1024 for Exact qb <= 4 (m <= 512, seg=1024) and sub=512 for
  # bshare8 (qb=8, H=128 -> m=1024, seg=512). Verified on TPU7x:
  # - Exact qb=4 seg=1024 subt=1: 1.138x on 32K and 1.139x on 128K vs seg=512
  # - bshare8 qb=8 seg=512 subt=1: 1.357x on 128K (<= 49.21 MiB scoped VMEM)
  if (qb * h <= 512 and seg <= 1024) or (qb * h <= 1024 and seg <= 512):
    return 1
  return 2 if seg >= 256 else 1


def sparse_mla_absorbed_fwd_jax(
    q_nope: jax.Array,        # [B, T, H, D_nope] bf16
    q_rope: jax.Array,        # [B, T, H, D_rope] bf16
    c_kv: jax.Array,          # [B, S, D_nope] bf16
    k_rope: jax.Array,        # [B, S, D_rope] bf16
    topk_indices: jax.Array,  # [B, T, K] int32 (sorted ascending, -1 tail)
    scale: float,
    qb: int,
    seg: int,
    *,
    topk_is_sorted: bool = True,
    use_sparse_core: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Absorbed SparseMLA forward returning ``(o_latent [B, T, H, D_nope], lse [B, T, H])``."""
  b, t, h, d_nope = q_nope.shape
  s = c_kv.shape[1]
  d_rope = k_rope.shape[2]
  k_top = topk_indices.shape[2]
  row_split = 2 if qb >= 2 and (qb * h // 2) % 8 == 0 else 1
  use_bitonic = topk_is_sorted and (interpret or pltpu.is_tpu_device())

  if _should_pack_batch(b, s, qb):
    t_flat, s_flat = b * t, b * s
    num_chunks = _resolve_num_chunks(
        t_flat,
        s_flat,
        qb,
        k_top,
        seg,
        d_nope,
        d_rope,
        for_bwd=False,
        max_unique_keys=s,
    )
    o_flat, (lse_flat, _) = fwd_k.sparse_mla_fwd_single(
        q_nope.reshape(t_flat, h, d_nope),
        c_kv.reshape(s_flat, d_nope),
        k_rope.reshape(s_flat, d_rope),
        _pack_batch_topk(topk_indices, s),
        q_rope=q_rope.reshape(t_flat, h, d_rope),
        sm_scale=float(scale),
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        row_split=row_split,
        use_bitonic_meta=use_bitonic,
        use_sc_compact=_should_use_sc_compact(
            t_flat, use_sparse_core=use_sparse_core, interpret=interpret
        ),
        use_sparse_core=use_sparse_core,
        max_unique_keys=s,
        interpret=interpret,
    )
    return o_flat.reshape(b, t, h, d_nope), lse_flat.reshape(b, t, h)

  num_chunks = _resolve_num_chunks(
      t, s, qb, k_top, seg, d_nope, d_rope, for_bwd=False
  )
  sc_compact_seq = _should_use_sc_compact(
      t, use_sparse_core=use_sparse_core, interpret=interpret
  )

  def _run_seq(qn_i, qr_i, ckv_i, kr_i, idx_i):
    out_i, (lse_i, _) = fwd_k.sparse_mla_fwd_single(
        qn_i,
        ckv_i,
        kr_i,
        idx_i,
        q_rope=qr_i,
        sm_scale=float(scale),
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        row_split=row_split,
        use_bitonic_meta=use_bitonic,
        use_sc_compact=sc_compact_seq,
        use_sparse_core=use_sparse_core,
        interpret=interpret,
    )
    return out_i, lse_i

  if b == 1:
    o0, lse0 = _run_seq(
        q_nope[0], q_rope[0], c_kv[0], k_rope[0], topk_indices[0]
    )
    return o0[None], lse0[None]

  _, (outs, lses) = lax.scan(
      lambda _, item: (None, _run_seq(*item)),
      None,
      (q_nope, q_rope, c_kv, k_rope, topk_indices),
  )
  return outs, lses


def sparse_mla_absorbed_bwd_jax(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    topk_indices: jax.Array,
    o_latent: jax.Array,
    lse: jax.Array,
    do_latent: jax.Array,
    scale: float,
    qb: int,
    seg: int,
    *,
    topk_is_sorted: bool = True,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    aligned_split_bwd: bool = False,
    use_sparse_core: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Absorbed SparseMLA backward returning ``(dq_n, dq_r, dc_kv, dk_r)``."""
  b, t, h, d_nope = q_nope.shape
  s = c_kv.shape[1]
  d_rope = k_rope.shape[2]
  k_top = topk_indices.shape[2]
  subt_bwd = _select_subt_bwd(qb, h, seg)
  use_bitonic = topk_is_sorted and (interpret or pltpu.is_tpu_device())
  use_sc = (
      fwd_k.has_sparse_core() if use_sparse_core is None else use_sparse_core
  )

  if _should_pack_batch(b, s, qb, for_bwd=True):
    t_flat, s_flat = b * t, b * s
    num_chunks = _resolve_num_chunks(
        t_flat,
        s_flat,
        qb,
        k_top,
        seg,
        d_nope,
        d_rope,
        for_bwd=True,
        max_unique_keys=s,
        aligned_split=aligned_split_bwd,
    )
    eff_scatter_key_tile = _resolve_scatter_key_tile(
        s_flat, use_sc, scatter_key_tile
    )
    dqn, dqr, dckv, dkr, _ = vjp_k.sparse_mla_bwd_single(
        q_nope.reshape(t_flat, h, d_nope),
        c_kv.reshape(s_flat, d_nope),
        k_rope.reshape(s_flat, d_rope),
        _pack_batch_topk(topk_indices, s),
        o_latent.reshape(t_flat, h, d_nope),
        lse.reshape(t_flat, h),
        do_latent.reshape(t_flat, h, d_nope),
        q_rope=q_rope.reshape(t_flat, h, d_rope),
        sm_scale=float(scale),
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        subt_bwd=subt_bwd,
        scatter_key_tile=eff_scatter_key_tile,
        use_bitonic_meta=use_bitonic,
        use_sc_compact=_should_use_sc_compact(
            t_flat, use_sparse_core=use_sparse_core, interpret=interpret
        ),
        use_sparse_core=use_sparse_core,
        aligned_split_bwd=aligned_split_bwd,
        bwd_mxu_fp8=bwd_mxu_fp8,
        max_unique_keys=s,
        interpret=interpret,
    )
    assert dqr is not None and dkr is not None
    return (
        dqn.reshape(b, t, h, d_nope),
        dqr.reshape(b, t, h, d_rope),
        dckv.reshape(b, s, d_nope),
        dkr.reshape(b, s, d_rope),
    )

  num_chunks = _resolve_num_chunks(
      t,
      s,
      qb,
      k_top,
      seg,
      d_nope,
      d_rope,
      for_bwd=True,
      aligned_split=aligned_split_bwd,
  )
  eff_scatter_key_tile = _resolve_scatter_key_tile(s, use_sc, scatter_key_tile)
  sc_compact_b1 = (b == 1) and _should_use_sc_compact(
      t, use_sparse_core=use_sparse_core, interpret=interpret
  )

  def _run_seq(qn_i, qr_i, ckv_i, kr_i, idx_i, o_i, lse_i, do_i, meta_i=None):
    dqn, dqr, dckv, dkr, _ = vjp_k.sparse_mla_bwd_single(
        qn_i,
        ckv_i,
        kr_i,
        idx_i,
        o_i,
        lse_i,
        do_i,
        q_rope=qr_i,
        sm_scale=float(scale),
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        subt_bwd=subt_bwd,
        scatter_key_tile=eff_scatter_key_tile,
        use_bitonic_meta=use_bitonic,
        use_sc_compact=sc_compact_b1,
        use_sparse_core=use_sparse_core,
        aligned_split_bwd=aligned_split_bwd,
        bwd_mxu_fp8=bwd_mxu_fp8,
        meta=meta_i,
        interpret=interpret,
    )
    assert dqr is not None and dkr is not None
    return dqn, dqr, dckv, dkr

  if b == 1:
    dqn, dqr, dckv, dkr = _run_seq(
        q_nope[0],
        q_rope[0],
        c_kv[0],
        k_rope[0],
        topk_indices[0],
        o_latent[0],
        lse[0],
        do_latent[0],
    )
    return dqn[None], dqr[None], dckv[None], dkr[None]

  # Precompute union + backward scatter metadata in parallel across all B seqs.
  def _build_bwd_meta_one(idx_i):
    m = fwd_k.build_training_meta(
        idx_i,
        s,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        use_bitonic=use_bitonic,
        build_x_keys=use_sc,
        interpret=interpret,
    )
    if use_sc:
      metas_b = vjp_k.attach_bwd_meta(
          m.metas, s, key_tile=eff_scatter_key_tile
      )
      m = fwd_k.TrainingMeta(
          metas=metas_b,
          overflow=m.overflow,
          max_needed=m.max_needed,
          cap=m.cap,
      )
    return m

  batched_meta = jax.vmap(_build_bwd_meta_one)(topk_indices)

  _, (dqn, dqr, dckv, dkr) = lax.scan(
      lambda _, item: (None, _run_seq(*item)),
      None,
      (
          q_nope,
          q_rope,
          c_kv,
          k_rope,
          topk_indices,
          o_latent,
          lse,
          do_latent,
          batched_meta,
      ),
  )
  return dqn, dqr, dckv, dkr


_DK_IDX_SCATTER_BATCH = 2


def _indexer_kl_bwd_metas_xla(
    qn_blk: jax.Array,       # [NB, QB * H, D_nope]
    qr_blk: jax.Array,       # [NB, QB * H, D_rope]
    ckv_i: jax.Array,        # [S, D_nope]
    kr_i: jax.Array,         # [S, D_rope]
    lse_blk: jax.Array,      # [NB, QB * H, 1]
    qi_i: jax.Array,         # [T, H_idx, D_idx]
    ki_i: jax.Array,         # [S, D_idx]
    wi_i: jax.Array,         # [T, H_idx]
    lseq_i: jax.Array,       # [T]
    metas: tuple[Any, ...],
    *,
    scale: float,
    kl_scale: float,
    qb: int,
    h: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Pure-JAX Indexer KL backward over UnionMeta for tiny unaligned shapes."""
  t, h_idx, d_idx = qi_i.shape
  s = ckv_i.shape[0]
  nb = t // qb
  nb_c = nb // len(metas)
  d_nope = ckv_i.shape[1]
  d_rope = kr_i.shape[1]
  qn_4d = qn_blk.reshape(nb, qb, h, d_nope).astype(jnp.float32)
  qr_4d = qr_blk.reshape(nb, qb, h, d_rope).astype(jnp.float32)
  lse_3d = vjp_k.safe_lse(lse_blk).reshape(nb, qb, h).astype(jnp.float32)
  qi_4d = qi_i.reshape(nb, qb, h_idx, d_idx).astype(jnp.float32)
  wi_3d = wi_i.reshape(nb, qb, h_idx).astype(jnp.float32)
  lseq_2d = jnp.where(jnp.isfinite(lseq_i), lseq_i, jnp.float32(0.0)).reshape(
      nb, qb
  )
  ckv_f = ckv_i.astype(jnp.float32)
  kr_f = kr_i.astype(jnp.float32)
  ki_f = ki_i.astype(jnp.float32)
  dq_acc = jnp.zeros((nb, qb, h_idx, d_idx), dtype=jnp.float32)
  dw_acc = jnp.zeros((nb, qb, h_idx), dtype=jnp.float32)
  dk_acc = jnp.zeros((s, d_idx), dtype=jnp.float32)
  r_iota = jnp.arange(qb, dtype=jnp.int32)[None, :, None]
  inv_h = jnp.float32(1.0 / float(h))

  for ci, cm in enumerate(metas):
    cap, seg = cm.num_seg_cap, cm.seg
    rows = jnp.clip(cm.x_rows.reshape(cap, seg), 0, s - 1)
    live = (jnp.arange(cap, dtype=jnp.int32) < cm.num_seg)[:, None, None]
    sel = live & (((cm.x_mem >> r_iota) & jnp.int32(1)) == jnp.int32(1))
    blks = cm.seg_group + ci * nb_c

    z = (
        jnp.einsum("crhd,csd->crhs", qn_4d[blks], ckv_f[rows], precision=lax.Precision.HIGHEST)
        + jnp.einsum("crhd,csd->crhs", qr_4d[blks], kr_f[rows], precision=lax.Precision.HIGHEST)
    ) * jnp.float32(scale)
    sel_h = sel[:, :, None, :]
    p = jnp.where(
        sel_h,
        jnp.exp(jnp.where(sel_h, z - lse_3d[blks][..., None], jnp.float32(0.0))),
        jnp.float32(0.0),
    )
    teacher = jnp.sum(p, axis=2) * inv_h  # [cap, qb, seg]

    qi_s, wi_s, ki_s = qi_4d[blks], wi_3d[blks], ki_f[rows]
    idx_logits = jnp.einsum(
        "crhd,csd->crhs", qi_s, ki_s, precision=lax.Precision.HIGHEST
    )
    pos = idx_logits > jnp.float32(0.0)
    relu = jnp.where(pos, idx_logits, jnp.float32(0.0))
    score = jnp.sum(relu * wi_s[..., None], axis=2)
    q_prob = jnp.where(
        sel,
        jnp.exp(jnp.where(sel, score - lseq_2d[blks][..., None], jnp.float32(0.0))),
        jnp.float32(0.0),
    )
    gs = jnp.where(sel, jnp.float32(kl_scale) * (q_prob - teacher), jnp.float32(0.0))
    dw_seg = jnp.sum(relu * gs[:, :, None, :], axis=-1)
    dlog = jnp.where(pos, gs[:, :, None, :] * wi_s[..., None], jnp.float32(0.0))
    dqi_seg = jnp.einsum(
        "crhs,csd->crhd", dlog, ki_s, precision=lax.Precision.HIGHEST
    )
    dki_seg = jnp.einsum(
        "crhs,crhd->csd", dlog, qi_s, precision=lax.Precision.HIGHEST
    )
    dq_acc = dq_acc.at[blks].add(dqi_seg)
    dw_acc = dw_acc.at[blks].add(dw_seg)
    dk_acc = dk_acc.at[rows.reshape(-1)].add(dki_seg.reshape(-1, d_idx))

  return (
      dq_acc.reshape(t, h_idx, d_idx).astype(qi_i.dtype),
      dk_acc.astype(ki_i.dtype),
      dw_acc.reshape(t, h_idx).astype(wi_i.dtype),
  )


def _run_joint_kl_bwd_seq(
    qn_i: jax.Array,
    qr_i: jax.Array,
    ckv_i: jax.Array,
    kr_i: jax.Array,
    qi_i: jax.Array,
    ki_i: jax.Array,
    wi_i: jax.Array,
    idx_i: jax.Array,
    lseq_i: jax.Array,
    o_i: jax.Array,
    lse_i: jax.Array,
    do_i: jax.Array,
    *,
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    num_chunks: int,
    subt_bwd: int,
    use_sc: bool,
    use_sparse_core: bool | None,
    use_bitonic: bool,
    max_unique_keys: int | None,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    aligned_split_bwd: bool = False,
    precomputed_metas: tuple[Any, ...] | None = None,
    interpret: bool,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  """Runs single-sequence (or batch-packed) joint SparseMLA + Indexer KL bwd."""
  t, h, d_nope = qn_i.shape
  s = ckv_i.shape[0]
  d_rope = kr_i.shape[1]
  h_idx, d_idx = qi_i.shape[1], qi_i.shape[2]
  d_tot = d_nope + d_rope
  dlw = vjp_k.dl_row_width(d_nope, d_rope)
  nb = t // qb
  nb_c = nb // num_chunks
  m_rows = qb * h

  eff_scatter_key_tile = _resolve_scatter_key_tile(s, use_sc, scatter_key_tile)
  if use_sc:
    _, ncores, _ = vjp_k._sc_geometry()  # pylint: disable=protected-access
    s_pad = fwd_k.align_up(s, eff_scatter_key_tile * ncores)
  else:
    s_pad = s

  use_fused_joint = ((qb * h_idx) % 8 == 0) and (d_idx % 128 == 0)

  if precomputed_metas is not None:
    metas = precomputed_metas
  else:
    meta = fwd_k.build_training_meta(
        idx_i,
        s,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        use_bitonic=use_bitonic,
        build_x_keys=use_sc,
        max_unique_keys=max_unique_keys,
        use_sc_compact=_should_use_sc_compact(
            t, use_sparse_core=use_sparse_core, interpret=interpret
        ),
        interpret=interpret,
    )
    metas = meta.metas
    if use_sc:
      metas = vjp_k.attach_bwd_meta(metas, s, key_tile=eff_scatter_key_tile)

  qn_blk = qn_i.reshape(nb, m_rows, d_nope)
  qr_blk = qr_i.reshape(nb, m_rows, d_rope)
  do_blk = do_i.reshape(nb, m_rows, d_nope).astype(jnp.bfloat16)
  lse_blk = lse_i.reshape(nb, m_rows, 1).astype(jnp.float32)
  delta_blk = jnp.sum(
      do_i.astype(jnp.float32) * o_i.astype(jnp.float32), axis=-1
  ).reshape(nb, m_rows, 1)
  lseq_blk = jnp.broadcast_to(
      lseq_i.astype(jnp.float32).reshape(nb, qb, 1), (nb, qb, 128)
  )

  if not use_fused_joint:
    # Pure-JAX fallback for tiny unaligned shapes where (qb * h_idx) % 8 != 0
    # or d_idx % 128 != 0.
    cap0 = metas[0].num_seg_cap
    tm_wrap = fwd_k.TrainingMeta(
        metas=metas,
        overflow=jnp.zeros((len(metas),), dtype=jnp.bool_),
        max_needed=jnp.asarray(cap0, dtype=jnp.int32),
        cap=cap0,
    )
    dqn, dqr, dckv, dkr, _ = vjp_k.sparse_mla_bwd_single(
        qn_i,
        ckv_i,
        kr_i,
        idx_i,
        o_i,
        lse_i,
        do_i,
        q_rope=qr_i,
        sm_scale=float(scale),
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        cap=cap0,
        subt_bwd=subt_bwd,
        scatter_key_tile=eff_scatter_key_tile,
        use_sparse_core=use_sparse_core,
        aligned_split_bwd=aligned_split_bwd,
        bwd_mxu_fp8=bwd_mxu_fp8,
        meta=tm_wrap,
        interpret=interpret,
    )
    assert dqr is not None and dkr is not None
    dqi, dki, dwi = _indexer_kl_bwd_metas_xla(
        qn_blk,
        qr_blk,
        ckv_i,
        kr_i,
        lse_blk,
        qi_i,
        ki_i,
        wi_i,
        lseq_i,
        metas,
        scale=scale,
        kl_scale=kl_scale,
        qb=qb,
        h=h,
    )
    return dqn, dqr, dckv, dkr, dqi, dki, dwi

  # Single packed input [c_kv | k_rope | k_idx] -> ZERO second SC gather.
  # Zero-copy q-major q_idx/w_idx -> ZERO HBM transpose copies.
  # Separate dl [DLW=640] (4-slot SC scatter) + batched dk_idx [128] scatter.
  inflight = 2
  stage_slots = len(metas) > inflight
  free_stage: dict[int, jax.Array] = {}
  dq_mla_full: tuple[jax.Array, jax.Array] | None = None
  dq_idx_full: jax.Array | None = None
  dw_idx_full: jax.Array | None = None
  dq_tok: jax.Array | None = None
  dkv_tok: jax.Array | None = None
  dk_idx_tok: jax.Array | None = None
  dkv_hist: list[jax.Array] = []

  q_idx_qm = qi_i.reshape(nb, qb * h_idx, d_idx)
  w_idx_qm = wi_i.astype(jnp.float32).reshape(nb, qb * h_idx, 1)
  use_aligned_split = bool(aligned_split_bwd and d_rope > 0)
  if use_aligned_split:
    packed_joint = fwd_k.pack_aligned_split_padded(ckv_i, kr_i, ki_i)
  else:
    packed_joint = fwd_k.pack_latent_with_indexer_padded(ckv_i, kr_i, ki_i)
  load_slots_mla = vjp_k.default_scatter_load_slots(
      dlw, key_tile=eff_scatter_key_tile, rows_per_desc=16
  )
  load_slots_idx = vjp_k.default_scatter_load_slots(
      d_idx, key_tile=eff_scatter_key_tile, rows_per_desc=16
  )
  dkv_acc: jax.Array | None = (
      jnp.zeros((s_pad, dlw), dtype=jnp.float32) if use_sc else None
  )
  dk_idx_acc: jax.Array | None = (
      jnp.zeros((s_pad, d_idx), dtype=jnp.float32) if use_sc else None
  )
  dki_batch: list[tuple[jax.Array, jax.Array, jax.Array]] = []

  for ci, chunk_meta in enumerate(metas):
    blk_off = ci * nb_c
    rows_idx = chunk_meta.x_rows
    if inflight > 0 and ci >= inflight + 1 and dkv_hist:
      rows_idx = vjp_k.after(rows_idx, dkv_hist[ci - inflight - 1])
    slot = (
        free_stage.pop(ci - inflight)
        if stage_slots and ci >= inflight
        else None
    )
    staged_joint = fwd_k.stage_latent_rows(
        packed_joint,
        rows_idx,
        chunk_meta.num_seg * seg,
        out=slot,
        use_sparse_core=use_sparse_core,
    )
    prev_all = (
        None
        if dq_mla_full is None
        else (dq_mla_full[0], dq_mla_full[1], dq_idx_full, dw_idx_full)
    )
    bwd_res = vjp_k.bwd_staged_joint_kl(
        qn_blk,
        qr_blk,
        staged_joint,
        chunk_meta,
        lse_blk,
        delta_blk,
        do_blk,
        q_idx_qm,
        w_idx_qm,
        lseq_blk,
        d_nope=d_nope,
        d_rope=d_rope,
        h_idx=h_idx,
        d_idx=d_idx,
        sm_scale=float(scale),
        kl_scale=float(kl_scale),
        subt=subt_bwd,
        blk_off=blk_off,
        prev=prev_all,
        dep=dq_tok,
        pass_staged=stage_slots,
        aligned_split=use_aligned_split,
        bwd_mxu_fp8=bwd_mxu_fp8,
        interpret=interpret,
    )
    if stage_slots:
      (
          dq_mla_full,
          dl_i,
          dq_idx_full,
          dw_idx_full,
          dk_idx_part,
          free_stage[ci],
      ) = bwd_res
    else:
      dq_mla_full, dl_i, dq_idx_full, dw_idx_full, dk_idx_part = bwd_res
    dq_tok = dq_mla_full[0][blk_off : blk_off + 1, :1, :1]

    keys_i = vjp_k.scatter_rows(chunk_meta, s)
    if use_sc:
      assert dkv_acc is not None and dk_idx_acc is not None
      assert chunk_meta.x_ranges_fine is not None
      dkv_acc = vjp_k.sc_scatter_add_det_inplace(
          [dl_i],
          [keys_i],
          [chunk_meta.x_ranges_fine],
          dkv_acc,
          key_tile=eff_scatter_key_tile,
          rows_per_desc=16,
          load_slots=load_slots_mla,
          deps=() if dkv_tok is None else (dkv_tok,),
          fence=True,
      )
      dkv_tok = dkv_acc[:1, :1]
      dkv_hist.append(dkv_tok)
      dki_batch.append((dk_idx_part, keys_i, chunk_meta.x_ranges_fine))
      if len(dki_batch) >= _DK_IDX_SCATTER_BATCH or ci == len(metas) - 1:
        dk_idx_acc = vjp_k.sc_scatter_add_det_inplace(
            [p[0] for p in dki_batch],
            [p[1] for p in dki_batch],
            [p[2] for p in dki_batch],
            dk_idx_acc,
            key_tile=eff_scatter_key_tile,
            rows_per_desc=16,
            load_slots=load_slots_idx,
            deps=() if dk_idx_tok is None else (dk_idx_tok,),
            fence=True,
        )
        dk_idx_tok = dk_idx_acc[:1, :1]
        dki_batch.clear()
    else:
      dkv_chunk = vjp_k.reduce_dl_xla(dl_i, keys_i, chunk_meta, s, d_tot)
      dkv_acc = dkv_chunk if dkv_acc is None else (dkv_acc + dkv_chunk)
      dki_chunk = vjp_k.reduce_dl_xla(
          dk_idx_part, keys_i, chunk_meta, s, d_idx
      )
      dk_idx_acc = (
          dki_chunk if dk_idx_acc is None else (dk_idx_acc + dki_chunk)
      )

  assert dq_mla_full is not None and dkv_acc is not None
  assert dq_idx_full is not None and dw_idx_full is not None
  assert dk_idx_acc is not None
  return (
      dq_mla_full[0].reshape(t, h, d_nope),
      dq_mla_full[1].reshape(t, h, d_rope),
      dkv_acc[:s, :d_nope].astype(ckv_i.dtype),
      dkv_acc[:s, d_nope:d_tot].astype(kr_i.dtype),
      dq_idx_full.reshape(t, h_idx, d_idx),
      dk_idx_acc[:s, :d_idx].astype(ki_i.dtype),
      dw_idx_full.reshape(t, h_idx).astype(wi_i.dtype),
  )


def sparse_mla_absorbed_joint_kl_bwd_jax(
    q_nope: jax.Array,       # [B, T, H, D_nope] bf16
    q_rope: jax.Array,       # [B, T, H, D_rope] bf16
    c_kv: jax.Array,         # [B, S, D_nope] bf16
    k_rope: jax.Array,       # [B, S, D_rope] bf16
    q_idx: jax.Array,        # [B, T, H_idx, D_idx] bf16
    k_idx: jax.Array,        # [B, S, D_idx] bf16
    w_idx: jax.Array,        # [B, T, H_idx] f32
    topk_indices: jax.Array, # [B, T, K] int32
    lse_q: jax.Array,        # [B, T] f32
    o_latent: jax.Array,     # [B, T, H, D_nope] bf16
    lse: jax.Array,          # [B, T, H] f32
    do_latent: jax.Array,    # [B, T, H, D_nope] bf16
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    *,
    topk_is_sorted: bool = True,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    aligned_split_bwd: bool = False,
    use_sparse_core: bool | None = None,
    interpret: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  """Single-pass fused SparseMLA + Indexer KL backward returning 7 grads.

  Shares ONE ``UnionMeta``, ONE packed ``[c_kv | k_rope | k_idx]`` gather, and
  ONE TensorCore streaming pass (``bwd_staged_joint_kl``) with zero teacher HBM
  materialization and batched ``dk_idx`` SparseCore scatter-add.
  """
  b, t, h, d_nope = q_nope.shape
  s = c_kv.shape[1]
  d_rope = k_rope.shape[2]
  h_idx, d_idx = q_idx.shape[2], q_idx.shape[3]
  k_top = topk_indices.shape[2]
  subt_bwd = _select_subt_bwd(qb, h, seg)
  use_sc = (
      fwd_k.has_sparse_core() if use_sparse_core is None else use_sparse_core
  )
  use_bitonic = topk_is_sorted and (interpret or pltpu.is_tpu_device())
  use_fused_w = ((h_idx * qb) % 8 == 0) and (d_idx % 128 == 0)

  if _should_pack_batch(b, s, qb, for_bwd=True):
    t_flat, s_flat = b * t, b * s
    num_chunks = _resolve_num_chunks(
        t_flat,
        s_flat,
        qb,
        k_top,
        seg,
        d_nope,
        d_rope,
        for_bwd=True,
        d_idx=d_idx if use_fused_w else 0,
        max_unique_keys=s,
        aligned_split=aligned_split_bwd,
    )
    dqn, dqr, dckv, dkr, dqi, dki, dwi = _run_joint_kl_bwd_seq(
        q_nope.reshape(t_flat, h, d_nope),
        q_rope.reshape(t_flat, h, d_rope),
        c_kv.reshape(s_flat, d_nope),
        k_rope.reshape(s_flat, d_rope),
        q_idx.reshape(t_flat, h_idx, d_idx),
        k_idx.reshape(s_flat, d_idx),
        w_idx.reshape(t_flat, h_idx),
        _pack_batch_topk(topk_indices, s),
        lse_q.reshape(t_flat),
        o_latent.reshape(t_flat, h, d_nope),
        lse.reshape(t_flat, h),
        do_latent.reshape(t_flat, h, d_nope),
        scale=scale,
        kl_scale=kl_scale,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        subt_bwd=subt_bwd,
        use_sc=use_sc,
        use_sparse_core=use_sparse_core,
        use_bitonic=use_bitonic,
        max_unique_keys=s,
        scatter_key_tile=scatter_key_tile,
        bwd_mxu_fp8=bwd_mxu_fp8,
        aligned_split_bwd=aligned_split_bwd,
        interpret=interpret,
    )
    return (
        dqn.reshape(b, t, h, d_nope),
        dqr.reshape(b, t, h, d_rope),
        dckv.reshape(b, s, d_nope),
        dkr.reshape(b, s, d_rope),
        dqi.reshape(b, t, h_idx, d_idx),
        dki.reshape(b, s, d_idx),
        dwi.reshape(b, t, h_idx),
    )

  num_chunks = _resolve_num_chunks(
      t,
      s,
      qb,
      k_top,
      seg,
      d_nope,
      d_rope,
      for_bwd=True,
      d_idx=d_idx if use_fused_w else 0,
      aligned_split=aligned_split_bwd,
  )

  def _run_one(
      qn_i,
      qr_i,
      ckv_i,
      kr_i,
      qi_i,
      ki_i,
      wi_i,
      idx_i,
      lseq_i,
      o_i,
      lse_i,
      do_i,
      metas_i=None,
  ):
    return _run_joint_kl_bwd_seq(
        qn_i,
        qr_i,
        ckv_i,
        kr_i,
        qi_i,
        ki_i,
        wi_i,
        idx_i,
        lseq_i,
        o_i,
        lse_i,
        do_i,
        scale=scale,
        kl_scale=kl_scale,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        subt_bwd=subt_bwd,
        use_sc=use_sc,
        use_sparse_core=use_sparse_core,
        use_bitonic=use_bitonic,
        max_unique_keys=None,
        scatter_key_tile=scatter_key_tile,
        bwd_mxu_fp8=bwd_mxu_fp8,
        aligned_split_bwd=aligned_split_bwd,
        precomputed_metas=metas_i,
        interpret=interpret,
    )

  if b == 1:
    res = _run_one(
        q_nope[0],
        q_rope[0],
        c_kv[0],
        k_rope[0],
        q_idx[0],
        k_idx[0],
        w_idx[0],
        topk_indices[0],
        lse_q[0],
        o_latent[0],
        lse[0],
        do_latent[0],
    )
    return tuple(x[None] for x in res)

  # Run per-sequence inside lax.scan with lazy metadata construction so only
  # one sequence's UnionMeta, dq_mla, dl, and dki scratch buffers are live in
  # HBM at once while enabling SparseCore compaction (non-vmap).
  _, outs = lax.scan(
      lambda _, item: (None, _run_one(*item)),
      None,
      (
          q_nope,
          q_rope,
          c_kv,
          k_rope,
          q_idx,
          k_idx,
          w_idx,
          topk_indices,
          lse_q,
          o_latent,
          lse,
          do_latent,
      ),
  )
  return outs


# -----------------------------------------------------------------------------
# Zero-Union Block-Shared SparseMLA (U/K = 1.00x, zero-gather static meta,
# 2-pass in-VMEM exact per-token lse_q + KL backward).
# -----------------------------------------------------------------------------


def _resolve_block_shared_num_chunks(nb: int, k_pad: int, seg: int) -> int:
  """Selects chunk count keeping per-chunk cap <= 1024 segments."""
  segs_per_blk = k_pad // seg
  num_chunks = 1
  while (nb // num_chunks) * segs_per_blk > 1024 and (
      nb % (num_chunks * 2) == 0
  ):
    num_chunks *= 2
  return num_chunks


def _compute_block_shared_lse_q_xla(
    qi_i: jax.Array,       # [T, H_idx, D_idx]
    ki_i: jax.Array,       # [S, D_idx]
    wi_i: jax.Array,       # [T, H_idx]
    tb_i: jax.Array,       # [NB, K] int32
    q_pos_i: jax.Array,    # [T] int32
    q_seg_i: jax.Array,    # [T] int32
    k_pos_i: jax.Array | None,
    k_seg_i: jax.Array,    # [S] int32
    *,
    qb: int,
    k_pos_is_iota: bool,
) -> jax.Array:
  """Fallback per-token lse_q over K block-shared keys when K_pad > 4096."""
  t, h_idx, d_idx = qi_i.shape
  s = ki_i.shape[0]
  nb, _ = tb_i.shape
  valid_k = (tb_i >= 0) & (tb_i < s)
  safe_k = jnp.where(valid_k, tb_i, jnp.int32(0))
  k_gathered = ki_i[safe_k].astype(jnp.float32)  # [NB, K, D_idx]
  q_blk = qi_i.reshape(nb, qb, h_idx, d_idx).astype(jnp.float32)
  w_blk = wi_i.reshape(nb, qb, h_idx).astype(jnp.float32)
  logits = jnp.einsum("brhd,bkd->brhk", q_blk, k_gathered)
  scores = jnp.sum(
      jnp.maximum(logits, 0.0) * w_blk[..., None], axis=2
  )  # [NB, qb, K]
  qp = q_pos_i.astype(jnp.int32).reshape(nb, qb, 1)
  if k_pos_is_iota:
    ds = fwd_k.compute_doc_run_starts(k_seg_i, q_pos_i).reshape(nb, qb, 1)
    sel = (
        valid_k[:, None, :] & (tb_i[:, None, :] <= qp) & (tb_i[:, None, :] >= ds)
    )
  else:
    kp = safe_k if k_pos_i is None else k_pos_i[safe_k]
    ks = k_seg_i[safe_k]
    qs = q_seg_i.astype(jnp.int32).reshape(nb, qb, 1)
    sel = valid_k[:, None, :] & (kp[:, None, :] <= qp) & (ks[:, None, :] == qs)
  sc_m = jnp.where(sel, scores, jnp.float32(-jnp.inf))
  has_any = jnp.any(sel, axis=-1)
  rmax = jnp.max(sc_m, axis=-1, keepdims=True)
  rmax_s = jnp.where(has_any[..., None], rmax, jnp.float32(0.0))
  ex = jnp.where(sel, jnp.exp(jnp.where(sel, sc_m - rmax_s, 0.0)), 0.0)
  lse = jnp.where(
      has_any,
      rmax_s[..., 0] + jnp.log(jnp.where(has_any, jnp.sum(ex, axis=-1), 1.0)),
      jnp.float32(-jnp.inf),
  )
  return lse.reshape(t)


def sparse_mla_block_shared_fwd_jax(
    q_nope: jax.Array,       # [B, T, H, D_nope]
    q_rope: jax.Array,       # [B, T, H, D_rope]
    c_kv: jax.Array,         # [B, S, D_nope]
    k_rope: jax.Array,       # [B, S, D_rope]
    topk_block: jax.Array,   # [B, T // qb, K] int32 sorted ascending, -1 tail
    q_pos: jax.Array,        # [B, T] int32
    q_seg: jax.Array,        # [B, T] int32
    k_pos: jax.Array | None, # [B, S] int32 (None => canonical iota)
    k_seg: jax.Array,        # [B, S] int32
    scale: float,
    qb: int,
    seg: int,
    *,
    k_pos_is_iota: bool = True,
    use_sparse_core: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Zero-union Block-Shared SparseMLA forward returning ``(o_latent, lse)``."""
  b, t, h, d_nope = q_nope.shape
  s = c_kv.shape[1]
  d_rope = k_rope.shape[2]
  k_top = topk_block.shape[2]
  k_pad = fwd_k.align_up(k_top, seg)
  row_split = 2 if qb >= 2 and (qb * h // 2) % 8 == 0 else 1

  def _run_flat(
      qn_i, qr_i, ckv_i, kr_i, tb_i, qp_i, qs_i, kp_i, ks_i, ds_i, s_eff
  ):
    nb = tb_i.shape[0]
    num_chunks = _resolve_block_shared_num_chunks(nb, k_pad, seg)
    metas = fwd_k.build_block_shared_metas(
        tb_i,
        qp_i,
        qs_i,
        kp_i,
        ks_i,
        num_keys=s_eff,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        build_x_keys=False,
        k_pos_is_iota=k_pos_is_iota,
        doc_start_q=ds_i,
    )
    packed = fwd_k.pack_latent_padded(ckv_i, kr_i)
    qn_blk = qn_i.reshape(nb, qb * h, d_nope)
    qr_blk = qr_i.reshape(nb, qb * h, d_rope)
    nb_c = nb // num_chunks
    o_buf: jax.Array | None = None
    lse_buf: jax.Array | None = None
    free_stage: dict[int, jax.Array] = {}
    inflight = 2
    stage_slots = len(metas) > inflight
    for ci, m in enumerate(metas):
      slot = (
          free_stage.pop(ci - inflight)
          if stage_slots and ci >= inflight
          else None
      )
      staged = fwd_k.stage_latent_rows(
          packed,
          m.x_rows,
          m.num_seg * seg,
          out=slot,
          use_sparse_core=use_sparse_core,
      )
      prev = None if (o_buf is None or lse_buf is None) else (o_buf, lse_buf)
      if not interpret and k_pad <= 4096 and (qb * h) % 8 == 0:
        res = fwd_k.fwd_staged_block_shared(
            qn_blk,
            staged,
            m,
            d_nope=d_nope,
            d_rope=d_rope,
            q_rope=qr_blk,
            sm_scale=float(scale),
            blk_off=ci * nb_c,
            prev=prev,
            pass_staged=stage_slots,
            interpret=interpret,
        )
      else:
        res = fwd_k.fwd_staged(
            qn_blk,
            staged,
            m,
            d_nope=d_nope,
            d_rope=d_rope,
            q_rope=qr_blk,
            sm_scale=float(scale),
            row_split=row_split,
            blocked=True,
            blk_off=ci * nb_c,
            prev=prev,
            pass_staged=stage_slots,
            interpret=interpret,
        )
      if stage_slots:
        o_buf, lse_buf, free_stage[ci] = res
      else:
        o_buf, lse_buf = res
    assert o_buf is not None and lse_buf is not None
    return (
        o_buf.reshape(qn_i.shape[0], h, d_nope),
        lse_buf[..., 0].reshape(qn_i.shape[0], h),
    )

  if k_pos_is_iota and _should_pack_batch(b, s, qb, for_bwd=False):
    ds_all = jax.vmap(fwd_k.compute_doc_run_starts)(k_seg, q_pos)  # [B, T]
    b_off = (jnp.arange(b, dtype=jnp.int32) * jnp.int32(s))[:, None, None]
    valid = (topk_block >= 0) & (topk_block < s)
    tb_flat = jnp.where(valid, topk_block + b_off, jnp.int32(-1)).reshape(
        b * (t // qb), k_top
    )
    qp_flat = (q_pos.astype(jnp.int32) + b_off[:, :, 0]).reshape(b * t)
    ds_flat = (ds_all + b_off[:, :, 0]).reshape(b * t)
    o_f, l_f = _run_flat(
        q_nope.reshape(b * t, h, d_nope),
        q_rope.reshape(b * t, h, d_rope),
        c_kv.reshape(b * s, d_nope),
        k_rope.reshape(b * s, d_rope),
        tb_flat,
        qp_flat,
        q_seg.reshape(b * t),
        None,
        k_seg.reshape(b * s),
        ds_flat,
        b * s,
    )
    return o_f.reshape(b, t, h, d_nope), l_f.reshape(b, t, h)

  if b == 1:
    kp0 = None if k_pos is None else k_pos[0]
    o0, l0 = _run_flat(
        q_nope[0],
        q_rope[0],
        c_kv[0],
        k_rope[0],
        topk_block[0],
        q_pos[0],
        q_seg[0],
        kp0,
        k_seg[0],
        None,
        s,
    )
    return o0[None], l0[None]

  kp_scan = (
      jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
      if k_pos is None
      else k_pos
  )
  _, (os_, ls_) = lax.scan(
      lambda _, item: (None, _run_flat(*item, None, s)),
      None,
      (q_nope, q_rope, c_kv, k_rope, topk_block, q_pos, q_seg, kp_scan, k_seg),
  )
  return os_, ls_


def sparse_mla_block_shared_bwd_jax(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    topk_block: jax.Array,
    q_pos: jax.Array,
    q_seg: jax.Array,
    k_pos: jax.Array | None,
    k_seg: jax.Array,
    o_latent: jax.Array,
    lse: jax.Array,
    do_latent: jax.Array,
    scale: float,
    qb: int,
    seg: int,
    *,
    k_pos_is_iota: bool = True,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    use_sparse_core: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Zero-union Block-Shared SparseMLA backward only (kl_scale == 0)."""
  b, t, h, _ = q_nope.shape
  s = c_kv.shape[1]
  k_top = topk_block.shape[2]
  k_pad = fwd_k.align_up(k_top, seg)
  nb = t // qb
  num_chunks = _resolve_block_shared_num_chunks(nb, k_pad, seg)
  subt_bwd = _select_subt_bwd(qb, h, seg)
  use_sc = (
      fwd_k.has_sparse_core() if use_sparse_core is None else use_sparse_core
  )
  eff_scatter_key_tile = _resolve_scatter_key_tile(s, use_sc, scatter_key_tile)

  def _build_tm(tb_i, qp_i, qs_i, kp_i, ks_i):
    metas = fwd_k.build_block_shared_metas(
        tb_i,
        qp_i,
        qs_i,
        None if k_pos_is_iota else kp_i,
        ks_i,
        num_keys=s,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        build_x_keys=use_sc,
        k_pos_is_iota=k_pos_is_iota,
    )
    if use_sc:
      metas = vjp_k.attach_bwd_meta(metas, s, key_tile=eff_scatter_key_tile)
    cap = metas[0].num_seg_cap
    return fwd_k.TrainingMeta(
        metas=metas,
        overflow=jnp.zeros((num_chunks,), dtype=jnp.bool_),
        max_needed=jnp.asarray(cap, dtype=jnp.int32),
        cap=cap,
    )

  def _run_one(qn_i, qr_i, ckv_i, kr_i, o_i, lse_i, do_i, tm_i):
    dummy_idx = jnp.zeros((t, 1), dtype=jnp.int32)
    dqn, dqr, dckv, dkr, _ = vjp_k.sparse_mla_bwd_single(
        qn_i,
        ckv_i,
        kr_i,
        dummy_idx,
        o_i,
        lse_i,
        do_i,
        q_rope=qr_i,
        sm_scale=float(scale),
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        cap=tm_i.cap,
        subt_bwd=subt_bwd,
        scatter_key_tile=eff_scatter_key_tile,
        use_sparse_core=use_sparse_core,
        bwd_mxu_fp8=bwd_mxu_fp8,
        meta=tm_i,
        interpret=interpret,
    )
    assert dqr is not None and dkr is not None
    return dqn, dqr, dckv, dkr

  kp_arr = (
      jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
      if k_pos is None
      else k_pos
  )
  if b == 1:
    tm0 = _build_tm(topk_block[0], q_pos[0], q_seg[0], kp_arr[0], k_seg[0])
    res = _run_one(
        q_nope[0],
        q_rope[0],
        c_kv[0],
        k_rope[0],
        o_latent[0],
        lse[0],
        do_latent[0],
        tm0,
    )
    return tuple(x[None] for x in res)

  batched_tm = jax.vmap(_build_tm)(topk_block, q_pos, q_seg, kp_arr, k_seg)
  _, (dqn, dqr, dckv, dkr) = lax.scan(
      lambda _, item: (None, _run_one(*item)),
      None,
      (q_nope, q_rope, c_kv, k_rope, o_latent, lse, do_latent, batched_tm),
  )
  return dqn, dqr, dckv, dkr


def _run_block_shared_joint_kl_bwd_seq(
    qn_i: jax.Array,
    qr_i: jax.Array,
    ckv_i: jax.Array,
    kr_i: jax.Array,
    qi_i: jax.Array,
    ki_i: jax.Array,
    wi_i: jax.Array,
    tb_i: jax.Array,
    q_pos_i: jax.Array,
    q_seg_i: jax.Array,
    k_pos_i: jax.Array | None,
    k_seg_i: jax.Array,
    o_i: jax.Array,
    lse_i: jax.Array,
    do_i: jax.Array,
    *,
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    num_chunks: int,
    subt_bwd: int,
    use_sc: bool,
    use_sparse_core: bool | None,
    k_pos_is_iota: bool,
    precomputed_metas: tuple[Any, ...],
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    interpret: bool,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  """Single-sequence Block-Shared SparseMLA + 2-pass in-VMEM KL backward."""
  t, h, d_nope = qn_i.shape
  s = ckv_i.shape[0]
  d_rope = kr_i.shape[1]
  h_idx, d_idx = qi_i.shape[1], qi_i.shape[2]
  d_tot = d_nope + d_rope
  dlw = vjp_k.dl_row_width(d_nope, d_rope)
  nb = t // qb
  nb_c = nb // num_chunks
  m_rows = qb * h
  k_pad = fwd_k.align_up(tb_i.shape[1], seg)

  use_2pass_vmem = (
      k_pad <= 4096 and ((qb * h_idx) % 8 == 0) and (d_idx % 128 == 0)
  )
  if not use_2pass_vmem:
    lseq_i = _compute_block_shared_lse_q_xla(
        qi_i,
        ki_i,
        wi_i,
        tb_i,
        q_pos_i,
        q_seg_i,
        k_pos_i,
        k_seg_i,
        qb=qb,
        k_pos_is_iota=k_pos_is_iota,
    )
    return _run_joint_kl_bwd_seq(
        qn_i,
        qr_i,
        ckv_i,
        kr_i,
        qi_i,
        ki_i,
        wi_i,
        jnp.zeros((t, 1), dtype=jnp.int32),
        lseq_i,
        o_i,
        lse_i,
        do_i,
        scale=scale,
        kl_scale=kl_scale,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        subt_bwd=subt_bwd,
        use_sc=use_sc,
        use_sparse_core=use_sparse_core,
        use_bitonic=False,
        max_unique_keys=None,
        scatter_key_tile=scatter_key_tile,
        bwd_mxu_fp8=bwd_mxu_fp8,
        precomputed_metas=precomputed_metas,
        interpret=interpret,
    )

  eff_scatter_key_tile = _resolve_scatter_key_tile(s, use_sc, scatter_key_tile)
  if use_sc:
    _, ncores, _ = vjp_k._sc_geometry()  # pylint: disable=protected-access
    s_pad = fwd_k.align_up(s, eff_scatter_key_tile * ncores)
  else:
    s_pad = s

  qn_blk = qn_i.reshape(nb, m_rows, d_nope)
  qr_blk = qr_i.reshape(nb, m_rows, d_rope)
  do_blk = do_i.reshape(nb, m_rows, d_nope).astype(jnp.bfloat16)
  lse_blk = lse_i.reshape(nb, m_rows, 1).astype(jnp.float32)
  delta_blk = jnp.sum(
      do_i.astype(jnp.float32) * o_i.astype(jnp.float32), axis=-1
  ).reshape(nb, m_rows, 1)
  q_idx_qm = qi_i.reshape(nb, qb * h_idx, d_idx)
  w_idx_qm = wi_i.astype(jnp.float32).reshape(nb, qb * h_idx, 1)
  packed_joint = fwd_k.pack_latent_with_indexer_padded(ckv_i, kr_i, ki_i)

  inflight = 2
  stage_slots = len(precomputed_metas) > inflight
  free_stage: dict[int, jax.Array] = {}
  dq_mla_full: tuple[jax.Array, jax.Array] | None = None
  dq_idx_full: jax.Array | None = None
  dw_idx_full: jax.Array | None = None
  dq_tok: jax.Array | None = None
  dkv_tok: jax.Array | None = None
  dk_idx_tok: jax.Array | None = None
  dkv_hist: list[jax.Array] = []
  dki_batch: list[tuple[jax.Array, jax.Array, jax.Array]] = []

  if use_sc:
    load_slots_mla = vjp_k.default_scatter_load_slots(
        dlw, key_tile=eff_scatter_key_tile, rows_per_desc=16
    )
    load_slots_idx = vjp_k.default_scatter_load_slots(
        d_idx, key_tile=eff_scatter_key_tile, rows_per_desc=16
    )
    dkv_acc: jax.Array | None = jnp.zeros((s_pad, dlw), dtype=jnp.float32)
    dk_idx_acc: jax.Array | None = jnp.zeros((s_pad, d_idx), dtype=jnp.float32)
  else:
    load_slots_mla = 4
    load_slots_idx = 4
    dkv_acc = None
    dk_idx_acc = None

  for ci, chunk_meta in enumerate(precomputed_metas):
    blk_off = ci * nb_c
    rows_idx = chunk_meta.x_rows
    if inflight > 0 and ci >= inflight + 1 and dkv_hist:
      rows_idx = vjp_k.after(rows_idx, dkv_hist[ci - inflight - 1])
    slot = (
        free_stage.pop(ci - inflight)
        if stage_slots and ci >= inflight
        else None
    )
    staged_joint = fwd_k.stage_latent_rows(
        packed_joint,
        rows_idx,
        chunk_meta.num_seg * seg,
        out=slot,
        use_sparse_core=use_sparse_core,
    )
    prev_all = (
        None
        if dq_mla_full is None
        else (dq_mla_full[0], dq_mla_full[1], dq_idx_full, dw_idx_full)
    )
    bwd_res = vjp_k.bwd_staged_block_shared_joint_kl(
        qn_blk,
        qr_blk,
        staged_joint,
        chunk_meta,
        lse_blk,
        delta_blk,
        do_blk,
        q_idx_qm,
        w_idx_qm,
        d_nope=d_nope,
        d_rope=d_rope,
        h_idx=h_idx,
        d_idx=d_idx,
        sm_scale=float(scale),
        kl_scale=float(kl_scale),
        subt=subt_bwd,
        blk_off=blk_off,
        prev=prev_all,
        dep=dq_tok,
        pass_staged=stage_slots,
        bwd_mxu_fp8=bwd_mxu_fp8,
        interpret=interpret,
    )
    if stage_slots:
      (
          dq_mla_full,
          dl_i,
          dq_idx_full,
          dw_idx_full,
          dk_idx_part,
          free_stage[ci],
      ) = bwd_res
    else:
      dq_mla_full, dl_i, dq_idx_full, dw_idx_full, dk_idx_part = bwd_res
    dq_tok = dq_mla_full[0][blk_off : blk_off + 1, :1, :1]

    keys_i = vjp_k.scatter_rows(chunk_meta, s)
    if use_sc:
      assert dkv_acc is not None and dk_idx_acc is not None
      assert chunk_meta.x_ranges_fine is not None
      dkv_acc = vjp_k.sc_scatter_add_det_inplace(
          [dl_i],
          [keys_i],
          [chunk_meta.x_ranges_fine],
          dkv_acc,
          key_tile=eff_scatter_key_tile,
          rows_per_desc=16,
          load_slots=load_slots_mla,
          deps=() if dkv_tok is None else (dkv_tok,),
          fence=True,
      )
      dkv_tok = dkv_acc[:1, :1]
      dkv_hist.append(dkv_tok)
      dki_batch.append((dk_idx_part, keys_i, chunk_meta.x_ranges_fine))
      if (
          len(dki_batch) >= _DK_IDX_SCATTER_BATCH
          or ci == len(precomputed_metas) - 1
      ):
        dk_idx_acc = vjp_k.sc_scatter_add_det_inplace(
            [p[0] for p in dki_batch],
            [p[1] for p in dki_batch],
            [p[2] for p in dki_batch],
            dk_idx_acc,
            key_tile=eff_scatter_key_tile,
            rows_per_desc=16,
            load_slots=load_slots_idx,
            deps=() if dk_idx_tok is None else (dk_idx_tok,),
            fence=True,
        )
        dk_idx_tok = dk_idx_acc[:1, :1]
        dki_batch.clear()
    else:
      dkv_chunk = vjp_k.reduce_dl_xla(dl_i, keys_i, chunk_meta, s, d_tot)
      dkv_acc = dkv_chunk if dkv_acc is None else (dkv_acc + dkv_chunk)
      dki_chunk = vjp_k.reduce_dl_xla(
          dk_idx_part, keys_i, chunk_meta, s, d_idx
      )
      dk_idx_acc = (
          dki_chunk if dk_idx_acc is None else (dk_idx_acc + dki_chunk)
      )

  assert dq_mla_full is not None and dkv_acc is not None
  assert dq_idx_full is not None and dw_idx_full is not None
  assert dk_idx_acc is not None
  return (
      dq_mla_full[0].reshape(t, h, d_nope),
      dq_mla_full[1].reshape(t, h, d_rope),
      dkv_acc[:s, :d_nope].astype(ckv_i.dtype),
      dkv_acc[:s, d_nope:d_tot].astype(kr_i.dtype),
      dq_idx_full.reshape(t, h_idx, d_idx),
      dk_idx_acc[:s, :d_idx].astype(ki_i.dtype),
      dw_idx_full.reshape(t, h_idx).astype(wi_i.dtype),
  )


def sparse_mla_block_shared_joint_kl_bwd_jax(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    topk_block: jax.Array,
    q_pos: jax.Array,
    q_seg: jax.Array,
    k_pos: jax.Array | None,
    k_seg: jax.Array,
    o_latent: jax.Array,
    lse: jax.Array,
    do_latent: jax.Array,
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    *,
    k_pos_is_iota: bool = True,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    use_sparse_core: bool | None = None,
    interpret: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  """Zero-union Block-Shared SparseMLA + 2-pass in-VMEM KL backward."""
  b, t, h, _ = q_nope.shape
  s = c_kv.shape[1]
  k_pad = fwd_k.align_up(topk_block.shape[2], seg)
  nb = t // qb
  num_chunks = _resolve_block_shared_num_chunks(nb, k_pad, seg)
  subt_bwd = _select_subt_bwd(qb, h, seg)
  use_sc = (
      fwd_k.has_sparse_core() if use_sparse_core is None else use_sparse_core
  )
  eff_scatter_key_tile = _resolve_scatter_key_tile(s, use_sc, scatter_key_tile)

  def _build_ms(tb_i, qp_i, qs_i, kp_i, ks_i):
    ms = fwd_k.build_block_shared_metas(
        tb_i,
        qp_i,
        qs_i,
        None if k_pos_is_iota else kp_i,
        ks_i,
        num_keys=s,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        build_x_keys=use_sc,
        k_pos_is_iota=k_pos_is_iota,
    )
    if use_sc:
      return vjp_k.attach_bwd_meta(ms, s, key_tile=eff_scatter_key_tile)
    return ms

  kp_arr = (
      jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
      if k_pos is None
      else k_pos
  )

  def _run_one(
      qn_i,
      qr_i,
      ckv_i,
      kr_i,
      qi_i,
      ki_i,
      wi_i,
      tb_i,
      qp_i,
      qs_i,
      kp_i,
      ks_i,
      o_i,
      lse_i,
      do_i,
      ms_i,
  ):
    return _run_block_shared_joint_kl_bwd_seq(
        qn_i,
        qr_i,
        ckv_i,
        kr_i,
        qi_i,
        ki_i,
        wi_i,
        tb_i,
        qp_i,
        qs_i,
        None if k_pos_is_iota else kp_i,
        ks_i,
        o_i,
        lse_i,
        do_i,
        scale=scale,
        kl_scale=kl_scale,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        subt_bwd=subt_bwd,
        use_sc=use_sc,
        use_sparse_core=use_sparse_core,
        k_pos_is_iota=k_pos_is_iota,
        precomputed_metas=ms_i,
        scatter_key_tile=eff_scatter_key_tile,
        bwd_mxu_fp8=bwd_mxu_fp8,
        interpret=interpret,
    )

  if b == 1:
    ms0 = _build_ms(topk_block[0], q_pos[0], q_seg[0], kp_arr[0], k_seg[0])
    res = _run_one(
        q_nope[0],
        q_rope[0],
        c_kv[0],
        k_rope[0],
        q_idx[0],
        k_idx[0],
        w_idx[0],
        topk_block[0],
        q_pos[0],
        q_seg[0],
        kp_arr[0],
        k_seg[0],
        o_latent[0],
        lse[0],
        do_latent[0],
        ms0,
    )
    return tuple(x[None] for x in res)

  batched_ms = jax.vmap(_build_ms)(topk_block, q_pos, q_seg, kp_arr, k_seg)

  d_nope = q_nope.shape[3]
  d_rope = k_rope.shape[2]
  h_idx, d_idx = q_idx.shape[2], q_idx.shape[3]
  use_2pass_vmem = (
      k_pad <= 4096 and ((qb * h_idx) % 8 == 0) and (d_idx % 128 == 0)
  )
  if b <= 16 and use_2pass_vmem:
    d_tot = d_nope + d_rope
    dlw = vjp_k.dl_row_width(d_nope, d_rope)
    nb_c = nb // num_chunks
    m_rows = qb * h
    if use_sc:
      _, ncores, _ = vjp_k._sc_geometry()  # pylint: disable=protected-access
      s_pad = fwd_k.align_up(s, eff_scatter_key_tile * ncores)
      load_slots_mla = vjp_k.default_scatter_load_slots(
          dlw, key_tile=eff_scatter_key_tile, rows_per_desc=16
      )
      load_slots_idx = vjp_k.default_scatter_load_slots(
          d_idx, key_tile=eff_scatter_key_tile, rows_per_desc=16
      )
    else:
      s_pad = s
      load_slots_mla = 4
      load_slots_idx = 4

    qn_all = q_nope.reshape(b * nb, m_rows, d_nope)
    qr_all = q_rope.reshape(b * nb, m_rows, d_rope)
    do_all = do_latent.reshape(b * nb, m_rows, d_nope).astype(jnp.bfloat16)
    lse_all = lse.reshape(b * nb, m_rows, 1).astype(jnp.float32)
    delta_all = jnp.sum(
        do_latent.astype(jnp.float32) * o_latent.astype(jnp.float32), axis=-1
    ).reshape(b * nb, m_rows, 1)
    q_idx_all = q_idx.reshape(b * nb, qb * h_idx, d_idx)
    w_idx_all = w_idx.astype(jnp.float32).reshape(b * nb, qb * h_idx, 1)
    packed_all = fwd_k.pack_latent_with_indexer_padded(
        c_kv.reshape(b * s, d_nope),
        k_rope.reshape(b * s, d_rope),
        k_idx.reshape(b * s, d_idx),
    ).reshape(b, s, -1)

    inflight = 2
    total_steps = b * num_chunks
    stage_slots = total_steps > inflight
    free_stage: dict[int, jax.Array] = {}
    dq_mla_full: tuple[jax.Array, jax.Array] | None = None
    dq_idx_full: jax.Array | None = None
    dw_idx_full: jax.Array | None = None
    dq_tok: jax.Array | None = None
    dkv_tok: jax.Array | None = None
    dk_idx_tok: jax.Array | None = None
    dkv_hist: list[jax.Array] = []
    dckv_list: list[jax.Array] = []
    dkr_list: list[jax.Array] = []
    dki_list: list[jax.Array] = []

    for bi in range(b):
      packed_b = packed_all[bi]
      dkv_acc: jax.Array | None = (
          jnp.zeros((s_pad, dlw), dtype=jnp.float32) if use_sc else None
      )
      dk_idx_acc: jax.Array | None = (
          jnp.zeros((s_pad, d_idx), dtype=jnp.float32) if use_sc else None
      )
      dki_batch: list[tuple[jax.Array, jax.Array, jax.Array]] = []
      for ci in range(num_chunks):
        step_idx = bi * num_chunks + ci
        chunk_meta = jax.tree.map(lambda x, _bi=bi: x[_bi], batched_ms[ci])
        blk_off = bi * nb + ci * nb_c
        rows_idx = chunk_meta.x_rows
        if inflight > 0 and step_idx >= inflight + 1 and dkv_hist:
          rows_idx = vjp_k.after(rows_idx, dkv_hist[step_idx - inflight - 1])
        slot = (
            free_stage.pop(step_idx - inflight)
            if stage_slots and step_idx >= inflight
            else None
        )
        staged_joint = fwd_k.stage_latent_rows(
            packed_b,
            rows_idx,
            chunk_meta.num_seg * seg,
            out=slot,
            use_sparse_core=use_sparse_core,
        )
        prev_all = (
            None
            if dq_mla_full is None
            else (dq_mla_full[0], dq_mla_full[1], dq_idx_full, dw_idx_full)
        )
        bwd_res = vjp_k.bwd_staged_block_shared_joint_kl(
            qn_all,
            qr_all,
            staged_joint,
            chunk_meta,
            lse_all,
            delta_all,
            do_all,
            q_idx_all,
            w_idx_all,
            d_nope=d_nope,
            d_rope=d_rope,
            h_idx=h_idx,
            d_idx=d_idx,
            sm_scale=float(scale),
            kl_scale=float(kl_scale),
            subt=subt_bwd,
            blk_off=blk_off,
            prev=prev_all,
            dep=dq_tok,
            pass_staged=stage_slots,
            bwd_mxu_fp8=bwd_mxu_fp8,
            interpret=interpret,
        )
        if stage_slots:
          (
              dq_mla_full,
              dl_i,
              dq_idx_full,
              dw_idx_full,
              dk_idx_part,
              free_stage[step_idx],
          ) = bwd_res
        else:
          dq_mla_full, dl_i, dq_idx_full, dw_idx_full, dk_idx_part = bwd_res
        dq_tok = dq_mla_full[0][blk_off : blk_off + 1, :1, :1]

        keys_i = vjp_k.scatter_rows(chunk_meta, s)
        if use_sc:
          assert dkv_acc is not None and dk_idx_acc is not None
          assert chunk_meta.x_ranges_fine is not None
          dkv_acc = vjp_k.sc_scatter_add_det_inplace(
              [dl_i],
              [keys_i],
              [chunk_meta.x_ranges_fine],
              dkv_acc,
              key_tile=eff_scatter_key_tile,
              rows_per_desc=16,
              load_slots=load_slots_mla,
              deps=() if dkv_tok is None else (dkv_tok,),
              fence=True,
          )
          dkv_tok = dkv_acc[:1, :1]
          dkv_hist.append(dkv_tok)
          dki_batch.append((dk_idx_part, keys_i, chunk_meta.x_ranges_fine))
          if (
              len(dki_batch) >= _DK_IDX_SCATTER_BATCH
              or ci == num_chunks - 1
          ):
            dk_idx_acc = vjp_k.sc_scatter_add_det_inplace(
                [p[0] for p in dki_batch],
                [p[1] for p in dki_batch],
                [p[2] for p in dki_batch],
                dk_idx_acc,
                key_tile=eff_scatter_key_tile,
                rows_per_desc=16,
                load_slots=load_slots_idx,
                deps=() if dk_idx_tok is None else (dk_idx_tok,),
                fence=True,
            )
            dk_idx_tok = dk_idx_acc[:1, :1]
            dki_batch.clear()
        else:
          dkv_chunk = vjp_k.reduce_dl_xla(dl_i, keys_i, chunk_meta, s, d_tot)
          dkv_acc = dkv_chunk if dkv_acc is None else (dkv_acc + dkv_chunk)
          dki_chunk = vjp_k.reduce_dl_xla(
              dk_idx_part, keys_i, chunk_meta, s, d_idx
          )
          dk_idx_acc = (
              dki_chunk if dk_idx_acc is None else (dk_idx_acc + dki_chunk)
          )
      assert dkv_acc is not None and dk_idx_acc is not None
      dckv_list.append(dkv_acc[:s, :d_nope].astype(c_kv.dtype))
      dkr_list.append(dkv_acc[:s, d_nope:d_tot].astype(k_rope.dtype))
      dki_list.append(dk_idx_acc[:s, :d_idx].astype(k_idx.dtype))

    assert dq_mla_full is not None
    assert dq_idx_full is not None and dw_idx_full is not None
    return (
        dq_mla_full[0].reshape(b, t, h, d_nope),
        dq_mla_full[1].reshape(b, t, h, d_rope),
        jnp.stack(dckv_list, axis=0),
        jnp.stack(dkr_list, axis=0),
        dq_idx_full.reshape(b, t, h_idx, d_idx),
        jnp.stack(dki_list, axis=0),
        dw_idx_full.reshape(b, t, h_idx).astype(w_idx.dtype),
    )

  _, outs = lax.scan(
      lambda _, item: (None, _run_one(*item)),
      None,
      (
          q_nope,
          q_rope,
          c_kv,
          k_rope,
          q_idx,
          k_idx,
          w_idx,
          topk_block,
          q_pos,
          q_seg,
          kp_arr,
          k_seg,
          o_latent,
          lse,
          do_latent,
          batched_ms,
      ),
  )
  return outs


# -----------------------------------------------------------------------------
# Fused SparseMLA + w_uv Projection with e4m3 Saved Output (Zero-Remat).
# Eliminates both the full-sequence [B, T, H, 512] o_latent HBM allocation and
# backward forward-replay (3-op split matching mla_attention.py).
# -----------------------------------------------------------------------------


def _project_do_to_latent(
    do_bshd_c: jax.Array, w_uv_bf16: jax.Array
) -> jax.Array:
  """Projects ``do_bshd_c [T_c, H, D_v]`` -> ``do_latent_c [T_c, H, D_nope]`` bf16.

  Uses explicit ``lax.dot_general`` (BF16 operands, FP32 accumulation) so both
  TPU MXU and XLA:CPU interpret paths lower cleanly without triggering XLA:CPU's
  eager ``DotThunk`` BF16->F32 rejection on transposed einsums.
  """
  do_htc = lax.dot_general(
      do_bshd_c,
      w_uv_bf16,
      (((2,), (1,)), ((1,), (0,))),
      preferred_element_type=jnp.float32,
  )
  return jnp.swapaxes(do_htc, 0, 1).astype(jnp.bfloat16)


def sparse_mla_absorbed_wuv_fwd_fp8_jax(
    q_nope: jax.Array,        # [B, T, H, D_nope] bf16
    q_rope: jax.Array,        # [B, T, H, D_rope] bf16
    c_kv: jax.Array,          # [B, S, D_nope] bf16
    k_rope: jax.Array,        # [B, S, D_rope] bf16
    w_uv: jax.Array,          # [H, D_v, D_nope] bf16
    topk_indices: jax.Array,  # [B, T, K] int32 (sorted ascending, -1 tail)
    scale: float,
    qb: int,
    seg: int,
    *,
    q_rope_cos: jax.Array | None = None,
    q_rope_sin: jax.Array | None = None,
    topk_is_sorted: bool = True,
    use_sparse_core: bool | None = None,
    save_bf16: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
  """Chunked Exact SparseMLA + fused ``w_uv`` (+ e4m3 quant or pure BF16) forward.

  Returns ``(o_q_i8 [B, T, H * D_v] int8, o_scale [B, T, H, 1] f32, lse [B, T, H] f32)``
  when ``save_bf16=False``, or ``(o_bf16 [B, T, H * D_v] bf16, lse [B, T, H] f32)``
  when ``save_bf16=True``.
  """
  if (q_rope_cos is None) != (q_rope_sin is None):
    raise ValueError(
        "q_rope_cos and q_rope_sin must both be provided or both None."
    )
  b, t, h, d_nope = q_nope.shape
  s = c_kv.shape[1]
  d_rope = k_rope.shape[2]
  d_v = w_uv.shape[1]
  k_top = topk_indices.shape[2]
  if (qb * h) % 8 != 0:
    raise ValueError(
        f"save_output_fp8/bf16 requires (qb * H) % 8 == 0, got qb={qb}, H={h}."
    )
  row_split = 2 if qb >= 2 and (qb * h // 2) % 8 == 0 else 1
  use_bitonic = topk_is_sorted and (interpret or pltpu.is_tpu_device())
  qfn = None if save_bf16 else quantize_output_bshd

  if _should_pack_batch(b, s, qb):
    t_flat, s_flat = b * t, b * s
    num_chunks = _resolve_num_chunks(
        t_flat,
        s_flat,
        qb,
        k_top,
        seg,
        d_nope,
        d_rope,
        for_bwd=False,
        max_unique_keys=s,
    )
    res_f = fwd_k.sparse_mla_fwd_single_wuv_fp8(
        q_nope.reshape(t_flat, h, d_nope),
        c_kv.reshape(s_flat, d_nope),
        k_rope.reshape(s_flat, d_rope),
        _pack_batch_topk(topk_indices, s),
        w_uv,
        qfn,
        q_rope=q_rope.reshape(t_flat, h, d_rope),
        q_rope_cos=None
        if q_rope_cos is None
        else q_rope_cos.reshape(t_flat, d_rope),
        q_rope_sin=None
        if q_rope_sin is None
        else q_rope_sin.reshape(t_flat, d_rope),
        sm_scale=float(scale),
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        row_split=row_split,
        use_bitonic_meta=use_bitonic,
        use_sc_compact=_should_use_sc_compact(
            t_flat, use_sparse_core=use_sparse_core, interpret=interpret
        ),
        use_sparse_core=use_sparse_core,
        max_unique_keys=s,
        interpret=interpret,
    )
    if save_bf16:
      o_bf16_f, lse_f = res_f  # type: ignore[misc]
      return (o_bf16_f.reshape(b, t, h * d_v), lse_f.reshape(b, t, h))
    o_q_f, o_sc_f, lse_f = res_f
    return (
        o_q_f.reshape(b, t, h * d_v),
        o_sc_f.reshape(b, t, h, 1),
        lse_f.reshape(b, t, h),
    )

  num_chunks = _resolve_num_chunks(
      t, s, qb, k_top, seg, d_nope, d_rope, for_bwd=False
  )
  sc_compact_seq = _should_use_sc_compact(
      t, use_sparse_core=use_sparse_core, interpret=interpret
  )

  def _run_seq(qn_i, qr_i, ckv_i, kr_i, idx_i, qcos_i=None, qsin_i=None):
    return fwd_k.sparse_mla_fwd_single_wuv_fp8(
        qn_i,
        ckv_i,
        kr_i,
        idx_i,
        w_uv,
        qfn,
        q_rope=qr_i,
        q_rope_cos=qcos_i,
        q_rope_sin=qsin_i,
        sm_scale=float(scale),
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        row_split=row_split,
        use_bitonic_meta=use_bitonic,
        use_sc_compact=sc_compact_seq,
        use_sparse_core=use_sparse_core,
        interpret=interpret,
    )

  if b == 1:
    res0 = _run_seq(
        q_nope[0],
        q_rope[0],
        c_kv[0],
        k_rope[0],
        topk_indices[0],
        None if q_rope_cos is None else q_rope_cos[0],
        None if q_rope_sin is None else q_rope_sin[0],
    )
    if save_bf16:
      o0, lse0 = res0  # type: ignore[misc]
      return o0[None], lse0[None]
    oq0, osc0, lse0 = res0
    return oq0[None], osc0[None], lse0[None]

  if q_rope_cos is None:
    _, scanned = lax.scan(
        lambda _, item: (None, _run_seq(*item)),
        None,
        (q_nope, q_rope, c_kv, k_rope, topk_indices),
    )
  else:
    assert q_rope_sin is not None
    _, scanned = lax.scan(
        lambda _, item: (None, _run_seq(*item)),
        None,
        (q_nope, q_rope, c_kv, k_rope, topk_indices, q_rope_cos, q_rope_sin),
    )
  return scanned


def _delta_from_saved_output(
    o_saved: jax.Array,
    o_scale: jax.Array | None,
    do_flat: jax.Array,
    out_dtype: Any,
    *,
    h: int,
    d_v: int,
    use_pallas: bool,
    interpret: bool = False,
) -> jax.Array:
  """Computes per-token/head ``delta = sum(O * dO)`` from BF16 or FP8 ``O``."""
  if o_scale is None:
    return delta_from_bf16_output_bshd(
        o_saved,
        do_flat,
        h=h,
        d_v=d_v,
        use_pallas=use_pallas,
        interpret=interpret,
    )
  return delta_from_fp8_output_bshd(
      o_saved,
      o_scale,
      do_flat,
      out_dtype,
      use_pallas=use_pallas,
      interpret=interpret,
  )


def _run_joint_kl_wuv_bwd_seq(
    qn_i: jax.Array,
    qr_i: jax.Array,
    ckv_i: jax.Array,
    kr_i: jax.Array,
    w_uv: jax.Array,
    qi_i: jax.Array | None,
    ki_i: jax.Array | None,
    wi_i: jax.Array | None,
    idx_i: jax.Array,
    lseq_i: jax.Array | None,
    o_q_i: jax.Array,              # [T, H * D_v] int8 or bf16
    o_scale_i: jax.Array | None,   # [T, H, 1] f32 (None for pure BF16)
    lse_i: jax.Array,       # [T, H] f32
    do_flat_i: jax.Array,   # [T, H * D_v]
    *,
    scale: float,
    kl_scale: float,
    with_kl: bool,
    qb: int,
    seg: int,
    num_chunks: int,
    subt_bwd: int,
    use_sc: bool,
    use_sparse_core: bool | None,
    use_bitonic: bool,
    max_unique_keys: int | None,
    precomputed_metas: tuple[Any, ...] | None = None,
    q_rope_cos: jax.Array | None = None,
    q_rope_sin: jax.Array | None = None,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    aligned_split_bwd: bool = False,
    interpret: bool,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
]:
  """Single-sequence (or batch-packed) Exact SparseMLA + fused ``w_uv`` bwd."""
  t, h, d_nope = qn_i.shape
  s = ckv_i.shape[0]
  d_rope = kr_i.shape[1]
  d_v = w_uv.shape[1]
  h_idx = qi_i.shape[1] if (with_kl and qi_i is not None) else 0
  d_idx = qi_i.shape[2] if (with_kl and qi_i is not None) else 0
  d_tot = d_nope + d_rope
  dlw = vjp_k.dl_row_width(d_nope, d_rope)
  nb = t // qb
  nb_c = nb // num_chunks
  t_c = nb_c * qb
  m_rows = qb * h

  eff_scatter_key_tile = _resolve_scatter_key_tile(s, use_sc, scatter_key_tile)
  if use_sc:
    _, ncores, _ = vjp_k._sc_geometry()  # pylint: disable=protected-access
    s_pad = fwd_k.align_up(s, eff_scatter_key_tile * ncores)
  else:
    s_pad = s

  if precomputed_metas is not None:
    metas = precomputed_metas
  else:
    meta = fwd_k.build_training_meta(
        idx_i,
        s,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        use_bitonic=use_bitonic,
        build_x_keys=use_sc,
        max_unique_keys=max_unique_keys,
        use_sc_compact=_should_use_sc_compact(
            t, use_sparse_core=use_sparse_core, interpret=interpret
        ),
        interpret=interpret,
    )
    metas = meta.metas
    if use_sc:
      metas = vjp_k.attach_bwd_meta(metas, s, key_tile=eff_scatter_key_tile)

  qn_blk = qn_i.reshape(nb, m_rows, d_nope)
  qr_blk = qr_i.reshape(nb, m_rows, d_rope)
  q_rope_cs_blk = (
      fwd_k.pack_q_rope_cos_sin(q_rope_cos, q_rope_sin, nb, qb)
      if q_rope_cos is not None and q_rope_sin is not None
      else None
  )
  lse_blk = lse_i.reshape(nb, m_rows, 1).astype(jnp.float32)
  do_3d = do_flat_i.reshape(t, h, d_v).astype(jnp.bfloat16)
  # Exact per-(token, head) identity: <dO_latent, O_latent> == <dO_bshd, O_bshd>.
  delta_blk = _delta_from_saved_output(
      o_q_i,
      o_scale_i,
      do_flat_i,
      qn_i.dtype,
      h=h,
      d_v=d_v,
      use_pallas=not interpret,
      interpret=interpret,
  ).reshape(nb, m_rows, 1)
  w_uv_bf16 = w_uv.astype(jnp.bfloat16)

  use_aligned_split = bool(aligned_split_bwd and d_rope > 0)
  if with_kl:
    assert qi_i is not None and ki_i is not None
    assert wi_i is not None and lseq_i is not None
    q_idx_qm: jax.Array | None = qi_i.reshape(nb, qb * h_idx, d_idx)
    w_idx_qm: jax.Array | None = wi_i.astype(jnp.float32).reshape(
        nb, qb * h_idx, 1
    )
    lseq_blk: jax.Array | None = jnp.broadcast_to(
        lseq_i.astype(jnp.float32).reshape(nb, qb, 1), (nb, qb, 128)
    )
    packed_kv = (
        fwd_k.pack_aligned_split_padded(ckv_i, kr_i, ki_i)
        if use_aligned_split
        else fwd_k.pack_latent_with_indexer_padded(ckv_i, kr_i, ki_i)
    )
  else:
    q_idx_qm = w_idx_qm = lseq_blk = None
    packed_kv = (
        fwd_k.pack_aligned_split_padded(ckv_i, kr_i, None)
        if use_aligned_split
        else fwd_k.pack_latent_padded(ckv_i, kr_i)
    )

  inflight = 2
  stage_slots = len(metas) > inflight
  free_stage: dict[int, jax.Array] = {}
  dq_mla_full: tuple[jax.Array, jax.Array] | None = None
  dq_idx_full: jax.Array | None = None
  dw_idx_full: jax.Array | None = None
  dq_tok: jax.Array | None = None
  dw_tok: jax.Array | None = None
  dkv_tok: jax.Array | None = None
  dk_idx_tok: jax.Array | None = None
  dkv_hist: list[jax.Array] = []
  dw_uv_acc = jnp.zeros((h, d_v, d_nope), dtype=jnp.float32)

  if use_sc:
    load_slots_mla = vjp_k.default_scatter_load_slots(
        dlw, key_tile=eff_scatter_key_tile, rows_per_desc=16
    )
    load_slots_idx = (
        vjp_k.default_scatter_load_slots(
            d_idx, key_tile=eff_scatter_key_tile, rows_per_desc=16
        )
        if with_kl
        else 4
    )
    dkv_acc: jax.Array | None = jnp.zeros((s_pad, dlw), dtype=jnp.float32)
    dk_idx_acc: jax.Array | None = (
        jnp.zeros((s_pad, d_idx), dtype=jnp.float32) if with_kl else None
    )
  else:
    load_slots_mla = 4
    load_slots_idx = 4
    dkv_acc = None
    dk_idx_acc = None
  dki_batch: list[tuple[jax.Array, jax.Array, jax.Array]] = []

  for ci, chunk_meta in enumerate(metas):
    blk_off = ci * nb_c
    t0 = ci * t_c
    t1 = t0 + t_c
    rows_idx = chunk_meta.x_rows
    if inflight > 0 and ci >= inflight + 1 and dkv_hist:
      rows_idx = vjp_k.after(rows_idx, dkv_hist[ci - inflight - 1])
    slot = (
        free_stage.pop(ci - inflight)
        if stage_slots and ci >= inflight
        else None
    )
    staged_kv = fwd_k.stage_latent_rows(
        packed_kv,
        rows_idx,
        chunk_meta.num_seg * seg,
        out=slot,
        use_sparse_core=use_sparse_core,
    )
    do_bshd_c = do_3d[t0:t1]
    if dw_tok is not None:
      do_bshd_c = vjp_k.after(do_bshd_c, dw_tok)
    do_latent_c = _project_do_to_latent(do_bshd_c, w_uv_bf16).reshape(
        nb_c, m_rows, d_nope
    )

    if dq_mla_full is None:
      prev_all = None
    elif with_kl:
      assert dq_idx_full is not None and dw_idx_full is not None
      prev_all = (dq_mla_full[0], dq_mla_full[1], dq_idx_full, dw_idx_full)
    else:
      prev_all = (dq_mla_full[0], dq_mla_full[1])

    bwd_res = vjp_k.bwd_staged_joint_kl(
        qn_blk,
        qr_blk,
        staged_kv,
        chunk_meta,
        lse_blk,
        delta_blk,
        do_latent_c,
        q_idx_qm,
        w_idx_qm,
        lseq_blk,
        d_nope=d_nope,
        d_rope=d_rope,
        h_idx=h_idx,
        d_idx=d_idx,
        sm_scale=float(scale),
        kl_scale=float(kl_scale),
        subt=subt_bwd,
        blk_off=blk_off,
        prev=prev_all,
        dep=dq_tok,
        pass_staged=stage_slots,
        with_kl=with_kl,
        return_o=True,
        local_do=True,
        q_rope_cs_blk=q_rope_cs_blk,
        aligned_split=use_aligned_split,
        bwd_mxu_fp8=bwd_mxu_fp8,
        interpret=interpret,
    )
    if stage_slots:
      (
          dq_mla_full,
          dl_i,
          dq_idx_full,
          dw_idx_full,
          dk_idx_part,
          o_c,
          free_stage[ci],
      ) = bwd_res
    else:
      dq_mla_full, dl_i, dq_idx_full, dw_idx_full, dk_idx_part, o_c = bwd_res
    dq_tok = dq_mla_full[0][blk_off : blk_off + 1, :1, :1]

    o_c_3d = o_c.reshape(t_c, h, d_nope).astype(jnp.bfloat16)
    dw_uv_acc = dw_uv_acc + jnp.einsum(
        "thd,thc->hdc", do_bshd_c, o_c_3d, preferred_element_type=jnp.float32
    )
    dw_tok = dw_uv_acc[:1, :1, :1]

    keys_i = vjp_k.scatter_rows(chunk_meta, s)
    if use_sc:
      assert dkv_acc is not None and chunk_meta.x_ranges_fine is not None
      dkv_acc = vjp_k.sc_scatter_add_det_inplace(
          [dl_i],
          [keys_i],
          [chunk_meta.x_ranges_fine],
          dkv_acc,
          key_tile=eff_scatter_key_tile,
          rows_per_desc=16,
          load_slots=load_slots_mla,
          deps=() if dkv_tok is None else (dkv_tok,),
          fence=True,
      )
      dkv_tok = dkv_acc[:1, :1]
      dkv_hist.append(dkv_tok)
      if with_kl:
        assert dk_idx_acc is not None and dk_idx_part is not None
        dki_batch.append((dk_idx_part, keys_i, chunk_meta.x_ranges_fine))
        if len(dki_batch) >= _DK_IDX_SCATTER_BATCH or ci == len(metas) - 1:
          dk_idx_acc = vjp_k.sc_scatter_add_det_inplace(
              [p[0] for p in dki_batch],
              [p[1] for p in dki_batch],
              [p[2] for p in dki_batch],
              dk_idx_acc,
              key_tile=eff_scatter_key_tile,
              rows_per_desc=16,
              load_slots=load_slots_idx,
              deps=() if dk_idx_tok is None else (dk_idx_tok,),
              fence=True,
          )
          dk_idx_tok = dk_idx_acc[:1, :1]
          dki_batch.clear()
    else:
      dkv_chunk = vjp_k.reduce_dl_xla(dl_i, keys_i, chunk_meta, s, d_tot)
      dkv_acc = dkv_chunk if dkv_acc is None else (dkv_acc + dkv_chunk)
      if with_kl:
        assert dk_idx_part is not None
        dki_chunk = vjp_k.reduce_dl_xla(
            dk_idx_part, keys_i, chunk_meta, s, d_idx
        )
        dk_idx_acc = (
            dki_chunk if dk_idx_acc is None else (dk_idx_acc + dki_chunk)
        )

  assert dq_mla_full is not None and dkv_acc is not None
  dqn_out = dq_mla_full[0].reshape(t, h, d_nope)
  dqr_out = dq_mla_full[1].reshape(t, h, d_rope)
  dckv_out = dkv_acc[:s, :d_nope].astype(ckv_i.dtype)
  dkr_out = dkv_acc[:s, d_nope:d_tot].astype(kr_i.dtype)
  if with_kl:
    assert (
        dq_idx_full is not None
        and dw_idx_full is not None
        and dk_idx_acc is not None
        and ki_i is not None
        and wi_i is not None
    )
    return (
        dqn_out,
        dqr_out,
        dckv_out,
        dkr_out,
        dw_uv_acc,
        dq_idx_full.reshape(t, h_idx, d_idx),
        dk_idx_acc[:s, :d_idx].astype(ki_i.dtype),
        dw_idx_full.reshape(t, h_idx).astype(wi_i.dtype),
    )
  return dqn_out, dqr_out, dckv_out, dkr_out, dw_uv_acc, None, None, None


def sparse_mla_absorbed_wuv_bwd_fp8_jax(
    q_nope: jax.Array,           # [B, T, H, D_nope]
    q_rope: jax.Array,           # [B, T, H, D_rope]
    c_kv: jax.Array,             # [B, S, D_nope]
    k_rope: jax.Array,           # [B, S, D_rope]
    w_uv: jax.Array,             # [H, D_v, D_nope]
    q_idx: jax.Array | None,     # [B, T, H_idx, D_idx]
    k_idx: jax.Array | None,     # [B, S, D_idx]
    w_idx: jax.Array | None,     # [B, T, H_idx]
    topk_indices: jax.Array,     # [B, T, K] int32
    lse_q: jax.Array | None,     # [B, T] f32
    o_q_i8: jax.Array,           # [B, T, H * D_v] int8 or bf16
    o_scale: jax.Array | None,   # [B, T, H, 1] f32 (None for pure BF16)
    lse: jax.Array,              # [B, T, H] f32
    do_bshd_flat: jax.Array,     # [B, T, H * D_v]
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    *,
    q_rope_cos: jax.Array | None = None,
    q_rope_sin: jax.Array | None = None,
    topk_is_sorted: bool = True,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    aligned_split_bwd: bool = False,
    use_sparse_core: bool | None = None,
    interpret: bool = False,
    _force_unpacked_bwd: bool = False,
) -> tuple[jax.Array, ...]:
  """Fused Exact SparseMLA + ``w_uv`` + optional KL backward from e4m3 ``o_q``.

  Returns 8 grads ``(dq_n, dq_r, dc_kv, dk_r, dw_uv, dq_i, dk_i, dw_i)`` when
  ``kl_scale > 0`` and indexer inputs are provided, else 5 grads
  ``(dq_n, dq_r, dc_kv, dk_r, dw_uv)``.
  """
  if (q_rope_cos is None) != (q_rope_sin is None):
    raise ValueError(
        "q_rope_cos and q_rope_sin must both be provided or both None."
    )
  b, t, h, d_nope = q_nope.shape
  s = c_kv.shape[1]
  d_rope = k_rope.shape[2]
  d_v = w_uv.shape[1]
  k_top = topk_indices.shape[2]
  with_kl = bool(
      kl_scale > 0.0
      and q_idx is not None
      and k_idx is not None
      and w_idx is not None
      and lse_q is not None
  )
  if (qb * h) % 8 != 0:
    raise ValueError(
        f"save_output_fp8=True requires (qb * H) % 8 == 0, got qb={qb}, H={h}."
    )
  if with_kl:
    assert q_idx is not None
    h_idx, d_idx = q_idx.shape[2], q_idx.shape[3]
    if (qb * h_idx) % 8 != 0 or d_idx % 128 != 0:
      raise ValueError(
          "save_output_fp8=True with KL requires (qb * H_idx) % 8 == 0 and "
          f"D_idx % 128 == 0, got qb={qb}, H_idx={h_idx}, D_idx={d_idx}."
      )
  else:
    h_idx = d_idx = 0

  subt_bwd = _select_subt_bwd(qb, h, seg)
  use_sc = (
      fwd_k.has_sparse_core() if use_sparse_core is None else use_sparse_core
  )
  use_bitonic = topk_is_sorted and (interpret or pltpu.is_tpu_device())

  if not _force_unpacked_bwd and _should_pack_batch(b, s, qb, for_bwd=True):
    t_flat, s_flat = b * t, b * s
    num_chunks = _resolve_num_chunks(
        t_flat,
        s_flat,
        qb,
        k_top,
        seg,
        d_nope,
        d_rope,
        for_bwd=True,
        d_idx=d_idx if with_kl else 0,
        max_unique_keys=s,
        aligned_split=aligned_split_bwd,
    )
    dqn, dqr, dckv, dkr, dw_uv_f32, dqi, dki, dwi = _run_joint_kl_wuv_bwd_seq(
        q_nope.reshape(t_flat, h, d_nope),
        q_rope.reshape(t_flat, h, d_rope),
        c_kv.reshape(s_flat, d_nope),
        k_rope.reshape(s_flat, d_rope),
        w_uv,
        None if not with_kl else q_idx.reshape(t_flat, h_idx, d_idx),
        None if not with_kl else k_idx.reshape(s_flat, d_idx),
        None if not with_kl else w_idx.reshape(t_flat, h_idx),
        _pack_batch_topk(topk_indices, s),
        None if not with_kl else lse_q.reshape(t_flat),
        o_q_i8.reshape(t_flat, h * d_v),
        None if o_scale is None else o_scale.reshape(t_flat, h, 1),
        lse.reshape(t_flat, h),
        do_bshd_flat.reshape(t_flat, h * d_v),
        scale=scale,
        kl_scale=kl_scale,
        with_kl=with_kl,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        subt_bwd=subt_bwd,
        use_sc=use_sc,
        use_sparse_core=use_sparse_core,
        use_bitonic=use_bitonic,
        max_unique_keys=s,
        q_rope_cos=None
        if q_rope_cos is None
        else q_rope_cos.reshape(t_flat, d_rope),
        q_rope_sin=None
        if q_rope_sin is None
        else q_rope_sin.reshape(t_flat, d_rope),
        scatter_key_tile=scatter_key_tile,
        bwd_mxu_fp8=bwd_mxu_fp8,
        aligned_split_bwd=aligned_split_bwd,
        interpret=interpret,
    )
    dw_uv_out = dw_uv_f32.astype(w_uv.dtype)
    if with_kl:
      assert dqi is not None and dki is not None and dwi is not None
      return (
          dqn.reshape(b, t, h, d_nope),
          dqr.reshape(b, t, h, d_rope),
          dckv.reshape(b, s, d_nope),
          dkr.reshape(b, s, d_rope),
          dw_uv_out,
          dqi.reshape(b, t, h_idx, d_idx),
          dki.reshape(b, s, d_idx),
          dwi.reshape(b, t, h_idx),
      )
    return (
        dqn.reshape(b, t, h, d_nope),
        dqr.reshape(b, t, h, d_rope),
        dckv.reshape(b, s, d_nope),
        dkr.reshape(b, s, d_rope),
        dw_uv_out,
    )

  num_chunks = _resolve_num_chunks(
      t,
      s,
      qb,
      k_top,
      seg,
      d_nope,
      d_rope,
      for_bwd=True,
      d_idx=d_idx if with_kl else 0,
      aligned_split=aligned_split_bwd,
  )

  if b == 1:
    dqn, dqr, dckv, dkr, dw_uv_f32, dqi, dki, dwi = _run_joint_kl_wuv_bwd_seq(
        q_nope[0],
        q_rope[0],
        c_kv[0],
        k_rope[0],
        w_uv,
        None if not with_kl else q_idx[0],
        None if not with_kl else k_idx[0],
        None if not with_kl else w_idx[0],
        topk_indices[0],
        None if not with_kl else lse_q[0],
        o_q_i8[0],
        None if o_scale is None else o_scale[0],
        lse[0],
        do_bshd_flat[0],
        scale=scale,
        kl_scale=kl_scale,
        with_kl=with_kl,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        subt_bwd=subt_bwd,
        use_sc=use_sc,
        use_sparse_core=use_sparse_core,
        use_bitonic=use_bitonic,
        max_unique_keys=None,
        q_rope_cos=None if q_rope_cos is None else q_rope_cos[0],
        q_rope_sin=None if q_rope_sin is None else q_rope_sin[0],
        scatter_key_tile=scatter_key_tile,
        bwd_mxu_fp8=bwd_mxu_fp8,
        aligned_split_bwd=aligned_split_bwd,
        interpret=interpret,
    )
    dw_uv_out = dw_uv_f32.astype(w_uv.dtype)
    if with_kl:
      assert dqi is not None and dki is not None and dwi is not None
      return (
          dqn[None],
          dqr[None],
          dckv[None],
          dkr[None],
          dw_uv_out,
          dqi[None],
          dki[None],
          dwi[None],
      )
    return dqn[None], dqr[None], dckv[None], dkr[None], dw_uv_out

  dw_init = jnp.zeros((h, d_v, d_nope), dtype=jnp.float32)
  if with_kl:
    assert (
        q_idx is not None
        and k_idx is not None
        and w_idx is not None
        and lse_q is not None
    )

    def _scan_kl(dw_carry, item):
      it = iter(item)
      qn_i, qr_i, ckv_i, kr_i, qi_i, ki_i, wi_i, idx_i, lseq_i, oq_i = (
          next(it) for _ in range(10)
      )
      osc_i = None if o_scale is None else next(it)
      lse_i, do_i = next(it), next(it)
      qcos_i = None if q_rope_cos is None else next(it)
      qsin_i = None if q_rope_cos is None else next(it)
      dqn_i, dqr_i, dckv_i, dkr_i, dw_i, dqi_i, dki_i, dwi_i = (
          _run_joint_kl_wuv_bwd_seq(
              qn_i, qr_i, ckv_i, kr_i, w_uv, qi_i, ki_i, wi_i,
              idx_i, lseq_i, oq_i, osc_i, lse_i, do_i,
              scale=scale,
              kl_scale=kl_scale,
              with_kl=True,
              qb=qb,
              seg=seg,
              num_chunks=num_chunks,
              subt_bwd=subt_bwd,
              use_sc=use_sc,
              use_sparse_core=use_sparse_core,
              use_bitonic=use_bitonic,
              max_unique_keys=None,
              q_rope_cos=qcos_i,
              q_rope_sin=qsin_i,
              scatter_key_tile=scatter_key_tile,
              bwd_mxu_fp8=bwd_mxu_fp8,
              aligned_split_bwd=aligned_split_bwd,
              interpret=interpret,
          )
      )
      return dw_carry + dw_i, (dqn_i, dqr_i, dckv_i, dkr_i, dqi_i, dki_i, dwi_i)

    xs_kl_list: list[jax.Array] = [
        q_nope, q_rope, c_kv, k_rope, q_idx, k_idx, w_idx,
        topk_indices, lse_q, o_q_i8,
    ]
    if o_scale is not None:
      xs_kl_list.append(o_scale)
    xs_kl_list.extend([lse, do_bshd_flat])
    if q_rope_cos is not None:
      assert q_rope_sin is not None
      xs_kl_list.extend([q_rope_cos, q_rope_sin])
    dw_sum, (dqn, dqr, dckv, dkr, dqi, dki, dwi) = lax.scan(
        _scan_kl, dw_init, tuple(xs_kl_list)
    )
    return dqn, dqr, dckv, dkr, dw_sum.astype(w_uv.dtype), dqi, dki, dwi

  def _scan_nokl(dw_carry, item):
    it = iter(item)
    qn_i, qr_i, ckv_i, kr_i, idx_i, oq_i = (next(it) for _ in range(6))
    osc_i = None if o_scale is None else next(it)
    lse_i, do_i = next(it), next(it)
    qcos_i = None if q_rope_cos is None else next(it)
    qsin_i = None if q_rope_cos is None else next(it)
    dqn_i, dqr_i, dckv_i, dkr_i, dw_i, _, _, _ = _run_joint_kl_wuv_bwd_seq(
        qn_i, qr_i, ckv_i, kr_i, w_uv, None, None, None,
        idx_i, None, oq_i, osc_i, lse_i, do_i,
        scale=scale,
        kl_scale=0.0,
        with_kl=False,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        subt_bwd=subt_bwd,
        use_sc=use_sc,
        use_sparse_core=use_sparse_core,
        use_bitonic=use_bitonic,
        max_unique_keys=None,
        q_rope_cos=qcos_i,
        q_rope_sin=qsin_i,
        scatter_key_tile=scatter_key_tile,
        bwd_mxu_fp8=bwd_mxu_fp8,
        aligned_split_bwd=aligned_split_bwd,
        interpret=interpret,
    )
    return dw_carry + dw_i, (dqn_i, dqr_i, dckv_i, dkr_i)

  xs_nokl_list: list[jax.Array] = [
      q_nope, q_rope, c_kv, k_rope, topk_indices, o_q_i8
  ]
  if o_scale is not None:
    xs_nokl_list.append(o_scale)
  xs_nokl_list.extend([lse, do_bshd_flat])
  if q_rope_cos is not None:
    assert q_rope_sin is not None
    xs_nokl_list.extend([q_rope_cos, q_rope_sin])
  dw_sum, (dqn, dqr, dckv, dkr) = lax.scan(
      _scan_nokl, dw_init, tuple(xs_nokl_list)
  )
  return dqn, dqr, dckv, dkr, dw_sum.astype(w_uv.dtype)


def sparse_mla_block_shared_wuv_fwd_fp8_jax(
    q_nope: jax.Array,       # [B, T, H, D_nope]
    q_rope: jax.Array,       # [B, T, H, D_rope]
    c_kv: jax.Array,         # [B, S, D_nope]
    k_rope: jax.Array,       # [B, S, D_rope]
    w_uv: jax.Array,         # [H, D_v, D_nope]
    topk_block: jax.Array,   # [B, T // qb, K] int32
    q_pos: jax.Array,        # [B, T] int32
    q_seg: jax.Array,        # [B, T] int32
    k_pos: jax.Array | None, # [B, S] int32
    k_seg: jax.Array,        # [B, S] int32
    scale: float,
    qb: int,
    seg: int,
    *,
    q_rope_cos: jax.Array | None = None,
    q_rope_sin: jax.Array | None = None,
    k_pos_is_iota: bool = True,
    use_sparse_core: bool | None = None,
    save_bf16: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
  """Chunked Block-Shared SparseMLA + fused ``w_uv`` (+ e4m3 quant or pure BF16) fwd.

  Returns ``(o_q_i8 [B, T, H * D_v] int8, o_scale [B, T, H, 1] f32, lse [B, T, H] f32)``
  when ``save_bf16=False``, or ``(o_bf16 [B, T, H * D_v] bf16, lse [B, T, H] f32)``
  when ``save_bf16=True``.
  """
  if (q_rope_cos is None) != (q_rope_sin is None):
    raise ValueError(
        "q_rope_cos and q_rope_sin must both be provided or both None."
    )
  b, t, h, d_nope = q_nope.shape
  s = c_kv.shape[1]
  d_rope = k_rope.shape[2]
  d_v = w_uv.shape[1]
  k_top = topk_block.shape[2]
  k_pad = fwd_k.align_up(k_top, seg)
  if k_pad > 4096 or (qb * h) % 8 != 0:
    raise ValueError(
        "Block-Shared save_output_fp8=True requires k_pad <= 4096 and "
        f"(qb * H) % 8 == 0, got k_pad={k_pad}, qb={qb}, H={h}."
    )
  row_split = 2 if qb >= 2 and (qb * h // 2) % 8 == 0 else 1
  w_uv_bf16 = w_uv.astype(jnp.bfloat16)

  def _run_flat_wuv_fp8(
      qn_i, qr_i, ckv_i, kr_i, tb_i, qp_i, qs_i, kp_i, ks_i, ds_i, s_eff,
      qcos_i=None, qsin_i=None,
  ):
    t_eff = qn_i.shape[0]
    nb = tb_i.shape[0]
    num_chunks = _resolve_block_shared_num_chunks(nb, k_pad, seg)
    metas = fwd_k.build_block_shared_metas(
        tb_i,
        qp_i,
        qs_i,
        kp_i,
        ks_i,
        num_keys=s_eff,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        build_x_keys=False,
        k_pos_is_iota=k_pos_is_iota,
        doc_start_q=ds_i,
    )
    packed = fwd_k.pack_latent_padded(ckv_i, kr_i)
    qn_blk = qn_i.reshape(nb, qb * h, d_nope)
    qr_blk = qr_i.reshape(nb, qb * h, d_rope)
    q_rope_cs_blk = (
        fwd_k.pack_q_rope_cos_sin(qcos_i, qsin_i, nb, qb)
        if qcos_i is not None and qsin_i is not None
        else None
    )
    nb_c = nb // num_chunks
    t_c = nb_c * qb
    free_stage: dict[int, jax.Array] = {}
    inflight = 2
    stage_slots = len(metas) > inflight
    oq_hist: list[jax.Array] = []
    o_q_chunks: list[jax.Array] = []
    o_scale_chunks: list[jax.Array] = []
    lse_chunks: list[jax.Array] = []
    o_lag = 2 if len(metas) >= 4 else 1

    for ci, m in enumerate(metas):
      blk0 = ci * nb_c
      slot = (
          free_stage.pop(ci - inflight)
          if stage_slots and ci >= inflight
          else None
      )
      staged = fwd_k.stage_latent_rows(
          packed,
          m.x_rows,
          m.num_seg * seg,
          out=slot,
          use_sparse_core=use_sparse_core,
      )
      dep_tok = oq_hist[ci - o_lag] if ci >= o_lag else None
      if not interpret:
        res = fwd_k.fwd_staged_block_shared(
            qn_blk,
            staged,
            m,
            d_nope=d_nope,
            d_rope=d_rope,
            q_rope=qr_blk,
            q_rope_cs=q_rope_cs_blk,
            sm_scale=float(scale),
            blk_off=blk0,
            prev=None,
            dep=dep_tok,
            local_o=True,
            pass_staged=stage_slots,
            interpret=interpret,
        )
      else:
        res = fwd_k.fwd_staged(
            qn_blk,
            staged,
            m,
            d_nope=d_nope,
            d_rope=d_rope,
            q_rope=qr_blk,
            q_rope_cs=q_rope_cs_blk,
            sm_scale=float(scale),
            row_split=row_split,
            blocked=True,
            blk_off=blk0,
            prev=None,
            dep=dep_tok,
            local_o=True,
            pass_staged=stage_slots,
            interpret=interpret,
        )
      if stage_slots:
        o_c, lse_c, free_stage[ci] = res
      else:
        o_c, lse_c = res
      o_c_3d = o_c.reshape(t_c, h, d_nope).astype(jnp.bfloat16)
      o_bshd_c = jnp.einsum(
          "thc,hdc->thd", o_c_3d, w_uv_bf16, preferred_element_type=jnp.float32
      ).astype(jnp.bfloat16)
      lse_c_2d = lse_c[..., 0].reshape(t_c, h)
      lse_chunks.append(lse_c_2d)
      if save_bf16:
        o_q_chunks.append(o_bshd_c.reshape(t_c, h * d_v))
        oq_hist.append(o_bshd_c[:1, :1, :1])
      else:
        o_q_c, o_scale_c = quantize_output_bshd(o_bshd_c)
        o_q_chunks.append(o_q_c)
        o_scale_chunks.append(o_scale_c)
        oq_hist.append(o_scale_c[:1, :1, :1])

    if save_bf16:
      if len(o_q_chunks) == 1:
        return (o_q_chunks[0], jax.lax.stop_gradient(lse_chunks[0]))
      return (
          jnp.concatenate(o_q_chunks, axis=0),
          jax.lax.stop_gradient(jnp.concatenate(lse_chunks, axis=0)),
      )
    if len(o_q_chunks) == 1:
      return (
          o_q_chunks[0],
          o_scale_chunks[0],
          jax.lax.stop_gradient(lse_chunks[0]),
      )
    return (
        jnp.concatenate(o_q_chunks, axis=0),
        jnp.concatenate(o_scale_chunks, axis=0),
        jax.lax.stop_gradient(jnp.concatenate(lse_chunks, axis=0)),
    )

  if k_pos_is_iota and _should_pack_batch(b, s, qb, for_bwd=False):
    ds_all = jax.vmap(fwd_k.compute_doc_run_starts)(k_seg, q_pos)
    b_off = (jnp.arange(b, dtype=jnp.int32) * jnp.int32(s))[:, None, None]
    valid = (topk_block >= 0) & (topk_block < s)
    tb_flat = jnp.where(valid, topk_block + b_off, jnp.int32(-1)).reshape(
        b * (t // qb), k_top
    )
    qp_flat = (q_pos.astype(jnp.int32) + b_off[:, :, 0]).reshape(b * t)
    ds_flat = (ds_all + b_off[:, :, 0]).reshape(b * t)
    res_f = _run_flat_wuv_fp8(
        q_nope.reshape(b * t, h, d_nope),
        q_rope.reshape(b * t, h, d_rope),
        c_kv.reshape(b * s, d_nope),
        k_rope.reshape(b * s, d_rope),
        tb_flat,
        qp_flat,
        q_seg.reshape(b * t),
        None,
        k_seg.reshape(b * s),
        ds_flat,
        b * s,
        None if q_rope_cos is None else q_rope_cos.reshape(b * t, d_rope),
        None if q_rope_sin is None else q_rope_sin.reshape(b * t, d_rope),
    )
    if save_bf16:
      ob_f, l_f = res_f  # type: ignore[misc]
      return (ob_f.reshape(b, t, h * d_v), l_f.reshape(b, t, h))
    oq_f, osc_f, l_f = res_f
    return (
        oq_f.reshape(b, t, h * d_v),
        osc_f.reshape(b, t, h, 1),
        l_f.reshape(b, t, h),
    )

  if b == 1:
    kp0 = None if k_pos is None else k_pos[0]
    res0 = _run_flat_wuv_fp8(
        q_nope[0],
        q_rope[0],
        c_kv[0],
        k_rope[0],
        topk_block[0],
        q_pos[0],
        q_seg[0],
        kp0,
        k_seg[0],
        None,
        s,
        None if q_rope_cos is None else q_rope_cos[0],
        None if q_rope_sin is None else q_rope_sin[0],
    )
    if save_bf16:
      ob0, l0 = res0  # type: ignore[misc]
      return ob0[None], l0[None]
    oq0, osc0, l0 = res0
    return oq0[None], osc0[None], l0[None]

  kp_scan = (
      jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
      if k_pos is None
      else k_pos
  )
  if q_rope_cos is None:
    _, scanned = lax.scan(
        lambda _, item: (None, _run_flat_wuv_fp8(*item, None, s)),
        None,
        (q_nope, q_rope, c_kv, k_rope, topk_block, q_pos, q_seg, kp_scan, k_seg),
    )
  else:
    assert q_rope_sin is not None
    _, scanned = lax.scan(
        lambda _, item: (
            None,
            _run_flat_wuv_fp8(*item[:9], None, s, item[9], item[10]),
        ),
        None,
        (
            q_nope, q_rope, c_kv, k_rope, topk_block,
            q_pos, q_seg, kp_scan, k_seg, q_rope_cos, q_rope_sin,
        ),
    )
  return scanned


def _run_block_shared_wuv_bwd_seq(
    qn_i: jax.Array,
    qr_i: jax.Array,
    ckv_i: jax.Array,
    kr_i: jax.Array,
    w_uv: jax.Array,
    qi_i: jax.Array | None,
    ki_i: jax.Array | None,
    wi_i: jax.Array | None,
    o_q_i: jax.Array,              # [T, H * D_v] int8 or bf16
    o_scale_i: jax.Array | None,   # [T, H, 1] f32 (None for pure BF16)
    lse_i: jax.Array,       # [T, H] f32
    do_flat_i: jax.Array,   # [T, H * D_v]
    *,
    scale: float,
    kl_scale: float,
    with_kl: bool,
    qb: int,
    seg: int,
    num_chunks: int,
    subt_bwd: int,
    use_sc: bool,
    use_sparse_core: bool | None,
    precomputed_metas: tuple[Any, ...],
    q_rope_cos: jax.Array | None = None,
    q_rope_sin: jax.Array | None = None,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    interpret: bool,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
]:
  """Single-sequence Block-Shared SparseMLA + fused ``w_uv`` (+ KL) bwd."""
  t, h, d_nope = qn_i.shape
  s = ckv_i.shape[0]
  d_rope = kr_i.shape[1]
  d_v = w_uv.shape[1]
  h_idx = qi_i.shape[1] if (with_kl and qi_i is not None) else 0
  d_idx = qi_i.shape[2] if (with_kl and qi_i is not None) else 0
  d_tot = d_nope + d_rope
  dlw = vjp_k.dl_row_width(d_nope, d_rope)
  nb = t // qb
  nb_c = nb // num_chunks
  t_c = nb_c * qb
  m_rows = qb * h

  eff_scatter_key_tile = _resolve_scatter_key_tile(s, use_sc, scatter_key_tile)
  if use_sc:
    _, ncores, _ = vjp_k._sc_geometry()  # pylint: disable=protected-access
    s_pad = fwd_k.align_up(s, eff_scatter_key_tile * ncores)
  else:
    s_pad = s

  qn_blk = qn_i.reshape(nb, m_rows, d_nope)
  qr_blk = qr_i.reshape(nb, m_rows, d_rope)
  q_rope_cs_blk = (
      fwd_k.pack_q_rope_cos_sin(q_rope_cos, q_rope_sin, nb, qb)
      if q_rope_cos is not None and q_rope_sin is not None
      else None
  )
  lse_blk = lse_i.reshape(nb, m_rows, 1).astype(jnp.float32)
  do_3d = do_flat_i.reshape(t, h, d_v).astype(jnp.bfloat16)
  delta_blk = _delta_from_saved_output(
      o_q_i,
      o_scale_i,
      do_flat_i,
      qn_i.dtype,
      h=h,
      d_v=d_v,
      use_pallas=not interpret,
      interpret=interpret,
  ).reshape(nb, m_rows, 1)
  w_uv_bf16 = w_uv.astype(jnp.bfloat16)

  if with_kl:
    assert qi_i is not None and ki_i is not None and wi_i is not None
    q_idx_qm: jax.Array | None = qi_i.reshape(nb, qb * h_idx, d_idx)
    w_idx_qm: jax.Array | None = wi_i.astype(jnp.float32).reshape(
        nb, qb * h_idx, 1
    )
    packed_kv = fwd_k.pack_latent_with_indexer_padded(ckv_i, kr_i, ki_i)
  else:
    q_idx_qm = w_idx_qm = None
    packed_kv = fwd_k.pack_latent_padded(ckv_i, kr_i)

  inflight = 2
  stage_slots = len(precomputed_metas) > inflight
  free_stage: dict[int, jax.Array] = {}
  dq_mla_full: tuple[jax.Array, jax.Array] | None = None
  dq_idx_full: jax.Array | None = None
  dw_idx_full: jax.Array | None = None
  dq_tok: jax.Array | None = None
  dw_tok: jax.Array | None = None
  dkv_tok: jax.Array | None = None
  dk_idx_tok: jax.Array | None = None
  dkv_hist: list[jax.Array] = []
  dki_batch: list[tuple[jax.Array, jax.Array, jax.Array]] = []
  dw_uv_acc = jnp.zeros((h, d_v, d_nope), dtype=jnp.float32)

  if use_sc:
    load_slots_mla = vjp_k.default_scatter_load_slots(
        dlw, key_tile=eff_scatter_key_tile, rows_per_desc=16
    )
    load_slots_idx = (
        vjp_k.default_scatter_load_slots(
            d_idx, key_tile=eff_scatter_key_tile, rows_per_desc=16
        )
        if with_kl
        else 4
    )
    dkv_acc: jax.Array | None = jnp.zeros((s_pad, dlw), dtype=jnp.float32)
    dk_idx_acc: jax.Array | None = (
        jnp.zeros((s_pad, d_idx), dtype=jnp.float32) if with_kl else None
    )
  else:
    load_slots_mla = 4
    load_slots_idx = 4
    dkv_acc = None
    dk_idx_acc = None

  for ci, chunk_meta in enumerate(precomputed_metas):
    blk_off = ci * nb_c
    t0 = ci * t_c
    t1 = t0 + t_c
    rows_idx = chunk_meta.x_rows
    if inflight > 0 and ci >= inflight + 1 and dkv_hist:
      rows_idx = vjp_k.after(rows_idx, dkv_hist[ci - inflight - 1])
    slot = (
        free_stage.pop(ci - inflight)
        if stage_slots and ci >= inflight
        else None
    )
    staged_kv = fwd_k.stage_latent_rows(
        packed_kv,
        rows_idx,
        chunk_meta.num_seg * seg,
        out=slot,
        use_sparse_core=use_sparse_core,
    )
    do_bshd_c = do_3d[t0:t1]
    if dw_tok is not None:
      do_bshd_c = vjp_k.after(do_bshd_c, dw_tok)
    do_latent_c = _project_do_to_latent(do_bshd_c, w_uv_bf16).reshape(
        nb_c, m_rows, d_nope
    )

    if dq_mla_full is None:
      prev_all = None
    elif with_kl:
      assert dq_idx_full is not None and dw_idx_full is not None
      prev_all = (dq_mla_full[0], dq_mla_full[1], dq_idx_full, dw_idx_full)
    else:
      prev_all = (dq_mla_full[0], dq_mla_full[1])

    bwd_res = vjp_k.bwd_staged_block_shared_joint_kl(
        qn_blk,
        qr_blk,
        staged_kv,
        chunk_meta,
        lse_blk,
        delta_blk,
        do_latent_c,
        q_idx_qm,
        w_idx_qm,
        d_nope=d_nope,
        d_rope=d_rope,
        h_idx=h_idx,
        d_idx=d_idx,
        sm_scale=float(scale),
        kl_scale=float(kl_scale),
        subt=subt_bwd,
        blk_off=blk_off,
        prev=prev_all,
        dep=dq_tok,
        pass_staged=stage_slots,
        with_kl=with_kl,
        return_o=True,
        local_do=True,
        q_rope_cs_blk=q_rope_cs_blk,
        bwd_mxu_fp8=bwd_mxu_fp8,
        interpret=interpret,
    )
    if stage_slots:
      (
          dq_mla_full,
          dl_i,
          dq_idx_full,
          dw_idx_full,
          dk_idx_part,
          o_c,
          free_stage[ci],
      ) = bwd_res
    else:
      dq_mla_full, dl_i, dq_idx_full, dw_idx_full, dk_idx_part, o_c = bwd_res
    dq_tok = dq_mla_full[0][blk_off : blk_off + 1, :1, :1]

    o_c_3d = o_c.reshape(t_c, h, d_nope).astype(jnp.bfloat16)
    dw_uv_acc = dw_uv_acc + jnp.einsum(
        "thd,thc->hdc", do_bshd_c, o_c_3d, preferred_element_type=jnp.float32
    )
    dw_tok = dw_uv_acc[:1, :1, :1]

    keys_i = vjp_k.scatter_rows(chunk_meta, s)
    if use_sc:
      assert dkv_acc is not None and chunk_meta.x_ranges_fine is not None
      dkv_acc = vjp_k.sc_scatter_add_det_inplace(
          [dl_i],
          [keys_i],
          [chunk_meta.x_ranges_fine],
          dkv_acc,
          key_tile=eff_scatter_key_tile,
          rows_per_desc=16,
          load_slots=load_slots_mla,
          deps=() if dkv_tok is None else (dkv_tok,),
          fence=True,
      )
      dkv_tok = dkv_acc[:1, :1]
      dkv_hist.append(dkv_tok)
      if with_kl:
        assert dk_idx_acc is not None and dk_idx_part is not None
        dki_batch.append((dk_idx_part, keys_i, chunk_meta.x_ranges_fine))
        if (
            len(dki_batch) >= _DK_IDX_SCATTER_BATCH
            or ci == len(precomputed_metas) - 1
        ):
          dk_idx_acc = vjp_k.sc_scatter_add_det_inplace(
              [p[0] for p in dki_batch],
              [p[1] for p in dki_batch],
              [p[2] for p in dki_batch],
              dk_idx_acc,
              key_tile=eff_scatter_key_tile,
              rows_per_desc=16,
              load_slots=load_slots_idx,
              deps=() if dk_idx_tok is None else (dk_idx_tok,),
              fence=True,
          )
          dk_idx_tok = dk_idx_acc[:1, :1]
          dki_batch.clear()
    else:
      dkv_chunk = vjp_k.reduce_dl_xla(dl_i, keys_i, chunk_meta, s, d_tot)
      dkv_acc = dkv_chunk if dkv_acc is None else (dkv_acc + dkv_chunk)
      if with_kl:
        assert dk_idx_part is not None
        dki_chunk = vjp_k.reduce_dl_xla(
            dk_idx_part, keys_i, chunk_meta, s, d_idx
        )
        dk_idx_acc = (
            dki_chunk if dk_idx_acc is None else (dk_idx_acc + dki_chunk)
        )

  assert dq_mla_full is not None and dkv_acc is not None
  dqn_out = dq_mla_full[0].reshape(t, h, d_nope)
  dqr_out = dq_mla_full[1].reshape(t, h, d_rope)
  dckv_out = dkv_acc[:s, :d_nope].astype(ckv_i.dtype)
  dkr_out = dkv_acc[:s, d_nope:d_tot].astype(kr_i.dtype)
  if with_kl:
    assert (
        dq_idx_full is not None
        and dw_idx_full is not None
        and dk_idx_acc is not None
        and ki_i is not None
        and wi_i is not None
    )
    return (
        dqn_out,
        dqr_out,
        dckv_out,
        dkr_out,
        dw_uv_acc,
        dq_idx_full.reshape(t, h_idx, d_idx),
        dk_idx_acc[:s, :d_idx].astype(ki_i.dtype),
        dw_idx_full.reshape(t, h_idx).astype(wi_i.dtype),
    )
  return dqn_out, dqr_out, dckv_out, dkr_out, dw_uv_acc, None, None, None


def sparse_mla_block_shared_wuv_bwd_fp8_jax(
    q_nope: jax.Array,           # [B, T, H, D_nope]
    q_rope: jax.Array,           # [B, T, H, D_rope]
    c_kv: jax.Array,             # [B, S, D_nope]
    k_rope: jax.Array,           # [B, S, D_rope]
    w_uv: jax.Array,             # [H, D_v, D_nope]
    q_idx: jax.Array | None,     # [B, T, H_idx, D_idx]
    k_idx: jax.Array | None,     # [B, S, D_idx]
    w_idx: jax.Array | None,     # [B, T, H_idx]
    topk_block: jax.Array,       # [B, T // qb, K] int32
    q_pos: jax.Array,            # [B, T] int32
    q_seg: jax.Array,            # [B, T] int32
    k_pos: jax.Array | None,     # [B, S] int32
    k_seg: jax.Array,            # [B, S] int32
    o_q_i8: jax.Array,           # [B, T, H * D_v] int8 or bf16
    o_scale: jax.Array | None,   # [B, T, H, 1] f32 (None for pure BF16)
    lse: jax.Array,              # [B, T, H] f32
    do_bshd_flat: jax.Array,     # [B, T, H * D_v]
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    *,
    q_rope_cos: jax.Array | None = None,
    q_rope_sin: jax.Array | None = None,
    k_pos_is_iota: bool = True,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    use_sparse_core: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
  """Block-Shared SparseMLA + fused ``w_uv`` (+ optional KL) bwd from e4m3 ``o_q``."""
  if (q_rope_cos is None) != (q_rope_sin is None):
    raise ValueError(
        "q_rope_cos and q_rope_sin must both be provided or both None."
    )
  b, t, h, d_nope = q_nope.shape
  s = c_kv.shape[1]
  d_rope = k_rope.shape[2]
  d_v = w_uv.shape[1]
  k_pad = fwd_k.align_up(topk_block.shape[2], seg)
  with_kl = bool(
      kl_scale > 0.0
      and q_idx is not None
      and k_idx is not None
      and w_idx is not None
  )
  if k_pad > 4096 or (qb * h) % 8 != 0:
    raise ValueError(
        "Block-Shared save_output_fp8=True requires k_pad <= 4096 and "
        f"(qb * H) % 8 == 0, got k_pad={k_pad}, qb={qb}, H={h}."
    )
  if with_kl:
    assert q_idx is not None
    h_idx, d_idx = q_idx.shape[2], q_idx.shape[3]
    if (qb * h_idx) % 8 != 0 or d_idx % 128 != 0:
      raise ValueError(
          "Block-Shared save_output_fp8=True with KL requires "
          f"(qb * H_idx) % 8 == 0 and D_idx % 128 == 0, got qb={qb}, "
          f"H_idx={h_idx}, D_idx={d_idx}."
      )
  else:
    h_idx = d_idx = 0

  nb = t // qb
  num_chunks = _resolve_block_shared_num_chunks(nb, k_pad, seg)
  subt_bwd = _select_subt_bwd(qb, h, seg)
  use_sc = (
      fwd_k.has_sparse_core() if use_sparse_core is None else use_sparse_core
  )
  eff_scatter_key_tile = _resolve_scatter_key_tile(s, use_sc, scatter_key_tile)
  if use_sc:
    _, ncores, _ = vjp_k._sc_geometry()  # pylint: disable=protected-access
    s_pad = fwd_k.align_up(s, eff_scatter_key_tile * ncores)
  else:
    s_pad = s

  def _build_ms(tb_i, qp_i, qs_i, kp_i, ks_i):
    ms = fwd_k.build_block_shared_metas(
        tb_i,
        qp_i,
        qs_i,
        None if k_pos_is_iota else kp_i,
        ks_i,
        num_keys=s,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        build_x_keys=use_sc,
        k_pos_is_iota=k_pos_is_iota,
    )
    if use_sc:
      return vjp_k.attach_bwd_meta(ms, s, key_tile=eff_scatter_key_tile)
    return ms

  kp_arr = (
      jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
      if k_pos is None
      else k_pos
  )

  if b == 1:
    ms0 = _build_ms(topk_block[0], q_pos[0], q_seg[0], kp_arr[0], k_seg[0])
    dqn, dqr, dckv, dkr, dw_uv_f32, dqi, dki, dwi = (
        _run_block_shared_wuv_bwd_seq(
            q_nope[0],
            q_rope[0],
            c_kv[0],
            k_rope[0],
            w_uv,
            None if not with_kl else q_idx[0],
            None if not with_kl else k_idx[0],
            None if not with_kl else w_idx[0],
            o_q_i8[0],
            None if o_scale is None else o_scale[0],
            lse[0],
            do_bshd_flat[0],
            scale=scale,
            kl_scale=kl_scale,
            with_kl=with_kl,
            qb=qb,
            seg=seg,
            num_chunks=num_chunks,
            subt_bwd=subt_bwd,
            use_sc=use_sc,
            use_sparse_core=use_sparse_core,
            precomputed_metas=ms0,
            q_rope_cos=None if q_rope_cos is None else q_rope_cos[0],
            q_rope_sin=None if q_rope_sin is None else q_rope_sin[0],
            scatter_key_tile=eff_scatter_key_tile,
            bwd_mxu_fp8=bwd_mxu_fp8,
            interpret=interpret,
        )
    )
    dw_uv_out = dw_uv_f32.astype(w_uv.dtype)
    if with_kl:
      assert dqi is not None and dki is not None and dwi is not None
      return (
          dqn[None],
          dqr[None],
          dckv[None],
          dkr[None],
          dw_uv_out,
          dqi[None],
          dki[None],
          dwi[None],
      )
    return dqn[None], dqr[None], dckv[None], dkr[None], dw_uv_out

  batched_ms = jax.vmap(_build_ms)(topk_block, q_pos, q_seg, kp_arr, k_seg)

  if b <= 16:
    d_tot = d_nope + d_rope
    dlw = vjp_k.dl_row_width(d_nope, d_rope)
    nb_c = nb // num_chunks
    t_c = nb_c * qb
    m_rows = qb * h
    if use_sc:
      load_slots_mla = vjp_k.default_scatter_load_slots(
          dlw, key_tile=eff_scatter_key_tile, rows_per_desc=16
      )
      load_slots_idx = (
          vjp_k.default_scatter_load_slots(
              d_idx, key_tile=eff_scatter_key_tile, rows_per_desc=16
          )
          if with_kl
          else 4
      )
    else:
      load_slots_mla = 4
      load_slots_idx = 4

    qn_all = q_nope.reshape(b * nb, m_rows, d_nope)
    qr_all = q_rope.reshape(b * nb, m_rows, d_rope)
    q_rope_cs_all = (
        fwd_k.pack_q_rope_cos_sin(
            q_rope_cos.reshape(b * t, d_rope),
            q_rope_sin.reshape(b * t, d_rope),
            b * nb,
            qb,
        )
        if q_rope_cos is not None and q_rope_sin is not None
        else None
    )
    lse_all = lse.reshape(b * nb, m_rows, 1).astype(jnp.float32)
    do_all_4d = do_bshd_flat.reshape(b, t, h, d_v).astype(jnp.bfloat16)
    delta_all = _delta_from_saved_output(
        o_q_i8,
        o_scale,
        do_bshd_flat,
        q_nope.dtype,
        h=h,
        d_v=d_v,
        use_pallas=not interpret,
        interpret=interpret,
    ).reshape(b * nb, m_rows, 1)
    w_uv_bf16 = w_uv.astype(jnp.bfloat16)

    if with_kl:
      assert q_idx is not None and k_idx is not None and w_idx is not None
      q_idx_all: jax.Array | None = q_idx.reshape(b * nb, qb * h_idx, d_idx)
      w_idx_all: jax.Array | None = w_idx.astype(jnp.float32).reshape(
          b * nb, qb * h_idx, 1
      )
      packed_all = fwd_k.pack_latent_with_indexer_padded(
          c_kv.reshape(b * s, d_nope),
          k_rope.reshape(b * s, d_rope),
          k_idx.reshape(b * s, d_idx),
      ).reshape(b, s, -1)
    else:
      q_idx_all = w_idx_all = None
      packed_all = fwd_k.pack_latent_padded(
          c_kv.reshape(b * s, d_nope),
          k_rope.reshape(b * s, d_rope),
      ).reshape(b, s, -1)

    inflight = 2
    total_steps = b * num_chunks
    stage_slots = total_steps > inflight
    free_stage: dict[int, jax.Array] = {}
    dq_mla_full: tuple[jax.Array, jax.Array] | None = None
    dq_idx_full: jax.Array | None = None
    dw_idx_full: jax.Array | None = None
    dq_tok: jax.Array | None = None
    dw_tok: jax.Array | None = None
    dkv_tok: jax.Array | None = None
    dk_idx_tok: jax.Array | None = None
    dkv_hist: list[jax.Array] = []
    dckv_list: list[jax.Array] = []
    dkr_list: list[jax.Array] = []
    dki_list: list[jax.Array] = []
    dw_uv_acc = jnp.zeros((h, d_v, d_nope), dtype=jnp.float32)

    for bi in range(b):
      packed_b = packed_all[bi]
      do_b = do_all_4d[bi]
      dkv_acc: jax.Array | None = (
          jnp.zeros((s_pad, dlw), dtype=jnp.float32) if use_sc else None
      )
      dk_idx_acc: jax.Array | None = (
          jnp.zeros((s_pad, d_idx), dtype=jnp.float32)
          if (use_sc and with_kl)
          else None
      )
      dki_batch: list[tuple[jax.Array, jax.Array, jax.Array]] = []
      for ci in range(num_chunks):
        step_idx = bi * num_chunks + ci
        chunk_meta = jax.tree.map(lambda x, _bi=bi: x[_bi], batched_ms[ci])
        blk_off = bi * nb + ci * nb_c
        t0 = ci * t_c
        t1 = t0 + t_c
        rows_idx = chunk_meta.x_rows
        if inflight > 0 and step_idx >= inflight + 1 and dkv_hist:
          rows_idx = vjp_k.after(rows_idx, dkv_hist[step_idx - inflight - 1])
        slot = (
            free_stage.pop(step_idx - inflight)
            if stage_slots and step_idx >= inflight
            else None
        )
        staged_kv = fwd_k.stage_latent_rows(
            packed_b,
            rows_idx,
            chunk_meta.num_seg * seg,
            out=slot,
            use_sparse_core=use_sparse_core,
        )
        do_bshd_c = do_b[t0:t1]
        if dw_tok is not None:
          do_bshd_c = vjp_k.after(do_bshd_c, dw_tok)
        do_latent_c = _project_do_to_latent(do_bshd_c, w_uv_bf16).reshape(
            nb_c, m_rows, d_nope
        )

        if dq_mla_full is None:
          prev_all = None
        elif with_kl:
          assert dq_idx_full is not None and dw_idx_full is not None
          prev_all = (dq_mla_full[0], dq_mla_full[1], dq_idx_full, dw_idx_full)
        else:
          prev_all = (dq_mla_full[0], dq_mla_full[1])

        bwd_res = vjp_k.bwd_staged_block_shared_joint_kl(
            qn_all,
            qr_all,
            staged_kv,
            chunk_meta,
            lse_all,
            delta_all,
            do_latent_c,
            q_idx_all,
            w_idx_all,
            d_nope=d_nope,
            d_rope=d_rope,
            h_idx=h_idx,
            d_idx=d_idx,
            sm_scale=float(scale),
            kl_scale=float(kl_scale),
            subt=subt_bwd,
            blk_off=blk_off,
            prev=prev_all,
            dep=dq_tok,
            pass_staged=stage_slots,
            with_kl=with_kl,
            return_o=True,
            local_do=True,
            q_rope_cs_blk=q_rope_cs_all,
            bwd_mxu_fp8=bwd_mxu_fp8,
            interpret=interpret,
        )
        if stage_slots:
          (
              dq_mla_full,
              dl_i,
              dq_idx_full,
              dw_idx_full,
              dk_idx_part,
              o_c,
              free_stage[step_idx],
          ) = bwd_res
        else:
          dq_mla_full, dl_i, dq_idx_full, dw_idx_full, dk_idx_part, o_c = (
              bwd_res
          )
        dq_tok = dq_mla_full[0][blk_off : blk_off + 1, :1, :1]

        o_c_3d = o_c.reshape(t_c, h, d_nope).astype(jnp.bfloat16)
        dw_uv_acc = dw_uv_acc + jnp.einsum(
            "thd,thc->hdc",
            do_bshd_c,
            o_c_3d,
            preferred_element_type=jnp.float32,
        )
        dw_tok = dw_uv_acc[:1, :1, :1]

        keys_i = vjp_k.scatter_rows(chunk_meta, s)
        if use_sc:
          assert dkv_acc is not None and chunk_meta.x_ranges_fine is not None
          dkv_acc = vjp_k.sc_scatter_add_det_inplace(
              [dl_i],
              [keys_i],
              [chunk_meta.x_ranges_fine],
              dkv_acc,
              key_tile=eff_scatter_key_tile,
              rows_per_desc=16,
              load_slots=load_slots_mla,
              deps=() if dkv_tok is None else (dkv_tok,),
              fence=True,
          )
          dkv_tok = dkv_acc[:1, :1]
          dkv_hist.append(dkv_tok)
          if with_kl:
            assert dk_idx_acc is not None and dk_idx_part is not None
            dki_batch.append((dk_idx_part, keys_i, chunk_meta.x_ranges_fine))
            if (
                len(dki_batch) >= _DK_IDX_SCATTER_BATCH
                or ci == num_chunks - 1
            ):
              dk_idx_acc = vjp_k.sc_scatter_add_det_inplace(
                  [p[0] for p in dki_batch],
                  [p[1] for p in dki_batch],
                  [p[2] for p in dki_batch],
                  dk_idx_acc,
                  key_tile=eff_scatter_key_tile,
                  rows_per_desc=16,
                  load_slots=load_slots_idx,
                  deps=() if dk_idx_tok is None else (dk_idx_tok,),
                  fence=True,
              )
              dk_idx_tok = dk_idx_acc[:1, :1]
              dki_batch.clear()
        else:
          dkv_chunk = vjp_k.reduce_dl_xla(dl_i, keys_i, chunk_meta, s, d_tot)
          dkv_acc = dkv_chunk if dkv_acc is None else (dkv_acc + dkv_chunk)
          if with_kl:
            assert dk_idx_part is not None
            dki_chunk = vjp_k.reduce_dl_xla(
                dk_idx_part, keys_i, chunk_meta, s, d_idx
            )
            dk_idx_acc = (
                dki_chunk if dk_idx_acc is None else (dk_idx_acc + dki_chunk)
            )
      assert dkv_acc is not None
      dckv_list.append(dkv_acc[:s, :d_nope].astype(c_kv.dtype))
      dkr_list.append(dkv_acc[:s, d_nope:d_tot].astype(k_rope.dtype))
      if with_kl:
        assert dk_idx_acc is not None and k_idx is not None
        dki_list.append(dk_idx_acc[:s, :d_idx].astype(k_idx.dtype))

    assert dq_mla_full is not None
    dw_uv_out = dw_uv_acc.astype(w_uv.dtype)
    if with_kl:
      assert dq_idx_full is not None and dw_idx_full is not None and w_idx is not None
      return (
          dq_mla_full[0].reshape(b, t, h, d_nope),
          dq_mla_full[1].reshape(b, t, h, d_rope),
          jnp.stack(dckv_list, axis=0),
          jnp.stack(dkr_list, axis=0),
          dw_uv_out,
          dq_idx_full.reshape(b, t, h_idx, d_idx),
          jnp.stack(dki_list, axis=0),
          dw_idx_full.reshape(b, t, h_idx).astype(w_idx.dtype),
      )
    return (
        dq_mla_full[0].reshape(b, t, h, d_nope),
        dq_mla_full[1].reshape(b, t, h, d_rope),
        jnp.stack(dckv_list, axis=0),
        jnp.stack(dkr_list, axis=0),
        dw_uv_out,
    )

  dw_init = jnp.zeros((h, d_v, d_nope), dtype=jnp.float32)
  if with_kl:
    assert q_idx is not None and k_idx is not None and w_idx is not None

    def _scan_bs_kl(dw_carry, item):
      it = iter(item)
      qn_i, qr_i, ckv_i, kr_i, qi_i, ki_i, wi_i, oq_i = (
          next(it) for _ in range(8)
      )
      osc_i = None if o_scale is None else next(it)
      lse_i, do_i, ms_i = next(it), next(it), next(it)
      qcos_i = None if q_rope_cos is None else next(it)
      qsin_i = None if q_rope_cos is None else next(it)
      dqn_i, dqr_i, dckv_i, dkr_i, dw_i, dqi_i, dki_i, dwi_i = (
          _run_block_shared_wuv_bwd_seq(
              qn_i, qr_i, ckv_i, kr_i, w_uv, qi_i, ki_i, wi_i,
              oq_i, osc_i, lse_i, do_i,
              scale=scale,
              kl_scale=kl_scale,
              with_kl=True,
              qb=qb,
              seg=seg,
              num_chunks=num_chunks,
              subt_bwd=subt_bwd,
              use_sc=use_sc,
              use_sparse_core=use_sparse_core,
              precomputed_metas=ms_i,
              q_rope_cos=qcos_i,
              q_rope_sin=qsin_i,
              scatter_key_tile=eff_scatter_key_tile,
              bwd_mxu_fp8=bwd_mxu_fp8,
              interpret=interpret,
          )
      )
      return dw_carry + dw_i, (dqn_i, dqr_i, dckv_i, dkr_i, dqi_i, dki_i, dwi_i)

    xs_bs_kl_list: list[Any] = [
        q_nope, q_rope, c_kv, k_rope, q_idx, k_idx, w_idx, o_q_i8
    ]
    if o_scale is not None:
      xs_bs_kl_list.append(o_scale)
    xs_bs_kl_list.extend([lse, do_bshd_flat, batched_ms])
    if q_rope_cos is not None:
      assert q_rope_sin is not None
      xs_bs_kl_list.extend([q_rope_cos, q_rope_sin])
    dw_sum, (dqn, dqr, dckv, dkr, dqi, dki, dwi) = lax.scan(
        _scan_bs_kl, dw_init, tuple(xs_bs_kl_list)
    )
    return dqn, dqr, dckv, dkr, dw_sum.astype(w_uv.dtype), dqi, dki, dwi

  def _scan_bs_nokl(dw_carry, item):
    it = iter(item)
    qn_i, qr_i, ckv_i, kr_i, oq_i = (next(it) for _ in range(5))
    osc_i = None if o_scale is None else next(it)
    lse_i, do_i, ms_i = next(it), next(it), next(it)
    qcos_i = None if q_rope_cos is None else next(it)
    qsin_i = None if q_rope_cos is None else next(it)
    dqn_i, dqr_i, dckv_i, dkr_i, dw_i, _, _, _ = _run_block_shared_wuv_bwd_seq(
        qn_i, qr_i, ckv_i, kr_i, w_uv, None, None, None,
        oq_i, osc_i, lse_i, do_i,
        scale=scale,
        kl_scale=0.0,
        with_kl=False,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        subt_bwd=subt_bwd,
        use_sc=use_sc,
        use_sparse_core=use_sparse_core,
        precomputed_metas=ms_i,
        q_rope_cos=qcos_i,
        q_rope_sin=qsin_i,
        scatter_key_tile=eff_scatter_key_tile,
        bwd_mxu_fp8=bwd_mxu_fp8,
        interpret=interpret,
    )
    return dw_carry + dw_i, (dqn_i, dqr_i, dckv_i, dkr_i)

  xs_bs_nokl_list: list[Any] = [q_nope, q_rope, c_kv, k_rope, o_q_i8]
  if o_scale is not None:
    xs_bs_nokl_list.append(o_scale)
  xs_bs_nokl_list.extend([lse, do_bshd_flat, batched_ms])
  if q_rope_cos is not None:
    assert q_rope_sin is not None
    xs_bs_nokl_list.extend([q_rope_cos, q_rope_sin])
  dw_sum, (dqn, dqr, dckv, dkr) = lax.scan(
      _scan_bs_nokl, dw_init, tuple(xs_bs_nokl_list)
  )
  return dqn, dqr, dckv, dkr, dw_sum.astype(w_uv.dtype)


# -----------------------------------------------------------------------------
# PyTorch jax_op registration & autograd wrapper.
# -----------------------------------------------------------------------------


def _jax_sparse_mla_absorbed_fwd(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    topk_indices: jax.Array,
    scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
    aligned_split_bwd: bool,
) -> tuple[jax.Array, jax.Array]:
  del scatter_key_tile, bwd_mxu_fp8, aligned_split_bwd
  return sparse_mla_absorbed_fwd_jax(
      q_nope, q_rope, c_kv, k_rope, topk_indices, scale, qb, seg
  )


def _jax_sparse_mla_bwd_only(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    topk_indices: jax.Array,
    o_latent: jax.Array,
    lse: jax.Array,
    do_latent: jax.Array,
    scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
    aligned_split_bwd: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  return sparse_mla_absorbed_bwd_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      topk_indices,
      o_latent,
      lse,
      do_latent,
      scale,
      qb,
      seg,
      scatter_key_tile=None if scatter_key_tile <= 0 else scatter_key_tile,
      bwd_mxu_fp8=bwd_mxu_fp8,
      aligned_split_bwd=aligned_split_bwd,
  )


def _jax_sparse_mla_joint_fwd(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    topk_indices: jax.Array,
    lse_q: jax.Array,
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
    aligned_split_bwd: bool,
) -> tuple[jax.Array, jax.Array]:
  del (
      q_idx,
      k_idx,
      w_idx,
      lse_q,
      kl_scale,
      scatter_key_tile,
      bwd_mxu_fp8,
      aligned_split_bwd,
  )
  return sparse_mla_absorbed_fwd_jax(
      q_nope, q_rope, c_kv, k_rope, topk_indices, scale, qb, seg
  )


def _jax_sparse_mla_joint_kl_bwd(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    topk_indices: jax.Array,
    lse_q: jax.Array,
    o_latent: jax.Array,
    lse: jax.Array,
    do_latent: jax.Array,
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
    aligned_split_bwd: bool,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  return sparse_mla_absorbed_joint_kl_bwd_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      q_idx,
      k_idx,
      w_idx,
      topk_indices,
      lse_q,
      o_latent,
      lse,
      do_latent,
      scale,
      kl_scale,
      qb,
      seg,
      scatter_key_tile=None if scatter_key_tile <= 0 else scatter_key_tile,
      bwd_mxu_fp8=bwd_mxu_fp8,
      aligned_split_bwd=aligned_split_bwd,
  )


def _jax_sparse_mla_block_shared_joint_fwd(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    topk_block: jax.Array,
    q_pos: jax.Array,
    q_seg: jax.Array,
    k_seg: jax.Array,
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
) -> tuple[jax.Array, jax.Array]:
  del q_idx, k_idx, w_idx, kl_scale, scatter_key_tile, bwd_mxu_fp8
  return sparse_mla_block_shared_fwd_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      topk_block,
      q_pos,
      q_seg,
      None,
      k_seg,
      scale,
      qb,
      seg,
      k_pos_is_iota=True,
  )


def _jax_sparse_mla_block_shared_fwd(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    topk_block: jax.Array,
    q_pos: jax.Array,
    q_seg: jax.Array,
    k_seg: jax.Array,
    scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
) -> tuple[jax.Array, jax.Array]:
  del scatter_key_tile, bwd_mxu_fp8
  return sparse_mla_block_shared_fwd_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      topk_block,
      q_pos,
      q_seg,
      None,
      k_seg,
      scale,
      qb,
      seg,
      k_pos_is_iota=True,
  )


def _jax_sparse_mla_block_shared_bwd_only(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    topk_block: jax.Array,
    q_pos: jax.Array,
    q_seg: jax.Array,
    k_seg: jax.Array,
    o_latent: jax.Array,
    lse: jax.Array,
    do_latent: jax.Array,
    scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  return sparse_mla_block_shared_bwd_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      topk_block,
      q_pos,
      q_seg,
      None,
      k_seg,
      o_latent,
      lse,
      do_latent,
      scale,
      qb,
      seg,
      k_pos_is_iota=True,
      scatter_key_tile=None if scatter_key_tile <= 0 else scatter_key_tile,
      bwd_mxu_fp8=bwd_mxu_fp8,
  )


def _jax_sparse_mla_block_shared_joint_kl_bwd(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    topk_block: jax.Array,
    q_pos: jax.Array,
    q_seg: jax.Array,
    k_seg: jax.Array,
    o_latent: jax.Array,
    lse: jax.Array,
    do_latent: jax.Array,
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  return sparse_mla_block_shared_joint_kl_bwd_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      q_idx,
      k_idx,
      w_idx,
      topk_block,
      q_pos,
      q_seg,
      None,
      k_seg,
      o_latent,
      lse,
      do_latent,
      scale,
      kl_scale,
      qb,
      seg,
      k_pos_is_iota=True,
      scatter_key_tile=None if scatter_key_tile <= 0 else scatter_key_tile,
      bwd_mxu_fp8=bwd_mxu_fp8,
  )


sparse_mla_absorbed_fwd_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::sparse_mla_absorbed_fwd", _jax_sparse_mla_absorbed_fwd
    )
)
sparse_mla_bwd_only_op: torch._library.custom_ops.CustomOpDef = pallas.jax_op(
    "pallas::sparse_mla_absorbed_bwd_only", _jax_sparse_mla_bwd_only
)
sparse_mla_joint_fwd_op: torch._library.custom_ops.CustomOpDef = pallas.jax_op(
    "pallas::sparse_mla_absorbed_joint_fwd", _jax_sparse_mla_joint_fwd
)
sparse_mla_joint_kl_bwd_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::sparse_mla_absorbed_joint_kl_bwd", _jax_sparse_mla_joint_kl_bwd
    )
)
sparse_mla_block_shared_joint_fwd_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::sparse_mla_block_shared_joint_fwd",
        _jax_sparse_mla_block_shared_joint_fwd,
    )
)
sparse_mla_block_shared_fwd_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::sparse_mla_block_shared_fwd",
        _jax_sparse_mla_block_shared_fwd,
    )
)
sparse_mla_block_shared_bwd_only_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::sparse_mla_block_shared_bwd_only",
        _jax_sparse_mla_block_shared_bwd_only,
    )
)
sparse_mla_block_shared_joint_kl_bwd_op: (
    torch._library.custom_ops.CustomOpDef
) = pallas.jax_op(
    "pallas::sparse_mla_block_shared_joint_kl_bwd",
    _jax_sparse_mla_block_shared_joint_kl_bwd,
)


def _joint_setup_context(ctx, inputs, output, **kwargs):
  del kwargs
  (
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      q_idx,
      k_idx,
      w_idx,
      topk_indices,
      lse_q,
      scale,
      kl_scale,
      qb,
      seg,
      scatter_key_tile,
      bwd_mxu_fp8,
      aligned_split_bwd,
  ) = inputs
  o_latent, lse = output
  ctx.save_for_backward(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      q_idx,
      k_idx,
      w_idx,
      topk_indices,
      lse_q,
      o_latent,
      lse,
  )
  ctx.meta = (
      scale,
      kl_scale,
      qb,
      seg,
      scatter_key_tile,
      bwd_mxu_fp8,
      aligned_split_bwd,
  )


def _joint_backward(ctx, grad_o, grad_lse):
  del grad_lse
  (
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      q_idx,
      k_idx,
      w_idx,
      topk_indices,
      lse_q,
      o_latent,
      lse,
  ) = ctx.saved_tensors
  (
      scale,
      kl_scale,
      qb,
      seg,
      scatter_key_tile,
      bwd_mxu_fp8,
      aligned_split_bwd,
  ) = ctx.meta
  grad_o_c = grad_o.contiguous()
  with spmd.no_typecheck():
    if kl_scale > 0.0:
      dq_n, dq_r, dc_kv, dk_r, dq_i, dk_i, dw_i = sparse_mla_joint_kl_bwd_op(
          q_nope,
          q_rope,
          c_kv,
          k_rope,
          q_idx,
          k_idx,
          w_idx,
          topk_indices,
          lse_q,
          o_latent,
          lse,
          grad_o_c,
          scale,
          kl_scale,
          qb,
          seg,
          scatter_key_tile,
          bwd_mxu_fp8,
          aligned_split_bwd,
      )
      return (dq_n, dq_r, dc_kv, dk_r, dq_i, dk_i, dw_i) + (None,) * 9
    dq_n, dq_r, dc_kv, dk_r = sparse_mla_bwd_only_op(
        q_nope,
        q_rope,
        c_kv,
        k_rope,
        topk_indices,
        o_latent,
        lse,
        grad_o_c,
        scale,
        qb,
        seg,
        scatter_key_tile,
        bwd_mxu_fp8,
        aligned_split_bwd,
    )
  return (dq_n, dq_r, dc_kv, dk_r) + (None,) * 12


sparse_mla_joint_fwd_op.register_autograd(
    _joint_backward, setup_context=_joint_setup_context
)


def _absorbed_fwd_setup_context(ctx, inputs, output, **kwargs):
  del kwargs
  (
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      topk_indices,
      scale,
      qb,
      seg,
      scatter_key_tile,
      bwd_mxu_fp8,
      aligned_split_bwd,
  ) = inputs
  o_latent, lse = output
  ctx.save_for_backward(
      q_nope, q_rope, c_kv, k_rope, topk_indices, o_latent, lse
  )
  ctx.meta = (scale, qb, seg, scatter_key_tile, bwd_mxu_fp8, aligned_split_bwd)


def _absorbed_fwd_backward(ctx, grad_o, grad_lse):
  del grad_lse
  q_nope, q_rope, c_kv, k_rope, topk_indices, o_latent, lse = ctx.saved_tensors
  scale, qb, seg, scatter_key_tile, bwd_mxu_fp8, aligned_split_bwd = ctx.meta
  with spmd.no_typecheck():
    dq_n, dq_r, dc_kv, dk_r = sparse_mla_bwd_only_op(
        q_nope,
        q_rope,
        c_kv,
        k_rope,
        topk_indices,
        o_latent,
        lse,
        grad_o.contiguous(),
        scale,
        qb,
        seg,
        scatter_key_tile,
        bwd_mxu_fp8,
        aligned_split_bwd,
    )
  return (dq_n, dq_r, dc_kv, dk_r) + (None,) * 7


sparse_mla_absorbed_fwd_op.register_autograd(
    _absorbed_fwd_backward, setup_context=_absorbed_fwd_setup_context
)


def _bs_joint_setup_context(ctx, inputs, output, **kwargs):
  del kwargs
  (
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      q_idx,
      k_idx,
      w_idx,
      topk_block,
      q_pos,
      q_seg,
      k_seg,
      scale,
      kl_scale,
      qb,
      seg,
      scatter_key_tile,
      bwd_mxu_fp8,
  ) = inputs
  o_latent, lse = output
  ctx.save_for_backward(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      q_idx,
      k_idx,
      w_idx,
      topk_block,
      q_pos,
      q_seg,
      k_seg,
      o_latent,
      lse,
  )
  ctx.meta = (scale, kl_scale, qb, seg, scatter_key_tile, bwd_mxu_fp8)


def _bs_joint_backward(ctx, grad_o, grad_lse):
  del grad_lse
  (
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      q_idx,
      k_idx,
      w_idx,
      topk_block,
      q_pos,
      q_seg,
      k_seg,
      o_latent,
      lse,
  ) = ctx.saved_tensors
  scale, kl_scale, qb, seg, scatter_key_tile, bwd_mxu_fp8 = ctx.meta
  grad_o_c = grad_o.contiguous()
  with spmd.no_typecheck():
    if kl_scale > 0.0:
      dq_n, dq_r, dc_kv, dk_r, dq_i, dk_i, dw_i = (
          sparse_mla_block_shared_joint_kl_bwd_op(
              q_nope,
              q_rope,
              c_kv,
              k_rope,
              q_idx,
              k_idx,
              w_idx,
              topk_block,
              q_pos,
              q_seg,
              k_seg,
              o_latent,
              lse,
              grad_o_c,
              scale,
              kl_scale,
              qb,
              seg,
              scatter_key_tile,
              bwd_mxu_fp8,
          )
      )
      return (dq_n, dq_r, dc_kv, dk_r, dq_i, dk_i, dw_i) + (None,) * 10
    dq_n, dq_r, dc_kv, dk_r = sparse_mla_block_shared_bwd_only_op(
        q_nope,
        q_rope,
        c_kv,
        k_rope,
        topk_block,
        q_pos,
        q_seg,
        k_seg,
        o_latent,
        lse,
        grad_o_c,
        scale,
        qb,
        seg,
        scatter_key_tile,
        bwd_mxu_fp8,
    )
  return (dq_n, dq_r, dc_kv, dk_r) + (None,) * 13


sparse_mla_block_shared_joint_fwd_op.register_autograd(
    _bs_joint_backward, setup_context=_bs_joint_setup_context
)


def _bs_fwd_setup_context(ctx, inputs, output, **kwargs):
  del kwargs
  (
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      topk_block,
      q_pos,
      q_seg,
      k_seg,
      scale,
      qb,
      seg,
      scatter_key_tile,
      bwd_mxu_fp8,
  ) = inputs
  o_latent, lse = output
  ctx.save_for_backward(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      topk_block,
      q_pos,
      q_seg,
      k_seg,
      o_latent,
      lse,
  )
  ctx.meta = (scale, qb, seg, scatter_key_tile, bwd_mxu_fp8)


def _bs_fwd_backward(ctx, grad_o, grad_lse):
  del grad_lse
  (
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      topk_block,
      q_pos,
      q_seg,
      k_seg,
      o_latent,
      lse,
  ) = ctx.saved_tensors
  scale, qb, seg, scatter_key_tile, bwd_mxu_fp8 = ctx.meta
  with spmd.no_typecheck():
    dq_n, dq_r, dc_kv, dk_r = sparse_mla_block_shared_bwd_only_op(
        q_nope,
        q_rope,
        c_kv,
        k_rope,
        topk_block,
        q_pos,
        q_seg,
        k_seg,
        o_latent,
        lse,
        grad_o.contiguous(),
        scale,
        qb,
        seg,
        scatter_key_tile,
        bwd_mxu_fp8,
    )
  return (dq_n, dq_r, dc_kv, dk_r) + (None,) * 9


sparse_mla_block_shared_fwd_op.register_autograd(
    _bs_fwd_backward, setup_context=_bs_fwd_setup_context
)


def sparse_mla_absorbed_fwd(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    scale: float,
    qb: int | None = None,
    seg: int | None = None,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    aligned_split_bwd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Absorbed SparseMLA forward returning ``(o_latent, lse)``."""
  t, h, d_nope = q_nope.shape[1], q_nope.shape[2], q_nope.shape[3]
  s = c_kv.shape[1]
  d_rope = k_rope.shape[2]
  k_top = topk_indices.shape[2]
  eff_qb, eff_seg = select_sparse_mla_config(
      t,
      h,
      k_top,
      d_nope,
      d_rope,
      num_keys=s,
      qb_override=qb,
      seg_override=seg,
  )
  skt = 0 if scatter_key_tile is None else int(scatter_key_tile)
  with spmd.no_typecheck():
    return sparse_mla_absorbed_fwd_op(
        q_nope.contiguous(),
        q_rope.contiguous(),
        c_kv.contiguous(),
        k_rope.contiguous(),
        topk_indices.contiguous(),
        float(scale),
        int(eff_qb),
        int(eff_seg),
        skt,
        bool(bwd_mxu_fp8),
        bool(aligned_split_bwd),
    )


def sparse_mla_absorbed(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    scale: float,
    qb: int | None = None,
    seg: int | None = None,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    aligned_split_bwd: bool = False,
) -> torch.Tensor:
  """Differentiable Absorbed SparseMLA returning ``o_latent``."""
  o_latent, _ = sparse_mla_absorbed_fwd(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      topk_indices,
      scale=scale,
      qb=qb,
      seg=seg,
      scatter_key_tile=scatter_key_tile,
      bwd_mxu_fp8=bwd_mxu_fp8,
      aligned_split_bwd=aligned_split_bwd,
  )
  return o_latent


def sparse_mla_absorbed_joint(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    q_idx: torch.Tensor | None,
    k_idx: torch.Tensor | None,
    w_idx: torch.Tensor | None,
    topk_indices: torch.Tensor,
    lse_q: torch.Tensor | None,
    *,
    scale: float,
    kl_scale: float = 0.0,
    qb: int | None = None,
    seg: int | None = None,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    aligned_split_bwd: bool = False,
) -> torch.Tensor:
  """Absorbed SparseMLA + optional single-pass fused KL backward returning ``o_latent``."""
  t, h, d_nope = q_nope.shape[1], q_nope.shape[2], q_nope.shape[3]
  s = c_kv.shape[1]
  d_rope = k_rope.shape[2]
  k_top = topk_indices.shape[2]
  eff_qb, eff_seg = select_sparse_mla_config(
      t,
      h,
      k_top,
      d_nope,
      d_rope,
      num_keys=s,
      qb_override=qb,
      seg_override=seg,
  )
  skt = 0 if scatter_key_tile is None else int(scatter_key_tile)
  with spmd.no_typecheck():
    if (
        kl_scale <= 0.0
        or q_idx is None
        or k_idx is None
        or w_idx is None
        or lse_q is None
    ):
      o_latent, _ = sparse_mla_absorbed_fwd_op(
          q_nope.contiguous(),
          q_rope.contiguous(),
          c_kv.contiguous(),
          k_rope.contiguous(),
          topk_indices.contiguous(),
          float(scale),
          int(eff_qb),
          int(eff_seg),
          skt,
          bool(bwd_mxu_fp8),
          bool(aligned_split_bwd),
      )
      return o_latent
    o_latent, _ = sparse_mla_joint_fwd_op(
        q_nope.contiguous(),
        q_rope.contiguous(),
        c_kv.contiguous(),
        k_rope.contiguous(),
        q_idx.contiguous(),
        k_idx.contiguous(),
        w_idx.float().contiguous(),
        topk_indices.contiguous(),
        lse_q.contiguous(),
        float(scale),
        float(kl_scale),
        int(eff_qb),
        int(eff_seg),
        skt,
        bool(bwd_mxu_fp8),
        bool(aligned_split_bwd),
    )
  return o_latent


def sparse_mla_block_shared_joint(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    q_idx: torch.Tensor | None,
    k_idx: torch.Tensor | None,
    w_idx: torch.Tensor | None,
    topk_block: torch.Tensor,
    q_pos: torch.Tensor,
    q_seg: torch.Tensor,
    k_seg: torch.Tensor,
    *,
    scale: float,
    block_size: int,
    kl_scale: float = 0.0,
    seg: int | None = None,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
) -> torch.Tensor:
  """Zero-union Block-Shared SparseMLA + 2-pass in-VMEM fused KL backward."""
  t, h, d_nope = q_nope.shape[1], q_nope.shape[2], q_nope.shape[3]
  s = c_kv.shape[1]
  d_rope = k_rope.shape[2]
  k_top = topk_block.shape[2]
  _, eff_seg = select_sparse_mla_config(
      t,
      h,
      k_top,
      d_nope,
      d_rope,
      num_keys=s,
      qb_override=block_size,
      seg_override=seg,
  )
  q_pos_c = q_pos.detach().to(torch.int32).contiguous()
  q_seg_c = q_seg.detach().to(torch.int32).contiguous()
  k_seg_c = k_seg.detach().to(torch.int32).contiguous()
  skt = 0 if scatter_key_tile is None else int(scatter_key_tile)
  with spmd.no_typecheck():
    if kl_scale <= 0.0 or q_idx is None or k_idx is None or w_idx is None:
      o_latent, _ = sparse_mla_block_shared_fwd_op(
          q_nope.contiguous(),
          q_rope.contiguous(),
          c_kv.contiguous(),
          k_rope.contiguous(),
          topk_block.contiguous(),
          q_pos_c,
          q_seg_c,
          k_seg_c,
          float(scale),
          int(block_size),
          int(eff_seg),
          skt,
          bool(bwd_mxu_fp8),
      )
      return o_latent
    o_latent, _ = sparse_mla_block_shared_joint_fwd_op(
        q_nope.contiguous(),
        q_rope.contiguous(),
        c_kv.contiguous(),
        k_rope.contiguous(),
        q_idx.contiguous(),
        k_idx.contiguous(),
        w_idx.float().contiguous(),
        topk_block.contiguous(),
        q_pos_c,
        q_seg_c,
        k_seg_c,
        float(scale),
        float(kl_scale),
        int(block_size),
        int(eff_seg),
        skt,
        bool(bwd_mxu_fp8),
    )
  return o_latent


# -----------------------------------------------------------------------------
# Fused w_uv + e4m3 Saved Output 3-Op Custom Ops & Autograd (Zero-Remat).
# -----------------------------------------------------------------------------


def _jax_sparse_mla_absorbed_wuv_fwd_fp8(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    w_uv: jax.Array,
    topk_indices: jax.Array,
    q_rope_cos: jax.Array | None,
    q_rope_sin: jax.Array | None,
    scale: float,
    qb: int,
    seg: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  return sparse_mla_absorbed_wuv_fwd_fp8_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      w_uv,
      topk_indices,
      scale,
      qb,
      seg,
      q_rope_cos=q_rope_cos,
      q_rope_sin=q_rope_sin,
  )


def _jax_sparse_mla_absorbed_wuv_fwd_bf16(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    w_uv: jax.Array,
    topk_indices: jax.Array,
    q_rope_cos: jax.Array | None,
    q_rope_sin: jax.Array | None,
    scale: float,
    qb: int,
    seg: int,
) -> tuple[jax.Array, jax.Array]:
  o_bf16, lse = sparse_mla_absorbed_wuv_fwd_fp8_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      w_uv,
      topk_indices,
      scale,
      qb,
      seg,
      q_rope_cos=q_rope_cos,
      q_rope_sin=q_rope_sin,
      save_bf16=True,
  )
  return o_bf16, lse


def _jax_sparse_mla_absorbed_wuv_output(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    w_uv: jax.Array,
    topk_indices: jax.Array,
    q_rope_cos: jax.Array | None,
    q_rope_sin: jax.Array | None,
    o_q_i8: jax.Array,
    o_scale: jax.Array | None,
    lse: jax.Array,
    scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
    aligned_split_bwd: bool,
) -> jax.Array:
  del (
      q_rope, c_kv, k_rope, w_uv, topk_indices, q_rope_cos, q_rope_sin,
      lse, scale, qb, seg, scatter_key_tile, bwd_mxu_fp8, aligned_split_bwd,
  )
  if o_scale is None:
    return o_q_i8
  return dequantize_output_bshd(o_q_i8, o_scale, q_nope.dtype, use_pallas=True)


def _jax_sparse_mla_absorbed_wuv_joint_output(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    w_uv: jax.Array,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    topk_indices: jax.Array,
    lse_q: jax.Array,
    q_rope_cos: jax.Array | None,
    q_rope_sin: jax.Array | None,
    o_q_i8: jax.Array,
    o_scale: jax.Array | None,
    lse: jax.Array,
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
    aligned_split_bwd: bool,
) -> jax.Array:
  del (
      q_rope, c_kv, k_rope, w_uv, q_idx, k_idx, w_idx,
      topk_indices, lse_q, q_rope_cos, q_rope_sin, lse, scale, kl_scale, qb,
      seg, scatter_key_tile, bwd_mxu_fp8, aligned_split_bwd,
  )
  if o_scale is None:
    return o_q_i8
  return dequantize_output_bshd(o_q_i8, o_scale, q_nope.dtype, use_pallas=True)


def _jax_sparse_mla_absorbed_wuv_bwd_only_fp8(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    w_uv: jax.Array,
    topk_indices: jax.Array,
    q_rope_cos: jax.Array | None,
    q_rope_sin: jax.Array | None,
    o_q_i8: jax.Array,
    o_scale: jax.Array | None,
    lse: jax.Array,
    do_bshd_flat: jax.Array,
    scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
    aligned_split_bwd: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  res = sparse_mla_absorbed_wuv_bwd_fp8_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      w_uv,
      None,
      None,
      None,
      topk_indices,
      None,
      o_q_i8,
      o_scale,
      lse,
      do_bshd_flat,
      scale,
      0.0,
      qb,
      seg,
      q_rope_cos=q_rope_cos,
      q_rope_sin=q_rope_sin,
      scatter_key_tile=None if scatter_key_tile <= 0 else scatter_key_tile,
      bwd_mxu_fp8=bwd_mxu_fp8,
      aligned_split_bwd=aligned_split_bwd,
  )
  return res[0], res[1], res[2], res[3], res[4]


def _jax_sparse_mla_absorbed_wuv_joint_kl_bwd_fp8(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    w_uv: jax.Array,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    topk_indices: jax.Array,
    lse_q: jax.Array,
    q_rope_cos: jax.Array | None,
    q_rope_sin: jax.Array | None,
    o_q_i8: jax.Array,
    o_scale: jax.Array | None,
    lse: jax.Array,
    do_bshd_flat: jax.Array,
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
    aligned_split_bwd: bool,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  res = sparse_mla_absorbed_wuv_bwd_fp8_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      w_uv,
      q_idx,
      k_idx,
      w_idx,
      topk_indices,
      lse_q,
      o_q_i8,
      o_scale,
      lse,
      do_bshd_flat,
      scale,
      kl_scale,
      qb,
      seg,
      q_rope_cos=q_rope_cos,
      q_rope_sin=q_rope_sin,
      scatter_key_tile=None if scatter_key_tile <= 0 else scatter_key_tile,
      bwd_mxu_fp8=bwd_mxu_fp8,
      aligned_split_bwd=aligned_split_bwd,
  )
  return res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7]


def _jax_sparse_mla_block_shared_wuv_fwd_fp8(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    w_uv: jax.Array,
    topk_block: jax.Array,
    q_pos: jax.Array,
    q_seg: jax.Array,
    k_seg: jax.Array,
    q_rope_cos: jax.Array | None,
    q_rope_sin: jax.Array | None,
    scale: float,
    qb: int,
    seg: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  return sparse_mla_block_shared_wuv_fwd_fp8_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      w_uv,
      topk_block,
      q_pos,
      q_seg,
      None,
      k_seg,
      scale,
      qb,
      seg,
      q_rope_cos=q_rope_cos,
      q_rope_sin=q_rope_sin,
      k_pos_is_iota=True,
  )


def _jax_sparse_mla_block_shared_wuv_fwd_bf16(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    w_uv: jax.Array,
    topk_block: jax.Array,
    q_pos: jax.Array,
    q_seg: jax.Array,
    k_seg: jax.Array,
    q_rope_cos: jax.Array | None,
    q_rope_sin: jax.Array | None,
    scale: float,
    qb: int,
    seg: int,
) -> tuple[jax.Array, jax.Array]:
  o_bf16, lse = sparse_mla_block_shared_wuv_fwd_fp8_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      w_uv,
      topk_block,
      q_pos,
      q_seg,
      None,
      k_seg,
      scale,
      qb,
      seg,
      q_rope_cos=q_rope_cos,
      q_rope_sin=q_rope_sin,
      k_pos_is_iota=True,
      save_bf16=True,
  )
  return o_bf16, lse


def _jax_sparse_mla_block_shared_wuv_output(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    w_uv: jax.Array,
    topk_block: jax.Array,
    q_pos: jax.Array,
    q_seg: jax.Array,
    k_seg: jax.Array,
    q_rope_cos: jax.Array | None,
    q_rope_sin: jax.Array | None,
    o_q_i8: jax.Array,
    o_scale: jax.Array | None,
    lse: jax.Array,
    scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
) -> jax.Array:
  del (
      q_rope, c_kv, k_rope, w_uv, topk_block, q_pos, q_seg, k_seg,
      q_rope_cos, q_rope_sin, lse, scale, qb, seg, scatter_key_tile,
      bwd_mxu_fp8,
  )
  if o_scale is None:
    return o_q_i8
  return dequantize_output_bshd(o_q_i8, o_scale, q_nope.dtype, use_pallas=True)


def _jax_sparse_mla_block_shared_wuv_joint_output(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    w_uv: jax.Array,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    topk_block: jax.Array,
    q_pos: jax.Array,
    q_seg: jax.Array,
    k_seg: jax.Array,
    q_rope_cos: jax.Array | None,
    q_rope_sin: jax.Array | None,
    o_q_i8: jax.Array,
    o_scale: jax.Array | None,
    lse: jax.Array,
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
) -> jax.Array:
  del (
      q_rope, c_kv, k_rope, w_uv, q_idx, k_idx, w_idx,
      topk_block, q_pos, q_seg, k_seg, q_rope_cos, q_rope_sin,
      lse, scale, kl_scale, qb, seg, scatter_key_tile, bwd_mxu_fp8,
  )
  if o_scale is None:
    return o_q_i8
  return dequantize_output_bshd(o_q_i8, o_scale, q_nope.dtype, use_pallas=True)


def _jax_sparse_mla_block_shared_wuv_bwd_only_fp8(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    w_uv: jax.Array,
    topk_block: jax.Array,
    q_pos: jax.Array,
    q_seg: jax.Array,
    k_seg: jax.Array,
    q_rope_cos: jax.Array | None,
    q_rope_sin: jax.Array | None,
    o_q_i8: jax.Array,
    o_scale: jax.Array | None,
    lse: jax.Array,
    do_bshd_flat: jax.Array,
    scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  res = sparse_mla_block_shared_wuv_bwd_fp8_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      w_uv,
      None,
      None,
      None,
      topk_block,
      q_pos,
      q_seg,
      None,
      k_seg,
      o_q_i8,
      o_scale,
      lse,
      do_bshd_flat,
      scale,
      0.0,
      qb,
      seg,
      q_rope_cos=q_rope_cos,
      q_rope_sin=q_rope_sin,
      k_pos_is_iota=True,
      scatter_key_tile=None if scatter_key_tile <= 0 else scatter_key_tile,
      bwd_mxu_fp8=bwd_mxu_fp8,
  )
  return res[0], res[1], res[2], res[3], res[4]


def _jax_sparse_mla_block_shared_wuv_joint_kl_bwd_fp8(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    w_uv: jax.Array,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    topk_block: jax.Array,
    q_pos: jax.Array,
    q_seg: jax.Array,
    k_seg: jax.Array,
    q_rope_cos: jax.Array | None,
    q_rope_sin: jax.Array | None,
    o_q_i8: jax.Array,
    o_scale: jax.Array | None,
    lse: jax.Array,
    do_bshd_flat: jax.Array,
    scale: float,
    kl_scale: float,
    qb: int,
    seg: int,
    scatter_key_tile: int,
    bwd_mxu_fp8: bool,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  res = sparse_mla_block_shared_wuv_bwd_fp8_jax(
      q_nope,
      q_rope,
      c_kv,
      k_rope,
      w_uv,
      q_idx,
      k_idx,
      w_idx,
      topk_block,
      q_pos,
      q_seg,
      None,
      k_seg,
      o_q_i8,
      o_scale,
      lse,
      do_bshd_flat,
      scale,
      kl_scale,
      qb,
      seg,
      q_rope_cos=q_rope_cos,
      q_rope_sin=q_rope_sin,
      k_pos_is_iota=True,
      scatter_key_tile=None if scatter_key_tile <= 0 else scatter_key_tile,
      bwd_mxu_fp8=bwd_mxu_fp8,
  )
  return res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7]


# Forward ops have NO autograd (invoked on detached inputs inside
# ATTENTION_INNER_ATTENTION so scan_body_policy saves only (o_q_i8, o_scale, lse)).
sparse_mla_absorbed_wuv_fwd_fp8_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::sparse_mla_absorbed_wuv_fwd_fp8",
        _jax_sparse_mla_absorbed_wuv_fwd_fp8,
    )
)
sparse_mla_absorbed_wuv_fwd_bf16_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::sparse_mla_absorbed_wuv_fwd_bf16",
        _jax_sparse_mla_absorbed_wuv_fwd_bf16,
    )
)
sparse_mla_absorbed_wuv_output_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::sparse_mla_absorbed_wuv_output",
        _jax_sparse_mla_absorbed_wuv_output,
    )
)
sparse_mla_absorbed_wuv_joint_output_op: (
    torch._library.custom_ops.CustomOpDef
) = pallas.jax_op(
    "pallas::sparse_mla_absorbed_wuv_joint_output",
    _jax_sparse_mla_absorbed_wuv_joint_output,
)
sparse_mla_absorbed_wuv_bwd_only_fp8_op: (
    torch._library.custom_ops.CustomOpDef
) = pallas.jax_op(
    "pallas::sparse_mla_absorbed_wuv_bwd_only_fp8",
    _jax_sparse_mla_absorbed_wuv_bwd_only_fp8,
)
sparse_mla_absorbed_wuv_joint_kl_bwd_fp8_op: (
    torch._library.custom_ops.CustomOpDef
) = pallas.jax_op(
    "pallas::sparse_mla_absorbed_wuv_joint_kl_bwd_fp8",
    _jax_sparse_mla_absorbed_wuv_joint_kl_bwd_fp8,
)

sparse_mla_block_shared_wuv_fwd_fp8_op: (
    torch._library.custom_ops.CustomOpDef
) = pallas.jax_op(
    "pallas::sparse_mla_block_shared_wuv_fwd_fp8",
    _jax_sparse_mla_block_shared_wuv_fwd_fp8,
)
sparse_mla_block_shared_wuv_fwd_bf16_op: (
    torch._library.custom_ops.CustomOpDef
) = pallas.jax_op(
    "pallas::sparse_mla_block_shared_wuv_fwd_bf16",
    _jax_sparse_mla_block_shared_wuv_fwd_bf16,
)
sparse_mla_block_shared_wuv_output_op: (
    torch._library.custom_ops.CustomOpDef
) = pallas.jax_op(
    "pallas::sparse_mla_block_shared_wuv_output",
    _jax_sparse_mla_block_shared_wuv_output,
)
sparse_mla_block_shared_wuv_joint_output_op: (
    torch._library.custom_ops.CustomOpDef
) = pallas.jax_op(
    "pallas::sparse_mla_block_shared_wuv_joint_output",
    _jax_sparse_mla_block_shared_wuv_joint_output,
)
sparse_mla_block_shared_wuv_bwd_only_fp8_op: (
    torch._library.custom_ops.CustomOpDef
) = pallas.jax_op(
    "pallas::sparse_mla_block_shared_wuv_bwd_only_fp8",
    _jax_sparse_mla_block_shared_wuv_bwd_only_fp8,
)
sparse_mla_block_shared_wuv_joint_kl_bwd_fp8_op: (
    torch._library.custom_ops.CustomOpDef
) = pallas.jax_op(
    "pallas::sparse_mla_block_shared_wuv_joint_kl_bwd_fp8",
    _jax_sparse_mla_block_shared_wuv_joint_kl_bwd_fp8,
)


def _abs_wuv_output_setup_context(ctx, inputs, output, **kwargs):
  del output, kwargs
  ctx.save_for_backward(*inputs[:11])
  ctx.meta = (
      inputs[11], inputs[12], inputs[13], inputs[14], inputs[15], inputs[16],
  )


def _abs_wuv_output_backward(ctx, grad_o):
  (
      q_nope, q_rope, c_kv, k_rope, w_uv, topk_indices,
      q_rope_cos, q_rope_sin, o_q_i8, o_scale, lse,
  ) = ctx.saved_tensors
  scale, qb, seg, scatter_key_tile, bwd_mxu_fp8, aligned_split_bwd = ctx.meta
  with spmd.no_typecheck():
    dq_n, dq_r, dc_kv, dk_r, dw_uv = sparse_mla_absorbed_wuv_bwd_only_fp8_op(
        q_nope, q_rope, c_kv, k_rope, w_uv, topk_indices,
        q_rope_cos, q_rope_sin, o_q_i8, o_scale, lse, grad_o.contiguous(),
        scale, qb, seg, scatter_key_tile, bwd_mxu_fp8, aligned_split_bwd,
    )
  return (dq_n, dq_r, dc_kv, dk_r, dw_uv) + (None,) * 12


sparse_mla_absorbed_wuv_output_op.register_autograd(
    _abs_wuv_output_backward, setup_context=_abs_wuv_output_setup_context
)


def _abs_wuv_joint_output_setup_context(ctx, inputs, output, **kwargs):
  del output, kwargs
  ctx.save_for_backward(*inputs[:15])
  ctx.meta = (
      inputs[15], inputs[16], inputs[17], inputs[18],
      inputs[19], inputs[20], inputs[21],
  )


def _abs_wuv_joint_output_backward(ctx, grad_o):
  (
      q_nope, q_rope, c_kv, k_rope, w_uv, q_idx, k_idx, w_idx,
      topk_indices, lse_q, q_rope_cos, q_rope_sin, o_q_i8, o_scale, lse,
  ) = ctx.saved_tensors
  (
      scale, kl_scale, qb, seg,
      scatter_key_tile, bwd_mxu_fp8, aligned_split_bwd,
  ) = ctx.meta
  with spmd.no_typecheck():
    dq_n, dq_r, dc_kv, dk_r, dw_uv, dq_i, dk_i, dw_i = (
        sparse_mla_absorbed_wuv_joint_kl_bwd_fp8_op(
            q_nope, q_rope, c_kv, k_rope, w_uv, q_idx, k_idx, w_idx,
            topk_indices, lse_q, q_rope_cos, q_rope_sin,
            o_q_i8, o_scale, lse, grad_o.contiguous(),
            scale, kl_scale, qb, seg,
            scatter_key_tile, bwd_mxu_fp8, aligned_split_bwd,
        )
    )
  return (dq_n, dq_r, dc_kv, dk_r, dw_uv, dq_i, dk_i, dw_i) + (None,) * 14


sparse_mla_absorbed_wuv_joint_output_op.register_autograd(
    _abs_wuv_joint_output_backward,
    setup_context=_abs_wuv_joint_output_setup_context,
)


def _bs_wuv_output_setup_context(ctx, inputs, output, **kwargs):
  del output, kwargs
  ctx.save_for_backward(*inputs[:14])
  ctx.meta = (inputs[14], inputs[15], inputs[16], inputs[17], inputs[18])


def _bs_wuv_output_backward(ctx, grad_o):
  (
      q_nope, q_rope, c_kv, k_rope, w_uv,
      topk_block, q_pos, q_seg, k_seg, q_rope_cos, q_rope_sin,
      o_q_i8, o_scale, lse,
  ) = ctx.saved_tensors
  scale, qb, seg, scatter_key_tile, bwd_mxu_fp8 = ctx.meta
  with spmd.no_typecheck():
    dq_n, dq_r, dc_kv, dk_r, dw_uv = (
        sparse_mla_block_shared_wuv_bwd_only_fp8_op(
            q_nope, q_rope, c_kv, k_rope, w_uv,
            topk_block, q_pos, q_seg, k_seg, q_rope_cos, q_rope_sin,
            o_q_i8, o_scale, lse, grad_o.contiguous(),
            scale, qb, seg, scatter_key_tile, bwd_mxu_fp8,
        )
    )
  return (dq_n, dq_r, dc_kv, dk_r, dw_uv) + (None,) * 14


sparse_mla_block_shared_wuv_output_op.register_autograd(
    _bs_wuv_output_backward, setup_context=_bs_wuv_output_setup_context
)


def _bs_wuv_joint_output_setup_context(ctx, inputs, output, **kwargs):
  del output, kwargs
  ctx.save_for_backward(*inputs[:17])
  ctx.meta = (
      inputs[17], inputs[18], inputs[19], inputs[20], inputs[21], inputs[22],
  )


def _bs_wuv_joint_output_backward(ctx, grad_o):
  (
      q_nope, q_rope, c_kv, k_rope, w_uv, q_idx, k_idx, w_idx,
      topk_block, q_pos, q_seg, k_seg, q_rope_cos, q_rope_sin,
      o_q_i8, o_scale, lse,
  ) = ctx.saved_tensors
  scale, kl_scale, qb, seg, scatter_key_tile, bwd_mxu_fp8 = ctx.meta
  with spmd.no_typecheck():
    dq_n, dq_r, dc_kv, dk_r, dw_uv, dq_i, dk_i, dw_i = (
        sparse_mla_block_shared_wuv_joint_kl_bwd_fp8_op(
            q_nope, q_rope, c_kv, k_rope, w_uv, q_idx, k_idx, w_idx,
            topk_block, q_pos, q_seg, k_seg, q_rope_cos, q_rope_sin,
            o_q_i8, o_scale, lse, grad_o.contiguous(),
            scale, kl_scale, qb, seg, scatter_key_tile, bwd_mxu_fp8,
        )
    )
  return (dq_n, dq_r, dc_kv, dk_r, dw_uv, dq_i, dk_i, dw_i) + (None,) * 15


sparse_mla_block_shared_wuv_joint_output_op.register_autograd(
    _bs_wuv_joint_output_backward,
    setup_context=_bs_wuv_joint_output_setup_context,
)


def sparse_mla_absorbed_wuv_fp8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    w_uv: torch.Tensor,
    q_idx: torch.Tensor | None,
    k_idx: torch.Tensor | None,
    w_idx: torch.Tensor | None,
    topk_indices: torch.Tensor,
    lse_q: torch.Tensor | None,
    *,
    scale: float,
    kl_scale: float = 0.0,
    qb: int | None = None,
    seg: int | None = None,
    q_rope_cos: torch.Tensor | None = None,
    q_rope_sin: torch.Tensor | None = None,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    aligned_split_bwd: bool = False,
    save_bf16: bool = False,
) -> torch.Tensor:
  """Zero-remat Exact Absorbed SparseMLA + fused ``w_uv`` returning ``[B, T, H*D_v]``.

  All casts/contiguous/detaches are hoisted outside ``ATTENTION_INNER_ATTENTION``
  so ``scan_body_policy`` saves strictly ``(o_q_i8, o_scale, lse)`` (or
  ``(o_bf16, lse)`` when ``save_bf16=True``).
  """
  if (q_rope_cos is None) != (q_rope_sin is None):
    raise ValueError(
        "q_rope_cos and q_rope_sin must both be provided or both None."
    )
  t, h, d_nope = q_nope.shape[1], q_nope.shape[2], q_nope.shape[3]
  s = c_kv.shape[1]
  d_rope = k_rope.shape[2]
  k_top = topk_indices.shape[2]
  eff_qb, eff_seg = select_sparse_mla_config(
      t, h, k_top, d_nope, d_rope,
      num_keys=s, qb_override=qb, seg_override=seg,
  )
  # Prepare all contiguous / detached inputs OUTSIDE ATTENTION_INNER_ATTENTION.
  qn_c = q_nope.contiguous()
  qr_c = q_rope.contiguous()
  ckv_c = c_kv.contiguous()
  kr_c = k_rope.contiguous()
  wuv_c = w_uv.contiguous()
  topk_c = topk_indices.detach().contiguous()
  qcos_c = None if q_rope_cos is None else q_rope_cos.detach().float().contiguous()
  qsin_c = None if q_rope_sin is None else q_rope_sin.detach().float().contiguous()
  qn_d, qr_d, ckv_d, kr_d, wuv_d = (
      qn_c.detach(), qr_c.detach(), ckv_c.detach(), kr_c.detach(), wuv_c.detach()
  )
  skt = 0 if scatter_key_tile is None else int(scatter_key_tile)
  with_kl = (
      kl_scale > 0.0
      and q_idx is not None
      and k_idx is not None
      and w_idx is not None
      and lse_q is not None
  )
  with spmd.no_typecheck():
    with annotate_region(ATTENTION_INNER_ATTENTION):
      if save_bf16:
        o_saved, lse = sparse_mla_absorbed_wuv_fwd_bf16_op(
            qn_d, qr_d, ckv_d, kr_d, wuv_d, topk_c, qcos_c, qsin_c,
            float(scale), int(eff_qb), int(eff_seg),
        )
        o_scale = None
      else:
        o_saved, o_scale, lse = sparse_mla_absorbed_wuv_fwd_fp8_op(
            qn_d, qr_d, ckv_d, kr_d, wuv_d, topk_c, qcos_c, qsin_c,
            float(scale), int(eff_qb), int(eff_seg),
        )
    if not with_kl:
      return sparse_mla_absorbed_wuv_output_op(
          qn_c, qr_c, ckv_c, kr_c, wuv_c, topk_c, qcos_c, qsin_c,
          o_saved, o_scale, lse, float(scale), int(eff_qb), int(eff_seg),
          skt, bool(bwd_mxu_fp8), bool(aligned_split_bwd),
      )
    assert (
        q_idx is not None
        and k_idx is not None
        and w_idx is not None
        and lse_q is not None
    )
    return sparse_mla_absorbed_wuv_joint_output_op(
        qn_c, qr_c, ckv_c, kr_c, wuv_c,
        q_idx.contiguous(),
        k_idx.contiguous(),
        w_idx.float().contiguous(),
        topk_c,
        lse_q.detach().contiguous(),
        qcos_c, qsin_c,
        o_saved, o_scale, lse,
        float(scale), float(kl_scale), int(eff_qb), int(eff_seg),
        skt, bool(bwd_mxu_fp8), bool(aligned_split_bwd),
    )


def sparse_mla_block_shared_wuv_fp8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    w_uv: torch.Tensor,
    q_idx: torch.Tensor | None,
    k_idx: torch.Tensor | None,
    w_idx: torch.Tensor | None,
    topk_block: torch.Tensor,
    q_pos: torch.Tensor,
    q_seg: torch.Tensor,
    k_seg: torch.Tensor,
    *,
    scale: float,
    block_size: int,
    kl_scale: float = 0.0,
    seg: int | None = None,
    q_rope_cos: torch.Tensor | None = None,
    q_rope_sin: torch.Tensor | None = None,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    save_bf16: bool = False,
) -> torch.Tensor:
  """Zero-remat Block-Shared SparseMLA + fused ``w_uv`` returning ``[B, T, H*D_v]``.

  All casts/contiguous/detaches are hoisted outside ``ATTENTION_INNER_ATTENTION``
  so ``scan_body_policy`` saves strictly ``(o_q_i8, o_scale, lse)`` (or
  ``(o_bf16, lse)`` when ``save_bf16=True``).
  """
  if (q_rope_cos is None) != (q_rope_sin is None):
    raise ValueError(
        "q_rope_cos and q_rope_sin must both be provided or both None."
    )
  t, h, d_nope = q_nope.shape[1], q_nope.shape[2], q_nope.shape[3]
  s = c_kv.shape[1]
  d_rope = k_rope.shape[2]
  k_top = topk_block.shape[2]
  _, eff_seg = select_sparse_mla_config(
      t, h, k_top, d_nope, d_rope,
      num_keys=s, qb_override=block_size, seg_override=seg,
  )
  # Prepare all contiguous / detached inputs OUTSIDE ATTENTION_INNER_ATTENTION.
  qn_c = q_nope.contiguous()
  qr_c = q_rope.contiguous()
  ckv_c = c_kv.contiguous()
  kr_c = k_rope.contiguous()
  wuv_c = w_uv.contiguous()
  topk_c = topk_block.detach().contiguous()
  q_pos_c = q_pos.detach().to(torch.int32).contiguous()
  q_seg_c = q_seg.detach().to(torch.int32).contiguous()
  k_seg_c = k_seg.detach().to(torch.int32).contiguous()
  qcos_c = None if q_rope_cos is None else q_rope_cos.detach().float().contiguous()
  qsin_c = None if q_rope_sin is None else q_rope_sin.detach().float().contiguous()
  qn_d, qr_d, ckv_d, kr_d, wuv_d = (
      qn_c.detach(), qr_c.detach(), ckv_c.detach(), kr_c.detach(), wuv_c.detach()
  )
  skt = 0 if scatter_key_tile is None else int(scatter_key_tile)
  with_kl = (
      kl_scale > 0.0
      and q_idx is not None
      and k_idx is not None
      and w_idx is not None
  )
  with spmd.no_typecheck():
    with annotate_region(ATTENTION_INNER_ATTENTION):
      if save_bf16:
        o_saved, lse = sparse_mla_block_shared_wuv_fwd_bf16_op(
            qn_d, qr_d, ckv_d, kr_d, wuv_d, topk_c,
            q_pos_c, q_seg_c, k_seg_c, qcos_c, qsin_c,
            float(scale), int(block_size), int(eff_seg),
        )
        o_scale = None
      else:
        o_saved, o_scale, lse = sparse_mla_block_shared_wuv_fwd_fp8_op(
            qn_d, qr_d, ckv_d, kr_d, wuv_d, topk_c,
            q_pos_c, q_seg_c, k_seg_c, qcos_c, qsin_c,
            float(scale), int(block_size), int(eff_seg),
        )
    if not with_kl:
      return sparse_mla_block_shared_wuv_output_op(
          qn_c, qr_c, ckv_c, kr_c, wuv_c, topk_c,
          q_pos_c, q_seg_c, k_seg_c, qcos_c, qsin_c,
          o_saved, o_scale, lse, float(scale), int(block_size), int(eff_seg),
          skt, bool(bwd_mxu_fp8),
      )
    assert q_idx is not None and k_idx is not None and w_idx is not None
    return sparse_mla_block_shared_wuv_joint_output_op(
        qn_c, qr_c, ckv_c, kr_c, wuv_c,
        q_idx.contiguous(),
        k_idx.contiguous(),
        w_idx.float().contiguous(),
        topk_c, q_pos_c, q_seg_c, k_seg_c, qcos_c, qsin_c,
        o_saved, o_scale, lse,
        float(scale), float(kl_scale), int(block_size), int(eff_seg),
        skt, bool(bwd_mxu_fp8),
    )


__all__ = [
    "delta_from_bf16_output_bshd",
    "delta_from_fp8_output_bshd",
    "dequantize_output_bshd",
    "quantize_output_bshd",
    "select_sparse_mla_config",
    "sparse_mla_absorbed",
    "sparse_mla_absorbed_bwd_jax",
    "sparse_mla_absorbed_fwd",
    "sparse_mla_absorbed_fwd_jax",
    "sparse_mla_absorbed_fwd_op",
    "sparse_mla_absorbed_joint",
    "sparse_mla_absorbed_joint_kl_bwd_jax",
    "sparse_mla_absorbed_wuv_bwd_fp8_jax",
    "sparse_mla_absorbed_wuv_bwd_only_fp8_op",
    "sparse_mla_absorbed_wuv_fp8",
    "sparse_mla_absorbed_wuv_fwd_fp8_jax",
    "sparse_mla_absorbed_wuv_fwd_fp8_op",
    "sparse_mla_absorbed_wuv_joint_kl_bwd_fp8_op",
    "sparse_mla_absorbed_wuv_joint_output_op",
    "sparse_mla_absorbed_wuv_output_op",
    "sparse_mla_block_shared_bwd_jax",
    "sparse_mla_block_shared_bwd_only_op",
    "sparse_mla_block_shared_fwd_jax",
    "sparse_mla_block_shared_fwd_op",
    "sparse_mla_block_shared_joint",
    "sparse_mla_block_shared_joint_fwd_op",
    "sparse_mla_block_shared_joint_kl_bwd_jax",
    "sparse_mla_block_shared_joint_kl_bwd_op",
    "sparse_mla_block_shared_wuv_bwd_fp8_jax",
    "sparse_mla_block_shared_wuv_bwd_only_fp8_op",
    "sparse_mla_block_shared_wuv_fp8",
    "sparse_mla_block_shared_wuv_fwd_fp8_jax",
    "sparse_mla_block_shared_wuv_fwd_fp8_op",
    "sparse_mla_block_shared_wuv_joint_kl_bwd_fp8_op",
    "sparse_mla_block_shared_wuv_joint_output_op",
    "sparse_mla_block_shared_wuv_output_op",
    "sparse_mla_bwd_only_op",
    "sparse_mla_joint_fwd_op",
    "sparse_mla_joint_kl_bwd_op",
]
