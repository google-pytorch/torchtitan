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
) -> int:
  nb = t_len // qb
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
    )
    scatter_key_tile = min(2048, fwd_k.align_up(s_flat, 128))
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
        scatter_key_tile=scatter_key_tile,
        use_bitonic_meta=use_bitonic,
        use_sc_compact=_should_use_sc_compact(
            t_flat, use_sparse_core=use_sparse_core, interpret=interpret
        ),
        use_sparse_core=use_sparse_core,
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
      t, s, qb, k_top, seg, d_nope, d_rope, for_bwd=True
  )
  use_sc = (
      fwd_k.has_sparse_core() if use_sparse_core is None else use_sparse_core
  )
  scatter_key_tile = min(2048, fwd_k.align_up(s, 128))
  if use_sc:
    _, _, nsub = vjp_k._sc_geometry()  # pylint: disable=protected-access
    scatter_key_tile = max(nsub, (scatter_key_tile // nsub) * nsub)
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
        scatter_key_tile=scatter_key_tile,
        use_bitonic_meta=use_bitonic,
        use_sc_compact=sc_compact_b1,
        use_sparse_core=use_sparse_core,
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
      metas_b = vjp_k.attach_bwd_meta(m.metas, s, key_tile=scatter_key_tile)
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








# -----------------------------------------------------------------------------
# Zero-Union Block-Shared SparseMLA (U/K = 1.00x, zero-gather static meta,
# 2-pass in-VMEM exact per-token lse_q + KL backward).
# -----------------------------------------------------------------------------














# -----------------------------------------------------------------------------
# Fused SparseMLA + w_uv Projection with e4m3 Saved Output (Zero-Remat).
# Eliminates both the full-sequence [B, T, H, 512] o_latent HBM allocation and
# backward forward-replay (3-op split matching mla_attention.py).
# -----------------------------------------------------------------------------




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
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Chunked Exact SparseMLA + fused ``w_uv`` + e4m3 quant forward.

  Returns ``(o_q_i8 [B, T, H * D_v] int8, o_scale [B, T, H, 1] f32, lse [B, T, H] f32)``.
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
        f"save_output_fp8=True requires (qb * H) % 8 == 0, got qb={qb}, H={h}."
    )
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
    o_q_f, o_sc_f, lse_f = fwd_k.sparse_mla_fwd_single_wuv_fp8(
        q_nope.reshape(t_flat, h, d_nope),
        c_kv.reshape(s_flat, d_nope),
        k_rope.reshape(s_flat, d_rope),
        _pack_batch_topk(topk_indices, s),
        w_uv,
        quantize_output_bshd,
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
        quantize_output_bshd,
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
    oq0, osc0, lse0 = _run_seq(
        q_nope[0],
        q_rope[0],
        c_kv[0],
        k_rope[0],
        topk_indices[0],
        None if q_rope_cos is None else q_rope_cos[0],
        None if q_rope_sin is None else q_rope_sin[0],
    )
    return oq0[None], osc0[None], lse0[None]

  if q_rope_cos is None:
    _, (oqs, oscs, lses) = lax.scan(
        lambda _, item: (None, _run_seq(*item)),
        None,
        (q_nope, q_rope, c_kv, k_rope, topk_indices),
    )
  else:
    assert q_rope_sin is not None
    _, (oqs, oscs, lses) = lax.scan(
        lambda _, item: (None, _run_seq(*item)),
        None,
        (q_nope, q_rope, c_kv, k_rope, topk_indices, q_rope_cos, q_rope_sin),
    )
  return oqs, oscs, lses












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
) -> tuple[jax.Array, jax.Array]:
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
  )














sparse_mla_absorbed_fwd_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::sparse_mla_absorbed_fwd", _jax_sparse_mla_absorbed_fwd
    )
)
sparse_mla_bwd_only_op: torch._library.custom_ops.CustomOpDef = pallas.jax_op(
    "pallas::sparse_mla_absorbed_bwd_only", _jax_sparse_mla_bwd_only
)








def _absorbed_fwd_setup_context(ctx, inputs, output, **kwargs):
  del kwargs
  q_nope, q_rope, c_kv, k_rope, topk_indices, scale, qb, seg = inputs
  o_latent, lse = output
  ctx.save_for_backward(
      q_nope, q_rope, c_kv, k_rope, topk_indices, o_latent, lse
  )
  ctx.meta = (scale, qb, seg)


def _absorbed_fwd_backward(ctx, grad_o, grad_lse):
  del grad_lse
  q_nope, q_rope, c_kv, k_rope, topk_indices, o_latent, lse = ctx.saved_tensors
  scale, qb, seg = ctx.meta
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
    )
  return dq_n, dq_r, dc_kv, dk_r, None, None, None, None


sparse_mla_absorbed_fwd_op.register_autograd(
    _absorbed_fwd_backward, setup_context=_absorbed_fwd_setup_context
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
  )
  return o_latent






# -----------------------------------------------------------------------------
# Fused w_uv + e4m3 Saved Output 3-Op Custom Ops & Autograd (Zero-Remat).
# -----------------------------------------------------------------------------






















# Forward ops have NO autograd (invoked on detached inputs inside
# ATTENTION_INNER_ATTENTION so scan_body_policy saves only (o_q_i8, o_scale, lse)).































__all__ = [
    "delta_from_fp8_output_bshd",
    "dequantize_output_bshd",
    "quantize_output_bshd",
    "select_sparse_mla_config",
    "sparse_mla_absorbed",
    "sparse_mla_absorbed_bwd_jax",
    "sparse_mla_absorbed_fwd",
    "sparse_mla_absorbed_fwd_jax",
    "sparse_mla_absorbed_fwd_op",
    "sparse_mla_absorbed_wuv_fwd_fp8_jax",
    "sparse_mla_bwd_only_op",
]
