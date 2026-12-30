"""2D Pallas Mosaic TPU Indexer KL backward kernel on ``torchtitan#392`` ``mask_bits``.

Consumes the kv-major head-averaged attention distribution ``teacher_kv
[B, S_kv, S_q]`` emitted by ``mla_splash.mla_splash_bwd(..., return_teacher=True)``
and the exact 1-bit packed ``mask_bits [B, S, 128 * ceil(S / 4096)]`` int32
layout from ``mla_splash.pack_mask_bits`` (``torchtitan#392``).

Designed for short contexts (``S <= 8192``): keeps ``dk_scr [S, D_idx]``
resident in VMEM (2 MiB at 4K, 4 MiB at 8K), skips empty tiles using
``mla_splash.schedule``, avoids SparseCore scatter, and recomputes zero
teacher attention matmuls.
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

from torchtitan.experiments.tpu.components.remat_regions import (
    ATTENTION_INNER_ATTENTION,
    annotate_region,
)
from torchtitan.experiments.tpu.kernels import mla_attention
from torchtitan.experiments.tpu.kernels import mla_splash

_LOG2E = math.log2(math.e)
_MAX_SHORT_CTX_SEQ_LEN = 8192


def unpack_mask_bits(mask_bits: jax.Array, seq_len: int) -> jax.Array:
  """Unpacks ``mla_splash.pack_mask_bits`` int32 ``[B, S, 128*G]`` to ``[B, S, S]`` bool."""
  b, s_q, width = mask_bits.shape
  groups = width // mla_splash.NUM_LANES
  words = lax.bitcast_convert_type(
      mask_bits.reshape(b, s_q, groups, mla_splash.NUM_LANES), jnp.uint32
  )
  shifts = jnp.arange(32, dtype=jnp.uint32)[None, None, None, :, None]
  planes = ((words[:, :, :, None, :] >> shifts) & jnp.uint32(1)) != 0
  return planes.reshape(b, s_q, groups * mla_splash.KEYS_PER_WORD_BLOCK)[
      :, :, :seq_len
  ]


def _indexer_kl_bwd_2d_reference(
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    lse_q: jax.Array,
    teacher_kv: jax.Array,
    mask_bits: jax.Array | None,
    segment_ids: jax.Array,
    kl_scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Exact fp32 2D causal + doc + optional ``mask_bits`` Indexer KL backward."""
  _, s, _, _ = q_idx.shape
  pos = jnp.arange(s, dtype=jnp.int32)
  seg = segment_ids.astype(jnp.int32)
  keep = (pos[:, None] >= pos[None, :])[None, :, :] & (
      seg[:, :, None] == seg[:, None, :]
  )
  if mask_bits is not None:
    keep = keep & unpack_mask_bits(mask_bits, s)
  q_f = q_idx.astype(jnp.float32)
  k_f = k_idx.astype(jnp.float32)
  w_f = w_idx.astype(jnp.float32)
  logits = jnp.einsum(
      "bqhd,bkd->bqhk", q_f, k_f, precision=lax.Precision.HIGHEST
  )
  pos_m = logits > jnp.float32(0.0)
  relu = jnp.where(pos_m, logits, jnp.float32(0.0))
  score = jnp.sum(relu * w_f[:, :, :, None], axis=2)  # [B, Q, K]
  lseq_safe = jnp.where(jnp.isfinite(lse_q), lse_q, jnp.float32(0.0))
  q_prob = jnp.where(
      keep,
      jnp.exp(
          jnp.where(keep, score - lseq_safe[:, :, None], jnp.float32(0.0))
      ),
      jnp.float32(0.0),
  )
  teacher_q = jnp.swapaxes(teacher_kv.astype(jnp.float32), 1, 2)  # [B, Q, K]
  gs = jnp.where(
      keep, jnp.float32(kl_scale) * (q_prob - teacher_q), jnp.float32(0.0)
  )
  dw = jnp.sum(relu * gs[:, :, None, :], axis=-1)
  dlog = jnp.where(
      pos_m, gs[:, :, None, :] * w_f[:, :, :, None], jnp.float32(0.0)
  )
  dq = jnp.einsum("bqhk,bkd->bqhd", dlog, k_f, precision=lax.Precision.HIGHEST)
  dk = jnp.einsum("bqhk,bqhd->bkd", dlog, q_f, precision=lax.Precision.HIGHEST)
  return dq.astype(q_idx.dtype), dk.astype(k_idx.dtype), dw.astype(w_idx.dtype)


def _indexer_kl_bwd_2d_kernel(
    # Scalar-prefetched q-major live-tile schedule (8 arrays).
    b_ref, qi_ref, kj_ref, kind_ref, rs_ref, re_ref, bs_ref, be_ref,
    # VMEM inputs.
    q_ref,         # [bq, H_idx * D_idx] bf16
    k_ref,         # [bkv, D_idx] bf16
    w_t_ref,       # [H_idx, 1, bq] f32
    lseq_ref,      # [1, bq] f32 (lse_q * LOG2E)
    seg_q_ref,     # [1, bq] int32
    seg_kv_ref,    # [bkv, 1] int32
    mask_ref,      # Optional [bq, 128] int32 word block from mask_bits
    teacher_ref,   # [bkv, bq] f32/bf16 (kv-major)
    klsc_ref,      # [8, 128] f32
    # VMEM outputs.
    dq_ref,        # [bq, H_idx * D_idx] bf16
    dw_t_ref,      # [H_idx, 1, bq] f32
    dk_ref,        # [S, D_idx] bf16
    # VMEM scratch.
    dq_scr,        # [bq, H_idx * D_idx] f32
    dw_scr,        # [H_idx, 1, bq] f32
    dk_scr,        # [S, D_idx] f32
    *,
    h_idx: int,
    d_idx: int,
    bq: int,
    bkv: int,
) -> None:
  """2D tiled causal + doc + optional ``mask_bits`` Indexer KL backward kernel."""
  del b_ref
  t = pl.program_id(0)
  i = qi_ref[t]
  j = kj_ref[t]
  kind = kind_ref[t]

  @pl.when(bs_ref[t] == 1)
  def _init_ex():
    dk_scr[...] = jnp.zeros_like(dk_scr)

  @pl.when(rs_ref[t] == 1)
  def _init_q():
    dq_scr[...] = jnp.zeros_like(dq_scr)
    dw_scr[...] = jnp.zeros_like(dw_scr)

  @pl.when(kind != 0)
  def _work():
    k_tile = k_ref[...]
    prec = lax.Precision.HIGHEST if k_tile.dtype == jnp.float32 else None
    kl_scale = klsc_ref[0:1, 0:1]

    # Pass 1: score_t [bkv, bq] = sum_h w_h * ReLU(k_tile @ q_h^T)
    acc0 = jnp.zeros((bkv, bq), dtype=jnp.float32)
    acc1 = jnp.zeros((bkv, bq), dtype=jnp.float32)
    for h in range(h_idx):
      q_h = q_ref[:, h * d_idx : (h + 1) * d_idx]
      logits_h = lax.dot_general(
          k_tile,
          q_h,
          (((1,), (1,)), ((), ())),
          precision=prec,
          preferred_element_type=jnp.float32,
      )
      w_h = w_t_ref[h]  # [1, bq]
      term = w_h * jnp.maximum(logits_h, jnp.float32(0.0))
      if (h & 1) == 0:
        acc0 = acc0 + term
      else:
        acc1 = acc1 + term
    score_t = acc0 + acc1

    # Always enforce causal + same-document + optional 1-bit mask_bits.
    keep = mla_splash.causal_doc_mask(
        i, j, seg_q_ref[...], seg_kv_ref[...], mask_ref, bq, bkv, kv_rows=True
    )

    lseq_row = lseq_ref[...]  # [1, bq], already multiplied by LOG2E
    q_prob = jnp.where(
        keep,
        jnp.exp2(
            jnp.where(
                keep,
                score_t * jnp.float32(_LOG2E) - lseq_row,
                jnp.float32(0.0),
            )
        ),
        jnp.float32(0.0),
    )
    teacher_t = teacher_ref[...].astype(jnp.float32)
    gs_t = jnp.where(keep, kl_scale * (q_prob - teacher_t), jnp.float32(0.0))

    # Pass 2: exact recompute of logits_h with dual dk accumulators (2-MXU).
    dk_tile0 = jnp.zeros((bkv, d_idx), dtype=jnp.float32)
    dk_tile1 = jnp.zeros((bkv, d_idx), dtype=jnp.float32)
    for h in range(h_idx):
      q_h = q_ref[:, h * d_idx : (h + 1) * d_idx]
      logits_h = lax.dot_general(
          k_tile,
          q_h,
          (((1,), (1,)), ((), ())),
          precision=prec,
          preferred_element_type=jnp.float32,
      )
      pos = logits_h > jnp.float32(0.0)
      relu_h = jnp.where(pos, logits_h, jnp.float32(0.0))
      dw_scr[h] += jnp.sum(relu_h * gs_t, axis=0, keepdims=True)
      w_h = w_t_ref[h]
      dlog_h = jnp.where(pos, gs_t * w_h, jnp.float32(0.0)).astype(k_tile.dtype)
      dq_scr[:, h * d_idx : (h + 1) * d_idx] += lax.dot_general(
          dlog_h,
          k_tile,
          (((0,), (0,)), ((), ())),
          precision=prec,
          preferred_element_type=jnp.float32,
      )
      dk_contrib = lax.dot_general(
          dlog_h,
          q_h,
          (((1,), (0,)), ((), ())),
          precision=prec,
          preferred_element_type=jnp.float32,
      )
      if (h & 1) == 0:
        dk_tile0 = dk_tile0 + dk_contrib
      else:
        dk_tile1 = dk_tile1 + dk_contrib

    k_rows = pl.ds(pl.multiple_of(j * bkv, bkv), bkv)
    dk_scr[k_rows, :] += dk_tile0 + dk_tile1

  @pl.when(re_ref[t] == 1)
  def _store_q():
    dq_ref[...] = dq_scr[...].astype(dq_ref.dtype)
    dw_t_ref[...] = dw_scr[...]

  @pl.when(be_ref[t] == 1)
  def _store_k():
    dk_ref[...] = dk_scr[...].astype(dk_ref.dtype)


def indexer_kl_bwd_2d_pallas(
    q_idx: jax.Array,              # [B, S, H_idx, D_idx]
    k_idx: jax.Array,              # [B, S, D_idx]
    w_idx: jax.Array,              # [B, S, H_idx]
    lse_q: jax.Array,              # [B, S] f32
    teacher_kv: jax.Array,         # [B, S_kv, S_q] f32/bf16 (kv-major)
    mask_bits: jax.Array | None,   # Optional [B, S, 128*ceil(S/4096)] int32
    segment_ids: jax.Array,        # [B, S] int32
    kl_scale: float,
    *,
    bq: int | None = None,
    bkv: int | None = None,
    use_reference: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """2D Pallas Mosaic TPU Indexer KL backward consuming kv-major ``teacher_kv``.

  Requires ``S <= 8192``, ``S % 128 == 0``, and ``D_idx % 128 == 0`` (raises
  ``ValueError`` otherwise instead of silently materializing an ``O(S^2)`` HBM
  fallback). Pass ``use_reference=True`` explicitly for small-shape unit tests.
  """
  b, s, h_idx, d_idx = q_idx.shape
  if use_reference:
    return _indexer_kl_bwd_2d_reference(
        q_idx, k_idx, w_idx, lse_q, teacher_kv, mask_bits, segment_ids, kl_scale
    )
  if s > _MAX_SHORT_CTX_SEQ_LEN:
    raise ValueError(
        f"indexer_kl_bwd_2d_pallas only supports S <= {_MAX_SHORT_CTX_SEQ_LEN}, "
        f"got S={s}."
    )
  if s % mla_splash.NUM_LANES != 0:
    raise ValueError(
        f"S ({s}) must be a multiple of {mla_splash.NUM_LANES}."
    )
  if d_idx % mla_splash.NUM_LANES != 0:
    raise ValueError(
        f"D_idx ({d_idx}) must be a multiple of {mla_splash.NUM_LANES}."
    )

  eff_bq = (256 if s % 256 == 0 and s <= 4096 else 128) if bq is None else bq
  if bkv is None:
    if s % 1024 == 0:
      eff_bkv = 1024
    elif s % 512 == 0:
      eff_bkv = 512
    else:
      eff_bkv = 128
  else:
    eff_bkv = bkv

  if eff_bq % mla_splash.NUM_LANES != 0 or s % eff_bq != 0:
    raise ValueError(
        f"bq ({eff_bq}) must be a multiple of {mla_splash.NUM_LANES} dividing S ({s})."
    )
  if eff_bkv % mla_splash.NUM_LANES != 0 or s % eff_bkv != 0:
    raise ValueError(
        f"bkv ({eff_bkv}) must be a multiple of {mla_splash.NUM_LANES} dividing S ({s})."
    )
  if mask_bits is not None:
    words = pl.cdiv(s, mla_splash.KEYS_PER_WORD_BLOCK) * mla_splash.NUM_LANES
    if mask_bits.shape != (b, s, words) or mask_bits.dtype != jnp.int32:
      raise ValueError(
          f"mask_bits must be int32 {(b, s, words)}, got "
          f"{mask_bits.dtype} {mask_bits.shape}."
      )
    if mla_splash.KEYS_PER_WORD_BLOCK % eff_bkv != 0:
      raise ValueError(
          f"bkv ({eff_bkv}) must divide {mla_splash.KEYS_PER_WORD_BLOCK} with mask_bits."
      )

  seg_i32 = segment_ids.astype(jnp.int32)
  num_active, sched = mla_splash.schedule(
      seg_i32, eff_bq, eff_bkv, kv_major=False, diag_bands=False,
      mask_bits=mask_bits,
  )
  valid = sched["kind"] != 0
  _, b_end = mla_splash.find_bounds(sched["b"], valid)
  prefetch = (
      sched["b"], sched["qi"], sched["kj"], sched["kind"],
      sched["run_start"], sched["run_end"], sched["b_start"], b_end,
  )
  steps = mla_splash.grid_steps(num_active, sched, interpret)

  q_2d = q_idx.reshape(b, s, h_idx * d_idx)
  w_t = jnp.swapaxes(w_idx.astype(jnp.float32), 1, 2)[:, :, None, :]  # [B, H, 1, S]
  lseq_safe = jnp.where(
      jnp.isfinite(lse_q), lse_q * jnp.float32(_LOG2E), jnp.float32(0.0)
  )[:, None, :]
  klsc_arr = jnp.full((8, 128), kl_scale, dtype=jnp.float32)

  def _idx(fn):
    return lambda t, b_r, qi_r, kj_r, *_: fn(b_r[t], qi_r[t], kj_r[t])

  mask_spec = (
      None
      if mask_bits is None
      else pl.BlockSpec(
          (None, eff_bq, mla_splash.NUM_LANES),
          _idx(
              lambda bi, qi, kj: (
                  bi,
                  qi,
                  kj * eff_bkv // mla_splash.KEYS_PER_WORD_BLOCK,
              )
          ),
      )
  )

  in_specs = [
      pl.BlockSpec((None, eff_bq, h_idx * d_idx), _idx(lambda bi, qi, kj: (bi, qi, 0))),
      pl.BlockSpec((None, eff_bkv, d_idx), _idx(lambda bi, qi, kj: (bi, kj, 0))),
      pl.BlockSpec((None, h_idx, 1, eff_bq), _idx(lambda bi, qi, kj: (bi, 0, 0, qi))),
      pl.BlockSpec((None, 1, eff_bq), _idx(lambda bi, qi, kj: (bi, 0, qi))),
      pl.BlockSpec((None, 1, eff_bq), _idx(lambda bi, qi, kj: (bi, 0, qi))),
      pl.BlockSpec((None, eff_bkv, 1), _idx(lambda bi, qi, kj: (bi, kj, 0))),
      mask_spec,
      pl.BlockSpec((None, eff_bkv, eff_bq), _idx(lambda bi, qi, kj: (bi, kj, qi))),
      pl.BlockSpec((8, 128), lambda *_: (0, 0)),
  ]
  operands = (
      q_2d, k_idx, w_t, lseq_safe, seg_i32[:, None, :], seg_i32[:, :, None],
      mask_bits, teacher_kv, klsc_arr,
  )

  cap = mla_splash.vmem_capacity_bytes() or (64 << 20)
  dq_2d, dw_t, dk = pl.pallas_call(
      functools.partial(
          _indexer_kl_bwd_2d_kernel,
          h_idx=h_idx,
          d_idx=d_idx,
          bq=eff_bq,
          bkv=eff_bkv,
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=len(prefetch),
          grid=(steps,),
          in_specs=in_specs,
          out_specs=[
              pl.BlockSpec((None, eff_bq, h_idx * d_idx), _idx(lambda bi, qi, kj: (bi, qi, 0))),
              pl.BlockSpec((None, h_idx, 1, eff_bq), _idx(lambda bi, qi, kj: (bi, 0, 0, qi))),
              pl.BlockSpec((None, s, d_idx), _idx(lambda bi, qi, kj: (bi, 0, 0))),
          ],
          scratch_shapes=[
              pltpu.VMEM((eff_bq, h_idx * d_idx), jnp.float32),
              pltpu.VMEM((h_idx, 1, eff_bq), jnp.float32),
              pltpu.VMEM((s, d_idx), jnp.float32),
          ],
      ),
      out_shape=[
          jax.ShapeDtypeStruct(q_2d.shape, q_idx.dtype),
          jax.ShapeDtypeStruct(w_t.shape, jnp.float32),
          jax.ShapeDtypeStruct(k_idx.shape, k_idx.dtype),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary",),
          vmem_limit_bytes=int(0.9 * cap),
      ),
      interpret=interpret,
      name=f"indexer_kl_bwd_2d_bq{eff_bq}_bkv{eff_bkv}",
  )(*prefetch, *operands)
  dw = jnp.swapaxes(dw_t[:, :, 0, :], 1, 2).astype(w_idx.dtype)
  return dq_2d.reshape(b, s, h_idx, d_idx), dk, dw


# -----------------------------------------------------------------------------
# PyTorch jax_op joint expanded wrapper (reuses #392 mask_bits, leaves
# mla_attention.py untouched).
# -----------------------------------------------------------------------------


def _jax_mla_expanded_joint_fwd(
    q: jax.Array,
    kv: jax.Array,
    k_pe: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    segment_ids: jax.Array,
    mask_bits: jax.Array | None,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    lse_q: jax.Array,
    scale: float,
    kl_scale: float,
    block_q: int,
    block_kv: int,
    heads_per_step: int,
) -> tuple[jax.Array, jax.Array]:
  del q_idx, k_idx, w_idx, lse_q, kl_scale
  return mla_splash.mla_splash_fwd(
      q, kv, k_pe, cos, sin, segment_ids, scale=scale, mask_bits=mask_bits,
      block_q=block_q, block_kv=block_kv, heads_per_step=heads_per_step,
  )


def _jax_mla_expanded_joint_kl_bwd(
    q: jax.Array,
    kv: jax.Array,
    k_pe: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    segment_ids: jax.Array,
    mask_bits: jax.Array | None,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    lse_q: jax.Array,
    o: jax.Array,
    lse: jax.Array,
    do: jax.Array,
    scale: float,
    kl_scale: float,
    block_q: int,
    block_kv: int,
    heads_per_step: int,
    split: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  dq, dkv, dk_pe, teacher_kv = mla_splash.mla_splash_bwd(
      q, kv, k_pe, cos, sin, segment_ids, o, lse, do,
      scale=scale, mask_bits=mask_bits,
      block_q=block_q, block_kv=block_kv, heads_per_step=heads_per_step,
      split=split, return_teacher=True, teacher_dtype=jnp.float32,
  )
  dq_idx, dk_idx, dw_idx = indexer_kl_bwd_2d_pallas(
      q_idx, k_idx, w_idx, lse_q, teacher_kv, mask_bits, segment_ids, kl_scale
  )
  return dq, dkv, dk_pe, dq_idx, dk_idx, dw_idx


def _jax_mla_expanded_joint_output(
    q: jax.Array,
    kv: jax.Array,
    k_pe: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    segment_ids: jax.Array,
    mask_bits: jax.Array | None,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    lse_q: jax.Array,
    o_q: jax.Array,
    o_scale: jax.Array,
    lse: jax.Array,
    scale: float,
    kl_scale: float,
) -> jax.Array:
  # Takes every joint backward input so autograd can save them.
  del (
      kv, k_pe, cos, sin, segment_ids, mask_bits,
      q_idx, k_idx, w_idx, lse_q, lse, scale, kl_scale,
  )
  return mla_attention.dequantize_output(o_q, o_scale, q.dtype)


def _jax_mla_expanded_joint_kl_bwd_fp8_output(
    q: jax.Array,
    kv: jax.Array,
    k_pe: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    segment_ids: jax.Array,
    mask_bits: jax.Array | None,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    lse_q: jax.Array,
    o_q: jax.Array,
    o_scale: jax.Array,
    lse: jax.Array,
    do: jax.Array,
    scale: float,
    kl_scale: float,
    block_q: int,
    block_kv: int,
    heads_per_step: int,
    split: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  o = mla_attention.dequantize_output(o_q, o_scale, q.dtype)
  return _jax_mla_expanded_joint_kl_bwd(
      q, kv, k_pe, cos, sin, segment_ids, mask_bits,
      q_idx, k_idx, w_idx, lse_q, o, lse, do,
      scale, kl_scale, block_q, block_kv, heads_per_step, split,
  )


mla_sparse_expanded_joint_fwd_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::mla_sparse_expanded_joint_fwd", _jax_mla_expanded_joint_fwd
    )
)
mla_sparse_expanded_joint_kl_bwd_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::mla_sparse_expanded_joint_kl_bwd",
        _jax_mla_expanded_joint_kl_bwd,
    )
)
mla_sparse_expanded_joint_output_op: torch._library.custom_ops.CustomOpDef = (
    pallas.jax_op(
        "pallas::mla_sparse_expanded_joint_output",
        _jax_mla_expanded_joint_output,
    )
)
mla_sparse_expanded_joint_kl_bwd_fp8_output_op: (
    torch._library.custom_ops.CustomOpDef
) = pallas.jax_op(
    "pallas::mla_sparse_expanded_joint_kl_bwd_fp8_output",
    _jax_mla_expanded_joint_kl_bwd_fp8_output,
)


def _expanded_joint_setup_context(ctx, inputs, output, **kwargs):
  del kwargs
  (
      q, kv, k_pe, cos, sin, segment_ids, mask_bits,
      q_idx, k_idx, w_idx, lse_q, scale, kl_scale,
  ) = inputs[:13]
  o, lse = output
  ctx.save_for_backward(
      q, kv, k_pe, cos, sin, segment_ids, mask_bits,
      q_idx, k_idx, w_idx, lse_q, o, lse,
  )
  ctx.meta = (scale, kl_scale)


def _expanded_joint_backward(ctx, grad_o, grad_lse):
  del grad_lse
  (
      q, kv, k_pe, cos, sin, segment_ids, mask_bits,
      q_idx, k_idx, w_idx, lse_q, o, lse,
  ) = ctx.saved_tensors
  scale, kl_scale = ctx.meta
  grad_o_c = grad_o.contiguous()
  s = q.shape[1]
  h = o.shape[-1] // 128
  dr = k_pe.shape[-1]
  with spmd.no_typecheck():
    if kl_scale > 0.0:
      tiles = mla_splash.backward_tiles(
          s, h, dr, q.dtype.itemsize, has_teacher=True, teacher_itemsize=4
      )
      dq, dkv, dk_pe, dqi, dki, dwi = mla_sparse_expanded_joint_kl_bwd_op(
          q, kv, k_pe, cos, sin, segment_ids, mask_bits,
          q_idx, k_idx, w_idx, lse_q, o, lse, grad_o_c,
          scale, kl_scale, *tiles,
      )
      return (
          dq, dkv, dk_pe, None, None, None, None,
          dqi, dki, dwi, None, None, None, None, None, None,
      )
    tiles = mla_splash.backward_tiles(s, h, dr, q.dtype.itemsize)
    dq, dkv, dk_pe = mla_attention.mla_attn_op_backward(
        q, kv, k_pe, cos, sin, segment_ids, mask_bits, o, lse, grad_o_c,
        scale, *tiles,
    )
  return (dq, dkv, dk_pe) + (None,) * 13


def _expanded_joint_output_setup_context(ctx, inputs, output, **kwargs):
  del output, kwargs
  ctx.save_for_backward(*inputs[:14])
  ctx.meta = (inputs[14], inputs[15])


def _expanded_joint_output_backward(ctx, grad_o):
  (
      q, kv, k_pe, cos, sin, segment_ids, mask_bits,
      q_idx, k_idx, w_idx, lse_q, o_q, o_scale, lse,
  ) = ctx.saved_tensors
  scale, kl_scale = ctx.meta
  grad_o_c = grad_o.contiguous()
  s = q.shape[1]
  h = o_q.shape[-1] // 128
  dr = k_pe.shape[-1]
  with spmd.no_typecheck():
    if kl_scale > 0.0:
      tiles = mla_splash.backward_tiles(
          s, h, dr, q.dtype.itemsize, has_teacher=True, teacher_itemsize=4
      )
      dq, dkv, dk_pe, dqi, dki, dwi = (
          mla_sparse_expanded_joint_kl_bwd_fp8_output_op(
              q, kv, k_pe, cos, sin, segment_ids, mask_bits,
              q_idx, k_idx, w_idx, lse_q, o_q, o_scale, lse, grad_o_c,
              scale, kl_scale, *tiles,
          )
      )
      return (
          dq, dkv, dk_pe, None, None, None, None,
          dqi, dki, dwi,
      ) + (None,) * 6
    tiles = mla_splash.backward_tiles(s, h, dr, q.dtype.itemsize)
    dq, dkv, dk_pe = mla_attention.mla_attn_op_backward_fp8_output(
        q, kv, k_pe, cos, sin, segment_ids, mask_bits, o_q, o_scale, lse,
        grad_o_c, scale, *tiles,
    )
  return (dq, dkv, dk_pe) + (None,) * 13


mla_sparse_expanded_joint_fwd_op.register_autograd(
    _expanded_joint_backward, setup_context=_expanded_joint_setup_context
)
mla_sparse_expanded_joint_output_op.register_autograd(
    _expanded_joint_output_backward,
    setup_context=_expanded_joint_output_setup_context,
)


def mla_sparse_expanded_joint(
    q: torch.Tensor,
    kv: torch.Tensor,
    k_pe: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    segment_ids: torch.Tensor,
    mask_bits: torch.Tensor | None,
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor,
    lse_q: torch.Tensor,
    *,
    scale: float,
    kl_scale: float = 0.0,
    save_output_fp8: bool = False,
    fused_output_quant: bool = False,
) -> torch.Tensor:
  """Short-context expanded MLA Splash + fused-teacher 2D KL backward.

  With ``save_output_fp8=True``, runs ``mla_attention.mla_attn_fp8_output_op``
  inside ``ATTENTION_INNER_ATTENTION`` (saving e4m3 ``o_q``, ``o_scale``, and
  ``lse``) and dequantizes outside the region via
  ``mla_sparse_expanded_joint_output_op`` so backward avoids Splash forward
  recomputation and never saves BF16 ``o``.
  """
  if fused_output_quant and not save_output_fp8:
    raise ValueError("fused_output_quant=True requires save_output_fp8=True.")
  s = q.shape[1]
  dr = k_pe.shape[-1]
  h = q.shape[-1] // (128 + dr)
  ft = mla_splash.forward_tiles(s, h, dr)
  # Prepare inputs outside ATTENTION_INNER_ATTENTION so scan_body_policy saves
  # strictly the Splash forward outputs and never copy/cast intermediates.
  q_c, kv_c, k_pe_c, cos_c, sin_c = (
      t.contiguous() for t in (q, kv, k_pe, cos, sin)
  )
  seg_i32 = segment_ids.to(torch.int32).contiguous()
  mb = None if mask_bits is None else mask_bits.to(torch.int32).contiguous()
  q_idx_c = q_idx.contiguous()
  k_idx_c = k_idx.contiguous()
  w_idx_f32 = w_idx.float().contiguous()
  lse_q_c = lse_q.contiguous()
  if not save_output_fp8:
    with annotate_region(ATTENTION_INNER_ATTENTION):
      o, _ = mla_sparse_expanded_joint_fwd_op(
          q_c, kv_c, k_pe_c, cos_c, sin_c, seg_i32, mb,
          q_idx_c, k_idx_c, w_idx_f32, lse_q_c,
          float(scale), float(kl_scale), *ft,
      )
    return o
  # Detached outside the region, so the region saves only (o_q, o_scale, lse).
  q_const, kv_const, k_pe_const = q_c.detach(), kv_c.detach(), k_pe_c.detach()
  with annotate_region(ATTENTION_INNER_ATTENTION):
    o_q, o_scale, lse = mla_attention.mla_attn_fp8_output_op(
        q_const, kv_const, k_pe_const, cos_c, sin_c, seg_i32, mb,
        float(scale), *ft, fused_output_quant,
    )
  return mla_sparse_expanded_joint_output_op(
      q_c, kv_c, k_pe_c, cos_c, sin_c, seg_i32, mb,
      q_idx_c, k_idx_c, w_idx_f32, lse_q_c,
      o_q, o_scale, lse, float(scale), float(kl_scale),
  )


__all__ = [
    "indexer_kl_bwd_2d_pallas",
    "mla_sparse_expanded_joint",
    "mla_sparse_expanded_joint_fwd_op",
    "mla_sparse_expanded_joint_kl_bwd_fp8_output_op",
    "mla_sparse_expanded_joint_kl_bwd_op",
    "mla_sparse_expanded_joint_output_op",
    "unpack_mask_bits",
]
