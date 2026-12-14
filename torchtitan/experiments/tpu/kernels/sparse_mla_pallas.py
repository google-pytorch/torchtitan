"""Absorbed MQA-mode SparseMLA forward & backward Pallas TPU kernels & Torch ops.

Wraps the vendored Apache-2.0 Tokamax TPU7x training SparseMLA stack:
  - Bitonic / radix union-metadata construction with optional SparseCore
    metadata compaction (``sc_compact``).
  - SparseCore multi-stream indirect gather into ``[c_kv | k_rope]`` packed
    rows.
  - TensorCore streaming online-softmax forward (``fwd_staged``) and streaming
    backward (``bwd_staged``) with deterministic fenced SparseCore scatter-add
    (``sc_scatter_add_det_inplace``) and PyTorch autograd registration.
"""

from __future__ import annotations

import jax
from jax import lax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

# With torch_tpu, torch must be imported before spmd_types to avoid a circular
# import when torch autoloads torch_tpu -> torch.distributed.fsdp -> spmd_types.
import spmd_types as spmd

from torchtitan.experiments.tpu.kernels._tokamax_sparse_mla import (
    training_pallas_mosaic_tpu_kernel as fwd_k,
    training_pallas_mosaic_tpu_vjp_kernel as vjp_k,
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
    max_unique_keys: int | None = None,
) -> int:
  nb = t_len // qb
  _, w_pad = fwd_k.packed_row_width(d_nope, d_rope)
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


_SC_COMPACT_MIN_T = 16384


def _should_use_sc_compact(
    t_eff: int, *, use_sparse_core: bool | None, interpret: bool
) -> bool:
  """Uses SparseCore meta compaction on large non-vmap shapes (T_eff >= 16K)."""
  if interpret or t_eff < _SC_COMPACT_MIN_T:
    return False
  return (
      fwd_k.has_sparse_core()
      if use_sparse_core is None
      else bool(use_sparse_core)
  )


def _select_subt_bwd(qb: int, h: int, seg: int) -> int:
  if qb * h <= 512 and seg <= 512:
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


__all__ = [
    "select_sparse_mla_config",
    "sparse_mla_absorbed",
    "sparse_mla_absorbed_bwd_jax",
    "sparse_mla_absorbed_fwd",
    "sparse_mla_absorbed_fwd_jax",
    "sparse_mla_absorbed_fwd_op",
    "sparse_mla_bwd_only_op",
]
