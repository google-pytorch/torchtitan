"""CPU interpret unit tests for Zero-Union Block-Shared SparseMLA + 2-Pass VMEM KL."""

from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp
import numpy as np
import torch

from torchtitan.experiments.tpu.kernels import sparse_mla_pallas
from torchtitan.experiments.tpu.kernels._tokamax_sparse_mla import (
    training_pallas_mosaic_tpu_kernel as fwd_k,
    training_pallas_mosaic_tpu_vjp_kernel as vjp_k,
    training_reference as ref_k,
)


def _make_block_shared_topk(
    rng: np.random.Generator,
    q_pos: np.ndarray,
    q_seg: np.ndarray,
    k_pos: np.ndarray,
    k_seg: np.ndarray,
    qb: int,
    k_top: int,
) -> np.ndarray:
  """Pure-NumPy synthetic block-shared top-k covering all docs in each block."""
  b, t = q_pos.shape
  nb = t // qb
  out = np.full((b, nb, k_top), -1, dtype=np.int32)
  for bi in range(b):
    for blk in range(nb):
      qs_blk = q_seg[bi, blk * qb : (blk + 1) * qb]
      qp_max = int(q_pos[bi, blk * qb : (blk + 1) * qb].max())
      # Include all intra-block self-keys first so every token has a valid key.
      must = sorted(set(int(p) for p in q_pos[bi, blk * qb : (blk + 1) * qb]))
      valid_pool = np.nonzero(
          (k_pos[bi] <= qp_max) & np.isin(k_seg[bi], np.unique(qs_blk))
      )[0]
      extras = [int(x) for x in valid_pool if int(x) not in must]
      rng.shuffle(extras)
      chosen = sorted((must + extras)[:k_top])
      out[bi, blk, : len(chosen)] = chosen
  return out


def _ref_block_shared_7grads(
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
    k_pos: jax.Array,
    k_seg: jax.Array,
    do_latent: jax.Array,
    scale: float,
    kl_scale: float,
    qb: int,
) -> tuple[jax.Array, ...]:
  """Exact fp32 per-token causal+doc masked oracle over block-shared top-k."""
  b, t, h, _ = q_nope.shape
  s = c_kv.shape[1]
  nb, k_top = topk_block.shape[1], topk_block.shape[2]
  tb_exp = jnp.repeat(topk_block, qb, axis=1)  # [B, T, K]
  valid_k = (tb_exp >= 0) & (tb_exp < s)
  safe_k = jnp.where(valid_k, tb_exp, 0)
  kp_sel = jax.vmap(lambda x, i: jnp.take(x, i, axis=0))(k_pos, safe_k)
  ks_sel = jax.vmap(lambda x, i: jnp.take(x, i, axis=0))(k_seg, safe_k)
  per_tok_valid = (
      valid_k & (kp_sel <= q_pos[:, :, None]) & (ks_sel == q_seg[:, :, None])
  )
  topk_tok = jnp.where(per_tok_valid, tb_exp, jnp.int32(-1))

  lat_f = jnp.concatenate(
      [c_kv.astype(jnp.float32), k_rope.astype(jnp.float32)], axis=-1
  )
  q_full = jnp.concatenate(
      [q_nope.astype(jnp.float32), q_rope.astype(jnp.float32)], axis=-1
  )
  g_lat = jax.vmap(lambda x, i: jnp.take(x, i, axis=0))(lat_f, safe_k)
  z = (
      jnp.einsum("bthc,btkc->bthk", q_full, g_lat, precision=jax.lax.Precision.HIGHEST)
      * jnp.float32(scale)
  )
  vh = per_tok_valid[:, :, None, :]
  zm = jnp.where(vh, z, -jnp.inf)
  m = jnp.where(
      jnp.any(vh, axis=-1, keepdims=True), jnp.max(zm, axis=-1, keepdims=True), 0.0
  )
  p_raw = jnp.where(vh, jnp.exp(jnp.where(vh, z - m, 0.0)), 0.0)
  den = jnp.sum(p_raw, axis=-1, keepdims=True)
  p_att = jnp.where(den > 0.0, p_raw / jnp.where(den > 0.0, den, 1.0), 0.0)
  teacher = jax.lax.stop_gradient(jnp.sum(p_att, axis=2) / float(h))

  def _loss(qn_, qr_, ckv_, kr_, qi_, ki_, wi_):
    o_, _ = ref_k.sparse_mla_training_reference(
        qn_, ckv_, topk_tok, q_rope=qr_, k_rope=kr_, sm_scale=scale
    )
    mla_term = jnp.sum(o_ * do_latent.astype(jnp.float32))
    k_sel = jax.vmap(lambda x, i: jnp.take(x, i, axis=0))(ki_, safe_k)
    idx_log = jnp.einsum(
        "bthd,btkd->bthk", qi_, k_sel, precision=jax.lax.Precision.HIGHEST
    )
    sc = jnp.sum(jnp.maximum(idx_log, 0.0) * wi_[..., None], axis=2)
    sc_m = jnp.where(per_tok_valid, sc, -jnp.inf)
    has_any = jnp.any(per_tok_valid, axis=-1, keepdims=True)
    rmax = jnp.where(has_any, jnp.max(sc_m, axis=-1, keepdims=True), 0.0)
    ex = jnp.where(
        per_tok_valid, jnp.exp(jnp.where(per_tok_valid, sc - rmax, 0.0)), 0.0
    )
    lse = rmax + jnp.log(
        jnp.where(has_any, jnp.sum(ex, axis=-1, keepdims=True), 1.0)
    )
    log_q = jnp.where(per_tok_valid, sc - lse, 0.0)
    kl_term = jnp.float32(kl_scale) * jnp.sum(
        jnp.where(per_tok_valid, -teacher * log_q, 0.0)
    )
    return mla_term + kl_term

  return jax.grad(_loss, argnums=(0, 1, 2, 3, 4, 5, 6))(
      q_nope.astype(jnp.float32),
      q_rope.astype(jnp.float32),
      c_kv.astype(jnp.float32),
      k_rope.astype(jnp.float32),
      q_idx.astype(jnp.float32),
      k_idx.astype(jnp.float32),
      w_idx.astype(jnp.float32),
  )


class BlockSharedSparseMlaPallasTest(unittest.TestCase):

  def test_compute_doc_run_starts_non_monotone_ids(self):
    """Associative-scan doc run start works for non-monotone contiguous IDs."""
    k_seg = jnp.asarray([7, 7, 2, 2, 2, 9, 9, 1], dtype=jnp.int32)
    q_pos = jnp.asarray([0, 1, 2, 4, 5, 6, 7], dtype=jnp.int32)
    got = np.asarray(fwd_k.compute_doc_run_starts(k_seg, q_pos))
    np.testing.assert_array_equal(got, np.asarray([0, 0, 2, 2, 5, 5, 7]))

  def test_build_block_shared_metas_and_attach_bwd_meta(self):
    """Static metas keep 2 trailing BIG spare segments so attach_bwd_meta retains all."""
    rng = np.random.default_rng(17)
    t, s, qb, k_top, seg = 32, 256, 8, 144, 128  # K % seg != 0 -> K_pad = 256
    q_pos = np.arange(t, dtype=np.int32)[None, :]
    k_pos = np.arange(s, dtype=np.int32)[None, :]
    k_seg = np.zeros((1, s), dtype=np.int32)
    k_seg[0, 13:] = 1
    q_seg = k_seg[:, :t]
    tb = _make_block_shared_topk(rng, q_pos, q_seg, k_pos, k_seg, qb, k_top)
    metas = fwd_k.build_block_shared_metas(
        jnp.asarray(tb[0]),
        jnp.asarray(q_pos[0]),
        jnp.asarray(q_seg[0]),
        None,
        jnp.asarray(k_seg[0]),
        num_keys=s,
        qb=qb,
        seg=seg,
        num_chunks=1,
        build_x_keys=True,
        k_pos_is_iota=True,
    )
    self.assertEqual(metas[0].ukey.shape, (t // qb, 2 + 2, seg))
    attached = vjp_k.attach_bwd_meta(metas, s, key_tile=128)
    self.assertIsNotNone(attached[0].x_ranges_fine)
    self.assertEqual(int(attached[0].num_seg), (t // qb) * 2)

  def test_2pass_vmem_7grad_parity_multidoc_cp_and_unaligned_k(self):
    """2-pass in-VMEM 7-grad parity across qb=4/8, K%seg!=0, multi-doc, CP, B=2."""
    cases = [
        # (B, T, S, qb, K, k_pos_is_iota, cp_head_tail)
        (1, 16, 160, 4, 144, True, False),
        (1, 32, 256, 8, 64, True, True),
        (2, 16, 128, 4, 64, True, False),
        (1, 16, 128, 4, 64, False, False),
    ]
    h, d_nope, d_rope, h_idx, d_idx, seg = 16, 128, 64, 16, 128, 128
    scale = (d_nope + d_rope) ** -0.5
    kl_scale = 0.25

    for idx_case, (b, t, s, qb, k_top, k_iota, cp_ht) in enumerate(cases):
      with self.subTest(case=idx_case, b=b, t=t, s=s, qb=qb, k=k_top, iota=k_iota):
        rng = np.random.default_rng(200 + idx_case)
        qn = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)
        qr = jnp.asarray(rng.standard_normal((b, t, h, d_rope)) * 0.25, dtype=jnp.bfloat16)
        ckv = jnp.asarray(rng.standard_normal((b, s, d_nope)) * 0.25, dtype=jnp.bfloat16)
        kr = jnp.asarray(rng.standard_normal((b, s, d_rope)) * 0.25, dtype=jnp.bfloat16)
        qi = jnp.asarray(rng.standard_normal((b, t, h_idx, d_idx)) * 0.2, dtype=jnp.bfloat16)
        ki = jnp.asarray(rng.standard_normal((b, s, d_idx)) * 0.2, dtype=jnp.bfloat16)
        wi = jnp.asarray(rng.uniform(0.1, 0.5, size=(b, t, h_idx)), dtype=jnp.float32)
        do = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)

        k_pos = np.broadcast_to(np.arange(s, dtype=np.int32)[None, :], (b, s)).copy()
        if cp_ht:
          q_pos = np.broadcast_to(
              np.concatenate([
                  np.arange(0, t // 2, dtype=np.int32),
                  np.arange(s - t // 2, s, dtype=np.int32),
              ])[None, :],
              (b, t),
          ).copy()
        else:
          q_pos = np.broadcast_to(np.arange(t, dtype=np.int32)[None, :], (b, t)).copy()

        k_seg = np.zeros((b, s), dtype=np.int32)
        # Put doc boundaries mid-block for both qb=4 and qb=8.
        k_seg[:, 5 : s // 2] = 1
        k_seg[:, s // 2 :] = 2
        q_seg = np.take_along_axis(k_seg, q_pos, axis=1)
        if not k_iota:
          # Permute k_pos slightly to test non-iota path while keeping causal valid.
          k_pos = np.maximum(k_pos - 1, 0)

        tb = _make_block_shared_topk(rng, q_pos, q_seg, k_pos, k_seg, qb, k_top)
        tb_j = jnp.asarray(tb)
        qp_j = jnp.asarray(q_pos)
        qs_j = jnp.asarray(q_seg)
        kp_j = jnp.asarray(k_pos)
        ks_j = jnp.asarray(k_seg)

        refs = _ref_block_shared_7grads(
            qn, qr, ckv, kr, qi, ki, wi, tb_j, qp_j, qs_j, kp_j, ks_j, do,
            scale=scale, kl_scale=kl_scale, qb=qb,
        )
        o_p, lse_p = sparse_mla_pallas.sparse_mla_block_shared_fwd_jax(
            qn, qr, ckv, kr, tb_j, qp_j, qs_j, None if k_iota else kp_j, ks_j,
            scale=scale, qb=qb, seg=seg, k_pos_is_iota=k_iota,
            use_sparse_core=False, interpret=True,
        )
        gots = sparse_mla_pallas.sparse_mla_block_shared_joint_kl_bwd_jax(
            qn, qr, ckv, kr, qi, ki, wi, tb_j, qp_j, qs_j,
            None if k_iota else kp_j, ks_j, o_p, lse_p, do,
            scale=scale, kl_scale=kl_scale, qb=qb, seg=seg,
            k_pos_is_iota=k_iota, use_sparse_core=False, interpret=True,
        )
        names = ("dq_nope", "dq_rope", "dc_kv", "dk_rope", "dq_idx", "dk_idx", "dw_idx")
        for name, got, ref in zip(names, gots, refs, strict=True):
          g = np.asarray(got, dtype=np.float32)
          r = np.asarray(ref, dtype=np.float32)
          rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
          self.assertLess(rel_l2, 3.5e-2, f"case={idx_case} {name} rel_l2={rel_l2:.4e}")

  def test_bwd_only_isolation_and_op_registration(self):
    """kl_scale=0 matches sparse_mla_block_shared_bwd_jax and registers ops."""
    for name in (
        "sparse_mla_block_shared_fwd",
        "sparse_mla_block_shared_bwd_only",
        "sparse_mla_block_shared_joint_fwd",
        "sparse_mla_block_shared_joint_kl_bwd",
    ):
      self.assertTrue(hasattr(torch.ops.pallas, name), f"Missing op {name}")

    rng = np.random.default_rng(299)
    b, t, s, h, d_nope, d_rope, h_idx, d_idx, qb, k_top = 1, 16, 128, 16, 128, 64, 16, 128, 4, 64
    scale = (d_nope + d_rope) ** -0.5
    qn = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)
    qr = jnp.asarray(rng.standard_normal((b, t, h, d_rope)) * 0.25, dtype=jnp.bfloat16)
    ckv = jnp.asarray(rng.standard_normal((b, s, d_nope)) * 0.25, dtype=jnp.bfloat16)
    kr = jnp.asarray(rng.standard_normal((b, s, d_rope)) * 0.25, dtype=jnp.bfloat16)
    qi = jnp.asarray(rng.standard_normal((b, t, h_idx, d_idx)) * 0.2, dtype=jnp.bfloat16)
    ki = jnp.asarray(rng.standard_normal((b, s, d_idx)) * 0.2, dtype=jnp.bfloat16)
    wi = jnp.asarray(rng.uniform(0.1, 0.5, size=(b, t, h_idx)), dtype=jnp.float32)
    do = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)
    q_pos = np.arange(t, dtype=np.int32)[None, :]
    k_pos = np.arange(s, dtype=np.int32)[None, :]
    k_seg = np.zeros((1, s), dtype=np.int32)
    q_seg = np.zeros((1, t), dtype=np.int32)
    tb_j = jnp.asarray(_make_block_shared_topk(rng, q_pos, q_seg, k_pos, k_seg, qb, k_top))
    qp_j, qs_j, ks_j = jnp.asarray(q_pos), jnp.asarray(q_seg), jnp.asarray(k_seg)

    o_p, lse_p = sparse_mla_pallas.sparse_mla_block_shared_fwd_jax(
        qn, qr, ckv, kr, tb_j, qp_j, qs_j, None, ks_j, scale=scale, qb=qb, seg=128,
        use_sparse_core=False, interpret=True,
    )
    bwd4 = sparse_mla_pallas.sparse_mla_block_shared_bwd_jax(
        qn, qr, ckv, kr, tb_j, qp_j, qs_j, None, ks_j, o_p, lse_p, do,
        scale=scale, qb=qb, seg=128, use_sparse_core=False, interpret=True,
    )
    joint7 = sparse_mla_pallas.sparse_mla_block_shared_joint_kl_bwd_jax(
        qn, qr, ckv, kr, qi, ki, wi, tb_j, qp_j, qs_j, None, ks_j, o_p, lse_p, do,
        scale=scale, kl_scale=0.0, qb=qb, seg=128, use_sparse_core=False, interpret=True,
    )
    for g_j, g_b in zip(joint7[:4], bwd4, strict=True):
      np.testing.assert_allclose(
          np.asarray(g_j, dtype=np.float32),
          np.asarray(g_b, dtype=np.float32),
          atol=1e-5,
          rtol=1e-5,
      )
    for g_idx in joint7[4:]:
      np.testing.assert_array_equal(
          np.asarray(g_idx, dtype=np.float32),
          np.zeros_like(np.asarray(g_idx, dtype=np.float32)),
      )


if __name__ == "__main__":
  unittest.main()
