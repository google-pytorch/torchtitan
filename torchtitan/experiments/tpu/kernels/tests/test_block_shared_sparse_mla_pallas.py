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

  def test_wuv_fp8_8grad_5grad_parity_multibatch_cp_and_validation(self):
    """Block-Shared fused w_uv FP8 matches fp32 oracle across B=1/2/8, CP, kl=0/0.25."""
    for name in (
        "sparse_mla_block_shared_wuv_fwd_fp8",
        "sparse_mla_block_shared_wuv_output",
        "sparse_mla_block_shared_wuv_joint_output",
        "sparse_mla_block_shared_wuv_bwd_only_fp8",
        "sparse_mla_block_shared_wuv_joint_kl_bwd_fp8",
    ):
      self.assertTrue(hasattr(torch.ops.pallas, name), f"Missing op {name}")

    def _ref_bs_wuv_grads(
        qn, qr, ckv, kr, w_uv, qi, ki, wi, tb, qp, qs, kp, ks, do_bshd,
        scale, kl_scale, qb,
    ):
      s_len = ckv.shape[1]
      h = qn.shape[2]
      tb_exp = jnp.repeat(tb, qb, axis=1)
      valid_k = (tb_exp >= 0) & (tb_exp < s_len)
      safe_k = jnp.where(valid_k, tb_exp, 0)
      kp_sel = jax.vmap(lambda x, i: jnp.take(x, i, axis=0))(kp, safe_k)
      ks_sel = jax.vmap(lambda x, i: jnp.take(x, i, axis=0))(ks, safe_k)
      per_tok_valid = (
          valid_k & (kp_sel <= qp[:, :, None]) & (ks_sel == qs[:, :, None])
      )
      topk_tok = jnp.where(per_tok_valid, tb_exp, jnp.int32(-1))
      lat_f = jnp.concatenate(
          [ckv.astype(jnp.float32), kr.astype(jnp.float32)], axis=-1
      )
      q_full = jnp.concatenate(
          [qn.astype(jnp.float32), qr.astype(jnp.float32)], axis=-1
      )
      g_lat = jax.vmap(lambda x, i: jnp.take(x, i, axis=0))(lat_f, safe_k)
      z = (
          jnp.einsum(
              "bthc,btkc->bthk", q_full, g_lat, precision=jax.lax.Precision.HIGHEST
          )
          * jnp.float32(scale)
      )
      vh = per_tok_valid[:, :, None, :]
      zm = jnp.where(vh, z, -jnp.inf)
      m = jnp.where(
          jnp.any(vh, axis=-1, keepdims=True),
          jnp.max(zm, axis=-1, keepdims=True),
          0.0,
      )
      p_raw = jnp.where(vh, jnp.exp(jnp.where(vh, z - m, 0.0)), 0.0)
      den = jnp.sum(p_raw, axis=-1, keepdims=True)
      p_att = jnp.where(den > 0.0, p_raw / jnp.where(den > 0.0, den, 1.0), 0.0)
      teacher = jax.lax.stop_gradient(jnp.sum(p_att, axis=2) / float(h))

      def _fwd_out(qn_, qr_, ckv_, kr_, wuv_):
        o_lat, _ = ref_k.sparse_mla_training_reference(
            qn_, ckv_, topk_tok, q_rope=qr_, k_rope=kr_, sm_scale=scale
        )
        return jnp.einsum(
            "bthc,hdc->bthd", o_lat, wuv_, precision=jax.lax.Precision.HIGHEST
        )

      o_ref = _fwd_out(
          qn.astype(jnp.float32),
          qr.astype(jnp.float32),
          ckv.astype(jnp.float32),
          kr.astype(jnp.float32),
          w_uv.astype(jnp.float32),
      )

      def _loss(qn_, qr_, ckv_, kr_, wuv_, qi_, ki_, wi_):
        o_bshd = _fwd_out(qn_, qr_, ckv_, kr_, wuv_)
        mla_term = jnp.sum(o_bshd * do_bshd.astype(jnp.float32))
        if kl_scale <= 0.0:
          return mla_term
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

      grads = jax.grad(_loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(
          qn.astype(jnp.float32),
          qr.astype(jnp.float32),
          ckv.astype(jnp.float32),
          kr.astype(jnp.float32),
          w_uv.astype(jnp.float32),
          qi.astype(jnp.float32),
          ki.astype(jnp.float32),
          wi.astype(jnp.float32),
      )
      return o_ref, grads

    cases = [
        # (b, t, s, qb, k_top, kl_scale, cp_ht)
        (1, 16, 128, 4, 64, 0.25, False),
        (1, 16, 128, 4, 64, 0.0, False),
        (2, 16, 128, 4, 64, 0.25, False),
        (2, 16, 128, 4, 64, 0.0, False),
        (8, 16, 128, 4, 64, 0.25, False),
        (1, 32, 256, 8, 64, 0.25, True),
    ]
    h, d_nope, d_rope, d_v, h_idx, d_idx, seg = 16, 128, 64, 64, 16, 128, 128
    scale = (d_nope + d_rope) ** -0.5

    for idx_case, (b, t, s, qb, k_top, kl_sc, cp_ht) in enumerate(cases):
      with self.subTest(
          case=idx_case, b=b, t=t, s=s, qb=qb, kl_sc=kl_sc, cp_ht=cp_ht
      ):
        rng = np.random.default_rng(600 + idx_case)
        qn = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)
        qr = jnp.asarray(rng.standard_normal((b, t, h, d_rope)) * 0.25, dtype=jnp.bfloat16)
        ckv = jnp.asarray(rng.standard_normal((b, s, d_nope)) * 0.25, dtype=jnp.bfloat16)
        kr = jnp.asarray(rng.standard_normal((b, s, d_rope)) * 0.25, dtype=jnp.bfloat16)
        w_uv = jnp.asarray(rng.standard_normal((h, d_v, d_nope)) * 0.15, dtype=jnp.bfloat16)
        qi = jnp.asarray(rng.standard_normal((b, t, h_idx, d_idx)) * 0.2, dtype=jnp.bfloat16)
        ki = jnp.asarray(rng.standard_normal((b, s, d_idx)) * 0.2, dtype=jnp.bfloat16)
        wi = jnp.asarray(rng.uniform(0.1, 0.5, size=(b, t, h_idx)), dtype=jnp.float32)
        do_bshd = jnp.asarray(rng.standard_normal((b, t, h, d_v)) * 0.25, dtype=jnp.bfloat16)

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
        k_seg[:, 5 : s // 2] = 1
        k_seg[:, s // 2 :] = 2
        q_seg = np.take_along_axis(k_seg, q_pos, axis=1)
        tb_j = jnp.asarray(_make_block_shared_topk(rng, q_pos, q_seg, k_pos, k_seg, qb, k_top))
        qp_j, qs_j, kp_j, ks_j = (
            jnp.asarray(q_pos), jnp.asarray(q_seg), jnp.asarray(k_pos), jnp.asarray(k_seg)
        )

        o_ref, ref_grads = _ref_bs_wuv_grads(
            qn, qr, ckv, kr, w_uv, qi, ki, wi, tb_j, qp_j, qs_j, kp_j, ks_j,
            do_bshd, scale=scale, kl_scale=kl_sc, qb=qb,
        )
        o_q_i8, o_scale, lse_p = sparse_mla_pallas.sparse_mla_block_shared_wuv_fwd_fp8_jax(
            qn, qr, ckv, kr, w_uv, tb_j, qp_j, qs_j, None, ks_j,
            scale=scale, qb=qb, seg=seg, k_pos_is_iota=True,
            use_sparse_core=False, interpret=True,
        )
        o_got = sparse_mla_pallas.dequantize_output_bshd(
            o_q_i8, o_scale, qn.dtype
        ).reshape(b, t, h, d_v)
        o_rel = float(
            np.linalg.norm(np.asarray(o_got, np.float32) - np.asarray(o_ref, np.float32))
            / max(float(np.linalg.norm(np.asarray(o_ref, np.float32))), 1e-6)
        )
        self.assertLess(o_rel, 5.5e-2, f"case={idx_case} o_rel={o_rel:.4e}")

        gots = sparse_mla_pallas.sparse_mla_block_shared_wuv_bwd_fp8_jax(
            qn, qr, ckv, kr, w_uv,
            qi if kl_sc > 0 else None,
            ki if kl_sc > 0 else None,
            wi if kl_sc > 0 else None,
            tb_j, qp_j, qs_j, None, ks_j,
            o_q_i8, o_scale, lse_p,
            do_bshd.reshape(b, t, h * d_v),
            scale=scale, kl_scale=kl_sc, qb=qb, seg=seg,
            k_pos_is_iota=True, use_sparse_core=False, interpret=True,
        )
        if kl_sc > 0.0:
          self.assertEqual(len(gots), 8)
          names = ("dq_nope", "dq_rope", "dc_kv", "dk_rope", "dw_uv", "dq_idx", "dk_idx", "dw_idx")
          refs_cmp = ref_grads
        else:
          self.assertEqual(len(gots), 5)
          names = ("dq_nope", "dq_rope", "dc_kv", "dk_rope", "dw_uv")
          refs_cmp = ref_grads[:5]
        for name, got, ref in zip(names, gots, refs_cmp, strict=True):
          g = np.asarray(got, dtype=np.float32)
          r = np.asarray(ref, dtype=np.float32)
          self.assertTrue(np.all(np.isfinite(g)), f"non-finite {name}")
          rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
          self.assertLess(rel_l2, 6.0e-2, f"case={idx_case} {name} rel_l2={rel_l2:.4e}")

    # Explicit ValueError on k_pad > 4096 (no silent fallback).
    with self.assertRaisesRegex(ValueError, "k_pad <= 4096"):
      sparse_mla_pallas.sparse_mla_block_shared_wuv_fwd_fp8_jax(
          jnp.zeros((1, 16, 16, 128), jnp.bfloat16),
          jnp.zeros((1, 16, 16, 64), jnp.bfloat16),
          jnp.zeros((1, 4608, 128), jnp.bfloat16),
          jnp.zeros((1, 4608, 64), jnp.bfloat16),
          jnp.zeros((16, 64, 128), jnp.bfloat16),
          jnp.zeros((1, 4, 4224), jnp.int32),
          jnp.zeros((1, 16), jnp.int32),
          jnp.zeros((1, 16), jnp.int32),
          None,
          jnp.zeros((1, 4608), jnp.int32),
          scale=scale, qb=4, seg=128, use_sparse_core=False, interpret=True,
      )

  def test_select_subt_bwd_bshare8_unlocks_sub512(self):
    """P2-3/P7A: bshare8 unlocks sub=512 and Exact qb<=4 unlocks sub=1024."""
    sel = sparse_mla_pallas._select_subt_bwd  # pylint: disable=protected-access
    self.assertEqual(sel(2, 128, 512), 1)
    self.assertEqual(sel(4, 128, 512), 1)
    self.assertEqual(sel(4, 128, 1024), 1)
    self.assertEqual(sel(8, 128, 512), 1)
    self.assertEqual(sel(16, 128, 512), 2)
    self.assertEqual(sel(8, 128, 1024), 2)
    self.assertEqual(sel(16, 128, 128), 1)

  def test_pallas_dequantize_and_delta_fp8_parity(self):
    """Pallas TC dequantize_output_bshd and delta_from_fp8_output_bshd match XLA."""
    rng = np.random.default_rng(123)
    for b, t, h, d_v in ((2, 16, 128, 128), (1, 12, 16, 64)):
      x = jnp.asarray(
          rng.standard_normal((b, t, h, d_v)).astype(np.float32), jnp.bfloat16
      )
      do_flat = jnp.asarray(
          rng.standard_normal((b, t, h * d_v)).astype(np.float32), jnp.bfloat16
      )
      o_q_i8, o_scale = sparse_mla_pallas.quantize_output_bshd(x)

      o_ref = sparse_mla_pallas.dequantize_output_bshd(
          o_q_i8, o_scale, jnp.bfloat16, use_pallas=False
      )
      o_got = sparse_mla_pallas.dequantize_output_bshd(
          o_q_i8, o_scale, jnp.bfloat16, use_pallas=True, interpret=True
      )
      np.testing.assert_array_equal(np.asarray(o_got), np.asarray(o_ref))

      d_ref = sparse_mla_pallas.delta_from_fp8_output_bshd(
          o_q_i8, o_scale, do_flat, jnp.bfloat16, use_pallas=False
      )
      d_got = sparse_mla_pallas.delta_from_fp8_output_bshd(
          o_q_i8, o_scale, do_flat, jnp.bfloat16, use_pallas=True, interpret=True
      )
      rel = float(
          np.linalg.norm(np.asarray(d_got, np.float32) - np.asarray(d_ref, np.float32))
          / max(float(np.linalg.norm(np.asarray(d_ref, np.float32))), 1e-6)
      )
      # Pallas delta computes in FP32 without intermediate BF16 rounding of o_deq.
      self.assertLess(rel, 5e-3, f"shape={(b, t, h, d_v)} rel={rel:.4e}")



  def test_in_vmem_q_rope_block_shared_wuv_fp8_interpret(self):
    """Forward & backward parity for in-VMEM q_pe ComplexRoPE on Block-Shared wuv_fp8."""
    import torch
    from torchtitan.experiments.tpu.kernels import sparse_mla_pallas as smp
    from torchtitan.experiments.tpu.kernels.mla_attention import rope_pair_tables
    from torchtitan.experiments.tpu.overrides.real_rope import (
        TpuRealArithmeticComplexRoPE,
    )

    b, t, s, h, h_idx, d_nope, d_rope, d_v, d_idx, k_top = 2, 16, 128, 8, 8, 256, 64, 128, 128, 32
    qb, seg = 4, 128
    scale = (d_nope + d_rope) ** -0.5
    for with_kl in (False, True):
      with self.subTest(with_kl=with_kl):
        rng = np.random.default_rng(431 + int(with_kl))
        q_nope_np = (rng.standard_normal((b, t, h, d_nope)) * 0.2).astype(np.float32)
        q_pe_raw_np = (rng.standard_normal((b, t, h, d_rope)) * 0.2).astype(np.float32)
        c_kv_np = (rng.standard_normal((b, s, d_nope)) * 0.2).astype(np.float32)
        k_rope_np = (rng.standard_normal((b, s, d_rope)) * 0.2).astype(np.float32)
        w_uv_np = (rng.standard_normal((h, d_v, d_nope)) * 0.1).astype(np.float32)
        do_np = (rng.standard_normal((b, t, h * d_v)) * 0.2).astype(np.float32)
        q_idx_np = (rng.standard_normal((b, t, h_idx, d_idx)) * 0.2).astype(np.float32)
        k_idx_np = (rng.standard_normal((b, s, d_idx)) * 0.2).astype(np.float32)
        w_idx_np = (rng.standard_normal((b, t, h_idx)) * 0.2).astype(np.float32)
        theta = rng.uniform(0.0, 6.2831853, size=(b * t, d_rope // 2)).astype(np.float32)
        cis = torch.polar(torch.ones_like(torch.from_numpy(theta)), torch.from_numpy(theta))
        cos_t, sin_t = rope_pair_tables(cis, b, t)
        cis_b = cis.view(b, t, 1, d_rope // 2)
        q_pe_raw_pt = torch.from_numpy(q_pe_raw_np).to(torch.bfloat16).requires_grad_(True)
        q_pe_roped_pt = TpuRealArithmeticComplexRoPE.apply_rotary_emb(q_pe_raw_pt, None, cis_b)
        nb = t // qb
        tb_np = np.zeros((b, nb, k_top), dtype=np.int32)
        for bi in range(b):
          for bl in range(nb):
            tb_np[bi, bl] = np.sort(
                rng.choice(np.arange(s, dtype=np.int32), size=k_top, replace=False)
            )
        qn_j = jnp.asarray(q_nope_np, jnp.bfloat16)
        qpr_j = jnp.asarray(q_pe_raw_np, jnp.bfloat16)
        qpe_j = jnp.asarray(q_pe_roped_pt.detach().float().numpy(), jnp.bfloat16)
        ckv_j = jnp.asarray(c_kv_np, jnp.bfloat16)
        kr_j = jnp.asarray(k_rope_np, jnp.bfloat16)
        wuv_j = jnp.asarray(w_uv_np, jnp.bfloat16)
        do_j = jnp.asarray(do_np, jnp.bfloat16)
        qi_j = jnp.asarray(q_idx_np, jnp.bfloat16) if with_kl else None
        ki_j = jnp.asarray(k_idx_np, jnp.bfloat16) if with_kl else None
        wi_j = jnp.asarray(w_idx_np, jnp.float32) if with_kl else None
        tb_j = jnp.asarray(tb_np, jnp.int32)
        q_pos_j = jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32)[None, :], (b, t))
        q_seg_j = jnp.zeros((b, t), jnp.int32)
        k_seg_j = jnp.zeros((b, s), jnp.int32)
        cos_j = jnp.asarray(cos_t.numpy(), jnp.float32)
        sin_j = jnp.asarray(sin_t.numpy(), jnp.float32)

        oq_ext, osc_ext, lse_ext = smp.sparse_mla_block_shared_wuv_fwd_fp8_jax(
            qn_j, qpe_j, ckv_j, kr_j, wuv_j, tb_j, q_pos_j, q_seg_j,
            None, k_seg_j, scale, qb, seg, use_sparse_core=False, interpret=True,
        )
        oq_in, osc_in, lse_in = smp.sparse_mla_block_shared_wuv_fwd_fp8_jax(
            qn_j, qpr_j, ckv_j, kr_j, wuv_j, tb_j, q_pos_j, q_seg_j,
            None, k_seg_j, scale, qb, seg, q_rope_cos=cos_j, q_rope_sin=sin_j,
            use_sparse_core=False, interpret=True,
        )
        np.testing.assert_allclose(np.asarray(lse_in), np.asarray(lse_ext), rtol=1e-3, atol=1e-3)
        gb_ext = smp.sparse_mla_block_shared_wuv_bwd_fp8_jax(
            qn_j, qpe_j, ckv_j, kr_j, wuv_j, qi_j, ki_j, wi_j, tb_j, q_pos_j, q_seg_j,
            None, k_seg_j, oq_ext, osc_ext, lse_ext, do_j, scale, 0.25 if with_kl else 0.0,
            qb, seg, use_sparse_core=False, interpret=True,
        )
        gb_in = smp.sparse_mla_block_shared_wuv_bwd_fp8_jax(
            qn_j, qpr_j, ckv_j, kr_j, wuv_j, qi_j, ki_j, wi_j, tb_j, q_pos_j, q_seg_j,
            None, k_seg_j, oq_in, osc_in, lse_in, do_j, scale, 0.25 if with_kl else 0.0,
            qb, seg, q_rope_cos=cos_j, q_rope_sin=sin_j, use_sparse_core=False, interpret=True,
        )
        q_pe_roped_pt.backward(torch.from_numpy(np.asarray(gb_ext[1], np.float32)).to(torch.bfloat16))
        ref_dqr = q_pe_raw_pt.grad.float().numpy()
        got_dqr = np.asarray(gb_in[1], np.float32)
        self.assertLess(np.linalg.norm(got_dqr - ref_dqr) / (np.linalg.norm(ref_dqr) + 1e-8), 1e-2)
        for gi in (0, 2, 3, 4):
          a, r = np.asarray(gb_in[gi], np.float32), np.asarray(gb_ext[gi], np.float32)
          self.assertLess(np.linalg.norm(a - r) / (np.linalg.norm(r) + 1e-8), 1e-2)

  def test_block_shared_bwd_mxu_fp8_and_scatter_key_tile(self):
    """Block-Shared bwd_mxu_fp8 and scatter_key_tile=1024 work on remat + zero-remat."""
    rng = np.random.default_rng(711)
    h, d_nope, d_rope, d_v, h_idx, d_idx, qb, k_top, seg = (
        16, 128, 64, 64, 16, 128, 4, 64, 128
    )
    scale = (d_nope + d_rope) ** -0.5

    for b in (1, 2):
      t, s = 16, 128
      qn = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)
      qr = jnp.asarray(rng.standard_normal((b, t, h, d_rope)) * 0.25, dtype=jnp.bfloat16)
      ckv = jnp.asarray(rng.standard_normal((b, s, d_nope)) * 0.25, dtype=jnp.bfloat16)
      kr = jnp.asarray(rng.standard_normal((b, s, d_rope)) * 0.25, dtype=jnp.bfloat16)
      w_uv = jnp.asarray(rng.standard_normal((h, d_v, d_nope)) * 0.15, dtype=jnp.bfloat16)
      qi = jnp.asarray(rng.standard_normal((b, t, h_idx, d_idx)) * 0.2, dtype=jnp.bfloat16)
      ki = jnp.asarray(rng.standard_normal((b, s, d_idx)) * 0.2, dtype=jnp.bfloat16)
      wi = jnp.asarray(rng.uniform(0.1, 0.5, size=(b, t, h_idx)), dtype=jnp.float32)
      do_lat = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)
      do_bshd = jnp.asarray(rng.standard_normal((b, t, h * d_v)) * 0.25, dtype=jnp.bfloat16)

      q_pos = np.broadcast_to(np.arange(t, dtype=np.int32)[None, :], (b, t)).copy()
      k_pos = np.broadcast_to(np.arange(s, dtype=np.int32)[None, :], (b, s)).copy()
      k_seg = np.zeros((b, s), dtype=np.int32)
      k_seg[:, s // 2 :] = 1
      q_seg = np.take_along_axis(k_seg, q_pos, axis=1)
      tb_j = jnp.asarray(_make_block_shared_topk(rng, q_pos, q_seg, k_pos, k_seg, qb, k_top))
      qp_j, qs_j, kp_j, ks_j = (
          jnp.asarray(q_pos), jnp.asarray(q_seg), jnp.asarray(k_pos), jnp.asarray(k_seg)
      )

      # Remat joint-KL path
      refs_7 = _ref_block_shared_7grads(
          qn, qr, ckv, kr, qi, ki, wi, tb_j, qp_j, qs_j, kp_j, ks_j, do_lat,
          scale=scale, kl_scale=0.25, qb=qb,
      )
      o_p, lse_p = sparse_mla_pallas.sparse_mla_block_shared_fwd_jax(
          qn, qr, ckv, kr, tb_j, qp_j, qs_j, None, ks_j,
          scale=scale, qb=qb, seg=seg, use_sparse_core=False, interpret=True,
      )
      base_7 = sparse_mla_pallas.sparse_mla_block_shared_joint_kl_bwd_jax(
          qn, qr, ckv, kr, qi, ki, wi, tb_j, qp_j, qs_j, None, ks_j,
          o_p, lse_p, do_lat, scale=scale, kl_scale=0.25, qb=qb, seg=seg,
          use_sparse_core=False, interpret=True,
      )
      kt_7 = sparse_mla_pallas.sparse_mla_block_shared_joint_kl_bwd_jax(
          qn, qr, ckv, kr, qi, ki, wi, tb_j, qp_j, qs_j, None, ks_j,
          o_p, lse_p, do_lat, scale=scale, kl_scale=0.25, qb=qb, seg=seg,
          use_sparse_core=False, interpret=True, scatter_key_tile=1024,
      )
      for gi, (g, r) in enumerate(zip(kt_7, base_7, strict=True)):
        np.testing.assert_allclose(
            np.asarray(g, np.float32), np.asarray(r, np.float32), atol=1e-5, rtol=1e-5
        )
      fp8_7 = sparse_mla_pallas.sparse_mla_block_shared_joint_kl_bwd_jax(
          qn, qr, ckv, kr, qi, ki, wi, tb_j, qp_j, qs_j, None, ks_j,
          o_p, lse_p, do_lat, scale=scale, kl_scale=0.25, qb=qb, seg=seg,
          use_sparse_core=False, interpret=True,
          scatter_key_tile=1024, bwd_mxu_fp8=True,
      )
      for gi, (got, ref) in enumerate(zip(fp8_7, refs_7, strict=True)):
        g = np.asarray(got, dtype=np.float32)
        r = np.asarray(ref, dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(g)), f"b={b} remat fp8 non-finite grad[{gi}]")
        rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
        # Two-stage e4m3fn scalar-quantized backward (dp -> ds -> dq/dl) has
        # ~5-6.5% theoretical RMS quantization noise on tiny T=16 shapes while
        # maintaining >0.995 cosine similarity; KL grads (4..6) stay BF16.
        tol = 8.0e-2 if gi < 4 else 4.0e-2
        self.assertLess(rel_l2, tol, f"b={b} remat fp8 grad[{gi}] rel_l2={rel_l2:.4e}")
        cos = float(
            np.dot(g.ravel(), r.ravel())
            / max(float(np.linalg.norm(g) * np.linalg.norm(r)), 1e-12)
        )
        self.assertGreater(cos, 0.995, f"b={b} remat fp8 grad[{gi}] cos={cos:.6f}")
      # Indexer KL stays in BF16 when bwd_mxu_fp8=True -> exact match vs BF16 baseline.
      for gi in (4, 5, 6):
        g = np.asarray(fp8_7[gi], dtype=np.float32)
        r = np.asarray(base_7[gi], dtype=np.float32)
        rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
        self.assertLess(rel_l2, 1e-5, f"b={b} KL grad[{gi}] drifted under bwd_mxu_fp8")

      # Zero-remat wuv_fp8 path (both with_kl=True and with_kl=False)
      o_q_i8, o_scale, lse_wuv = sparse_mla_pallas.sparse_mla_block_shared_wuv_fwd_fp8_jax(
          qn, qr, ckv, kr, w_uv, tb_j, qp_j, qs_j, None, ks_j,
          scale=scale, qb=qb, seg=seg, use_sparse_core=False, interpret=True,
      )
      for kl_sc in (0.25, 0.0):
        with self.subTest(b=b, kl_sc=kl_sc):
          base_wuv = sparse_mla_pallas.sparse_mla_block_shared_wuv_bwd_fp8_jax(
              qn, qr, ckv, kr, w_uv,
              qi if kl_sc > 0 else None,
              ki if kl_sc > 0 else None,
              wi if kl_sc > 0 else None,
              tb_j, qp_j, qs_j, None, ks_j, o_q_i8, o_scale, lse_wuv, do_bshd,
              scale=scale, kl_scale=kl_sc, qb=qb, seg=seg,
              use_sparse_core=False, interpret=True,
          )
          fp8_wuv = sparse_mla_pallas.sparse_mla_block_shared_wuv_bwd_fp8_jax(
              qn, qr, ckv, kr, w_uv,
              qi if kl_sc > 0 else None,
              ki if kl_sc > 0 else None,
              wi if kl_sc > 0 else None,
              tb_j, qp_j, qs_j, None, ks_j, o_q_i8, o_scale, lse_wuv, do_bshd,
              scale=scale, kl_scale=kl_sc, qb=qb, seg=seg,
              use_sparse_core=False, interpret=True,
              scatter_key_tile=1024, bwd_mxu_fp8=True,
          )
          for gi, (got, ref) in enumerate(zip(fp8_wuv, base_wuv, strict=True)):
            g = np.asarray(got, dtype=np.float32)
            r = np.asarray(ref, dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(g)), f"b={b} wuv fp8 non-finite grad[{gi}]")
            rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
            tol = 1e-5 if gi >= 5 else 8.0e-2
            self.assertLess(
                rel_l2, tol, f"b={b} kl={kl_sc} wuv fp8 grad[{gi}] rel_l2={rel_l2:.4e}"
            )
            cos = float(
                np.dot(g.ravel(), r.ravel())
                / max(float(np.linalg.norm(g) * np.linalg.norm(r)), 1e-12)
            )
            self.assertGreater(
                cos, 0.995, f"b={b} kl={kl_sc} wuv fp8 grad[{gi}] cos={cos:.6f}"
            )

      # Pure-BF16 zero-remat wuv path (save_bf16=True, o_scale=None):
      # compare against exact unfused BF16 reference (zero FP8 quantization drift).
      o_bf16, lse_bf16 = sparse_mla_pallas.sparse_mla_block_shared_wuv_fwd_fp8_jax(
          qn, qr, ckv, kr, w_uv, tb_j, qp_j, qs_j, None, ks_j,
          scale=scale, qb=qb, seg=seg, use_sparse_core=False,
          save_bf16=True, interpret=True,
      )
      self.assertEqual(o_bf16.dtype, jnp.bfloat16)
      self.assertEqual(o_bf16.shape, do_bshd.shape)
      do_lat_ref = jnp.einsum(
          "bthd,hdc->bthc",
          do_bshd.reshape(b, t, h, d_v).astype(jnp.float32),
          w_uv.astype(jnp.float32),
      ).astype(jnp.bfloat16)
      dw_uv_ref = jnp.einsum(
          "bthd,bthc->hdc",
          do_bshd.reshape(b, t, h, d_v).astype(jnp.float32),
          o_p.astype(jnp.float32),
      ).astype(w_uv.dtype)
      for kl_sc in (0.25, 0.0):
        with self.subTest(save_bf16=True, b=b, kl_sc=kl_sc):
          bf16_wuv = sparse_mla_pallas.sparse_mla_block_shared_wuv_bwd_fp8_jax(
              qn, qr, ckv, kr, w_uv,
              qi if kl_sc > 0 else None,
              ki if kl_sc > 0 else None,
              wi if kl_sc > 0 else None,
              tb_j, qp_j, qs_j, None, ks_j, o_bf16, None, lse_bf16, do_bshd,
              scale=scale, kl_scale=kl_sc, qb=qb, seg=seg,
              use_sparse_core=False, interpret=True,
          )
          if kl_sc > 0:
            ref_unfused = sparse_mla_pallas.sparse_mla_block_shared_joint_kl_bwd_jax(
                qn, qr, ckv, kr, qi, ki, wi,
                tb_j, qp_j, qs_j, None, ks_j, o_p, lse_p, do_lat_ref,
                scale=scale, kl_scale=kl_sc, qb=qb, seg=seg,
                use_sparse_core=False, interpret=True,
            )
            ref_tuple = (*ref_unfused[:4], dw_uv_ref, *ref_unfused[4:])
          else:
            ref_unfused = sparse_mla_pallas.sparse_mla_block_shared_bwd_jax(
                qn, qr, ckv, kr,
                tb_j, qp_j, qs_j, None, ks_j, o_p, lse_p, do_lat_ref,
                scale=scale, qb=qb, seg=seg,
                use_sparse_core=False, interpret=True,
            )
            ref_tuple = (*ref_unfused[:4], dw_uv_ref)
          for gi, (got, ref) in enumerate(zip(bf16_wuv, ref_tuple, strict=True)):
            g = np.asarray(got, dtype=np.float32)
            r = np.asarray(ref, dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(g)), f"b={b} wuv bf16 non-finite grad[{gi}]")
            rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
            self.assertLess(
                rel_l2, 5.0e-3, f"b={b} kl={kl_sc} wuv bf16 grad[{gi}] rel_l2={rel_l2:.4e}"
            )


if __name__ == "__main__":
  unittest.main()
