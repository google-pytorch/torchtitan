"""CPU interpret unit tests for Single-Pass Fused SparseMLA + Indexer KL Backward."""

from __future__ import annotations

import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import torch

from torchtitan.experiments.tpu.kernels import sparse_mla_pallas
from torchtitan.experiments.tpu.kernels._tokamax_sparse_mla import (
    training_pallas_mosaic_tpu_kernel as fwd_k,
    training_reference as ref_k,
)


def _make_causal_topk_and_lse(
    rng: np.random.Generator,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    k_top: int,
) -> tuple[jax.Array, jax.Array]:
  """Pure-JAX causal top-k + exact per-row lse_q over selected keys."""
  b, t, _, _ = q_idx.shape
  s = k_idx.shape[1]
  topk = np.full((b, t, k_top), -1, dtype=np.int32)
  for bi in range(b):
    for qi in range(t):
      avail = min(qi + 1, s)
      take = min(k_top, avail)
      topk[bi, qi, :take] = np.sort(
          rng.choice(avail, size=take, replace=False)
      ).astype(np.int32)
  topk_j = jnp.asarray(topk)
  valid = (topk_j >= 0) & (topk_j < s)
  safe = jnp.where(valid, topk_j, 0)
  k_sel = jax.vmap(lambda x, i: jnp.take(x, i, axis=0))(
      k_idx.astype(jnp.float32), safe
  )  # [B, T, K, D_idx]
  logits = jnp.einsum(
      "bthd,btkd->bthk",
      q_idx.astype(jnp.float32),
      k_sel,
      precision=jax.lax.Precision.HIGHEST,
  )
  scores = jnp.sum(
      jnp.maximum(logits, 0.0) * w_idx.astype(jnp.float32)[..., None], axis=2
  )
  sc_m = jnp.where(valid, scores, -jnp.inf)
  has_any = jnp.any(valid, axis=-1)
  rmax = jnp.max(sc_m, axis=-1, keepdims=True)
  rmax_s = jnp.where(has_any[..., None], rmax, 0.0)
  ex = jnp.where(valid, jnp.exp(jnp.where(valid, sc_m - rmax_s, 0.0)), 0.0)
  lse_q = jnp.where(
      has_any,
      rmax_s[..., 0] + jnp.log(jnp.where(has_any, jnp.sum(ex, axis=-1), 1.0)),
      -jnp.inf,
  )
  return topk_j, lse_q


def _ref_joint_7grads(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    q_idx: jax.Array,
    k_idx: jax.Array,
    w_idx: jax.Array,
    topk_indices: jax.Array,
    do_latent: jax.Array,
    scale: float,
    kl_scale: float,
) -> tuple[jax.Array, ...]:
  """Exact fp32 VJP reference for SparseMLA loss + kl_scale * KL(teacher || q_idx)."""
  s = c_kv.shape[1]
  h = q_nope.shape[2]
  valid = (topk_indices >= 0) & (topk_indices < s)
  safe = jnp.where(valid, topk_indices, 0)

  # Exact detached head-averaged teacher probability over selected keys.
  lat_f = jnp.concatenate(
      [c_kv.astype(jnp.float32), k_rope.astype(jnp.float32)], axis=-1
  )
  q_full = jnp.concatenate(
      [q_nope.astype(jnp.float32), q_rope.astype(jnp.float32)], axis=-1
  )
  g_lat = jax.vmap(lambda x, i: jnp.take(x, i, axis=0))(lat_f, safe)
  z = (
      jnp.einsum("bthc,btkc->bthk", q_full, g_lat, precision=jax.lax.Precision.HIGHEST)
      * jnp.float32(scale)
  )
  vh = valid[:, :, None, :]
  zm = jnp.where(vh, z, -jnp.inf)
  m = jnp.where(jnp.any(vh, axis=-1, keepdims=True), jnp.max(zm, axis=-1, keepdims=True), 0.0)
  p_raw = jnp.where(vh, jnp.exp(jnp.where(vh, z - m, 0.0)), 0.0)
  den = jnp.sum(p_raw, axis=-1, keepdims=True)
  p_att = jnp.where(den > 0.0, p_raw / jnp.where(den > 0.0, den, 1.0), 0.0)
  teacher = jax.lax.stop_gradient(jnp.sum(p_att, axis=2) / float(h))  # [B, T, K]

  def _loss(qn_, qr_, ckv_, kr_, qi_, ki_, wi_):
    o_, _ = ref_k.sparse_mla_training_reference(
        qn_, ckv_, topk_indices, q_rope=qr_, k_rope=kr_, sm_scale=scale
    )
    mla_term = jnp.sum(o_ * do_latent.astype(jnp.float32))
    k_sel = jax.vmap(lambda x, i: jnp.take(x, i, axis=0))(ki_, safe)
    idx_log = jnp.einsum("bthd,btkd->bthk", qi_, k_sel, precision=jax.lax.Precision.HIGHEST)
    sc = jnp.sum(jnp.maximum(idx_log, 0.0) * wi_[..., None], axis=2)
    sc_m = jnp.where(valid, sc, -jnp.inf)
    has_any = jnp.any(valid, axis=-1, keepdims=True)
    rmax = jnp.where(has_any, jnp.max(sc_m, axis=-1, keepdims=True), 0.0)
    ex = jnp.where(valid, jnp.exp(jnp.where(valid, sc - rmax, 0.0)), 0.0)
    lse = rmax + jnp.log(jnp.where(has_any, jnp.sum(ex, axis=-1, keepdims=True), 1.0))
    log_q = jnp.where(valid, sc - lse, 0.0)
    kl_term = jnp.float32(kl_scale) * jnp.sum(jnp.where(valid, -teacher * log_q, 0.0))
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


class SparseMlaJointKlPallasTest(unittest.TestCase):

  def test_pack_unpack_latent_with_indexer_roundtrip(self):
    """Piggybacked [c_kv | k_rope | k_idx] pack/unpack round-trips bit-exactly."""
    rng = np.random.default_rng(3)
    s, d_nope, d_rope, d_idx = 128, 512, 64, 128
    ckv = jnp.asarray(rng.standard_normal((s, d_nope)), dtype=jnp.bfloat16)
    kr = jnp.asarray(rng.standard_normal((s, d_rope)), dtype=jnp.bfloat16)
    ki = jnp.asarray(rng.standard_normal((s, d_idx)), dtype=jnp.bfloat16)
    packed = fwd_k.pack_latent_with_indexer_padded(ckv, kr, ki)
    # 512 + 64 + 128 = 704 bf16 = 352 u32 -> aligned to 384 u32 (same as 512+64!).
    self.assertEqual(packed.shape, (s, 384))
    u_ckv, u_kr, u_ki = fwd_k.unpack_latent_with_indexer_tile(
        packed, d_nope, d_rope, d_idx
    )
    np.testing.assert_array_equal(np.asarray(u_ckv), np.asarray(ckv))
    np.testing.assert_array_equal(np.asarray(u_kr), np.asarray(kr))
    np.testing.assert_array_equal(np.asarray(u_ki), np.asarray(ki))

  def test_fused_joint_7grad_parity_single_and_batched(self):
    """Fused Pallas joint KL backward matches 7-grad fp32 oracle (B=1 & B=2)."""
    rng = np.random.default_rng(61)
    t, s, h, d_nope, d_rope, h_idx, d_idx, k_top = 16, 64, 16, 128, 64, 16, 128, 16
    scale = (d_nope + d_rope) ** -0.5
    kl_scale = 0.25

    for b, pack_batch in ((1, True), (2, True), (2, False)):
      with self.subTest(b=b, pack_batch=pack_batch):
        qn = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)
        qr = jnp.asarray(rng.standard_normal((b, t, h, d_rope)) * 0.25, dtype=jnp.bfloat16)
        ckv = jnp.asarray(rng.standard_normal((b, s, d_nope)) * 0.25, dtype=jnp.bfloat16)
        kr = jnp.asarray(rng.standard_normal((b, s, d_rope)) * 0.25, dtype=jnp.bfloat16)
        qi = jnp.asarray(rng.standard_normal((b, t, h_idx, d_idx)) * 0.2, dtype=jnp.bfloat16)
        ki = jnp.asarray(rng.standard_normal((b, s, d_idx)) * 0.2, dtype=jnp.bfloat16)
        wi = jnp.asarray(rng.uniform(0.1, 0.5, size=(b, t, h_idx)), dtype=jnp.float32)
        do = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)
        topk, lse_q = _make_causal_topk_and_lse(rng, qi, ki, wi, k_top)

        refs = _ref_joint_7grads(
            qn, qr, ckv, kr, qi, ki, wi, topk, do, scale, kl_scale
        )
        with mock.patch.object(
            sparse_mla_pallas,
            "_should_pack_batch",
            return_value=(b > 1 and pack_batch),
        ):
          o_p, lse_p = sparse_mla_pallas.sparse_mla_absorbed_fwd_jax(
              qn, qr, ckv, kr, topk, scale=scale, qb=4, seg=128,
              use_sparse_core=False, interpret=True,
          )
          gots = sparse_mla_pallas.sparse_mla_absorbed_joint_kl_bwd_jax(
              qn, qr, ckv, kr, qi, ki, wi, topk, lse_q, o_p, lse_p, do,
              scale=scale, kl_scale=kl_scale, qb=4, seg=128,
              use_sparse_core=False, interpret=True,
          )

        names = ("dq_nope", "dq_rope", "dc_kv", "dk_rope", "dq_idx", "dk_idx", "dw_idx")
        for name, got, ref in zip(names, gots, refs, strict=True):
          g = np.asarray(got, dtype=np.float32)
          r = np.asarray(ref, dtype=np.float32)
          rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
          self.assertLess(
              rel_l2,
              3.5e-2,
              f"{name} rel_l2={rel_l2:.4e} (b={b}, pack_batch={pack_batch})",
          )

  def test_tiny_unaligned_pure_jax_fallback_7grad_parity(self):
    """Unaligned tiny shape ((qb*h_idx)%8 != 0 or d_idx%128 != 0) hits pure-JAX fallback."""
    rng = np.random.default_rng(73)
    b, t, s, h, d_nope, d_rope, h_idx, d_idx, k_top = 1, 16, 64, 16, 128, 64, 3, 64, 16
    scale = (d_nope + d_rope) ** -0.5
    kl_scale = 0.25
    qn = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)
    qr = jnp.asarray(rng.standard_normal((b, t, h, d_rope)) * 0.25, dtype=jnp.bfloat16)
    ckv = jnp.asarray(rng.standard_normal((b, s, d_nope)) * 0.25, dtype=jnp.bfloat16)
    kr = jnp.asarray(rng.standard_normal((b, s, d_rope)) * 0.25, dtype=jnp.bfloat16)
    qi = jnp.asarray(rng.standard_normal((b, t, h_idx, d_idx)) * 0.2, dtype=jnp.bfloat16)
    ki = jnp.asarray(rng.standard_normal((b, s, d_idx)) * 0.2, dtype=jnp.bfloat16)
    wi = jnp.asarray(rng.uniform(0.1, 0.5, size=(b, t, h_idx)), dtype=jnp.float32)
    do = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)
    topk, lse_q = _make_causal_topk_and_lse(rng, qi, ki, wi, k_top)

    refs = _ref_joint_7grads(
        qn, qr, ckv, kr, qi, ki, wi, topk, do, scale, kl_scale
    )
    o_p, lse_p = sparse_mla_pallas.sparse_mla_absorbed_fwd_jax(
        qn, qr, ckv, kr, topk, scale=scale, qb=4, seg=128,
        use_sparse_core=False, interpret=True,
    )
    gots = sparse_mla_pallas.sparse_mla_absorbed_joint_kl_bwd_jax(
        qn, qr, ckv, kr, qi, ki, wi, topk, lse_q, o_p, lse_p, do,
        scale=scale, kl_scale=kl_scale, qb=4, seg=128,
        use_sparse_core=False, interpret=True,
    )
    names = ("dq_nope", "dq_rope", "dc_kv", "dk_rope", "dq_idx", "dk_idx", "dw_idx")
    for name, got, ref in zip(names, gots, refs, strict=True):
      g = np.asarray(got, dtype=np.float32)
      r = np.asarray(ref, dtype=np.float32)
      rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
      self.assertLess(rel_l2, 2.5e-2, f"fallback {name} rel_l2={rel_l2:.4e}")

  def test_kl_scale_zero_isolation_and_op_registration(self):
    """kl_scale=0 yields exact zero indexer grads and matches bwd_only MLA grads."""
    self.assertTrue(hasattr(torch.ops.pallas, "sparse_mla_absorbed_joint_fwd"))
    self.assertTrue(hasattr(torch.ops.pallas, "sparse_mla_absorbed_joint_kl_bwd"))
    rng = np.random.default_rng(83)
    b, t, s, h, d_nope, d_rope, h_idx, d_idx, k_top = 1, 16, 64, 16, 128, 64, 16, 128, 16
    scale = (d_nope + d_rope) ** -0.5
    qn = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)
    qr = jnp.asarray(rng.standard_normal((b, t, h, d_rope)) * 0.25, dtype=jnp.bfloat16)
    ckv = jnp.asarray(rng.standard_normal((b, s, d_nope)) * 0.25, dtype=jnp.bfloat16)
    kr = jnp.asarray(rng.standard_normal((b, s, d_rope)) * 0.25, dtype=jnp.bfloat16)
    qi = jnp.asarray(rng.standard_normal((b, t, h_idx, d_idx)) * 0.2, dtype=jnp.bfloat16)
    ki = jnp.asarray(rng.standard_normal((b, s, d_idx)) * 0.2, dtype=jnp.bfloat16)
    wi = jnp.asarray(rng.uniform(0.1, 0.5, size=(b, t, h_idx)), dtype=jnp.float32)
    do = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)
    topk, lse_q = _make_causal_topk_and_lse(rng, qi, ki, wi, k_top)

    o_p, lse_p = sparse_mla_pallas.sparse_mla_absorbed_fwd_jax(
        qn, qr, ckv, kr, topk, scale=scale, qb=4, seg=128,
        use_sparse_core=False, interpret=True,
    )
    bwd4 = sparse_mla_pallas.sparse_mla_absorbed_bwd_jax(
        qn, qr, ckv, kr, topk, o_p, lse_p, do, scale=scale, qb=4, seg=128,
        use_sparse_core=False, interpret=True,
    )
    joint7 = sparse_mla_pallas.sparse_mla_absorbed_joint_kl_bwd_jax(
        qn, qr, ckv, kr, qi, ki, wi, topk, lse_q, o_p, lse_p, do,
        scale=scale, kl_scale=0.0, qb=4, seg=128,
        use_sparse_core=False, interpret=True,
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

  def test_wuv_fp8_8grad_5grad_parity_unpacked_scan_cp_and_empty_block(self):
    """Fused w_uv FP8 zero-remat matches fp32 oracle across B=1/2, packed/scan, CP, U_g=0."""
    for name in (
        "sparse_mla_absorbed_wuv_fwd_fp8",
        "sparse_mla_absorbed_wuv_output",
        "sparse_mla_absorbed_wuv_joint_output",
        "sparse_mla_absorbed_wuv_bwd_only_fp8",
        "sparse_mla_absorbed_wuv_joint_kl_bwd_fp8",
    ):
      self.assertTrue(hasattr(torch.ops.pallas, name), f"Missing op {name}")

    def _ref_wuv_grads(
        qn, qr, ckv, kr, w_uv, qi, ki, wi, topk, do_bshd, scale, kl_scale
    ):
      s_len = ckv.shape[1]
      h = qn.shape[2]
      valid = (topk >= 0) & (topk < s_len)
      safe = jnp.where(valid, topk, 0)
      lat_f = jnp.concatenate(
          [ckv.astype(jnp.float32), kr.astype(jnp.float32)], axis=-1
      )
      q_full = jnp.concatenate(
          [qn.astype(jnp.float32), qr.astype(jnp.float32)], axis=-1
      )
      g_lat = jax.vmap(lambda x, i: jnp.take(x, i, axis=0))(lat_f, safe)
      z = (
          jnp.einsum(
              "bthc,btkc->bthk", q_full, g_lat, precision=jax.lax.Precision.HIGHEST
          )
          * jnp.float32(scale)
      )
      vh = valid[:, :, None, :]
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
            qn_, ckv_, topk, q_rope=qr_, k_rope=kr_, sm_scale=scale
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
        k_sel = jax.vmap(lambda x, i: jnp.take(x, i, axis=0))(ki_, safe)
        idx_log = jnp.einsum(
            "bthd,btkd->bthk", qi_, k_sel, precision=jax.lax.Precision.HIGHEST
        )
        sc = jnp.sum(jnp.maximum(idx_log, 0.0) * wi_[..., None], axis=2)
        sc_m = jnp.where(valid, sc, -jnp.inf)
        has_any = jnp.any(valid, axis=-1, keepdims=True)
        rmax = jnp.where(has_any, jnp.max(sc_m, axis=-1, keepdims=True), 0.0)
        ex = jnp.where(
            valid, jnp.exp(jnp.where(valid, sc - rmax, 0.0)), 0.0
        )
        lse = rmax + jnp.log(
            jnp.where(has_any, jnp.sum(ex, axis=-1, keepdims=True), 1.0)
        )
        log_q = jnp.where(valid, sc - lse, 0.0)
        kl_term = jnp.float32(kl_scale) * jnp.sum(
            jnp.where(valid, -teacher * log_q, 0.0)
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
        # (b, t, s, kl_scale, force_unpacked, empty_last_blk)
        (1, 16, 64, 0.25, False, False),
        (1, 16, 64, 0.0, False, False),
        (2, 16, 64, 0.25, False, False),  # packed B=2
        (2, 16, 64, 0.25, True, False),   # unpacked lax.scan B=2 (with_kl)
        (2, 16, 64, 0.0, True, False),    # unpacked lax.scan B=2 (no_kl)
        (1, 16, 128, 0.25, False, True),  # CP (T != S) + empty query block U_g=0
    ]
    h, d_nope, d_rope, d_v, h_idx, d_idx, k_top = 16, 128, 64, 64, 16, 128, 16
    scale = (d_nope + d_rope) ** -0.5

    for idx_case, (b, t, s, kl_sc, force_unp, empty_blk) in enumerate(cases):
      with self.subTest(
          case=idx_case, b=b, t=t, s=s, kl_sc=kl_sc, force_unp=force_unp,
          empty_blk=empty_blk,
      ):
        rng = np.random.default_rng(500 + idx_case)
        qn = jnp.asarray(rng.standard_normal((b, t, h, d_nope)) * 0.25, dtype=jnp.bfloat16)
        qr = jnp.asarray(rng.standard_normal((b, t, h, d_rope)) * 0.25, dtype=jnp.bfloat16)
        ckv = jnp.asarray(rng.standard_normal((b, s, d_nope)) * 0.25, dtype=jnp.bfloat16)
        kr = jnp.asarray(rng.standard_normal((b, s, d_rope)) * 0.25, dtype=jnp.bfloat16)
        w_uv = jnp.asarray(rng.standard_normal((h, d_v, d_nope)) * 0.15, dtype=jnp.bfloat16)
        qi = jnp.asarray(rng.standard_normal((b, t, h_idx, d_idx)) * 0.2, dtype=jnp.bfloat16)
        ki = jnp.asarray(rng.standard_normal((b, s, d_idx)) * 0.2, dtype=jnp.bfloat16)
        wi = jnp.asarray(rng.uniform(0.1, 0.5, size=(b, t, h_idx)), dtype=jnp.float32)
        do_bshd = jnp.asarray(rng.standard_normal((b, t, h, d_v)) * 0.25, dtype=jnp.bfloat16)
        topk, lse_q = _make_causal_topk_and_lse(rng, qi, ki, wi, k_top)
        if empty_blk:
          # Zero-key query block (U_g = 0) on the last block [t-4:t].
          topk = topk.at[:, t - 4 :, :].set(jnp.int32(-1))
          lse_q = lse_q.at[:, t - 4 :].set(jnp.float32(-jnp.inf))

        o_ref, ref_grads = _ref_wuv_grads(
            qn, qr, ckv, kr, w_uv, qi, ki, wi, topk, do_bshd, scale, kl_sc
        )
        o_q_i8, o_scale, lse_p = sparse_mla_pallas.sparse_mla_absorbed_wuv_fwd_fp8_jax(
            qn, qr, ckv, kr, w_uv, topk, scale=scale, qb=4, seg=128,
            use_sparse_core=False, interpret=True,
        )
        self.assertEqual(o_q_i8.dtype, jnp.int8)
        self.assertEqual(o_q_i8.shape, (b, t, h * d_v))
        self.assertEqual(o_scale.shape, (b, t, h, 1))
        self.assertEqual(lse_p.shape, (b, t, h))
        o_got = sparse_mla_pallas.dequantize_output_bshd(
            o_q_i8, o_scale, qn.dtype
        ).reshape(b, t, h, d_v)
        o_rel = float(
            np.linalg.norm(np.asarray(o_got, np.float32) - np.asarray(o_ref, np.float32))
            / max(float(np.linalg.norm(np.asarray(o_ref, np.float32))), 1e-6)
        )
        self.assertLess(o_rel, 5.5e-2, f"o_rel={o_rel:.4e}")
        if empty_blk:
          np.testing.assert_array_equal(
              np.asarray(o_got[:, t - 4 :], np.float32),
              np.zeros((b, 4, h, d_v), dtype=np.float32),
          )

        scan_calls = []
        orig_scan = jax.lax.scan
        def _spy_scan(*args, **kwargs):
          scan_calls.append(True)
          return orig_scan(*args, **kwargs)

        with mock.patch.object(sparse_mla_pallas.lax, "scan", side_effect=_spy_scan):
          gots = sparse_mla_pallas.sparse_mla_absorbed_wuv_bwd_fp8_jax(
              qn, qr, ckv, kr, w_uv,
              qi if kl_sc > 0 else None,
              ki if kl_sc > 0 else None,
              wi if kl_sc > 0 else None,
              topk,
              lse_q if kl_sc > 0 else None,
              o_q_i8, o_scale, lse_p,
              do_bshd.reshape(b, t, h * d_v),
              scale=scale, kl_scale=kl_sc, qb=4, seg=128,
              use_sparse_core=False, interpret=True,
              _force_unpacked_bwd=force_unp,
          )

        if b > 1 and force_unp:
          self.assertEqual(len(scan_calls), 1, "Expected unpacked lax.scan path")
        else:
          self.assertEqual(len(scan_calls), 0, "Expected non-scan path")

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

    # Explicit ValueError on unsupported shapes (no silent fallback).
    with self.assertRaisesRegex(ValueError, "save_output_fp8=True"):
      sparse_mla_pallas.sparse_mla_absorbed_wuv_bwd_fp8_jax(
          jnp.zeros((1, 16, 16, 128), jnp.bfloat16),
          jnp.zeros((1, 16, 16, 64), jnp.bfloat16),
          jnp.zeros((1, 64, 128), jnp.bfloat16),
          jnp.zeros((1, 64, 64), jnp.bfloat16),
          jnp.zeros((16, 64, 128), jnp.bfloat16),
          jnp.zeros((1, 16, 3, 64), jnp.bfloat16),
          jnp.zeros((1, 64, 64), jnp.bfloat16),
          jnp.zeros((1, 16, 3), jnp.float32),
          jnp.zeros((1, 16, 16), jnp.int32),
          jnp.zeros((1, 16), jnp.float32),
          jnp.zeros((1, 16, 16 * 64), jnp.int8),
          jnp.ones((1, 16, 16, 1), jnp.float32),
          jnp.zeros((1, 16, 16), jnp.float32),
          jnp.zeros((1, 16, 16 * 64), jnp.bfloat16),
          scale=scale, kl_scale=0.25, qb=4, seg=128,
          use_sparse_core=False, interpret=True,
      )



  def test_in_vmem_q_rope_absorbed_wuv_fp8_joint_kl_interpret(self):
    """No-KL and Joint-KL backward parity for in-VMEM q_pe ComplexRoPE on Exact Absorbed wuv_fp8."""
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
        rng = np.random.default_rng(430 + int(with_kl))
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
        topk_np = np.zeros((b, t, k_top), dtype=np.int32)
        for bi in range(b):
          for ti in range(t):
            pool = np.arange(min(s, ti + k_top), dtype=np.int32)
            topk_np[bi, ti] = np.sort(rng.choice(pool, size=k_top, replace=False))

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
        tk_j = jnp.asarray(topk_np, jnp.int32)
        lseq_j = jnp.zeros((b, t), jnp.float32) if with_kl else None
        cos_j = jnp.asarray(cos_t.numpy(), jnp.float32)
        sin_j = jnp.asarray(sin_t.numpy(), jnp.float32)

        oq_ext, osc_ext, lse_ext = smp.sparse_mla_absorbed_wuv_fwd_fp8_jax(
            qn_j, qpe_j, ckv_j, kr_j, wuv_j, tk_j, scale, qb, seg, use_sparse_core=False, interpret=True
        )
        oq_in, osc_in, lse_in = smp.sparse_mla_absorbed_wuv_fwd_fp8_jax(
            qn_j, qpr_j, ckv_j, kr_j, wuv_j, tk_j, scale, qb, seg,
            q_rope_cos=cos_j, q_rope_sin=sin_j, use_sparse_core=False, interpret=True
        )
        g_ext = smp.sparse_mla_absorbed_wuv_bwd_fp8_jax(
            qn_j, qpe_j, ckv_j, kr_j, wuv_j, qi_j, ki_j, wi_j, tk_j, lseq_j,
            oq_ext, osc_ext, lse_ext, do_j, scale, 0.25 if with_kl else 0.0, qb, seg, use_sparse_core=False, interpret=True
        )
        g_in = smp.sparse_mla_absorbed_wuv_bwd_fp8_jax(
            qn_j, qpr_j, ckv_j, kr_j, wuv_j, qi_j, ki_j, wi_j, tk_j, lseq_j,
            oq_in, osc_in, lse_in, do_j, scale, 0.25 if with_kl else 0.0, qb, seg,
            q_rope_cos=cos_j, q_rope_sin=sin_j, use_sparse_core=False, interpret=True
        )
        q_pe_roped_pt.backward(torch.from_numpy(np.asarray(g_ext[1], np.float32)).to(torch.bfloat16))
        ref_dqr = q_pe_raw_pt.grad.float().numpy()
        got_dqr = np.asarray(g_in[1], np.float32)
        self.assertLess(np.linalg.norm(got_dqr - ref_dqr) / (np.linalg.norm(ref_dqr) + 1e-8), 1e-2)
        idxs = (0, 2, 3, 4, 5, 6, 7) if with_kl else (0, 2, 3, 4)
        for gi in idxs:
          a, r = np.asarray(g_in[gi], np.float32), np.asarray(g_ext[gi], np.float32)
          self.assertLess(np.linalg.norm(a - r) / (np.linalg.norm(r) + 1e-8), 1e-2)

  def test_pack_aligned_split_padded_roundtrip(self):
    """Aligned split packer produces expected u32 widths and bit-exact roundtrip."""
    self.assertEqual(fwd_k.aligned_split_row_width(512, 64, 128), (384, 384))
    self.assertEqual(fwd_k.aligned_split_row_width(512, 64, 0), (320, 384))
    self.assertEqual(fwd_k.aligned_split_row_width(128, 64, 128), (192, 256))

    rng = np.random.default_rng(109)
    for d_nope, d_rope, d_idx in ((512, 64, 128), (512, 64, 0), (128, 64, 128)):
      with self.subTest(d_nope=d_nope, d_rope=d_rope, d_idx=d_idx):
        s = 128
        ckv = jnp.asarray(rng.standard_normal((s, d_nope)), dtype=jnp.bfloat16)
        kr = jnp.asarray(rng.standard_normal((s, d_rope)), dtype=jnp.bfloat16)
        ki = (
            jnp.asarray(rng.standard_normal((s, d_idx)), dtype=jnp.bfloat16)
            if d_idx > 0
            else None
        )
        packed = fwd_k.pack_aligned_split_padded(ckv, kr, ki)
        _, w_pad = fwd_k.aligned_split_row_width(d_nope, d_rope, d_idx)
        self.assertEqual(packed.shape, (s, w_pad))
        self.assertEqual(packed.dtype, jnp.uint32)
        hn = d_nope // 2
        lo_all, hi_all = fwd_k.unpack_u32_pair_vmem(
            packed, use_unpack_elem=False
        )
        np.testing.assert_array_equal(
            np.asarray(lo_all[:, :hn]), np.asarray(ckv[:, :hn])
        )
        np.testing.assert_array_equal(
            np.asarray(hi_all[:, :hn]), np.asarray(ckv[:, hn:])
        )
        np.testing.assert_array_equal(
            np.asarray(lo_all[:, hn : hn + d_rope]), np.asarray(kr)
        )
        if d_idx > 0:
          np.testing.assert_array_equal(
              np.asarray(hi_all[:, hn : hn + d_idx]), np.asarray(ki)
          )

  def test_joint_kl_aligned_split_and_bwd_mxu_fp8_remat_and_wuv_fp8(self):
    """Exact aligned_split (lossless) & bwd_mxu_fp8 work across remat + zero-remat + KL/no-KL."""
    rng = np.random.default_rng(701)
    b, t, s, h, d_nope, d_rope, d_v, h_idx, d_idx, k_top = (
        2, 16, 64, 16, 128, 64, 64, 16, 128, 16
    )
    scale = (d_nope + d_rope) ** -0.5
    kl_scale = 0.25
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
    topk, lse_q = _make_causal_topk_and_lse(rng, qi, ki, wi, k_top)

    # 1. Remat path: aligned_split lossless vs BF16 + bwd_mxu_fp8 parity vs fp32 oracle.
    refs_7 = _ref_joint_7grads(
        qn, qr, ckv, kr, qi, ki, wi, topk, do_lat, scale, kl_scale
    )
    o_p, lse_p = sparse_mla_pallas.sparse_mla_absorbed_fwd_jax(
        qn, qr, ckv, kr, topk, scale=scale, qb=4, seg=128,
        use_sparse_core=False, interpret=True,
    )
    base_7 = sparse_mla_pallas.sparse_mla_absorbed_joint_kl_bwd_jax(
        qn, qr, ckv, kr, qi, ki, wi, topk, lse_q, o_p, lse_p, do_lat,
        scale=scale, kl_scale=kl_scale, qb=4, seg=128,
        use_sparse_core=False, interpret=True,
    )
    aligned_7 = sparse_mla_pallas.sparse_mla_absorbed_joint_kl_bwd_jax(
        qn, qr, ckv, kr, qi, ki, wi, topk, lse_q, o_p, lse_p, do_lat,
        scale=scale, kl_scale=kl_scale, qb=4, seg=128,
        use_sparse_core=False, interpret=True,
        aligned_split_bwd=True, scatter_key_tile=1024,
    )
    names_7 = ("dq_nope", "dq_rope", "dc_kv", "dk_rope", "dq_idx", "dk_idx", "dw_idx")
    for name, got, ref in zip(names_7, aligned_7, base_7, strict=True):
      g = np.asarray(got, dtype=np.float32)
      r = np.asarray(ref, dtype=np.float32)
      rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
      self.assertLessEqual(rel_l2, 7.5e-5, f"remat aligned {name} rel_l2={rel_l2:.4e}")

    for aligned_flag in (False, True):
      fp8_7 = sparse_mla_pallas.sparse_mla_absorbed_joint_kl_bwd_jax(
          qn, qr, ckv, kr, qi, ki, wi, topk, lse_q, o_p, lse_p, do_lat,
          scale=scale, kl_scale=kl_scale, qb=4, seg=128,
          use_sparse_core=False, interpret=True,
          bwd_mxu_fp8=True, aligned_split_bwd=aligned_flag,
          scatter_key_tile=1024,
      )
      for name, got, ref in zip(names_7, fp8_7, refs_7, strict=True):
        g = np.asarray(got, dtype=np.float32)
        r = np.asarray(ref, dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(g)), f"non-finite {name}")
        rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
        self.assertLess(
            rel_l2, 6.0e-2, f"remat fp8 aligned={aligned_flag} {name} rel_l2={rel_l2:.4e}"
        )

    # 2. Zero-remat wuv_fp8 path (packed + unpacked lax.scan, with_kl + no_kl).
    o_q_i8, o_scale, lse_wuv = sparse_mla_pallas.sparse_mla_absorbed_wuv_fwd_fp8_jax(
        qn, qr, ckv, kr, w_uv, topk, scale=scale, qb=4, seg=128,
        use_sparse_core=False, interpret=True,
    )
    for kl_sc, force_unp in ((0.25, False), (0.25, True), (0.0, False)):
      with self.subTest(kl_sc=kl_sc, force_unp=force_unp):
        base_wuv = sparse_mla_pallas.sparse_mla_absorbed_wuv_bwd_fp8_jax(
            qn, qr, ckv, kr, w_uv,
            qi if kl_sc > 0 else None,
            ki if kl_sc > 0 else None,
            wi if kl_sc > 0 else None,
            topk, lse_q if kl_sc > 0 else None,
            o_q_i8, o_scale, lse_wuv, do_bshd,
            scale=scale, kl_scale=kl_sc, qb=4, seg=128,
            use_sparse_core=False, interpret=True,
            _force_unpacked_bwd=force_unp,
        )
        aligned_wuv = sparse_mla_pallas.sparse_mla_absorbed_wuv_bwd_fp8_jax(
            qn, qr, ckv, kr, w_uv,
            qi if kl_sc > 0 else None,
            ki if kl_sc > 0 else None,
            wi if kl_sc > 0 else None,
            topk, lse_q if kl_sc > 0 else None,
            o_q_i8, o_scale, lse_wuv, do_bshd,
            scale=scale, kl_scale=kl_sc, qb=4, seg=128,
            use_sparse_core=False, interpret=True,
            _force_unpacked_bwd=force_unp,
            aligned_split_bwd=True, scatter_key_tile=1024,
        )
        for gi, (got, ref) in enumerate(zip(aligned_wuv, base_wuv, strict=True)):
          g = np.asarray(got, dtype=np.float32)
          r = np.asarray(ref, dtype=np.float32)
          rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
          self.assertLessEqual(rel_l2, 7.5e-5, f"wuv aligned grad[{gi}] rel_l2={rel_l2:.4e}")

        fp8_wuv = sparse_mla_pallas.sparse_mla_absorbed_wuv_bwd_fp8_jax(
            qn, qr, ckv, kr, w_uv,
            qi if kl_sc > 0 else None,
            ki if kl_sc > 0 else None,
            wi if kl_sc > 0 else None,
            topk, lse_q if kl_sc > 0 else None,
            o_q_i8, o_scale, lse_wuv, do_bshd,
            scale=scale, kl_scale=kl_sc, qb=4, seg=128,
            use_sparse_core=False, interpret=True,
            _force_unpacked_bwd=force_unp,
            aligned_split_bwd=True, bwd_mxu_fp8=True, scatter_key_tile=1024,
        )
        for gi, (got, ref) in enumerate(zip(fp8_wuv, base_wuv, strict=True)):
          g = np.asarray(got, dtype=np.float32)
          r = np.asarray(ref, dtype=np.float32)
          self.assertTrue(np.all(np.isfinite(g)), f"wuv fp8 non-finite grad[{gi}]")
          rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
          self.assertLess(rel_l2, 6.0e-2, f"wuv fp8 grad[{gi}] rel_l2={rel_l2:.4e}")

    # 3. Pure-BF16 zero-remat wuv path (save_bf16=True, o_scale=None):
    # exact BF16 match vs unfused reference with zero FP8 quantization error.
    o_bf16, lse_bf16 = sparse_mla_pallas.sparse_mla_absorbed_wuv_fwd_fp8_jax(
        qn, qr, ckv, kr, w_uv, topk, scale=scale, qb=4, seg=128,
        use_sparse_core=False, save_bf16=True, interpret=True,
    )
    self.assertEqual(o_bf16.dtype, jnp.bfloat16)
    self.assertEqual(o_bf16.shape, do_bshd.shape)
    o_ref_lat = sparse_mla_pallas.sparse_mla_absorbed_fwd_jax(
        qn, qr, ckv, kr, topk, scale=scale, qb=4, seg=128,
        use_sparse_core=False, interpret=True,
    )[0]
    o_ref_bshd = jnp.einsum(
        "bthc,hdc->bthd",
        o_ref_lat.astype(jnp.float32),
        w_uv.astype(jnp.float32),
    ).astype(jnp.bfloat16).reshape(o_bf16.shape)
    np.testing.assert_allclose(
        np.asarray(o_bf16, dtype=np.float32),
        np.asarray(o_ref_bshd, dtype=np.float32),
        rtol=1e-2, atol=2e-2,
    )
    # Compare pure-BF16 wuv_bwd against the exact unfused BF16 joint-KL reference
    # (not FP8 o_q_i8, which adds ~2.6% e4m3 quantization error to delta).
    do_lat_ref = jnp.einsum(
        "bthd,hdc->bthc",
        do_bshd.reshape(b, t, h, d_v).astype(jnp.float32),
        w_uv.astype(jnp.float32),
    ).astype(jnp.bfloat16)
    dw_uv_ref = jnp.einsum(
        "bthd,bthc->hdc",
        do_bshd.reshape(b, t, h, d_v).astype(jnp.float32),
        o_ref_lat.astype(jnp.float32),
    ).astype(w_uv.dtype)
    for kl_sc, force_unp in ((0.25, False), (0.25, True), (0.0, False)):
      with self.subTest(save_bf16=True, kl_sc=kl_sc, force_unp=force_unp):
        bf16_wuv = sparse_mla_pallas.sparse_mla_absorbed_wuv_bwd_fp8_jax(
            qn, qr, ckv, kr, w_uv,
            qi if kl_sc > 0 else None,
            ki if kl_sc > 0 else None,
            wi if kl_sc > 0 else None,
            topk, lse_q if kl_sc > 0 else None,
            o_bf16, None, lse_bf16, do_bshd,
            scale=scale, kl_scale=kl_sc, qb=4, seg=128,
            use_sparse_core=False, interpret=True,
            aligned_split_bwd=True, _force_unpacked_bwd=force_unp,
        )
        if kl_sc > 0:
          ref_unfused = sparse_mla_pallas.sparse_mla_absorbed_joint_kl_bwd_jax(
              qn, qr, ckv, kr, qi, ki, wi, topk, lse_q,
              o_ref_lat, lse_bf16, do_lat_ref,
              scale=scale, kl_scale=kl_sc, qb=4, seg=128,
              use_sparse_core=False, interpret=True,
          )
          ref_tuple = (*ref_unfused[:4], dw_uv_ref, *ref_unfused[4:])
        else:
          ref_unfused = sparse_mla_pallas.sparse_mla_absorbed_bwd_jax(
              qn, qr, ckv, kr, topk, o_ref_lat, lse_bf16, do_lat_ref,
              scale=scale, qb=4, seg=128,
              use_sparse_core=False, interpret=True,
          )
          ref_tuple = (*ref_unfused, dw_uv_ref)
        for gi, (got, ref) in enumerate(zip(bf16_wuv, ref_tuple, strict=True)):
          g = np.asarray(got, dtype=np.float32)
          r = np.asarray(ref, dtype=np.float32)
          self.assertTrue(np.all(np.isfinite(g)), f"wuv bf16 non-finite grad[{gi}]")
          rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
          self.assertLess(rel_l2, 5.0e-3, f"wuv bf16 grad[{gi}] rel_l2={rel_l2:.4e}")

  def test_delta_from_bf16_output_bshd_pallas_parity(self):
    key = jax.random.PRNGKey(321)
    k1, k2 = jax.random.split(key)
    b, t, h, d_v = 2, 32, 128, 128
    o_bf16 = jax.random.normal(k1, (b, t, h * d_v), dtype=jnp.bfloat16)
    do_bf16 = jax.random.normal(k2, (b, t, h * d_v), dtype=jnp.bfloat16)
    got = sparse_mla_pallas.delta_from_bf16_output_bshd(
        o_bf16, do_bf16, h=h, d_v=d_v, use_pallas=True, interpret=True
    )
    ref = sparse_mla_pallas.delta_from_bf16_output_bshd(
        o_bf16, do_bf16, h=h, d_v=d_v, use_pallas=False
    )
    np.testing.assert_allclose(
        np.asarray(got, dtype=np.float32),
        np.asarray(ref, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )


if __name__ == "__main__":
  unittest.main()
