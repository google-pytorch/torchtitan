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


if __name__ == "__main__":
  unittest.main()
