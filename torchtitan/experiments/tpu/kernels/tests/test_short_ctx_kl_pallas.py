"""CPU interpret unit tests for ``mla_splash`` ``return_teacher=True`` + 2D KL bwd."""

from __future__ import annotations

import unittest

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import torch

from torchtitan.experiments.tpu.kernels import indexer_kl_bwd_2d_pallas
from torchtitan.experiments.tpu.kernels import mla_attention
from torchtitan.experiments.tpu.kernels import mla_splash


def _make_mla_inputs(
    rng: np.random.Generator, b: int, s: int, h: int, dr: int, dtype=jnp.bfloat16
):
  q = jnp.asarray(rng.standard_normal((b, s, h * (128 + dr))) * 0.25, dtype=dtype)
  kv = jnp.asarray(rng.standard_normal((b, s, h * 256)) * 0.25, dtype=dtype)
  k_pe = jnp.asarray(rng.standard_normal((b, s, dr)) * 0.25, dtype=dtype)
  theta = rng.uniform(-np.pi, np.pi, size=(b, s, dr // 2)).astype(np.float32)
  cos = jnp.asarray(np.repeat(np.cos(theta), 2, axis=-1))
  sin_base = np.sin(theta)
  sin = jnp.asarray(
      np.stack([-sin_base, sin_base], axis=-1).reshape(b, s, dr)
  )
  do = jnp.asarray(rng.standard_normal((b, s, h * 128)) * 0.25, dtype=dtype)
  return q, kv, k_pe, cos, sin, do


def _make_sparse_mask_bits(
    rng: np.random.Generator, seg: np.ndarray, keep_prob: float = 0.5
) -> tuple[np.ndarray, jax.Array]:
  b, s = seg.shape
  mask = rng.random((b, s, s)) < keep_prob
  # Guarantee causal self-key is always kept so every query has >=1 valid key.
  idx = np.arange(s)
  mask[:, idx, idx] = True
  return mask, mla_splash.pack_mask_bits(jnp.asarray(mask))


def _ref_teacher_kv(
    q, kv, k_pe, cos, sin, segment_ids, *, scale, mask=None
) -> jax.Array:
  """Exact fp32 head-averaged attention probabilities in kv-major [B, S_kv, S_q]."""
  b, s, hq = q.shape
  dr = k_pe.shape[-1]
  h = hq // (128 + dr)
  qh = q.reshape(b, s, h, 128 + dr).astype(jnp.float32)
  q_nope, q_pe = qh[..., :128], qh[..., 128:]
  q_pe = q_pe * cos[:, :, None] + (
      q_pe.reshape(b, s, h, dr // 2, 2)[..., ::-1].reshape(b, s, h, dr)
  ) * sin[:, :, None]
  kvh = kv.reshape(b, s, h, 2, 128).astype(jnp.float32)
  kn = kvh[:, :, :, 0]
  kp = k_pe.astype(jnp.float32)
  logits = (
      jnp.einsum("bqhd,bkhd->bhqk", q_nope, kn)
      + jnp.einsum("bqhd,bkd->bhqk", q_pe, kp)
  ) * scale
  pos = jnp.arange(s)
  keep = (pos[:, None] >= pos[None, :])[None, None] & (
      segment_ids[:, None, :, None] == segment_ids[:, None, None, :]
  )
  if mask is not None:
    keep = keep & mask[:, None]
  logits = jnp.where(keep, logits, -jnp.inf)
  lse = jax.nn.logsumexp(logits, axis=-1)
  p = jnp.where(keep, jnp.exp(jnp.where(keep, logits - lse[..., None], 0.0)), 0.0)
  teacher_q = jnp.mean(p, axis=1)  # [B, S_q, S_kv]
  return jnp.swapaxes(teacher_q, 1, 2)


def _compute_lse_q(q_idx, k_idx, w_idx, seg, mask=None) -> jax.Array:
  _, s, _, _ = q_idx.shape
  pos = jnp.arange(s)
  keep = (pos[:, None] >= pos[None, :])[None, :, :] & (
      seg[:, :, None] == seg[:, None, :]
  )
  if mask is not None:
    keep = keep & mask
  logits = jnp.einsum(
      "bqhd,bkd->bqhk",
      q_idx.astype(jnp.float32),
      k_idx.astype(jnp.float32),
      precision=jax.lax.Precision.HIGHEST,
  )
  sc = jnp.sum(
      jnp.maximum(logits, 0.0) * w_idx.astype(jnp.float32)[..., None], axis=2
  )
  return jax.nn.logsumexp(jnp.where(keep, sc, -jnp.inf), axis=-1)


class ShortCtxKlPallasTest(unittest.TestCase):

  def test_mla_splash_return_teacher_dense_and_sparse_fused_and_split(self):
    """return_teacher=True matches fp32 teacher and leaves dq/dkv/dk_pe identical."""
    rng = np.random.default_rng(301)
    b, s, h, dr = 2, 256, 4, 64
    scale = (128 + dr) ** -0.5
    q, kv, k_pe, cos, sin, do = _make_mla_inputs(rng, b, s, h, dr)
    seg = np.zeros((b, s), dtype=np.int32)
    seg[0, 128:] = 1
    seg[1, 96:200] = 1
    seg[1, 200:] = 2
    seg_j = jnp.asarray(seg)
    mask_np, mask_bits = _make_sparse_mask_bits(rng, seg, keep_prob=0.5)

    for use_sparse in (False, True):
      mb = mask_bits if use_sparse else None
      m_ref = jnp.asarray(mask_np) if use_sparse else None
      o, lse = mla_splash.mla_splash_fwd(
          q, kv, k_pe, cos, sin, seg_j, scale=scale, mask_bits=mb,
          block_q=128, block_kv=128, heads_per_step=2, interpret=True,
      )
      t_ref = _ref_teacher_kv(
          q, kv, k_pe, cos, sin, seg_j, scale=scale, mask=m_ref
      )
      for split in (False, True):
        for t_dtype in (jnp.float32, jnp.bfloat16):
          with self.subTest(sparse=use_sparse, split=split, t_dtype=t_dtype):
            dq0, dkv0, dkpe0 = mla_splash.mla_splash_bwd(
                q, kv, k_pe, cos, sin, seg_j, o, lse, do, scale=scale,
                mask_bits=mb, block_q=128, block_kv=128, heads_per_step=2,
                split=split, return_teacher=False, interpret=True,
            )
            dq1, dkv1, dkpe1, t_got = mla_splash.mla_splash_bwd(
                q, kv, k_pe, cos, sin, seg_j, o, lse, do, scale=scale,
                mask_bits=mb, block_q=128, block_kv=128, heads_per_step=2,
                split=split, return_teacher=True, teacher_dtype=t_dtype,
                interpret=True,
            )
            # Zero perturbation to attention gradients.
            np.testing.assert_array_equal(np.asarray(dq1), np.asarray(dq0))
            np.testing.assert_array_equal(np.asarray(dkv1), np.asarray(dkv0))
            np.testing.assert_array_equal(np.asarray(dkpe1), np.asarray(dkpe0))
            tol = 1.5e-2 if t_dtype == jnp.bfloat16 else 8e-3
            np.testing.assert_allclose(
                np.asarray(t_got, dtype=np.float32),
                np.asarray(t_ref, dtype=np.float32),
                atol=tol,
                rtol=tol,
            )

  def test_indexer_kl_bwd_2d_dense_sparse_and_multidoc(self):
    """2D Pallas KL backward matches fp32 oracle on dense & #392 mask_bits."""
    rng = np.random.default_rng(317)
    b, s, h_idx, d_idx = 2, 256, 4, 128
    kl_scale = 0.25
    qi = jnp.asarray(rng.standard_normal((b, s, h_idx, d_idx)) * 0.2, dtype=jnp.bfloat16)
    ki = jnp.asarray(rng.standard_normal((b, s, d_idx)) * 0.2, dtype=jnp.bfloat16)
    wi = jnp.asarray(rng.uniform(0.1, 0.5, size=(b, s, h_idx)), dtype=jnp.float32)
    seg = np.zeros((b, s), dtype=np.int32)
    seg[0, 100:] = 1
    seg[1, 64:180] = 1
    seg[1, 180:] = 2
    seg_j = jnp.asarray(seg)
    mask_np, mask_bits = _make_sparse_mask_bits(rng, seg, keep_prob=0.5)

    for use_sparse in (False, True):
      with self.subTest(sparse=use_sparse):
        mb = mask_bits if use_sparse else None
        m_j = jnp.asarray(mask_np) if use_sparse else None
        lse_q = _compute_lse_q(qi, ki, wi, seg_j, mask=m_j)
        # Valid normalized teacher distribution in kv-major [B, S_kv, S_q].
        pos = np.arange(s)
        keep = (pos[:, None] >= pos[None, :])[None, :, :] & (
            seg[:, :, None] == seg[:, None, :]
        )
        if use_sparse:
          keep = keep & mask_np
        raw_t = np.where(keep, rng.uniform(0.1, 1.0, size=(b, s, s)), 0.0)
        raw_t /= np.maximum(raw_t.sum(axis=-1, keepdims=True), 1e-8)
        teacher_kv = jnp.asarray(np.swapaxes(raw_t, 1, 2), dtype=jnp.float32)

        dq_r, dk_r, dw_r = indexer_kl_bwd_2d_pallas.indexer_kl_bwd_2d_pallas(
            qi, ki, wi, lse_q, teacher_kv, mb, seg_j, kl_scale,
            use_reference=True,
        )
        dq_p, dk_p, dw_p = indexer_kl_bwd_2d_pallas.indexer_kl_bwd_2d_pallas(
            qi, ki, wi, lse_q, teacher_kv, mb, seg_j, kl_scale,
            bq=128, bkv=128, interpret=True,
        )
        for name, got, ref in (("dq", dq_p, dq_r), ("dk", dk_p, dk_r), ("dw", dw_p, dw_r)):
          g = np.asarray(got, dtype=np.float32)
          r = np.asarray(ref, dtype=np.float32)
          rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
          self.assertLess(rel_l2, 2.5e-2, f"sparse={use_sparse} {name} rel_l2={rel_l2:.4e}")

  def test_8192_word_block_boundary_crossing_parity(self):
    """S=8192 (2 x 4096-key word blocks) exercises multi-word-block mask_bits."""
    rng = np.random.default_rng(331)
    b, s, h_idx, d_idx = 1, 8192, 2, 128
    kl_scale = 0.25
    qi = jnp.asarray(rng.standard_normal((b, s, h_idx, d_idx)) * 0.15, dtype=jnp.bfloat16)
    ki = jnp.asarray(rng.standard_normal((b, s, d_idx)) * 0.15, dtype=jnp.bfloat16)
    wi = jnp.asarray(rng.uniform(0.1, 0.4, size=(b, s, h_idx)), dtype=jnp.float32)
    # Sparse mask that crosses the 4096-key word-block boundary cleanly:
    # keep only keys in [0, 256) and [4096, 4352) + diagonal so most tiles are
    # skipped (making S=8192 CPU interpret fast while crossing both word blocks!).
    seg = np.zeros((b, s), dtype=np.int32)
    mask_np = np.zeros((b, s, s), dtype=bool)
    idx = np.arange(s)
    mask_np[:, idx, idx] = True
    # Query block 7 ([7168, 8192)) attends to both word block 0 (k in [128, 256))
    # and word block 1 (k in [4096, 4224) and [7936, 8064)).
    mask_np[0, 7168:8192, 128:256] = True
    mask_np[0, 7168:8192, 4096:4224] = True
    mask_np[0, 7168:8192, 7936:8064] = True
    # Also activate keys in [3968, 4096) (bit 31 of word block 0) for q in [4096, 4352).
    mask_np[0, 4096:4352, 3968:4096] = True
    mask_bits = mla_splash.pack_mask_bits(jnp.asarray(mask_np))
    self.assertEqual(mask_bits.shape, (1, 8192, 256))

    seg_j = jnp.asarray(seg)
    lse_q = _compute_lse_q(qi, ki, wi, seg_j, mask=jnp.asarray(mask_np))
    pos = np.arange(s)
    keep = (pos[:, None] >= pos[None, :])[None, :, :] & mask_np
    raw_t = np.where(keep, 1.0, 0.0).astype(np.float32)
    raw_t /= np.maximum(raw_t.sum(axis=-1, keepdims=True), 1e-8)
    teacher_kv = jnp.asarray(np.swapaxes(raw_t, 1, 2), dtype=jnp.float32)

    dq_r, dk_r, dw_r = indexer_kl_bwd_2d_pallas.indexer_kl_bwd_2d_pallas(
        qi, ki, wi, lse_q, teacher_kv, mask_bits, seg_j, kl_scale,
        use_reference=True,
    )
    dq_p, dk_p, dw_p = indexer_kl_bwd_2d_pallas.indexer_kl_bwd_2d_pallas(
        qi, ki, wi, lse_q, teacher_kv, mask_bits, seg_j, kl_scale,
        bq=1024, bkv=1024, interpret=True,
    )
    for name, got, ref in (("dq", dq_p, dq_r), ("dk", dk_p, dk_r), ("dw", dw_p, dw_r)):
      g = np.asarray(got, dtype=np.float32)
      r = np.asarray(ref, dtype=np.float32)
      rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
      self.assertLess(rel_l2, 2.5e-2, f"S=8192 {name} rel_l2={rel_l2:.4e}")

  def test_validation_tile_policy_and_op_registration(self):
    """Rejects S > 8192, preserves #392 tile policy, caps split bkv<=512 for teacher."""
    self.assertTrue(hasattr(torch.ops.pallas, "mla_sparse_expanded_joint_fwd"))
    self.assertTrue(hasattr(torch.ops.pallas, "mla_sparse_expanded_joint_kl_bwd"))
    self.assertTrue(hasattr(torch.ops.pallas, "mla_sparse_expanded_joint_output"))
    self.assertTrue(
        hasattr(torch.ops.pallas, "mla_sparse_expanded_joint_kl_bwd_fp8_output")
    )
    # Verify 4K TPU7x (64 MiB VMEM) tile selection: fp32 teacher downgrades to
    # block_q=512 while bf16 teacher restores full (1024, 512, 4, False).
    with mock.patch.object(
        mla_splash, "_vmem_capacity_bytes", return_value=64 << 20
    ):
      self.assertEqual(
          mla_splash.backward_tiles(
              4096, 128, 64, 2, has_teacher=True, teacher_itemsize=4
          ),
          (512, 512, 4, False),
      )
      self.assertEqual(
          mla_splash.backward_tiles(
              4096, 128, 64, 2, has_teacher=True, teacher_itemsize=2
          ),
          (1024, 512, 4, False),
      )
    # Teacher-aware 8K tile policy caps split block_kv <= 512.
    bq_t, bkv_t, _, split_t = mla_splash.backward_tiles(
        8192, 128, 64, 2, has_teacher=True, teacher_itemsize=4
    )
    self.assertLessEqual(bkv_t, 512)
    self.assertEqual(bq_t % 128, 0)
    self.assertIsInstance(split_t, bool)

    # Validation guard for save_output_fp8 / fused_output_quant.
    z = torch.zeros((1, 128, 4 * 192), dtype=torch.bfloat16)
    kv = torch.zeros((1, 128, 4 * 256), dtype=torch.bfloat16)
    kp = torch.zeros((1, 128, 64), dtype=torch.bfloat16)
    cs = torch.zeros((1, 128, 64), dtype=torch.float32)
    sg = torch.zeros((1, 128), dtype=torch.int32)
    qi = torch.zeros((1, 128, 2, 128), dtype=torch.bfloat16)
    ki = torch.zeros((1, 128, 128), dtype=torch.bfloat16)
    wi = torch.ones((1, 128, 2), dtype=torch.float32)
    lq = torch.zeros((1, 128), dtype=torch.float32)
    with self.assertRaises(ValueError):
      indexer_kl_bwd_2d_pallas.mla_sparse_expanded_joint(
          z, kv, kp, cs, cs, sg, None, qi, ki, wi, lq,
          scale=0.1, kl_scale=0.1, save_output_fp8=False, fused_output_quant=True,
      )

    # S > 8192 must raise ValueError rather than OOMing via O(S^2) fallback.
    q_big = jnp.zeros((1, 8320, 2, 128), dtype=jnp.bfloat16)
    k_big = jnp.zeros((1, 8320, 128), dtype=jnp.bfloat16)
    w_big = jnp.ones((1, 8320, 2), dtype=jnp.float32)
    l_big = jnp.zeros((1, 8320), dtype=jnp.float32)
    t_big = jnp.zeros((1, 8320, 8320), dtype=jnp.float32)
    s_big = jnp.zeros((1, 8320), dtype=jnp.int32)
    with self.assertRaises(ValueError):
      indexer_kl_bwd_2d_pallas.indexer_kl_bwd_2d_pallas(
          q_big, k_big, w_big, l_big, t_big, None, s_big, 0.1, interpret=True
      )

  def test_fp8_saved_output_joint_fwd_and_bwd_matches_bf16(self):
    """FP8-saved masked joint fwd/bwd matches BF16 path within e4m3 tolerance."""
    rng = np.random.default_rng(347)
    b, s, h, dr = 2, 256, 4, 64
    h_idx, d_idx = 4, 128
    scale = (128 + dr) ** -0.5
    kl_scale = 0.25
    q, kv, k_pe, cos, sin, do = _make_mla_inputs(rng, b, s, h, dr)
    qi = jnp.asarray(
        rng.standard_normal((b, s, h_idx, d_idx)) * 0.2, dtype=jnp.bfloat16
    )
    ki = jnp.asarray(
        rng.standard_normal((b, s, d_idx)) * 0.2, dtype=jnp.bfloat16
    )
    wi = jnp.asarray(
        rng.uniform(0.1, 0.5, size=(b, s, h_idx)), dtype=jnp.float32
    )
    seg = np.zeros((b, s), dtype=np.int32)
    seg[0, 128:] = 1
    seg_j = jnp.asarray(seg)
    mask_np, mask_bits = _make_sparse_mask_bits(rng, seg, keep_prob=0.5)
    lse_q = _compute_lse_q(qi, ki, wi, seg_j, mask=jnp.asarray(mask_np))

    orig_fwd = mla_splash.mla_splash_fwd
    orig_bwd = mla_splash.mla_splash_bwd
    orig_kl = indexer_kl_bwd_2d_pallas.indexer_kl_bwd_2d_pallas
    fwd_interp = lambda *a, **kw: orig_fwd(*a, interpret=True, **kw)
    bwd_interp = lambda *a, **kw: orig_bwd(*a, interpret=True, **kw)
    kl_interp = lambda *a, **kw: orig_kl(
        *a, bq=128, bkv=128, interpret=True, **kw
    )
    with (
        mock.patch.object(mla_splash, "mla_splash_fwd", side_effect=fwd_interp),
        mock.patch.object(mla_splash, "mla_splash_bwd", side_effect=bwd_interp),
        mock.patch.object(
            indexer_kl_bwd_2d_pallas,
            "indexer_kl_bwd_2d_pallas",
            side_effect=kl_interp,
        ),
    ):
      o_ref, lse_ref = indexer_kl_bwd_2d_pallas._jax_mla_expanded_joint_fwd(
          q, kv, k_pe, cos, sin, seg_j, mask_bits,
          qi, ki, wi, lse_q, scale, kl_scale, 128, 128, 2,
      )
      ref_grads = indexer_kl_bwd_2d_pallas._jax_mla_expanded_joint_kl_bwd(
          q, kv, k_pe, cos, sin, seg_j, mask_bits,
          qi, ki, wi, lse_q, o_ref, lse_ref, do,
          scale, kl_scale, 128, 128, 2, False,
      )
      for fused_q in (False, True):
        with self.subTest(fused_q=fused_q):
          o_q, o_scale, lse_fp8 = mla_attention._jax_mla_fwd_fp8_output(
              q, kv, k_pe, cos, sin, seg_j, mask_bits,
              scale, 128, 128, 2, fused_q,
          )
          o_deq = indexer_kl_bwd_2d_pallas._jax_mla_expanded_joint_output(
              q, kv, k_pe, cos, sin, seg_j, mask_bits,
              qi, ki, wi, lse_q, o_q, o_scale, lse_fp8,
              scale, kl_scale,
          )
          o_err = float(
              jnp.linalg.norm((o_deq - o_ref).astype(jnp.float32))
              / jnp.linalg.norm(o_ref.astype(jnp.float32))
          )
          self.assertLess(o_err, 0.05)
          got_grads = (
              indexer_kl_bwd_2d_pallas._jax_mla_expanded_joint_kl_bwd_fp8_output(
                  q, kv, k_pe, cos, sin, seg_j, mask_bits,
                  qi, ki, wi, lse_q, o_q, o_scale, lse_fp8, do,
                  scale, kl_scale, 128, 128, 2, False,
              )
          )
          for name, g, r in zip(
              ("dq", "dkv", "dk_pe", "dq_idx", "dk_idx", "dw_idx"),
              got_grads,
              ref_grads,
          ):
            rel = float(
                jnp.linalg.norm((g - r).astype(jnp.float32))
                / max(float(jnp.linalg.norm(r.astype(jnp.float32))), 1e-6)
            )
            self.assertLess(rel, 0.05, f"{name} rel_l2={rel:.4e}")


if __name__ == "__main__":
  unittest.main()
