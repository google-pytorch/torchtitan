"""CPU interpret unit tests for Absorbed SparseMLA Backward Pallas kernel."""

from __future__ import annotations

import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import torch

from torchtitan.experiments.tpu.kernels import sparse_mla_pallas
from torchtitan.experiments.tpu.kernels._tokamax_sparse_mla import (
    training_pallas_mosaic_tpu_vjp_kernel as vjp_k,
    training_reference as ref_k,
)


def _make_causal_topk(
    rng: np.random.Generator, b: int, t: int, s: int, k_top: int
) -> np.ndarray:
  out = np.full((b, t, k_top), -1, dtype=np.int32)
  for bi in range(b):
    for qi in range(t):
      avail = min(qi + 1, s)
      take = min(k_top, avail)
      out[bi, qi, :take] = np.sort(
          rng.choice(avail, size=take, replace=False)
      ).astype(np.int32)
  return out


def _ref_bwd_4grads(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    topk_indices: jax.Array,
    do_latent: jax.Array,
    scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  def _fwd(qn_, qr_, ckv_, kr_):
    o_, (lse_, _) = ref_k.sparse_mla_training_reference(
        qn_,
        ckv_,
        topk_indices,
        q_rope=qr_,
        k_rope=kr_,
        sm_scale=scale,
    )
    return o_, lse_

  (o_ref, lse_ref), vjp_fn = jax.vjp(
      _fwd,
      q_nope.astype(jnp.float32),
      q_rope.astype(jnp.float32),
      c_kv.astype(jnp.float32),
      k_rope.astype(jnp.float32),
  )
  dqn, dqr, dckv, dkr = vjp_fn(
      (do_latent.astype(jnp.float32), jnp.zeros_like(lse_ref))
  )
  return o_ref, lse_ref, dqn, dqr, dckv, dkr


class SparseMlaBwdPallasTest(unittest.TestCase):

  def test_sorted_edge_positions_matches_searchsorted(self):
    """Linear-scan edge locator matches jnp.searchsorted across edge cases."""
    rng = np.random.default_rng(5)
    nb, row_len, s_pad, sub = 8, 64, 128, 8
    keys = np.sort(rng.integers(0, 120, size=(nb, row_len)), axis=-1).astype(
        np.int32
    )
    # Inject empty rows and all-BIG rows.
    keys[0, :] = 2**30
    keys[1, 32:] = 2**30
    edges = np.arange(0, s_pad + 1, sub, dtype=np.int32)

    got = np.asarray(
        vjp_k._sorted_edge_positions(jnp.asarray(keys), s_pad, sub)
    )
    ref = np.asarray(
        jax.vmap(lambda r: jnp.searchsorted(r, jnp.asarray(edges), side="left"))(
            jnp.asarray(keys)
        )
    )
    np.testing.assert_array_equal(got, ref)

  def test_bwd_4grad_parity_single_and_batched_packed_and_unpacked(self):
    """4-grad (dq_n, dq_r, dc_kv, dk_r) parity vs fp32 VJP for B=1 & B=2."""
    rng = np.random.default_rng(41)
    t, s, h, d_nope, d_rope, k_top = 16, 64, 16, 128, 64, 16
    scale = (d_nope + d_rope) ** -0.5

    for b, pack_batch in ((1, True), (2, True), (2, False)):
      with self.subTest(b=b, pack_batch=pack_batch):
        qn = jnp.asarray(
            rng.standard_normal((b, t, h, d_nope)) * 0.3, dtype=jnp.bfloat16
        )
        qr = jnp.asarray(
            rng.standard_normal((b, t, h, d_rope)) * 0.3, dtype=jnp.bfloat16
        )
        ckv = jnp.asarray(
            rng.standard_normal((b, s, d_nope)) * 0.3, dtype=jnp.bfloat16
        )
        kr = jnp.asarray(
            rng.standard_normal((b, s, d_rope)) * 0.3, dtype=jnp.bfloat16
        )
        do = jnp.asarray(
            rng.standard_normal((b, t, h, d_nope)) * 0.3, dtype=jnp.bfloat16
        )
        topk = jnp.asarray(_make_causal_topk(rng, b, t, s, k_top))

        _, _, dqn_r, dqr_r, dckv_r, dkr_r = _ref_bwd_4grads(
            qn, qr, ckv, kr, topk, do, scale
        )
        with mock.patch.object(
            sparse_mla_pallas,
            "_should_pack_batch",
            return_value=(b > 1 and pack_batch),
        ):
          o_p, lse_p = sparse_mla_pallas.sparse_mla_absorbed_fwd_jax(
              qn,
              qr,
              ckv,
              kr,
              topk,
              scale=scale,
              qb=4,
              seg=128,
              use_sparse_core=False,
              interpret=True,
          )
          dqn_p, dqr_p, dckv_p, dkr_p = (
              sparse_mla_pallas.sparse_mla_absorbed_bwd_jax(
                  qn,
                  qr,
                  ckv,
                  kr,
                  topk,
                  o_p,
                  lse_p,
                  do,
                  scale=scale,
                  qb=4,
                  seg=128,
                  use_sparse_core=False,
                  interpret=True,
              )
          )

        for name, got, ref in (
            ("dq_nope", dqn_p, dqn_r),
            ("dq_rope", dqr_p, dqr_r),
            ("dc_kv", dckv_p, dckv_r),
            ("dk_rope", dkr_p, dkr_r),
        ):
          g = np.asarray(got, dtype=np.float32)
          r = np.asarray(ref, dtype=np.float32)
          rel_l2 = float(
              np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6)
          )
          self.assertLess(
              rel_l2,
              2.5e-2,
              f"{name} rel_l2={rel_l2:.4e} (b={b}, pack_batch={pack_batch})",
          )

  def test_bwd_empty_row_zero_grad(self):
    """All-(-1) padded query row produces zero dq without NaNs."""
    rng = np.random.default_rng(53)
    b, t, s, h, d_nope, d_rope, k_top = 1, 16, 64, 16, 128, 64, 16
    scale = (d_nope + d_rope) ** -0.5
    qn = jnp.asarray(
        rng.standard_normal((b, t, h, d_nope)) * 0.3, dtype=jnp.bfloat16
    )
    qr = jnp.asarray(
        rng.standard_normal((b, t, h, d_rope)) * 0.3, dtype=jnp.bfloat16
    )
    ckv = jnp.asarray(
        rng.standard_normal((b, s, d_nope)) * 0.3, dtype=jnp.bfloat16
    )
    kr = jnp.asarray(
        rng.standard_normal((b, s, d_rope)) * 0.3, dtype=jnp.bfloat16
    )
    do = jnp.asarray(
        rng.standard_normal((b, t, h, d_nope)) * 0.3, dtype=jnp.bfloat16
    )
    topk = _make_causal_topk(rng, b, t, s, k_top)
    topk[0, 0, :] = -1
    topk_j = jnp.asarray(topk)

    o_p, lse_p = sparse_mla_pallas.sparse_mla_absorbed_fwd_jax(
        qn, qr, ckv, kr, topk_j, scale=scale, qb=4, seg=128,
        use_sparse_core=False, interpret=True,
    )
    dqn_p, dqr_p, dckv_p, dkr_p = sparse_mla_pallas.sparse_mla_absorbed_bwd_jax(
        qn, qr, ckv, kr, topk_j, o_p, lse_p, do, scale=scale, qb=4, seg=128,
        use_sparse_core=False, interpret=True,
    )
    for arr in (dqn_p, dqr_p, dckv_p, dkr_p):
      self.assertTrue(bool(jnp.all(jnp.isfinite(arr))))
    np.testing.assert_array_equal(
        np.asarray(dqn_p[0, 0], dtype=np.float32),
        np.zeros((h, d_nope), dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(dqr_p[0, 0], dtype=np.float32),
        np.zeros((h, d_rope), dtype=np.float32),
    )

  def test_bwd_op_and_autograd_registration(self):
    """Verifies backward custom op is registered under pallas:: namespace."""
    self.assertTrue(hasattr(torch.ops.pallas, "sparse_mla_absorbed_fwd"))
    self.assertTrue(hasattr(torch.ops.pallas, "sparse_mla_absorbed_bwd_only"))



  def test_delta_from_fp8_output_bshd_and_bt32_guard(self):
    """Verifies streaming Pallas TC delta_from_fp8_output_bshd on bt%32==0 and fallback."""
    from torchtitan.experiments.tpu.kernels import sparse_mla_pallas as smp
    for b, t in ((1, 32), (2, 16), (1, 24)):
      with self.subTest(b=b, t=t):
        rng = np.random.default_rng(b * 200 + t)
        o_np = (rng.standard_normal((b, t, 8, 128)) * 0.5).astype(np.float32)
        do_np = (rng.standard_normal((b, t, 8 * 128)) * 0.5).astype(np.float32)
        oq_i8, o_scale = smp.quantize_output_bshd(jnp.asarray(o_np, jnp.bfloat16))
        do_j = jnp.asarray(do_np, jnp.bfloat16)
        d_pallas = smp.delta_from_fp8_output_bshd(oq_i8, o_scale, do_j, jnp.bfloat16, interpret=True)
        d_xla = smp.delta_from_fp8_output_bshd(oq_i8, o_scale, do_j, jnp.bfloat16, use_pallas=False)
        np.testing.assert_allclose(np.asarray(d_pallas), np.asarray(d_xla), rtol=1e-4, atol=1e-4)

  def test_select_subt_bwd_prefers_subt1(self):
    """P7A default: Exact qb=4 seg=1024 and bshare8 qb=8 seg=512 pick subt=1."""
    from torchtitan.experiments.tpu.kernels import sparse_mla_pallas as smp
    self.assertEqual(smp._select_subt_bwd(4, 128, 1024), 1)
    self.assertEqual(smp._select_subt_bwd(8, 128, 512), 1)
    self.assertEqual(smp._select_subt_bwd(8, 128, 1024), 2)

  def test_resolve_scatter_key_tile(self):
    """Verifies default and opt-in scatter_key_tile resolution."""
    self.assertEqual(
        sparse_mla_pallas._resolve_scatter_key_tile(32768, True, None), 2048
    )
    self.assertEqual(
        sparse_mla_pallas._resolve_scatter_key_tile(32768, True, 0), 2048
    )
    self.assertEqual(
        sparse_mla_pallas._resolve_scatter_key_tile(32768, True, 1024), 1024
    )
    self.assertEqual(
        sparse_mla_pallas._resolve_scatter_key_tile(512, True, 1024), 512
    )
    self.assertEqual(
        sparse_mla_pallas._resolve_scatter_key_tile(64, False, 1024), 128
    )

  def test_bwd_aligned_split_lossless(self):
    """Exact aligned_split is lossless (<=7.5e-5 vs BF16), and bwd_mxu_fp8/scatter_tile match oracle."""
    rng = np.random.default_rng(91)
    t, s, h, d_nope, d_rope, k_top = 16, 64, 16, 128, 64, 16
    scale = (d_nope + d_rope) ** -0.5

    for b in (1, 2):
      with self.subTest(b=b):
        qn = jnp.asarray(
            rng.standard_normal((b, t, h, d_nope)) * 0.3, dtype=jnp.bfloat16
        )
        qr = jnp.asarray(
            rng.standard_normal((b, t, h, d_rope)) * 0.3, dtype=jnp.bfloat16
        )
        ckv = jnp.asarray(
            rng.standard_normal((b, s, d_nope)) * 0.3, dtype=jnp.bfloat16
        )
        kr = jnp.asarray(
            rng.standard_normal((b, s, d_rope)) * 0.3, dtype=jnp.bfloat16
        )
        do = jnp.asarray(
            rng.standard_normal((b, t, h, d_nope)) * 0.3, dtype=jnp.bfloat16
        )
        topk = jnp.asarray(_make_causal_topk(rng, b, t, s, k_top))

        _, _, dqn_r, dqr_r, dckv_r, dkr_r = _ref_bwd_4grads(
            qn, qr, ckv, kr, topk, do, scale
        )
        o_p, lse_p = sparse_mla_pallas.sparse_mla_absorbed_fwd_jax(
            qn, qr, ckv, kr, topk, scale=scale, qb=4, seg=128,
            use_sparse_core=False, interpret=True,
        )
        base = sparse_mla_pallas.sparse_mla_absorbed_bwd_jax(
            qn, qr, ckv, kr, topk, o_p, lse_p, do, scale=scale, qb=4, seg=128,
            use_sparse_core=False, interpret=True,
        )
        aligned = sparse_mla_pallas.sparse_mla_absorbed_bwd_jax(
            qn, qr, ckv, kr, topk, o_p, lse_p, do, scale=scale, qb=4, seg=128,
            use_sparse_core=False, interpret=True,
            aligned_split_bwd=True, scatter_key_tile=1024,
        )
        for name, got, ref in zip(
            ("dq_nope", "dq_rope", "dc_kv", "dk_rope"), aligned, base, strict=True
        ):
          g = np.asarray(got, dtype=np.float32)
          r = np.asarray(ref, dtype=np.float32)
          rel_l2 = float(np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6))
          self.assertLessEqual(
              rel_l2, 7.5e-5, f"aligned_split {name} drift rel_l2={rel_l2:.4e}"
          )

        for aligned_flag in (False, True):
          fp8 = sparse_mla_pallas.sparse_mla_absorbed_bwd_jax(
              qn, qr, ckv, kr, topk, o_p, lse_p, do, scale=scale, qb=4, seg=128,
              use_sparse_core=False, interpret=True,
              bwd_mxu_fp8=True, aligned_split_bwd=aligned_flag,
              scatter_key_tile=1024,
          )
          for name, got, ref in zip(
              ("dq_nope", "dq_rope", "dc_kv", "dk_rope"),
              fp8,
              (dqn_r, dqr_r, dckv_r, dkr_r),
              strict=True,
          ):
            g = np.asarray(got, dtype=np.float32)
            r = np.asarray(ref, dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(g)), f"non-finite {name}")
            rel_l2 = float(
                np.linalg.norm(g - r) / max(float(np.linalg.norm(r)), 1e-6)
            )
            self.assertLess(
                rel_l2,
                8.0e-2,
                f"bwd_mxu_fp8 aligned={aligned_flag} {name} rel_l2={rel_l2:.4e}",
            )
            cos = float(
                np.dot(g.ravel(), r.ravel())
                / max(float(np.linalg.norm(g) * np.linalg.norm(r)), 1e-12)
            )
            self.assertGreater(
                cos,
                0.995,
                f"bwd_mxu_fp8 aligned={aligned_flag} {name} cos={cos:.6f}",
            )


if __name__ == "__main__":
  unittest.main()
