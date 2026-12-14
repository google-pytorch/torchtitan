"""CPU interpret unit tests for Absorbed SparseMLA UnionMeta + Forward Pallas kernel."""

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


def _make_causal_topk(
    rng: np.random.Generator, b: int, t: int, s: int, k_top: int
) -> np.ndarray:
  """Generates sorted ascending per-query causal top-k indices with -1 tail."""
  out = np.full((b, t, k_top), -1, dtype=np.int32)
  for bi in range(b):
    for qi in range(t):
      avail = min(qi + 1, s)
      take = min(k_top, avail)
      chosen = np.sort(rng.choice(avail, size=take, replace=False)).astype(
          np.int32
      )
      out[bi, qi, :take] = chosen
  return out


def _ref_fwd_batched(
    q_nope: jax.Array,
    q_rope: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    topk_indices: jax.Array,
    scale: float,
) -> tuple[jax.Array, jax.Array]:
  o, (lse, _) = ref_k.sparse_mla_training_reference(
      q_nope.astype(jnp.float32),
      c_kv.astype(jnp.float32),
      topk_indices,
      q_rope=q_rope.astype(jnp.float32),
      k_rope=k_rope.astype(jnp.float32),
      sm_scale=scale,
  )
  return o, lse


class SparseMlaFwdPallasTest(unittest.TestCase):

  def test_bitonic_and_radix_union_meta_parity(self):
    """Bitonic Pallas union-merge (qb*K >= 1024) matches radix union-merge."""
    rng = np.random.default_rng(11)
    t, s, k_top, qb, seg = 16, 512, 256, 4, 128
    topk = jnp.asarray(_make_causal_topk(rng, 1, t, s, k_top)[0])
    m_rad = fwd_k.build_training_meta(
        topk, s, qb=qb, seg=seg, num_chunks=1, use_bitonic=False, interpret=True
    )
    m_bit = fwd_k.build_training_meta(
        topk, s, qb=qb, seg=seg, num_chunks=1, use_bitonic=True, interpret=True
    )
    self.assertFalse(bool(m_rad.overflow[0]))
    self.assertFalse(bool(m_bit.overflow[0]))
    np.testing.assert_array_equal(
        np.asarray(m_bit.metas[0].num_seg), np.asarray(m_rad.metas[0].num_seg)
    )
    np.testing.assert_array_equal(
        np.asarray(m_bit.metas[0].ukey), np.asarray(m_rad.metas[0].ukey)
    )
    np.testing.assert_array_equal(
        np.asarray(m_bit.metas[0].x_mem), np.asarray(m_rad.metas[0].x_mem)
    )

  def test_fwd_parity_single_and_batched_packed_and_unpacked(self):
    """Forward output & LSE match fp32 reference for B=1 and B=2 (packed/unpacked)."""
    rng = np.random.default_rng(23)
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
        topk = jnp.asarray(_make_causal_topk(rng, b, t, s, k_top))

        o_ref, lse_ref = _ref_fwd_batched(qn, qr, ckv, kr, topk, scale)
        with mock.patch.object(
            sparse_mla_pallas,
            "_should_pack_batch",
            return_value=(b > 1 and pack_batch),
        ):
          o_got, lse_got = sparse_mla_pallas.sparse_mla_absorbed_fwd_jax(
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
        np.testing.assert_allclose(
            np.asarray(o_got, dtype=np.float32),
            np.asarray(o_ref, dtype=np.float32),
            atol=1.5e-2,
            rtol=1.5e-2,
        )
        np.testing.assert_allclose(
            np.asarray(lse_got, dtype=np.float32),
            np.asarray(lse_ref, dtype=np.float32),
            atol=2.5e-2,
            rtol=2.5e-2,
        )

  def test_fwd_unsorted_oob_and_empty_row(self):
    """Handles unsorted distinct keys, out-of-bounds (>=S / -1), and empty rows."""
    rng = np.random.default_rng(31)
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
    topk = _make_causal_topk(rng, b, t, s, k_top)
    # Shuffle each row's slots, add >=S invalid markers, and zero out row 0.
    for qi in range(t):
      rng.shuffle(topk[0, qi])
    topk[0, 5, -2:] = [s, s + 7]
    topk[0, 0, :] = -1
    topk_j = jnp.asarray(topk)

    o_ref, lse_ref = _ref_fwd_batched(qn, qr, ckv, kr, topk_j, scale)
    o_got, lse_got = sparse_mla_pallas.sparse_mla_absorbed_fwd_jax(
        qn,
        qr,
        ckv,
        kr,
        topk_j,
        scale=scale,
        qb=4,
        seg=128,
        topk_is_sorted=False,
        use_sparse_core=False,
        interpret=True,
    )
    # Row 0 has no valid keys -> output 0.
    np.testing.assert_array_equal(
        np.asarray(o_got[0, 0], dtype=np.float32),
        np.zeros((h, d_nope), dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(o_got[:, 1:], dtype=np.float32),
        np.asarray(o_ref[:, 1:], dtype=np.float32),
        atol=1.5e-2,
        rtol=1.5e-2,
    )
    np.testing.assert_allclose(
        np.asarray(lse_got[:, 1:], dtype=np.float32),
        np.asarray(lse_ref[:, 1:], dtype=np.float32),
        atol=2.5e-2,
        rtol=2.5e-2,
    )

  def test_config_selection_and_op_registration(self):
    """Long-context heuristic picks qb=4 and custom op is registered cleanly."""
    qb_long, seg_long = sparse_mla_pallas.select_sparse_mla_config(
        4096, 128, 2048, 512, 64, num_keys=32768
    )
    self.assertEqual(qb_long, 4)
    self.assertEqual(seg_long % 128, 0)
    self.assertTrue(hasattr(torch.ops.pallas, "sparse_mla_absorbed_fwd"))


if __name__ == "__main__":
  unittest.main()
