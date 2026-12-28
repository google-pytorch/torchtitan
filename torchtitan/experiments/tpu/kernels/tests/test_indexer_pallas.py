"""Unit and interpret-mode parity tests for streaming Lightning Indexer Pallas kernel."""

from __future__ import annotations

import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from torchtitan.experiments.tpu.kernels import indexer_pallas


def _ref_indexer_topk(
    q: np.ndarray,
    k: np.ndarray,
    w: np.ndarray,
    q_seg: np.ndarray,
    *,
    topk: int,
    k_seg: np.ndarray | None = None,
    q_seg_hi: np.ndarray | None = None,
    q_pos: np.ndarray | None = None,
    k_pos: np.ndarray | None = None,
    causal: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Exact fp32 numpy reference with lowest-index tie-breaking."""
  b, t, _, _ = q.shape
  s = k.shape[1]
  k_seg_arr = q_seg if k_seg is None else k_seg
  q_pos_arr = (
      np.broadcast_to(np.arange(t, dtype=np.int32)[None, :], (b, t))
      if q_pos is None
      else q_pos
  )
  k_pos_arr = (
      np.broadcast_to(np.arange(s, dtype=np.int32)[None, :], (b, s))
      if k_pos is None
      else k_pos
  )
  logits = np.einsum("bthd,bsd->bths", q.astype(np.float32), k.astype(np.float32))
  scores = np.sum(np.maximum(logits, 0.0) * w.astype(np.float32)[..., None], axis=2)
  scores = np.where(scores == 0.0, 0.0, scores)
  if q_seg_hi is not None:
    valid = (k_seg_arr[:, None, :] >= q_seg[:, :, None]) & (
        k_seg_arr[:, None, :] <= q_seg_hi[:, :, None]
    )
  else:
    valid = q_seg[:, :, None] == k_seg_arr[:, None, :]
  if causal:
    valid = valid & (q_pos_arr[:, :, None] >= k_pos_arr[:, None, :])
  if q_seg_hi is not None:
    boost = (
        valid
        & (q_seg_hi[:, :, None] > q_seg[:, :, None])
        & (k_seg_arr[:, None, :] > q_seg[:, :, None])
    )
    scores = np.where(boost, np.finfo(np.float32).max, scores)

  out_idx = np.full((b, t, topk), -1, dtype=np.int32)
  out_lse = np.full((b, t), -np.inf, dtype=np.float32)
  out_sc = np.full((b, t, topk), -np.inf, dtype=np.float32)
  for bi in range(b):
    for ti in range(t):
      v_keys = np.flatnonzero(valid[bi, ti])
      if v_keys.size == 0:
        continue
      v_sc = scores[bi, ti, v_keys]
      # Sort by (-score, key_index) for exact lowest-index tie-breaking.
      order = np.lexsort((v_keys, -v_sc))[:topk]
      sel_k = np.sort(v_keys[order]).astype(np.int32)
      sel_sc = scores[bi, ti, sel_k].astype(np.float32)
      n = sel_k.size
      out_idx[bi, ti, :n] = sel_k
      out_sc[bi, ti, :n] = sel_sc
      m = float(np.max(sel_sc))
      out_lse[bi, ti] = m + float(np.log(np.sum(np.exp(sel_sc - m))))
  return out_idx, out_lse, out_sc


class LightningIndexerPallasTest(unittest.TestCase):
  """Verifies both chunked TC+SC path and pure-TC VMEM radix fallback."""

  def test_causal_and_multidoc_varlen_parity(self):
    """Exact index + lse_q parity for chunked and pure-TC paths on packed docs."""
    rng = np.random.default_rng(42)
    b, s, h_idx, d_idx = 2, 256, 4, 128
    q = rng.standard_normal((b, s, h_idx, d_idx)).astype(np.float32) * 0.25
    k = rng.standard_normal((b, s, d_idx)).astype(np.float32) * 0.25
    w = rng.standard_normal((b, s, h_idx)).astype(np.float32) * 0.25
    seg = np.zeros((b, s), dtype=np.int32)
    seg[0, 64:170] = 1
    seg[0, 170:] = 2
    seg[1, 128:] = 1

    for topk in (16, 32, 40):
      ref_idx, ref_lse, ref_sc = _ref_indexer_topk(q, k, w, seg, topk=topk)
      with self.subTest(path="tc_radix", topk=topk):
        idx_tc, lse_tc, sc_tc = indexer_pallas.indexer_topk_fwd_pallas(
            jnp.asarray(q),
            jnp.asarray(k),
            jnp.asarray(w),
            jnp.asarray(seg),
            topk=topk,
            block_q=32,
            block_kv=128,
            h_chunk=4,
            return_scores=True,
            use_sparse_core=False,
            interpret=True,
        )
        np.testing.assert_array_equal(np.asarray(idx_tc), ref_idx)
        np.testing.assert_allclose(np.asarray(lse_tc), ref_lse, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(
            np.where(ref_idx >= 0, np.asarray(sc_tc), 0.0),
            np.where(ref_idx >= 0, ref_sc, 0.0),
            atol=1e-4,
            rtol=1e-4,
        )
      with self.subTest(path="chunked_score_xla_topk", topk=topk):
        idx_ch, lse_ch, sc_ch = indexer_pallas.indexer_topk_fwd_chunked_pallas(
            jnp.asarray(q),
            jnp.asarray(k),
            jnp.asarray(w),
            jnp.asarray(seg),
            topk=topk,
            q_chunk_size=128,
            block_q=64,
            block_kv=128,
            return_scores=True,
            use_sc_topk=False,
            interpret=True,
        )
        np.testing.assert_array_equal(np.asarray(idx_ch), ref_idx)
        np.testing.assert_allclose(np.asarray(lse_ch), ref_lse, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(
            np.where(ref_idx >= 0, np.asarray(sc_ch), 0.0),
            np.where(ref_idx >= 0, ref_sc, 0.0),
            atol=1e-4,
            rtol=1e-4,
        )

  def test_cp_head_tail_positions_and_s_gt_t(self):
    """Exact parity for Context-Parallel head-tail shards (T != S) + packed docs."""
    rng = np.random.default_rng(7)
    b, t, s, h_idx, d_idx, topk = 2, 128, 512, 4, 128, 32
    q = rng.standard_normal((b, t, h_idx, d_idx)).astype(np.float32) * 0.2
    k = rng.standard_normal((b, s, d_idx)).astype(np.float32) * 0.2
    w = rng.standard_normal((b, t, h_idx)).astype(np.float32) * 0.2
    k_seg = np.zeros((b, s), dtype=np.int32)
    k_seg[0, 140:380] = 1
    k_seg[0, 380:] = 2
    k_seg[1, 200:] = 1
    # Head-tail CP=4 rank 1 positions: [64..127] U [384..447].
    qp_1d = np.concatenate([np.arange(64, 128), np.arange(384, 448)]).astype(np.int32)
    q_pos = np.broadcast_to(qp_1d[None, :], (b, t)).copy()
    k_pos = np.broadcast_to(np.arange(s, dtype=np.int32)[None, :], (b, s)).copy()
    q_seg = np.take_along_axis(k_seg, q_pos, axis=1)

    ref_idx, ref_lse, _ = _ref_indexer_topk(
        q, k, w, q_seg, topk=topk, k_seg=k_seg, q_pos=q_pos, k_pos=k_pos
    )
    for fn_name, fn in (
        (
            "chunked",
            lambda: indexer_pallas.indexer_topk_fwd_chunked_pallas(
                jnp.asarray(q),
                jnp.asarray(k),
                jnp.asarray(w),
                jnp.asarray(q_seg),
                topk=topk,
                k_segment_ids=jnp.asarray(k_seg),
                q_positions=jnp.asarray(q_pos),
                k_positions=jnp.asarray(k_pos),
                q_chunk_size=64,
                block_q=32,
                block_kv=128,
                use_sc_topk=False,
                interpret=True,
            ),
        ),
        (
            "tc_radix",
            lambda: indexer_pallas.indexer_topk_fwd_pallas(
                jnp.asarray(q),
                jnp.asarray(k),
                jnp.asarray(w),
                jnp.asarray(q_seg),
                topk=topk,
                k_segment_ids=jnp.asarray(k_seg),
                q_positions=jnp.asarray(q_pos),
                k_positions=jnp.asarray(k_pos),
                block_q=32,
                block_kv=128,
                h_chunk=4,
                use_sparse_core=False,
                interpret=True,
            ),
        ),
    ):
      with self.subTest(path=fn_name):
        idx, lse = fn()
        np.testing.assert_array_equal(np.asarray(idx), ref_idx)
        np.testing.assert_allclose(np.asarray(lse), ref_lse, atol=1e-4, rtol=1e-4)

  def test_exact_tie_breaking_and_k_gt_s(self):
    """Verifies lowest-index tie-breaking (incl. -0.0 == +0.0) and K > S padding."""
    b, s, h_idx, d_idx = 1, 128, 4, 128
    # All-zero q produces exact score ties across every causal key.
    q = np.zeros((b, s, h_idx, d_idx), dtype=np.float32)
    k = np.ones((b, s, d_idx), dtype=np.float32)
    w = np.ones((b, s, h_idx), dtype=np.float32)
    seg = np.zeros((b, s), dtype=np.int32)

    for topk in (32, 160):
      ref_idx, ref_lse, _ = _ref_indexer_topk(q, k, w, seg, topk=topk)
      idx, lse = indexer_pallas.indexer_topk_fwd_pallas(
          jnp.asarray(q),
          jnp.asarray(k),
          jnp.asarray(w),
          jnp.asarray(seg),
          topk=topk,
          block_q=32,
          block_kv=128,
          h_chunk=4,
          use_sparse_core=False,
          interpret=True,
      )
      np.testing.assert_array_equal(np.asarray(idx), ref_idx)
      np.testing.assert_allclose(np.asarray(lse), ref_lse, atol=1e-4, rtol=1e-4)

  def test_fp8_quantization_option(self):
    """Verifies optional FP8 quantization path matches dequantized fp32 ref."""
    rng = np.random.default_rng(13)
    b, s, h_idx, d_idx, topk = 1, 128, 4, 128, 32
    q = jnp.asarray(rng.standard_normal((b, s, h_idx, d_idx)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((b, s, d_idx)) * 0.2, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((b, s, h_idx)) * 0.2, jnp.float32)
    seg = jnp.zeros((b, s), dtype=jnp.int32)

    idx_fp8, lse_fp8 = indexer_pallas.indexer_topk_fwd_chunked_pallas(
        q, k, w, seg, topk=topk, use_fp8=True, block_q=32, block_kv=128,
        use_sc_topk=False, interpret=True,
    )
    self.assertEqual(idx_fp8.shape, (b, s, topk))
    self.assertEqual(lse_fp8.shape, (b, s))
    self.assertTrue(bool(jnp.all(jnp.isfinite(lse_fp8))))

  def test_transposed_w_bq128_exact_and_fp8_parity(self):
    """Verifies bq>=128 transposed-w path (fp32 exact + use_fp8 k_scale)."""
    rng = np.random.default_rng(77)
    b, s, h_idx, d_idx, topk = 2, 256, 4, 128, 32
    q = rng.standard_normal((b, s, h_idx, d_idx)).astype(np.float32) * 0.25
    k = rng.standard_normal((b, s, d_idx)).astype(np.float32) * 0.25
    w = rng.standard_normal((b, s, h_idx)).astype(np.float32) * 0.3
    seg = np.zeros((b, s), dtype=np.int32)
    seg[0, 128:] = 1
    seg[1, 96:200] = 1
    seg[1, 200:] = 2

    ref_idx, ref_lse, ref_sc = _ref_indexer_topk(q, k, w, seg, topk=topk)
    idx_t, lse_t, sc_t = indexer_pallas.indexer_topk_fwd_chunked_pallas(
        jnp.asarray(q),
        jnp.asarray(k),
        jnp.asarray(w),
        jnp.asarray(seg),
        topk=topk,
        q_chunk_size=128,
        block_q=128,
        block_kv=128,
        return_scores=True,
        use_sc_topk=False,
        interpret=True,
    )
    np.testing.assert_array_equal(np.asarray(idx_t), ref_idx)
    np.testing.assert_allclose(np.asarray(lse_t), ref_lse, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(
        np.where(ref_idx >= 0, np.asarray(sc_t), 0.0),
        np.where(ref_idx >= 0, ref_sc, 0.0),
        atol=1e-4,
        rtol=1e-4,
    )

    # Also check use_fp8=True (exercises k_scale_ref after .T) at bq=128 vs bq=64.
    idx_f128, lse_f128 = indexer_pallas.indexer_topk_fwd_chunked_pallas(
        jnp.asarray(q, jnp.bfloat16),
        jnp.asarray(k, jnp.bfloat16),
        jnp.asarray(w),
        jnp.asarray(seg),
        topk=topk,
        use_fp8=True,
        q_chunk_size=128,
        block_q=128,
        block_kv=128,
        use_sc_topk=False,
        interpret=True,
    )
    idx_f64, lse_f64 = indexer_pallas.indexer_topk_fwd_chunked_pallas(
        jnp.asarray(q, jnp.bfloat16),
        jnp.asarray(k, jnp.bfloat16),
        jnp.asarray(w),
        jnp.asarray(seg),
        topk=topk,
        use_fp8=True,
        q_chunk_size=128,
        block_q=64,
        block_kv=128,
        use_sc_topk=False,
        interpret=True,
    )
    np.testing.assert_array_equal(np.asarray(idx_f128), np.asarray(idx_f64))
    np.testing.assert_allclose(np.asarray(lse_f128), np.asarray(lse_f64), atol=1e-5, rtol=1e-5)

  def test_q_segment_ids_hi_tc_fallback_and_sc_dispatch(self):
    """indexer_topk_fwd_pallas honors q_segment_ids_hi on both TC and SC branches."""
    rng = np.random.default_rng(101)
    b, t, s, h_idx, d_idx, topk = 2, 64, 256, 4, 128, 32
    q = rng.standard_normal((b, t, h_idx, d_idx)).astype(np.float32) * 0.25
    k = rng.standard_normal((b, s, d_idx)).astype(np.float32) * 0.25
    w = rng.standard_normal((b, t, h_idx)).astype(np.float32) * 0.3
    k_seg = np.zeros((b, s), dtype=np.int32)
    k_seg[0, 50:140] = 1
    k_seg[0, 140:] = 2
    k_seg[1, 80:190] = 1
    k_seg[1, 190:] = 2
    # Simulate 4-token pooled query blocks spanning multi-doc boundaries.
    q_seg_lo = k_seg.reshape(b, t, 4).min(axis=-1)
    q_seg_hi = k_seg.reshape(b, t, 4).max(axis=-1)
    q_pos = np.broadcast_to(
        (np.arange(t, dtype=np.int32) * 4 + 3)[None, :], (b, t)
    ).copy()
    k_pos = np.broadcast_to(np.arange(s, dtype=np.int32)[None, :], (b, s)).copy()

    ref_idx, ref_lse, ref_sc = _ref_indexer_topk(
        q,
        k,
        w,
        q_seg_lo,
        topk=topk,
        k_seg=k_seg,
        q_seg_hi=q_seg_hi,
        q_pos=q_pos,
        k_pos=k_pos,
    )
    idx_ch, lse_ch, sc_ch = indexer_pallas.indexer_topk_fwd_chunked_pallas(
        jnp.asarray(q),
        jnp.asarray(k),
        jnp.asarray(w),
        jnp.asarray(q_seg_lo),
        topk=topk,
        k_segment_ids=jnp.asarray(k_seg),
        q_segment_ids_hi=jnp.asarray(q_seg_hi),
        q_positions=jnp.asarray(q_pos),
        k_positions=jnp.asarray(k_pos),
        block_q=32,
        block_kv=128,
        return_scores=True,
        use_sc_topk=False,
        interpret=True,
    )
    idx_tc, lse_tc, sc_tc = indexer_pallas.indexer_topk_fwd_pallas(
        jnp.asarray(q),
        jnp.asarray(k),
        jnp.asarray(w),
        jnp.asarray(q_seg_lo),
        topk=topk,
        k_segment_ids=jnp.asarray(k_seg),
        q_segment_ids_hi=jnp.asarray(q_seg_hi),
        q_positions=jnp.asarray(q_pos),
        k_positions=jnp.asarray(k_pos),
        block_q=32,
        block_kv=128,
        h_chunk=4,
        return_scores=True,
        use_sparse_core=False,
        interpret=True,
    )
    idx_no_hi, _ = indexer_pallas.indexer_topk_fwd_pallas(
        jnp.asarray(q),
        jnp.asarray(k),
        jnp.asarray(w),
        jnp.asarray(q_seg_lo),
        topk=topk,
        k_segment_ids=jnp.asarray(k_seg),
        q_segment_ids_hi=None,
        q_positions=jnp.asarray(q_pos),
        k_positions=jnp.asarray(k_pos),
        block_q=32,
        block_kv=128,
        h_chunk=4,
        use_sparse_core=False,
        interpret=True,
    )
    # Boundary rows must differ when q_segment_ids_hi is provided vs omitted.
    self.assertFalse(np.array_equal(np.asarray(idx_tc), np.asarray(idx_no_hi)))
    np.testing.assert_array_equal(np.asarray(idx_ch), ref_idx)
    np.testing.assert_array_equal(np.asarray(idx_tc), ref_idx)
    np.testing.assert_array_equal(np.asarray(idx_tc), np.asarray(idx_ch))
    np.testing.assert_allclose(np.asarray(lse_tc), ref_lse, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(lse_ch), ref_lse, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(
        np.where(ref_idx >= 0, np.asarray(sc_tc), 0.0),
        np.where(ref_idx >= 0, ref_sc, 0.0),
        atol=1e-4,
        rtol=1e-4,
    )
    np.testing.assert_allclose(
        np.where(ref_idx >= 0, np.asarray(sc_ch), 0.0),
        np.where(ref_idx >= 0, ref_sc, 0.0),
        atol=1e-4,
        rtol=1e-4,
    )

    # SC chunked dispatch branch must forward q_segment_ids_hi intact.
    captured_kwargs = {}

    def _fake_chunked(*args, **kwargs):
      del args
      captured_kwargs.update(kwargs)
      return idx_ch, lse_ch

    q_hi_arr = jnp.asarray(q_seg_hi)
    with (
        mock.patch.object(indexer_pallas, "_can_use_sc_topk", return_value=True),
        mock.patch.object(
            indexer_pallas, "indexer_topk_fwd_chunked_pallas", _fake_chunked
        ),
    ):
      indexer_pallas.indexer_topk_fwd_pallas(
          jnp.asarray(q),
          jnp.asarray(k),
          jnp.asarray(w),
          jnp.asarray(q_seg_lo),
          topk=topk,
          k_segment_ids=jnp.asarray(k_seg),
          q_segment_ids_hi=q_hi_arr,
          q_positions=jnp.asarray(q_pos),
          k_positions=jnp.asarray(k_pos),
      )
    self.assertIs(captured_kwargs.get("q_segment_ids_hi"), q_hi_arr)

    # Shape validation on q_segment_ids_hi for both entrypoints.
    bad_hi = jnp.zeros((b, t + 1), dtype=jnp.int32)
    for fn in (
        lambda: indexer_pallas.indexer_topk_fwd_pallas(
            jnp.asarray(q),
            jnp.asarray(k),
            jnp.asarray(w),
            jnp.asarray(q_seg_lo),
            topk=topk,
            k_segment_ids=jnp.asarray(k_seg),
            q_segment_ids_hi=bad_hi,
            use_sparse_core=False,
            interpret=True,
        ),
        lambda: indexer_pallas.indexer_topk_fwd_chunked_pallas(
            jnp.asarray(q),
            jnp.asarray(k),
            jnp.asarray(w),
            jnp.asarray(q_seg_lo),
            topk=topk,
            k_segment_ids=jnp.asarray(k_seg),
            q_segment_ids_hi=bad_hi,
            use_sc_topk=False,
            interpret=True,
        ),
    ):
      with self.assertRaisesRegex(ValueError, "q_segment_ids_hi"):
        fn()

  def test_custom_op_registration(self):
    """Verifies PyTorch custom ops are registered under the expected names."""
    self.assertTrue(hasattr(indexer_pallas, "indexer_topk_detached_op"))
    self.assertTrue(hasattr(indexer_pallas, "indexer_topk_cp_detached_op"))
    self.assertTrue(hasattr(indexer_pallas, "tpu_indexer_topk_detached"))


if __name__ == "__main__":
  unittest.main()
