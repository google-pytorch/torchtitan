"""Unit tests for pure-TC fused Lightning Indexer ``mask_bits`` + ``lse_q`` kernel."""

from __future__ import annotations

import unittest

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from torchtitan.experiments.tpu.kernels import indexer_mask_bits_pallas as imb
from torchtitan.experiments.tpu.kernels import mla_splash


def _unpack_mask_bits(mask_bits: np.ndarray, seq_len: int) -> np.ndarray:
  """Inverse of ``mla_splash.pack_mask_bits`` for arbitrary ``seq_len``."""
  b, s, _ = mask_bits.shape
  k_idx = np.arange(seq_len, dtype=np.int32)
  word_idx = (k_idx // 4096) * 128 + (k_idx % 128)
  bit_idx = (k_idx // 128) % 32
  words = mask_bits[:, :, word_idx].astype(np.uint32)
  return ((words >> bit_idx[None, None, :].astype(np.uint32)) & np.uint32(1)) != 0


def _exact_fp32_oracle(
    q: np.ndarray,
    k: np.ndarray,
    w: np.ndarray,
    seg: np.ndarray,
    *,
    topk: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Exact fp32 Lightning Indexer top-k with lowest-index tie-breaking."""
  q_f = q.astype(np.float32)
  k_f = k.astype(np.float32)
  w_f = w.astype(np.float32)
  b, s, _, _ = q_f.shape
  logits = np.maximum(np.einsum("bthd,bsd->btsh", q_f, k_f), 0.0)
  score = np.einsum("btsh,bth->bts", logits, w_f)
  pos = np.arange(s, dtype=np.int32)
  allowed = (pos[None, :, None] >= pos[None, None, :]) & (
      seg[:, :, None] == seg[:, None, :]
  )
  score_m = np.where(allowed, score, -np.inf)

  keep = np.zeros((b, s, s), dtype=bool)
  lse = np.full((b, s), -np.inf, dtype=np.float32)
  for bi in range(b):
    for qi in range(s):
      valid_cols = np.flatnonzero(allowed[bi, qi])
      if valid_cols.size == 0:
        continue
      if valid_cols.size <= topk:
        chosen = valid_cols
      else:
        vals = score_m[bi, qi, valid_cols]
        # Stable descending sort by score with lowest-index tie-breaking.
        order = np.lexsort((valid_cols, -vals))
        chosen = valid_cols[order[:topk]]
      keep[bi, qi, chosen] = True
      sel = score[bi, qi, chosen]
      m = np.max(sel)
      lse[bi, qi] = m + np.log(np.sum(np.exp(sel - m)))
  return keep, lse


class IndexerMaskBitsPallasTest(unittest.TestCase):
  """CPU interpret tests exercising async DMA, signed weights, ties, and multi-doc."""

  def _assert_matches_oracle(
      self,
      q: jax.Array,
      k: jax.Array,
      w: jax.Array,
      seg: np.ndarray | None,
      *,
      topk: int,
      block_q: int | None = None,
      block_kv: int | None = None,
  ) -> None:
    b, s = q.shape[0], q.shape[1]
    seg_np = np.zeros((b, s), dtype=np.int32) if seg is None else seg
    seg_j = None if seg is None else jnp.asarray(seg, dtype=jnp.int32)
    mask_bits, lse = imb.indexer_mask_bits_fwd_pallas(
        q,
        k,
        w,
        seg_j,
        topk=topk,
        block_q=block_q,
        block_kv=block_kv,
        interpret=True,
    )
    want_keep, want_lse = _exact_fp32_oracle(
        np.asarray(q), np.asarray(k), np.asarray(w), seg_np, topk=topk
    )
    got_keep = _unpack_mask_bits(np.asarray(mask_bits), s)
    self.assertEqual(
        int(np.sum(got_keep != want_keep)),
        0,
        f"mask bit mismatch at S={s}, topk={topk}",
    )
    np.testing.assert_allclose(
        np.asarray(lse), want_lse, atol=2e-5, rtol=2e-5
    )
    # Also verify exact agreement with mla_splash.pack_mask_bits.
    want_bits = np.asarray(mla_splash.pack_mask_bits(jnp.asarray(want_keep)))
    np.testing.assert_array_equal(np.asarray(mask_bits), want_bits)

  def test_signed_weights_multidoc_and_short_docs_s256(self):
    """Signed w ~ N(0, 0.3) exercises negative-range radix search and multi-doc skip."""
    rng = np.random.default_rng(101)
    b, s, h, d, topk = 2, 256, 4, 128, 64
    q = jnp.asarray(rng.standard_normal((b, s, h, d)) * 0.25, dtype=jnp.float32)
    k = jnp.asarray(rng.standard_normal((b, s, d)) * 0.25, dtype=jnp.float32)
    # Mix of strongly negative (all-negative scores) and mixed-sign head weights.
    w = rng.standard_normal((b, s, h)).astype(np.float32) * 0.3
    w[0, :, :] = -np.abs(w[0, :, :]) - 0.1  # Force all scores <= 0 (negative search!).
    seg = np.zeros((b, s), dtype=np.int32)
    seg[0, 150:] = 1  # Short doc 1 (< topk in tail, > topk in doc 0).
    seg[1, 40:90] = 1  # Short doc 1 of length 50 (< topk=64).
    seg[1, 90:200] = 2
    seg[1, 200:] = 3
    self._assert_matches_oracle(q, k, jnp.asarray(w), seg, topk=topk, block_q=128, block_kv=128)

  def test_forced_ties_exact_lowest_index_s512(self):
    """Quantized identical scores verify exact lowest-index tie-breaking across tiles."""
    rng = np.random.default_rng(202)
    b, s, h, d, topk = 1, 512, 4, 128, 128
    # Discrete values force heavy score ties across 128-lane tile boundaries.
    q = jnp.asarray(rng.integers(-1, 2, size=(b, s, h, d)), dtype=jnp.float32)
    k = jnp.asarray(rng.integers(-1, 2, size=(b, s, d)), dtype=jnp.float32)
    w = jnp.asarray(rng.integers(-2, 3, size=(b, s, h)), dtype=jnp.float32)
    seg = np.zeros((b, s), dtype=np.int32)
    seg[0, 300:] = 1
    self._assert_matches_oracle(q, k, w, seg, topk=topk, block_q=256, block_kv=256)

  def test_all_valid_fast_path_and_default_segment_ids(self):
    """q_end <= topk fast path and segment_ids=None default both match oracle."""
    rng = np.random.default_rng(303)
    b, s, h, d = 1, 256, 4, 128
    q = jnp.asarray(rng.standard_normal((b, s, h, d)) * 0.2, dtype=jnp.float32)
    k = jnp.asarray(rng.standard_normal((b, s, d)) * 0.2, dtype=jnp.float32)
    w = jnp.asarray(rng.standard_normal((b, s, h)) * 0.2, dtype=jnp.float32)
    self._assert_matches_oracle(q, k, w, None, topk=2048, block_q=128, block_kv=128)

  def test_validation_and_custom_op_registration(self):
    q = jnp.zeros((1, 256, 4, 128), dtype=jnp.bfloat16)
    k = jnp.zeros((1, 256, 128), dtype=jnp.bfloat16)
    w = jnp.zeros((1, 256, 4), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "multiple of 128"):
      imb.indexer_mask_bits_fwd_pallas(
          jnp.zeros((1, 100, 4, 128), dtype=jnp.bfloat16),
          jnp.zeros((1, 100, 128), dtype=jnp.bfloat16),
          jnp.zeros((1, 100, 4), dtype=jnp.float32),
          topk=64,
          interpret=True,
      )
    with self.assertRaisesRegex(ValueError, "MAX_SUPPORTED_SEQ_LEN"):
      imb.indexer_mask_bits_fwd_pallas(
          jnp.zeros((1, 32768, 4, 128), dtype=jnp.bfloat16),
          jnp.zeros((1, 32768, 128), dtype=jnp.bfloat16),
          jnp.zeros((1, 32768, 4), dtype=jnp.float32),
          topk=2048,
          interpret=True,
      )
    with self.assertRaisesRegex(ValueError, "topk"):
      imb.indexer_mask_bits_fwd_pallas(q, k, w, topk=0, interpret=True)
    self.assertIsNotNone(imb.indexer_mask_bits_detached_op)


if __name__ == "__main__":
  unittest.main()
