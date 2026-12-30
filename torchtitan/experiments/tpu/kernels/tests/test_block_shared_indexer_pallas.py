"""CPU interpret unit tests for Block-Shared Lightning Indexer forward kernel."""

from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp
import numpy as np
import torch

from torchtitan.experiments.tpu.kernels import indexer_pallas


def _block_shared_ref(
    q: np.ndarray,
    k: np.ndarray,
    w: np.ndarray,
    q_seg: np.ndarray,
    topk: int,
    block_size: int,
    *,
    k_seg: np.ndarray | None = None,
    q_pos: np.ndarray | None = None,
    k_pos: np.ndarray | None = None,
    causal: bool = True,
) -> np.ndarray:
  """Pure NumPy fp32 oracle matching indexer_block_shared_topk_fwd_pallas."""
  b, t, h_idx, d_idx = q.shape
  s = k.shape[1]
  nb = t // block_size
  ks = q_seg if k_seg is None else k_seg
  qp = (
      np.broadcast_to(np.arange(t, dtype=np.int32)[None, :], (b, t))
      if q_pos is None
      else q_pos.astype(np.int32)
  )
  kp = (
      np.broadcast_to(np.arange(s, dtype=np.int32)[None, :], (b, s))
      if k_pos is None
      else k_pos.astype(np.int32)
  )
  # Match bf16 pooled query rounding done in indexer_block_shared_topk_fwd_pallas.
  q_pool = np.asarray(
      jnp.mean(
          jnp.asarray(q).reshape(b, nb, block_size, h_idx, d_idx).astype(jnp.float32),
          axis=2,
      ).astype(jnp.asarray(q).dtype).astype(jnp.float32)
  )
  w_pool = w.reshape(b, nb, block_size, h_idx).astype(np.float32).mean(axis=2)
  qp_max = qp.reshape(b, nb, block_size).max(axis=2)
  qs_blk = q_seg.reshape(b, nb, block_size)
  qs_lo = qs_blk.min(axis=2)
  qs_hi = qs_blk.max(axis=2)
  k_f = k.astype(np.float32)

  out = np.full((b, nb, topk), -1, dtype=np.int32)
  f32_max = np.finfo(np.float32).max
  for bi in range(b):
    for blk in range(nb):
      logits = np.einsum("hd,sd->hs", q_pool[bi, blk], k_f[bi])
      sc = np.sum(np.maximum(logits, 0.0) * w_pool[bi, blk, :, None], axis=0)
      valid = (ks[bi] >= qs_lo[bi, blk]) & (ks[bi] <= qs_hi[bi, blk])
      if causal:
        valid = valid & (kp[bi] <= qp_max[bi, blk])
      sc = np.where(sc == 0.0, 0.0, sc)
      if qs_hi[bi, blk] > qs_lo[bi, blk]:
        boost = valid & (ks[bi] > qs_lo[bi, blk])
        sc = np.where(boost, f32_max, sc)
      valid_idx = np.nonzero(valid)[0]
      if valid_idx.size == 0:
        continue
      order = sorted(valid_idx.tolist(), key=lambda j: (-float(sc[j]), j))
      chosen = sorted(order[:topk])
      out[bi, blk, : len(chosen)] = chosen
  return out


class BlockSharedIndexerPallasTest(unittest.TestCase):

  def test_multidoc_boundary_parity_and_self_key_preservation(self):
    """Bit-exact parity vs fp32 ref + boundary newer-doc self-key preservation."""
    rng = np.random.default_rng(7)
    b, t, s, h_idx, d_idx, topk = 2, 128, 128, 4, 128, 32
    q = jnp.asarray(rng.standard_normal((b, t, h_idx, d_idx)), dtype=jnp.float32)
    k = jnp.asarray(rng.standard_normal((b, s, d_idx)), dtype=jnp.float32)
    w = jnp.asarray(rng.uniform(0.1, 1.0, size=(b, t, h_idx)), dtype=jnp.float32)
    # Place doc transitions mid-block for both qb=4 and qb=8.
    seg = np.zeros((b, s), dtype=np.int32)
    seg[0, 17:61] = 1
    seg[0, 61:98] = 2
    seg[0, 98:] = 3
    seg[1, 3:39] = 1
    seg[1, 39:115] = 2
    seg[1, 115:] = 3

    for block_size in (4, 8):
      with self.subTest(block_size=block_size):
        got = np.asarray(
            indexer_pallas.indexer_block_shared_topk_fwd_pallas(
                q,
                k,
                w,
                jnp.asarray(seg),
                topk=topk,
                block_size=block_size,
                block_q=16,
                block_kv=128,
                use_sc_topk=False,
                interpret=True,
            )
        )
        ref = _block_shared_ref(
            np.asarray(q), np.asarray(k), np.asarray(w), seg, topk, block_size
        )
        np.testing.assert_array_equal(got, ref)

        # Verify every newer-doc token in a boundary block retains its self-key
        # and every token has at least one causal same-doc key in its block.
        for bi in range(b):
          for qi in range(t):
            blk = qi // block_size
            keys = got[bi, blk]
            keys_valid = keys[keys >= 0]
            same_doc_causal = keys_valid[
                (seg[bi, keys_valid] == seg[bi, qi]) & (keys_valid <= qi)
            ]
            self.assertGreater(
                same_doc_causal.size,
                0,
                f"Token (b={bi}, q={qi}) lost all causal same-doc keys.",
            )
            qs_blk = seg[bi, blk * block_size : (blk + 1) * block_size]
            if qs_blk.max() > qs_blk.min() and seg[bi, qi] > qs_blk.min():
              self.assertIn(
                  qi,
                  keys_valid,
                  f"Boundary newer-doc token (b={bi}, q={qi}) lost self-key.",
              )

  def test_cp_head_tail_and_tiny_nb_padding(self):
    """CP head-tail shards (T != S) and tiny nb < 8 padding path."""
    rng = np.random.default_rng(19)
    b, t, s, h_idx, d_idx, topk, block_size = 1, 32, 256, 4, 128, 32, 8
    # nb = 32 // 8 = 4 < 8 -> exercises min_sublanes padding + slice [:nb].
    q = jnp.asarray(rng.standard_normal((b, t, h_idx, d_idx)), dtype=jnp.float32)
    k = jnp.asarray(rng.standard_normal((b, s, d_idx)), dtype=jnp.float32)
    w = jnp.asarray(rng.uniform(0.1, 1.0, size=(b, t, h_idx)), dtype=jnp.float32)
    q_pos = np.concatenate(
        [np.arange(0, 16, dtype=np.int32), np.arange(240, 256, dtype=np.int32)]
    )[None, :]
    k_pos = np.arange(s, dtype=np.int32)[None, :]
    k_seg = np.zeros((b, s), dtype=np.int32)
    k_seg[:, 12:180] = 1
    k_seg[:, 180:] = 2
    q_seg = np.take_along_axis(k_seg, q_pos, axis=1)

    got = np.asarray(
        indexer_pallas.indexer_block_shared_topk_fwd_pallas(
            q,
            k,
            w,
            jnp.asarray(q_seg),
            topk=topk,
            block_size=block_size,
            k_segment_ids=jnp.asarray(k_seg),
            q_positions=jnp.asarray(q_pos),
            k_positions=jnp.asarray(k_pos),
            block_q=8,
            block_kv=128,
            use_sc_topk=False,
            interpret=True,
        )
    )
    self.assertEqual(got.shape, (b, t // block_size, topk))
    ref = _block_shared_ref(
        np.asarray(q),
        np.asarray(k),
        np.asarray(w),
        q_seg,
        topk,
        block_size,
        k_seg=k_seg,
        q_pos=q_pos,
        k_pos=k_pos,
    )
    np.testing.assert_array_equal(got, ref)

  def test_validation_and_op_registration(self):
    """Validates block_size / divisibility errors and PyTorch custom op name."""
    self.assertTrue(
        hasattr(torch.ops.pallas, "lightning_indexer_block_shared_topk")
    )
    q = jnp.zeros((1, 16, 4, 128), dtype=jnp.bfloat16)
    k = jnp.zeros((1, 128, 128), dtype=jnp.bfloat16)
    w = jnp.ones((1, 16, 4), dtype=jnp.float32)
    seg = jnp.zeros((1, 16), dtype=jnp.int32)
    k_seg = jnp.zeros((1, 128), dtype=jnp.int32)
    with self.assertRaises(ValueError):
      indexer_pallas.indexer_block_shared_topk_fwd_pallas(
          q, k, w, seg, topk=16, block_size=3, k_segment_ids=k_seg, interpret=True
      )
    with self.assertRaises(ValueError):
      indexer_pallas.indexer_block_shared_topk_fwd_pallas(
          q[:, :12], k, w[:, :12], seg[:, :12], topk=16, block_size=8,
          k_segment_ids=k_seg, interpret=True,
      )


if __name__ == "__main__":
  unittest.main()
