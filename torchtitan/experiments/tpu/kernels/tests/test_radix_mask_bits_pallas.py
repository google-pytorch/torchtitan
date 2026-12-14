"""CPU interpret unit tests for base-128 radix MXU ``mask_bits`` reconstruction."""

from __future__ import annotations

import unittest

import jax.numpy as jnp
import numpy as np
import torch

from torchtitan.experiments.tpu.kernels import mla_splash
from torchtitan.experiments.tpu.kernels import radix_mask_bits_pallas


def _safe_reference_mask_bits(topk_np: np.ndarray, kv_len: int) -> np.ndarray:
  """Non-wrapping scatter oracle packed via mla_splash.pack_mask_bits."""
  b, q_len, _ = topk_np.shape
  # Sacrificial column kv_len absorbs invalid (<0 or >=kv_len) entries safely.
  mask_pad = np.zeros((b, q_len, kv_len + 1), dtype=bool)
  valid = (topk_np >= 0) & (topk_np < kv_len)
  safe_idx = np.where(valid, topk_np, kv_len)
  bi = np.arange(b)[:, None, None]
  qi = np.arange(q_len)[None, :, None]
  mask_pad[bi, qi, safe_idx] = True
  mask = jnp.asarray(mask_pad[:, :, :kv_len])
  return np.asarray(mla_splash.pack_mask_bits(mask))


class RadixMaskBitsPallasTest(unittest.TestCase):

  def test_bit_exact_parity_across_seq_lengths_and_word_block_boundaries(self):
    """Bit-exact parity vs pack_mask_bits across S in {256, 512, 4096, 8192, 8448}."""
    rng = np.random.default_rng(101)
    cases = [
        # (B, Q, S, K, bq)
        (2, 16, 256, 128, 8),
        (1, 16, 512, 256, 16),
        (1, 16, 4096, 256, 16),
        (1, 8, 8192, 256, 8),
        # Crosses two 4096-key word blocks + non-multiple tail (8192 + 256).
        (1, 8, 8448, 256, 8),
    ]
    for b, q_len, s, k_len, bq in cases:
      with self.subTest(b=b, q_len=q_len, s=s, k_len=k_len):
        topk = rng.integers(0, s, size=(b, q_len, k_len), dtype=np.int32)
        # Inject -1 padding, >= s out-of-range indices, duplicates, and bit-31
        # keys (keys in [3968, 4096) and [8064, 8192) test bit 31 sign bit!).
        topk[:, :, -17:] = -1
        topk[:, 0, -5:] = s + 3
        topk[:, 1, :4] = [0, 0, s - 1, s - 1]
        if s >= 4096:
          topk[:, 2, :8] = np.arange(3968, 3976, dtype=np.int32)
          topk[:, 3, :8] = np.arange(4088, 4096, dtype=np.int32)
        if s >= 8192:
          topk[:, 4, :8] = np.arange(8064, 8072, dtype=np.int32)
          topk[:, 5, :8] = np.arange(8184, 8192, dtype=np.int32)
        if s > 8192:
          topk[:, 6, :8] = np.arange(8192, 8200, dtype=np.int32)
          topk[:, 7, :8] = np.arange(s - 8, s, dtype=np.int32)

        ref = _safe_reference_mask_bits(topk, s)
        got_pallas = np.asarray(
            radix_mask_bits_pallas.reconstruct_mask_bits_radix_pallas(
                jnp.asarray(topk), s, bq=bq, k_sub=128, interpret=True
            )
        )
        got_xla = np.asarray(
            radix_mask_bits_pallas._reconstruct_mask_bits_radix_xla(
                jnp.asarray(topk), s
            )
        )
        np.testing.assert_array_equal(got_pallas, ref)
        np.testing.assert_array_equal(got_xla, ref)

  def test_unaligned_k_fallback_and_op_registration(self):
    """Non-128-aligned K falls back cleanly to XLA radix; custom op registered."""
    self.assertTrue(hasattr(torch.ops.pallas, "reconstruct_mask_bits_radix"))
    rng = np.random.default_rng(109)
    topk = rng.integers(0, 512, size=(2, 12, 37), dtype=np.int32)
    topk[:, :, -5:] = -1
    topk[:, 0, 0] = 512  # out-of-range must be ignored
    ref = _safe_reference_mask_bits(topk, 512)
    got = np.asarray(
        radix_mask_bits_pallas.reconstruct_mask_bits_radix_pallas(
            jnp.asarray(topk), 512, interpret=True
        )
    )
    np.testing.assert_array_equal(got, ref)


if __name__ == "__main__":
  unittest.main()
