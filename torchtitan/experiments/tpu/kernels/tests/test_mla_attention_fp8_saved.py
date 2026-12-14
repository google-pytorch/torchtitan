"""Interpret-mode tests for the e4m3 saved MLA output (``mla_attention.py``)."""

import functools
import math
from unittest import mock

from absl.testing import absltest
import jax
import jax.numpy as jnp

from torchtitan.experiments.tpu.kernels import mla_attention
from torchtitan.experiments.tpu.kernels import mla_splash
from torchtitan.experiments.tpu.kernels.tests import test_mla_splash

# e4m3 keeps 3 mantissa bits: round-to-nearest is off by at most 2**-4 of the
# value (normal range), about 2**-4 / sqrt(3) = 3.6% RMS over many values.
_E4M3_REL_RMS = 0.05


def _rel_err(x, ref):
  x, ref = x.astype(jnp.float32), ref.astype(jnp.float32)
  return float(jnp.linalg.norm(x - ref) / jnp.linalg.norm(ref))


class MlaAttentionFp8SavedTest(absltest.TestCase):

  def _forward(self):
    docs, heads, dr = ((100, 300, 112), (512,)), 4, 64
    q, kv, k_pe, cos, sin, seg, do = test_mla_splash._inputs(
        docs, jnp.float32, heads, dr)
    scale = 1.0 / math.sqrt(128 + dr)
    tiles = dict(block_q=128, block_kv=128, heads_per_step=2, interpret=True)
    o, lse = mla_splash.mla_splash_fwd(
        q, kv, k_pe, cos, sin, seg, scale=scale, **tiles)
    return (q, kv, k_pe, cos, sin, seg, do), o, lse, scale, tiles

  def test_round_trip_shapes_and_error(self):
    _, o, _, _, _ = self._forward()
    o_q, o_scale = mla_attention.quantize_output(o)
    self.assertEqual(o_q.dtype, jnp.int8)
    self.assertEqual(o_q.shape, o.shape)
    self.assertEqual(o_scale.shape, (*o.shape[:2], o.shape[2] // 128, 1))
    restored = mla_attention.dequantize_output(o_q, o_scale, o.dtype)
    self.assertEqual(restored.shape, o.shape)
    self.assertLess(_rel_err(restored, o), _E4M3_REL_RMS)
    # Each (token, head) row's absmax maps to e4m3's max, so it is exact.
    amax = jnp.max(jnp.abs(o.reshape(o_scale.shape[:3] + (128,))), axis=-1)
    restored_amax = jnp.max(
        jnp.abs(restored.reshape(o_scale.shape[:3] + (128,))), axis=-1)
    self.assertLess(float(jnp.max(jnp.abs(restored_amax - amax) / amax)), 1e-6)

  def test_bf16_round_trip_error(self):
    # Training dequantizes in BF16: the scale and product round to BF16
    # (2**-9 relative), far below e4m3's 2**-4.
    _, o, _, _, _ = self._forward()
    o = o.astype(jnp.bfloat16)
    o_q, o_scale = mla_attention.quantize_output(o)
    restored = mla_attention.dequantize_output(o_q, o_scale, o.dtype)
    self.assertEqual(restored.dtype, jnp.bfloat16)
    self.assertLess(_rel_err(restored, o), _E4M3_REL_RMS)

  def test_backward_from_saved_e4m3_matches_bf16_saved(self):
    inputs, o, lse, scale, tiles = self._forward()
    q, kv, k_pe, cos, sin, seg, do = inputs
    o_q, o_scale = mla_attention.quantize_output(o)
    restored = mla_attention.dequantize_output(o_q, o_scale, o.dtype)
    grads = mla_splash.mla_splash_bwd(
        q, kv, k_pe, cos, sin, seg, restored, lse, do, scale=scale,
        split=False, **tiles)
    grads_ref = mla_splash.mla_splash_bwd(
        q, kv, k_pe, cos, sin, seg, o, lse, do, scale=scale, split=False,
        **tiles)
    # o enters the backward only through delta = rowsum(do * o), so the
    # gradient error is bounded by o's e4m3 error.
    for name, g, g_ref in zip(("dq", "dkv", "dk_pe"), grads, grads_ref):
      self.assertLess(_rel_err(g, g_ref), _E4M3_REL_RMS, msg=name)

  def test_fused_output_quant_matches_unfused(self):
    # fused_output_quant: the kernel epilogue writes the same e4m3 o and scales
    # as quantize_output on the BF16 o. Interpret mode on CPU, the compiled
    # kernel on TPU.
    docs, heads, dr = ((100, 300, 112), (512,)), 4, 64
    q, kv, k_pe, cos, sin, seg, _ = test_mla_splash._inputs(
        docs, jnp.bfloat16, heads, dr)
    b, s = seg.shape
    mask = jax.random.bernoulli(jax.random.PRNGKey(7), 0.5, (b, s, s))
    mask = mask | jnp.eye(s, dtype=bool)[None]
    mask_bits = mla_splash.pack_mask_bits(mask)
    splash_fwd = mla_splash.mla_splash_fwd
    if jax.default_backend() == "cpu":
      splash_fwd = functools.partial(splash_fwd, interpret=True)
    for mb in (None, mask_bits):
      args = (
          q, kv, k_pe, cos, sin, seg, mb, 1.0 / math.sqrt(128 + dr), 128, 128, 2
      )
      with mock.patch.object(
          mla_splash, "mla_splash_fwd", wraps=splash_fwd) as spy:
        fused = mla_attention._jax_mla_fwd_fp8_output(*args, True)
        # Both paths give the same bits, so check the fused kernel ran.
        self.assertTrue(spy.call_args.kwargs.get("quantize_output"))
        unfused = mla_attention._jax_mla_fwd_fp8_output(*args, False)
      for name, x, ref in zip(("o_q", "o_scale", "lse"), fused, unfused):
        self.assertEqual(x.shape, ref.shape, msg=name)
        self.assertEqual(x.dtype, ref.dtype, msg=name)
        self.assertTrue(bool(jnp.array_equal(x, ref)), msg=name)


if __name__ == "__main__":
  absltest.main()
