"""CPU tests for SplashAttention's env knobs, per-row batching and guards.

The kernels are mocked: these tests check what SplashAttention hands them.
"""

import os
from unittest import mock

from absl.testing import absltest
import torch
from torchtitan.experiments.tpu.components.unflatten_shim import (
    set_unflatten_seq_len,
)
from torchtitan.experiments.tpu.kernels import splash_attention
from torchtitan.experiments.tpu.kernels.splash_attention import (
    SplashAttention,
)


def _clean_env():
  """os.environ without any TT_SPLASH_* / TT_TOKAMAX_* knob."""
  return {
      k: v
      for k, v in os.environ.items()
      if not k.startswith(("TT_SPLASH_", "TT_TOKAMAX_"))
  }


class _FakeSplash:
  """Records the splash_sdpa call and returns a shape-preserving output."""

  def __init__(self):
    self.calls = []

  def __call__(self, q, k, v, **kwargs):
    self.calls.append(dict(q=q, k=k, v=v, **kwargs))
    return q * 2 + v


class EnvHelpersTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    patcher = mock.patch.dict(os.environ, _clean_env(), clear=True)
    patcher.start()
    self.addCleanup(patcher.stop)

  def test_env_int(self):
    self.assertEqual(splash_attention._env_int("TT_SPLASH_X", 7), 7)
    os.environ["TT_SPLASH_X"] = " "
    self.assertEqual(splash_attention._env_int("TT_SPLASH_X", 7), 7)
    os.environ["TT_SPLASH_X"] = "-3"
    self.assertEqual(splash_attention._env_int("TT_SPLASH_X", 7), -3)
    os.environ["TT_SPLASH_X"] = "12abc"
    with self.assertRaisesRegex(ValueError, "TT_SPLASH_X"):
      splash_attention._env_int("TT_SPLASH_X", 7)

  def test_fit_block(self):
    fit = splash_attention._fit_block
    self.assertEqual(fit(512, 2048), 512)
    self.assertEqual(fit(4096, 2048), 2048)
    self.assertEqual(fit(768, 2048), 512)
    self.assertEqual(fit(1024, 768), 768)
    self.assertEqual(fit(640, 768), 256)
    self.assertEqual(fit(384, 1536), 384)
    self.assertEqual(fit(0, 512), 1)

  def test_env_block(self):
    env_block = splash_attention._env_block
    self.assertEqual(env_block("TT_SPLASH_B", 512, 2048), 512)
    # The default is validated too: 768 does not divide 2048.
    self.assertEqual(env_block("TT_SPLASH_B", 768, 2048), 512)
    self.assertEqual(env_block("TT_SPLASH_B", 4096, 2048), 2048)
    os.environ["TT_SPLASH_B"] = "1024"
    self.assertEqual(env_block("TT_SPLASH_B", 512, 2048), 1024)
    # Non-dividing or non-positive values fall back to the default.
    os.environ["TT_SPLASH_B"] = "768"
    self.assertEqual(env_block("TT_SPLASH_B", 512, 2048), 512)
    os.environ["TT_SPLASH_B"] = "-512"
    self.assertEqual(env_block("TT_SPLASH_B", 512, 2048), 512)
    os.environ["TT_SPLASH_B"] = "big"
    with self.assertRaisesRegex(ValueError, "TT_SPLASH_B"):
      env_block("TT_SPLASH_B", 512, 2048)


class SplashAttentionKnobsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    patcher = mock.patch.dict(os.environ, _clean_env(), clear=True)
    patcher.start()
    self.addCleanup(patcher.stop)
    self.fake = _FakeSplash()
    sdpa_patcher = mock.patch.object(
        splash_attention, "splash_sdpa", self.fake
    )
    sdpa_patcher.start()
    self.addCleanup(sdpa_patcher.stop)

  def _qkv(self, *shape):
    gen = torch.Generator().manual_seed(0)
    return tuple(torch.randn(*shape, generator=gen) for _ in range(3))

  def test_per_row_batching_round_trip(self):
    """A 1x2048 stream under row length 512 runs as 4x512 and comes back."""
    q, k, v = self._qkv(1, 2048, 2, 8)
    segment_ids = torch.arange(2048, dtype=torch.int32)[None] // 100
    attn = SplashAttention(original_module=None)
    with set_unflatten_seq_len(512):
      out = attn(q, k, v, segment_ids=segment_ids)
    (call,) = self.fake.calls
    # (B, H, S, D) as handed to the kernel.
    self.assertEqual(tuple(call["q"].shape), (4, 2, 512, 8))
    self.assertEqual(tuple(call["segment_ids"].shape), (4, 512))
    torch.testing.assert_close(
        call["segment_ids"], segment_ids.reshape(4, 512), rtol=0, atol=0
    )
    self.assertEqual(tuple(out.shape), (1, 2048, 2, 8))
    torch.testing.assert_close(out, q * 2 + v, rtol=0, atol=0)

  def test_per_row_batching_folded_stream(self):
    """A folded (T, H, D) stream is batched per row; output stays (T, H, D)."""
    q, k, v = self._qkv(2048, 2, 8)
    attn = SplashAttention(original_module=None)
    with set_unflatten_seq_len(512):
      out = attn(q, k, v)
    self.assertEqual(tuple(self.fake.calls[0]["q"].shape), (4, 2, 512, 8))
    torch.testing.assert_close(out, q * 2 + v, rtol=0, atol=0)

  def test_per_row_batching_skipped_when_no_block_divides_row(self):
    """Rows of 192 tokens fit no block >= 128, so the stream stays whole."""
    q, k, v = self._qkv(1, 1536, 2, 8)
    attn = SplashAttention(original_module=None, auto_block_size=True)
    with set_unflatten_seq_len(192):
      out = attn(q, k, v)
    (call,) = self.fake.calls
    self.assertEqual(tuple(call["q"].shape), (1, 2, 1536, 8))
    self.assertEqual(call["block_q"], 512)
    torch.testing.assert_close(out, q * 2 + v, rtol=0, atol=0)

  def test_compute_block_cap_divides_block(self):
    """A compute cap that does not divide the block is rounded down."""
    os.environ["TT_SPLASH_MAX_BLOCK"] = "2048"
    os.environ["TT_SPLASH_MAX_COMPUTE_BLOCK"] = "768"
    q, k, v = self._qkv(1, 4096, 2, 8)
    SplashAttention(original_module=None, auto_block_size=True)(q, k, v)
    (call,) = self.fake.calls
    self.assertEqual(call["block_kv"], 2048)
    self.assertEqual(call["block_kv_compute"], 512)
    self.assertEqual(call["block_kv_dkv_compute"], 512)

  def test_long_context_guard_only_when_fused_not_explicit(self):
    """The guard picks the unfused backward unless the caller chose."""
    os.environ["TT_SPLASH_FUSED_BWD_MAX_GIB"] = "0"
    q, k, v = self._qkv(1, 1024, 2, 8)

    SplashAttention(original_module=None, auto_block_size=True)(q, k, v)
    call = self.fake.calls[-1]
    self.assertFalse(call["use_fused_bwd_kernel"])
    self.assertEqual(call["block_q_dq"], 512)
    self.assertEqual(call["block_kv_dq"], 512)

    SplashAttention(
        original_module=None, auto_block_size=True, use_fused_bwd_kernel=True
    )(q, k, v)
    self.assertTrue(self.fake.calls[-1]["use_fused_bwd_kernel"])

    os.environ["TT_SPLASH_LONG_CTX_OPT"] = "0"
    SplashAttention(original_module=None, auto_block_size=True)(q, k, v)
    self.assertNotIn("use_fused_bwd_kernel", self.fake.calls[-1])

  def test_long_context_guard_below_threshold(self):
    q, k, v = self._qkv(1, 1024, 2, 8)
    SplashAttention(original_module=None, auto_block_size=True)(q, k, v)
    self.assertNotIn("use_fused_bwd_kernel", self.fake.calls[-1])


class TokamaxBranchTest(absltest.TestCase):
  """TT_SPLASH_USE_TOKAMAX=1 seeds TokamaxConfig from the splash kwargs."""

  def setUp(self):
    super().setUp()
    try:
      # pylint: disable-next=g-import-not-at-top
      from torchtitan.experiments.tpu.kernels import tokamax_splash_attention
    except ImportError as e:
      self.skipTest(f"tokamax unavailable: {e}")
    self.tk = tokamax_splash_attention
    env = _clean_env()
    env["TT_SPLASH_USE_TOKAMAX"] = "1"
    patcher = mock.patch.dict(os.environ, env, clear=True)
    patcher.start()
    self.addCleanup(patcher.stop)
    self.fake = _FakeSplash()
    sdpa_patcher = mock.patch.object(self.tk, "splash_sdpa", self.fake)
    sdpa_patcher.start()
    self.addCleanup(sdpa_patcher.stop)
    cfg = self.tk.TokamaxConfig
    for name in self.tk._KERNEL_CONFIG_FIELDS:
      self.addCleanup(setattr, cfg, name, getattr(cfg, name))

  def _run(self, seq_len=2048, **sa_kwargs):
    q = torch.ones(1, seq_len, 2, 8)
    SplashAttention(original_module=None, **sa_kwargs)(q, q, q)
    return self.tk.TokamaxConfig

  def test_recipe_values_are_honored(self):
    cfg = self._run(use_fused_bwd_kernel=False, block_q_dq=384, block_kv_dq=512)
    self.assertFalse(cfg.use_fused_bwd_kernel)
    self.assertEqual(cfg.block_q_dq, 256)  # 384 does not divide 2048.
    self.assertEqual(cfg.block_kv_dq, 512)
    self.assertEqual(cfg.num_stacked_q_heads, 4)

  def test_defaults_and_env_overrides(self):
    cfg = self._run()
    self.assertTrue(cfg.use_fused_bwd_kernel)
    self.assertFalse(cfg.use_vmap_bwd)
    self.assertEqual(cfg.num_stacked_q_heads, 4)

    cfg = self._run(num_stacked_q_heads=16, use_vmap_bwd=True)
    self.assertEqual(cfg.num_stacked_q_heads, 16)
    self.assertTrue(cfg.use_vmap_bwd)

    os.environ["TT_TOKAMAX_STACKED_Q"] = "8"
    os.environ["TT_SPLASH_VMAP_BWD"] = "0"
    cfg = self._run(num_stacked_q_heads=16, use_vmap_bwd=True)
    self.assertEqual(cfg.num_stacked_q_heads, 8)
    self.assertFalse(cfg.use_vmap_bwd)

  def test_compute_block_cap_divides_block(self):
    os.environ["TT_SPLASH_MAX_BLOCK"] = "2048"
    os.environ["TT_SPLASH_MAX_COMPUTE_BLOCK"] = "768"
    cfg = self._run(seq_len=4096)
    self.assertEqual(cfg.block_kv, 2048)
    self.assertEqual(cfg.block_kv_compute, 512)
    self.assertEqual(cfg.block_kv_dkv_compute, 512)

  def test_per_row_batching_round_trip(self):
    q = torch.randn(1, 2048, 2, 8, generator=torch.Generator().manual_seed(0))
    with set_unflatten_seq_len(512):
      out = SplashAttention(original_module=None)(q, q, q)
    self.assertEqual(tuple(self.fake.calls[0]["q"].shape), (4, 512, 2, 8))
    torch.testing.assert_close(out, q * 3, rtol=0, atol=0)


if __name__ == "__main__":
  absltest.main()
