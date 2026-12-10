"""CPU tests for SplashAttention's knobs and per-row batching.

The kernels are mocked: these tests check what SplashAttention hands them.
"""

import dataclasses
from unittest import mock

from absl.testing import absltest
import torch
from torchtitan.experiments.tpu import tpu_job_config
from torchtitan.experiments.tpu import workarounds
from torchtitan.experiments.tpu.components.unflatten_shim import (
    set_unflatten_seq_len,
)
from torchtitan.experiments.tpu.kernels import splash_attention
from torchtitan.experiments.tpu.kernels.splash_attention import (
    SplashAttention,
    SplashKnobs,
)


class _FakeSplash:
  """Records the splash_sdpa call and returns a shape-preserving output."""

  def __init__(self):
    self.calls = []

  def __call__(self, q, k, v, **kwargs):
    self.calls.append(dict(q=q, k=k, v=v, **kwargs))
    # GQA / CP calls pass fewer KV heads or a longer KV: keep q's shape.
    return q * 2 + v if v.shape == q.shape else q * 2


class HelpersTest(absltest.TestCase):

  def test_fit_block(self):
    fit = splash_attention._fit_block
    self.assertEqual(fit(512, 2048), 512)
    self.assertEqual(fit(4096, 2048), 2048)
    self.assertEqual(fit(768, 2048), 512)
    self.assertEqual(fit(1024, 768), 768)
    self.assertEqual(fit(640, 768), 256)
    self.assertEqual(fit(384, 1536), 384)
    self.assertEqual(fit(0, 512), 1)

  def test_override_block(self):
    override = splash_attention._override_block
    self.assertEqual(override(None, 512, 2048), 512)
    # The default is validated too: 768 does not divide 2048.
    self.assertEqual(override(None, 768, 2048), 512)
    self.assertEqual(override(None, 4096, 2048), 2048)
    self.assertEqual(override(1024, 512, 2048), 1024)
    # Non-dividing or non-positive values fall back to the default.
    self.assertEqual(override(768, 512, 2048), 512)
    self.assertEqual(override(-512, 512, 2048), 512)
    self.assertEqual(override(0, 512, 2048), 512)


class KnobsFromConfigTest(absltest.TestCase):

  def test_defaults_match_splash_knobs(self):
    knobs = workarounds.splash_knobs_from_config(
        tpu_job_config.SplashAttentionKernelConfig()
    )
    self.assertEqual(knobs, SplashKnobs())
    self.assertEqual(workarounds.splash_knobs_from_config(None), SplashKnobs())

  def test_every_knob_reads_a_config_field(self):
    """Each SplashKnobs field comes from a non-default config value."""
    cfg = tpu_job_config.SplashAttentionKernelConfig(
        sa_use_tokamax=True,
        sa_max_block=2048,
        sa_max_compute_block=256,
        sa_block_q_override=1,
        sa_block_kv_override=2,
        sa_block_q_dkv_override=3,
        sa_block_kv_dkv_override=4,
        sa_block_kv_dkv_compute_override=5,
        sa_max_doc_len=6,
        sa_tokamax_num_stacked_q_heads=8,
        use_batch_loop_fwd=True,
        use_transposed_bwd=True,
        sa_tokamax_dq_reduction_steps=9,
        sa_tokamax_use_experimental_scheduler=True,
        sa_tokamax_fwd_use_experimental_scheduler=True,
        sa_tokamax_dkv_reuse_scaled_q=True,
    )
    knobs = workarounds.splash_knobs_from_config(cfg)
    defaults = SplashKnobs()
    for field in dataclasses.fields(SplashKnobs):
      self.assertNotEqual(
          getattr(knobs, field.name), getattr(defaults, field.name), field.name
      )
    self.assertEqual(knobs.max_block, 2048)
    self.assertEqual(knobs.block_kv_dkv_compute_override, 5)
    self.assertEqual(knobs.tokamax_dq_reduction_steps, 9)

  def test_patch_passes_knobs_to_splash_attention(self):
    """use_splash_attention_patch hands the config's knobs to the module."""

    class ScaledDotProductInnerAttention(torch.nn.Module):

      def forward(self, q, k, v, **kwargs):
        return q

    model = torch.nn.Module()
    model.attn = ScaledDotProductInnerAttention()
    cfg = tpu_job_config.SplashAttentionKernelConfig(
        use_splash_attention_kernel=True,
        sa_use_tokamax=True,
        sa_max_doc_len=4096,
    )
    workarounds.use_splash_attention_patch(model, cfg)
    (splash,) = [m for m in model.modules() if isinstance(m, SplashAttention)]
    self.assertTrue(splash.knobs.use_tokamax)
    self.assertEqual(splash.knobs.max_doc_len, 4096)


class SplashAttentionKnobsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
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

  def test_per_row_batching_with_fixed_blocks(self):
    """Without auto block sizes, a row is batched only if every block fits."""
    q, k, v = self._qkv(1, 1536, 2, 8)
    with set_unflatten_seq_len(192):  # No block >= 128 divides 192.
      SplashAttention(original_module=None)(q, k, v)
    self.assertEqual(tuple(self.fake.calls[-1]["q"].shape), (1, 2, 1536, 8))
    q, k, v = self._qkv(1, 2048, 2, 8)
    with set_unflatten_seq_len(512):  # A recipe block_q of 1024 > row.
      SplashAttention(original_module=None, block_q=1024)(q, k, v)
    self.assertEqual(tuple(self.fake.calls[-1]["q"].shape), (1, 2, 2048, 8))
    with set_unflatten_seq_len(512):
      SplashAttention(original_module=None, block_q=256)(q, k, v)
    self.assertEqual(tuple(self.fake.calls[-1]["q"].shape), (4, 2, 512, 8))

  def test_max_doc_len_window_uses_kv_length(self):
    """Under KV all-gather CP the window follows the gathered key length."""
    knobs = SplashKnobs(max_doc_len=1536)
    q = self._qkv(1, 1024, 2, 8)[0]
    _, k, v = self._qkv(1, 2048, 2, 8)
    SplashAttention(original_module=None, auto_block_size=True, knobs=knobs)(
        q, k, v
    )
    self.assertEqual(self.fake.calls[-1]["local_window_size"], 1536)

  def test_compute_block_cap_divides_block(self):
    """A compute cap that does not divide the block is rounded down."""
    knobs = SplashKnobs(max_block=2048, max_compute_block=768)
    q, k, v = self._qkv(1, 4096, 2, 8)
    SplashAttention(original_module=None, auto_block_size=True, knobs=knobs)(
        q, k, v
    )
    (call,) = self.fake.calls
    self.assertEqual(call["block_kv"], 2048)
    self.assertEqual(call["block_kv_compute"], 512)
    self.assertEqual(call["block_kv_dkv_compute"], 512)

  def test_block_overrides_and_max_doc_len(self):
    """JAX path: block_q / block_kv_dkv overrides and the doc-length window."""
    knobs = SplashKnobs(
        block_q_override=256, block_kv_dkv_override=1024, max_doc_len=512
    )
    q, k, v = self._qkv(1, 2048, 2, 8)
    SplashAttention(original_module=None, auto_block_size=True, knobs=knobs)(
        q, k, v
    )
    call = self.fake.calls[-1]
    self.assertEqual(call["block_q"], 256)
    self.assertEqual(call["block_kv"], 512)
    self.assertEqual(call["block_kv_dkv"], 1024)
    self.assertEqual(call["block_kv_dkv_compute"], 1024)
    self.assertEqual(call["local_window_size"], 512)

    # A non-dividing override is ignored.
    knobs = SplashKnobs(block_q_override=384)
    SplashAttention(original_module=None, auto_block_size=True, knobs=knobs)(
        q, k, v
    )
    self.assertEqual(self.fake.calls[-1]["block_q"], 512)
    self.assertIsNone(self.fake.calls[-1]["local_window_size"])

  def test_no_backward_kernel_default_is_injected(self):
    """Without a recipe value, the fused/unfused choice is left to splash."""
    q, k, v = self._qkv(1, 65536, 2, 8)
    SplashAttention(original_module=None, auto_block_size=True)(q, k, v)
    self.assertNotIn("use_fused_bwd_kernel", self.fake.calls[-1])



class TokamaxBranchTest(absltest.TestCase):
  """knobs.use_tokamax seeds TokamaxConfig from the splash kwargs and knobs."""

  def setUp(self):
    super().setUp()
    try:
      # pylint: disable-next=g-import-not-at-top
      from torchtitan.experiments.tpu.kernels import tokamax_splash_attention
    except ImportError as e:
      self.skipTest(f"tokamax unavailable: {e}")
    self.tk = tokamax_splash_attention
    self.fake = _FakeSplash()
    sdpa_patcher = mock.patch.object(self.tk, "splash_sdpa", self.fake)
    sdpa_patcher.start()
    self.addCleanup(sdpa_patcher.stop)
    cfg = self.tk.TokamaxConfig
    for name in self.tk._KERNEL_CONFIG_FIELDS:
      self.addCleanup(setattr, cfg, name, getattr(cfg, name))

  def _run(self, seq_len=2048, knobs=None, q_heads=8, kv_heads=2, **sa_kwargs):
    knobs = dataclasses.replace(knobs or SplashKnobs(), use_tokamax=True)
    q = torch.ones(1, seq_len, q_heads, 8)
    kv = torch.ones(1, seq_len, kv_heads, 8)
    SplashAttention(original_module=None, knobs=knobs, **sa_kwargs)(q, kv, kv)
    return self.tk.TokamaxConfig

  def test_recipe_values_are_honored(self):
    cfg = self._run(num_stacked_q_heads=8, k_layout="SEQ_MINOR")
    self.assertEqual(cfg.num_stacked_q_heads, 8)
    self.assertEqual(cfg.k_layout, "SEQ_MINOR")

  def test_unfused_backward_request_uses_fused(self):
    """Tokamax only has the fused backward: an unfused request must not crash.

    The trainer recipes pass sa_use_fused_bwd_kernel (False in the 35B
    benchmark command); tokamax's SplashConfig rejects False.
    """
    before_q_dq = self.tk.TokamaxConfig.block_q_dq
    cfg = self._run(use_fused_bwd_kernel=False, block_q_dq=384, block_kv_dq=512)
    self.assertTrue(cfg.use_fused_bwd_kernel)
    self.assertEqual(cfg.block_q_dq, before_q_dq)  # dq blocks ignored.
    self.assertEqual(cfg.num_stacked_q_heads, 4)

  def test_ignored_recipe_block_sizes_warn_once(self):
    """Recipe sa_block_* sizes the Tokamax path does not use are reported."""
    # pylint: disable-next=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels import splash_attention as sa_mod

    sa_mod._warn_tokamax_ignored_blocks_once.cache_clear()
    self.addCleanup(sa_mod._warn_tokamax_ignored_blocks_once.cache_clear)
    with mock.patch.object(sa_mod.logger, "warning") as warn:
      self._run()  # No recipe block sizes: nothing to report.
      warn.assert_not_called()
      for _ in range(2):
        self._run(block_q=512, block_kv=512)
      warn.assert_called_once()
      msg = warn.call_args.args[0] % warn.call_args.args[1:]
      self.assertIn("sa_block_q=512", msg)
      self.assertIn("sa_block_kv=512", msg)
      warn.reset_mock()
      # Sizes equal to the ones the Tokamax path picks are not reported.
      cfg = self.tk.TokamaxConfig
      self._run(block_q=cfg.block_q, block_kv=cfg.block_kv)
      warn.assert_not_called()

  def test_num_stacked_q_heads_default_divides_the_head_ratio(self):
    """The default of 4 stacked query heads shrinks to a divisor (MHA: 1)."""
    for q_heads, kv_heads, want in ((8, 2, 4), (16, 2, 4), (4, 2, 2),
                                    (6, 2, 1), (4, 4, 1)):
      cfg = self._run(q_heads=q_heads, kv_heads=kv_heads)
      self.assertEqual(cfg.num_stacked_q_heads, want, (q_heads, kv_heads))
    knobs = SplashKnobs(tokamax_num_stacked_q_heads=2)
    self.assertEqual(self._run(knobs=knobs).num_stacked_q_heads, 2)

  def test_dq_reduction_steps_resets_to_none(self):
    """A default run clears a dq_reduction_steps an earlier run set."""
    knobs = SplashKnobs(tokamax_dq_reduction_steps=3)
    self.assertEqual(self._run(knobs=knobs).dq_reduction_steps, 3)
    self.assertIsNone(self._run().dq_reduction_steps)

  def test_no_warnings_while_compiling(self):
    """Logging would break a torch.compile(fullgraph=True) trace."""
    # pylint: disable-next=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels import splash_attention as sa_mod

    sa_mod._warn_tokamax_fused_bwd_once.cache_clear()
    sa_mod._warn_tokamax_ignored_blocks_once.cache_clear()
    self.addCleanup(sa_mod._warn_tokamax_fused_bwd_once.cache_clear)
    self.addCleanup(sa_mod._warn_tokamax_ignored_blocks_once.cache_clear)
    with (
        mock.patch.object(sa_mod.logger, "warning") as warn,
        mock.patch.object(torch.compiler, "is_compiling", return_value=True),
    ):
      self._run(use_fused_bwd_kernel=False, block_q=512)
    warn.assert_not_called()

  def test_defaults_and_knob_overrides(self):
    cfg = self._run()
    self.assertTrue(cfg.use_fused_bwd_kernel)
    self.assertFalse(cfg.use_vmap_bwd)
    self.assertEqual(cfg.num_stacked_q_heads, 4)
    self.assertEqual(cfg.q_layout, "HEAD_DIM_MINOR")
    self.assertFalse(cfg.use_batch_loop_fwd)
    self.assertFalse(cfg.use_transposed_bwd)

    cfg = self._run(num_stacked_q_heads=16, use_vmap_bwd=True)
    self.assertEqual(cfg.num_stacked_q_heads, 16)
    self.assertTrue(cfg.use_vmap_bwd)

    knobs = SplashKnobs(
        tokamax_num_stacked_q_heads=8,
        use_batch_loop_fwd=True,
        use_transposed_bwd=True,
        tokamax_dq_reduction_steps=3,
        tokamax_use_experimental_scheduler=True,
        tokamax_fwd_use_experimental_scheduler=True,
        tokamax_dkv_reuse_scaled_q=True,
    )
    cfg = self._run(knobs=knobs, num_stacked_q_heads=16, k_layout="SEQ_MINOR")
    self.assertEqual(cfg.num_stacked_q_heads, 8)
    self.assertEqual(cfg.k_layout, "SEQ_MINOR")
    self.assertTrue(cfg.use_batch_loop_fwd)
    self.assertTrue(cfg.use_transposed_bwd)
    self.assertEqual(cfg.dq_reduction_steps, 3)
    self.assertTrue(cfg.use_experimental_scheduler)
    self.assertTrue(cfg.fwd_use_experimental_scheduler)
    self.assertTrue(cfg.dkv_reuse_scaled_q)

  def test_block_overrides(self):
    knobs = SplashKnobs(
        block_q_override=1024,
        block_kv_override=512,
        block_q_dkv_override=256,
        block_kv_dkv_override=1024,
        block_kv_dkv_compute_override=128,
    )
    cfg = self._run(knobs=knobs)
    self.assertEqual(cfg.block_q, 1024)
    self.assertEqual(cfg.block_kv, 512)
    self.assertEqual(cfg.block_q_dkv, 256)
    self.assertEqual(cfg.block_kv_dkv, 1024)
    self.assertEqual(cfg.block_kv_dkv_compute, 128)

  def test_max_doc_len_sets_window(self):
    self._run(knobs=SplashKnobs(max_doc_len=512))
    self.assertEqual(self.fake.calls[-1]["local_window_size"], 512)
    self._run()
    self.assertIsNone(self.fake.calls[-1]["local_window_size"])

  def test_compute_block_cap_divides_block(self):
    knobs = SplashKnobs(max_block=2048, max_compute_block=768)
    cfg = self._run(seq_len=4096, knobs=knobs)
    self.assertEqual(cfg.block_kv, 2048)
    self.assertEqual(cfg.block_kv_compute, 512)
    self.assertEqual(cfg.block_kv_dkv_compute, 512)

  def test_per_row_batching_round_trip(self):
    q = torch.randn(1, 2048, 2, 8, generator=torch.Generator().manual_seed(0))
    knobs = SplashKnobs(use_tokamax=True)
    with set_unflatten_seq_len(512):
      out = SplashAttention(original_module=None, knobs=knobs)(q, q, q)
    self.assertEqual(tuple(self.fake.calls[0]["q"].shape), (4, 512, 2, 8))
    torch.testing.assert_close(out, q * 3, rtol=0, atol=0)


if __name__ == "__main__":
  absltest.main()
