"""CPU tests for TPU7x tile selection and config wiring of gmm_v2/tgmm_v2 SwiGLU."""

from dataclasses import dataclass
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp

from torchtitan.experiments.tpu.components import expert_parallel
from torchtitan.experiments.tpu.components.grouped_experts import (
    GmmV2SwigluTilings,
    TpuGroupedExperts,
)
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
)
from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu
from torchtitan.models.base.module import Module

# (K, N) of each kernel, in `_resolve_tiles` order, for hidden size D and
# expert FFN size F: w13 fwd/remat contract over D, w2 fwd over F, w2 dgrad
# over D, w13 dgrad over 2F; dW13 is K=D, N=2F and dW2 is K=F, N=D. The fused
# w13 forward's tile_n is per half of [gate | up], i.e. over F.
_KERNEL_KN = (
    ("w13_fwd", lambda d, f: (d, f)),
    ("w13_remat", lambda d, f: (d, 2 * f)),
    ("w2_fwd", lambda d, f: (f, d)),
    ("w2_dgrad", lambda d, f: (d, f)),
    ("w13_dgrad", lambda d, f: (2 * f, d)),
    ("tgmm_w13", lambda d, f: (d, 2 * f)),
    ("tgmm_w2", lambda d, f: (f, d)),
)

_DSV3_TUNED_TILINGS = GmmV2SwigluTilings(
    w13_fwd=(512, 3584, 1024, 2),
    w13_remat=(512, 3584, 2048, 2),
    w2_fwd=(768, 2048, 3584, 2),
    w2_dgrad=(512, 1792, 2048, 3),
    w13_dgrad=(512, 4096, 1792, 3),
    tgmm_w13=(768, 1024, 4096),
    tgmm_w2=(768, 1024, 3584),
)


def _tiles(tile_sizes):
  if tile_sizes is None:
    return None
  return (tile_sizes.tile_m, tile_sizes.tile_k, tile_sizes.tile_n)


class ResolveTilesTest(parameterized.TestCase):

  def _resolve(self, size_m, d_model, f_dim, *, tpu7x=True, tilings=None):
    tile_spec = (
        tilings.to_tile_spec()
        if hasattr(tilings, "to_tile_spec")
        else (tilings or "")
    )
    with mock.patch.object(
        gmm_v2_swiglu, "_is_tpu7x_or_newer", return_value=tpu7x
    ):
      return [
          _tiles(t)
          for t in gmm_v2_swiglu._resolve_tiles(
              size_m, d_model, f_dim, tile_spec
          )
      ]

  def test_qwen38_shapes_keep_their_tiles(self):
    # Qwen3.8-2.4T: D=8192, F=2048.
    self.assertEqual(
        self._resolve(43008, 8192, 2048),
        [
            (768, 4096, 512),  # w13 fwd
            (768, 4096, 1024),  # w13 remat
            (768, 2048, 2048),  # w2 fwd
            (512, 2048, 2048),  # w2 dgrad
            (768, 4096, 1024),  # w13 dgrad
            (768, 1024, 2048),  # dW13
            (768, 1024, 2048),  # dW2
        ],
    )

  def test_qwen35_397b_shapes_get_tuned_tiles(self):
    # Qwen3.5-397B-A17B: D=4096, F=1024. Tokamax auto-tiling overflows VMEM
    # in the w2 dgrad here, so these must not fall back to None.
    self.assertEqual(
        self._resolve(43008, 4096, 1024),
        [
            (768, 2048, 1024),  # w13 fwd
            (768, 2048, 1024),  # w13 remat
            (768, 1024, 2048),  # w2 fwd
            (512, 2048, 1024),  # w2 dgrad
            (768, 2048, 1024),  # w13 dgrad
            (768, 1024, 2048),  # dW13
            (768, 1024, 2048),  # dW2
        ],
    )

  def test_deepseek_v3_shapes_get_tuned_tiles(self):
    # DeepSeek-V3: D=7168, F=2048. The D tiles shrink to divisors of 7168
    # (4096 -> 3584, 2048 -> 1792) instead of leaving a masked partial tile.
    self.assertEqual(
        self._resolve(43008, 7168, 2048),
        [
            (768, 3584, 512),  # w13 fwd
            (768, 3584, 1024),  # w13 remat
            (768, 2048, 1792),  # w2 fwd
            (512, 1792, 2048),  # w2 dgrad
            (768, 4096, 1024),  # w13 dgrad
            (768, 1024, 2048),  # dW13
            (768, 1024, 1792),  # dW2
        ],
    )

  @parameterized.named_parameters(
      ("qwen38", 8192, 2048),
      ("qwen35_397b", 4096, 1024),
      ("deepseek_v3", 7168, 2048),
  )
  def test_tuned_tiles_divide_their_dimensions(self, d_model, f_dim):
    """Every tuned tile is exact along K and N: no masked partial tiles."""
    tiles = self._resolve(43008, d_model, f_dim)
    for (name, kn), tile in zip(_KERNEL_KN, tiles, strict=True):
      size_k, size_n = kn(d_model, f_dim)
      _, tile_k, tile_n = tile
      self.assertEqual(size_k % tile_k, 0, msg=f"{name} K={size_k} tk={tile_k}")
      self.assertEqual(size_n % tile_n, 0, msg=f"{name} N={size_n} tn={tile_n}")

  @parameterized.named_parameters(
      ("small_m", 512, 4096, 1024, True),
      ("small_d", 43008, 2048, 1024, True),
      ("d_not_1024_aligned", 43008, 6656, 2048, True),
      ("untuned_f", 43008, 4096, 1536, True),
      ("pre_tpu7x", 43008, 4096, 1024, False),
  )
  def test_other_shapes_fall_back_to_tokamax(
      self, size_m, d_model, f_dim, tpu7x
  ):
    self.assertEqual(
        self._resolve(size_m, d_model, f_dim, tpu7x=tpu7x), [None] * 7
    )

  @parameterized.parameters(
      (7168, 4096, 3584),
      (7168, 2048, 1792),
      (7168, 1024, 1024),
      (8192, 4096, 4096),
      (4096, 2048, 2048),
      (1024, 2048, 1024),
  )
  def test_divisor_tile(self, size, cap, expected):
    self.assertEqual(gmm_v2_swiglu._divisor_tile(size, cap), expected)

  def test_tilings_override_full_dsv3_with_rhs_buffer_count(self):
    seen_rbc = []

    def _capture_tile_sizes(
        *, tile_m, tile_k, tile_n, bucket_base, rhs_buffer_count=None
    ):
      seen_rbc.append(((tile_m, tile_k, tile_n), rhs_buffer_count))
      return gmm_v2_swiglu.tokamax_gmm_v2.TileSizes(
          tile_m=tile_m,
          tile_k=tile_k,
          tile_n=tile_n,
          bucket_base=bucket_base,
      )

    with (
        mock.patch.object(
            gmm_v2_swiglu, "_TILE_SIZES_HAS_RHS_BUFFER_COUNT", True
        ),
        mock.patch.object(
            gmm_v2_swiglu, "_make_tile_sizes", side_effect=_capture_tile_sizes
        ),
    ):
      self.assertEqual(
          self._resolve(196608, 7168, 2048, tilings=_DSV3_TUNED_TILINGS),
          [
              (512, 3584, 1024),  # w13 fwd
              (512, 3584, 2048),  # w13 remat
              (768, 2048, 3584),  # w2 fwd
              (512, 1792, 2048),  # w2 dgrad
              (512, 4096, 1792),  # w13 dgrad
              (768, 1024, 4096),  # dW13
              (768, 1024, 3584),  # dW2
          ],
      )
    # The final 7 _make_tile_sizes calls correspond to the 7 overrides.
    self.assertEqual(
        seen_rbc[-7:],
        [
            ((512, 3584, 1024), 2),
            ((512, 3584, 2048), 2),
            ((768, 2048, 3584), 2),
            ((512, 1792, 2048), 3),
            ((512, 4096, 1792), 3),
            ((768, 1024, 4096), None),
            ((768, 1024, 3584), None),
        ],
    )

  def test_tilings_override_falls_back_for_2buf_without_rhs_buffer_count(self):
    with mock.patch.object(
        gmm_v2_swiglu, "_TILE_SIZES_HAS_RHS_BUFFER_COUNT", False
    ):
      self.assertEqual(
          self._resolve(196608, 7168, 2048, tilings=_DSV3_TUNED_TILINGS),
          [
              (768, 3584, 512),  # w13 fwd (3-buffer-safe default)
              (768, 3584, 1024),  # w13 remat (3-buffer-safe default)
              (768, 2048, 1792),  # w2 fwd (3-buffer-safe default)
              (512, 1792, 2048),  # w2 dgrad (3-buffer override kept)
              (512, 4096, 1792),  # w13 dgrad (3-buffer override kept)
              (768, 1024, 4096),  # dW13 (default-buffer override kept)
              (768, 1024, 3584),  # dW2 (default-buffer override kept)
          ],
      )

  def test_tilings_partial_override_preserves_unspecified_defaults(self):
    partial = GmmV2SwigluTilings(
        tgmm_w13=(768, 1024, 4096),
        tgmm_w2=(768, 1024, 3584),
    )
    self.assertEqual(
        self._resolve(43008, 7168, 2048, tilings=partial),
        [
            (768, 3584, 512),  # default w13 fwd
            (768, 3584, 1024),  # default w13 remat
            (768, 2048, 1792),  # default w2 fwd
            (512, 1792, 2048),  # default w2 dgrad
            (768, 4096, 1024),  # default w13 dgrad
            (768, 1024, 4096),  # overridden dW13
            (768, 1024, 3584),  # overridden dW2
        ],
    )

  def test_tilings_explicit_override_applies_to_small_and_non_tpu7x_shapes(self):
    small = GmmV2SwigluTilings(
        w13_fwd=(128, 256, 128),
        tgmm_w2=(128, 256, 256),
    )
    with mock.patch.object(
        gmm_v2_swiglu, "_is_tpu7x_or_newer", return_value=False
    ):
      resolved = gmm_v2_swiglu._resolve_tiles(
          384, 512, 256, small.to_tile_spec()
      )
    self.assertEqual(
        [_tiles(t) for t in resolved],
        [
            (128, 256, 128),
            None,
            None,
            None,
            None,
            None,
            (128, 256, 256),
        ],
    )
    self.assertEqual(resolved[0].bucket_base, 128)
    self.assertEqual(resolved[6].bucket_base, 128)

  def test_empty_tilings_encodes_empty_and_keeps_defaults(self):
    empty = GmmV2SwigluTilings()
    self.assertEqual(empty.to_tile_spec(), "")
    self.assertEqual(
        self._resolve(43008, 7168, 2048, tilings=empty),
        self._resolve(43008, 7168, 2048),
    )

  @parameterized.named_parameters(
      ("too_short", dict(w13_fwd=(512, 1024))),
      ("too_long", dict(w13_fwd=(512, 1024, 512, 2, 1))),
      ("list_not_tuple", dict(w2_fwd=[512, 1024, 512])),
      ("zero_dim", dict(w13_remat=(0, 1024, 512))),
      ("negative_dim", dict(w2_dgrad=(512, -128, 512))),
      ("bool_value", dict(w13_dgrad=(True, 1024, 512))),
      ("float_value", dict(tgmm_w13=(512.0, 1024, 512))),
      ("rhs_buffer_count_lt_2", dict(w13_fwd=(512, 1024, 512, 1))),
  )
  def test_invalid_gmm_v2_tilings_rejected(self, kwargs):
    with self.assertRaises(ValueError):
      GmmV2SwigluTilings(**kwargs)

  @parameterized.named_parameters(
      ("malformed", "w13_fwd"),
      ("unknown_kernel", "unknown=512,1024,512"),
      ("duplicate_kernel", "w13_fwd=512,1024,512;w13_fwd=256,1024,512"),
      ("bad_arity", "w13_fwd=512,1024"),
      ("non_int", "w13_fwd=512,abc,512"),
      ("non_positive", "w13_fwd=512,0,512"),
      ("rhs_buffer_count_lt_2", "w13_fwd=512,1024,512,1"),
  )
  def test_parse_tile_spec_rejects_invalid_specs(self, spec):
    with self.assertRaises(ValueError):
      gmm_v2_swiglu._parse_tile_spec(spec)

  def test_grouped_experts_rejects_gmm_v2_tilings_without_use_gmm_v2(self):
    with self.assertRaisesRegex(ValueError, "gmm_v2_tilings"):
      TpuGroupedExperts.Config(
          dim=256,
          hidden_dim=128,
          num_experts=4,
          use_pallas_grouped_mm=True,
          use_gmm_v2=False,
          gmm_v2_tilings=GmmV2SwigluTilings(w13_fwd=(128, 256, 128)),
      ).build()

  def test_routed_experts_default_and_validation_for_roe_bf16_fused_bwd_gather(
      self,
  ):
    default_routed = TpuRoutedExperts.Config(
        inner_experts=TpuGroupedExperts.Config(
            dim=256,
            hidden_dim=128,
            num_experts=4,
        ),
        token_dispatcher=TpuAllToAllTokenDispatcher.Config(
            num_experts=4,
            top_k=2,
        ),
        scale_before_down_proj=False,
    ).build()
    self.assertFalse(default_routed.roe_bf16_fused_bwd_gather)

    with self.assertRaisesRegex(ValueError, "scale_before_down_proj"):
      TpuRoutedExperts.Config(
          inner_experts=TpuGroupedExperts.Config(
              dim=256,
              hidden_dim=128,
              num_experts=4,
          ),
          token_dispatcher=TpuAllToAllTokenDispatcher.Config(
              num_experts=4,
              top_k=2,
          ),
          scale_before_down_proj=False,
          roe_bf16_fused_bwd_gather=True,
      ).build()

  def test_use_expert_parallel_validates_roe_bf16_fused_bwd_gather(self):
    @dataclass(kw_only=True)
    class _ToyModelCfg(Module.Config):
      routed: TpuRoutedExperts.Config

    def _make_model(*, use_gmm_v2: bool) -> _ToyModelCfg:
      return _ToyModelCfg(
          routed=TpuRoutedExperts.Config(
              inner_experts=TpuGroupedExperts.Config(
                  dim=256,
                  hidden_dim=128,
                  num_experts=4,
                  use_pallas_grouped_mm=True,
                  use_gmm_v2=use_gmm_v2,
              ),
              token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                  num_experts=4,
                  top_k=2,
              ),
          )
      )

    with self.assertRaisesRegex(ValueError, "use_gmm_v2"):
      expert_parallel.use_expert_parallel(
          _make_model(use_gmm_v2=False),
          ep_degree=2,
          scale_before_down_proj=True,
          roe_bf16_fused_bwd_gather=True,
      )

    with self.assertRaisesRegex(ValueError, "scale_before_down_proj"):
      expert_parallel.use_expert_parallel(
          _make_model(use_gmm_v2=True),
          ep_degree=2,
          scale_before_down_proj=False,
          roe_bf16_fused_bwd_gather=True,
      )

    valid_model = _make_model(use_gmm_v2=True)
    expert_parallel.use_expert_parallel(
        valid_model,
        ep_degree=2,
        scale_before_down_proj=True,
        roe_bf16_fused_bwd_gather=True,
    )
    self.assertTrue(valid_model.routed.roe_bf16_fused_bwd_gather)

  def test_cap_partial_sum_tgmm_tiles_fp32_and_partial_sum_vmem_caps(self):
    wide_w13 = gmm_v2_swiglu._make_tile_sizes(
        tile_m=768, tile_k=1024, tile_n=4096, bucket_base=256
    )
    wide_w2 = gmm_v2_swiglu._make_tile_sizes(
        tile_m=768, tile_k=1024, tile_n=3584, bucket_base=256
    )

    # Chunk 0 (no partial_sum) + BF16 preserves wide DeepSeek-V3 TGMM tiles.
    w13, w2 = gmm_v2_swiglu._cap_partial_sum_tgmm_tiles(
        wide_w13,
        wide_w2,
        w13_out_dtype=jnp.bfloat16,
        w2_out_dtype=jnp.bfloat16,
        has_dw13_ps=False,
        has_dw2_ps=False,
        d_model=7168,
    )
    self.assertEqual(_tiles(w13), (768, 1024, 4096))
    self.assertEqual(_tiles(w2), (768, 1024, 3584))

    # Chunk 0 + FP32 caps wide tiles to stay within 57.6 MiB scoped VMEM.
    w13, w2 = gmm_v2_swiglu._cap_partial_sum_tgmm_tiles(
        wide_w13,
        wide_w2,
        w13_out_dtype=jnp.float32,
        w2_out_dtype=jnp.float32,
        has_dw13_ps=False,
        has_dw2_ps=False,
        d_model=7168,
    )
    self.assertEqual(_tiles(w13), (768, 1024, 2048))
    self.assertEqual(_tiles(w2), (768, 1024, 1792))

    # Chunk 0 + FP32 preserves D=8192 exact-divisor tile_n=2048 for Qwen3.8.
    qwen_w2 = gmm_v2_swiglu._make_tile_sizes(
        tile_m=768, tile_k=1024, tile_n=2048, bucket_base=256
    )
    _, w2_qwen = gmm_v2_swiglu._cap_partial_sum_tgmm_tiles(
        None,
        qwen_w2,
        w13_out_dtype=jnp.float32,
        w2_out_dtype=jnp.float32,
        has_dw13_ps=False,
        has_dw2_ps=False,
        d_model=8192,
    )
    self.assertEqual(_tiles(w2_qwen), (768, 1024, 2048))

    # Overflow tail (with partial_sum) + BF16 caps tile_n only.
    w13, w2 = gmm_v2_swiglu._cap_partial_sum_tgmm_tiles(
        wide_w13,
        wide_w2,
        w13_out_dtype=jnp.bfloat16,
        w2_out_dtype=jnp.bfloat16,
        has_dw13_ps=True,
        has_dw2_ps=True,
        d_model=7168,
    )
    self.assertEqual(_tiles(w13), (768, 1024, 2048))
    self.assertEqual(_tiles(w2), (768, 1024, 1792))

    # Overflow tail + FP32 caps w13 tile_n<=1024 and w2 tile_n<=1792, tile_k<=512.
    w13, w2 = gmm_v2_swiglu._cap_partial_sum_tgmm_tiles(
        wide_w13,
        wide_w2,
        w13_out_dtype=jnp.float32,
        w2_out_dtype=jnp.float32,
        has_dw13_ps=True,
        has_dw2_ps=True,
        d_model=7168,
    )
    self.assertEqual(_tiles(w13), (768, 1024, 1024))
    self.assertEqual(_tiles(w2), (768, 512, 1792))

    # Non-128-aligned d_model falls back to 1792 (still 128-aligned).
    _, w2_odd_d = gmm_v2_swiglu._cap_partial_sum_tgmm_tiles(
        None,
        wide_w2,
        w13_out_dtype=jnp.float32,
        w2_out_dtype=jnp.float32,
        has_dw13_ps=False,
        has_dw2_ps=False,
        d_model=1000,
    )
    self.assertEqual(_tiles(w2_odd_d), (768, 1024, 1792))

    # None and already-small tiles pass through unchanged.
    small = gmm_v2_swiglu._make_tile_sizes(
        tile_m=128, tile_k=256, tile_n=256, bucket_base=128
    )
    w13_none, w2_small = gmm_v2_swiglu._cap_partial_sum_tgmm_tiles(
        None,
        small,
        w13_out_dtype=jnp.float32,
        w2_out_dtype=jnp.float32,
        has_dw13_ps=True,
        has_dw2_ps=True,
        d_model=512,
    )
    self.assertIsNone(w13_none)
    self.assertEqual(_tiles(w2_small), (128, 256, 256))


if __name__ == "__main__":
  absltest.main()
