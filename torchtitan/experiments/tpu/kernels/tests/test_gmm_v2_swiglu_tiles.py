"""CPU tests for the TPU7x tile selection of the gmm_v2/tgmm_v2 SwiGLU bridge."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu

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


def _tiles(tile_sizes):
  if tile_sizes is None:
    return None
  return (tile_sizes.tile_m, tile_sizes.tile_k, tile_sizes.tile_n)


class ResolveTilesTest(parameterized.TestCase):

  def _resolve(self, size_m, d_model, f_dim, *, tpu7x=True):
    with mock.patch.object(
        gmm_v2_swiglu, "_is_tpu7x_or_newer", return_value=tpu7x
    ):
      return [
          _tiles(t)
          for t in gmm_v2_swiglu._resolve_tiles(size_m, d_model, f_dim)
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

  def test_deepseek_v3_tuned_tiles_env_opt_in(self):
    with (
        mock.patch.dict("os.environ", {"TT_GMM_V2_DSV3_TILES": "1"}),
        mock.patch.object(
            gmm_v2_swiglu, "_TILE_SIZES_HAS_RHS_BUFFER_COUNT", True
        ),
        mock.patch.object(
            gmm_v2_swiglu,
            "_make_tile_sizes",
            side_effect=lambda *, tile_m, tile_k, tile_n, bucket_base, rhs_buffer_count=None: gmm_v2_swiglu.tokamax_gmm_v2.TileSizes(
                tile_m=tile_m,
                tile_k=tile_k,
                tile_n=tile_n,
                bucket_base=bucket_base,
            ),
        ),
    ):
      self.assertEqual(
          self._resolve(196608, 7168, 2048),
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

  def test_deepseek_v3_tuned_tiles_without_rhs_buffer_count(self):
    with (
        mock.patch.dict("os.environ", {"TT_GMM_V2_DSV3_TILES": "1"}),
        mock.patch.object(
            gmm_v2_swiglu, "_TILE_SIZES_HAS_RHS_BUFFER_COUNT", False
        ),
    ):
      self.assertEqual(
          self._resolve(196608, 7168, 2048),
          [
              (768, 3584, 512),  # w13 fwd (3-buffer safe)
              (768, 3584, 1024),  # w13 remat (3-buffer safe)
              (768, 2048, 1792),  # w2 fwd (3-buffer safe)
              (512, 1792, 2048),  # w2 dgrad
              (512, 4096, 1792),  # w13 dgrad
              (768, 1024, 4096),  # dW13
              (768, 1024, 3584),  # dW2
          ],
      )

  def test_tgmm_accum_tiles_dsv3_vs_fallback(self):
    with mock.patch.object(
        gmm_v2_swiglu, "_is_tpu7x_or_newer", return_value=True
    ):
      t13, t2 = gmm_v2_swiglu._resolve_tgmm_accum_tiles(196608, 7168, 2048)
      self.assertEqual(_tiles(t13), (768, 1024, 2048))
      self.assertEqual(_tiles(t2), (768, 1024, 1792))
      f13, f2 = gmm_v2_swiglu._resolve_tgmm_accum_tiles(4096, 4096, 1024)
      self.assertTrue(callable(f13))
      self.assertTrue(callable(f2))


if __name__ == "__main__":
  absltest.main()
