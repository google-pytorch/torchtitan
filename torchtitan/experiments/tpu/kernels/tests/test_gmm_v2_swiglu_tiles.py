"""CPU tests for the TPU7x tile selection of the gmm_v2/tgmm_v2 SwiGLU bridge."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu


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
            (768, 1024, 2048),  # tgmm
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
            (768, 1024, 2048),  # tgmm
        ],
    )

  @parameterized.named_parameters(
      ("small_m", 512, 4096, 1024, True),
      ("small_d", 43008, 2048, 1024, True),
      ("untuned_f", 43008, 4096, 1536, True),
      ("pre_tpu7x", 43008, 4096, 1024, False),
  )
  def test_other_shapes_fall_back_to_tokamax(
      self, size_m, d_model, f_dim, tpu7x
  ):
    self.assertEqual(
        self._resolve(size_m, d_model, f_dim, tpu7x=tpu7x), [None] * 6
    )


if __name__ == "__main__":
  absltest.main()
