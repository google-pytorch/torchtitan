# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TPU unit tests for `bf16_gmm_3d_out` and chunk-0 repack elimination."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.kernels import bf16_gmm_3d_out
from torchtitan.experiments.tpu.testing import base_device_test


class Bf16Gmm3dOutTest(
    base_device_test.BaseAcceleratorDeviceTest, parameterized.TestCase
):

  def _require_tpu(self):
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("bf16_gmm_3d_out Pallas kernel requires TPU.")

  @parameterized.named_parameters(
      ("w2_fwd_dsv3_default", 8, 2048, 7168, False, None, None),
      ("w2_fwd_dsv3_tail", 8, 2048, 7168, False, 512, 3072),
      ("w13_dgrad_dsv3_default", 8, 4096, 7168, True, None, None),
      ("w13_dgrad_dsv3_tail", 8, 4096, 7168, True, 512, 2048),
      ("small_exact_n", 4, 512, 2048, False, 256, 1024),
  )
  def test_bf16_gmm_3d_out_matches_fp32_reference(
      self, num_experts, size_k, size_d, transpose_rhs, tile_rows, tile_n
  ):
    self._require_tpu()
    key = jax.random.PRNGKey(19 + int(transpose_rhs))
    k1, k2 = jax.random.split(key)
    counts = np.full(num_experts, 273, dtype=np.int32)
    counts[0] = 0
    counts[-1] = 19  # Unaligned tail + empty expert 0.
    total_valid = int(counts.sum())
    size_m = ((total_valid + 255) // 256) * 256
    gs = jnp.asarray(counts, dtype=jnp.int32)

    lhs = jax.random.normal(k1, (size_m, size_k), dtype=jnp.bfloat16)
    rhs_shape = (
        (num_experts, size_d, size_k)
        if transpose_rhs
        else (num_experts, size_k, size_d)
    )
    rhs = (
        jax.random.normal(k2, rhs_shape, dtype=jnp.float32) * 0.05
    ).astype(jnp.bfloat16)

    @jax.jit
    def _run(a, b, g):
      return bf16_gmm_3d_out.bf16_gmm_3d_out(
          a,
          b,
          g,
          transpose_rhs=transpose_rhs,
          tile_rows=tile_rows,
          tile_n=tile_n,
          bucket_rows=256,
          w_bufs=2,
      )

    got = _run(lhs, rhs, gs)
    self.assertEqual(got.shape, (size_m, size_d // 128, 128))
    self.assertEqual(got.dtype, jnp.bfloat16)

    lhs_np = np.asarray(lhs[:total_valid], dtype=np.float32)
    rhs_np = np.asarray(rhs, dtype=np.float32)
    ref = np.zeros((total_valid, size_d), dtype=np.float32)
    off = 0
    for e, c in enumerate(counts):
      if c > 0:
        w_e = rhs_np[e].T if transpose_rhs else rhs_np[e]
        ref[off : off + c] = lhs_np[off : off + c] @ w_e
        off += c
    got_2d = np.asarray(got[:total_valid], dtype=np.float32).reshape(
        total_valid, size_d
    )
    rel = float(np.linalg.norm(got_2d - ref) / max(np.linalg.norm(ref), 1e-12))
    self.assertLess(rel, 1e-2)

  def test_bf16_gmm_3d_out_all_zero_groups_does_not_hang(self):
    self._require_tpu()
    lhs = jnp.zeros((256, 512), dtype=jnp.bfloat16)
    rhs = jnp.zeros((4, 512, 1024), dtype=jnp.bfloat16)
    gs = jnp.zeros((4,), dtype=jnp.int32)
    got = jax.jit(
        lambda a, b, g: bf16_gmm_3d_out.bf16_gmm_3d_out(a, b, g)
    )(lhs, rhs, gs)
    self.assertEqual(got.shape, (256, 8, 128))


if __name__ == "__main__":
  absltest.main()
