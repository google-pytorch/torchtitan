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
"""CPU unit tests for `bf16_gmm_3d_out` validation, tiling, and chunk-0 eligibility."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp

from torchtitan.experiments.tpu.kernels import bf16_gmm_3d_out
from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu


class _FakeTpuInfo:
  vmem_capacity_bytes = 64 * 1024 * 1024


class Bf16Gmm3dOutCpuTest(parameterized.TestCase):

  def test_resolve_3d_tiles_dsv3_671b_stays_within_64mib_vmem(self):
    with mock.patch.object(
        bf16_gmm_3d_out.pltpu, "get_tpu_info", return_value=_FakeTpuInfo()
    ):
      tm_w2, tn_w2, br_w2, wb_w2 = bf16_gmm_3d_out._resolve_3d_tiles(
          65536, 2048, 7168, transpose_rhs=False
      )
      self.assertEqual((tm_w2, tn_w2, br_w2, wb_w2), (1024, 2048, 256, 2))
      pad_w2 = tm_w2 + 16
      vmem_w2 = (
          2 * pad_w2 * 2048 * 2
          + wb_w2 * 2048 * tn_w2 * 2
          + 2 * pad_w2 * tn_w2 * 2
          + pad_w2 * tn_w2 * 4
      )
      self.assertLessEqual(vmem_w2, 49 * 1024 * 1024)

      tm_dx, tn_dx, br_dx, wb_dx = bf16_gmm_3d_out._resolve_3d_tiles(
          65536, 4096, 7168, transpose_rhs=True
      )
      self.assertEqual((tm_dx, tn_dx, br_dx, wb_dx), (512, 2048, 256, 2))
      pad_dx = tm_dx + 16
      vmem_dx = (
          2 * pad_dx * 4096 * 2
          + wb_dx * 4096 * tn_dx * 2
          + 2 * pad_dx * tn_dx * 2
          + pad_dx * tn_dx * 4
      )
      self.assertLessEqual(vmem_dx, 49 * 1024 * 1024)

  def test_bf16_gmm_3d_out_input_validation(self):
    gs = jnp.asarray([128, 128], dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, "lhs must be 2D bfloat16"):
      bf16_gmm_3d_out.bf16_gmm_3d_out(
          jnp.zeros((256, 512), dtype=jnp.float32),
          jnp.zeros((2, 512, 1024), dtype=jnp.bfloat16),
          gs,
      )
    with self.assertRaisesRegex(ValueError, "multiple of 1024"):
      bf16_gmm_3d_out.bf16_gmm_3d_out(
          jnp.zeros((256, 512), dtype=jnp.bfloat16),
          jnp.zeros((2, 512, 512), dtype=jnp.bfloat16),
          gs,
      )
    with self.assertRaisesRegex(ValueError, "K mismatch"):
      bf16_gmm_3d_out.bf16_gmm_3d_out(
          jnp.zeros((256, 512), dtype=jnp.bfloat16),
          jnp.zeros((2, 1024, 256), dtype=jnp.bfloat16),
          gs,
          transpose_rhs=True,
      )

  def test_can_use_bf16_gmm_3d_out_gate(self):
    lhs_w2 = jnp.zeros((1024, 2048), dtype=jnp.bfloat16)
    w2 = jnp.zeros((4, 2048, 7168), dtype=jnp.bfloat16)
    lhs_dx = jnp.zeros((1024, 4096), dtype=jnp.bfloat16)
    w13 = jnp.zeros((4, 7168, 4096), dtype=jnp.bfloat16)

    # On CPU backend, gate returns False so CPU tests keep reference fallback.
    with mock.patch.object(gmm_v2_swiglu.jax, "default_backend", return_value="cpu"):
      self.assertFalse(
          gmm_v2_swiglu._can_use_bf16_gmm_3d_out(
              lhs_w2, w2, 7168, transpose_rhs=False
          )
      )

    # On TPU backend, D=7168 (and any D >= 1024, D % 1024 == 0) is enabled.
    with mock.patch.object(gmm_v2_swiglu.jax, "default_backend", return_value="tpu"):
      self.assertTrue(
          gmm_v2_swiglu._can_use_bf16_gmm_3d_out(
              lhs_w2, w2, 7168, transpose_rhs=False
          )
      )
      self.assertTrue(
          gmm_v2_swiglu._can_use_bf16_gmm_3d_out(
              lhs_dx, w13, 7168, transpose_rhs=True
          )
      )
      # Sub-1024 D falls back to 2D gmm_v2 + repack.
      w2_small = jnp.zeros((4, 256, 512), dtype=jnp.bfloat16)
      lhs_small = jnp.zeros((256, 256), dtype=jnp.bfloat16)
      self.assertFalse(
          gmm_v2_swiglu._can_use_bf16_gmm_3d_out(
              lhs_small, w2_small, 512, transpose_rhs=False
          )
      )


if __name__ == "__main__":
  absltest.main()
