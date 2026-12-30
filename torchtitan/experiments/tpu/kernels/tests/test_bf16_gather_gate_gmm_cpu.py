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
"""CPU unit tests for `bf16_gather_gate_gmm` validation and eligibility."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp

from torchtitan.experiments.tpu.kernels import bf16_gather_gate_gmm
from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu


class Bf16GatherGateGmmCpuTest(parameterized.TestCase):

  def test_count_visits_and_max_visits_bound(self):
    gs = jnp.asarray([0, 1024, 1500, 0, 32], dtype=jnp.int32)
    num_v = int(bf16_gather_gate_gmm.count_visits(gs, max_rows=1024))
    max_v = bf16_gather_gate_gmm.max_visits_bound(5, 4096, max_rows=1024)
    self.assertEqual(num_v, 1 + 2 + 1)
    self.assertLessEqual(num_v, max_v)

  def test_input_validation_errors(self):
    x_3d = jnp.zeros((512, 8, 128), dtype=jnp.bfloat16)
    tok = jnp.zeros((256,), dtype=jnp.int32)
    w13 = jnp.zeros((4, 1024, 512), dtype=jnp.bfloat16)
    gs = jnp.asarray([64, 64, 64, 64], dtype=jnp.int32)
    rs = jnp.ones((256,), dtype=jnp.float32)

    with self.assertRaisesRegex(ValueError, "x_all_3d must be bf16"):
      bf16_gather_gate_gmm.bf16_gather_gate_swiglu_fwd(
          x_3d.astype(jnp.float32), tok, 0, w13, gs, rs
      )
    with self.assertRaisesRegex(ValueError, "does not match w13 K"):
      bf16_gather_gate_gmm.bf16_gather_gate_swiglu_fwd(
          jnp.zeros((512, 16, 128), dtype=jnp.bfloat16), tok, 0, w13, gs, rs
      )
    with self.assertRaisesRegex(ValueError, "remat_and_x requires relayout_mode='vmem_2d'"):
      bf16_gather_gate_gmm.bf16_gather_gate_remat_and_x(
          x_3d,
          tok,
          0,
          w13,
          gs,
          size_m=256,
          cfg=bf16_gather_gate_gmm.Bf16GatherGateConfig(
              panel_n=128, relayout_mode="direct_concat"
          ),
      )

  def test_can_use_bf16_gather_gate_eligibility(self):
    x_dsv3 = jnp.zeros((4096, 56, 128), dtype=jnp.bfloat16)
    w13_dsv3 = jnp.zeros((16, 7168, 4096), dtype=jnp.bfloat16)
    with mock.patch.object(gmm_v2_swiglu.jax, "default_backend", return_value="cpu"):
      self.assertFalse(
          gmm_v2_swiglu._can_use_bf16_gather_gate(x_dsv3, w13_dsv3, 65536)
      )
    with mock.patch.object(gmm_v2_swiglu.jax, "default_backend", return_value="tpu"):
      self.assertTrue(
          gmm_v2_swiglu._can_use_bf16_gather_gate(x_dsv3, w13_dsv3, 65536)
      )
      self.assertFalse(
          gmm_v2_swiglu._can_use_bf16_gather_gate(x_dsv3, w13_dsv3, 48)
      )


if __name__ == "__main__":
  absltest.main()
