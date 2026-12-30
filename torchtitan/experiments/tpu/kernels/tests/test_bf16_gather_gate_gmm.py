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
"""TPU unit tests for `bf16_gather_gate_gmm` and chunked RoE integration."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.kernels import bf16_gather_gate_gmm
from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu
from torchtitan.experiments.tpu.kernels import ragged_gather_tc
from torchtitan.experiments.tpu.testing import base_device_test


class Bf16GatherGateGmmTest(
    base_device_test.BaseAcceleratorDeviceTest, parameterized.TestCase
):

  def _require_tpu(self):
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("bf16_gather_gate_gmm Pallas kernel requires TPU.")

  def test_all_zero_groups_does_not_hang(self):
    self._require_tpu()
    x_all = jnp.zeros((256, 8, 128), dtype=jnp.bfloat16)
    tok = jnp.zeros((256,), dtype=jnp.int32)
    w13 = jnp.zeros((4, 1024, 512), dtype=jnp.bfloat16)
    gs = jnp.zeros((4,), dtype=jnp.int32)
    rs = jnp.ones((256,), dtype=jnp.float32)
    cfg_fwd = bf16_gather_gate_gmm.Bf16GatherGateConfig(
        panel_n=128, relayout_mode="direct_concat"
    )
    cfg_rem = bf16_gather_gate_gmm.Bf16GatherGateConfig(
        panel_n=128, relayout_mode="vmem_2d"
    )
    act = jax.jit(
        lambda x, t, w, g, s: bf16_gather_gate_gmm.bf16_gather_gate_swiglu_fwd(
            x, t, 0, w, g, s, cfg=cfg_fwd
        )
    )(x_all, tok, w13, gs, rs)
    pre, x2d = jax.jit(
        lambda x, t, w, g: bf16_gather_gate_gmm.bf16_gather_gate_remat_and_x(
            x, t, 0, w, g, size_m=256, cfg=cfg_rem
        )
    )(x_all, tok, w13, gs)
    self.assertEqual(act.shape, (256, 256))
    self.assertEqual(pre.shape, (256, 512))
    self.assertEqual(x2d.shape, (256, 1024))

  def test_dsv3_width_fwd_and_remat_and_x_match_reference(self):
    self._require_tpu()
    key = jax.random.PRNGKey(42)
    kx, kw, kt, ks = jax.random.split(key, 4)
    num_experts, d_model, f_dim = 4, 7168, 2048
    counts = np.asarray([0, 19, 273, 131], dtype=np.int32)
    total_valid = int(counts.sum())
    cap = 512
    start = 37
    x_all = jax.random.normal(kx, (1024, d_model // 128, 128), dtype=jnp.bfloat16)
    w13 = (
        jax.random.normal(kw, (num_experts, d_model, 2 * f_dim), dtype=jnp.float32)
        * 0.02
    ).astype(jnp.bfloat16)
    tok = jax.random.randint(kt, (cap + 128,), 0, 1024, dtype=jnp.int32)
    row_scale = jax.random.uniform(ks, (cap,), dtype=jnp.float32)
    gs = jnp.asarray(counts, dtype=jnp.int32)

    got_fwd = jax.jit(
        lambda xa, ti, w, g, rs: gmm_v2_swiglu._call_bf16_gather_gate_fwd(
            xa, ti, start, w, g, rs, cap=cap
        )
    )(x_all, tok, w13, gs, row_scale)
    got_pre, got_x0 = jax.jit(
        lambda xa, ti, w, g: gmm_v2_swiglu._call_bf16_gather_gate_remat_and_x(
            xa, ti, start, w, g, cap=cap
        )
    )(x_all, tok, w13, gs)

    ref_x0 = ragged_gather_tc._roe_gather_2d_impl(
        x_all,
        tok,
        jnp.int32(start),
        jnp.int32(total_valid),
        cap=cap,
        gather_block_size=512,
        zero_pad_tail=True,
    )
    np.testing.assert_array_equal(
        np.asarray(got_x0[:total_valid], dtype=np.float32),
        np.asarray(ref_x0[:total_valid], dtype=np.float32),
    )

    x_np = np.asarray(ref_x0[:total_valid], dtype=np.float32)
    w_np = np.asarray(w13, dtype=np.float32)
    rs_np = np.asarray(row_scale[:total_valid], dtype=np.float32)[:, None]
    ref_pre = np.zeros((total_valid, 2 * f_dim), dtype=np.float32)
    off = 0
    for e, c in enumerate(counts):
      if c > 0:
        ref_pre[off : off + c] = x_np[off : off + c] @ w_np[e]
        off += c
    gate, up = ref_pre[:, :f_dim], ref_pre[:, f_dim:]
    ref_fwd = (gate / (1.0 + np.exp(-gate))) * up * rs_np

    rel_pre = np.linalg.norm(
        np.asarray(got_pre[:total_valid], dtype=np.float32) - ref_pre
    ) / np.linalg.norm(ref_pre)
    rel_fwd = np.linalg.norm(
        np.asarray(got_fwd[:total_valid], dtype=np.float32) - ref_fwd
    ) / np.linalg.norm(ref_fwd)
    self.assertLess(rel_pre, 5e-3)
    self.assertLess(rel_fwd, 5e-3)


if __name__ == "__main__":
  absltest.main()
