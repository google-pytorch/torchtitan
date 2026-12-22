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
"""TPU unit tests for `bf16_bwd_gather`."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.kernels import bf16_bwd_gather
from torchtitan.experiments.tpu.testing import base_device_test


class Bf16BwdGatherTest(
    base_device_test.BaseAcceleratorDeviceTest, parameterized.TestCase
):

  def _require_tpu(self):
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("Pallas kernels require TPU.")

  @parameterized.named_parameters(
      ("default_tiles_dsv3_stream_w", 16, 7168, 2048, 0, True),
      ("start_nonzero_stream_w", 16, 2048, 1024, 137, True),
      ("small_dim_no_stream", 8, 512, 512, 64, False),
      ("empty_experts_mix", 16, 1024, 512, 32, True),
  )
  def test_linear_bwd_dgrad_bf16_matches_fp32_reference(
      self, num_experts, d_dim, f_dim, start_offset, stream_w
  ):
    self._require_tpu()
    key = jax.random.PRNGKey(42 + start_offset)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    num_tokens = 1024
    # Include an empty expert in the mix to exercise zero-sized groups.
    counts = np.full(num_experts, 180, dtype=np.int32)
    counts[0] = 0
    counts[num_experts // 2] = 0
    counts[-1] = 17  # Non-sublane-aligned tail count.
    total_valid = int(counts.sum())
    cap = ((total_valid + 255) // 256) * 256

    group_sizes = jnp.asarray(counts, dtype=jnp.int32)
    # Place valid token indices starting at start_offset inside a larger buffer.
    tidx_len = start_offset + cap + 128
    token_indices = jax.random.randint(
        k1, (tidx_len,), 0, num_tokens, dtype=jnp.int32
    )
    start = jnp.asarray(start_offset, dtype=jnp.int32)

    grad_y = jax.random.normal(
        k2, (num_tokens, d_dim // 128, 128), dtype=jnp.bfloat16
    )
    w2 = (
        jax.random.normal(k3, (num_experts, f_dim, d_dim), dtype=jnp.float32)
        * 0.05
    ).astype(jnp.bfloat16)
    pre_act = jax.random.normal(k4, (cap, 2 * f_dim), dtype=jnp.bfloat16)
    row_scale = (0.1 + jax.random.uniform(k5, (cap,), dtype=jnp.float32))

    if d_dim == 7168 and f_dim == 2048 and stream_w:
      tiles = bf16_bwd_gather.DEFAULT_BF16_DGRAD_TILES
    else:
      tile_n = min(1024, f_dim)
      tile_k = min(1024, d_dim) if (d_dim // 128) % 8 == 0 else d_dim
      tiles = bf16_bwd_gather.Bf16DgradTiles(
          tile_rows=256,
          bucket_rows=256,
          tile_n=tile_n,
          tile_k=tile_k,
          stream_w=stream_w,
      )

    dgate_up, d_rs, hidden, dout_2d = bf16_bwd_gather.linear_bwd_dgrad_bf16(
        grad_y,
        token_indices,
        start,
        w2,
        group_sizes,
        pre_act,
        row_scale,
        tiles=tiles,
    )

    # Exact FP32 reference over valid rows [0, total_valid).
    idx_valid = np.asarray(token_indices)[start_offset : start_offset + total_valid]
    dy_ref = np.asarray(grad_y.astype(jnp.float32)).reshape(num_tokens, d_dim)[idx_valid]
    pa_ref = np.asarray(pre_act[:total_valid].astype(jnp.float32))
    rs_ref = np.asarray(row_scale[:total_valid].astype(jnp.float32))
    w2_ref = np.asarray(w2.astype(jnp.float32))

    gate = pa_ref[:, :f_dim]
    up = pa_ref[:, f_dim:]
    sig = 1.0 / (1.0 + np.exp(-gate))
    silu = gate * sig
    swiglu = silu * up
    hidden_ref = (swiglu * rs_ref[:, None]).astype(np.float32)

    d_hidden_ref = np.zeros((total_valid, f_dim), dtype=np.float32)
    off = 0
    for e, c in enumerate(counts):
      if c > 0:
        d_hidden_ref[off : off + c] = dy_ref[off : off + c] @ w2_ref[e].T
        off += c

    d_rs_ref = np.sum(d_hidden_ref * swiglu, axis=-1)
    d_swiglu = d_hidden_ref * rs_ref[:, None]
    d_up = d_swiglu * silu
    d_gate = d_swiglu * up * (sig * (1.0 + gate * (1.0 - sig)))
    dgate_up_ref = np.concatenate([d_gate, d_up], axis=-1)

    def _rel_l2(got, want):
      g = np.asarray(got, dtype=np.float64)
      w = np.asarray(want, dtype=np.float64)
      return float(np.linalg.norm(g - w) / max(np.linalg.norm(w), 1e-12))

    # Gathered dY must be bit-identical on valid rows.
    np.testing.assert_array_equal(
        np.asarray(dout_2d[:total_valid].astype(jnp.float32)), dy_ref
    )
    self.assertLess(_rel_l2(hidden[:total_valid], hidden_ref), 1e-2)
    self.assertLess(_rel_l2(d_rs[:total_valid, 0], d_rs_ref), 1e-2)
    self.assertLess(_rel_l2(dgate_up[:total_valid], dgate_up_ref), 1e-2)

  def test_rejects_unaligned_d_768(self):
    self._require_tpu()
    with self.assertRaises(ValueError):
      bf16_bwd_gather.linear_bwd_dgrad_bf16(
          jnp.zeros((256, 6, 128), jnp.bfloat16),
          jnp.zeros((256,), jnp.int32),
          jnp.asarray(0, jnp.int32),
          jnp.zeros((4, 512, 768), jnp.bfloat16),
          jnp.asarray([64, 64, 64, 64], jnp.int32),
          jnp.zeros((256, 1024), jnp.bfloat16),
          jnp.ones((256,), jnp.float32),
          tiles=bf16_bwd_gather.Bf16DgradTiles(tile_n=512, tile_k=768),
      )


if __name__ == "__main__":
  absltest.main()
