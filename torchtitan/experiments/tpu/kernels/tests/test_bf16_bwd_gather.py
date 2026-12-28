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
"""TPU unit tests for `bf16_bwd_gather` and `gmm_v2_swiglu_combine_bwd_accum`."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import torch

from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.kernels import bf16_bwd_gather
from torchtitan.experiments.tpu.kernels import bf16_gmm_3d_out
from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu
from torchtitan.experiments.tpu.kernels import ragged_gather_tc
from torchtitan.experiments.tpu.testing import base_device_test


class Bf16BwdGatherTest(
    base_device_test.BaseAcceleratorDeviceTest, parameterized.TestCase
):

  def _require_tpu(self):
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("Pallas kernels require TPU.")

  def _run_and_verify(
      self,
      counts,
      *,
      d_dim: int,
      f_dim: int,
      start_offset: int,
      stream_w: bool,
      tile_rows: int = 256,
      bucket_rows: int | None = None,
      cap: int | None = None,
      num_tokens: int = 1024,
  ):
    self._require_tpu()
    counts = np.asarray(counts, dtype=np.int32)
    num_experts = int(counts.shape[0])
    total_valid = int(counts.sum())
    if cap is None:
      cap = max(256, ((total_valid + 255) // 256) * 256)
    if bucket_rows is None:
      bucket_rows = tile_rows

    key = jax.random.PRNGKey(
        42 + start_offset + tile_rows + (1 if stream_w else 0)
    )
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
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
    row_scale = 0.1 + jax.random.uniform(k5, (cap,), dtype=jnp.float32)

    if (
        d_dim == 7168
        and f_dim == 2048
        and stream_w
        and tile_rows == 256
        and bucket_rows == 256
    ):
      tiles = bf16_bwd_gather.DEFAULT_BF16_DGRAD_TILES
    else:
      tile_n = min(1024, f_dim)
      tile_k = min(1024, d_dim) if (d_dim // 128) % 8 == 0 else d_dim
      tiles = bf16_bwd_gather.Bf16DgradTiles(
          tile_rows=tile_rows,
          bucket_rows=bucket_rows,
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

    self.assertEqual(dgate_up.shape, (cap, 2 * f_dim))
    self.assertEqual(dgate_up.dtype, jnp.bfloat16)
    self.assertEqual(d_rs.shape, (cap, 1))
    self.assertEqual(d_rs.dtype, jnp.float32)
    self.assertEqual(hidden.shape, (cap, f_dim))
    self.assertEqual(hidden.dtype, jnp.bfloat16)
    self.assertEqual(dout_2d.shape, (cap, d_dim))
    self.assertEqual(dout_2d.dtype, jnp.bfloat16)

    if total_valid == 0:
      self.assertEqual(dgate_up[:0].shape, (0, 2 * f_dim))
      self.assertEqual(d_rs[:0].shape, (0, 1))
      self.assertEqual(hidden[:0].shape, (0, f_dim))
      self.assertEqual(dout_2d[:0].shape, (0, d_dim))
      return

    # Exact FP32 reference over valid rows [0, total_valid).
    idx_valid = np.asarray(token_indices)[
        start_offset : start_offset + total_valid
    ]
    dy_ref = np.asarray(grad_y.astype(jnp.float32)).reshape(num_tokens, d_dim)[
        idx_valid
    ]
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
      c = int(c)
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

    dout_2d_np = np.asarray(dout_2d[:total_valid].astype(jnp.float32))
    hidden_np = np.asarray(hidden[:total_valid].astype(jnp.float32))
    d_rs_np = np.asarray(d_rs[:total_valid, 0].astype(jnp.float32))
    dgate_up_np = np.asarray(dgate_up[:total_valid].astype(jnp.float32))

    # Global checks over all valid rows.
    np.testing.assert_array_equal(dout_2d_np, dy_ref)
    self.assertTrue(np.all(np.isfinite(hidden_np)))
    self.assertTrue(np.all(np.isfinite(d_rs_np)))
    self.assertTrue(np.all(np.isfinite(dgate_up_np)))
    self.assertLess(_rel_l2(hidden_np, hidden_ref), 1e-2)
    self.assertLess(_rel_l2(d_rs_np, d_rs_ref), 1e-2)
    self.assertLess(_rel_l2(dgate_up_np, dgate_up_ref), 1e-2)

    # Per-expert checks verify multi-tile handoff, cross-expert sublane merging,
    # and weight streaming boundaries on every non-empty expert slice.
    off = 0
    for e, c in enumerate(counts):
      c = int(c)
      if c == 0:
        continue
      sl = slice(off, off + c)
      np.testing.assert_array_equal(
          dout_2d_np[sl], dy_ref[sl], err_msg=f"expert {e} dout_2d mismatch"
      )
      self.assertTrue(np.all(np.isfinite(hidden_np[sl])), f"expert {e} hidden")
      self.assertTrue(np.all(np.isfinite(d_rs_np[sl])), f"expert {e} d_rs")
      self.assertTrue(
          np.all(np.isfinite(dgate_up_np[sl])), f"expert {e} dgate_up"
      )
      self.assertLess(
          _rel_l2(hidden_np[sl], hidden_ref[sl]),
          2e-2,
          f"expert {e} hidden rel_l2",
      )
      self.assertLess(
          _rel_l2(d_rs_np[sl], d_rs_ref[sl]),
          2e-2,
          f"expert {e} d_rs rel_l2",
      )
      self.assertLess(
          _rel_l2(dgate_up_np[sl], dgate_up_ref[sl]),
          2e-2,
          f"expert {e} dgate_up rel_l2",
      )
      off += c

  @parameterized.named_parameters(
      ("default_tiles_dsv3_stream_w", 16, 7168, 2048, 0, True),
      ("start_nonzero_stream_w", 16, 2048, 1024, 137, True),
      ("small_dim_no_stream", 8, 512, 512, 64, False),
      ("empty_experts_mix", 16, 1024, 512, 32, True),
  )
  def test_linear_bwd_dgrad_bf16_matches_fp32_reference(
      self, num_experts, d_dim, f_dim, start_offset, stream_w
  ):
    # Include an empty expert in the mix to exercise zero-sized groups.
    counts = np.full(num_experts, 180, dtype=np.int32)
    counts[0] = 0
    counts[num_experts // 2] = 0
    counts[-1] = 17  # Non-sublane-aligned tail count.
    self._run_and_verify(
        counts,
        d_dim=d_dim,
        f_dim=f_dim,
        start_offset=start_offset,
        stream_w=stream_w,
    )

  @parameterized.named_parameters(
      ("stream_w", True),
      ("no_stream_w", False),
  )
  def test_multi_tile_experts(self, stream_w):
    counts = [0, 513, 0, 257, 1, 0, 512, 3, 0]
    self._run_and_verify(
        counts,
        d_dim=2048,
        f_dim=1024,
        start_offset=137,
        stream_w=stream_w,
        tile_rows=256,
    )

  @parameterized.named_parameters(
      ("tile_rows_32_stream_w", 32, True),
      ("tile_rows_32_no_stream_w", 32, False),
      ("tile_rows_256_stream_w", 256, True),
      ("tile_rows_256_no_stream_w", 256, False),
  )
  def test_tiny_experts_sharing_and_straddling_sublane_block(
      self, tile_rows, stream_w
  ):
    # Prefix sum before expert 7 is 31, so expert 7 (count=4) spans [31, 35)
    # across the 32-row sublane block boundary; total valid rows = 57.
    counts = [3, 5, 7, 1, 9, 4, 2, 4, 11, 6, 0, 5]
    self._run_and_verify(
        counts,
        d_dim=1024,
        f_dim=512,
        start_offset=19,
        stream_w=stream_w,
        tile_rows=tile_rows,
    )

  @parameterized.named_parameters(
      ("stream_w", True),
      ("no_stream_w", False),
  )
  def test_all_empty_group_sizes(self, stream_w):
    self._run_and_verify(
        [0] * 8,
        d_dim=1024,
        f_dim=512,
        start_offset=0,
        stream_w=stream_w,
        cap=256,
    )

  def test_rejects_unaligned_d_768(self):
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

  def test_rejects_dy_ag_trailing_dim_not_128(self):
    with self.assertRaises(ValueError):
      bf16_bwd_gather.linear_bwd_dgrad_bf16(
          jnp.zeros((64, 8, 256), jnp.bfloat16),
          jnp.zeros((256,), jnp.int32),
          jnp.asarray(0, jnp.int32),
          jnp.zeros((4, 512, 1024), jnp.bfloat16),
          jnp.asarray([64, 64, 64, 64], jnp.int32),
          jnp.zeros((256, 1024), jnp.bfloat16),
          jnp.ones((256,), jnp.float32),
          tiles=bf16_bwd_gather.Bf16DgradTiles(tile_n=512, tile_k=1024),
      )

  def test_rejects_zero_size_m(self):
    with self.assertRaises(ValueError):
      bf16_bwd_gather.linear_bwd_dgrad_bf16(
          jnp.zeros((64, 8, 128), jnp.bfloat16),
          jnp.zeros((256,), jnp.int32),
          jnp.asarray(0, jnp.int32),
          jnp.zeros((4, 512, 1024), jnp.bfloat16),
          jnp.asarray([0, 0, 0, 0], jnp.int32),
          jnp.zeros((0, 1024), jnp.bfloat16),
          jnp.ones((0,), jnp.float32),
          tiles=bf16_bwd_gather.Bf16DgradTiles(tile_n=512, tile_k=1024),
      )

  @parameterized.named_parameters(
      ("unaligned_tile_and_bucket_48", 48, 48),
      ("odd_bucket_1", 256, 1),
      ("gcd_16_bucket_48", 256, 48),
      ("zero_tile_rows", 0, 32),
      ("zero_bucket_rows", 256, 0),
      ("negative_tile_rows", -32, 32),
      ("negative_bucket_rows", 256, -32),
  )
  def test_rejects_invalid_tile_and_bucket_rows(self, tile_rows, bucket_rows):
    with self.assertRaises(ValueError):
      bf16_bwd_gather.linear_bwd_dgrad_bf16(
          jnp.zeros((64, 8, 128), jnp.bfloat16),
          jnp.zeros((256,), jnp.int32),
          jnp.asarray(0, jnp.int32),
          jnp.zeros((4, 512, 1024), jnp.bfloat16),
          jnp.asarray([64, 64, 64, 64], jnp.int32),
          jnp.zeros((256, 1024), jnp.bfloat16),
          jnp.ones((256,), jnp.float32),
          tiles=bf16_bwd_gather.Bf16DgradTiles(
              tile_rows=tile_rows,
              bucket_rows=bucket_rows,
              tile_n=512,
              tile_k=1024,
          ),
      )

  def test_fill_empty_groups_and_tgmm_accum_exact(self):
    self._require_tpu()
    key = jax.random.PRNGKey(7)
    k1, k2, k3 = jax.random.split(key, 3)
    num_groups, size_k, size_n = 8, 512, 1024
    counts = jnp.asarray([256, 0, 128, 0, 256, 64, 0, 192], dtype=jnp.int32)
    size_m = int(counts.sum())
    lhs = jax.random.normal(k1, (size_m, size_k), dtype=jnp.bfloat16)
    rhs = jax.random.normal(k2, (size_m, size_n), dtype=jnp.bfloat16)
    dw0 = jax.random.normal(
        k3, (num_groups, size_k, size_n), dtype=jnp.bfloat16
    )

    tile_fn, _ = gmm_v2_swiglu._resolve_tgmm_accum_tiles(size_m, size_k, size_n)

    @jax.jit
    def _run(l, r, g, d0):
      return gmm_v2_swiglu._call_tgmm_v2_accum_f32(
          l, r, g, num_actual_groups=num_groups, dw0_bf16=d0, tile_info=tile_fn
      )

    got = _run(lhs, rhs, counts, dw0)
    self.assertEqual(got.dtype, jnp.float32)

    # Empty groups must match dw0.astype(float32) bit-for-bit.
    for g in (1, 3, 6):
      np.testing.assert_array_equal(
          np.asarray(got[g]), np.asarray(dw0[g].astype(jnp.float32))
      )
    # Non-empty groups match FP32 matmul + dw0.astype(float32).
    off = 0
    for g, c in enumerate(np.asarray(counts)):
      if c > 0:
        ref = (
            np.asarray(lhs[off : off + c], dtype=np.float32).T
            @ np.asarray(rhs[off : off + c], dtype=np.float32)
            + np.asarray(dw0[g], dtype=np.float32)
        )
        rel = np.linalg.norm(np.asarray(got[g]) - ref) / np.linalg.norm(ref)
        self.assertLess(rel, 1e-2, msg=f"group={g}")
        off += c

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

  def test_roe_repack_tokens_2d_to_3d_exact_fwd_and_bwd(self):
    self._require_tpu()
    dev = self.accelerator_device
    torch.manual_seed(99)
    x = torch.randn(512, 7168, device=dev, dtype=torch.bfloat16, requires_grad=True)
    y = ragged_gather_tc.roe_repack_tokens_2d_to_3d(x)
    self.assertEqual(tuple(y.shape), (512, 56, 128))
    torch.testing.assert_close(
        y.detach().cpu(), x.detach().cpu().reshape(512, 56, 128), rtol=0, atol=0
    )
    dy = torch.randn(512, 56, 128, device=dev, dtype=torch.bfloat16)
    (dx,) = torch.autograd.grad(y, (x,), dy)
    torch.testing.assert_close(
        dx.cpu(), dy.cpu().reshape(512, 7168), rtol=0, atol=0
    )


if __name__ == "__main__":
  absltest.main()
