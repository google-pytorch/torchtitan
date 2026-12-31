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
"""CPU unit & Pallas `InterpretParams` parity tests for `bf16_gather_gate_gmm` and `bf16_bwd_gather`."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from torchtitan.experiments.tpu.kernels import bf16_bwd_gather
from torchtitan.experiments.tpu.kernels import bf16_gather_gate_gmm
from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu


class _FakeTpuInfo:
  vmem_capacity_bytes = 64 * 1024 * 1024
  generation = 7
  num_lanes = 128

  def get_sublane_tiling(self, dtype):
    del dtype
    return 16


def _cpu_load_3d_chunk_as_2d(ref, m0: int, tm: int, tile_d0: int):
  """Bit-identical pure-slice substitute for `Ref.bitcast` under CPU interpret."""
  return ref[pl.ds(m0, tm), :, :].reshape(tm, tile_d0 * 128)


def _cpu_append_3d_chunk_cols(cols, ref, m0: int, tm: int, tile_d0: int):
  cols.append(_cpu_load_3d_chunk_as_2d(ref, m0, tm, tile_d0))


class Bf16GatherGateGmmCpuTest(parameterized.TestCase):

  def _interpret_ctx(self):
    orig_pallas_call = pl.pallas_call

    def _interp_call(*args, **kwargs):
      kwargs["interpret"] = pltpu.InterpretParams()
      return orig_pallas_call(*args, **kwargs)

    return (
        mock.patch.object(pltpu, "get_tpu_info", return_value=_FakeTpuInfo()),
        mock.patch.object(pl, "pallas_call", side_effect=_interp_call),
        mock.patch.object(
            bf16_gather_gate_gmm,
            "_append_3d_chunk_cols",
            side_effect=_cpu_append_3d_chunk_cols,
        ),
        mock.patch.object(
            bf16_bwd_gather,
            "_load_3d_chunk_as_2d",
            side_effect=_cpu_load_3d_chunk_as_2d,
        ),
    )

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
    with self.assertRaisesRegex(
        ValueError, "remat_and_x requires relayout_mode='vmem_2d'"
    ):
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
    with mock.patch.object(
        gmm_v2_swiglu.jax, "default_backend", return_value="cpu"
    ):
      self.assertFalse(
          gmm_v2_swiglu._can_use_bf16_gather_gate(x_dsv3, w13_dsv3, 65536)
      )
    with mock.patch.object(
        gmm_v2_swiglu.jax, "default_backend", return_value="tpu"
    ):
      self.assertTrue(
          gmm_v2_swiglu._can_use_bf16_gather_gate(x_dsv3, w13_dsv3, 65536)
      )
      self.assertFalse(
          gmm_v2_swiglu._can_use_bf16_gather_gate(x_dsv3, w13_dsv3, 48)
      )

  def test_gather_gate_fwd_and_remat_pallas_interpret_parity_and_nan_hygiene(self):
    p1, p2, p3, p4 = self._interpret_ctx()
    with p1, p2, p3, p4:
      x0 = jnp.zeros((64, 8, 128), dtype=jnp.bfloat16)
      t0 = jnp.zeros((128,), dtype=jnp.int32)
      w0 = jnp.zeros((4, 1024, 1024), dtype=jnp.bfloat16)
      gs0 = jnp.zeros((4,), dtype=jnp.int32)
      rs0 = jnp.ones((128,), dtype=jnp.float32)
      act0 = gmm_v2_swiglu._call_bf16_gather_gate_fwd(
          x0, t0, 0, w0, gs0, rs0, cap=128
      )
      pre0, x2d0 = gmm_v2_swiglu._call_bf16_gather_gate_remat_and_x(
          x0, t0, 0, w0, gs0, cap=128
      )
      self.assertEqual(act0.shape, (128, 512))
      self.assertEqual(pre0.shape, (128, 1024))
      self.assertEqual(x2d0.shape, (128, 1024))

      counts = np.asarray([0, 10, 10, 20, 0, 131, 7, 195], dtype=np.int32)
      total_valid = int(counts.sum())  # 373
      cap = 512
      start = 37
      d_model, f_dim = 1024, 512
      kx, kw, kt, ks = jax.random.split(jax.random.PRNGKey(17), 4)
      x_valid = jax.random.normal(
          kx, (96, d_model // 128, 128), dtype=jnp.bfloat16
      )
      x_nan = jnp.full((16, d_model // 128, 128), jnp.nan, dtype=jnp.bfloat16)
      x_all = jnp.concatenate([x_valid, x_nan], axis=0)
      tok_np = np.full((start + cap + 64,), 99, dtype=np.int32)
      tok_np[start : start + total_valid] = np.asarray(
          jax.random.randint(kt, (total_valid,), 0, 96, dtype=jnp.int32)
      )
      tok = jnp.asarray(tok_np, dtype=jnp.int32)
      rs_np = np.full((cap,), np.nan, dtype=np.float32)
      rs_np[:total_valid] = np.asarray(
          0.1 + jax.random.uniform(ks, (total_valid,), dtype=jnp.float32)
      )
      row_scale = jnp.asarray(rs_np)
      w13 = (
          jax.random.normal(kw, (8, d_model, 2 * f_dim), dtype=jnp.float32)
          * 0.05
      ).astype(jnp.bfloat16)
      gs = jnp.asarray(counts, dtype=jnp.int32)

      got_fwd = gmm_v2_swiglu._call_bf16_gather_gate_fwd(
          x_all, tok, start, w13, gs, row_scale, cap=cap
      )
      got_pre, got_x2d = gmm_v2_swiglu._call_bf16_gather_gate_remat_and_x(
          x_all, tok, start, w13, gs, cap=cap
      )
      ref_x2d = np.asarray(x_valid, dtype=np.float32).reshape(96, d_model)[
          tok_np[start : start + total_valid]
      ]
      np.testing.assert_array_equal(
          np.asarray(got_x2d[:total_valid], dtype=np.float32), ref_x2d
      )
      np.testing.assert_array_equal(
          np.asarray(got_x2d[total_valid:384], dtype=np.float32), 0.0
      )

      w_f32 = np.asarray(w13, dtype=np.float32)
      ref_pre = np.zeros((total_valid, 2 * f_dim), dtype=np.float32)
      off = 0
      for e, c in enumerate(counts):
        if c > 0:
          ref_pre[off : off + c] = ref_x2d[off : off + c] @ w_f32[e]
          off += c
      gate, up = ref_pre[:, :f_dim], ref_pre[:, f_dim:]
      ref_act = (
          (gate / (1.0 + np.exp(-gate))) * up * rs_np[:total_valid, None]
      )
      self.assertLess(
          np.linalg.norm(
              np.asarray(got_pre[:total_valid], dtype=np.float32) - ref_pre
          )
          / np.linalg.norm(ref_pre),
          5e-3,
      )
      self.assertLess(
          np.linalg.norm(
              np.asarray(got_fwd[:total_valid], dtype=np.float32) - ref_act
          )
          / np.linalg.norm(ref_act),
          5e-3,
      )

  @parameterized.named_parameters(
      ("default_tr512_br256_tn1024_pf0_stream_w", [0, 513, 0, 257, 1, 0, 512, 19], 1024, 512, 37, True, None),
      ("tiny_sub32_straddling_stream_w", [3, 5, 7, 1, 9, 4, 2, 4, 11, 6, 0, 5], 1024, 512, 19, True, 32),
      ("tiny_sub32_no_stream_w_1panel", [3, 5, 7, 1, 9, 4, 2, 4, 11, 6, 0, 5], 512, 512, 19, False, 256),
      ("all_empty_groups", [0, 0, 0, 0], 1024, 512, 0, True, None),
  )
  def test_linear_bwd_dgrad_bf16_pallas_interpret_fp32_parity(
      self, counts, d_dim, f_dim, start_offset, stream_w, tile_rows
  ):
    p1, p2, p3, p4 = self._interpret_ctx()
    with p1, p2, p3, p4:
      counts_np = np.asarray(counts, dtype=np.int32)
      num_experts = int(counts_np.shape[0])
      total_valid = int(counts_np.sum())
      cap = max(256, ((total_valid + 255) // 256) * 256)
      k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(99), 5)

      dy_valid = jax.random.normal(
          k1, (80, d_dim // 128, 128), dtype=jnp.bfloat16
      )
      dy_nan = jnp.full((16, d_dim // 128, 128), jnp.nan, dtype=jnp.bfloat16)
      dy_ag = jnp.concatenate([dy_valid, dy_nan], axis=0)

      tok_np = np.full((start_offset + cap + 128,), 85, dtype=np.int32)
      if total_valid > 0:
        tok_np[start_offset : start_offset + total_valid] = np.asarray(
            jax.random.randint(k2, (total_valid,), 0, 80, dtype=jnp.int32)
        )
      token_indices = jnp.asarray(tok_np, dtype=jnp.int32)
      w2 = (
          jax.random.normal(k3, (num_experts, f_dim, d_dim), dtype=jnp.float32)
          * 0.05
      ).astype(jnp.bfloat16)
      pa_np = np.full((cap, 2 * f_dim), np.nan, dtype=np.float32)
      rs_np = np.full((cap,), np.nan, dtype=np.float32)
      if total_valid > 0:
        pa_np[:total_valid] = np.asarray(
            jax.random.normal(k4, (total_valid, 2 * f_dim), dtype=jnp.bfloat16),
            dtype=np.float32,
        )
        rs_np[:total_valid] = np.asarray(
            0.1 + jax.random.uniform(k5, (total_valid,), dtype=jnp.float32)
        )
      pre_act = jnp.asarray(pa_np, dtype=jnp.bfloat16)
      row_scale = jnp.asarray(rs_np, dtype=jnp.float32)
      gs = jnp.asarray(counts_np, dtype=jnp.int32)

      if tile_rows is None:
        tiles = None
      else:
        tn = 512 if not stream_w else 256
        tk = min(1024, d_dim)
        tiles = bf16_bwd_gather.Bf16DgradTiles(
            tile_rows=tile_rows,
            bucket_rows=tile_rows,
            tile_n=tn,
            tile_k=tk,
            stream_w=stream_w,
        )

      dgate_up, d_rs, hidden, dout_2d = bf16_bwd_gather.linear_bwd_dgrad_bf16(
          dy_ag, token_indices, start_offset, w2, gs, pre_act, row_scale, tiles=tiles
      )
      self.assertEqual(dgate_up.shape, (cap, 2 * f_dim))
      self.assertEqual(d_rs.shape, (cap, 1))
      self.assertEqual(hidden.shape, (cap, f_dim))
      self.assertEqual(dout_2d.shape, (cap, d_dim))
      if total_valid == 0:
        return

      idx_v = tok_np[start_offset : start_offset + total_valid]
      dy_ref = np.asarray(dy_valid, dtype=np.float32).reshape(80, d_dim)[idx_v]
      pa_ref = np.asarray(pre_act[:total_valid], dtype=np.float32)
      rs_ref = rs_np[:total_valid]
      w2_ref = np.asarray(w2, dtype=np.float32)

      gate = pa_ref[:, :f_dim]
      up = pa_ref[:, f_dim:]
      sig = np.asarray(jax.lax.logistic(jnp.asarray(gate, dtype=jnp.float32)))
      silu = gate * sig
      swiglu = silu * up
      hidden_ref_bf16 = jnp.asarray(swiglu * rs_ref[:, None]).astype(
          jnp.bfloat16
      )

      d_hidden_ref = np.zeros((total_valid, f_dim), dtype=np.float32)
      off = 0
      for e, c in enumerate(counts_np):
        if c > 0:
          d_hidden_ref[off : off + c] = dy_ref[off : off + c] @ w2_ref[e].T
          off += c
      d_rs_ref = np.sum(d_hidden_ref * swiglu, axis=-1)
      d_swiglu = d_hidden_ref * rs_ref[:, None]
      d_up_bf16 = jnp.asarray(d_swiglu * silu).astype(jnp.bfloat16)
      d_gate_bf16 = jnp.asarray(
          d_swiglu * up * (sig * (1.0 + gate * (1.0 - sig)))
      ).astype(jnp.bfloat16)
      dgate_up_ref_bf16 = jnp.concatenate([d_gate_bf16, d_up_bf16], axis=-1)

      dout_got = np.asarray(dout_2d[:total_valid], dtype=np.float32)
      hidden_got = np.asarray(hidden[:total_valid], dtype=np.float32)
      d_rs_got = np.asarray(d_rs[:total_valid, 0], dtype=np.float32)
      dgu_got = np.asarray(dgate_up[:total_valid], dtype=np.float32)

      self.assertTrue(np.all(np.isfinite(dout_got)))
      self.assertTrue(np.all(np.isfinite(hidden_got)))
      self.assertTrue(np.all(np.isfinite(d_rs_got)))
      self.assertTrue(np.all(np.isfinite(dgu_got)))
      np.testing.assert_array_equal(dout_got, dy_ref)
      np.testing.assert_array_equal(
          hidden_got, np.asarray(hidden_ref_bf16, dtype=np.float32)
      )
      self.assertLess(
          np.linalg.norm(d_rs_got - d_rs_ref) / np.linalg.norm(d_rs_ref), 1e-4
      )
      self.assertLess(
          np.linalg.norm(
              dgu_got - np.asarray(dgate_up_ref_bf16, dtype=np.float32)
          )
          / np.linalg.norm(np.asarray(dgate_up_ref_bf16, dtype=np.float32)),
          3e-3,
      )


if __name__ == "__main__":
  absltest.main()
