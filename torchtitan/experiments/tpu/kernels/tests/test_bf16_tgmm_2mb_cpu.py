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
"""CPU Pallas InterpretParams() parity & tile tests for `bf16_tgmm_2mb_f32`."""

from __future__ import annotations

import unittest

import jax.numpy as jnp
import numpy as np

from torchtitan.experiments.tpu.kernels.bf16_tgmm_2mb import (
    bf16_tgmm_2mb_f32,
    resolve_bf16_tgmm_2mb_tiles,
)


def _ref_tgmm_2mb_f32(
    l0: np.ndarray,
    r0: np.ndarray,
    gs0: list[int],
    l1: np.ndarray,
    r1: np.ndarray,
    gs1: list[int],
) -> np.ndarray:
  num_experts = len(gs0)
  out = np.zeros((num_experts, l0.shape[1], r0.shape[1]), dtype=np.float32)
  o0 = o1 = 0
  for e in range(num_experts):
    c0, c1 = int(gs0[e]), int(gs1[e])
    if c0 > 0:
      out[e] += (
          l0[o0 : o0 + c0].astype(np.float32).T
          @ r0[o0 : o0 + c0].astype(np.float32)
      )
    if c1 > 0:
      out[e] += (
          l1[o1 : o1 + c1].astype(np.float32).T
          @ r1[o1 : o1 + c1].astype(np.float32)
      )
    o0 += c0
    o1 += c1
  return out


class Bf16Tgmm2MbCpuTest(unittest.TestCase):

  def test_resolve_dsv3_671b_tiles_preserve_full_tn_within_vmem(self):
    self.assertEqual(
        resolve_bf16_tgmm_2mb_tiles(65536, 7168, 4096), (512, 1024, 4096, 256)
    )
    self.assertEqual(
        resolve_bf16_tgmm_2mb_tiles(65536, 2048, 7168), (768, 1024, 3584, 256)
    )

  def test_input_validation(self):
    l0 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
    r0 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
    gs = jnp.zeros((4,), dtype=jnp.int32)
    with self.assertRaises(ValueError):
      bf16_tgmm_2mb_f32(
          l0.astype(jnp.float32), r0, gs, l0, r0, gs, interpret=True
      )
    with self.assertRaises(ValueError):
      bf16_tgmm_2mb_f32(
          l0, r0, gs, jnp.zeros((32, 128), jnp.bfloat16), r0, gs, interpret=True
      )

  def test_pallas_interpret_fp32_parity_and_nan_tail_hygiene(self):
    rng = np.random.default_rng(20261231)
    cases = [
        (
            "mixed_empty_unaligned_multi",
            256,
            256,
            384,
            64,
            128,
            128,
            32,
            [19, 0, 77, 0, 5, 100, 16, 0],
            [0, 0, 41, 33, 0, 88, 1, 0],
        ),
        (
            "all_empty_groups",
            128,
            128,
            256,
            32,
            128,
            128,
            16,
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ),
        (
            "single_mb_only_and_subtiled_n",
            192,
            256,
            512,
            64,
            256,
            512,
            32,
            [150, 0, 0, 17],
            [0, 99, 0, 0],
        ),
    ]
    for name, m, k, n, tm, tk, tn, bm, gs0, gs1 in cases:
      with self.subTest(case=name):
        l0 = rng.standard_normal((m, k)).astype(np.float32)
        r0 = rng.standard_normal((m, n)).astype(np.float32)
        l1 = rng.standard_normal((m, k)).astype(np.float32)
        r1 = rng.standard_normal((m, n)).astype(np.float32)
        s0, s1 = sum(gs0), sum(gs1)
        l0[s0:] = np.nan
        r0[s0:] = np.nan
        l1[s1:] = np.nan
        r1[s1:] = np.nan

        l0_j = jnp.asarray(l0, dtype=jnp.bfloat16)
        r0_j = jnp.asarray(r0, dtype=jnp.bfloat16)
        l1_j = jnp.asarray(l1, dtype=jnp.bfloat16)
        r1_j = jnp.asarray(r1, dtype=jnp.bfloat16)
        got = np.asarray(
            bf16_tgmm_2mb_f32(
                l0_j,
                r0_j,
                jnp.asarray(gs0, dtype=jnp.int32),
                l1_j,
                r1_j,
                jnp.asarray(gs1, dtype=jnp.int32),
                tile_m=tm,
                tile_k=tk,
                tile_n=tn,
                bucket_m=bm,
                interpret=True,
            )
        )
        ref = _ref_tgmm_2mb_f32(
            np.asarray(l0_j),
            np.asarray(r0_j),
            gs0,
            np.asarray(l1_j),
            np.asarray(r1_j),
            gs1,
        )
        self.assertEqual(got.dtype, np.float32)
        self.assertFalse(np.isnan(got).any())
        denom = max(float(np.max(np.abs(ref))), 1.0)
        self.assertLess(float(np.max(np.abs(got - ref))) / denom, 1e-5)


if __name__ == "__main__":
  unittest.main()
