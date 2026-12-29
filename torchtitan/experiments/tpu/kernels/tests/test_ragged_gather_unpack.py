# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""`ragged_gather_unpack_e4m3_tc` gives today's gather + unpack rows bit for bit.

Today = `ragged_gather_tc(out_2d=True)` of the packed BF16 tokens, then the
GEMM's `unpack_e4m3_rows`. On CPU the kernel runs in the Pallas TPU
interpreter against the same math in plain JAX (`jnp.take` + unpack); on TPU
against today's kernels themselves, at small and DeepSeek-V3 256-chip shapes.
Every case also checks the rows against the source e4m3 bytes, and that rows
from the count to the end of the last block are zero (later rows are
undefined, as today's).

  JAX_PLATFORMS=cpu python test_ragged_gather_unpack.py   # interpreter
  python test_ragged_gather_unpack.py                     # TPU
"""

import time

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
import torch
from torchtitan.experiments.tpu.kernels import fp8_expert_segment_matmul as fp8_esm
from torchtitan.experiments.tpu.kernels import fp8_token_rows
from torchtitan.experiments.tpu.kernels import ragged_gather_tc as rgt

_ON_TPU = jax.devices()[0].platform == "tpu"
# DeepSeek-V3 671B per rank at 256 chips, EP 16.
_G_256, _D_256, _CAP_256 = 262144, 7168, 196608


def _tokens(g: int, d: int, seed: int) -> tuple[np.ndarray, jax.Array]:
  """Random e4m3 bytes (every code but NaN), and their packed BF16 view.

  Packed with ``fp8_token_rows.pack_halves`` (the CPU twin of the EP
  all-gather's ``quantize_rows_packed``) into ``[g, d // 256, 128]``.
  """
  q = np.random.default_rng(seed).integers(0, 256, (g, d), dtype=np.uint8)
  q[(q & 0x7F) == 0x7F] = 0  # a quantized token is never NaN
  packed = fp8_token_rows.pack_halves(torch.from_numpy(q).view(torch.float8_e4m3fn))
  packed = jax.lax.bitcast_convert_type(jnp.asarray(packed.view(torch.int16).numpy()), jnp.bfloat16)
  return q, packed.reshape(g, d // 256, 128)


def _today(x_packed, idx, start, num, cap):
  """The tree's gather + unpack: kernels on TPU, the same math in JAX on CPU."""
  if _ON_TPU:
    g, dim0, dim1 = x_packed.shape
    block = rgt.safe_gather_block_size(
        hidden_dim=dim0 * dim1, itemsize=2, requested_block_size=1024, out_2d=True
    )
    rows = rgt.ragged_gather_tc(
        x_packed, idx, start=start, num_tokens=num, max_out_tokens=cap,
        block_size=min(block, cap), out_2d=True,
    )
  else:
    # Row i = x[idx[start + i]] for every i < cap - start (callers compare i < num).
    rows = jnp.take(x_packed.reshape(x_packed.shape[0], -1), jnp.roll(idx, -start), axis=0)
  return fp8_esm.unpack_e4m3_rows(rows)


def _bytes(x) -> np.ndarray:
  return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))


class RaggedGatherUnpackTest(parameterized.TestCase):

  def _check(self, g, d, cap, block, start, nums, seed=0):
    src, x_packed = _tokens(g, d, seed)
    rng = np.random.default_rng(seed + 1)
    idx = jnp.asarray(rng.integers(0, g, (cap,), dtype=np.int32))
    interpret = False if _ON_TPU else pltpu.InterpretParams()
    for num in nums:
      with self.subTest(num=num):
        got = jax.jit(
            lambda x, i, s, n: rgt.ragged_gather_unpack_e4m3_tc(
                x, i, s, n, cap, block, interpret=interpret
            )
        )(x_packed, idx, jnp.int32(start), jnp.int32(num))
        self.assertEqual(got.dtype, jnp.float8_e4m3fn)
        self.assertEqual(got.shape, (cap, d))
        got = _bytes(got)
        want = _bytes(_today(x_packed, idx, start, num, cap))[:num]
        np.testing.assert_array_equal(got[:num], want)
        np.testing.assert_array_equal(got[:num], src[np.asarray(idx)[start:start + num]])
        end = max(-(-num // block), 1) * block
        self.assertFalse(got[num:end].any(), f"rows [{num}, {end}) not zero")

  @parameterized.named_parameters(
      ("d512", 1024, 512, 512, 64, 0, (0, 1, 63, 64, 65, 300, 512)),
      ("d512_start", 1024, 512, 512, 128, 40, (1, 129, 472)),
      ("d7168", 256, 7168, 256, 32, 0, (0, 31, 33, 256)),
  )
  def test_matches_today(self, g, d, cap, block, start, nums):
    self._check(g, d, cap, block, start, nums)

  def test_block_size_256_shapes(self):
    """2048 rows (the fastest block) at the 256-chip shapes on tpu7x."""
    if not _ON_TPU or rgt.pallas_vmem.vmem_limit_bytes() != 64 * 1024 * 1024:
      self.skipTest("tpu7x VMEM budget")
    self.assertEqual(rgt.gather_unpack_block_size(_CAP_256, _D_256), 2048)

  def test_rejects_bad_block(self):
    _, x_packed = _tokens(64, 512, 0)
    idx = jnp.zeros((256,), jnp.int32)
    for block in (48, 16, 512):  # not a power of two; below the row tile; not dividing cap
      with self.subTest(block=block), self.assertRaises(ValueError):
        rgt.ragged_gather_unpack_e4m3_tc(x_packed, idx, 0, 1, 256, block)

  def test_256_shapes_device(self):
    """Real per-rank shapes on TPU, block from `gather_unpack_block_size`; prints device ms."""
    if not _ON_TPU:
      self.skipTest("needs TPU (the interpreter is too slow at these shapes)")
    block = rgt.gather_unpack_block_size(_CAP_256, _D_256)
    self._check(_G_256, _D_256, _CAP_256, block, 0, (0, 2049, 131072, _CAP_256), seed=5)
    _, x_packed = _tokens(_G_256, _D_256, 5)
    idx = jnp.asarray(np.random.default_rng(6).integers(0, _G_256, (_CAP_256,), dtype=np.int32))
    num = jnp.int32(131072)
    fns = {
        "today": jax.jit(lambda x, i, n: _today(x, i, 0, n, _CAP_256)),
        "gunpack": jax.jit(
            lambda x, i, n: rgt.ragged_gather_unpack_e4m3_tc(x, i, 0, n, _CAP_256, block)
        ),
    }
    for name, fn in fns.items():
      jax.block_until_ready(fn(x_packed, idx, num))
      t0 = time.perf_counter()
      for _ in range(10):
        out = fn(x_packed, idx, num)
      jax.block_until_ready(out)
      print(f"GUNPACK_MS {name} {(time.perf_counter() - t0) / 10 * 1e3:.3f} "
            f"(num 131072, block {block}, {jax.devices()[0].device_kind})", flush=True)


if __name__ == "__main__":
  absltest.main()
