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

"""``fp8_token_rows.token_rows_quantize`` vs the token quantize it replaces.

Interpret mode (CPU) against the same ops compiled by XLA; on TPU, the kernel
op against ``quantize_rows`` + pad.
"""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn.functional as F
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.kernels import fp8_token_rows
from torchtitan.experiments.tpu.testing import base_device_test

_E4M3, _E5M2 = torch.float8_e4m3fn, torch.float8_e5m2


def _tokens(shape) -> torch.Tensor:
  """BF16 rows over many magnitudes, plus a zero row and a tiny row."""
  gen = torch.Generator().manual_seed(0)
  x = torch.randn(shape, generator=gen)
  x *= torch.logspace(-3, 3, shape[0]).reshape(-1, *([1] * (len(shape) - 1)))
  x[0] = 0
  x[1] = 1e-30
  return x.to(torch.bfloat16)


def _to_jax(x: torch.Tensor) -> jax.Array:
  return jnp.asarray(x.view(torch.int16).numpy()).view(jnp.bfloat16)


def _bytes(x: jax.Array) -> np.ndarray:
  return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))


def _reference(x: torch.Tensor, fp8_dtype: torch.dtype, pad_to: int):
  """The torch_tpu path today (TPU tensors)."""
  q, scale = fp8_token_rows.quantize_rows(x, fp8_dtype)
  pad = -q.shape[1] % pad_to if q.dim() == 3 else 0
  return F.pad(q.view(torch.uint8), (0, 0, 0, pad)).view(fp8_dtype), scale


def _xla_reference(x: jax.Array, qd: jnp.dtype, pad_to: int):
  """The same ops in JAX, compiled by XLA as on TPU (``amax / fmax`` becomes
  a product with the reciprocal, unlike the torch CPU twins' division)."""
  fmax = float(jnp.finfo(qd).max)
  xf = x.astype(jnp.float32)
  amax = jnp.max(jnp.abs(xf), axis=tuple(range(1, x.ndim)), keepdims=True)
  scale = jnp.maximum(amax / fmax, jnp.finfo(jnp.float32).tiny)
  q = (xf / scale).astype(qd)
  if x.ndim == 3:
    q = jnp.pad(q, ((0, 0), (0, -x.shape[1] % pad_to), (0, 0)))
  return q, scale


class TokenRowsQuantizeInterpretTest(parameterized.TestCase):

  # 300 rows: not a multiple of the 64-token tile. e4m3 tokens go unpadded;
  # e5m2 dY rows pad dim 1 to 32 (``_ep_all_gather_e5m2_rows``).
  @parameterized.parameters(
      ((300, 56, 128), jnp.float8_e4m3fn, 1),
      ((300, 7168), jnp.float8_e4m3fn, 1),
      ((300, 56, 128), jnp.float8_e5m2, 32),
      ((300, 7168), jnp.float8_e5m2, 32),
  )
  def test_matches_xla_quantize(self, shape, qd, pad_to):
    x = _to_jax(_tokens(shape))
    want_q, want_scale = jax.jit(_xla_reference, static_argnums=(1, 2))(
        x, qd, pad_to)
    q, scale = fp8_token_rows.token_rows_quantize(
        x, qd, pad_to=pad_to, interpret=True)
    self.assertEqual(q.shape, want_q.shape)
    self.assertEqual(scale.shape, want_scale.shape)
    np.testing.assert_array_equal(np.asarray(scale), np.asarray(want_scale))
    np.testing.assert_array_equal(_bytes(q), _bytes(want_q))


class TokenRowsQuantizeDeviceTest(base_device_test.BaseAcceleratorDeviceTest):

  def test_kernel_op_matches_xla_quantize(self):
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("The kernel op runs on TPU.")
    x = _tokens((1000, 56, 128)).to(self.accelerator_device)
    for fp8_dtype, pad_to in ((_E4M3, 1), (_E5M2, 32)):
      got = fp8_token_rows.quantize_rows_kernel(
          x, fp8_token_rows.FP8_CODE[fp8_dtype], pad_to
      )
      want = _reference(x, fp8_dtype, pad_to)
      for g, w in zip(got, want):
        self.assertTrue(torch.equal(_bytes_t(g), _bytes_t(w)))


def _bytes_t(x: torch.Tensor) -> torch.Tensor:
  return x.cpu().contiguous().view(torch.uint8)


if __name__ == "__main__":
  absltest.main()
