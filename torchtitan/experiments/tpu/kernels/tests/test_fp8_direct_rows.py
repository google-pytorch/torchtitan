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

"""The FP8 W1/W3 GEMM fed the all-gathered e4m3 bytes matches the dequantize path (GMM v1 and v2)."""

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torchtitan.experiments.tpu.components import token_dispatcher
from torchtitan.experiments.tpu.kernels import fp8_expert_segment_matmul as fp8_esm
from torchtitan.experiments.tpu.kernels import fp8_token_rows
from torchtitan.experiments.tpu.testing import base_device_test

_TILING = (128, 0, 0)
_TILINGS = dict(fwd_tiling=_TILING, dlhs_tiling=_TILING, drhs_tiling=_TILING)
_GROUP_SIZES = (0, 103, 17, 136, 0, 256)
_TAIL = 256  # Stale EP receive-buffer rows past the groups.


class Fp8DirectRowsTest(base_device_test.BaseAcceleratorDeviceTest, parameterized.TestCase):

  def _rows(self, k: int) -> torch.Tensor:
    """Routed rows with spread row magnitudes, an all-zero row and a tiny row."""
    torch.manual_seed(0)
    m = sum(_GROUP_SIZES) + _TAIL
    rows = torch.randn(m, k) * torch.exp(torch.randn(m, 1) * 3)
    rows[5] = 0.0
    rows[6] *= 1e-30
    return rows.to(torch.bfloat16)

  @parameterized.named_parameters(("gmm_v1", False), ("gmm_v2", True))
  def test_direct_matches_dequantize_then_quantize(self, use_gmm_v2):
    k, n = 512, 256
    dev = self.accelerator_device
    x = self._rows(k).to(dev)
    sizes = torch.tensor(_GROUP_SIZES, dtype=torch.int32, device=dev)
    count = sum(_GROUP_SIZES)
    torch.manual_seed(1)
    a = (torch.randn(len(_GROUP_SIZES), k, n) * 0.05).to(torch.bfloat16).to(dev)
    b = a.flip(0) * 0.5
    dout = torch.randn(x.shape[0], 2 * n, dtype=torch.bfloat16).to(dev)
    # What the token all-gather carries, and what today's experts receive.
    packed, scale = fp8_token_rows.quantize_rows_packed(
        x, fp8_token_rows.FP8_CODE[torch.float8_e4m3fn]
    )
    deq = token_dispatcher._dequantize_rows(packed, scale, torch.float8_e4m3fn, torch.bfloat16)
    q13, s13 = fp8_esm.prequantize_weight_shard(torch.cat([a, b], dim=-1), lambda t: t)

    def run(direct: bool):
      lhs, wa, wb = (t.detach().requires_grad_(True) for t in (deq, a, b))
      out = fp8_esm.fp8_paired_segment_matmul_pallas_2d(
          lhs, wa, wb, sizes, split=False, rhs_q=q13, rhs_scale=s13, use_gmm_v2=use_gmm_v2,
          lhs_rows=(packed, scale.reshape(-1, 1)) if direct else None, **_TILINGS,
      )
      grads = torch.autograd.grad(out, (lhs, wa, wb), dout)
      return out.cpu(), [g.cpu() for g in grads]

    out, (dx, da, db) = run(direct=True)
    want, (want_dx, want_da, want_db) = run(direct=False)
    exact = dict(rtol=0, atol=0)
    torch.testing.assert_close(out[:count], want[:count], **exact)
    torch.testing.assert_close(dx[:count], want_dx[:count], **exact)
    torch.testing.assert_close(da, want_da, **exact)
    torch.testing.assert_close(db, want_db, **exact)


if __name__ == "__main__":
  absltest.main()
