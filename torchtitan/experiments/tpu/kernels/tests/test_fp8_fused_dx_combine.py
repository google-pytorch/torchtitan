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

"""The fused W1/W3 dX combine matches the dX GEMM + RoE sort-gather backward.

Reference: dX rows = dG @ W13^T, then the sort-gather's backward (repack + gather-reduce, FP32 top-k sum) to token order.
Fused: one linear_combine_fwd on dG and W13^T, each top-k add rounded to BF16. The forward and dW are the same code,
so gate_up, dW1 and dW3 must match exactly; dX is compared to an FP32 sum of the same BF16 dX rows (fused within 2x of
the unfused error).
"""

from absl.testing import absltest
import torch
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.kernels import fp8_expert_segment_matmul as fp8_esm
from torchtitan.experiments.tpu.kernels import fp8_token_rows
from torchtitan.experiments.tpu.kernels import ragged_gather_tc
from torchtitan.experiments.tpu.testing import base_device_test

_TILING = (128, 0, 0)


class Fp8FusedDxCombineTest(base_device_test.BaseAcceleratorDeviceTest):

  def test_fused_dx_combine_matches_gemm_then_reduce(self):
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("Pallas kernels require TPU.")
    dev = self.accelerator_device
    torch.manual_seed(17)
    num_experts, ep_size, top_k = 16, 2, 4
    # D = 7168 (DeepSeek-V3): the dX combine's tile_n (3584) must divide it.
    num_tokens, d_dim, f_dim, cap = 640, 7168, 256, 2048
    block = 128
    ids = torch.rand(num_tokens, num_experts).argsort(dim=1)[:, :top_k]
    routing = ragged_gather_tc.roe_compute_routing(
        ids.reshape(-1).to(dev, torch.int32),
        torch.zeros((1,), device=dev, dtype=torch.int32),
        num_experts=num_experts, ep_size=ep_size, top_k=top_k,
        num_out_tokens=num_tokens, cap=cap, reduce_block_size=block,
    )
    group_sizes, token_ids, _, start_count, src_rows, tokens, blocks = routing
    local = num_experts // ep_size
    scale = 224.0 / torch.finfo(torch.float8_e4m3fn).max
    x = torch.randn(num_tokens, d_dim // 128, 128)
    x_q = (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    x_tok = (x_q.float() * scale).to(torch.bfloat16).to(dev)
    # The all-gathered token rows: the e4m3 bytes packed as BF16, 128 lanes.
    x_packed = fp8_token_rows.pack_halves(x_q.reshape(num_tokens, d_dim))
    x_packed = x_packed.reshape(num_tokens, -1, 128).to(dev)
    gather = lambda t: ragged_gather_tc.roe_sort_gather(
        t, token_ids, start_count, src_rows, tokens, blocks, cap=cap,
        top_k=top_k, gather_block_size=block, reduce_block_size=block,
    )
    with torch.no_grad():
      q_rows = gather(x_packed)
    s_rows = torch.full((cap, 1), scale, device=dev, dtype=torch.float32)
    w1 = (torch.randn(local, d_dim, f_dim) * 0.02).to(torch.bfloat16).to(dev)
    w3 = (torch.randn(local, d_dim, f_dim) * 0.02).to(torch.bfloat16).to(dev)
    w13_q, w13_s = fp8_esm.prequantize_weight_shard(torch.cat([w1, w3], dim=2), lambda t: t)
    grad_out = torch.randn(cap, 2 * f_dim, device=dev, dtype=torch.bfloat16)
    tl = dict(fwd_tiling=_TILING, dlhs_tiling=_TILING, drhs_tiling=_TILING, use_gmm_v2=True)

    def run(fused: bool):
      xt, a, b = (t.detach().requires_grad_(True) for t in (x_tok, w1, w3))
      if fused:
        gate_up = fp8_esm.fp8_paired_direct_dxc_pallas_2d(
            xt, (q_rows, s_rows), a, b, w13_q, w13_s, group_sizes, token_ids,
            start_count, tokens, **tl,
        )
        rows = None
      else:
        rows = gather(xt).reshape(cap, d_dim)
        rows.retain_grad()
        gate_up = fp8_esm.fp8_paired_segment_matmul_pallas_2d(
            rows, a, b, group_sizes, split=False, rhs_q=w13_q, rhs_scale=w13_s,
            lhs_rows=(q_rows, s_rows), **tl,
        )
      gate_up.backward(grad_out)
      return gate_up.cpu(), xt.grad.float().cpu(), a.grad.cpu(), b.grad.cpu(), rows

    gu, dx, da, db, _ = run(fused=True)
    want_gu, want_dx, want_da, want_db, rows = run(fused=False)
    with torch.no_grad():
      ref = ragged_gather_tc.roe_unsort_reduce(
          rows.grad.float(), token_ids, start_count, src_rows, tokens, blocks,
          num_out_tokens=num_tokens, top_k=top_k, gather_block_size=block,
          reduce_block_size=block, out_3d=True,
      ).cpu().double()
    self.assertEqual(ref.dtype, torch.float64)
    rel = lambda t: float((t.double() - ref).norm() / ref.norm())
    print(f"DXC dX rel vs fp32 ref: fused {rel(dx):.3e} unfused {rel(want_dx):.3e}")
    print(f"DXC gate_up bitwise {torch.equal(gu, want_gu)} dW1 {torch.equal(da, want_da)} dW3 {torch.equal(db, want_db)}")
    self.assertLessEqual(rel(dx), 2 * rel(want_dx) + 1e-6, f"fused {rel(dx):.3e} vs unfused {rel(want_dx):.3e}")
    torch.testing.assert_close(gu, want_gu, rtol=0, atol=0)
    torch.testing.assert_close(da, want_da, rtol=0, atol=0)
    torch.testing.assert_close(db, want_db, rtol=0, atol=0)


if __name__ == "__main__":
  absltest.main()
