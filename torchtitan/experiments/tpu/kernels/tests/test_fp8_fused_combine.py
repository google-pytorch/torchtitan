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

"""The fused FP8 W2 + RoE combine matches W2 then `roe_unsort_reduce`.

The fused kernel rounds y to BF16 after each top-k add, the unfused reduce once, so y is compared to an FP32 sum of
the same BF16 W2 rows: the fused error must stay within 2x the unfused one. The backward is the same code, so the
gradients must match exactly.
"""

from absl.testing import absltest
import torch
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.kernels import fp8_expert_segment_matmul as fp8_esm
from torchtitan.experiments.tpu.kernels import ragged_gather_tc
from torchtitan.experiments.tpu.testing import base_device_test

_TILING = (128, 0, 0)


class Fp8FusedCombineTest(base_device_test.BaseAcceleratorDeviceTest):

  def test_fused_combine_matches_w2_then_unsort_reduce(self):
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("Pallas kernels require TPU.")
    dev = self.accelerator_device
    torch.manual_seed(11)
    num_experts, ep_size, top_k = 16, 2, 4
    num_out_tokens, d_dim, f_dim, cap = 640, 1024, 256, 2048
    block = 128
    # A token picks distinct experts (top-k), as the combine kernel requires.
    ids_flat_M = torch.rand(num_out_tokens, num_experts).argsort(dim=1)[:, :top_k]
    ids_flat_M = ids_flat_M.reshape(-1).to(dev, torch.int32)
    routing = ragged_gather_tc.roe_compute_routing(
        ids_flat_M,
        torch.zeros((1,), device=dev, dtype=torch.int32),
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=num_out_tokens,
        cap=cap,
        reduce_block_size=block,
    )
    group_sizes, token_ids, _, start_count, src_rows, tokens, blocks = routing
    local = num_experts // ep_size
    gate_up = torch.randn(cap, 2 * f_dim, device=dev, dtype=torch.bfloat16)
    row_scale = 0.1 + torch.rand(cap, device=dev, dtype=torch.float32)
    w2 = (torch.randn(local, f_dim, d_dim) * 0.05).to(torch.bfloat16).to(dev)
    w2_q, w2_scale = fp8_esm.prequantize_weight_shard(w2, lambda t: t)
    grad_out = torch.randn(
        num_out_tokens, d_dim // 128, 128, device=dev, dtype=torch.bfloat16
    )

    def run(fused: bool):
      g, s, w = (t.detach().requires_grad_(True) for t in (gate_up, row_scale, w2))
      kw = dict(dlhs_tiling=_TILING, drhs_tiling=_TILING, use_gmm_v2=True)
      if fused:
        y = fp8_esm.fp8_swiglu_combine_pallas_2d(
            g, w, group_sizes, s, w2_q, w2_scale, token_ids, start_count, tokens,
            num_out_tokens=num_out_tokens, gather_block_size=block, **kw,
        )
      else:
        rows = fp8_esm.fp8_swiglu_segment_matmul_pallas_2d(
            g, w, group_sizes, fwd_tiling=_TILING, rhs_q=w2_q,
            rhs_scale=w2_scale, row_scale=s, **kw,
        )
        y = ragged_gather_tc.roe_unsort_reduce(
            rows, token_ids, start_count, src_rows, tokens, blocks,
            num_out_tokens=num_out_tokens, top_k=top_k,
            gather_block_size=block, reduce_block_size=block, out_3d=True,
        )
      grads = torch.autograd.grad(y, (g, s, w), grad_out)
      return y.cpu(), [t.cpu() for t in grads]

    def reference():
      # The same BF16 W2 rows, summed per token in FP32 (rounded once, at the end of the compare).
      with torch.no_grad():
        rows = fp8_esm.fp8_swiglu_segment_matmul_pallas_2d(
            gate_up, w2, group_sizes, fwd_tiling=_TILING, rhs_q=w2_q,
            rhs_scale=w2_scale, row_scale=row_scale, dlhs_tiling=_TILING,
            drhs_tiling=_TILING, use_gmm_v2=True,
        )
        return ragged_gather_tc.roe_unsort_reduce(
            rows.float(), token_ids, start_count, src_rows, tokens, blocks,
            num_out_tokens=num_out_tokens, top_k=top_k,
            gather_block_size=block, reduce_block_size=block, out_3d=True,
        ).cpu()

    y, grads = run(fused=True)
    want_y, want_grads = run(fused=False)
    ref = reference()
    self.assertEqual(ref.dtype, torch.float32)  # an FP32 sum, not a second BF16 path
    ref = ref.double()
    rel = lambda t: float((t.double() - ref).norm() / ref.norm())
    self.assertLessEqual(rel(y), 2 * rel(want_y), f"fused {rel(y):.3e} vs unfused {rel(want_y):.3e}")
    # The backward is the same gather and the same W2 / SwiGLU backward op.
    for got, want in zip(grads, want_grads):
      torch.testing.assert_close(got, want, rtol=0, atol=0)


if __name__ == "__main__":
  absltest.main()
