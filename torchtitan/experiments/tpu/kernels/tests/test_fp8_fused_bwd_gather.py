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

"""The fused dY row gather in the FP8 W2 backward (`fp8_swiglu_combine_pallas_2d(fused_bwd_gather=True)`,
`linear_bwd_gather`, from Lineage's gmmv2/linear_bwd_split.py) against the separate gather + W2 / SwiGLU backward.

The forward is unchanged (y bitwise equal). The fused backward quantizes dY per 256-row tile instead of per row / per
column, so both backwards' gradients are compared to an FP32 autograd reference of the same BF16 inputs: the fused errors
must stay within 1.25x the separate-gather ones (both are dominated by e5m2 rounding, ~2^-3 per element). Own file:
test_fp8_fused_combine.py compares gradient rows past the routed count, which are undefined and depend on what ran
earlier in the process.
"""

from absl.testing import absltest
import torch
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.kernels import fp8_expert_segment_matmul as fp8_esm
from torchtitan.experiments.tpu.kernels import ragged_gather_tc
from torchtitan.experiments.tpu.testing import base_device_test

_TILING = (128, 0, 0)
# The fused backward changes only the e5m2 scale granularity of dY; its gradient error vs FP32 matches the separate
# gather's (measured at DeepSeek-V3 shapes: 5.92e-2 vs 5.91e-2). 1.25x leaves room for rounding noise at test shapes.
_BWD_GATHER_ERR_RATIO = 1.25


class Fp8FusedBwdGatherTest(base_device_test.BaseAcceleratorDeviceTest):

  def test_fused_bwd_gather_matches_separate_gather(self):
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("Pallas kernels require TPU.")
    dev = self.accelerator_device
    torch.manual_seed(12)
    num_experts, ep_size, top_k = 16, 2, 4
    num_out_tokens, d_dim, f_dim, cap = 640, 1024, 256, 2048
    block = 128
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
    group_sizes, token_ids, _, start_count, _, tokens, _ = routing
    local = num_experts // ep_size
    gate_up = torch.randn(cap, 2 * f_dim, device=dev, dtype=torch.bfloat16)
    row_scale = 0.1 + torch.rand(cap, device=dev, dtype=torch.float32)
    # Per-column W2 and per-token dY magnitudes, so the folded scales matter.
    col = torch.exp(0.3 * torch.randn(1, 1, d_dim))
    w2 = (torch.randn(local, f_dim, d_dim) * 0.05 * col).to(torch.bfloat16).to(dev)
    w2_q, w2_scale = fp8_esm.prequantize_weight_shard(w2, lambda t: t)
    tok_mag = torch.exp(0.5 * torch.randn(num_out_tokens, 1, 1))
    grad_out = (torch.randn(num_out_tokens, d_dim // 128, 128) * tok_mag).to(torch.bfloat16).to(dev)

    def run(fused_bwd_gather: bool):
      g, s, w = (t.detach().requires_grad_(True) for t in (gate_up, row_scale, w2))
      y = fp8_esm.fp8_swiglu_combine_pallas_2d(
          g, w, group_sizes, s, w2_q, w2_scale, token_ids, start_count, tokens,
          num_out_tokens=num_out_tokens, gather_block_size=block, dlhs_tiling=_TILING,
          drhs_tiling=_TILING, use_gmm_v2=True, fused_bwd_gather=fused_bwd_gather,
      )
      grads = torch.autograd.grad(y, (g, s, w), grad_out)
      return y.cpu(), [t.cpu() for t in grads]

    sizes = group_sizes.cpu().tolist()
    count = sum(sizes)
    start = int(start_count.cpu()[0])
    row_tokens = token_ids.cpu()[start:start + count].long()

    def reference():
      # FP32 autograd of the same BF16 inputs: SwiGLU * s, W2 per expert, top-k sum per token.
      g = gate_up.cpu()[:count].float().requires_grad_(True)
      s = row_scale.cpu()[:count].clone().requires_grad_(True)
      w = w2.cpu().float().requires_grad_(True)
      gate, up = g.chunk(2, dim=1)
      h = torch.nn.functional.silu(gate) * up * s[:, None]
      rows = torch.cat([hh @ w[e] for e, hh in enumerate(h.split(sizes))])
      y = torch.zeros(num_out_tokens, d_dim).index_add(0, row_tokens, rows)
      return torch.autograd.grad(y, (g, s, w), grad_out.cpu().float().reshape(num_out_tokens, d_dim))

    y, grads = run(fused_bwd_gather=True)
    want_y, want_grads = run(fused_bwd_gather=False)
    torch.testing.assert_close(y, want_y, rtol=0, atol=0)  # same forward
    ref = reference()
    rel = lambda t, r: float((t.double() - r.double()).norm() / r.double().norm())
    for name, got, want, r in zip(("d_gate_up", "d_row_scale", "dW2"), grads, want_grads, ref):
      if name != "dW2":  # rows past the routed count are undefined
        got, want = got[:count], want[:count]
      self.assertTrue(bool(torch.isfinite(got.float()).all()), name)
      e_got, e_want = rel(got, r), rel(want, r)
      self.assertLessEqual(
          e_got, _BWD_GATHER_ERR_RATIO * e_want, f"{name}: fused {e_got:.3e} vs separate {e_want:.3e}"
      )


if __name__ == "__main__":
  absltest.main()
