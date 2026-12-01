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

"""``roe_expert_block`` against the 2D path, forward and every gradient.

The 2D path is the Ring-of-Experts dispatch and combine with the experts in
between: ``roe_sort_gather``, the paired W1/W3 grouped matmul, SwiGLU x row
weight, the W2 grouped matmul and ``roe_unsort_reduce``, with the routing
weights gathered by ``roe_gather_row_scales``. It runs eagerly here, op by op,
so its SwiGLU keeps every bf16 rounding: the block runs with
``per_op_rounding`` to match (the kernel tests check both rounding modes
against XLA's compiled SwiGLU).
"""

from absl.testing import absltest
from absl.testing import parameterized
import torch
import torch.nn.functional as F
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.kernels import ragged_gather_tc as rgt
from torchtitan.experiments.tpu.kernels.expert_segment_matmul import (
    segment_matmul_pallas_2d,
)
from torchtitan.experiments.tpu.kernels.paired_segment_matmul import (
    paired_segment_matmul_pallas_2d,
)
from torchtitan.experiments.tpu.kernels.roe_expert_block import roe_expert_block
from torchtitan.experiments.tpu.testing import base_device_test

_NUM_EXPERTS, _EP_SIZE, _TOP_K = 32, 4, 4
_G, _D, _F = 1024, 1024, 256
_CAP = _G * _TOP_K
_TILE_M = 256


class RoeExpertBlockTest(base_device_test.BaseAcceleratorDeviceTest):

  def _routing(self, skewed: bool):
    dev = self.accelerator_device
    gen = torch.Generator().manual_seed(11)
    if skewed:
      # Most routes on a few experts; some of this rank's experts get none.
      probs = torch.rand(_NUM_EXPERTS, generator=gen) ** 4
      probs[1:8:3] = 0.0
    else:
      probs = torch.ones(_NUM_EXPERTS)
    ids = torch.multinomial(
        probs.expand(_G, -1), _TOP_K, replacement=False, generator=gen
    ).to(torch.int32)
    tables = rgt.roe_compute_routing(
        ids.reshape(-1).to(dev),
        torch.zeros((1,), dtype=torch.int32, device=dev),
        num_experts=_NUM_EXPERTS,
        ep_size=_EP_SIZE,
        top_k=_TOP_K,
        num_out_tokens=_G,
        cap=_CAP,
        reduce_block_size=self._reduce_block,
    )
    return tables

  @property
  def _reduce_block(self) -> int:
    return rgt.safe_reduce_block_size(
        hidden_dim=_D, itemsize=2, top_k=_TOP_K, requested_block_size=896
    )

  @parameterized.parameters(False, True)
  def test_matches_2d_path_bit_exactly(self, skewed):
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("Runs the TPU kernels.")
    dev = self.accelerator_device
    (
        group_sizes,
        token_ids_sorted_M,
        window_slot_order_cap,
        start_count_2,
        src_rows,
        tokens,
        blocks,
    ) = self._routing(skewed)
    routing = (token_ids_sorted_M, start_count_2, src_rows, tokens, blocks)
    gen = torch.Generator().manual_seed(5)
    bf16 = torch.bfloat16
    local_e = _NUM_EXPERTS // _EP_SIZE

    def rand(*shape, scale=1.0, dtype=bf16):
      return (torch.randn(*shape, generator=gen) * scale).to(dtype).to(dev)

    x = rand(_G, _D, scale=0.5)
    scores = (0.1 + torch.rand(_G * _TOP_K, generator=gen)).to(dev)
    w1 = rand(local_e, _D, _F, scale=_D**-0.5)
    w3 = rand(local_e, _D, _F, scale=_D**-0.5)
    w2 = rand(local_e, _F, _D, scale=_F**-0.5)
    grad_out = rand(_G, _D // 128, 128, scale=0.5)
    gather_block = min(
        rgt.safe_gather_block_size(
            hidden_dim=_D, itemsize=2, requested_block_size=1024, out_2d=True
        ),
        _CAP,
    )

    def run(fused: bool):
      x_in = x.clone().reshape(_G, _D // 128, 128).requires_grad_(True)
      s_in = scores.clone().requires_grad_(True)
      w_in = [w.clone().requires_grad_(True) for w in (w1, w2, w3)]
      row_scale = rgt.roe_gather_row_scales(
          s_in, window_slot_order_cap, start_count_2
      )
      if fused:
        partial = roe_expert_block(
            x_in, *routing, group_sizes, *w_in, row_scale, cap=_CAP,
            top_k=_TOP_K, reduce_block_size=self._reduce_block,
            tile_m=_TILE_M, w13_tgmm_tile_m=_TILE_M, w13_tgmm_tile_k=1024,
            w2_tgmm_tile_m=_TILE_M, per_op_rounding=True,
        )
      else:
        rows = rgt.roe_sort_gather(
            x_in, *routing, cap=_CAP, top_k=_TOP_K,
            gather_block_size=gather_block,
            reduce_block_size=self._reduce_block,
        )
        gate, up = paired_segment_matmul_pallas_2d(
            rows, w_in[0], w_in[2], group_sizes, tile_m=_TILE_M,
            tgmm_tile_m=_TILE_M, tgmm_tile_k=1024,
        )
        hidden = F.silu(gate) * up
        hidden = (hidden.float() * row_scale.reshape(-1, 1)).to(bf16)
        out = segment_matmul_pallas_2d(
            hidden, w_in[1], group_sizes, tile_m=_TILE_M,
            tgmm_tiling=(_TILE_M, 0, 0),
        )
        partial = rgt.roe_unsort_reduce(
            out, *routing, num_out_tokens=_G, top_k=_TOP_K,
            gather_block_size=gather_block,
            reduce_block_size=self._reduce_block, out_3d=True,
        )
      partial.backward(grad_out)
      return dict(
          partial=partial.detach(),
          dx=x_in.grad,
          dscores=s_in.grad,
          dw1=w_in[0].grad,
          dw2=w_in[1].grad,
          dw3=w_in[2].grad,
      )

    want = run(fused=False)
    got = run(fused=True)
    self.assertEqual(got["partial"].shape, (_G, _D // 128, 128))
    for name in want:
      with self.subTest(name):
        a, b = got[name].cpu().float(), want[name].cpu().float()
        bad = int((a != b).sum())
        self.assertEqual(
            bad, 0,
            f"{name}: {bad} of {a.numel()} differ, max abs diff"
            f" {float((a - b).abs().max())}",
        )


if __name__ == "__main__":
  absltest.main()
