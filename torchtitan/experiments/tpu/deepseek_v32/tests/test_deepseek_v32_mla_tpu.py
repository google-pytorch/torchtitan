"""DeepSeek-V3.2 ``sparse_attention="mla"`` vs ``"reference"`` on TPU.

The MLA Splash kernel runs compiled only (the torch op does not take Pallas
interpret mode), so this is a device test, run as the other kernel device
tests are: ``python -m <this module>`` on a TPU host.
"""

import copy
import dataclasses

from absl.testing import absltest
import torch
import torchtitan.experiments.tpu.deepseek_v3 as deepseek_v3_tpu
import torchtitan.experiments.tpu.deepseek_v32 as deepseek_v32_tpu
from torchtitan.experiments.tpu.testing import base_device_test

# The MLA Splash kernel vs the reference attention, both f32 on TPU. Measured on
# v6e: worst 5.5e-3 (wkv_a grad) at the default (bf16-pass) matmul precision,
# 4.9e-3 at "highest", so the kernel's own bf16 math dominates; 2e-2 leaves
# 3.6x headroom.
_TOLERANCE = 2e-2


def _build(config):
  module = config.build()
  module.init_states(buffer_device=torch.device("cpu"))
  return module


class DeepSeekV32MlaKernelTest(base_device_test.BaseAcceleratorDeviceTest):
  """``sparse_attention="mla"`` gives the ``"reference"`` path's output and grads."""

  def test_mla_matches_reference(self):
    device = self.accelerator_device
    if device.type != "tpu":
      self.skipTest("the MLA Splash kernel runs compiled on TPU only")
    # The 671B model's attention (128 heads, Dr 64): the kernel needs Dn = Dv =
    # 128 and Dr in {32, 64, 96, 128}, so testmodel_v32 (Dr 16) does not fit.
    # Top-16 keeps the sequence short and still past topk.
    v3_config = deepseek_v3_tpu.deepseekv3_configs["671B"].layers[0].attention
    reference_config = deepseek_v32_tpu.indexer_attention(v3_config, topk=16)
    mla_config = dataclasses.replace(reference_config, sparse_attention="mla")
    reference = _build(reference_config)
    mla = _build(mla_config)
    mla.load_state_dict(reference.state_dict())
    # Two documents, both longer than topk, so both run the top-k mask.
    # 128 tokens: the kernel tiles the sequence in multiples of 128.
    doc_lens = (96, 32)
    positions = torch.cat([torch.arange(n) for n in doc_lens])
    segment_ids = torch.cat(
        [torch.full((n,), i) for i, n in enumerate(doc_lens)]
    )
    x = torch.randn(sum(doc_lens), reference.dim)
    grad_out = torch.randn(sum(doc_lens), reference.dim)

    def run(module):
      module = copy.deepcopy(module).to(device)
      inputs = x.to(device).requires_grad_()
      out = module(
          inputs, None, positions=positions.to(device),
          segment_ids=segment_ids.to(device),
      )
      out.backward(grad_out.to(device))
      grads = {n: p.grad.cpu() for n, p in module.named_parameters()}
      return out.detach().cpu(), inputs.grad.cpu(), grads

    got_out, got_dx, got_grads = run(mla)
    want_out, want_dx, want_grads = run(reference)
    named = [("out", got_out, want_out), ("dx", got_dx, want_dx)] + [
        (n, got_grads[n], want_grads[n])
        for n in want_grads
        if not n.startswith("indexer.")
    ]
    for name, actual, expected in named:
      error = (actual - expected).abs().max() / expected.abs().max()
      self.assertLess(error.item(), _TOLERANCE, name)
    for name, grad in got_grads.items():
      if name.startswith("indexer."):
        torch.testing.assert_close(grad, torch.zeros_like(grad))


if __name__ == "__main__":
  absltest.main()
