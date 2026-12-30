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
from torchtitan.experiments.tpu.deepseek_v32.model import IndexerLoss
from torchtitan.experiments.tpu.testing import base_device_test
from torchtitan.models.common.aux_loss import AuxLoss

# The MLA Splash kernel vs the reference attention, both f32 on TPU. Measured on
# v6e: worst 5.5e-3 (wkv_a grad) at the default (bf16-pass) matmul precision,
# 4.9e-3 at "highest", so the kernel's own bf16 math dominates; 2e-2 leaves
# 3.6x headroom.
_TOLERANCE = 2e-2


def _build(config):
  module = config.build()
  module.init_states(buffer_device=torch.device("cpu"))
  return module


def _run(module, device, x, grad_out, positions, segment_ids, *, dtype=None):
  """Forward + backward on ``device``: ``(out, dx, grads, module)``."""
  module = copy.deepcopy(module).to(device)
  if dtype is not None:
    # Match mixed-precision training: cast parameters and activations while
    # keeping RoPE sin/cos buffers in FP32.
    for p in module.parameters():
      p.data = p.data.to(dtype)
    x = x.to(dtype)
    grad_out = grad_out.to(dtype)
  inputs = x.to(device).requires_grad_()
  out = module(
      inputs, None, positions=positions.to(device),
      segment_ids=segment_ids.to(device),
  )
  out.backward(grad_out.to(device))
  grads = {n: p.grad.cpu().float() for n, p in module.named_parameters()}
  return out.detach().cpu().float(), inputs.grad.cpu().float(), grads, module


def _relative_error(actual, expected):
  return ((actual - expected).abs().max() / expected.abs().max()).item()


class DeepSeekV32MlaKernelTest(base_device_test.BaseAcceleratorDeviceTest):
  """``sparse_attention="mla"`` gives the ``"reference"`` path's output and grads."""

  def setUp(self):
    super().setUp()
    if self.accelerator_device.type != "tpu":
      self.skipTest("the MLA Splash kernel runs compiled on TPU only")
    torch.manual_seed(0)
    # The 671B model's attention (128 heads, Dr 64): the kernel needs Dn = Dv =
    # 128 and Dr in {32, 64, 96, 128}, so testmodel_v32 (Dr 16) does not fit.
    # Top-16 keeps the sequence short and still past topk.
    v3_config = deepseek_v3_tpu.deepseekv3_configs["671B"].layers[0].attention
    self.reference_config = deepseek_v32_tpu.indexer_attention(v3_config, topk=16)
    self.reference = _build(self.reference_config)
    # Two documents, both longer than topk, so both run the top-k mask.
    # 128 tokens: the kernel tiles the sequence in multiples of 128.
    doc_lens = (96, 32)
    self.positions = torch.cat([torch.arange(n) for n in doc_lens])
    self.segment_ids = torch.cat(
        [torch.full((n,), i) for i, n in enumerate(doc_lens)]
    )
    self.x = torch.randn(sum(doc_lens), self.reference.dim)
    self.grad_out = torch.randn(sum(doc_lens), self.reference.dim)

  def _variant(self, **changes):
    """This test's layer with config ``changes`` and the reference's weights."""
    module = _build(dataclasses.replace(self.reference_config, **changes))
    module.load_state_dict(self.reference.state_dict())
    return module

  def _run(self, module, *, dtype=None):
    return _run(
        module, self.accelerator_device, self.x, self.grad_out, self.positions,
        self.segment_ids, dtype=dtype,
    )

  def test_mla_matches_reference(self):
    got_out, got_dx, got_grads, _ = self._run(self._variant(sparse_attention="mla"))
    want_out, want_dx, want_grads, _ = self._run(self.reference)
    named = [("out", got_out, want_out), ("dx", got_dx, want_dx)] + [
        (n, got_grads[n], want_grads[n])
        for n in want_grads
        if not n.startswith("indexer.")
    ]
    for name, actual, expected in named:
      self.assertLess(_relative_error(actual, expected), _TOLERANCE, name)
    for name, grad in got_grads.items():
      if name.startswith("indexer."):
        torch.testing.assert_close(grad, torch.zeros_like(grad))

  def test_indexer_loss_on_mla_matches_reference(self):
    """The kernel path's KL (teacher from the kernel's lse) = the reference path's.

    Also: with the loss on, every non-indexer gradient equals the kernel path's
    without it, so the loss trains only the indexer.
    """
    IndexerLoss.set_step_denominator(torch.tensor(float(self.x.shape[0])))
    self.addCleanup(IndexerLoss.set_step_denominator, None)
    _, _, plain_grads, _ = self._run(self._variant(sparse_attention="mla"))
    for sparse in (False, True):
      loss = IndexerLoss.Config(coeff=1.0, sparse=sparse)
      _, _, got_grads, got = self._run(
          self._variant(sparse_attention="mla", indexer_loss=loss)
      )
      _, _, want_grads, want = self._run(self._variant(indexer_loss=loss))
      got_kl = got.indexer_loss.instance_acc.item()
      want_kl = want.indexer_loss.instance_acc.item()
      kl_error = abs(got_kl - want_kl) / abs(want_kl)
      # Printed for the PR: the measured gap behind _TOLERANCE.
      print(f"KL {sparse=}: mla {got_kl:.6f} reference {want_kl:.6f} "
            f"rel {kl_error:.2e}")
      self.assertLess(kl_error, _TOLERANCE, f"KL {sparse=}")
      for name, grad in want_grads.items():
        if name.startswith("indexer."):
          error = _relative_error(got_grads[name], grad)
          print(f"  {name} grad rel {error:.2e}")
          self.assertLess(error, _TOLERANCE, f"{sparse=} {name}")
        else:
          torch.testing.assert_close(
              got_grads[name], plain_grads[name], msg=f"{sparse=} {name}"
          )

  def test_indexer_loss_on_mla_bf16_matches_reference(self):
    """Under BF16, sparse IndexerLoss with the MLA kernel's lse matches reference."""
    IndexerLoss.set_step_denominator(torch.tensor(float(self.x.shape[0])))
    self.addCleanup(IndexerLoss.set_step_denominator, None)
    loss = IndexerLoss.Config(coeff=1.0, sparse=True)
    _, _, got_grads, got = self._run(
        self._variant(sparse_attention="mla", indexer_loss=loss),
        dtype=torch.bfloat16,
    )
    _, _, want_grads, want = self._run(
        self._variant(indexer_loss=loss),
        dtype=torch.bfloat16,
    )
    got_kl = got.indexer_loss.instance_acc.item()
    want_kl = want.indexer_loss.instance_acc.item()
    kl_error = abs(got_kl - want_kl) / abs(want_kl)
    print(
        f"KL bf16 sparse=True: mla {got_kl:.6f} reference {want_kl:.6f} "
        f"rel {kl_error:.2e}"
    )
    self.assertLess(kl_error, _TOLERANCE, "KL bf16 sparse=True")
    for name, grad in want_grads.items():
      if name.startswith("indexer."):
        error = _relative_error(got_grads[name], grad)
        print(f"  bf16 {name} grad rel {error:.2e}")
        self.assertLess(error, _TOLERANCE, f"bf16 {name}")


if __name__ == "__main__":
  absltest.main()
