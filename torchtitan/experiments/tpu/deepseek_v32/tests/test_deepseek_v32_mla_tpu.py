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
    AuxLoss.set_step_denominator(torch.tensor(float(self.x.shape[0])))
    self.addCleanup(AuxLoss.set_step_denominator, None)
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
    AuxLoss.set_step_denominator(torch.tensor(float(self.x.shape[0])))
    self.addCleanup(AuxLoss.set_step_denominator, None)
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


  def test_pallas_kl_bwd_matches_reference(self):
    """Bit-search top-k + 2D Pallas Indexer KL backward (torchtitan#432) matches reference."""
    # Pallas f32 2D KL kernel uses lax.Precision.HIGHEST; match that on the
    # TPU reference so bf16-pass f32 matmuls do not flip top-k ties.
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    self.addCleanup(torch.set_float32_matmul_precision, prev_prec)

    doc_lens = (384, 128)
    s_len = sum(doc_lens)
    positions = torch.cat([torch.arange(n) for n in doc_lens])
    segment_ids = torch.cat([torch.full((n,), i) for i, n in enumerate(doc_lens)])
    x = torch.randn(s_len, self.reference.dim)
    grad_out = torch.randn(s_len, self.reference.dim)

    v3_config = deepseek_v3_tpu.deepseekv3_configs["671B"].layers[0].attention
    loss_cfg = IndexerLoss.Config(coeff=1.0, sparse=True, log_metric=False)
    ref_cfg = deepseek_v32_tpu.indexer_attention(
        v3_config,
        topk=128,
        threshold_search="bits",
        sparse_attention="reference",
        indexer_loss=loss_cfg,
    )
    ref_mod = _build(ref_cfg)
    pallas_cfg = dataclasses.replace(
        ref_cfg,
        sparse_attention="mla",
        use_pallas_kl_bwd=True,
    )
    pallas_mod = _build(pallas_cfg)
    pallas_mod.load_state_dict(ref_mod.state_dict())

    AuxLoss.set_step_denominator(torch.tensor(float(s_len)))
    self.addCleanup(AuxLoss.set_step_denominator, None)

    want_out, want_dx, want_grads, _ = _run(
        ref_mod, self.accelerator_device, x, grad_out, positions, segment_ids
    )
    got_out, got_dx, got_grads, _ = _run(
        pallas_mod, self.accelerator_device, x, grad_out, positions, segment_ids
    )
    self.assertLess(_relative_error(got_out, want_out), _TOLERANCE, "out")
    self.assertLess(_relative_error(got_dx, want_dx), _TOLERANCE, "dx")
    for name, expected in want_grads.items():
      self.assertLess(
          _relative_error(got_grads[name], expected), _TOLERANCE, name
      )

  def test_pallas_kl_bwd_fp8_saved_grad_parity(self):
    """Module-level grad parity for save_output_fp8 + fused_output_quant."""
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    self.addCleanup(torch.set_float32_matmul_precision, prev_prec)

    doc_lens = (384, 128)
    s_len = sum(doc_lens)
    positions = torch.cat([torch.arange(n) for n in doc_lens])
    segment_ids = torch.cat([torch.full((n,), i) for i, n in enumerate(doc_lens)])
    x = torch.randn(s_len, self.reference.dim)
    grad_out = torch.randn(s_len, self.reference.dim)

    v3_config = deepseek_v3_tpu.deepseekv3_configs["671B"].layers[0].attention
    loss_cfg = IndexerLoss.Config(coeff=1.0, sparse=True, log_metric=False)
    base_cfg = deepseek_v32_tpu.indexer_attention(
        v3_config,
        topk=128,
        threshold_search="bits",
        sparse_attention="mla",
        indexer_loss=loss_cfg,
        use_pallas_kl_bwd=True,
        use_pallas_mask_bits_indexer=True,
    )
    base_mod = _build(base_cfg)
    AuxLoss.set_step_denominator(torch.tensor(float(s_len)))
    self.addCleanup(AuxLoss.set_step_denominator, None)

    want_out, want_dx, want_grads, _ = _run(
        base_mod, self.accelerator_device, x, grad_out, positions, segment_ids
    )
    for fused_q in (False, True):
      with self.subTest(fused_output_quant=fused_q):
        cfg = dataclasses.replace(
            base_cfg,
            save_output_fp8=True,
            fused_output_quant=fused_q,
        )
        mod = _build(cfg)
        mod.load_state_dict(base_mod.state_dict())
        got_out, got_dx, got_grads, _ = _run(
            mod, self.accelerator_device, x, grad_out, positions, segment_ids
        )
        # e4m3 saved output introduces ~3.6% RMS error on o and downstream MLA grads;
        # indexer grads use exact fp32 teacher and stay bit-identical (0.0).
        self.assertLess(_relative_error(got_out, want_out), 0.05, "out")
        self.assertLess(_relative_error(got_dx, want_dx), 0.05, "dx")
        for name, expected in want_grads.items():
          rel = _relative_error(got_grads[name], expected)
          cos = torch.nn.functional.cosine_similarity(
              got_grads[name].float().flatten(),
              expected.float().flatten(),
              dim=0,
          ).item()
          print(f"fp8_saved fused={fused_q} {name}: rel={rel:.4e} cos={cos:.6f}")
          self.assertLess(rel, 0.05, f"{name} rel={rel:.4e}")
          self.assertGreater(cos, 0.998, f"{name} cos={cos:.6f}")

  def test_scan_remat_saves_fp8_output_and_mask_without_bwd_replay(self):
    """save_regions=(ATTENTION_INDEXER_MASK, ATTENTION_INNER_ATTENTION) skips fwd replay in bwd."""
    from unittest import mock  # pylint: disable=g-import-not-at-top
    from torch._functorch import partitioners  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.components.remat_regions import (  # pylint: disable=g-import-not-at-top
        ATTENTION_INDEXER_MASK,
        ATTENTION_INNER_ATTENTION,
    )
    from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (  # pylint: disable=g-import-not-at-top
        scan_with_remat_policy,
    )
    from torchtitan.experiments.tpu.overrides.real_rope import (  # pylint: disable=g-import-not-at-top
        tpu_real_arithmetic_complex_rope,
    )

    s_len = 512
    positions = torch.arange(s_len, device=self.accelerator_device)
    segment_ids = torch.zeros(s_len, dtype=torch.int32, device=self.accelerator_device)
    v3_config = deepseek_v3_tpu.deepseekv3_configs["671B"].layers[0].attention
    cfg = deepseek_v32_tpu.indexer_attention(
        v3_config,
        topk=128,
        threshold_search="bits",
        sparse_attention="mla",
        indexer_loss=IndexerLoss.Config(coeff=1.0, sparse=True, log_metric=False),
        use_pallas_kl_bwd=True,
        use_pallas_mask_bits_indexer=True,
        save_output_fp8=True,
        fused_output_quant=True,
    )
    cfg.rope = tpu_real_arithmetic_complex_rope(cfg.rope)
    mod = _build(cfg).to(self.accelerator_device)
    AuxLoss.set_step_denominator(
        torch.tensor(float(s_len), device=self.accelerator_device)
    )
    self.addCleanup(AuxLoss.set_step_denominator, None)

    orig_partition = partitioners.min_cut_rematerialization_partition
    captured: list[tuple[torch.fx.GraphModule, torch.fx.GraphModule]] = []

    def capture(joint, inputs, **kwargs):
      fw, bw = orig_partition(joint, inputs, **kwargs)
      captured.append((fw, bw))
      return fw, bw

    def _op_names(gm):
      ops = []
      for sub in gm.modules():
        if isinstance(sub, torch.fx.GraphModule):
          for n in sub.graph.nodes:
            if n.op == "call_function" and isinstance(
                n.target, torch._ops.OpOverload
            ):
              ops.append(n.target.name())
      return ops

    param_keys = [n for n, _ in mod.named_parameters()]
    buf_keys = [n for n, _ in mod.named_buffers()]
    xs_params = tuple(
        p.detach().unsqueeze(0).requires_grad_() for _, p in mod.named_parameters()
    )
    xs_bufs = tuple(b.detach().unsqueeze(0) for _, b in mod.named_buffers())
    n_params = len(param_keys)

    def body(carry, layer_state):
      state_dict = {
          **dict(zip(param_keys, layer_state[:n_params])),
          **dict(zip(buf_keys, layer_state[n_params:])),
      }
      out = torch.func.functional_call(
          mod,
          state_dict,
          (carry, None),
          {"positions": positions, "segment_ids": segment_ids},
      )
      return out, out.new_zeros(())

    torch._dynamo.reset()
    x = torch.randn(
        s_len, self.reference.dim, device=self.accelerator_device, requires_grad=True
    )
    with mock.patch.object(
        partitioners, "min_cut_rematerialization_partition", capture
    ):
      carry, _ = scan_with_remat_policy(
          body,
          x,
          xs_params + xs_bufs,
          frozenset({ATTENTION_INDEXER_MASK, ATTENTION_INNER_ATTENTION}),
      )
    carry.sum().backward()

    self.assertNotEmpty(captured)
    fw_ops = _op_names(captured[0][0])
    bw_ops = _op_names(captured[0][1])
    self.assertIn("pallas::lightning_indexer_mask_bits_detached", fw_ops)
    self.assertIn("pallas::mla_splash_attn_fwd_fp8_output", fw_ops)
    self.assertNotIn("pallas::lightning_indexer_mask_bits_detached", bw_ops)
    self.assertNotIn("pallas::mla_splash_attn_fwd_fp8_output", bw_ops)
    self.assertNotIn("pallas::mla_sparse_expanded_joint_fwd", bw_ops)
    self.assertIn("pallas::mla_sparse_expanded_joint_kl_bwd_fp8_output", bw_ops)


if __name__ == "__main__":
  absltest.main()
