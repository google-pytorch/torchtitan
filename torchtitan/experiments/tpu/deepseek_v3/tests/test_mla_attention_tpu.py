"""``TpuMLAAttention`` (MLA Splash kernel) vs upstream DeepSeek ``Attention``.

Same weights (the TPU module loads the upstream state dict), causal single
document per row: the forward output and every parameter gradient must match.
The upstream module runs its SDPA path on CPU in fp32 as the reference.
"""

from functools import partial
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import nn
from torchtitan.config import derive
from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len
from torchtitan.experiments.tpu.deepseek_v3.mla_attention import TpuMLAAttention
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.kernels import fp8_linear
from torchtitan.experiments.tpu.kernels import mla_attention as mla_kernels
from torchtitan.experiments.tpu.testing import base_device_test
from torchtitan.models.common.attention import segment_ids_from_positions
from torchtitan.models.common.rope import ComplexRoPE
from torchtitan.models.deepseek_v3 import make_mla_attention_config

# std 0.1, not DeepSeek's 0.02, so the softmax is far from uniform and an
# error in the scale or the rope shows: a 1.5x scale error moves the output by
# 39% here, by 3% at std 0.02.
_LINEAR_INIT = {"weight": partial(nn.init.trunc_normal_, std=0.1)}


def _mla_config(seq_len: int, dim: int):
  """DeepSeek-V3's head dims (nope = v = 128, Dr = 64) and yarn rope, so the
  softmax scale carries the mscale correction; small dim and ranks."""
  return make_mla_attention_config(
      layer_id=0,
      dim=dim,
      n_heads=2,
      q_lora_rank=128,
      kv_lora_rank=128,
      qk_nope_head_dim=128,
      qk_rope_head_dim=64,
      v_head_dim=128,
      mscale=0.70,
      attn_backend="sdpa",
      linear_init=_LINEAR_INIT,
      norm_init={"weight": nn.init.ones_},
      depth_init=lambda layer_id: _LINEAR_INIT,
      rope=ComplexRoPE.Config(
          dim=64,
          max_context_length=seq_len,
          theta=10000.0,
          scaling="yarn",
          rope_factor=40.0,
          beta_fast=32.0,
          beta_slow=1.0,
          original_seq_len=4096,
      ),
  )


class TpuMLAAttentionTest(base_device_test.BaseAcceleratorDeviceTest):

  def setUp(self):
    super().setUp()
    # torch_tpu defaults fp32 matmuls to a single bf16 pass ("medium"); run
    # the projections at full fp32 so the comparison isolates the kernel.
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    self.addCleanup(torch.set_float32_matmul_precision, previous_precision)

  @parameterized.named_parameters(
      # Measured on v6e: 3.9e-3 (output) to 7.7e-3 (grads), so 2.6x headroom.
      ("bf16_saved_output", False, False, 0.0, 2e-2),
      # e4m3 rounds wo's input (3 mantissa bits: at most 2**-4 relative, about
      # 2**-4 / sqrt(3) = 3.6% RMS). Measured on v6e: 2.6e-2 (output) and
      # 1.9e-2 to 2.8e-2 (grads), under the 5e-2 bound; the 1e-2 floor sits
      # between that and the BF16 path's 3.9e-3.
      ("e4m3_saved_output", True, False, 1e-2, 5e-2),
      # The kernel epilogue writes the same e4m3 o (bitwise, see
      # test_mla_attention_fp8_saved.py), so the same bounds hold.
      ("e4m3_saved_output_fused", True, True, 1e-2, 5e-2),
  )
  def test_matches_upstream_attention(
      self, save_output_fp8, fused_output_quant, min_output_error,
      max_rel_error,
  ):
    """Forward output and parameter gradients, B 2, S 256, H 2, Dr 64."""
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("The MLA Splash kernel only runs on TPU.")
    batch, seq_len, dim = 2, 256, 256
    config = _mla_config(seq_len, dim)
    attention_cpu = config.build()
    attention_cpu.init_states(buffer_device=torch.device("cpu"))
    if fused_output_quant:
      with self.assertRaisesRegex(ValueError, "needs save_output_fp8"):
        derive(config, TpuMLAAttention.Config, fused_output_quant=True).build()
    attention_device = derive(
        config,
        TpuMLAAttention.Config,
        save_output_fp8=save_output_fp8,
        fused_output_quant=fused_output_quant,
    ).build()
    attention_device.init_states(buffer_device=torch.device("cpu"))
    attention_device.load_state_dict(attention_cpu.state_dict())
    attention_device.to(self.accelerator_device)

    positions_cpu = torch.arange(seq_len).repeat(batch)
    segment_ids_cpu = segment_ids_from_positions(positions_cpu)
    x_cpu, x_device = self._create_input_tensor_cpu_device(
        (batch * seq_len, dim), requires_grad=True
    )
    fp8_op = mla_kernels.mla_attn_fp8_output_op
    with set_unflatten_seq_len(seq_len), mock.patch.object(
        mla_kernels, "mla_attn_fp8_output_op", wraps=fp8_op
    ) as fp8_op_spy:
      out_cpu = attention_cpu(x_cpu, None, positions_cpu)
      out_device = attention_device(
          x_device,
          None,
          positions_cpu.to(self.accelerator_device),
          segment_ids_cpu.to(self.accelerator_device),
      )
    if save_output_fp8:
      # Fails if TpuMLAAttention or mla_attention drops the flag: both paths
      # give the same bits, so the error bounds cannot tell them apart.
      self.assertEqual(fp8_op_spy.call_args.args[-1], fused_output_quant)
    grad_out_cpu, grad_out_device = self._create_input_tensor_cpu_device(
        out_cpu.shape
    )
    out_cpu.backward(grad_out_cpu)
    out_device.backward(grad_out_device)

    out_error = self._check_relative_l2(
        out_device, out_cpu, max_rel_error, "TpuMLAAttention forward"
    )
    # Fails if save_output_fp8 is ignored (the BF16 path is at 3.9e-3).
    self.assertGreaterEqual(out_error, min_output_error)
    for (name, p_cpu), (_, p_device) in zip(
        attention_cpu.named_parameters(), attention_device.named_parameters()
    ):
      self._check_relative_l2(
          p_device.grad, p_cpu.grad, max_rel_error,
          f"TpuMLAAttention param grad ({name})",
      )

  def test_requant_output_matches_wo_quantizing_o(self):
    """``requant_output`` gives the FP8 ``wo`` the bits it would make from the
    dequantized o itself: bitwise the same output and gradients."""
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("The MLA Splash kernel only runs on TPU.")
    batch, seq_len, dim = 2, 256, 256
    config = fp8_linear.convert_linears(
        _mla_config(seq_len, dim), fp8_grad_weight=True
    )
    positions = torch.arange(seq_len).repeat(batch)
    segment_ids = segment_ids_from_positions(positions)
    # BF16 activations, as in training: the requant kernel's o is BF16.
    x_cpu = torch.randn(batch * seq_len, dim, dtype=torch.bfloat16)
    grad_out = torch.randn(batch * seq_len, dim, dtype=torch.bfloat16)
    requant_op = mla_kernels.mla_output_requant_op
    xq_op = fp8_linear._fp8_linear_xq_op  # pylint: disable=protected-access
    results, state = [], None
    for requant_output in (False, True):
      attention = derive(
          config,
          TpuMLAAttention.Config,
          save_output_fp8=True,
          requant_output=requant_output,
      ).build()
      attention.init_states(buffer_device=torch.device("cpu"))
      if state is None:
        state = attention.state_dict()
      attention.load_state_dict(state)
      attention.to(self.accelerator_device)
      for param in attention.parameters():  # BF16 weights; rope buffers stay
        param.data = param.data.to(torch.bfloat16)
      x = x_cpu.to(self.accelerator_device).requires_grad_()
      with set_unflatten_seq_len(seq_len), mock.patch.object(
          mla_kernels, "mla_output_requant_op", wraps=requant_op
      ) as requant_spy, mock.patch.object(
          fp8_linear, "_fp8_linear_xq_op", wraps=xq_op
      ) as xq_spy:
        out = attention(
            x,
            None,
            positions.to(self.accelerator_device),
            segment_ids.to(self.accelerator_device),
        )
        out.backward(grad_out.to(self.accelerator_device))
      # Fails if the flag is dropped: both paths give the same bits.
      self.assertEqual(requant_spy.called, requant_output)
      self.assertEqual(xq_spy.called, requant_output)
      results.append(
          [out.cpu(), x.grad.cpu()]
          + [p.grad.cpu() for p in attention.parameters()]
      )
    for want, got in zip(*results):
      torch.testing.assert_close(got, want, rtol=0, atol=0)

  def _check_relative_l2(
      self,
      test: torch.Tensor,
      reference: torch.Tensor,
      max_rel_error: float,
      check_name: str,
  ) -> float:
    """Checks ``||test - reference|| / ||reference|| <= max_rel_error``.

    Returns the relative error.
    """
    test_f = test.detach().float().cpu()
    ref_f = reference.detach().float().cpu()
    rel_error = (
        torch.linalg.vector_norm(test_f - ref_f)
        / torch.linalg.vector_norm(ref_f).clamp_min(1e-12)
    ).item()
    self.assertLessEqual(
        rel_error,
        max_rel_error,
        f"{check_name}: relative L2 error {rel_error:.3e} >"
        f" {max_rel_error:.1e}",
    )
    return rel_error


if __name__ == "__main__":
  absltest.main()
