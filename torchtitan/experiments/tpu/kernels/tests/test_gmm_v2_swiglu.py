"""Accelerator parity tests for the Tokamax gmm_v2/tgmm_v2 SwiGLU bridge."""

import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
import torch.nn.functional as F

from torchtitan.experiments.tpu.components.grouped_experts import TpuGroupedExperts
from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu
from torchtitan.experiments.tpu.kernels.gmm_v2_swiglu import gmm_v2_swiglu_mlp
from torchtitan.experiments.tpu.testing import base_device_test


def _bounded_values(shape, modulus, scale, *, device, dtype=torch.bfloat16):
  values = torch.arange(math.prod(shape), device=device, dtype=torch.float32)
  return (
      values.remainder(modulus)
      .sub(modulus // 2)
      .mul(scale)
      .reshape(shape)
      .to(dtype)
  )


def _reference_swiglu_mlp(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    group_sizes: torch.Tensor,
    row_scale: torch.Tensor | None = None,
) -> torch.Tensor:
  """Pure-PyTorch reference matching BF16 w13 with FP32 SwiGLU + fused dgrad_w2."""
  f_dim = w2.shape[1]
  out = torch.zeros_like(x)
  offset = 0
  for expert_idx, count in enumerate(group_sizes.tolist()):
    if count == 0:
      continue
    x_e = x[offset : offset + count]
    w1_e = w13[expert_idx, :, :f_dim]
    w3_e = w13[expert_idx, :, f_dim:]
    w2_e = w2[expert_idx]
    act_e = F.silu((x_e @ w1_e).float()) * (x_e @ w3_e).float()
    if row_scale is not None:
      scale_e = row_scale[offset : offset + count].float().reshape(-1, 1)
      act_e = act_e * scale_e
    # Keep the w2 matmul in FP32 so backward keeps u = dout @ w2^T in FP32,
    # matching the fused dgrad_w2 + SwiGLU backward epilogue accumulator.
    out[offset : offset + count] = (act_e @ w2_e.float()).to(x.dtype)
    offset += count
  return out


class GmmV2SwigluTest(base_device_test.BaseAcceleratorDeviceTest):

  def test_unscaled_forward_and_backward_parity(self):
    device = self.accelerator_device
    # Include empty leading, middle, and trailing experts plus trailing
    # capacity-buffer padding rows beyond sum(group_sizes).
    group_sizes = torch.tensor([0, 73, 0, 55, 128, 0], dtype=torch.int32)
    active_m = int(group_sizes.sum().item())
    total_m = active_m + 64
    num_experts, d_model, f_dim = len(group_sizes), 256, 256

    x_ref = _bounded_values(
        (total_m, d_model), 17, 0.05, device=device
    ).requires_grad_(True)
    w13_ref = _bounded_values(
        (num_experts, d_model, 2 * f_dim), 19, 0.025, device=device
    ).requires_grad_(True)
    w2_ref = _bounded_values(
        (num_experts, f_dim, d_model), 23, 0.02, device=device
    ).requires_grad_(True)
    grad_out = _bounded_values((total_m, d_model), 29, 0.04, device=device)
    group_sizes_dev = group_sizes.to(device)

    out_ref = _reference_swiglu_mlp(x_ref, w13_ref, w2_ref, group_sizes)
    dx_ref, dw13_ref, dw2_ref = torch.autograd.grad(
        out_ref, (x_ref, w13_ref, w2_ref), grad_out
    )

    x = x_ref.detach().clone().requires_grad_(True)
    w13 = w13_ref.detach().clone().requires_grad_(True)
    w2 = w2_ref.detach().clone().requires_grad_(True)
    out = gmm_v2_swiglu_mlp(x, w13, w2, group_sizes_dev)
    dx, dw13, dw2 = torch.autograd.grad(out, (x, w13, w2), grad_out)

    torch.testing.assert_close(out, out_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dx, dx_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dw13, dw13_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dw2, dw2_ref, rtol=3e-2, atol=2e-2)
    # Trailing rows past sum(group_sizes) must remain zero.
    torch.testing.assert_close(
        out[active_m:], torch.zeros_like(out[active_m:]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        dx[active_m:], torch.zeros_like(dx[active_m:]), rtol=0, atol=0
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="1d_fp32",
          scale_shape=(320,),
          scale_dtype=torch.float32,
      ),
      dict(
          testcase_name="2d_bf16",
          scale_shape=(320, 1),
          scale_dtype=torch.bfloat16,
      ),
  )
  def test_scaled_forward_and_backward_parity(self, scale_shape, scale_dtype):
    device = self.accelerator_device
    group_sizes = torch.tensor([0, 73, 0, 55, 128, 0], dtype=torch.int32)
    active_m = int(group_sizes.sum().item())
    total_m = scale_shape[0]
    num_experts, d_model, f_dim = len(group_sizes), 256, 256

    x_ref = _bounded_values(
        (total_m, d_model), 17, 0.05, device=device
    ).requires_grad_(True)
    w13_ref = _bounded_values(
        (num_experts, d_model, 2 * f_dim), 19, 0.025, device=device
    ).requires_grad_(True)
    w2_ref = _bounded_values(
        (num_experts, f_dim, d_model), 23, 0.02, device=device
    ).requires_grad_(True)
    row_scale_ref = _bounded_values(
        scale_shape, 13, 0.1, device=device, dtype=scale_dtype
    ).requires_grad_(True)
    grad_out = _bounded_values((total_m, d_model), 29, 0.04, device=device)
    group_sizes_dev = group_sizes.to(device)

    out_ref = _reference_swiglu_mlp(
        x_ref, w13_ref, w2_ref, group_sizes, row_scale=row_scale_ref
    )
    dx_ref, dw13_ref, dw2_ref, dscale_ref = torch.autograd.grad(
        out_ref, (x_ref, w13_ref, w2_ref, row_scale_ref), grad_out
    )

    x = x_ref.detach().clone().requires_grad_(True)
    w13 = w13_ref.detach().clone().requires_grad_(True)
    w2 = w2_ref.detach().clone().requires_grad_(True)
    row_scale = row_scale_ref.detach().clone().requires_grad_(True)
    out = gmm_v2_swiglu_mlp(x, w13, w2, group_sizes_dev, row_scale=row_scale)
    dx, dw13, dw2, dscale = torch.autograd.grad(
        out, (x, w13, w2, row_scale), grad_out
    )

    self.assertEqual(dscale.shape, row_scale.shape)
    self.assertEqual(dscale.dtype, row_scale.dtype)
    torch.testing.assert_close(out, out_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dx, dx_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dw13, dw13_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dw2, dw2_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dscale, dscale_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(
        dscale[active_m:], torch.zeros_like(dscale[active_m:]), rtol=0, atol=0
    )

  @parameterized.named_parameters(
      dict(testcase_name="qwen35_397b", d_model=4096, f_dim=1024),
      dict(testcase_name="deepseek_v3", d_model=7168, f_dim=2048),
  )
  def test_tuned_tile_shapes_parity(self, d_model, f_dim):
    """Real hidden/FFN sizes with M >= 768, so TPU7x takes the tuned tiles.

    Covers the D-divisor tiles at D=7168 (3584 / 1792) and the fused SwiGLU
    backward with a full-row w2 dgrad tile and the dW2 prologue fusion.
    """
    device = self.accelerator_device
    group_sizes = torch.tensor([384, 0, 512, 64], dtype=torch.int32)
    active_m = int(group_sizes.sum().item())
    total_m = active_m + 64
    num_experts = len(group_sizes)

    x_ref = _bounded_values(
        (total_m, d_model), 17, 0.02, device=device
    ).requires_grad_(True)
    w13_ref = _bounded_values(
        (num_experts, d_model, 2 * f_dim), 19, 0.004, device=device
    ).requires_grad_(True)
    w2_ref = _bounded_values(
        (num_experts, f_dim, d_model), 23, 0.004, device=device
    ).requires_grad_(True)
    row_scale_ref = _bounded_values(
        (total_m,), 13, 0.1, device=device, dtype=torch.float32
    ).requires_grad_(True)
    grad_out = _bounded_values((total_m, d_model), 29, 0.02, device=device)
    group_sizes_dev = group_sizes.to(device)

    out_ref = _reference_swiglu_mlp(
        x_ref, w13_ref, w2_ref, group_sizes, row_scale=row_scale_ref
    )
    dx_ref, dw13_ref, dw2_ref, dscale_ref = torch.autograd.grad(
        out_ref, (x_ref, w13_ref, w2_ref, row_scale_ref), grad_out
    )

    x = x_ref.detach().clone().requires_grad_(True)
    w13 = w13_ref.detach().clone().requires_grad_(True)
    w2 = w2_ref.detach().clone().requires_grad_(True)
    row_scale = row_scale_ref.detach().clone().requires_grad_(True)
    # Exercise the TPU7x tuned tiles on pre-TPU7x test lanes (e.g. v5e) too,
    # rather than falling back to Tokamax's auto-tiler (which VMEM-OOMs at
    # D=7168, F=2048 on v5e).
    with mock.patch.object(
        gmm_v2_swiglu, "_is_tpu7x_or_newer", return_value=True
    ):
      out = gmm_v2_swiglu_mlp(x, w13, w2, group_sizes_dev, row_scale=row_scale)
      dx, dw13, dw2, dscale = torch.autograd.grad(
          out, (x, w13, w2, row_scale), grad_out
      )

    torch.testing.assert_close(out, out_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dx, dx_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dw13, dw13_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dw2, dw2_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dscale, dscale_ref, rtol=3e-2, atol=2e-2)

  @parameterized.named_parameters(
      dict(testcase_name="scaled", scaled=True),
      dict(testcase_name="unscaled", scaled=False),
  )
  def test_bwd_accum_three_chunk_parity(self, scaled):
    """Chained ``*_bwd_accum`` matches independent ``*_bwd`` sums with empty experts."""
    device = self.accelerator_device
    # Three chunks with varying empty leading/middle/trailing experts and
    # trailing padding rows past sum(group_sizes).
    chunk_groups = [
        torch.tensor([0, 73, 0, 55, 128, 0], dtype=torch.int32),
        torch.tensor([64, 0, 96, 0, 0, 64], dtype=torch.int32),
        torch.tensor([0, 0, 128, 64, 0, 32], dtype=torch.int32),
    ]
    num_experts, d_model, f_dim = 6, 256, 256
    total_m = 320
    w13 = _bounded_values(
        (num_experts, d_model, 2 * f_dim), 19, 0.025, device=device
    )
    w2 = _bounded_values(
        (num_experts, f_dim, d_model), 23, 0.02, device=device
    )

    bwd_op = (
        torch.ops.tt_experts.gmm_v2_swiglu_scaled_bwd.default
        if scaled
        else torch.ops.tt_experts.gmm_v2_swiglu_bwd.default
    )
    accum_op = (
        torch.ops.tt_experts.gmm_v2_swiglu_scaled_bwd_accum.default
        if scaled
        else torch.ops.tt_experts.gmm_v2_swiglu_bwd_accum.default
    )

    dw13_ref_sum = None
    dw13_accum = None
    for idx, gs in enumerate(chunk_groups):
      x = _bounded_values((total_m, d_model), 17 + 2 * idx, 0.05, device=device)
      dout = _bounded_values(
          (total_m, d_model), 29 + 2 * idx, 0.04, device=device
      )
      gs_dev = gs.to(device)
      args = (
          (
              dout,
              x,
              w13,
              w2,
              gs_dev,
              _bounded_values(
                  (total_m,), 13 + idx, 0.1, device=device, dtype=torch.float32
              ),
          )
          if scaled
          else (dout, x, w13, w2, gs_dev)
      )
      ref_outs = bwd_op(*args)
      dw13_ref_sum = (
          ref_outs[1] if dw13_ref_sum is None else dw13_ref_sum + ref_outs[1]
      )
      if dw13_accum is None:
        accum_outs = bwd_op(*args)
      else:
        accum_outs = accum_op(*args, dw13_accum)
      dw13_accum = accum_outs[1]
      # dx, dw2 (and d_row_scale when scaled) are unaffected by dw13_accum.
      torch.testing.assert_close(accum_outs[0], ref_outs[0], rtol=0, atol=0)
      torch.testing.assert_close(accum_outs[2], ref_outs[2], rtol=0, atol=0)
      if scaled:
        torch.testing.assert_close(accum_outs[3], ref_outs[3], rtol=0, atol=0)

    torch.testing.assert_close(dw13_accum, dw13_ref_sum, rtol=2e-2, atol=2e-2)

  @parameterized.named_parameters(
      dict(testcase_name="qwen35_397b", d_model=4096, f_dim=1024),
      dict(testcase_name="deepseek_v3", d_model=7168, f_dim=2048),
  )
  def test_bwd_accum_tuned_tile_shapes_parity(self, d_model, f_dim):
    """``gmm_v2_swiglu_scaled_bwd_accum`` parity with production tuned tiles."""
    device = self.accelerator_device
    chunk_groups = [
        torch.tensor([384, 0, 512, 64], dtype=torch.int32),
        torch.tensor([0, 448, 0, 512], dtype=torch.int32),
    ]
    num_experts = 4
    total_m = 1024
    w13 = _bounded_values(
        (num_experts, d_model, 2 * f_dim), 19, 0.004, device=device
    )
    w2 = _bounded_values(
        (num_experts, f_dim, d_model), 23, 0.004, device=device
    )
    bwd_op = torch.ops.tt_experts.gmm_v2_swiglu_scaled_bwd.default
    accum_op = torch.ops.tt_experts.gmm_v2_swiglu_scaled_bwd_accum.default

    with mock.patch.object(
        gmm_v2_swiglu, "_is_tpu7x_or_newer", return_value=True
    ):
      dw13_ref_sum = None
      dw13_accum = None
      for idx, gs in enumerate(chunk_groups):
        x = _bounded_values(
            (total_m, d_model), 17 + 2 * idx, 0.02, device=device
        )
        dout = _bounded_values(
            (total_m, d_model), 29 + 2 * idx, 0.02, device=device
        )
        scale = _bounded_values(
            (total_m,), 13 + idx, 0.1, device=device, dtype=torch.float32
        )
        args = (dout, x, w13, w2, gs.to(device), scale)
        ref_outs = bwd_op(*args)
        dw13_ref_sum = (
            ref_outs[1] if dw13_ref_sum is None else dw13_ref_sum + ref_outs[1]
        )
        accum_outs = (
            bwd_op(*args)
            if dw13_accum is None
            else accum_op(*args, dw13_accum)
        )
        dw13_accum = accum_outs[1]
        torch.testing.assert_close(accum_outs[0], ref_outs[0], rtol=0, atol=0)
        torch.testing.assert_close(accum_outs[2], ref_outs[2], rtol=0, atol=0)
        torch.testing.assert_close(accum_outs[3], ref_outs[3], rtol=0, atol=0)

    torch.testing.assert_close(dw13_accum, dw13_ref_sum, rtol=2e-2, atol=2e-2)

  def test_grouped_experts_fused_w13_state_dict_and_parity(self):
    device = self.accelerator_device
    num_experts, d_model, f_dim = 4, 256, 256
    group_sizes = torch.tensor([64, 0, 128, 64], dtype=torch.int32)
    total_m = int(group_sizes.sum().item())

    ref_experts = TpuGroupedExperts.Config(
        dim=d_model,
        hidden_dim=f_dim,
        num_experts=num_experts,
        use_pallas_grouped_mm=True,
        pallas_grouped_mm_tile_m=128,
        pallas_grouped_mm_tgmm_tiling=(128, 128, 128),
    ).build().to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
      ref_experts.w1_EFD.copy_(
          _bounded_values((num_experts, f_dim, d_model), 19, 0.025, device=device)
      )
      ref_experts.w3_EFD.copy_(
          _bounded_values((num_experts, f_dim, d_model), 23, 0.025, device=device)
      )
      ref_experts.w2_EDF.copy_(
          _bounded_values((num_experts, d_model, f_dim), 29, 0.02, device=device)
      )

    v2_experts = TpuGroupedExperts.Config(
        dim=d_model,
        hidden_dim=f_dim,
        num_experts=num_experts,
        use_pallas_grouped_mm=True,
        use_kernel_native_weight_layout=True,
        use_gmm_v2=True,
        use_fused_w13=True,
    ).build().to(device=device, dtype=torch.bfloat16)

    canonical_sd = {k: v.clone() for k, v in ref_experts.state_dict().items()}
    v2_experts.load_state_dict({k: v.clone() for k, v in canonical_sd.items()})
    roundtrip_sd = v2_experts.state_dict()
    self.assertEqual(set(roundtrip_sd.keys()), {"w1_EFD", "w2_EDF", "w3_EFD"})
    for key in canonical_sd:
      torch.testing.assert_close(
          roundtrip_sd[key], canonical_sd[key], rtol=0, atol=0
      )

    x_ref = _bounded_values(
        (total_m, d_model), 17, 0.05, device=device
    ).requires_grad_(True)
    scale_ref = _bounded_values(
        (total_m,), 13, 0.1, device=device, dtype=torch.float32
    ).requires_grad_(True)
    grad_out = _bounded_values((total_m, d_model), 31, 0.04, device=device)
    group_sizes_dev = group_sizes.to(device)

    out_ref = ref_experts(x_ref, group_sizes_dev, row_scale_R=scale_ref)
    dx_ref, dscale_ref, dw1_ref, dw3_ref, dw2_ref = torch.autograd.grad(
        out_ref,
        (
            x_ref,
            scale_ref,
            ref_experts.w1_EFD,
            ref_experts.w3_EFD,
            ref_experts.w2_EDF,
        ),
        grad_out,
    )
    dw13_ref = torch.cat(
        [dw1_ref.transpose(-2, -1), dw3_ref.transpose(-2, -1)], dim=-1
    )
    dw2_native_ref = dw2_ref.transpose(-2, -1)

    x = x_ref.detach().clone().requires_grad_(True)
    scale = scale_ref.detach().clone().requires_grad_(True)
    out = v2_experts(x, group_sizes_dev, row_scale_R=scale)
    dx, dscale, dw13, dw2 = torch.autograd.grad(
        out, (x, scale, v2_experts.w13_ED2F, v2_experts.w2_EFD), grad_out
    )

    torch.testing.assert_close(out, out_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dx, dx_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dscale, dscale_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dw13, dw13_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dw2, dw2_native_ref, rtol=3e-2, atol=2e-2)

  def test_grouped_experts_gmm_v2_config_validation(self):
    with self.assertRaisesRegex(ValueError, "use_gmm_v2"):
      TpuGroupedExperts.Config(
          dim=256,
          hidden_dim=256,
          num_experts=4,
          use_pallas_grouped_mm=True,
          use_kernel_native_weight_layout=True,
          use_fused_w13=True,
      ).build()
    with self.assertRaisesRegex(ValueError, "use_pallas_grouped_mm"):
      TpuGroupedExperts.Config(
          dim=256,
          hidden_dim=256,
          num_experts=4,
          use_pallas_grouped_mm=False,
          use_gmm_v2=True,
      ).build()
    with self.assertRaisesRegex(ValueError, "silu"):
      TpuGroupedExperts.Config(
          dim=256,
          hidden_dim=256,
          num_experts=4,
          activation="gelu_tanh",
          use_pallas_grouped_mm=True,
          use_gmm_v2=True,
      ).build()
    with self.assertRaisesRegex(ValueError, "use_fp8_grouped_mm"):
      TpuGroupedExperts.Config(
          dim=256,
          hidden_dim=256,
          num_experts=4,
          use_pallas_grouped_mm=True,
          use_fp8_grouped_mm=True,
          use_gmm_v2=True,
      ).build()

  def test_grouped_experts_fused_w13_overflow_tail_weights(self):
    experts = TpuGroupedExperts.Config(
        dim=32,
        hidden_dim=16,
        num_experts=4,
        use_pallas_grouped_mm=True,
        use_kernel_native_weight_layout=True,
        use_gmm_v2=True,
        use_fused_w13=True,
    ).build()
    with torch.no_grad():
      experts.w13_ED2F.copy_(
          torch.arange(4 * 32 * 32, dtype=torch.float32).reshape(4, 32, 32)
      )
      experts.w2_EFD.copy_(
          torch.arange(4 * 16 * 32, dtype=torch.float32).reshape(4, 16, 32)
      )

    for pre in (None, experts.unshard_weights()):
      w1, w3, w2 = experts.overflow_tail_weights(pre)
      self.assertEqual(w1.shape, (4, 32, 16))
      self.assertEqual(w3.shape, (4, 32, 16))
      self.assertEqual(w2.shape, (4, 16, 32))
      torch.testing.assert_close(w1, experts.w13_ED2F[..., :16])
      torch.testing.assert_close(w3, experts.w13_ED2F[..., 16:])
      torch.testing.assert_close(w2, experts.w2_EFD)

      loss = (w1 * 1.0).sum() + (w3 * 2.0).sum() + (w2 * 3.0).sum()
      dw13, dw2 = torch.autograd.grad(
          loss, (experts.w13_ED2F, experts.w2_EFD)
      )
      torch.testing.assert_close(dw13[..., :16], torch.ones_like(w1))
      torch.testing.assert_close(dw13[..., 16:], torch.full_like(w3, 2.0))
      torch.testing.assert_close(dw2, torch.full_like(w2, 3.0))


if __name__ == "__main__":
  absltest.main()
