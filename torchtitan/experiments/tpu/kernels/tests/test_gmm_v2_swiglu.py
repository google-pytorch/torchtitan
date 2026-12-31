"""Accelerator parity tests for the Tokamax gmm_v2/tgmm_v2 SwiGLU bridge."""

import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn.functional as F
from torch_tpu._internal import pallas

from torchtitan.experiments.tpu.components.grouped_experts import (
    GmmV2SwigluTilings,
    TpuGroupedExperts,
)
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
)
from torchtitan.experiments.tpu.distributed import (
    accelerator_device_type as device_type,
)
from torchtitan.experiments.tpu.kernels import gmm_v2_swiglu
from torchtitan.experiments.tpu.kernels import ragged_gather_tc
from torchtitan.experiments.tpu.kernels.gmm_v2_swiglu import (
    gmm_v2_swiglu_combine_mlp,
    gmm_v2_swiglu_mlp,
)
from torchtitan.experiments.tpu.testing import base_device_test


@pallas.jax_op("tt_experts_test::tgmm_v2_nan_tail_probe")
def _tgmm_v2_probe(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    num_actual_groups: int,
    tile_m: int,
    tile_k: int,
    tile_n: int,
) -> jax.Array:
  tile_info = (
      gmm_v2_swiglu._make_tile_sizes(
          tile_m=tile_m,
          tile_k=tile_k,
          tile_n=tile_n,
          bucket_base=math.gcd(tile_m, 256),
      )
      if tile_m > 0
      else None
  )
  return gmm_v2_swiglu._call_tgmm_v2(
      lhs,
      rhs,
      group_sizes,
      num_actual_groups=num_actual_groups,
      tile_info=tile_info,
      preferred_element_type=lhs.dtype,
  )



@pallas.jax_op("tt_experts_test::gmm_v2_token_layout_probe")
def _gmm_v2_token_layout_probe(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    transpose_rhs: bool,
    tile_m: int,
    tile_k: int,
    tile_n: int,
) -> tuple[jax.Array, jax.Array]:
  """Returns ``(gmm_v2 2-D output viewed 3-D, token-layout gmm_v2 output)``."""
  tile_info = gmm_v2_swiglu._make_tile_sizes(
      tile_m=tile_m,
      tile_k=tile_k,
      tile_n=tile_n,
      bucket_base=math.gcd(tile_m, 256),
  )
  kwargs = dict(
      tile_info=tile_info,
      preferred_element_type=lhs.dtype,
      transpose_rhs=transpose_rhs,
  )
  out_3d = gmm_v2_swiglu._call_gmm_v2_token_layout(
      lhs, rhs, group_sizes, **kwargs
  )
  out_2d = gmm_v2_swiglu._call_gmm_v2(lhs, rhs, group_sizes, **kwargs)
  return out_2d.reshape(out_3d.shape), out_3d

def _make_roe_combine_tables(
    *,
    active_m: int,
    start: int,
    num_out_tokens: int,
    top_k: int,
    reduce_block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Builds realistic RoE combine tables for `[start, start + active_m)`."""
  rng = np.random.default_rng(1234 + start + active_m)
  token_indices_np = rng.permutation(
      np.repeat(np.arange(num_out_tokens, dtype=np.int32), top_k)
  )
  meta = ragged_gather_tc.ragged_gather_reduce_tc_metadata(
      jnp.asarray(token_indices_np),
      start,
      active_m,
      top_k=top_k,
      block_size=reduce_block_size,
      num_out_tokens=num_out_tokens,
  )
  token_indices = torch.as_tensor(
      token_indices_np, dtype=torch.int32, device=device
  )
  start_count = torch.tensor([start, active_m], dtype=torch.int32, device=device)
  src_rows = torch.as_tensor(
      np.asarray(meta.src_rows), dtype=torch.int32, device=device
  )
  tokens = torch.as_tensor(
      np.asarray(meta.tokens), dtype=torch.int32, device=device
  )
  blocks = torch.as_tensor(
      np.asarray(meta.blocks), dtype=torch.int32, device=device
  )
  return token_indices, start_count, src_rows, tokens, blocks


def _poison_tail(tensor: torch.Tensor, active_m: int) -> torch.Tensor:
  """Copies ``tensor`` and fills tail rows `[active_m:]` with NaN/Inf/1e30."""
  out = tensor.detach().clone()
  tail_rows = out.shape[0] - active_m
  if tail_rows <= 0:
    return out
  pattern = torch.tensor(
      [float("nan"), float("inf"), float("-inf"), 1e30],
      device=out.device,
      dtype=out.dtype,
  )
  row_vals = pattern[
      torch.arange(tail_rows, device=out.device) % pattern.numel()
  ]
  if out.ndim == 1:
    out[active_m:] = row_vals
  else:
    out[active_m:] = row_vals[:, None]
  return out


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
              "",
          )
          if scaled
          else (dout, x, w13, w2, gs_dev, "")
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
        args = (dout, x, w13, w2, gs.to(device), scale, "")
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

  def _require_tpu(self):
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("Pallas gmm_v2 combine kernels require TPU.")

  def test_combine_mlp_matches_unfused_mlp_plus_roe_unsort_reduce(self):
    self._require_tpu()
    device = self.accelerator_device
    group_sizes = torch.tensor([0, 320, 0, 257, 17, 0], dtype=torch.int32)
    active_m = int(group_sizes.sum().item())
    cap = 768
    num_experts, d_model, f_dim = len(group_sizes), 512, 256
    start, top_k, reduce_block_size, num_out_tokens = 91, 4, 128, 256

    token_indices, start_count, src_rows, tokens, blocks = (
        _make_roe_combine_tables(
            active_m=active_m,
            start=start,
            num_out_tokens=num_out_tokens,
            top_k=top_k,
            reduce_block_size=reduce_block_size,
            device=device,
        )
    )
    x_ref = _bounded_values(
        (cap, d_model), 17, 0.05, device=device
    ).requires_grad_(True)
    w13_ref = _bounded_values(
        (num_experts, d_model, 2 * f_dim), 19, 0.025, device=device
    ).requires_grad_(True)
    w2_ref = _bounded_values(
        (num_experts, f_dim, d_model), 23, 0.02, device=device
    ).requires_grad_(True)
    row_scale_ref = _bounded_values(
        (cap,), 13, 0.1, device=device, dtype=torch.float32
    ).requires_grad_(True)
    grad_y = _bounded_values(
        (num_out_tokens, d_model // 128, 128), 29, 0.04, device=device
    )
    group_sizes_dev = group_sizes.to(device)

    routed_ref = gmm_v2_swiglu_mlp(
        x_ref, w13_ref, w2_ref, group_sizes_dev, row_scale=row_scale_ref
    )
    out_ref = ragged_gather_tc.roe_unsort_reduce(
        routed_ref,
        token_indices,
        start_count,
        src_rows,
        tokens,
        blocks,
        num_out_tokens=num_out_tokens,
        top_k=top_k,
        gather_block_size=256,
        reduce_block_size=reduce_block_size,
        out_3d=True,
    )
    dx_ref, dw13_ref, dw2_ref, dscale_ref = torch.autograd.grad(
        out_ref, (x_ref, w13_ref, w2_ref, row_scale_ref), grad_y
    )

    x = x_ref.detach().clone().requires_grad_(True)
    w13 = w13_ref.detach().clone().requires_grad_(True)
    w2 = w2_ref.detach().clone().requires_grad_(True)
    row_scale = row_scale_ref.detach().clone().requires_grad_(True)
    out = gmm_v2_swiglu_combine_mlp(
        x,
        w13,
        w2,
        group_sizes_dev,
        row_scale,
        token_indices=token_indices,
        start_count=start_count,
        src_rows=src_rows,
        tokens=tokens,
        blocks=blocks,
        num_out_tokens=num_out_tokens,
        top_k=top_k,
        reduce_block_size=reduce_block_size,
    )
    dx, dw13, dw2, dscale = torch.autograd.grad(
        out, (x, w13, w2, row_scale), grad_y
    )

    self.assertEqual(out.shape, (num_out_tokens, d_model // 128, 128))
    self.assertEqual(out.dtype, torch.bfloat16)
    torch.testing.assert_close(out, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(
        dx[:active_m], dx_ref[:active_m], rtol=3e-2, atol=2e-2
    )
    torch.testing.assert_close(dw13, dw13_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(dw2, dw2_ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(
        dscale[:active_m], dscale_ref[:active_m], rtol=3e-2, atol=2e-2
    )

  def test_combine_mlp_stale_nan_tail_rows_do_not_poison_grads(self):
    self._require_tpu()
    device = self.accelerator_device
    group_sizes = torch.tensor([0, 320, 0, 257, 17, 0], dtype=torch.int32)
    active_m = int(group_sizes.sum().item())
    cap = 768
    num_experts, d_model, f_dim = len(group_sizes), 512, 256
    start, top_k, reduce_block_size, num_out_tokens = 91, 4, 128, 256

    token_indices, start_count, src_rows, tokens, blocks = (
        _make_roe_combine_tables(
            active_m=active_m,
            start=start,
            num_out_tokens=num_out_tokens,
            top_k=top_k,
            reduce_block_size=reduce_block_size,
            device=device,
        )
    )
    x_base = _bounded_values((cap, d_model), 17, 0.05, device=device)
    x_base[active_m:] = 0
    row_scale_base = _bounded_values(
        (cap,), 13, 0.1, device=device, dtype=torch.float32
    )
    row_scale_base[active_m:] = 0
    w13_base = _bounded_values(
        (num_experts, d_model, 2 * f_dim), 19, 0.025, device=device
    )
    w2_base = _bounded_values(
        (num_experts, f_dim, d_model), 23, 0.02, device=device
    )
    grad_y = _bounded_values(
        (num_out_tokens, d_model // 128, 128), 29, 0.04, device=device
    )
    group_sizes_dev = group_sizes.to(device)

    def _run(x_in, rs_in):
      x_t = x_in.detach().clone().requires_grad_(True)
      w13_t = w13_base.detach().clone().requires_grad_(True)
      w2_t = w2_base.detach().clone().requires_grad_(True)
      rs_t = rs_in.detach().clone().requires_grad_(True)
      out = gmm_v2_swiglu_combine_mlp(
          x_t,
          w13_t,
          w2_t,
          group_sizes_dev,
          rs_t,
          token_indices=token_indices,
          start_count=start_count,
          src_rows=src_rows,
          tokens=tokens,
          blocks=blocks,
          num_out_tokens=num_out_tokens,
          top_k=top_k,
          reduce_block_size=reduce_block_size,
      )
      dx, dw13, dw2, drs = torch.autograd.grad(
          out, (x_t, w13_t, w2_t, rs_t), grad_y
      )
      return out, dx, dw13, dw2, drs

    out_clean, dx_clean, dw13_clean, dw2_clean, drs_clean = _run(
        x_base, row_scale_base
    )
    out_poison, dx_poison, dw13_poison, dw2_poison, drs_poison = _run(
        _poison_tail(x_base, active_m),
        _poison_tail(row_scale_base, active_m),
    )

    for name, tensor in (
        ("out", out_poison),
        ("dx", dx_poison[:active_m]),
        ("d_row_scale", drs_poison[:active_m]),
        ("dw13", dw13_poison),
        ("dw2", dw2_poison),
    ):
      self.assertTrue(
          bool(torch.isfinite(tensor).all().item()),
          f"{name} contains non-finite values with poisoned tail rows",
      )
    torch.testing.assert_close(out_poison, out_clean, rtol=0, atol=0)
    torch.testing.assert_close(
        dx_poison[:active_m], dx_clean[:active_m], rtol=0, atol=0
    )
    torch.testing.assert_close(
        drs_poison[:active_m], drs_clean[:active_m], rtol=0, atol=0
    )
    torch.testing.assert_close(dw13_poison, dw13_clean, rtol=0, atol=0)
    torch.testing.assert_close(dw2_poison, dw2_clean, rtol=0, atol=0)

  @parameterized.named_parameters(
      ("tgmm_w13_explicit_tile", 512, 512, 256, 256, 256),
      ("tgmm_w2_explicit_tile", 256, 512, 256, 256, 256),
      ("tgmm_w2_auto_tile", 256, 512, 0, 0, 0),
  )
  def test_tgmm_v2_stale_nan_tail_rows_do_not_poison_dweight(
      self, k_dim, n_dim, tile_m, tile_k, tile_n
  ):
    self._require_tpu()
    device = self.accelerator_device
    # Empty leading/middle/trailing experts and non-tile-aligned active_m=594
    # inside cap=768 so a partial M-tile straddles sum(group_sizes).
    group_sizes = torch.tensor([0, 320, 0, 257, 17, 0], dtype=torch.int32)
    active_m = int(group_sizes.sum().item())
    cap = 768
    num_experts = len(group_sizes)

    lhs_clean = _bounded_values((cap, k_dim), 17, 0.05, device=device)
    rhs_clean = _bounded_values((cap, n_dim), 19, 0.04, device=device)
    lhs_clean[active_m:] = 0
    rhs_clean[active_m:] = 0

    lhs_poison = _poison_tail(lhs_clean, active_m)
    rhs_poison = _poison_tail(rhs_clean, active_m)
    group_sizes_dev = group_sizes.to(device)

    dw_clean = _tgmm_v2_probe(
        lhs_clean, rhs_clean, group_sizes_dev, num_experts, tile_m, tile_k, tile_n
    )
    dw_poison = _tgmm_v2_probe(
        lhs_poison,
        rhs_poison,
        group_sizes_dev,
        num_experts,
        tile_m,
        tile_k,
        tile_n,
    )

    self.assertTrue(bool(torch.isfinite(dw_poison).all().item()))
    torch.testing.assert_close(dw_poison, dw_clean, rtol=0, atol=0)
    for empty_e in (0, 2, 5):
      torch.testing.assert_close(
          dw_poison[empty_e], torch.zeros_like(dw_poison[empty_e]), rtol=0, atol=0
      )

  def test_tilings_propagates_to_forward_and_backward(self):
    self._require_tpu()
    device = self.accelerator_device
    # Unique shape (M=384, D=512, F=256) not shared by other tests in this file,
    # guaranteeing fresh forward/backward tracing through `_resolve_tiles`.
    group_sizes = torch.tensor([0, 192, 128, 0], dtype=torch.int32)
    active_m = int(group_sizes.sum().item())
    cap = 384
    num_experts, d_model, f_dim = len(group_sizes), 512, 256
    tilings = GmmV2SwigluTilings(
        w13_fwd=(128, 256, 128),
        w13_remat=(128, 256, 256),
        w2_fwd=(128, 256, 256),
        w2_dgrad=(128, 256, 256),
        w13_dgrad=(128, 256, 256),
        tgmm_w13=(128, 256, 256),
        tgmm_w2=(128, 256, 256),
    )
    expected_spec = tilings.to_tile_spec()
    self.assertNotEmpty(expected_spec)

    x_base = _bounded_values((cap, d_model), 17, 0.05, device=device)
    w13_base = _bounded_values(
        (num_experts, d_model, 2 * f_dim), 19, 0.025, device=device
    )
    w2_base = _bounded_values(
        (num_experts, f_dim, d_model), 23, 0.02, device=device
    )
    rs_base = _bounded_values(
        (cap,), 13, 0.1, device=device, dtype=torch.float32
    )
    grad_out_2d = _bounded_values((cap, d_model), 29, 0.04, device=device)
    group_sizes_dev = group_sizes.to(device)

    orig_resolve = gmm_v2_swiglu._resolve_tiles
    seen_specs: list[str] = []

    def _recording_resolve(size_m, d_dim, f_sz, tile_spec=""):
      seen_specs.append(tile_spec)
      return orig_resolve(size_m, d_dim, f_sz, tile_spec)

    with mock.patch.object(
        gmm_v2_swiglu, "_resolve_tiles", side_effect=_recording_resolve
    ):
      # 1. Scaled gmm_v2_swiglu_mlp
      seen_specs.clear()
      x = x_base.detach().clone().requires_grad_(True)
      w13 = w13_base.detach().clone().requires_grad_(True)
      w2 = w2_base.detach().clone().requires_grad_(True)
      rs = rs_base.detach().clone().requires_grad_(True)
      out = gmm_v2_swiglu_mlp(
          x, w13, w2, group_sizes_dev, row_scale=rs, tilings=tilings
      )
      self.assertTrue(bool(torch.isfinite(out[:active_m].detach().cpu()).all()))
      fwd_specs = list(seen_specs)
      grads = torch.autograd.grad(out, (x, w13, w2, rs), grad_out_2d)
      self.assertTrue(bool(torch.isfinite(grads[0][:active_m].detach().cpu()).all()))
      bwd_specs = seen_specs[len(fwd_specs) :]
      self.assertNotEmpty(fwd_specs)
      self.assertNotEmpty(bwd_specs)
      self.assertEqual(set(fwd_specs), {expected_spec})
      self.assertEqual(set(bwd_specs), {expected_spec})

      # 2. Unscaled gmm_v2_swiglu_mlp
      seen_specs.clear()
      x = x_base.detach().clone().requires_grad_(True)
      w13 = w13_base.detach().clone().requires_grad_(True)
      w2 = w2_base.detach().clone().requires_grad_(True)
      out = gmm_v2_swiglu_mlp(x, w13, w2, group_sizes_dev, tilings=tilings)
      self.assertTrue(bool(torch.isfinite(out[:active_m].detach().cpu()).all()))
      fwd_specs = list(seen_specs)
      grads = torch.autograd.grad(out, (x, w13, w2), grad_out_2d)
      self.assertTrue(bool(torch.isfinite(grads[0][:active_m].detach().cpu()).all()))
      bwd_specs = seen_specs[len(fwd_specs) :]
      self.assertNotEmpty(fwd_specs)
      self.assertNotEmpty(bwd_specs)
      self.assertEqual(set(fwd_specs), {expected_spec})
      self.assertEqual(set(bwd_specs), {expected_spec})

      # 3. Fused gmm_v2_swiglu_combine_mlp
      num_out_tokens, top_k, reduce_block_size, start = 128, 4, 128, 37
      token_indices, start_count, src_rows, tokens, blocks = (
          _make_roe_combine_tables(
              active_m=active_m,
              start=start,
              num_out_tokens=num_out_tokens,
              top_k=top_k,
              reduce_block_size=reduce_block_size,
              device=device,
          )
      )
      grad_y = _bounded_values(
          (num_out_tokens, d_model // 128, 128), 31, 0.04, device=device
      )
      seen_specs.clear()
      x = x_base.detach().clone().requires_grad_(True)
      w13 = w13_base.detach().clone().requires_grad_(True)
      w2 = w2_base.detach().clone().requires_grad_(True)
      rs = rs_base.detach().clone().requires_grad_(True)
      out = gmm_v2_swiglu_combine_mlp(
          x,
          w13,
          w2,
          group_sizes_dev,
          rs,
          token_indices=token_indices,
          start_count=start_count,
          src_rows=src_rows,
          tokens=tokens,
          blocks=blocks,
          num_out_tokens=num_out_tokens,
          top_k=top_k,
          reduce_block_size=reduce_block_size,
          tilings=tilings,
      )
      self.assertTrue(bool(torch.isfinite(out.detach().cpu()).all()))
      fwd_specs = list(seen_specs)
      grads = torch.autograd.grad(out, (x, w13, w2, rs), grad_y)
      self.assertTrue(bool(torch.isfinite(grads[0][:active_m].detach().cpu()).all()))
      bwd_specs = seen_specs[len(fwd_specs) :]
      self.assertNotEmpty(fwd_specs)
      self.assertNotEmpty(bwd_specs)
      self.assertEqual(set(fwd_specs), {expected_spec})
      self.assertEqual(set(bwd_specs), {expected_spec})
  def test_chunked_combine_mlp_overflow_and_zero_overflow_parity(self):
    """Unified chunked gmm_v2 matches dropless reference across multi-window overflow."""
    device = self.accelerator_device
    from torchtitan.experiments.tpu.kernels.gmm_v2_swiglu import (
        gmm_v2_swiglu_chunked_combine_mlp,
    )
    from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
        roe_compute_routing_with_overflow_scores,
        roe_row_scales_from_window,
        roe_sort_gather,
        roe_unsort_reduce,
    )

    ep_size = 4
    num_local_experts = 4
    num_experts = ep_size * num_local_experts
    top_k = 4
    g_tokens = 128
    d_model = 256
    f_dim = 256
    m = g_tokens * top_k  # 512 total routes

    # Heavily skewed routing: rank 0 receives ~310 routes, rank 3 receives 0.
    gen = torch.Generator().manual_seed(42)
    ids = torch.randint(0, num_local_experts, (g_tokens, top_k), generator=gen, dtype=torch.int32)
    # Put ~200 routes on ranks 1..2, leave rank 3 empty.
    ids[:50, :] = torch.randint(num_local_experts, 3 * num_local_experts, (50, top_k), generator=gen, dtype=torch.int32)
    ids_flat = ids.reshape(-1).to(device)

    x_all_2d = _bounded_values((g_tokens, d_model), 17, 0.05, device=device)
    x_all_3d = x_all_2d.reshape(g_tokens, d_model // 128, 128).contiguous()
    scores_flat = _bounded_values((m,), 13, 0.1, device=device, dtype=torch.float32) + 0.3
    w13_base = _bounded_values((num_local_experts, d_model, 2 * f_dim), 19, 0.025, device=device)
    w2_base = _bounded_values((num_local_experts, f_dim, d_model), 23, 0.02, device=device)
    grad_out_3d = _bounded_values((g_tokens, d_model // 128, 128), 29, 0.04, device=device)

    def _run_reference(ep_rank: int):
      x_r = x_all_2d.detach().float().clone().requires_grad_(True)
      s_r = scores_flat.detach().float().clone().requires_grad_(True)
      w13_r = w13_base.detach().float().clone().requires_grad_(True)
      w2_r = w2_base.detach().float().clone().requires_grad_(True)
      lo = ep_rank * num_local_experts
      hi = lo + num_local_experts
      ids_cpu = ids.reshape(-1)
      out = torch.zeros_like(x_r)
      for slot in range(m):
        e = int(ids_cpu[slot])
        if lo <= e < hi:
          le = e - lo
          tok = slot // top_k
          pre = x_r[tok] @ w13_r[le]
          h = (torch.nn.functional.silu(pre[:f_dim]) * pre[f_dim:]) * s_r[slot]
          out[tok] = out[tok] + (h @ w2_r[le])
      loss = (out * grad_out_3d.reshape(g_tokens, d_model).float()).sum()
      dx, ds, dw13, dw2 = torch.autograd.grad(loss, (x_r, s_r, w13_r, w2_r))
      return out.bfloat16(), dx.bfloat16(), ds, dw13.bfloat16(), dw2.bfloat16()

    # 1. Rank 0: multi-window overflow (cap=128 vs ~312 routes -> 3 windows, odd tail).
    for fp32_dw_acc in (False, True):
      for use_ws in (True, False):
        ep_rank = 0
        cap = 128
        ref_out, ref_dx, ref_ds, ref_dw13, ref_dw2 = _run_reference(ep_rank)
        ep_rank_t = torch.tensor([ep_rank], dtype=torch.int32, device=device)
        (
            gs_0,
            tok_cap,
            slot_cap,
            sc2,
            src_rows,
            tokens,
            blocks,
            slot_order_M,
            unclamped_gs,
            ov_sc2,
            ws_cap,
            scores_sorted_M,
        ) = roe_compute_routing_with_overflow_scores(
            ids_flat,
            ep_rank_t,
            scores_flat,
            num_experts=num_experts,
            ep_size=ep_size,
            top_k=top_k,
            num_out_tokens=g_tokens,
            cap=cap,
            reduce_block_size=64,
        )
        self.assertGreater(int(ov_sc2[1].item()), 2 * cap)
        x_in = x_all_3d.detach().clone().requires_grad_(True)
        s_in = scores_flat.detach().clone().requires_grad_(True)
        w13_in = w13_base.detach().clone().requires_grad_(True)
        w2_in = w2_base.detach().clone().requires_grad_(True)
        out = gmm_v2_swiglu_chunked_combine_mlp(
            x_in,
            s_in,
            w13_in,
            w2_in,
            local_group_sizes_e=gs_0,
            token_ids_sorted_cap=tok_cap,
            window_slot_order_cap=slot_cap,
            start_count_2=sc2,
            src_rows=src_rows,
            tokens=tokens,
            blocks=blocks,
            slot_order_M=slot_order_M,
            unclamped_group_sizes_e=unclamped_gs,
            overflow_start_count_2=ov_sc2,
            cap=cap,
            num_out_tokens=g_tokens,
            top_k=top_k,
            gather_block_size=64,
            reduce_block_size=64,
            out_3d=True,
            window_scores_cap=ws_cap if use_ws else None,
            scores_sorted_M=scores_sorted_M if use_ws else None,
            fp32_dw_acc=fp32_dw_acc,
        )
        dx, ds, dw13, dw2 = torch.autograd.grad(
            out, (x_in, s_in, w13_in, w2_in), grad_out_3d
        )
        torch.testing.assert_close(
            out.reshape(g_tokens, d_model), ref_out, rtol=3e-2, atol=2e-2
        )
        torch.testing.assert_close(
            dx.reshape(g_tokens, d_model), ref_dx, rtol=3e-2, atol=2e-2
        )
        torch.testing.assert_close(ds, ref_ds, rtol=3e-2, atol=2e-2)
        torch.testing.assert_close(dw13, ref_dw13, rtol=3e-2, atol=2e-2)
        torch.testing.assert_close(dw2, ref_dw2, rtol=3e-2, atol=2e-2)

    # 1b. Multi-window (cap=128, 3 windows) vs single-window dropless (cap=512)
    # on identical BF16 gmm_v2 kernels to catch cross-window accumulation bugs.
    ep_rank_0 = torch.tensor([0], dtype=torch.int32, device=device)
    r128 = roe_compute_routing_with_overflow_scores(
        ids_flat, ep_rank_0, scores_flat,
        num_experts=num_experts, ep_size=ep_size, top_k=top_k,
        num_out_tokens=g_tokens, cap=128, reduce_block_size=64,
    )
    r512 = roe_compute_routing_with_overflow_scores(
        ids_flat, ep_rank_0, scores_flat,
        num_experts=num_experts, ep_size=ep_size, top_k=top_k,
        num_out_tokens=g_tokens, cap=512, reduce_block_size=64,
    )
    def _run_cap(r_meta, c_val, tail_cap=None):
      x_i = x_all_3d.detach().clone().requires_grad_(True)
      s_i = scores_flat.detach().clone().requires_grad_(True)
      w13_i = w13_base.detach().clone().requires_grad_(True)
      w2_i = w2_base.detach().clone().requires_grad_(True)
      o = gmm_v2_swiglu_chunked_combine_mlp(
          x_i, s_i, w13_i, w2_i,
          local_group_sizes_e=r_meta[0], token_ids_sorted_cap=r_meta[1],
          window_slot_order_cap=r_meta[2], start_count_2=r_meta[3],
          src_rows=r_meta[4], tokens=r_meta[5], blocks=r_meta[6],
          slot_order_M=r_meta[7], unclamped_group_sizes_e=r_meta[8],
          overflow_start_count_2=r_meta[9], cap=c_val,
          num_out_tokens=g_tokens, top_k=top_k,
          gather_block_size=64, reduce_block_size=64, out_3d=True,
          window_scores_cap=r_meta[10], scores_sorted_M=r_meta[11], fp32_dw_acc=True,
          overflow_tail_cap=tail_cap,
      )
      return (o, *torch.autograd.grad(o, (x_i, s_i, w13_i, w2_i), grad_out_3d))
    o128, dx128, ds128, dw13_128, dw2_128 = _run_cap(r128, 128)
    o128_t64, dx128_t64, ds128_t64, dw13_128_t64, dw2_128_t64 = _run_cap(r128, 128, tail_cap=64)
    o512, dx512, ds512, dw13_512, dw2_512 = _run_cap(r512, 512)
    for got, ref in (
        ((o128, dx128, ds128, dw13_128, dw2_128), (o512, dx512, ds512, dw13_512, dw2_512)),
        ((o128_t64, dx128_t64, ds128_t64, dw13_128_t64, dw2_128_t64), (o512, dx512, ds512, dw13_512, dw2_512)),
    ):
      for g, r in zip(got, ref):
        torch.testing.assert_close(g, r, rtol=1e-2, atol=1e-2)

    # 2. Rank 3: 0 routes (count_total == 0) must produce exact zeros.
    ep_rank_3 = torch.tensor([3], dtype=torch.int32, device=device)
    (
        gs_0,
        tok_cap,
        slot_cap,
        sc2,
        src_rows,
        tokens,
        blocks,
        slot_order_M,
        unclamped_gs,
        ov_sc2,
        ws_cap,
        scores_sorted_M,
    ) = roe_compute_routing_with_overflow_scores(
        ids_flat,
        ep_rank_3,
        scores_flat,
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=g_tokens,
        cap=128,
        reduce_block_size=64,
    )
    self.assertEqual(int(ov_sc2[1].item()), 0)
    x_in = x_all_3d.detach().clone().requires_grad_(True)
    s_in = scores_flat.detach().clone().requires_grad_(True)
    w13_in = w13_base.detach().clone().requires_grad_(True)
    w2_in = w2_base.detach().clone().requires_grad_(True)
    out0 = gmm_v2_swiglu_chunked_combine_mlp(
        x_in,
        s_in,
        w13_in,
        w2_in,
        local_group_sizes_e=gs_0,
        token_ids_sorted_cap=tok_cap,
        window_slot_order_cap=slot_cap,
        start_count_2=sc2,
        src_rows=src_rows,
        tokens=tokens,
        blocks=blocks,
        slot_order_M=slot_order_M,
        unclamped_group_sizes_e=unclamped_gs,
        overflow_start_count_2=ov_sc2,
        cap=128,
        num_out_tokens=g_tokens,
        top_k=top_k,
        gather_block_size=64,
        reduce_block_size=64,
        out_3d=True,
        window_scores_cap=ws_cap,
        scores_sorted_M=scores_sorted_M,
        fp32_dw_acc=False,
    )
    dx0, ds0, dw13_0, dw2_0 = torch.autograd.grad(
        out0, (x_in, s_in, w13_in, w2_in), grad_out_3d
    )
    for t in (out0, dx0, ds0, dw13_0, dw2_0):
      self.assertEqual(float(t.abs().max().item()), 0.0)

    # 3. Zero-overflow (cap=512 >= count_total): bit-identical to drop path.
    cap_big = 512
    ep_rank_0 = torch.tensor([0], dtype=torch.int32, device=device)
    (
        gs_0,
        tok_cap,
        slot_cap,
        sc2,
        src_rows,
        tokens,
        blocks,
        slot_order_M,
        unclamped_gs,
        ov_sc2,
        ws_cap,
        scores_sorted_M,
    ) = roe_compute_routing_with_overflow_scores(
        ids_flat,
        ep_rank_0,
        scores_flat,
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=g_tokens,
        cap=cap_big,
        reduce_block_size=64,
    )
    x_c = x_all_3d.detach().clone().requires_grad_(True)
    s_c = scores_flat.detach().clone().requires_grad_(True)
    w13_c = w13_base.detach().clone().requires_grad_(True)
    w2_c = w2_base.detach().clone().requires_grad_(True)
    out_c = gmm_v2_swiglu_chunked_combine_mlp(
        x_c,
        s_c,
        w13_c,
        w2_c,
        local_group_sizes_e=gs_0,
        token_ids_sorted_cap=tok_cap,
        window_slot_order_cap=slot_cap,
        start_count_2=sc2,
        src_rows=src_rows,
        tokens=tokens,
        blocks=blocks,
        slot_order_M=slot_order_M,
        unclamped_group_sizes_e=unclamped_gs,
        overflow_start_count_2=ov_sc2,
        cap=cap_big,
        num_out_tokens=g_tokens,
        top_k=top_k,
        gather_block_size=64,
        reduce_block_size=64,
        out_3d=True,
        window_scores_cap=ws_cap,
        scores_sorted_M=scores_sorted_M,
        fp32_dw_acc=False,
    )
    dx_c, ds_c, dw13_c, dw2_c = torch.autograd.grad(
        out_c, (x_c, s_c, w13_c, w2_c), grad_out_3d
    )

    x_d = x_all_3d.detach().clone().requires_grad_(True)
    s_d = scores_flat.detach().clone().requires_grad_(True)
    w13_d = w13_base.detach().clone().requires_grad_(True)
    w2_d = w2_base.detach().clone().requires_grad_(True)
    routed_d = roe_sort_gather(
        x_d,
        tok_cap,
        sc2,
        src_rows,
        tokens,
        blocks,
        cap=cap_big,
        top_k=top_k,
        gather_block_size=64,
        reduce_block_size=64,
    )
    rs_d = roe_row_scales_from_window(s_d, ws_cap, slot_cap, sc2)
    mlp_d = gmm_v2_swiglu_mlp(routed_d, w13_d, w2_d, gs_0, row_scale=rs_d)
    out_d = roe_unsort_reduce(
        mlp_d,
        tok_cap,
        sc2,
        src_rows,
        tokens,
        blocks,
        num_out_tokens=g_tokens,
        top_k=top_k,
        gather_block_size=64,
        reduce_block_size=64,
        out_3d=True,
    )
    dx_d, ds_d, dw13_d, dw2_d = torch.autograd.grad(
        out_d, (x_d, s_d, w13_d, w2_d), grad_out_3d
    )
    torch.testing.assert_close(out_c, out_d, rtol=0, atol=0)
    torch.testing.assert_close(dx_c, dx_d, rtol=0, atol=0)
    torch.testing.assert_close(ds_c, ds_d, rtol=0, atol=0)
    torch.testing.assert_close(dw13_c, dw13_d, rtol=0, atol=0)
    torch.testing.assert_close(dw2_c, dw2_d, rtol=0, atol=0)

    # 3. Activation checkpointing (scan remat calls unpack_hook per saved_tensors
    # access, so _chunked_combine_backward must read ctx.saved_tensors once).
    x_ck = x_all_3d.detach().clone().requires_grad_(True)
    s_ck = scores_flat.detach().clone().requires_grad_(True)
    w13_ck = w13_base.detach().clone().requires_grad_(True)
    w2_ck = w2_base.detach().clone().requires_grad_(True)

    def _ckpt_fn(x_, s_, w13_, w2_):
      return gmm_v2_swiglu_chunked_combine_mlp(
          x_,
          s_,
          w13_,
          w2_,
          local_group_sizes_e=gs_0,
          token_ids_sorted_cap=tok_cap,
          window_slot_order_cap=slot_cap,
          start_count_2=sc2,
          src_rows=src_rows,
          tokens=tokens,
          blocks=blocks,
          slot_order_M=slot_order_M,
          unclamped_group_sizes_e=unclamped_gs,
          overflow_start_count_2=ov_sc2,
          cap=cap_big,
          num_out_tokens=g_tokens,
          top_k=top_k,
          gather_block_size=64,
          reduce_block_size=64,
          out_3d=True,
          window_scores_cap=ws_cap,
          scores_sorted_M=scores_sorted_M,
          fp32_dw_acc=False,
      )

    out_ck = torch.utils.checkpoint.checkpoint(
        _ckpt_fn, x_ck, s_ck, w13_ck, w2_ck, use_reentrant=False
    )
    dx_ck, ds_ck, dw13_ck, dw2_ck = torch.autograd.grad(
        out_ck, (x_ck, s_ck, w13_ck, w2_ck), grad_out_3d
    )
    torch.testing.assert_close(out_ck, out_c, rtol=0, atol=0)
    torch.testing.assert_close(dx_ck, dx_c, rtol=0, atol=0)
    torch.testing.assert_close(ds_ck, ds_c, rtol=0, atol=0)
    torch.testing.assert_close(dw13_ck, dw13_c, rtol=0, atol=0)
    torch.testing.assert_close(dw2_ck, dw2_c, rtol=0, atol=0)

  def test_routed_experts_unified_chunked_gmm_v2_full_moe_parity(self):
    """End-to-end TpuRoutedExperts parity: unified chunked gmm_v2 vs dropless.

    Drives full ``TpuRoutedExperts.forward`` (dispatch AG, routing, unified
    chunk-0 + multi-window overflow tail ``while_loop``, combine RS, and EP
    drop/overflow/received stats) as well as the staged pure-TC pipeline
    (``ep_dispatch_ag_stage`` -> ``ep_gather_experts_reduce_stage`` with
    functional ``experts_params`` -> ``ep_combine_rs_stage``) against an
    uncapped dropless ``TpuRoutedExperts`` on 1 TPU chip.
    """
    device = self.accelerator_device
    num_tokens = 700
    num_experts = 8
    top_k = 4
    d_model = 256
    f_dim = 256
    total_routes = num_tokens * top_k  # 2800; cap=1024 -> 1776 overflow (2 tail windows)

    class _SingleRankEpMesh:
      device_type = "tpu"

      def size(self) -> int:
        return 1

      def get_local_rank(self) -> int:
        return 0

      def get_group(self):
        return None

    def _build_routed(
        *, ep_capacity_factor: float | None, ep_overflow_mode: str
    ) -> TpuRoutedExperts:
      routed = TpuRoutedExperts.Config(
          inner_experts=TpuGroupedExperts.Config(
              dim=d_model,
              hidden_dim=f_dim,
              num_experts=num_experts,
              use_pallas_grouped_mm=True,
              use_kernel_native_weight_layout=True,
              use_gmm_v2=True,
              use_fused_w13=True,
          ),
          token_dispatcher=TpuAllToAllTokenDispatcher.Config(
              num_experts=num_experts,
              top_k=top_k,
              ep_transport="ring_of_experts",
              ep_capacity_factor=ep_capacity_factor,
              ep_overflow_mode=ep_overflow_mode,
              roe_sorted_row_scales=True,
              roe_3d_tokens=True,
          ),
          scale_before_down_proj=True,
      ).build().to(device=device, dtype=torch.bfloat16)
      ep_mesh = _SingleRankEpMesh()
      routed._ep_mesh = ep_mesh
      routed.register_buffer(
          "_ep_local_rank",
          torch.tensor([0], dtype=torch.long, device=device),
          persistent=False,
      )
      routed.token_dispatcher.ep_mesh = ep_mesh
      routed.token_dispatcher.bind_ep_rank_holder(routed)
      return routed

    routed_ref = _build_routed(
        ep_capacity_factor=None, ep_overflow_mode="drop"
    )
    routed_chunked = _build_routed(
        ep_capacity_factor=0.35, ep_overflow_mode="chunked"
    )
    w13_init = _bounded_values(
        (num_experts, d_model, 2 * f_dim), 19, 0.025, device=device
    )
    w2_init = _bounded_values(
        (num_experts, f_dim, d_model), 23, 0.02, device=device
    )
    with torch.no_grad():
      for mod in (routed_ref, routed_chunked):
        mod.inner_experts.w13_ED2F.copy_(w13_init)
        mod.inner_experts.w2_EFD.copy_(w2_init)

    # Skewed routing toward experts 0..3; 2800 total routes vs cap=1024
    # yields 1776 overflow routes across 2 tail windows (1024 + odd 752).
    gen = torch.Generator().manual_seed(7)
    logits = torch.randn((num_tokens, num_experts), generator=gen)
    logits[:, :4] += 2.0
    ids = torch.topk(logits, top_k, dim=-1).indices.to(torch.int32).to(device)
    counts = torch.bincount(ids.reshape(-1), minlength=num_experts).to(
        torch.int32
    )

    x_base = _bounded_values((num_tokens, d_model), 17, 0.05, device=device)
    scores_base = (
        _bounded_values(
            (num_tokens, top_k), 13, 0.1, device=device, dtype=torch.float32
        )
        + 0.3
    )
    grad_out = _bounded_values((num_tokens, d_model), 29, 0.04, device=device)

    # 1. Reference: uncapped dropless TpuRoutedExperts (standard RoE + gmm_v2).
    self.assertFalse(routed_ref._supports_unified_chunked_gmm_v2(x_base))
    x_ref = x_base.detach().clone().requires_grad_(True)
    scores_ref = scores_base.detach().clone().requires_grad_(True)
    out_ref = routed_ref(x_ref, scores_ref, ids, counts)
    dx_ref, dscores_ref, dw13_ref, dw2_ref = torch.autograd.grad(
        out_ref,
        (
            x_ref,
            scores_ref,
            routed_ref.inner_experts.w13_ED2F,
            routed_ref.inner_experts.w2_EFD,
        ),
        grad_out,
    )

    # 2. Full TpuRoutedExperts.forward through _run_unified_chunked_gmm_v2_stage.
    self.assertTrue(routed_chunked._supports_unified_chunked_gmm_v2(x_base))
    self.assertTrue(routed_chunked.supports_chunked_pure_tc_stage(x_base))
    routed_chunked.collect_ep_drop_stats = True
    x_c = x_base.detach().clone().requires_grad_(True)
    scores_c = scores_base.detach().clone().requires_grad_(True)
    with mock.patch.object(
        routed_chunked,
        "_run_unified_chunked_gmm_v2_stage",
        wraps=routed_chunked._run_unified_chunked_gmm_v2_stage,
    ) as spy_unified:
      out_c = routed_chunked(x_c, scores_c, ids, counts)
    self.assertEqual(spy_unified.call_count, 1)
    dx_c, dscores_c, dw13_c, dw2_c = torch.autograd.grad(
        out_c,
        (
            x_c,
            scores_c,
            routed_chunked.inner_experts.w13_ED2F,
            routed_chunked.inner_experts.w2_EFD,
        ),
        grad_out,
    )
    self.assertEqual(
        routed_chunked._last_ep_drop_stats_2.tolist(), [0, total_routes]
    )
    self.assertEqual(
        int(routed_chunked._last_ep_overflow_count.item()), total_routes - 1024
    )
    self.assertEqual(
        int(routed_chunked._last_ep_received_count.item()), total_routes
    )
    for got, ref in (
        (out_c, out_ref),
        (dx_c, dx_ref),
        (dscores_c, dscores_ref),
        (dw13_c, dw13_ref),
        (dw2_c, dw2_ref),
    ):
      torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    # 3. Staged pure-TC pipeline path (LayerStack pipeline-3 stage boundary)
    # with functional experts_params.
    x_s = x_base.detach().clone().requires_grad_(True)
    scores_s = scores_base.detach().clone().requires_grad_(True)
    w13_s = w13_init.detach().clone().requires_grad_(True)
    w2_s = w2_init.detach().clone().requires_grad_(True)
    meta_out = []
    x_all_s, scores_all_s, ids_all_s = routed_chunked.ep_dispatch_ag_stage(
        x_s, scores_s, ids
    )
    partial_s = routed_chunked.ep_gather_experts_reduce_stage(
        x_all_s,
        scores_all_s,
        ids_all_s,
        x_s,
        experts_params={"w13_ED2F": w13_s, "w2_EFD": w2_s},
        metadata_out=meta_out,
    )
    out_s = routed_chunked.ep_combine_rs_stage(partial_s, x_s)
    dx_s, dscores_s, dw13_s, dw2_s = torch.autograd.grad(
        out_s, (x_s, scores_s, w13_s, w2_s), grad_out
    )
    self.assertLen(meta_out, 1)
    self.assertEqual(
        routed_chunked.ep_drop_stats_from_metadata(meta_out, num_tokens).tolist(),
        [0, total_routes, total_routes - 1024, total_routes],
    )
    for got, ref in (
        (out_s, out_c),
        (dx_s, dx_c),
        (dscores_s, dscores_c),
        (dw13_s, dw13_c),
        (dw2_s, dw2_c),
    ):
      torch.testing.assert_close(got, ref, rtol=0, atol=0)

  def test_chunked_combine_mlp_fused_bwd_gather_and_tilings(self):
    """Chunked gmm_v2 with use_fused_bwd_gather=True and tilings (EP>1, odd tail, spies)."""
    self._require_tpu()
    device = self.accelerator_device
    from torchtitan.experiments.tpu.kernels.gmm_v2_swiglu import (
        gmm_v2_swiglu_chunked_combine_mlp,
    )
    from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
        roe_compute_routing_with_overflow_scores,
    )

    torch.manual_seed(7)
    ep_size, ep_rank = 2, 1
    num_local = 4
    num_experts = ep_size * num_local
    g_tokens, top_k, d_model, f_dim = 256, 4, 512, 256
    cap_ov, tail_cap, odd_rem = 256, 128, 37
    expected_local = cap_ov + 2 * tail_cap + odd_rem  # 549
    expected_start = g_tokens * top_k - expected_local  # 475 (> 0)
    cap_full = 640  # >= expected_local -> single-window dropless reference

    x_all_3d = (
        torch.randn(g_tokens, d_model // 128, 128, dtype=torch.bfloat16) * 0.25
    ).to(device)
    scores_gk = torch.softmax(torch.randn(g_tokens, top_k), dim=-1).to(device)
    scores_flat = scores_gk.reshape(-1)

    # Deterministic EP=2 routing with 4 distinct experts per token:
    # 475 routes on rank 0 (experts 0..3) and 549 = 256 + 2*128 + 37 routes on
    # rank 1 (experts 4..7), forcing nonzero start_abs=475 and 3 tail windows
    # (two full 128-row windows plus a partly filled 37-row final window).
    ids_gk = torch.empty((g_tokens, top_k), dtype=torch.int32)
    ids_gk[0:140] = torch.tensor([0, 4, 5, 6], dtype=torch.int32)
    ids_gk[140:204] = torch.tensor([1, 2, 4, 7], dtype=torch.int32)
    ids_gk[204:205] = torch.tensor([0, 1, 2, 7], dtype=torch.int32)
    ids_gk[205:256] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    ids_flat = ids_gk.reshape(-1).to(device)
    ep_rank_t = torch.tensor([ep_rank], dtype=torch.int32, device=device)

    w13_base = (
        torch.randn(num_local, d_model, 2 * f_dim, dtype=torch.bfloat16) * 0.1
    ).to(device)
    w2_base = (
        torch.randn(num_local, f_dim, d_model, dtype=torch.bfloat16) * 0.1
    ).to(device)
    grad_out_3d = (
        torch.randn(g_tokens, d_model // 128, 128, dtype=torch.bfloat16) * 0.25
    ).to(device)
    tilings = GmmV2SwigluTilings(
        w13_fwd=(128, 256, 128),
        w13_remat=(128, 256, 256),
        w2_fwd=(128, 256, 256),
        w13_dgrad=(128, 256, 256),
        tgmm_w13=(128, 256, 256),
        tgmm_w2=(128, 256, 256),
    )
    expected_tile_spec = tilings.to_tile_spec()

    # Verify _resolve_tiles honors tile_spec overrides directly (not ignored).
    resolved = gmm_v2_swiglu._resolve_tiles(
        cap_ov, d_model, f_dim, expected_tile_spec
    )
    self.assertEqual(
        (resolved[0].tile_m, resolved[0].tile_k, resolved[0].tile_n),
        (128, 256, 128),
    )
    for idx in (1, 2, 4, 5, 6):
      self.assertEqual(
          (resolved[idx].tile_m, resolved[idx].tile_k, resolved[idx].tile_n),
          (128, 256, 256),
      )

    # Independent eager float32 dropless reference (no shared Pallas/routing).
    x_e = (
        x_all_3d.detach()
        .float()
        .reshape(g_tokens, d_model)
        .requires_grad_(True)
    )
    s_e = scores_flat.detach().float().requires_grad_(True)
    w13_e = w13_base.detach().float().requires_grad_(True)
    w2_e = w2_base.detach().float().requires_grad_(True)
    out_e = torch.zeros((g_tokens, d_model), dtype=torch.float32, device=device)
    local_offset = ep_rank * num_local
    for e in range(num_local):
      slots = torch.nonzero(
          ids_flat == (local_offset + e), as_tuple=False
      ).squeeze(-1)
      tok_idx = slots // top_k
      h13 = x_e[tok_idx] @ w13_e[e]
      gate, up = h13.chunk(2, dim=-1)
      y_e = (F.silu(gate) * up * s_e[slots].unsqueeze(-1)) @ w2_e[e]
      out_e = out_e.index_add(0, tok_idx, y_e)
    out_e_3d = out_e.reshape(g_tokens, d_model // 128, 128)
    dx_e, ds_e, dw13_e, dw2_e = torch.autograd.grad(
        out_e_3d, (x_e, s_e, w13_e, w2_e), grad_out_3d.float()
    )
    eager_ref = (
        out_e_3d,
        dx_e.reshape(g_tokens, d_model // 128, 128),
        ds_e,
        dw13_e,
        dw2_e,
    )

    def _route(cap: int):
      return roe_compute_routing_with_overflow_scores(
          ids_flat,
          ep_rank_t,
          scores_flat,
          num_experts=num_experts,
          ep_size=ep_size,
          top_k=top_k,
          num_out_tokens=g_tokens,
          cap=cap,
          reduce_block_size=64,
      )

    def _run(routing, cap: int, fused: bool, t_cfg, *, fp32_dw_acc: bool = False):
      (
          gs_0,
          tok_cap,
          slot_cap,
          sc2,
          src_rows,
          tokens,
          blocks,
          slot_order_M,
          unclamped_gs,
          ov_sc2,
          ws_cap,
          scores_sorted_M,
      ) = routing
      x_ = x_all_3d.detach().clone().requires_grad_(True)
      s_ = scores_flat.detach().clone().requires_grad_(True)
      w13_ = w13_base.detach().clone().requires_grad_(True)
      w2_ = w2_base.detach().clone().requires_grad_(True)
      out = gmm_v2_swiglu_chunked_combine_mlp(
          x_,
          s_,
          w13_,
          w2_,
          local_group_sizes_e=gs_0,
          token_ids_sorted_cap=tok_cap,
          window_slot_order_cap=slot_cap,
          start_count_2=sc2,
          src_rows=src_rows,
          tokens=tokens,
          blocks=blocks,
          slot_order_M=slot_order_M,
          unclamped_group_sizes_e=unclamped_gs,
          overflow_start_count_2=ov_sc2,
          cap=cap,
          num_out_tokens=g_tokens,
          top_k=top_k,
          gather_block_size=64,
          reduce_block_size=64,
          out_3d=True,
          window_scores_cap=ws_cap,
          scores_sorted_M=scores_sorted_M,
          fp32_dw_acc=fp32_dw_acc,
          use_fused_bwd_gather=fused,
          overflow_tail_cap=tail_cap,
          tilings=t_cfg,
      )
      dx, ds, dw13, dw2 = torch.autograd.grad(
          out, (x_, s_, w13_, w2_), grad_out_3d
      )
      return out, dx, ds, dw13, dw2

    # 1. Independent large-cap single-window dropless reference (0 tail windows).
    routing_full = _route(cap_full)
    ov_sc2_full = routing_full[9]
    self.assertEqual(int(ov_sc2_full[0].item()), expected_start)
    self.assertEqual(int(ov_sc2_full[1].item()), expected_local)
    self.assertLessEqual(int(ov_sc2_full[1].item()), cap_full)
    single_window_ref = _run(routing_full, cap_full, fused=False, t_cfg=None)
    fused_zero_ov = _run(routing_full, cap_full, fused=True, t_cfg=tilings)
    for r_e, r_s, g in zip(
        eager_ref, single_window_ref, fused_zero_ov, strict=True
    ):
      torch.testing.assert_close(g.float(), r_s.float(), rtol=2e-2, atol=2e-2)
      torch.testing.assert_close(g.float(), r_e.float(), rtol=3e-2, atol=3e-2)

    # 2. Multi-window overflow (EP=2, start_abs=475, 3 tail windows incl. 37-row
    #    partial tail) with trace-time spies verifying fused bwd gather and
    #    tile_spec reach both chunk 0 and the overflow tail body.
    routing_ov = _route(cap_ov)
    ov_sc2_ov = routing_ov[9]
    start_abs = int(ov_sc2_ov[0].item())
    count_total = int(ov_sc2_ov[1].item())
    self.assertEqual(start_abs, expected_start)
    self.assertEqual(count_total, expected_local)
    num_tail_windows = math.ceil((count_total - cap_ov) / tail_cap)
    self.assertEqual(num_tail_windows, 3)

    unfused_ov = _run(routing_ov, cap_ov, fused=False, t_cfg=None)
    with (
        mock.patch.object(
            gmm_v2_swiglu,
            "_gmm_v2_swiglu_fused_bwd_gather_impl",
            wraps=gmm_v2_swiglu._gmm_v2_swiglu_fused_bwd_gather_impl,
        ) as spy_fused_bwd,
        mock.patch.object(
            gmm_v2_swiglu,
            "_resolve_tiles",
            wraps=gmm_v2_swiglu._resolve_tiles,
        ) as spy_resolve_tiles,
    ):
      fused_ov = _run(routing_ov, cap_ov, fused=True, t_cfg=tilings)

    # Chunk 0 backward + while_loop overflow tail backward both trace the fused
    # helper and pass the custom tile_spec.
    self.assertEqual(spy_fused_bwd.call_count, 2)
    for call in spy_fused_bwd.call_args_list:
      self.assertEqual(call.kwargs.get("tile_spec"), expected_tile_spec)
    self.assertGreaterEqual(spy_resolve_tiles.call_count, 4)
    tile_specs_seen = [
        call.kwargs["tile_spec"]
        if "tile_spec" in call.kwargs
        else (call.args[3] if len(call.args) > 3 else "")
        for call in spy_resolve_tiles.call_args_list
    ]
    self.assertTrue(
        all(ts == expected_tile_spec for ts in tile_specs_seen),
        f"Expected all _resolve_tiles calls to receive {expected_tile_spec!r}, "
        f"got {tile_specs_seen!r}",
    )

    for r_e, r_s, r_u, g in zip(
        eager_ref, single_window_ref, unfused_ov, fused_ov, strict=True
    ):
      torch.testing.assert_close(g.float(), r_u.float(), rtol=2e-2, atol=2e-2)
      torch.testing.assert_close(g.float(), r_s.float(), rtol=2e-2, atol=2e-2)
      torch.testing.assert_close(g.float(), r_e.float(), rtol=3e-2, atol=3e-2)

    # 3. Multi-window overflow with fp32_dw_acc=True (FP32 chunk-0 + tail acc).
    fused_ov_fp32 = _run(
        routing_ov, cap_ov, fused=True, t_cfg=tilings, fp32_dw_acc=True
    )
    for r_e, r_s, g in zip(
        eager_ref, single_window_ref, fused_ov_fp32, strict=True
    ):
      torch.testing.assert_close(g.float(), r_s.float(), rtol=2e-2, atol=2e-2)
      torch.testing.assert_close(g.float(), r_e.float(), rtol=3e-2, atol=3e-2)

  @parameterized.named_parameters(
      (
          "deepseek_v3_fused_bwd_gather",
          7168,
          2048,
          True,
          GmmV2SwigluTilings(
              w13_fwd=(512, 7168, 512, 2),
              w13_remat=(512, 7168, 1024, 2),
              w2_fwd=(768, 2048, 3584, 2),
              w2_dgrad=(512, 1792, 2048, 3),
              w13_dgrad=(512, 4096, 1792, 3),
              tgmm_w13=(768, 1024, 4096),
              tgmm_w2=(768, 1024, 3584),
          ),
      ),
      ("qwen35_unfused_bwd", 4096, 1024, False, None),
  )
  def test_chunked_combine_mlp_production_fp32_overflow_vmem_compile(
      self, d_model, f_dim, use_fused_bwd_gather, tilings
  ):
    """Production D/F shapes compile & run FP32 chunk-0 + overflow tail on TPU7x."""
    self._require_tpu()
    device = self.accelerator_device
    from torchtitan.experiments.tpu.kernels.gmm_v2_swiglu import (
        gmm_v2_swiglu_chunked_combine_mlp,
    )
    from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
        roe_compute_routing_with_overflow_scores,
    )

    torch.manual_seed(11)
    num_local = 2
    g_tokens, top_k = 768, 2
    cap_ov, tail_cap = 1024, 768  # 1536 routes -> chunk 0 (1024) + 1 tail window
    x_all_3d = (
        torch.randn(g_tokens, d_model // 128, 128, dtype=torch.bfloat16) * 0.1
    ).to(device)
    scores_flat = (
        torch.softmax(torch.randn(g_tokens, top_k), dim=-1).reshape(-1).to(device)
    )
    ids_flat = (
        torch.tensor([0, 1], dtype=torch.int32)
        .repeat(g_tokens)
        .to(device)
    )
    ep_rank_t = torch.tensor([0], dtype=torch.int32, device=device)
    w13 = (
        torch.randn(num_local, d_model, 2 * f_dim, dtype=torch.bfloat16) * 0.05
    ).to(device).requires_grad_(True)
    w2 = (
        torch.randn(num_local, f_dim, d_model, dtype=torch.bfloat16) * 0.05
    ).to(device).requires_grad_(True)
    grad_out_3d = (
        torch.randn(g_tokens, d_model // 128, 128, dtype=torch.bfloat16) * 0.1
    ).to(device)

    (
        gs_0,
        tok_cap,
        slot_cap,
        sc2,
        src_rows,
        tokens,
        blocks,
        slot_order_M,
        unclamped_gs,
        ov_sc2,
        ws_cap,
        scores_sorted_M,
    ) = roe_compute_routing_with_overflow_scores(
        ids_flat,
        ep_rank_t,
        scores_flat,
        num_experts=num_local,
        ep_size=1,
        top_k=top_k,
        num_out_tokens=g_tokens,
        cap=cap_ov,
        reduce_block_size=64,
    )
    x_in = x_all_3d.detach().clone().requires_grad_(True)
    s_in = scores_flat.detach().clone().requires_grad_(True)
    out = gmm_v2_swiglu_chunked_combine_mlp(
        x_in,
        s_in,
        w13,
        w2,
        local_group_sizes_e=gs_0,
        token_ids_sorted_cap=tok_cap,
        window_slot_order_cap=slot_cap,
        start_count_2=sc2,
        src_rows=src_rows,
        tokens=tokens,
        blocks=blocks,
        slot_order_M=slot_order_M,
        unclamped_group_sizes_e=unclamped_gs,
        overflow_start_count_2=ov_sc2,
        cap=cap_ov,
        num_out_tokens=g_tokens,
        top_k=top_k,
        gather_block_size=64,
        reduce_block_size=64,
        out_3d=True,
        window_scores_cap=ws_cap,
        scores_sorted_M=scores_sorted_M,
        fp32_dw_acc=True,
        use_fused_bwd_gather=use_fused_bwd_gather,
        overflow_tail_cap=tail_cap,
        tilings=tilings,
    )
    grads = torch.autograd.grad(out, (x_in, s_in, w13, w2), grad_out_3d)
    for t in (out, *grads):
      self.assertTrue(torch.isfinite(t).all().item())


  @parameterized.named_parameters(
      # Group ends mid-sublane, an empty group, and rows past the count.
      ("unaligned_groups", [100, 0, 333, 400], False, (256, 256, 256)),
      ("one_row_groups", [1, 15, 17, 991], False, (256, 256, 512)),
      ("transpose_rhs", [100, 0, 333, 400], True, (256, 256, 256)),
      # The DeepSeek-V3 bf16 recipe's W2 forward and dX tiles at D = 7168
      # (`_DSV3_BF16_GMM_V2_TILINGS` w2_fwd, w13_dgrad): 28 and 14 lane rows.
      (
          "recipe_w2_fwd",
          [700, 0, 413, 300],
          False,
          (768, 2048, 3584),
          (1536, 2048, 7168),
      ),
      (
          "recipe_w13_dgrad",
          [300, 211, 0, 500],
          False,
          (512, 4096, 1792),
          (1024, 4096, 7168),
      ),
  )
  def test_token_layout_gmm_matches_2d_gmm_bitwise(
      self, group_sizes, transpose_rhs, tiles, sizes=(1024, 256, 512)
  ):
    """The 3-D token-layout store holds the 2-D gmm_v2 output's bits."""
    self._require_tpu()
    device = self.accelerator_device
    torch.manual_seed(3)
    size_m, size_k, size_n = sizes
    lhs = torch.randn(size_m, size_k, dtype=torch.bfloat16).to(device)
    rhs_shape = (4, size_n, size_k) if transpose_rhs else (4, size_k, size_n)
    rhs = (torch.randn(rhs_shape, dtype=torch.bfloat16) * 0.1).to(device)
    gs = torch.tensor(group_sizes, dtype=torch.int32, device=device)
    ref_3d, out_3d = _gmm_v2_token_layout_probe(
        lhs, rhs, gs, transpose_rhs, *tiles
    )
    self.assertEqual(tuple(out_3d.shape), (size_m, size_n // 128, 128))
    count = sum(group_sizes)
    # Rows past the count are left unwritten; gather-reduce never reads them.
    self.assertTrue(
        torch.equal(
            out_3d[:count].view(torch.int16), ref_3d[:count].view(torch.int16)
        )
    )

  @parameterized.parameters(False, True)
  def test_chunked_combine_mlp_gmm_token_layout_is_bitwise(
      self, use_fused_bwd_gather
  ):
    """gmm_token_layout changes no value or gradient and drops both repacks."""
    self._require_tpu()
    device = self.accelerator_device
    from torchtitan.experiments.tpu.kernels.gmm_v2_swiglu import (
        gmm_v2_swiglu_chunked_combine_mlp,
    )
    from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
        roe_compute_routing_with_overflow_scores,
    )

    torch.manual_seed(11)
    ep_size, ep_rank, num_local = 2, 1, 4
    g_tokens, top_k, d_model, f_dim = 256, 4, 512, 256
    cap, tail_cap = 256, 128
    x_all_3d = (
        torch.randn(g_tokens, d_model // 128, 128, dtype=torch.bfloat16) * 0.25
    ).to(device)
    scores_gk = torch.softmax(torch.randn(g_tokens, top_k), dim=-1)
    scores_flat = scores_gk.reshape(-1).to(device)
    # 549 routes reach rank 1 (experts 4..7): chunk 0 plus 3 overflow windows,
    # so the unchanged tail path runs too.
    ids_gk = torch.empty((g_tokens, top_k), dtype=torch.int32)
    ids_gk[0:140] = torch.tensor([0, 4, 5, 6], dtype=torch.int32)
    ids_gk[140:204] = torch.tensor([1, 2, 4, 7], dtype=torch.int32)
    ids_gk[204:205] = torch.tensor([0, 1, 2, 7], dtype=torch.int32)
    ids_gk[205:256] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    routing = roe_compute_routing_with_overflow_scores(
        ids_gk.reshape(-1).to(device),
        torch.tensor([ep_rank], dtype=torch.int32, device=device),
        scores_flat,
        num_experts=ep_size * num_local,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=g_tokens,
        cap=cap,
        reduce_block_size=64,
    )
    w13 = (
        torch.randn(num_local, d_model, 2 * f_dim, dtype=torch.bfloat16) * 0.1
    ).to(device)
    w2 = (
        torch.randn(num_local, f_dim, d_model, dtype=torch.bfloat16) * 0.1
    ).to(device)
    grad_out_3d = (
        torch.randn(g_tokens, d_model // 128, 128, dtype=torch.bfloat16) * 0.25
    ).to(device)
    # tile_n of w2_fwd / w13_dgrad must divide d_model for the 3-D store.
    tilings = GmmV2SwigluTilings(
        w13_fwd=(128, 256, 128),
        w13_remat=(128, 256, 256),
        w2_fwd=(128, 256, 256),
        w2_dgrad=(128, 256, 256),
        w13_dgrad=(128, 256, 256),
        tgmm_w13=(128, 256, 256),
        tgmm_w2=(128, 256, 256),
    )

    def _run(gmm_token_layout: bool):
      (
          gs_0,
          tok_cap,
          slot_cap,
          sc2,
          src_rows,
          tokens,
          blocks,
          slot_order_M,
          unclamped_gs,
          ov_sc2,
          ws_cap,
          scores_sorted_M,
      ) = routing
      inputs = [
          t.detach().clone().requires_grad_(True)
          for t in (x_all_3d, scores_flat, w13, w2)
      ]
      out = gmm_v2_swiglu_chunked_combine_mlp(
          *inputs,
          local_group_sizes_e=gs_0,
          token_ids_sorted_cap=tok_cap,
          window_slot_order_cap=slot_cap,
          start_count_2=sc2,
          src_rows=src_rows,
          tokens=tokens,
          blocks=blocks,
          slot_order_M=slot_order_M,
          unclamped_group_sizes_e=unclamped_gs,
          overflow_start_count_2=ov_sc2,
          cap=cap,
          num_out_tokens=g_tokens,
          top_k=top_k,
          gather_block_size=64,
          reduce_block_size=64,
          out_3d=True,
          window_scores_cap=ws_cap,
          scores_sorted_M=scores_sorted_M,
          use_fused_bwd_gather=use_fused_bwd_gather,
          gmm_token_layout=gmm_token_layout,
          overflow_tail_cap=tail_cap,
          tilings=tilings,
      )
      return (out,) + torch.autograd.grad(out, inputs, grad_out_3d)

    self.assertGreater(int(routing[9][1].item()), cap)  # overflow tail runs
    ref = _run(gmm_token_layout=False)
    with mock.patch.object(
        ragged_gather_tc,
        "_repack_2d_to_3d_valid_tc",
        wraps=ragged_gather_tc._repack_2d_to_3d_valid_tc,
    ) as spy_repack:
      got = _run(gmm_token_layout=True)
    self.assertEqual(spy_repack.call_count, 0)
    bits = {2: torch.int16, 4: torch.int32}
    for name, r, g in zip(("out", "dx", "dscores", "dw13", "dw2"), ref, got):
      self.assertEqual(r.dtype, g.dtype, name)
      int_dtype = bits[r.element_size()]
      self.assertTrue(torch.equal(r.view(int_dtype), g.view(int_dtype)), name)


if __name__ == "__main__":
  absltest.main()
