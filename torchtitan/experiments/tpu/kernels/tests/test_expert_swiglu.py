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

"""Tests for the count-bounded expert SwiGLU kernels."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn.functional as F
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.kernels import expert_swiglu as expert_swiglu_lib
from torchtitan.experiments.tpu.testing import base_device_test


def _eager_swiglu(gate_RF, up_RF, row_scale_R):
  """The experts' expression, op by op: every bf16 rounding happens."""
  hidden_RF = F.silu(gate_RF) * up_RF
  return (hidden_RF.float() * row_scale_R.reshape(-1, 1)).to(hidden_RF.dtype)


def _xla_swiglu_fwd(gate, up, row_scale):
  """The experts' expression op for op; jitted, XLA rounds it once."""
  g = gate.astype(jnp.float32)
  silu = (g / (jnp.exp(-g) + 1.0)).astype(jnp.bfloat16)
  return ((silu * up).astype(jnp.float32) * row_scale[:, None]).astype(
      jnp.bfloat16
  )


def _xla_swiglu_bwd(dh, gate, up, row_scale):
  """Autograd's backward of the expression, op for op, for JAX to jit."""
  dh32 = dh.astype(jnp.float32)
  t = (dh32 * row_scale[:, None]).astype(jnp.bfloat16)
  g = gate.astype(jnp.float32)
  den = jnp.exp(-g) + 1.0
  sig = 1.0 / den
  dgate = (
      (t * up).astype(jnp.float32) * (sig * (g * (1.0 - sig) + 1.0))
  ).astype(jnp.bfloat16)
  silu = (g / den).astype(jnp.bfloat16)
  dscale = jnp.sum(dh32 * (silu * up).astype(jnp.float32), axis=1)
  return dgate, t * silu, dscale


class ExpertSwigluTest(base_device_test.BaseAcceleratorDeviceTest):

  def test_tiling_divides_rows_and_features_and_fits_vmem(self):
    vmem_limit = 32 * 1024 * 1024
    for is_bwd in (False, True):
      with self.subTest(is_bwd=is_bwd):
        block, f_chunk = expert_swiglu_lib._choose_tiling(  # pylint: disable=protected-access
            4096, 1024, vmem_limit, is_bwd=is_bwd
        )
        self.assertEqual(4096 % block, 0)
        self.assertEqual(1024 % f_chunk, 0)
        self.assertEqual(f_chunk % 128, 0)
    for rows, f in ((4096, 1000), (1000, 1024)):
      self.assertIsNone(
          expert_swiglu_lib._choose_tiling(rows, f, vmem_limit, is_bwd=False)  # pylint: disable=protected-access
      )

  def test_falls_back_to_the_expression_off_tpu(self):
    torch.manual_seed(0)
    gate = torch.randn(256, 256, dtype=torch.bfloat16)
    up = torch.randn(256, 256, dtype=torch.bfloat16)
    scale = torch.rand(256)
    counts = torch.tensor([100, 28], dtype=torch.int32)
    torch.testing.assert_close(
        expert_swiglu_lib.expert_swiglu(gate, up, counts, row_scale_R=scale),
        _eager_swiglu(gate, up, scale),
        rtol=0,
        atol=0,
    )

  def test_matches_eager_on_routed_rows_and_zeroes_the_aligned_tail(self):
    """Bit for bit with the op-by-op expression (the default rounding).

    The routing-weight gradient is checked against XLA's row reduction over
    the whole buffer, as the compiled graph sums it (eager PyTorch sums the
    rows in another order). Rows past sum(counts) are stale (NaN here) and
    must not leak anywhere.
    """
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("The Pallas expert SwiGLU kernels require TPU.")
    dev = self.accelerator_device
    num_rows, f_dim = 4096, 512
    for count, row_align in (
        (0, 512), (1, 512), (700, 512), (1024, 1024), (2600, 1024), (4096, 512),
    ):
      with self.subTest(count=count, row_align=row_align):
        generator = torch.Generator().manual_seed(count)
        stale = torch.arange(num_rows).reshape(-1, 1) >= count
        nan = torch.tensor(float("nan"))

        def rand(*shape, stale_nan=True):
          v = torch.randn(*shape, generator=generator)
          return (torch.where(stale, nan, v) if stale_nan else v).to(
              torch.bfloat16
          ).to(dev)

        gate, up, grad = (rand(num_rows, f_dim) for _ in range(3))
        scale = (0.1 + torch.rand(num_rows, generator=generator)).to(dev)
        quarter = count // 4
        counts_e = torch.tensor(
            [quarter, quarter, quarter, count - 3 * quarter],
            dtype=torch.int32,
            device=dev,
        )
        aligned = min(-(-count // row_align) * row_align, num_rows)

        gate_k, up_k, scale_k = (
            t.clone().requires_grad_(True) for t in (gate, up, scale)
        )
        out = expert_swiglu_lib.expert_swiglu(
            gate_k, up_k, counts_e, row_scale_R=scale_k, row_align=row_align
        )
        dgate, dup, dscale = torch.autograd.grad(
            out, (gate_k, up_k, scale_k), grad
        )
        for name, value in (("out", out), ("dgate", dgate), ("dup", dup)):
          self.assertTrue(bool((value[count:aligned] == 0).all()), f"{name} tail")
        self.assertTrue(bool((dscale[count:] == 0).all()))
        if count == 0:
          continue

        gate_r, up_r, scale_r = (
            t[:count].clone().requires_grad_(True) for t in (gate, up, scale)
        )
        out_r = _eager_swiglu(gate_r, up_r, scale_r)
        dgate_r, dup_r = torch.autograd.grad(out_r, (gate_r, up_r), grad[:count])
        unscaled = np.zeros((num_rows, f_dim), np.float32)
        unscaled[:count] = (F.silu(gate_r) * up_r).float().detach().cpu().numpy()
        dh = np.zeros((num_rows, f_dim), np.float32)
        dh[:count] = grad[:count].float().cpu().numpy()
        dscale_r = np.array(
            jax.jit(lambda a, b: jnp.sum(a * b, axis=1))(dh, unscaled)
        )[:count]
        for name, a, b in (
            ("out", out[:count].float().cpu(), out_r.float().cpu()),
            ("dgate", dgate[:count].float().cpu(), dgate_r.float().cpu()),
            ("dup", dup[:count].float().cpu(), dup_r.float().cpu()),
            ("dscale", dscale[:count].cpu(), torch.from_numpy(dscale_r)),
        ):
          bad = int((a != b).sum())
          self.assertEqual(bad, 0, f"{name}: {bad} elements differ")

  def test_default_matches_the_compiled_expression(self):
    """Bit for bit with the expression compiled for TPU, on routed rows.

    The compiled forward and backward keep the bf16 rounding after each op.
    """
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("The Pallas expert SwiGLU kernels require TPU.")
    self.addCleanup(torch._dynamo.reset)  # pylint: disable=protected-access
    dev = self.accelerator_device
    num_rows, f_dim, count = 4096, 1024, 2600
    generator = torch.Generator().manual_seed(0)
    gate, up, grad = (
        (2.0 * torch.randn(num_rows, f_dim, generator=generator))
        .to(torch.bfloat16)
        .to(dev)
        for _ in range(3)
    )
    scale = (0.05 + torch.rand(num_rows, generator=generator)).to(dev)
    counts_e = torch.tensor([650] * 4, dtype=torch.int32, device=dev)

    gate_c, up_c, scale_c = (
        t.clone().requires_grad_(True) for t in (gate, up, scale)
    )
    compiled = torch.compile(
        _eager_swiglu, fullgraph=True, backend="tpu", dynamic=False
    )
    out_c = compiled(gate_c, up_c, scale_c)
    grads_c = torch.autograd.grad(out_c, (gate_c, up_c, scale_c), grad)
    gate_k, up_k, scale_k = (
        t.clone().requires_grad_(True) for t in (gate, up, scale)
    )
    out_k = expert_swiglu_lib.expert_swiglu(
        gate_k, up_k, counts_e, row_scale_R=scale_k, row_align=1024
    )
    grads_k = torch.autograd.grad(out_k, (gate_k, up_k, scale_k), grad)
    for name, a, b in zip(
        ("out", "dgate", "dup", "dscale"),
        (out_k, *grads_k),
        (out_c, *grads_c),
        strict=True,
    ):
      a = a[:count].detach().float().cpu()
      b = b[:count].detach().float().cpu()
      bad = int((a != b).sum())
      self.assertEqual(bad, 0, f"{name}: {bad} elements differ")

  def test_single_rounding_matches_the_jax_jitted_expression(self):
    """``per_op_rounding=False`` is bit for bit with JAX's jit, on routed rows.

    XLA fuses the expression and its backward and, with excess precision
    allowed (JAX's default), drops the bf16 roundings between the ops.
    """
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("The Pallas expert SwiGLU kernels require TPU.")
    dev = self.accelerator_device
    num_rows, f_dim = 4096, 1024
    xla_fwd = jax.jit(_xla_swiglu_fwd)
    xla_bwd = jax.jit(_xla_swiglu_bwd)
    for count, row_align in ((700, 512), (2600, 1024), (4096, 512)):
      with self.subTest(count=count, row_align=row_align):
        generator = torch.Generator().manual_seed(count)
        gate, up, grad = (
            (2.0 * torch.randn(num_rows, f_dim, generator=generator)).to(
                torch.bfloat16
            )
            for _ in range(3)
        )
        scale = 0.05 + torch.rand(num_rows, generator=generator)
        quarter = count // 4
        counts_e = torch.tensor(
            [quarter, quarter, quarter, count - 3 * quarter], dtype=torch.int32
        )
        gate_k, up_k, scale_k = (
            t.to(dev).requires_grad_(True) for t in (gate, up, scale)
        )
        out = expert_swiglu_lib.expert_swiglu(
            gate_k, up_k, counts_e.to(dev), row_scale_R=scale_k,
            row_align=row_align, per_op_rounding=False,
        )
        dgate, dup, dscale = torch.autograd.grad(
            out, (gate_k, up_k, scale_k), grad.to(dev)
        )

        def as_jax(t):
          return jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)

        scale_j = jnp.asarray(scale.numpy())
        ref_out = xla_fwd(as_jax(gate), as_jax(up), scale_j)
        ref_dgate, ref_dup, ref_dscale = xla_bwd(
            as_jax(grad), as_jax(gate), as_jax(up), scale_j
        )
        for name, a, b in (
            ("out", out, ref_out),
            ("dgate", dgate, ref_dgate),
            ("dup", dup, ref_dup),
            ("dscale", dscale, ref_dscale),
        ):
          a = a[:count].detach().float().cpu().numpy()
          b = np.asarray(b[:count], np.float32)
          bad = int((a != b).sum())
          self.assertEqual(bad, 0, f"{name}: {bad} elements differ")


if __name__ == "__main__":
  absltest.main()
