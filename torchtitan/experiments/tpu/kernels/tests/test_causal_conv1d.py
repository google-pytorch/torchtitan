"""Accelerator tests for the Pallas depthwise causal conv1d + SiLU kernels."""

import contextlib
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
import numpy as np
import torch
from torch.distributed.tensor import DTensor
import torch.nn.functional as F
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.testing import base_device_test
from torchtitan.experiments.tpu.testing import test_utils
from torchtitan.experiments.tpu.kernels import causal_conv1d
from torchtitan.experiments.tpu.kernels import pallas_vmem


def _reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
  """``silu(conv1d)`` with left zero padding, in the inputs' dtype."""
  width = weight.shape[-1]
  y = F.conv1d(
      F.pad(x.transpose(1, 2), (width - 1, 0)), weight, groups=x.shape[-1]
  )
  return F.silu(y.transpose(1, 2))


def _relative_l2_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
  denom = expected.norm().clamp_min(1e-8)
  return float((actual - expected).norm() / denom)


class CausalConv1dTest(base_device_test.BaseAcceleratorDeviceTest):

  def _require_tpu(self) -> torch.device:
    dev = self.accelerator_device
    if dev.type != "tpu":
      self.skipTest("Pallas causal_conv1d kernels are TPU-only.")
    return dev

  @parameterized.named_parameters(
      dict(
          testcase_name="_bf16_one_block",
          batch=2,
          seq_len=64,
          channels=128,
          width=4,
          dtype=torch.bfloat16,
      ),
      # Several channel blocks, a batch of 3 (dw accumulates across it) and a
      # sequence that is not a power of 2.
      dict(
          testcase_name="_bf16_blocks",
          batch=3,
          seq_len=1032,
          channels=384,
          width=4,
          dtype=torch.bfloat16,
      ),
      dict(
          testcase_name="_bf16_min_tile_w1",
          batch=1,
          seq_len=8,
          channels=128,
          width=1,
          dtype=torch.bfloat16,
      ),
      dict(
          testcase_name="_bf16_w3",
          batch=2,
          seq_len=16,
          channels=128,
          width=3,
          dtype=torch.bfloat16,
      ),
      dict(
          testcase_name="_bf16_max_width8",
          batch=2,
          seq_len=64,
          channels=128,
          width=8,
          dtype=torch.bfloat16,
      ),
      dict(
          testcase_name="_fp32_exact",
          batch=2,
          seq_len=64,
          channels=256,
          width=4,
          dtype=torch.float32,
      ),
  )
  def test_matches_conv1d_forward_and_backward(
      self,
      batch: int,
      seq_len: int,
      channels: int,
      width: int,
      dtype: torch.dtype,
  ):
    dev = self._require_tpu()
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    self.addCleanup(torch.set_float32_matmul_precision, prev_prec)

    torch.manual_seed(0)
    x = torch.randn(batch, seq_len, channels, dtype=torch.float64)
    weight = torch.randn(channels, 1, width, dtype=torch.float64) * 0.5
    grad = torch.randn(batch, seq_len, channels, dtype=torch.float64)
    x_ref = x.clone().requires_grad_()
    w_ref = weight.clone().requires_grad_()
    out_ref = _reference(x_ref, w_ref)
    grads_ref = torch.autograd.grad(out_ref, (x_ref, w_ref), grad)

    x_dev = x.to(dev, dtype).requires_grad_()
    w_dev = weight.to(dev, dtype).requires_grad_()
    self.assertTrue(causal_conv1d.supports(x_dev, w_dev))
    out = causal_conv1d.causal_conv_silu(x_dev, w_dev)
    grads = torch.autograd.grad(out, (x_dev, w_dev), grad.to(dev, dtype))

    tol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    self.assertEqual(out.dtype, dtype)
    self.assertLess(_relative_l2_error(out.double().cpu(), out_ref), tol)
    for name, actual, expected in zip(
        ("x", "weight"), grads, grads_ref, strict=True
    ):
      self.assertEqual(actual.dtype, dtype, name)
      self.assertLess(
          _relative_l2_error(actual.double().cpu(), expected), tol, name
      )

  def test_bf16_biased_dw_accumulation_and_mixed_fp32_weight(self):
    """Tests fp32 dw accumulation over 16K biased tokens and fp32 weights."""
    dev = self._require_tpu()
    torch.manual_seed(1)
    batch, seq_len, channels, width = 8, 2048, 128, 4
    x = (torch.randn(batch, seq_len, channels) + 0.5).bfloat16()
    weight = (0.5 * torch.randn(channels, 1, width)).float()
    grad = (torch.randn(batch, seq_len, channels) + 0.25).bfloat16()

    x_ref = x.double().requires_grad_()
    w_ref = weight.double().requires_grad_()
    out_ref = _reference(x_ref, w_ref)
    dx_ref, dw_ref = torch.autograd.grad(out_ref, (x_ref, w_ref), grad.double())

    x_dev = x.to(dev).requires_grad_()
    w_dev = weight.to(dev).requires_grad_()
    self.assertTrue(causal_conv1d.supports(x_dev, w_dev))
    out = causal_conv1d.causal_conv_silu(x_dev, w_dev)
    dx, dw = torch.autograd.grad(out, (x_dev, w_dev), grad.to(dev))
    self.assertEqual(dx.dtype, torch.bfloat16)
    self.assertEqual(dw.dtype, torch.float32)
    self.assertLess(_relative_l2_error(dx.double().cpu(), dx_ref), 1e-2)
    self.assertLess(_relative_l2_error(dw.double().cpu(), dw_ref), 2e-3)

  def test_ctx8k_strip_on_tpu7x(self):
    """Tests S=8192 bf16 strips on TPU7x (skipped on smaller-VMEM TPUs)."""
    dev = self._require_tpu()
    gen = pallas_vmem.tpu_generation()
    if gen is None or gen < 7:
      self.skipTest("S=8192 bf16 causal_conv1d requires TPU >= v7 VMEM.")
    torch.manual_seed(2)
    x_dev = torch.randn(2, 8192, 128, device=dev, dtype=torch.bfloat16)
    w_dev = torch.randn(128, 1, 4, device=dev, dtype=torch.bfloat16) * 0.5
    self.assertTrue(causal_conv1d.supports(x_dev, w_dev))
    x_ref = x_dev.double().cpu().requires_grad_()
    w_ref = w_dev.double().cpu().requires_grad_()
    grad = torch.randn(2, 8192, 128, dtype=torch.bfloat16)
    out_ref = _reference(x_ref, w_ref)
    dx_ref, dw_ref = torch.autograd.grad(out_ref, (x_ref, w_ref), grad.double())

    x_in = x_dev.detach().requires_grad_()
    w_in = w_dev.detach().requires_grad_()
    out = causal_conv1d.causal_conv_silu(x_in, w_in)
    dx, dw = torch.autograd.grad(out, (x_in, w_in), grad.to(dev))
    self.assertLess(_relative_l2_error(out.double().cpu(), out_ref), 1e-2)
    self.assertLess(_relative_l2_error(dx.double().cpu(), dx_ref), 1e-2)
    self.assertLess(_relative_l2_error(dw.double().cpu(), dw_ref), 2e-3)

  @parameterized.parameters(32768, 65536)
  def test_tiled_long_strips_on_tpu7x(self, seq_len: int):
    """Tests halo-tiled S=32768 and S=65536 bf16 strips on TPU7x."""
    dev = self._require_tpu()
    gen = pallas_vmem.tpu_generation()
    if gen is None or gen < 7:
      self.skipTest("Long-strip TPU7x causal_conv1d test requires TPU >= v7.")
    torch.manual_seed(4)
    x_dev = torch.randn(2, seq_len, 256, device=dev, dtype=torch.bfloat16)
    w_dev = torch.randn(256, 1, 4, device=dev, dtype=torch.bfloat16) * 0.5
    self.assertTrue(causal_conv1d.supports(x_dev, w_dev))
    x_ref = x_dev.double().cpu().requires_grad_()
    w_ref = w_dev.double().cpu().requires_grad_()
    grad = torch.randn(2, seq_len, 256, dtype=torch.bfloat16)
    out_ref = _reference(x_ref, w_ref)
    dx_ref, dw_ref = torch.autograd.grad(out_ref, (x_ref, w_ref), grad.double())

    x_in = x_dev.detach().requires_grad_()
    w_in = w_dev.detach().requires_grad_()
    out = causal_conv1d.causal_conv_silu(x_in, w_in)
    dx, dw = torch.autograd.grad(out, (x_in, w_in), grad.to(dev))
    self.assertLess(_relative_l2_error(out.double().cpu(), out_ref), 1e-2)
    self.assertLess(_relative_l2_error(dx.double().cpu(), dx_ref), 1e-2)
    self.assertLess(_relative_l2_error(dw.double().cpu(), dw_ref), 2e-3)

  @parameterized.named_parameters(
      ("single_tile", 128, ((31, 64), (63,))),
      # 8192 rows run as several segmented tiles (4096 rows on TPU7x, 2048 on
      # v6): documents start just before, on and just after a tile edge.
      ("tile_edges", 8192, ((4095, 4096, 4097), (4000, 8191))),
  )
  def test_segmented_matches_reference(self, seq_len, seg_starts):
    """Tests packed-document segment_ids forward and backward on TPU."""
    dev = self._require_tpu()
    torch.manual_seed(5)
    bs, channels, width = 2, 128, 4
    x = torch.randn(bs, seq_len, channels, dtype=torch.bfloat16)
    w = torch.randn(channels, 1, width, dtype=torch.bfloat16) * 0.5
    grad = torch.randn(bs, seq_len, channels, dtype=torch.bfloat16)
    seg = torch.zeros(bs, seq_len, dtype=torch.int32)
    for b_idx, starts in enumerate(seg_starts):
      for i, start in enumerate(starts):
        seg[b_idx, start:] = i + 1

    x_ref = x.double().requires_grad_()
    w_ref = w.double().requires_grad_()
    ref_parts = []
    for b_idx in range(bs):
      row_out = torch.zeros(seq_len, channels, dtype=torch.float64)
      for sid in seg[b_idx].unique():
        idx = (seg[b_idx] == sid).nonzero(as_tuple=True)[0]
        sub = _reference(x_ref[b_idx : b_idx + 1, idx], w_ref)[0]
        row_out[idx] = sub
      ref_parts.append(row_out)
    out_ref = torch.stack(ref_parts, dim=0)
    dx_ref, dw_ref = torch.autograd.grad(
        out_ref, (x_ref, w_ref), grad.double()
    )

    x_dev = x.to(dev).requires_grad_()
    w_dev = w.to(dev).requires_grad_()
    seg_dev = seg.to(dev)
    self.assertTrue(causal_conv1d.supports(x_dev, w_dev, seg_dev))
    out = causal_conv1d.causal_conv_silu(x_dev, w_dev, seg_dev)
    dx, dw = torch.autograd.grad(out, (x_dev, w_dev), grad.to(dev))
    self.assertLess(_relative_l2_error(out.double().cpu(), out_ref), 1e-2)
    self.assertLess(_relative_l2_error(dx.double().cpu(), dx_ref), 1e-2)
    self.assertLess(_relative_l2_error(dw.double().cpu(), dw_ref), 2e-3)

  def test_noncontiguous_partial_grads_and_fullgraph_compile(self):
    """Tests non-contiguous views, single-leaf grads, and torch.compile."""
    dev = self._require_tpu()
    self.addCleanup(torch._dynamo.reset)  # pylint: disable=protected-access
    torch.manual_seed(3)
    base_x = torch.randn(2, 32, 256, device=dev, dtype=torch.bfloat16)
    x_slice = base_x[:, :16, :128]
    self.assertFalse(x_slice.is_contiguous())
    weight = torch.randn(128, 1, 4, device=dev, dtype=torch.bfloat16) * 0.5
    grad = torch.randn(2, 16, 128, device=dev, dtype=torch.bfloat16)

    for x_req in (True, False):
      x_in = x_slice.detach().requires_grad_(x_req)
      w_in = weight.detach().requires_grad_(not x_req)
      leaf = x_in if x_req else w_in
      (g_actual,) = torch.autograd.grad(
          causal_conv1d.causal_conv_silu(x_in, w_in), leaf, grad
      )
      x_ref = x_slice.detach().double().cpu().requires_grad_(x_req)
      w_ref = weight.detach().double().cpu().requires_grad_(not x_req)
      leaf_ref = x_ref if x_req else w_ref
      (g_ref,) = torch.autograd.grad(
          _reference(x_ref, w_ref), leaf_ref, grad.double().cpu()
      )
      self.assertLess(_relative_l2_error(g_actual.double().cpu(), g_ref), 1e-2)

    compiled = torch.compile(
        causal_conv1d.causal_conv_silu, backend="aot_eager", fullgraph=True
    )
    x_c = x_slice.detach().requires_grad_()
    w_c = weight.detach().requires_grad_()
    out_c = compiled(x_c, w_c)
    out_e = causal_conv1d.causal_conv_silu(x_c, w_c)
    torch.testing.assert_close(out_c.cpu(), out_e.cpu())

  def test_supports_and_validation(self):
    cpu_x = torch.zeros(1, 8, 128, dtype=torch.bfloat16)
    cpu_w = torch.zeros(128, 1, 4, dtype=torch.bfloat16)
    self.assertFalse(causal_conv1d.supports(cpu_x, cpu_w))
    with self.assertRaisesRegex(ValueError, "Unsupported inputs"):
      causal_conv1d.causal_conv_silu(cpu_x, cpu_w)

    dev = self.accelerator_device
    x_ok = torch.zeros(1, 8, 128, device=dev, dtype=torch.bfloat16)
    w_ok = torch.zeros(128, 1, 4, device=dev, dtype=torch.bfloat16)
    bad_cases = (
        (torch.zeros(1, 8, 96, device=dev, dtype=torch.bfloat16), w_ok[:96]),
        (torch.zeros(1, 6, 128, device=dev, dtype=torch.bfloat16), w_ok),
        (torch.zeros(0, 8, 128, device=dev, dtype=torch.bfloat16), w_ok),
        (torch.zeros(1, 0, 128, device=dev, dtype=torch.bfloat16), w_ok),
        (torch.zeros(1, 16392, 128, device=dev, dtype=torch.bfloat16), w_ok),
        (torch.zeros(1, 8, 128, device=dev, dtype=torch.float64), w_ok),
        (
            torch.zeros(1, 8, 128, device=dev, dtype=torch.bfloat16),
            torch.zeros(128, 2, 4, device=dev, dtype=torch.bfloat16),
        ),
        (
            torch.zeros(1, 8, 128, device=dev, dtype=torch.bfloat16),
            torch.zeros(128, 1, 9, device=dev, dtype=torch.bfloat16),
        ),
    )
    fake_tpu_dev = SimpleNamespace(type="tpu", index=0)
    with (
        contextlib.nullcontext()
        if dev.type == "tpu"
        else mock.patch.object(
            torch.Tensor, "device", new=property(lambda _self: fake_tpu_dev)
        )
    ):
      self.assertTrue(causal_conv1d.supports(x_ok, w_ok))
      for tiled_s in (16384, 32768, 65536):
        self.assertTrue(
            causal_conv1d.supports(
                torch.zeros(1, tiled_s, 128, device=dev, dtype=torch.bfloat16),
                w_ok,
            )
        )
      for bad_x, bad_w in bad_cases:
        self.assertFalse(causal_conv1d.supports(bad_x, bad_w))
      # `allow_tiled` / `allow_segmented` turn off the tiled and segmented
      # kernels (`PallasCausalConv1d.Config.tiled` / `.segmented`).
      long_x = torch.zeros(1, 16384, 128, device=dev, dtype=torch.bfloat16)
      self.assertFalse(
          causal_conv1d.supports(long_x, w_ok, allow_tiled=False)
      )
      self.assertIn(
          "allow_tiled=False",
          causal_conv1d.unsupported_reason(long_x, w_ok, allow_tiled=False),
      )
      self.assertTrue(causal_conv1d.supports(x_ok, w_ok, allow_tiled=False))
      seg_ok = torch.zeros(1, 8, device=dev, dtype=torch.int32)
      self.assertTrue(causal_conv1d.supports(x_ok, w_ok, seg_ok))
      self.assertFalse(
          causal_conv1d.supports(x_ok, w_ok, seg_ok, allow_segmented=False)
      )
      self.assertIn(
          "allow_segmented=False",
          causal_conv1d.unsupported_reason(
              x_ok, w_ok, seg_ok, allow_segmented=False
          ),
      )
      self.assertTrue(
          causal_conv1d.supports(x_ok, w_ok, allow_segmented=False)
      )
      with self.assertRaisesRegex(ValueError, "allow_segmented=False"):
        causal_conv1d.causal_conv_silu(
            x_ok, w_ok, seg_ok, allow_segmented=False
        )

    fake_dtensor = mock.MagicMock(spec=DTensor)
    self.assertFalse(causal_conv1d.supports(fake_dtensor, w_ok))
    self.assertFalse(causal_conv1d.supports(cpu_x.to(dev), fake_dtensor))

    with mock.patch.object(pallas_vmem, "tpu_generation", return_value=5):
      self.assertEqual(
          causal_conv1d._max_supported_seq_len(torch.bfloat16),  # pylint: disable=protected-access
          2048,
      )
      self.assertEqual(
          causal_conv1d._max_supported_seq_len(torch.float32),  # pylint: disable=protected-access
          1024,
      )
    with mock.patch.object(pallas_vmem, "tpu_generation", return_value=7):
      self.assertEqual(
          causal_conv1d._max_supported_seq_len(torch.bfloat16),  # pylint: disable=protected-access
          8192,
      )
      self.assertEqual(
          causal_conv1d._max_supported_seq_len(torch.float32),  # pylint: disable=protected-access
          4096,
      )
      self.assertEqual(
          causal_conv1d._max_supported_seq_len(torch.bfloat16, width=8),  # pylint: disable=protected-access
          4096,
      )

    with mock.patch.object(
        causal_conv1d.pltpu,
        "get_tpu_info",
        side_effect=ValueError("Unsupported TPU device kind: cpu"),
    ):
      self.assertIsNone(
          causal_conv1d._vmem_limit_bytes()  # pylint: disable=protected-access
      )


_PALLAS_CALL = pl.pallas_call


def _interpret_pallas_call(*args, **kwargs):
  """``pl.pallas_call`` in interpret mode (no Mosaic compiler params)."""
  kwargs.pop("compiler_params", None)
  return _PALLAS_CALL(*args, interpret=True, **kwargs)


def _jax_reference(x, w_WC, seg_BS):
  """Segment-aware ``silu(causal_conv(x))`` for ``[B, S, C]`` and ``[W, C]``."""
  seq_len = x.shape[1]
  width = w_WC.shape[0]
  z = x * w_WC[width - 1]
  for k in range(width - 1):
    shift = width - 1 - k
    shifted = jnp.pad(x, ((0, 0), (shift, 0), (0, 0)))[:, :seq_len]
    if seg_BS is not None:
      shifted_seg = jnp.pad(
          seg_BS, ((0, 0), (shift, 0)), constant_values=-1
      )[:, :seq_len]
      shifted = jnp.where((shifted_seg == seg_BS)[..., None], shifted, 0.0)
    z = z + shifted * w_WC[k]
  return z * jax.nn.sigmoid(z)


class CausalConv1dInterpretTest(parameterized.TestCase):
  """CPU Pallas-interpret checks of the halo-tiled and segmented kernels.

  The per-dtype VMEM sequence limit is patched down to 512 rows so short
  inputs exercise multi-tile halos, including document boundaries on, just
  before and just after tile edges.
  """

  def setUp(self):
    super().setUp()
    # CPU-only: these tests create JAX arrays and devices, which would claim
    # the TPU system with JAX's options before torch_tpu creates its PjRt
    # client, failing the TPU tests in the same process ("options in the
    # parameter list does not match the one of the existing tpu system").
    if (
        test_utils.resolve_device_type()
        != device_type.AcceleratorDeviceType.CPU
    ):
      self.skipTest("Pallas-interpret tests run with --device=cpu only.")

  def _run(self, seq_len, width, seg_starts):
    batch, channels = 2, 128
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seq_len + width), 3)
    x = jax.random.normal(k1, (batch, seq_len, channels), jnp.float32)
    w_WC = jax.random.normal(k2, (width, channels), jnp.float32) * 0.5
    g = jax.random.normal(k3, (batch, seq_len, channels), jnp.float32)
    seg_BS = None
    if seg_starts is not None:
      seg = np.zeros((batch, seq_len), np.int32)
      for b, starts in enumerate(seg_starts):
        for i, start in enumerate(starts):
          seg[b, start:] = i + 1
      seg_BS = jnp.asarray(seg)
    with (
        jax.default_device(jax.devices("cpu")[0]),
        mock.patch.object(
            causal_conv1d.pl, "pallas_call", _interpret_pallas_call
        ),
        mock.patch.object(
            causal_conv1d, "_jax_max_seq_len", return_value=512
        ),
    ):
      if seg_BS is None:
        out = causal_conv1d.causal_conv_silu_fwd_jax(x, w_WC)
        dx, dw = causal_conv1d.causal_conv_silu_bwd_jax(x, w_WC, g)
      else:
        out = causal_conv1d.causal_conv_silu_seg_fwd_jax(x, w_WC, seg_BS)
        dx, dw = causal_conv1d.causal_conv_silu_seg_bwd_jax(
            x, w_WC, seg_BS, g
        )
      ref_out, vjp = jax.vjp(
          lambda x_, w_: _jax_reference(x_, w_, seg_BS), x, w_WC
      )
      ref_dx, ref_dw = vjp(g)
    for got, want in ((out, ref_out), (dx, ref_dx), (dw, ref_dw)):
      np.testing.assert_allclose(
          np.asarray(got), np.asarray(want), rtol=1e-4, atol=1e-4
      )

  @parameterized.parameters(1, 2, 4, 8)
  def test_tiled_whole_rows(self, width):
    self._run(2048, width, None)

  @parameterized.parameters(1, 2, 4, 8)
  def test_tiled_segments_across_tile_edges(self, width):
    self._run(2048, width, [[1, 511, 512, 1022, 1536], [513, 1025, 2047]])

  def test_single_tile_segments(self):
    self._run(128, 4, [[31, 64], [63]])


if __name__ == "__main__":
  absltest.main()
