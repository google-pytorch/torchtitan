# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TPU tests of the production overflow tail (``roe_overflow_tail``).

Runs the ``tt_moe::roe_overflow_fwd`` / ``tt_moe::roe_overflow_bwd`` jax_ops
on device exactly as ``ep_overflow_mode="chunked"`` does: compiled
(non-interpret) megablox ``gmm``/``tgmm`` on BF16 operands inside the
``lax.while_loop``, at the default matmul precision. Forward and backward are
compared against the FP32 PyTorch reference (``overflow_tail_reference``) on
the CPU. Skipped off TPU (``--device=tpu`` runs them).
"""

from absl.testing import absltest
from absl.testing import parameterized
import torch

from torchtitan.experiments.tpu.components.ep_overflow import (
    EpOverflowRouting,
    overflow_tail_reference,
)
from torchtitan.experiments.tpu.distributed import (
    accelerator_device_type as device_type,
)
from torchtitan.experiments.tpu.testing import base_device_test
from torchtitan.experiments.tpu.testing.roe_reference import local_routing


def _relative_l2_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
  return float(
      (actual.double().cpu() - expected.double().cpu()).norm()
      / expected.double().cpu().norm().clamp_min(1e-12)
  )


def _case(
    seed: int,
    *,
    windows: str,
    g: int = 512,
    top_k: int = 4,
    e: int = 4,
    dim: int = 256,
    hidden: int = 512,
    cap: int = 256,
    start_offset: int = 0,
):
  """Random tail inputs; ``windows`` is ``"several"`` or ``"none"``."""
  gen = torch.Generator().manual_seed(seed)
  m = g * top_k
  if windows == "several":
    # Every route on this rank's experts: m routes, m / cap - 1 tail windows.
    ids = torch.randint(0, e, (m,), generator=gen)
  else:
    # Few local routes (all other routes go to another rank's experts).
    ids = torch.full((m,), e, dtype=torch.long)
    ids[: cap // 2] = torch.randint(0, e, (cap // 2,), generator=gen)
  slot_order, gs, count = local_routing(ids, torch.tensor([0]), e)
  if start_offset:
    slot_order = torch.cat(
        [torch.zeros(start_offset, dtype=slot_order.dtype), slot_order]
    )
  return dict(
      x_all=torch.randn(g, dim, generator=gen),
      scores=torch.rand(m, generator=gen) + 0.1,
      w1=0.05 * torch.randn(e, dim, hidden, generator=gen),
      w3=0.05 * torch.randn(e, dim, hidden, generator=gen),
      w2=0.05 * torch.randn(e, hidden, dim, generator=gen),
      partial=torch.randn(g, dim, generator=gen),
      slot_order=slot_order.to(torch.int32),
      gs=gs.to(torch.int32),
      count=count.to(torch.int32),
      cap=cap,
      top_k=top_k,
      start_offset=start_offset,
  )


def _routing(c, x_all, scores, device):
  return EpOverflowRouting(
      x_all_G=x_all,
      scores_flat_M=scores,
      slot_order_M=c["slot_order"].to(device),
      group_sizes_e=c["gs"].to(device),
      count_total=c["count"].to(device),
      cap=c["cap"],
      top_k=c["top_k"],
      start_offset=(
          torch.tensor(c["start_offset"], dtype=torch.int32, device=device)
          if c["start_offset"]
          else None
      ),
  )


class RoEOverflowTailTpuTest(base_device_test.BaseAcceleratorDeviceTest):

  def setUp(self):
    super().setUp()
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("The production overflow tail jax_ops require TPU.")

  @parameterized.named_parameters(
      ("several_windows_fp32_weights", "several", torch.float32, 0),
      ("several_windows_bf16_weights", "several", torch.bfloat16, 0),
      ("several_windows_start_offset", "several", torch.bfloat16, 384),
      ("no_windows_fp32_weights", "none", torch.float32, 0),
      ("no_windows_bf16_weights", "none", torch.bfloat16, 0),
  )
  def test_tail_fwd_bwd_matches_reference(
      self, windows, weight_dtype, start_offset
  ):
    # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels.roe_overflow_tc import (
        roe_overflow_tail,
    )

    dev = self.accelerator_device
    c = _case(0, windows=windows, start_offset=start_offset)
    count, cap = int(c["count"]), c["cap"]
    if windows == "several":
      self.assertGreater(count, 2 * cap)
    else:
      self.assertLessEqual(count, cap)

    # Production dtypes: BF16 tokens and partial combine, FP32 scores.
    x_bf16 = c["x_all"].bfloat16()
    partial_bf16 = c["partial"].bfloat16()
    weights = [c[k].to(weight_dtype) for k in ("w1", "w3", "w2")]
    leaves = [
        t.to(dev).requires_grad_()
        for t in (partial_bf16, x_bf16, c["scores"], *weights)
    ]
    out = roe_overflow_tail(
        leaves[0],
        _routing(c, leaves[1], leaves[2], dev),
        tuple(leaves[3:]),
        "silu",
    )
    grad_out = torch.randn(
        out.shape, generator=torch.Generator().manual_seed(1)
    )
    grads = torch.autograd.grad(out, leaves, grad_out.bfloat16().to(dev))
    self.assertEqual(out.dtype, torch.bfloat16)
    for got, leaf in zip(grads, leaves):
      self.assertEqual(got.dtype, leaf.dtype)
      self.assertEqual(got.shape, leaf.shape)

    out_cpu = out.detach().cpu()
    self.assertTrue(torch.isfinite(out_cpu.float()).all())
    if windows == "none":
      # Zero loop iterations: partial passes through, no tail gradients.
      torch.testing.assert_close(out_cpu, partial_bf16, rtol=0, atol=0)
      for got in grads[1:]:
        self.assertFalse(got.detach().cpu().float().any())
      # (The reference has no tail either, so it is not computed: its graph
      # would not use x / scores / weights.)
      return

    # FP32 reference on the CPU, from the same BF16-rounded inputs.
    ref_leaves = [
        t.float().requires_grad_()
        for t in (partial_bf16, x_bf16, c["scores"], *weights)
    ]
    ref = overflow_tail_reference(
        ref_leaves[0],
        _routing(c, ref_leaves[1], ref_leaves[2], "cpu"),
        tuple(ref_leaves[3:]),
        "silu",
    )
    ref_grads = torch.autograd.grad(
        ref, ref_leaves, grad_out.bfloat16().float()
    )
    # BF16 gmm operands (as chunk 0) vs an FP32 reference: BF16 accuracy.
    self.assertLess(_relative_l2_error(out_cpu, ref.detach()), 2e-2)
    tail_only = out_cpu.float() - partial_bf16.float()
    self.assertLess(
        _relative_l2_error(tail_only, ref.detach() - partial_bf16.float()),
        2e-2,
    )
    names = ("d_partial", "dx", "d_scores", "dw1", "dw3", "dw2")
    for name, got, want in zip(names, grads, ref_grads):
      got_cpu = got.detach().cpu()
      self.assertTrue(torch.isfinite(got_cpu.float()).all(), name)
      self.assertLess(_relative_l2_error(got_cpu, want), 2e-2, name)

  @parameterized.named_parameters(
      ("several_windows", 0),
      ("several_windows_start_offset", 384),
  )
  def test_weight_grad_sinks_get_fp32_grads(self, start_offset):
    """With ``weight_grad_sinks`` the FP32 sinks get the weight gradients.

    BF16 weights (as with the EP chunk loop's FP32 accumulators): the sinks
    get FP32 gradients matching the FP32 reference, the weights get none, and
    the token / score gradients match the run without sinks.
    """
    # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels.roe_overflow_tc import (
        roe_overflow_tail,
    )

    dev = self.accelerator_device
    c = _case(0, windows="several", start_offset=start_offset)
    self.assertGreater(int(c["count"]), 2 * c["cap"])
    x_bf16 = c["x_all"].bfloat16()
    partial_bf16 = c["partial"].bfloat16()
    weights = [c[k].bfloat16() for k in ("w1", "w3", "w2")]
    grad_out = torch.randn(
        partial_bf16.shape, generator=torch.Generator().manual_seed(1)
    ).bfloat16()

    def run(with_sinks):
      leaves = [
          t.to(dev).requires_grad_()
          for t in (partial_bf16, x_bf16, c["scores"], *weights)
      ]
      sinks = (
          [
              torch.zeros(w.shape, dtype=torch.float32, device=dev)
              .requires_grad_()
              for w in weights
          ]
          if with_sinks
          else []
      )
      out = roe_overflow_tail(
          leaves[0],
          _routing(c, leaves[1], leaves[2], dev),
          tuple(leaves[3:]),
          "silu",
          weight_grad_sinks=tuple(sinks) if with_sinks else None,
      )
      grads = torch.autograd.grad(
          out, leaves + sinks, grad_out.to(dev), allow_unused=True
      )
      return out.detach().cpu(), grads

    out_plain, grads_plain = run(with_sinks=False)
    out_sink_run, grads_sinks = run(with_sinks=True)
    # Same forward; sinks only change where the weight gradients go.
    torch.testing.assert_close(out_sink_run, out_plain, rtol=0, atol=0)
    for i, name in enumerate(("d_partial", "dx", "d_scores")):
      torch.testing.assert_close(
          grads_sinks[i].detach().cpu(),
          grads_plain[i].detach().cpu(),
          rtol=0,
          atol=0,
          msg=name,
      )
    for i in range(3, 6):
      self.assertIsNone(grads_sinks[i])

    ref_leaves = [
        t.float().requires_grad_()
        for t in (partial_bf16, x_bf16, c["scores"], *weights)
    ]
    ref = overflow_tail_reference(
        ref_leaves[0],
        _routing(c, ref_leaves[1], ref_leaves[2], "cpu"),
        tuple(ref_leaves[3:]),
        "silu",
    )
    ref_dw = torch.autograd.grad(ref, ref_leaves[3:], grad_out.float())
    for name, got, want in zip(("dw1", "dw3", "dw2"), grads_sinks[6:], ref_dw):
      got_cpu = got.detach().cpu()
      self.assertEqual(got_cpu.dtype, torch.float32, name)
      self.assertTrue(torch.isfinite(got_cpu).all(), name)
      self.assertLess(_relative_l2_error(got_cpu, want), 2e-2, name)

  @parameterized.named_parameters(
      ("no_overflow", "none", False),
      ("several_windows", "several", False),
      ("several_windows_sinks", "several", True),
  )
  def test_prequantized_fp8_weights_match_dequantized_reference(
      self, windows, with_sinks
  ):
    """Pre-quantized FP8 overflow tail dequantizes in-loop and ignores BF16 weights."""
    # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels.roe_overflow_tc import (
        roe_overflow_tail,
    )

    dev = self.accelerator_device
    c = _case(0, windows=windows)
    x_bf16 = c["x_all"].bfloat16()
    partial_bf16 = c["partial"].bfloat16()
    w1, w3, w2 = [c[k].bfloat16() for k in ("w1", "w3", "w2")]
    grad_out = torch.randn(
        partial_bf16.shape, generator=torch.Generator().manual_seed(1)
    ).bfloat16()

    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    w13_f = torch.cat([w1, w3], dim=-1).float()
    w13_scale = (
        (w13_f.abs().amax(dim=(0, 1)) / fp8_max).clamp(min=1e-12).reshape(1, -1)
    )
    w13_q = (w13_f / w13_scale.reshape(1, 1, -1)).to(torch.float8_e4m3fn)
    w2_f = w2.float()
    w2_scale = (
        (w2_f.abs().amax(dim=(0, 1)) / fp8_max).clamp(min=1e-12).reshape(1, -1)
    )
    w2_q = (w2_f / w2_scale.reshape(1, 1, -1)).to(torch.float8_e4m3fn)

    # NaN-filled BF16 dummy weights prove the TPU op never reads BF16 values.
    nan_weights = [torch.full_like(w, float("nan")) for w in (w1, w3, w2)]
    leaves = [
        t.to(dev).requires_grad_()
        for t in (partial_bf16, x_bf16, c["scores"], *nan_weights)
    ]
    sinks = (
        [
            torch.zeros(w.shape, dtype=torch.float32, device=dev).requires_grad_()
            for w in (w1, w3, w2)
        ]
        if with_sinks
        else []
    )
    prequant = (
        w13_q.to(dev),
        w13_scale.to(dev),
        w2_q.to(dev),
        w2_scale.to(dev),
    )
    out = roe_overflow_tail(
        leaves[0],
        _routing(c, leaves[1], leaves[2], dev),
        tuple(leaves[3:]),
        "silu",
        weight_grad_sinks=tuple(sinks) if with_sinks else None,
        prequantized_weights=prequant,
    )
    grads = torch.autograd.grad(
        out, leaves + sinks, grad_out.to(dev), allow_unused=True
    )
    out_cpu = out.detach().cpu()
    self.assertTrue(torch.isfinite(out_cpu.float()).all())
    if windows == "none":
      torch.testing.assert_close(out_cpu, partial_bf16, rtol=0, atol=0)
      for g_t in grads[1:]:
        if g_t is not None:
          self.assertFalse(g_t.detach().cpu().float().any())
      return

    w1_dq, w3_dq = (w13_q.float() * w13_scale.reshape(1, 1, -1)).chunk(2, dim=-1)
    w2_dq = w2_q.float() * w2_scale.reshape(1, 1, -1)
    ref_leaves = [
        t.float().requires_grad_()
        for t in (partial_bf16, x_bf16, c["scores"], w1_dq, w3_dq, w2_dq)
    ]
    ref = overflow_tail_reference(
        ref_leaves[0],
        _routing(c, ref_leaves[1], ref_leaves[2], "cpu"),
        tuple(ref_leaves[3:]),
        "silu",
    )
    ref_grads = torch.autograd.grad(ref, ref_leaves, grad_out.float())
    self.assertLess(_relative_l2_error(out_cpu, ref.detach()), 2e-2)
    dw_got = grads[6:] if with_sinks else grads[3:6]
    if with_sinks:
      for g_w in grads[3:6]:
        self.assertIsNone(g_w)
      for name, g_s in zip(("dw1", "dw3", "dw2"), dw_got):
        self.assertEqual(g_s.dtype, torch.float32, name)
    for name, got, want in zip(
        ("d_partial", "dx", "d_scores", "dw1", "dw3", "dw2"),
        (*grads[:3], *dw_got),
        ref_grads,
    ):
      got_cpu = got.detach().cpu()
      self.assertTrue(torch.isfinite(got_cpu.float()).all(), name)
      self.assertLess(_relative_l2_error(got_cpu, want), 2e-2, name)


if __name__ == "__main__":
  absltest.main()
