"""Unit tests for chunked FP8 linear softmax cross-entropy loss."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn.functional as F

from torchtitan.experiments.tpu.components import loss as tpu_loss
from torchtitan.experiments.tpu.kernels import fp8_linear_ce
from torchtitan.experiments.tpu.kernels import linear_softmax_cross_entropy_loss as lce


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
  diff = np.linalg.norm(actual.astype(np.float64) - ref.astype(np.float64))
  denom = max(float(np.linalg.norm(ref.astype(np.float64))), 1e-8)
  return float(diff / denom)


class Fp8LinearCeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("sum_chunked", "sum", 16, None, 1.0),
      ("mean_chunked", "mean", 16, None, 1.0),
      ("none_chunked", "none", 16, None, 1.0),
      ("sum_softcap", "sum", 16, 30.0, 0.5),
  )
  def test_fwd_bwd_matches_fp32_reference(
      self, reduction, b_block_size, soft_cap, output_multiplier
  ):
    torch.manual_seed(0)
    rows, hidden, vocab = 32, 128, 256
    x = (torch.randn(rows, hidden) * 0.25).bfloat16().float()
    w = (torch.randn(hidden, vocab) * 0.25).bfloat16().float()
    labels = torch.randint(0, vocab, (rows,), dtype=torch.int64)
    dout = (
        torch.randn(rows)
        if reduction == "none"
        else torch.tensor([1.0], dtype=torch.float32)
    )

    xr = x.clone().requires_grad_(True)
    wr = w.clone().requires_grad_(True)
    logits = xr @ wr
    if output_multiplier != 1.0:
      logits = logits * output_multiplier
    if soft_cap is not None:
      logits = soft_cap * torch.tanh(logits / soft_cap)
    ref_loss = F.cross_entropy(logits, labels, reduction=reduction)
    if reduction == "none":
      (ref_loss * dout).sum().backward()
    else:
      (ref_loss * dout.squeeze()).backward()
    ref_lse = torch.logsumexp(logits.detach(), dim=-1)

    x_j = jnp.asarray(x.numpy(), dtype=jnp.bfloat16)
    w_j = jnp.asarray(w.numpy(), dtype=jnp.bfloat16)
    lbl_j = jnp.asarray(labels.numpy(), dtype=jnp.int32)
    dout_j = jnp.asarray(dout.numpy(), dtype=jnp.float32)

    loss_j, lse_j = fp8_linear_ce.fp8_linear_ce_fwd(
        x_j,
        lbl_j,
        w_j,
        b_block_size=b_block_size,
        reduction=reduction,
        soft_cap=soft_cap,
        output_multiplier=output_multiplier,
        interpret=True,
    )
    dx_j, dw_j = fp8_linear_ce.fp8_linear_ce_bwd(
        dout_j,
        lse_j,
        x_j,
        lbl_j,
        w_j,
        b_block_size=b_block_size,
        reduction=reduction,
        soft_cap=soft_cap,
        output_multiplier=output_multiplier,
        interpret=True,
    )

    loss_np = np.asarray(loss_j, dtype=np.float32)
    lse_np = np.asarray(lse_j, dtype=np.float32)
    dx_np = np.asarray(dx_j, dtype=np.float32)
    dw_np = np.asarray(dw_j, dtype=np.float32)

    self.assertTrue(np.all(np.isfinite(loss_np)))
    self.assertTrue(np.all(np.isfinite(lse_np)))
    self.assertTrue(np.all(np.isfinite(dx_np)))
    self.assertTrue(np.all(np.isfinite(dw_np)))

    ref_loss_np = ref_loss.detach().numpy().reshape(loss_np.shape)
    self.assertLess(_rel_l2(loss_np, ref_loss_np), 0.03)
    self.assertLess(_rel_l2(lse_np, ref_lse.numpy()), 0.03)
    self.assertLess(_rel_l2(dx_np, xr.grad.numpy()), 0.08)
    self.assertLess(_rel_l2(dw_np, wr.grad.numpy()), 0.08)

  def test_ignored_rows_contribute_zero_grad_w(self):
    torch.manual_seed(1)
    rows, hidden, vocab = 16, 128, 64
    x = torch.randn(rows, hidden) * 0.25
    x[:4] = 0.0  # matches pallas_cross_entropy_loss masking of IGNORE_INDEX
    w = torch.randn(hidden, vocab) * 0.25
    labels = torch.randint(0, vocab, (rows,), dtype=torch.int32)
    labels[:4] = 0

    x_j = jnp.asarray(x.numpy(), dtype=jnp.bfloat16)
    w_j = jnp.asarray(w.numpy(), dtype=jnp.bfloat16)
    lbl_j = jnp.asarray(labels.numpy(), dtype=jnp.int32)

    loss_full, lse_full = fp8_linear_ce.fp8_linear_ce_fwd(
        x_j, lbl_j, w_j, b_block_size=16, reduction="sum", interpret=True
    )
    _, dw_full = fp8_linear_ce.fp8_linear_ce_bwd(
        jnp.ones((1,), jnp.float32),
        lse_full,
        x_j,
        lbl_j,
        w_j,
        b_block_size=16,
        reduction="sum",
        interpret=True,
    )
    _, lse_active = fp8_linear_ce.fp8_linear_ce_fwd(
        x_j[4:], lbl_j[4:], w_j, b_block_size=12, reduction="sum", interpret=True
    )
    _, dw_active = fp8_linear_ce.fp8_linear_ce_bwd(
        jnp.ones((1,), jnp.float32),
        lse_active,
        x_j[4:],
        lbl_j[4:],
        w_j,
        b_block_size=12,
        reduction="sum",
        interpret=True,
    )
    self.assertTrue(np.all(np.isfinite(np.asarray(loss_full))))
    self.assertLess(
        _rel_l2(np.asarray(dw_full, np.float32), np.asarray(dw_active, np.float32)),
        0.02,
    )

  def test_config_wiring_and_op_name_isolation(self):
    tiles = (1024, 512, 2048)
    # pylint: disable=protected-access
    bf16_names = lce._get_loss_op_names("sum", "mosaic_tpu", *tiles)
    self.assertEqual(
        lce._get_loss_op_names("sum", "mosaic_tpu", *tiles, use_fp8=False),
        bf16_names,
    )
    fp8_names = lce._get_loss_op_names(
        "sum", "mosaic_tpu", *tiles, use_fp8=True
    )
    self.assertNotEqual(fp8_names, bf16_names)
    # pylint: enable=protected-access

    cfg = tpu_loss.PallasCrossEntropyLoss.Config(
        implementation="xla", use_fp8=True
    )
    loss_fn = cfg.build()
    self.assertTrue(loss_fn.use_fp8)
    with mock.patch.object(
        lce, "linear_softmax_cross_entropy_loss", return_value=torch.zeros(())
    ) as patched:
      loss_fn.fn(
          (torch.zeros(4, 8), torch.zeros(8, 16)),
          torch.zeros(4, dtype=torch.int64),
      )
    patched.assert_called_once()
    self.assertTrue(patched.call_args.kwargs["use_fp8"])


if __name__ == "__main__":
  absltest.main()
