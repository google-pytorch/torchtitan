"""MaxLean's fused Qwen3 attention-block kernels vs torchtitan's path, at the Qwen3-235B shape.

One Qwen3-235B decoder block as the scan recipe builds it (packed Q/K/V, Tokamax Splash with
splash_tbwd, [B, L] block layout), with a small dense feed-forward in place of the MoE, on packed
documents. The fused block must match the unpatched one in the output and in every gradient.
Needs one TPU chip.
"""

import copy
import dataclasses
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import nn
from torchtitan.experiments.tpu import workarounds
from torchtitan.experiments.tpu.components.bld_layout import apply_bld_layout
from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len
from torchtitan.experiments.tpu.kernels.maxlean_qwen3 import attention_block as ab
from torchtitan.experiments.tpu.qwen3 import config_registry
from torchtitan.models.common.attention import segment_ids_from_positions
from torchtitan.models.common.config_utils import make_ffn_config

# Packed documents per 4096-token row; boundaries fall inside 128- and 512-token blocks.
_DOCUMENTS = (
    (4096,),
    (300, 517, 77, 1154, 2048),
    (1000, 48, 3048),
    (4000, 96),
)


def _positions() -> torch.Tensor:
  rows = [_DOCUMENTS[b % len(_DOCUMENTS)] for b in range(ab.BATCH)]
  return torch.cat([torch.arange(n) for row in rows for n in row]).int()


class _Model(nn.Module):

  def __init__(self, block):
    super().__init__()
    self.layers = nn.ModuleList([block])


def _build(device) -> _Model:
  cfg = config_registry.qwen3_moe_235b_scan()
  cfg.splash_attention_kernel.use_transposed_bwd = True
  layer = dataclasses.replace(
      cfg.model.layers[0],
      moe=None,
      feed_forward=make_ffn_config(
          dim=ab.DIM, hidden_dim=256, w1_param_init={}, w2w3_param_init={}
      ),
  )
  model = _Model(layer.build())
  workarounds.use_tokamax_splash_attention_patch(model, cfg.splash_attention_kernel)
  assert apply_bld_layout(model) == 1
  with torch.no_grad():
    for name, p in model.named_parameters():
      if name.endswith("norm.weight"):
        p.copy_(1 + 0.1 * torch.randn(p.shape))
      else:
        p.copy_(0.02 * torch.randn(p.shape))
  return model.to(device=device, dtype=torch.bfloat16)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
  a, b = a.float(), b.float()
  return ((a - b).norm() / b.norm()).item()


class FusedAttentionBlockTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="attn_in", attn_out_kernels=False),
      dict(testcase_name="attn_in_and_out", attn_out_kernels=True),
  )
  def test_matches_unfused_block(self, attn_out_kernels):
    torch.manual_seed(0)
    device = torch.device("tpu")
    ref = _build(device)
    fused = copy.deepcopy(ref)
    assert ab.use_fused_attention_patch(fused, attn_out_kernels=attn_out_kernels) == 1

    positions = _positions().to(device)
    segment_ids = segment_ids_from_positions(positions)
    x = torch.randn(ab.TOKENS, ab.DIM, dtype=torch.bfloat16).to(device)
    dy = torch.randn(ab.TOKENS, ab.DIM, dtype=torch.bfloat16).to(device)

    results = []
    for model in (ref, fused):
      xi = x.clone().requires_grad_(True)
      with (
          set_unflatten_seq_len(ab.SEQ_LEN),
          mock.patch.object(ab, "attn_in", wraps=ab.attn_in) as attn_in,
          mock.patch.object(ab, "attn_out", wraps=ab.attn_out) as attn_out,
      ):
        y = model.layers[0](xi, None, positions, segment_ids)
      self.assertEqual(attn_in.call_count, int(model is fused))
      self.assertEqual(attn_out.call_count, int(model is fused and attn_out_kernels))
      y.backward(dy)
      grads = {n: p.grad.cpu() for n, p in model.named_parameters()}
      results.append((y.detach().cpu(), xi.grad.cpu(), grads))

    (y_ref, dx_ref, g_ref), (y, dx, g) = results
    errors = {"y": _rel(y, y_ref), "dx": _rel(dx, dx_ref)}
    errors.update({n: _rel(g[n], g_ref[n]) for n in g_ref})
    for name, err in errors.items():
      print(f"  rel error {name}: {err:.2e}")
    # bf16 rounding of the same math in a different order: about one bf16 ulp (2^-8) on a
    # fraction of elements.
    for name, err in errors.items():
      self.assertLess(err, 1e-2, name)


class PatchTest(absltest.TestCase):

  def test_patches_blocks_without_parameters(self):
    """With `compile.use_scan_layers` the blocks own no parameters when patched (layer_stack.py)."""
    with torch.device("meta"):
      model = _Model(config_registry.qwen3_moe_235b_scan().model.layers[0].build())
    for module in model.modules():
      for name in [n for n, p in module._parameters.items() if p is not None]:
        del module._parameters[name]
    self.assertEqual(ab.use_fused_attention_patch(model, attn_out_kernels=False), 1)

class RefusalTest(absltest.TestCase):

  def test_refuses_other_shapes(self):
    x = torch.zeros(1024, ab.DIM, dtype=torch.bfloat16)
    self.assertIn(
        "generated for", ab.call_unsupported_reason(x, torch.zeros(1024), None)
    )

if __name__ == "__main__":
  absltest.main()
