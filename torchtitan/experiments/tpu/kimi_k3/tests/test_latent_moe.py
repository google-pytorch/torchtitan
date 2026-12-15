"""Tests Kimi K3's LatentMoE on TPU against an fp64 PyTorch reference.

The reference is K3's LatentMoE written out with plain tensor ops and a dense
loop over experts: FP32-style router (sigmoid of ``x @ gate.T``), gating
weights gathered from the unbiased scores at the selected experts and divided
by their sum (+1e-20), the latent down projection, per-expert SiTU-GLU
experts, score weighting after W2, a per-token sum, RMSNorm, the up projection
and the SiTU-GLU shared experts. It runs in fp64 on CPU from the same rounded
inputs and parameters, with autograd for the input and every parameter. It
shares no code with the TPU modules or upstream's ``KimiLatentMoE``.

Top-k selection is discontinuous, so the reference takes the expert ids the
device chose and checks separately that they are the fp64 top-k of the biased
scores up to near-ties.
"""

import dataclasses

from absl.testing import absltest
import torch
from torchtitan.config.override import apply_overrides, OverrideConfig
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type

# Before `torchtitan.models.kimi_k3` (installs the `attn_gym` stub).
from torchtitan.experiments.tpu.kimi_k3 import latent_moe  # pylint: disable=unused-import
from torchtitan.experiments.tpu.testing import base_device_test
from torchtitan.models import kimi_k3
from torchtitan.models.kimi_k3.moe import KimiLatentMoE

_OVERRIDE = "torchtitan.experiments.tpu.kimi_k3.latent_moe.tpu_latent_moe"
# Relative L2 bound vs the fp64 reference for the bf16 layer.
_BOUND = 3e-2
# Selected experts may differ from the fp64 top-k only where the fp64 biased
# scores of the k-th and (k+1)-th expert are this close.
_TIE_GAP = 2e-3


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
  a, e = actual.double().cpu(), expected.double().cpu()
  return float((a - e).norm() / e.norm().clamp_min(1e-30))


def _moe_config(
    flavor: str, override: str | tuple, *, num_experts: int, top_k: int
) -> KimiLatentMoE.Config:
  """The flavor's LatentMoE config with ``num_experts`` / ``top_k`` replaced.

  Only the expert count and top-k change; dims, activations, norms and the
  router are the flavor's.
  """
  model_cfg = kimi_k3.model_registry(flavor).model
  replaced = apply_overrides(OverrideConfig(imports=[override]), model_cfg)
  assert len(replaced) == sum(l.moe is not None for l in model_cfg.layers)
  cfg = next(layer.moe for layer in model_cfg.layers if layer.moe)
  routed = cfg.routed_experts
  router = cfg.router
  return dataclasses.replace(
      cfg,
      num_experts=num_experts,
      router=dataclasses.replace(
          router,
          num_experts=num_experts,
          top_k=top_k,
          gate=dataclasses.replace(router.gate, out_features=num_experts),
      ),
      routed_experts=dataclasses.replace(
          routed,
          inner_experts=dataclasses.replace(
              routed.inner_experts, num_experts=num_experts
          ),
          token_dispatcher=dataclasses.replace(
              routed.token_dispatcher, num_experts=num_experts, top_k=top_k
          ),
      ),
  )


def _build_layer(cfg: KimiLatentMoE.Config, *, seed: int) -> KimiLatentMoE:
  """Build ``cfg`` on CPU with seeded, fan-in scaled weights and bias."""
  torch.manual_seed(seed)
  layer = cfg.build()
  layer.init_states(buffer_device=torch.device("cpu"))
  with torch.no_grad():
    for name, p in layer.named_parameters():
      if name == "router.gate.weight":
        # Spread the router logits (std 2) so the top-k has clear gaps.
        p.normal_(0.0, 2.0 * p.shape[-1] ** -0.5)
      elif p.ndim >= 2:
        # Kernel-native expert weights are (E, in, out); the rest (out, in).
        fan_in = p.shape[-2] if "routed_experts" in name else p.shape[-1]
        p.normal_(0.0, fan_in**-0.5)
      else:
        p.uniform_(0.5, 1.5)
    layer.expert_bias_E.normal_(0.0, 0.1)
  return layer


def _situ_glu64(gate, up, beta, linear_beta):
  gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
  return gate * (linear_beta * torch.tanh(up / linear_beta))


def _reference(p, x_TD, expert_ids_TK, cfg):
  """K3's LatentMoE forward in fp64 from parameters ``p`` and the given routes."""
  experts = cfg.routed_experts.inner_experts
  beta = experts.activation_fn.beta
  linear_beta = experts.activation_fn.linear_beta
  scores_TE = torch.sigmoid(x_TD @ p["router.gate.weight"].T)
  weights_TK = scores_TE.gather(1, expert_ids_TK)
  weights_TK = weights_TK / (weights_TK.sum(-1, keepdim=True) + 1e-20)
  latent_TL = x_TD @ p["routed_down.weight"].T
  routed_TL = torch.zeros_like(latent_TL)
  for e in range(experts.num_experts):
    token_R, slot_R = (expert_ids_TK == e).nonzero(as_tuple=True)
    if token_R.numel() == 0:
      continue
    lat_RL = latent_TL[token_R]
    h_RF = _situ_glu64(
        lat_RL @ p["routed_experts.inner_experts.w1_EDF"][e],
        lat_RL @ p["routed_experts.inner_experts.w3_EDF"][e],
        beta,
        linear_beta,
    )
    y_RL = h_RF @ p["routed_experts.inner_experts.w2_EFD"][e]
    routed_TL = routed_TL.index_add(
        0, token_R, y_RL * weights_TK[token_R, slot_R][:, None]
    )
  eps = cfg.routed_norm.eps
  normed_TL = (
      routed_TL
      * torch.rsqrt(routed_TL.pow(2).mean(-1, keepdim=True) + eps)
      * p["routed_norm.weight"]
  )
  out_TD = normed_TL @ p["routed_up.weight"].T
  shared = cfg.shared_experts
  # The shared experts' fused w13 interleaves gate and up rows.
  w13 = p["shared_experts.w13.weight"]
  h_TF = _situ_glu64(
      x_TD @ w13[0::2].T,
      x_TD @ w13[1::2].T,
      shared.activation_fn.beta,
      shared.activation_fn.linear_beta,
  )
  return out_TD + h_TF @ p["shared_experts.w2.weight"].T


def _check_routing(x_TD, ids_TK, p, bias_E) -> None:
  """Asserts the device's experts are the fp64 biased top-k up to near-ties."""
  top_k = ids_TK.shape[1]
  biased_TE = torch.sigmoid(x_TD @ p["router.gate.weight"].T) + bias_E
  sorted_TE = biased_TE.sort(-1, descending=True).values
  ref_TK = biased_TE.topk(top_k, -1).indices
  same_T = (ref_TK.sort(-1).values == ids_TK.sort(-1).values).all(-1)
  gap_T = sorted_TE[:, top_k - 1] - sorted_TE[:, top_k]
  bad = (~same_T) & (gap_T > _TIE_GAP)
  assert not bad.any(), f"{int(bad.sum())} tokens routed off the fp64 top-k"


def _to_device(layer, device, dtype):
  """Moves ``layer`` to ``device``, parameters in ``dtype``.

  The MoE buffers (expert bias, token counts) stay FP32, as in training.
  """
  layer = layer.to(device=device, dtype=dtype)
  layer.expert_bias_E = layer.expert_bias_E.float()
  layer.router.tokens_per_expert_E = layer.router.tokens_per_expert_E.float()
  return layer


def _params64(layer, dtype):
  return {n: p.detach().to(dtype).double() for n, p in layer.named_parameters()}


def _run_reference(params64, x, ids, grad_out, cfg):
  p64 = {n: t.clone().requires_grad_() for n, t in params64.items()}
  x64 = x.double().requires_grad_()
  out64 = _reference(p64, x64, ids, cfg)
  out64.backward(grad_out.double())
  expected = {"out": out64.detach(), "dx": x64.grad}
  expected.update({f"d{n}": t.grad for n, t in p64.items()})
  return expected


class LatentMoETest(base_device_test.BaseAcceleratorDeviceTest):
  """``KimiLatentMoE`` with the TPU experts, one core, vs fp64."""

  def _require_tpu(self) -> None:
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("The Pallas grouped matmuls need a TPU.")

  def test_layer_matches_reference(self):
    """Output, dx and every parameter gradient; training-mode bookkeeping.

    K3's dims (dim 7168, latent 3584, expert hidden 3072, shared 6144) and
    top-16, with 32 experts so the fp64 reference fits in memory.
    """
    self._require_tpu()
    dev = self.accelerator_device
    num_experts, tokens = 32, 1024
    cfg = _moe_config("Kimi-K3", _OVERRIDE, num_experts=num_experts, top_k=16)
    # MegaBlox tiles that fit VMEM at K3's expert dims (TPU7x sweep).
    experts = dataclasses.replace(
        cfg.routed_experts.inner_experts,
        pallas_grouped_mm_tile_m=1024,
        pallas_grouped_mm_tile_k=1792,
        pallas_grouped_mm_tile_n=768,
        pallas_grouped_mm_tgmm_tiling=(512, 1792, 1536),
        pallas_grouped_mm_w2_tgmm_tiling=(512, 1536, 1792),
    )
    cfg = dataclasses.replace(
        cfg,
        routed_experts=dataclasses.replace(
            cfg.routed_experts, inner_experts=experts
        ),
    )
    layer = _build_layer(cfg, seed=0)
    params64 = _params64(layer, torch.bfloat16)
    bias_E = layer.expert_bias_E.clone().double()
    layer = _to_device(layer, dev, torch.bfloat16)
    layer.train()
    dim = cfg.router.gate.in_features
    x = torch.randn(tokens, dim).bfloat16()
    grad_out = torch.randn(tokens, dim).bfloat16()

    x_dev = x.to(dev).requires_grad_()
    ids = []
    hook = layer.router.register_forward_hook(
        lambda m, i, o: ids.append(o[1].detach().cpu())
    )
    out = layer(x_dev)
    out.backward(grad_out.to(dev))
    hook.remove()
    self.assertEqual(out.dtype, torch.bfloat16)
    ids_TK = ids[0]
    _check_routing(x.double(), ids_TK, params64, bias_E)
    counts_E = torch.bincount(ids_TK.flatten(), minlength=num_experts)
    torch.testing.assert_close(
        layer.router.tokens_per_expert_E.cpu(), counts_E.float(), rtol=0, atol=0
    )

    actual = {"out": out.detach(), "dx": x_dev.grad}
    actual.update({f"d{n}": p.grad for n, p in layer.named_parameters()})
    expected = _run_reference(params64, x, ids_TK, grad_out, cfg)
    for key, e in expected.items():
      self.assertTrue(torch.isfinite(actual[key]).all().item(), msg=key)
      self.assertLess(_rel_l2(actual[key], e), _BOUND, msg=key)

if __name__ == "__main__":
  absltest.main()
