"""Kimi K3's LatentMoE on TPU with Tokamax gmm_v2 grouped matmuls.

Upstream ``torchtitan.models.kimi_k3.moe.KimiLatentMoE`` routes on the model
dim (sigmoid scores from an FP32 router gate, top-k over scores plus the
load-balancing bias, gating weights from the unbiased scores, normalized to sum
to 1), projects tokens down to the latent dim, runs the routed experts there,
weights each expert output by its score after W2, sums the routes per token,
then applies ``routed_norm`` and the up projection and adds the shared experts
(a SiTU-GLU FFN on the model dim). Only the routed experts change on TPU, so
the override keeps ``KimiLatentMoE`` and replaces its ``routed_experts``
children:

* ``TpuKimiGroupedExperts``: ``TpuGroupedExperts`` (kernel-native weight
  layout, all three expert GEMMs on Tokamax's ``gmm_v2`` / ``tgmm_v2``, which
  pick their own tiles) with K3's SiTU-GLU activation in XLA between them.
  Upstream runs K3's experts on the common ``GroupedExperts``
  (``torch._grouped_mm``) with a ``SiTUGLU`` ``activation_fn``; TPU runs the
  existing ``TpuGroupedExperts`` component instead and applies the same
  ``activation_fn`` between its GEMMs (``_activation_fn``).
* ``TpuAllToAllTokenDispatcher``: TPU local-reorder VJPs without EP; with EP,
  the Ring-of-Experts transport (``ep_transport="ring_of_experts"``, set
  explicitly rather than ``"auto"``, which would switch to ragged all-to-all
  above EP = top_k): all-gather of the latent tokens, scores and expert ids,
  the local experts on a static buffer, and a reduce-scatter of the per-token
  sums. The scores are applied after W2, as upstream does.
* ``TpuRoutedExperts``: upstream's ``RoutedExperts`` over the TPU dispatcher
  (one token chunk).
"""

from dataclasses import dataclass

import torch
from torchtitan.config.override import derive, override

# Before `torchtitan.models.kimi_k3`, which imports the CUDA-only `attn_gym`.
from torchtitan.experiments.tpu import attn_gym_stub  # pylint: disable=unused-import
from torchtitan.experiments.tpu.components.grouped_experts import TpuGroupedExperts
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
)
from torchtitan.models.common.activation import SiTUGLU
from torchtitan.models.common.token_dispatcher import AllToAllTokenDispatcher
from torchtitan.models.kimi_k3.moe import KimiLatentMoE

# Shape suffixes: R = routed rows, F = expert hidden dimension.


class TpuKimiGroupedExperts(TpuGroupedExperts):
  """``TpuGroupedExperts`` with Kimi's SiTU-GLU activation (the config's
  ``activation_fn``, upstream's ``SiTUGLU``)."""

  @dataclass(kw_only=True, slots=True)
  class Config(TpuGroupedExperts.Config):
    pass

  def __init__(self, config: Config):
    if config.use_fp8_grouped_mm:
      # The fused FP8 SwiGLU + W2 op always computes silu(gate) * up.
      raise ValueError("TpuKimiGroupedExperts does not support FP8 experts")
    if not isinstance(config.activation_fn, SiTUGLU.Config):
      raise ValueError(
          "TpuKimiGroupedExperts needs a SiTUGLU activation_fn, got"
          f" {type(config.activation_fn).__qualname__}"
      )
    super().__init__(config)
    # The kernel-native weight layout skips `GroupedExperts.__init__`.
    self.activation_fn = config.activation_fn.build()

  def _activation_fn(
      self, gate_RF: torch.Tensor, up_RF: torch.Tensor
  ) -> torch.Tensor:
    return self.activation_fn(gate_RF, up_RF)


@override(
    target=KimiLatentMoE.Config,
    exact=True,
    description="Kimi K3 LatentMoE on TPU grouped experts.",
)
def tpu_latent_moe(
    cfg: KimiLatentMoE.Config,
    *,
    ep_capacity_factor: float | None = None,
    num_token_chunks: int = 1,
) -> KimiLatentMoE.Config:
  """K3 LatentMoE with TPU gmm_v2 experts and the TPU dispatcher.

  ``ep_capacity_factor`` (Ring-of-Experts expert rows per EP rank, in units of
  the local routes; None is drop-free) applies only under EP; see
  ``TpuAllToAllTokenDispatcher.Config``. ``num_token_chunks`` > 1 pipelines
  the EP dispatch, experts and combine over that many token chunks per layer
  (``TpuRoutedExperts``; needs SimpleFSDP).
  """
  routed = cfg.routed_experts
  if type(routed.token_dispatcher) is not AllToAllTokenDispatcher.Config:
    raise ValueError(
        "tpu_latent_moe replaces the standard dispatcher, got"
        f" {type(routed.token_dispatcher).__qualname__}"
    )
  return derive(
      cfg,
      type(cfg),
      routed_experts=derive(
          routed,
          TpuRoutedExperts.Config,
          num_token_chunks=num_token_chunks,
          inner_experts=derive(
              routed.inner_experts,
              TpuKimiGroupedExperts.Config,
              use_pallas_grouped_mm=True,
              use_kernel_native_weight_layout=True,
              pallas_grouped_mm_kernel="gmm_v2",
          ),
          token_dispatcher=derive(
              routed.token_dispatcher,
              TpuAllToAllTokenDispatcher.Config,
              fuse_route_score_backward=True,
              ep_transport="ring_of_experts",
              ep_capacity_factor=ep_capacity_factor,
          ),
      ),
  )
