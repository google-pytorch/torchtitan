"""Kimi K3 on TPU.

``override.imports`` entries:

* ``tokamax_kda.tokamax_kda_attention``: Kimi Delta Attention with Tokamax's
  Mosaic TPU kernels.
* ``tokamax_mla.tokamax_mla_attention``: gated MLA with Tokamax Splash.
* ``latent_moe.tpu_latent_moe``: LatentMoE with gmm_v2 experts and
  Ring-of-Experts expert parallelism.

The ``tiny`` and ``Kimi-K3`` flavors keep upstream K3's quantile-balanced
experts (``QuantileBalancedTopKRouter``, 1000 bins; auxiliary-loss-free, as in
the Kimi K3 report).

``model_registry`` builds a text-only K3 config for the TPU lane; the recipes
in ``config_registry`` add the three overrides. This module imports neither
``jax`` nor ``torch_tpu``, so a GPU run can build the same flavors.
"""

import dataclasses

from torch.distributed.tensor import Replicate, Shard

# Before `torchtitan.models.kimi_k3`, which imports the CUDA-only `attn_gym`.
from torchtitan.experiments.tpu import attn_gym_stub  # pylint: disable=unused-import
from torchtitan.components.optimizer import register_moe_quantile_balancing_hook
import torchtitan.models.kimi_k3 as upstream_kimi_k3
from torchtitan.models.kimi_k3 import KimiK3Model
from torchtitan.models.kimi_k3.kda import KDA
from torchtitan.models.kimi_k3.model import KimiK3TransformerBlock
from torchtitan.models.kimi_k3.model import KimiMLAAttention
from torchtitan.models.kimi_k3.moe import KimiLatentMoE
from torchtitan.protocols.model_spec import ModelSpec

__all__ = ["kimi_k3_tpu_configs", "model_registry"]


def _tiny() -> KimiK3Model.Config:
  """A text-only K3 small enough for one TPU core, with every K3 layer type.

  8 layers in K3's pattern: layer 0 is KDA with the dense SiTU-GLU FFN, then
  KDA + LatentMoE and every 4th layer gated MLA + LatentMoE (3:1, as K3's
  ``range(3, 92, 4)``). Attention residual blocks of 4 layers (two blocks).
  K3's head dims (KDA 128, MLA qk 128 + 64 and v 128), latent dim =
  dim / 2, quantile-balanced experts, shared experts and an untied LM head.
  The vocabulary covers the test tokenizer (2020 tokens).
  """
  dim = 512
  # pylint: disable-next=protected-access
  cfg = upstream_kimi_k3._kimi_k3_config(
      dim=dim,
      vocab_size=2048,
      num_layers=8,
      full_attention_layers={3, 7},
      attn_res_block_size=4,
      num_heads=4,
      q_lora_rank=256,
      kv_lora_rank=128,
      qk_nope_head_dim=128,
      qk_rope_head_dim=64,
      v_head_dim=128,
      kda_head_dim=128,
      conv_kernel_size=4,
      dense_hidden_dim=2048,
      latent_dim=256,
      expert_hidden_dim=256,
      num_experts=32,
      top_k=4,
      num_shared_experts=2,
      vision_encoder=None,  # pytype: disable=wrong-arg-types
      attn_backend="flex",
  )
  return cfg


def _kimi_k3() -> KimiK3Model.Config:
  """Upstream's ``Kimi-K3`` (2.7T), text-only (quantile-balanced experts).

  93 layers (MLA at range(3, 92, 4) plus layer 92), 896 experts: 56 per core
  on EP16. Flex MLA and the standard dispatcher, which the TPU overrides
  replace.
  """
  cfg = upstream_kimi_k3.model_registry(
      "Kimi-K3", attn_backend="flex", moe_comm_backend="standard"
  ).model
  return dataclasses.replace(cfg, vision_encoder=None)


# SimpleFSDP placements (graph_trainer/kimi_k3.py) per flavor, for the FSDP
# degrees it runs at: every parameter whose default placement (dim 0) would
# be uneven or smaller than the degree is listed; parallelize raises for any
# other uneven or replicated parameter.

# The attention residual's [1, dim] projections are below every degree.
_RESIDUAL_PROJ_FSDP_PLACEMENTS = {
    (KimiK3TransformerBlock, "attention_res_proj.weight"): Replicate(),
    (KimiK3TransformerBlock, "ffn_res_proj.weight"): Replicate(),
    (KimiK3Model, "output_res_proj.weight"): Replicate(),
}

# tiny at FSDP 8 (one 2x2x1 host): its 4 KDA heads are below the degree.
_TINY_FSDP_PLACEMENTS = {
    **_RESIDUAL_PROJ_FSDP_PLACEMENTS,
    (KDA, "beta.weight"): Replicate(),  # [H, D]
    (KDA, "A_log"): Replicate(),  # [H]
    (KDA, "dt_bias"): Replicate(),  # [H, K]
}

# K3 widths at FSDP 256 to 1024 (Kimi-K3 at 1024).
_K3_LARGE_FSDP_PLACEMENTS = {
    **_RESIDUAL_PROJ_FSDP_PLACEMENTS,
    (KDA, "beta.weight"): Shard(1),  # [H, D]
    (KDA, "A_log"): Replicate(),  # [H]
    (KDA, "dt_bias"): Replicate(),  # [H, K]
    (KimiMLAAttention, "wq_a.weight"): Shard(1),  # [q_lora_rank, D]
    (KimiMLAAttention, "wkv_a.weight"): Shard(1),  # [kv_lora_rank + rope, D]
    (KimiMLAAttention, "q_norm.weight"): Replicate(),  # [q_lora_rank]
    (KimiMLAAttention, "kv_norm.weight"): Replicate(),  # [kv_lora_rank]
    (KimiLatentMoE, "router.gate.weight"): Shard(1),  # [E, D]
    (KimiLatentMoE, "routed_down.weight"): Shard(1),  # [latent, D]
    (KimiLatentMoE, "routed_norm.weight"): Replicate(),  # [latent]
    (KDA, "forget_a.weight"): Replicate(),  # [128, D]
    (KDA, "output_norm.weight"): Replicate(),  # [V]
}


# flavor -> (config builder, max context length, TPU GraphTrainer SimpleFSDP
# placements; see graph_trainer/kimi_k3.py)
kimi_k3_tpu_configs = {
    # One 2x2x1 host (FSDP 8) or one core.
    "tiny": (_tiny, 4096, _TINY_FSDP_PLACEMENTS),
    # Full K3 at 4096 tokens (8x8x8 x ring: FSDP 1024, EP16).
    "Kimi-K3": (_kimi_k3, 4096, _K3_LARGE_FSDP_PLACEMENTS),
}


def model_registry(flavor: str, *, seq_len: int | None = None) -> ModelSpec:
  """Returns a text-only ``ModelSpec`` for a TPU K3 flavor.

  Args:
    flavor: A key of ``kimi_k3_tpu_configs``.
    seq_len: Context length; defaults to the flavor's maximum.

  Returns:
    Upstream's spec (flex MLA and the standard dispatcher, which the TPU
    overrides replace) without a vision encoder, with the quantile-balancing
    hook (a no-op without quantile-balanced routers).
  """
  get_config, max_context_len, _ = kimi_k3_tpu_configs[flavor]
  context_len = seq_len or max_context_len
  if context_len > max_context_len:
    raise ValueError(
        f"Requested seq_len {context_len} exceeds max context length "
        f"{max_context_len} for flavor {flavor}"
    )
  model_spec = upstream_kimi_k3.model_registry("debugmodel")
  return dataclasses.replace(
      model_spec,
      flavor=flavor,
      model=get_config(),
      max_context_length=context_len,
      post_optimizer_build_fn=register_moe_quantile_balancing_hook,
  )
