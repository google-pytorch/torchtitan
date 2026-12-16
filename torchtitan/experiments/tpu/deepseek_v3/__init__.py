# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses

import torchtitan.models.common as common_models
import torchtitan.models.deepseek_v3 as deepseek_v3_models
from torchtitan.config import derive
from torchtitan.experiments.tpu.deepseek_v3.indexer import (
    INDEXER_HEAD_DIM,
    INDEXER_NUM_HEADS,
    INDEXER_TOPK,
    DeepSeekV32Attention,
    Indexer,
    IndexerLoss,
    SparseAttention,
    ThresholdSearch,
)
from torchtitan.experiments.tpu.deepseek_v3.infra.parallelize import parallelize_deepseekv3
from torchtitan.experiments.tpu.deepseek_v3.model import TpuDeepSeekV3Config
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import LayerNorm
from torchtitan.protocols.model_spec import ModelSpec

__all__ = [
    "TpuDeepSeekV3Config",
    "parallelize_deepseekv3",
    "deepseekv3_configs",
    "indexer_attention",
    "model_registry",
    "with_indexer",
]

# The indexer's k_norm is a LayerNorm with a bias and the default epsilon
# (MaxText attention_mla.py:168: nnx.LayerNorm(use_bias=True); flax's default
# epsilon is 1e-6). Its weight starts as V3's norms do (ones), its bias as V3's
# linear biases (zeros).
_INDEXER_K_NORM_EPS = 1e-6
_LAYER_NORM_INIT = {
    "weight": deepseek_v3_models._NORM_INIT["weight"],
    "bias": deepseek_v3_models._LINEAR_INIT["bias"],
}


def _testmodel(
    attn_backend: str = "sdpa",
) -> deepseek_v3_models.DeepSeekV3Model.Config:
  dim = 128
  head_dim = 16
  n_layers = 3
  vocab_size = 2048
  # pytype: disable=wrong-keyword-args
  layers = deepseek_v3_models._build_dsv3_layers(
      n_layers=n_layers,
      n_dense_layers=n_layers,
      dim=dim,
      n_heads=8,
      q_lora_rank=0,
      kv_lora_rank=512,
      qk_nope_head_dim=128,
      qk_rope_head_dim=head_dim,
      v_head_dim=128,
      mscale=0.70,
      dense_hidden_dim=256,
      moe_hidden_dim=128,
      num_experts=8,
      num_shared_experts=2,
      router_top_k=2,
      router_score_func=common_models.Softmax.Config(),
      attn_backend=attn_backend,
      moe_comm_backend="standard",
      non_blocking_capacity_factor=None,
      rope=common_models.ComplexRoPE.Config(
          dim=head_dim,
          max_context_length=128,
          theta=10000.0,
          scaling="yarn",
          rope_factor=40.0,
          beta_fast=32.0,
          beta_slow=1.0,
          original_seq_len=128,
      ),
  )
  # pytype: enable=wrong-keyword-args
  return deepseek_v3_models.DeepSeekV3Model.Config(
      vocab_size=vocab_size,
      dim=dim,
      tok_embeddings=common_models.Embedding.Config(
          num_embeddings=vocab_size,
          embedding_dim=dim,
          param_init=deepseek_v3_models._EMBEDDING_INIT,
      ),
      norm=common_models.RMSNorm.Config(
          normalized_shape=dim, param_init=deepseek_v3_models._NORM_INIT
      ),
      lm_head=common_models.Linear.Config(
          in_features=dim,
          out_features=vocab_size,
          param_init=deepseek_v3_models._output_linear_init(dim),
      ),
      layers=layers,
  )


def _testmodel_moe(
    attn_backend: str = "sdpa",
) -> deepseek_v3_models.DeepSeekV3Model.Config:
  dim = 128
  head_dim = 16
  n_layers = 3
  vocab_size = 2048
  # pytype: disable=wrong-keyword-args
  layers = deepseek_v3_models._build_dsv3_layers(
      n_layers=n_layers,
      n_dense_layers=1,
      dim=dim,
      n_heads=8,
      q_lora_rank=0,
      kv_lora_rank=512,
      qk_nope_head_dim=128,
      qk_rope_head_dim=head_dim,
      v_head_dim=128,
      mscale=0.70,
      dense_hidden_dim=256,
      moe_hidden_dim=128,
      num_experts=8,
      num_shared_experts=2,
      router_top_k=2,
      router_score_func=common_models.Softmax.Config(),
      attn_backend=attn_backend,
      moe_comm_backend="standard",
      non_blocking_capacity_factor=None,
      rope=common_models.ComplexRoPE.Config(
          dim=head_dim,
          max_context_length=128,
          theta=10000.0,
          scaling="yarn",
          rope_factor=40.0,
          beta_fast=32.0,
          beta_slow=1.0,
          original_seq_len=128,
      ),
  )
  # pytype: enable=wrong-keyword-args
  return deepseek_v3_models.DeepSeekV3Model.Config(
      vocab_size=vocab_size,
      dim=dim,
      tok_embeddings=common_models.Embedding.Config(
          num_embeddings=vocab_size,
          embedding_dim=dim,
          param_init=deepseek_v3_models._EMBEDDING_INIT,
      ),
      norm=common_models.RMSNorm.Config(
          normalized_shape=dim, param_init=deepseek_v3_models._NORM_INIT
      ),
      lm_head=common_models.Linear.Config(
          in_features=dim,
          out_features=vocab_size,
          param_init=deepseek_v3_models._output_linear_init(dim),
      ),
      layers=layers,
  )


def indexer_attention(
    attention: deepseek_v3_models.Attention.Config,
    *,
    num_index_heads: int = INDEXER_NUM_HEADS,
    index_head_dim: int = INDEXER_HEAD_DIM,
    topk: int = INDEXER_TOPK,
    threshold_search: ThresholdSearch = "sort",
    sparse_attention: SparseAttention = "reference",
    indexer_loss: IndexerLoss.Config | None = None,
    use_pallas_kl_bwd: bool = False,
    use_pallas_mask_bits_indexer: bool = False,
    sparse_mla_qb: int | None = None,
    sparse_mla_seg: int | None = None,
    cp_reduce_dtype: str = "float32",
    index_share_block_size: int = 1,
) -> DeepSeekV32Attention.Config:
  """A V3 MLA config plus a lightning indexer (V3.2's attention).

  The indexer's RoPE has MLA's dims and YaRN settings, in the non-interleaved
  (rotate-half) layout MaxText uses for it (``indexer_rope_interleave: false``).
  """
  linear_init = deepseek_v3_models._LINEAR_INIT
  indexer = Indexer.Config(
      wq_b=Linear.Config(
          in_features=attention.q_lora_rank,
          out_features=num_index_heads * index_head_dim,
          param_init=linear_init,
      ),
      wk=Linear.Config(
          in_features=attention.dim,
          out_features=index_head_dim,
          param_init=linear_init,
      ),
      k_norm=LayerNorm.Config(
          normalized_shape=index_head_dim,
          eps=_INDEXER_K_NORM_EPS,
          param_init=_LAYER_NORM_INIT,
      ),
      weights_proj=Linear.Config(
          in_features=attention.dim,
          out_features=num_index_heads,
          param_init=linear_init,
      ),
      rope=derive(attention.rope, common_models.CosSinRoPE.Config),
      num_index_heads=num_index_heads,
      index_head_dim=index_head_dim,
      topk=topk,
      threshold_search=threshold_search,
  )
  return derive(
      attention, DeepSeekV32Attention.Config, indexer=indexer,
      sparse_attention=sparse_attention, indexer_loss=indexer_loss,
      use_pallas_kl_bwd=use_pallas_kl_bwd,
      use_pallas_mask_bits_indexer=use_pallas_mask_bits_indexer,
      sparse_mla_qb=sparse_mla_qb,
      sparse_mla_seg=sparse_mla_seg,
      cp_reduce_dtype=cp_reduce_dtype,
      index_share_block_size=index_share_block_size,
  )


def with_indexer(
    model: deepseek_v3_models.DeepSeekV3Model.Config, **indexer_kwargs
) -> deepseek_v3_models.DeepSeekV3Model.Config:
  """DeepSeek-V3 -> V3.2: every attention layer gets a lightning indexer.

  Args:
    model: A DeepSeek-V3 model config with ``q_lora_rank > 0``; changed in place.
    **indexer_kwargs: ``num_index_heads``, ``index_head_dim``, ``topk``,
      ``threshold_search``, ``sparse_attention``, ``indexer_loss`` of
      ``indexer_attention``.

  Returns:
    ``model``.
  """
  for layer in [*model.layers, *model.mtp_layers]:
    layer.attention = indexer_attention(layer.attention, **indexer_kwargs)
  return model


def _testmodel_v32() -> deepseek_v3_models.DeepSeekV3Model.Config:
  """``testmodel_moe`` with a query latent and a 4-head, top-16 indexer.

  Top-16 is below the tests' sequence lengths, so the sparse path runs.
  """
  model = _testmodel_moe()
  dim = model.dim
  q_lora_rank = 64
  for layer in model.layers:
    attention = layer.attention
    attention.q_lora_rank = q_lora_rank
    attention.wq = None
    attention.wq_a = Linear.Config(
        in_features=dim,
        out_features=q_lora_rank,
        param_init=deepseek_v3_models._LINEAR_INIT,
    )
    attention.q_norm = common_models.RMSNorm.Config(
        normalized_shape=q_lora_rank,
        eps=1e-6,
        param_init=deepseek_v3_models._NORM_INIT,
    )
    attention.wq_b = Linear.Config(
        in_features=q_lora_rank,
        out_features=attention.n_heads
        * (attention.qk_nope_head_dim + attention.qk_rope_head_dim),
        param_init=deepseek_v3_models._LINEAR_INIT,
    )
  return with_indexer(model, num_index_heads=4, index_head_dim=32, topk=16)


def _upstream_flavor(flavor: str, attn_backend: str):
  """Builds an upstream deepseek-v3 flavor at its full context length.

  Upstream d771abb0 changed
  `deepseek_v3_models.deepseekv3_configs[flavor]` from a callable into a
  `(builder, max_context_length)` pair, and made `seq_len` a required
  keyword-only argument of the builder. Passing the flavor's own
  `max_context_length` reproduces what the old callable produced.
  """
  build_config, max_context_length = deepseek_v3_models.deepseekv3_configs[
      flavor
  ]
  return build_config(
      attn_backend=attn_backend,
      moe_comm_backend="standard",
      seq_len=max_context_length,
  )


def model_registry(
    flavor: str,
    *,
    seq_len: int | None = None,
    attn_backend: str = "sdpa",
    converters: list | None = None,
) -> ModelSpec:
  """Upstream's DeepSeek-V3 spec, built for TPU.

  Differs from ``torchtitan.models.deepseek_v3.model_registry`` in two ways:
  attention defaults to ``"sdpa"``, whose ``ScaledDotProductInnerAttention``
  the Splash / Tokamax patch replaces (TPU has no flex attention lowering),
  and the parallelizer is the TPU one, which adds the SimpleFSDP path.

  Args:
    flavor: An upstream flavor (``debugmodel``, ``16B``, ``236B``, ``671B``).
    seq_len: Context length; defaults to the flavor's maximum.
    attn_backend: Upstream attention backend name.
    converters: Model config converters (e.g. the TPU MoE converters).

  Returns:
    The model spec.
  """
  spec = deepseek_v3_models.model_registry(
      flavor,
      seq_len=seq_len,
      attn_backend=attn_backend,
      converters=converters,
  )
  return dataclasses.replace(
      spec,
      model=TpuDeepSeekV3Config.from_dsv3(spec.model),
      parallelize_fn=parallelize_deepseekv3,
  )


deepseekv3_configs = {
    "testmodel": _testmodel(),
    "testmodel_moe": _testmodel_moe(),
    "testmodel_v32": _testmodel_v32(),
    "debugmodel": _upstream_flavor("debugmodel", "sdpa"),
    "debugmodel_flex_attn": _upstream_flavor("debugmodel", "flex"),
    "16B": _upstream_flavor("16B", "flex"),
    "236B": _upstream_flavor("236B", "flex"),
    "671B": _upstream_flavor("671B", "flex"),
}
