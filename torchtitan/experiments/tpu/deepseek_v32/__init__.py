"""DeepSeek-V3.2 on TPU: DeepSeek-V3 plus the lightning indexer.

V3.2 changes only the attention: each MLA layer gets an indexer that picks
every query's top-k keys (``model.py``). So this package is a small layer
over the TPU DeepSeek-V3 package (``experiments/tpu/deepseek_v3``), as
``qwen3_8`` is over ``qwen3_5``: it turns a V3 model config into V3.2
(``with_indexer``) and keeps its own test model. The V3.2 training recipes
are V3 recipes plus ``with_indexer`` and stay in
``deepseek_v3/config_registry.py``.
"""

import copy

import torchtitan.experiments.tpu.deepseek_v3 as deepseek_v3_tpu
import torchtitan.models.common as common_models
import torchtitan.models.deepseek_v3.flavors as deepseek_v3_models
from torchtitan.config import derive
from torchtitan.experiments.tpu.deepseek_v32.model import (
    INDEXER_HEAD_DIM,
    INDEXER_NUM_HEADS,
    INDEXER_TOPK,
    DeepSeekV32Attention,
    Indexer,
    IndexerLoss,
    SparseAttention,
    ThresholdSearch,
)
from torchtitan.experiments.tpu.muse_glimmer.attention import (
    SlidingWindowScaledDotProductInnerAttention,
)
from torchtitan.models.common.attention import ScaledDotProductInnerAttention
from torchtitan.models.common.linear import CastLinear, Linear
from torchtitan.models.common.nn_modules import LayerNorm

__all__ = [
    "DeepSeekV32Attention",
    "IndexerLoss",
    "deepseekv32_configs",
    "indexer_attention",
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
    save_output_fp8: bool = False,
    save_output_bf16: bool = False,
    fused_output_quant: bool = False,
    sparse_mla_qb: int | None = None,
    sparse_mla_seg: int | None = None,
    cp_reduce_dtype: str = "float32",
    index_share_block_size: int = 1,
    scatter_key_tile: int | None = None,
    bwd_mxu_fp8: bool = False,
    aligned_split_bwd: bool = False,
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
      # FP32 head weights, as MaxText's (attention_mla.py:171-184), so the
      # index scores are FP32 too (``index_scores``).
      weights_proj=CastLinear.Config(
          in_features=attention.dim,
          out_features=num_index_heads,
          param_init=linear_init,
          compute_dtype="float32",
      ),
      rope=derive(attention.rope, common_models.CosSinRoPE.Config),
      num_index_heads=num_index_heads,
      index_head_dim=index_head_dim,
      topk=topk,
      threshold_search=threshold_search,
  )
  inner_attention = attention.inner_attention
  if (
      sparse_attention != "absorbed"
      and type(inner_attention) is ScaledDotProductInnerAttention.Config
  ):
    # Plain ScaledDotProductInnerAttention ignores positions/segment_ids on the
    # short-sequence (S <= topk) reference fallback; swap for the packed-document-
    # aware subclass (window_size=None), which Splash/Tokamax patches still match.
    # Absorbed mode handles packed masks inside _absorbed_sparse_mla and leaves
    # ScaledDotProductInnerAttention.Config intact so ContextParallelTransform
    # can convert it to KVAllGatherCPScaledDotProductInnerAttention.Config.
    inner_attention = derive(
        inner_attention, SlidingWindowScaledDotProductInnerAttention.Config
    )
  return derive(
      attention, DeepSeekV32Attention.Config, inner_attention=inner_attention,
      indexer=indexer, sparse_attention=sparse_attention,
      indexer_loss=indexer_loss,
      use_pallas_kl_bwd=use_pallas_kl_bwd,
      use_pallas_mask_bits_indexer=use_pallas_mask_bits_indexer,
      save_output_fp8=save_output_fp8,
      save_output_bf16=save_output_bf16,
      fused_output_quant=fused_output_quant,
      sparse_mla_qb=sparse_mla_qb,
      sparse_mla_seg=sparse_mla_seg,
      cp_reduce_dtype=cp_reduce_dtype,
      index_share_block_size=index_share_block_size,
      scatter_key_tile=scatter_key_tile,
      bwd_mxu_fp8=bwd_mxu_fp8,
      aligned_split_bwd=aligned_split_bwd,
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
  model = copy.deepcopy(deepseek_v3_tpu.deepseekv3_configs["testmodel_moe"])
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


deepseekv32_configs = {
    "testmodel_v32": _testmodel_v32(),
}
