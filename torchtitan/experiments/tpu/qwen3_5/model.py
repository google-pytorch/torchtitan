"""Qwen3.5 attention, transformer block and model modules for TPU."""

from dataclasses import dataclass
from typing import Any

# pyformat: disable
# Import torch before spmd_types to avoid circular import with torch_tpu.
import torch
import spmd_types as spmd
# pyformat: enable

# Before `torchtitan.models.qwen3_5`, which imports the CUDA-only `attn_gym`.
from torchtitan.experiments.tpu.qwen3_5 import attn_gym_stub  # pylint: disable=unused-import
from torchtitan.config import ParallelismConfig
from torchtitan.distributed.parallel_dims import ParallelDims
from torchtitan.distributed.spmd_types import annotate_input_spmd_types, set_current_spmd_mesh, spmd_local_context
from torchtitan.experiments.tpu.components.expert_parallel import use_expert_parallel_from_config
from torchtitan.experiments.tpu.components.layer_loop import TpuLayerLoop
from torchtitan.models.common.attention import AttentionMasksType, FlexInnerAttention, VarlenInnerAttention
from torchtitan.models.common.decoder_sharding import CP, decoder_input_sharding, DP, SpmdType, TP
from torchtitan.models.common.vision_encoder_sharding import multimodal_input_sharding
from torchtitan.models.qwen3_5.model import Qwen35Attention, Qwen35AttentionMaskDict, Qwen35Model, Qwen35TransformerBlock
from torchtitan.models.qwen3_5.sharding import annotate_deltanet_cu_seqlens


class TpuQwen35Attention(Qwen35Attention):
  """``Qwen35Attention`` that passes ``positions`` to the inner attention.

  Identical to upstream ``Qwen35Attention.forward`` except that the inner
  attention also receives ``positions``, from which the document-masked SDPA
  and the Splash / Tokamax attention patches derive packed-document
  boundaries.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(Qwen35Attention.Config):
    pass

  def forward(
      self,
      x_TD: torch.Tensor,
      attention_masks: AttentionMasksType | None,
      positions: torch.Tensor | None = None,
      *,
      full_segment_ids: torch.Tensor | None = None,
  ) -> torch.Tensor:
    num_tokens = x_TD.shape[0]

    # wq is 2x wider: produces query + gate
    xq_gate_THC = self.wq(x_TD).view(num_tokens, -1, self.head_dim * 2)
    xq_THK, gate_THV = xq_gate_THC.chunk(2, dim=-1)
    xk_THK = self.wk(x_TD).view(num_tokens, -1, self.head_dim)
    xv_THV = self.wv(x_TD).view(num_tokens, -1, self.head_dim)

    # QK norm (before RoPE)
    xq_THK = self.q_norm(xq_THK)
    xk_THK = self.k_norm(xk_THK)

    # Partial RoPE: only first rotary_dim elements get positional encoding
    assert self.rotary_dim <= self.head_dim
    xq_THR, xq_THP = (
        xq_THK[..., : self.rotary_dim],
        xq_THK[..., self.rotary_dim :],
    )
    xk_THR, xk_THP = (
        xk_THK[..., : self.rotary_dim],
        xk_THK[..., self.rotary_dim :],
    )
    xq_THR, xk_THR = self.rope(xq_THR, xk_THR, positions)
    xq_THK = torch.cat([xq_THR, xq_THP], dim=-1)
    xk_THK = torch.cat([xk_THR, xk_THP], dim=-1)

    out_THV = self.inner_attention(
        xq_THK,
        xk_THK,
        xv_THV,
        attention_masks=attention_masks,
        scale=self.scaling,
        enable_gqa=self.enable_gqa,
        # TPU: pass `positions`; SDPA / Splash mask packed documents with it.
        positions=positions,
        # Context parallelism: the whole sequence's segment_ids, computed
        # once per batch by cp_shard, so the CP inner attention neither
        # all-gathers positions nor recomputes them in every layer.
        **(
            {}
            if full_segment_ids is None
            else {"segment_ids": full_segment_ids}
        ),
    ).contiguous()

    # Output gating
    out_THV = out_THV * torch.sigmoid(gate_THV)
    out_TD = out_THV.view(num_tokens, -1)
    return self.wo(out_TD)


class TpuQwen35TransformerBlock(Qwen35TransformerBlock):
  """``Qwen35TransformerBlock`` that also passes ``positions`` to GatedDeltaNet.

  Identical to upstream ``Qwen35TransformerBlock.forward`` except that the
  GatedDeltaNet (``gated_delta.TpuGatedDeltaNet``) also receives ``positions``,
  from which it derives packed-document boundaries. Under context parallelism
  the attention also gets ``TpuQwen35Model.forward``'s ``cp_full_segment_ids``
  and the GatedDeltaNet its ``cp_full_positions``.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(Qwen35TransformerBlock.Config):
    pass

  def forward(
      self,
      x_TD: torch.Tensor,
      attention_masks: Qwen35AttentionMaskDict | None,
      positions: torch.Tensor | None = None,
      *,
      full_positions: torch.Tensor | None = None,
      full_segment_ids: torch.Tensor | None = None,
      padding_mask: torch.Tensor | None = None,
      stage: str = "all",
      stage_payload: Any = None,
  ) -> Any:
    if stage == "moe_dispatch":
      normed_TD, topk_scores_TK, topk_expert_ids_TK, num_local_E = stage_payload
      return self.moe.routed_experts.ep_dispatch_stage(
          normed_TD, topk_scores_TK, topk_expert_ids_TK, num_local_E
      )
    if stage == "moe_gmm":
      routed_input_RD, num_tokens_per_expert_e, metadata = stage_payload
      return self.moe.routed_experts.ep_experts_stage(
          routed_input_RD, num_tokens_per_expert_e, metadata
      )
    if stage == "moe_combine":
      routed_output_RD, metadata, normed_TD, base_TD = stage_payload
      return base_TD + self.moe.routed_experts.ep_combine_stage(
          routed_output_RD, metadata, normed_TD
      )
    if stage == "moe_dispatch_ag":
      normed_TD, topk_scores_TK, topk_expert_ids_TK = stage_payload
      return self.moe.routed_experts.ep_dispatch_ag_stage(
          normed_TD, topk_scores_TK, topk_expert_ids_TK
      )
    if stage == "moe_gather_gmm_reduce":
      x_all_GD, scores_all_GK, ids_all_GK, normed_TD = stage_payload
      return self.moe.routed_experts.ep_gather_experts_reduce_stage(
          x_all_GD, scores_all_GK, ids_all_GK, normed_TD
      )
    if stage == "moe_combine_rs":
      partial_GD, normed_TD, base_TD = stage_payload
      return base_TD + self.moe.routed_experts.ep_combine_rs_stage(
          partial_GD, normed_TD
      )
    layer_mask = (
        attention_masks[self.attn_mask_key]
        if attention_masks is not None
        else None
    )
    h_TD = self.attention_norm(x_TD)
    # TPU: both layer types get `positions` (upstream: full attention only),
    # and their whole-sequence document boundaries under CP only.
    if self.full_attn:
      cp_kwargs = {"full_segment_ids": full_segment_ids}
    else:
      cp_kwargs = {"full_positions": full_positions}
    h_TD = self.attn(
        h_TD,
        layer_mask,
        positions,
        **{k: v for k, v in cp_kwargs.items() if v is not None},
    )
    x_TD = x_TD + h_TD

    normed_TD = self.ffn_norm(x_TD)
    if stage == "attn_route":
      if not self.moe_enabled:
        return (x_TD + self.feed_forward(normed_TD), normed_TD, None, None, None)
      shared_out_TD = (
          self.moe.shared_experts(normed_TD)
          if self.moe.shared_experts is not None
          else None
      )
      base_TD = x_TD + shared_out_TD if shared_out_TD is not None else x_TD
      topk_scores_TK, topk_expert_ids_TK, routing_map_TE = self.moe.router(
          normed_TD, self.moe.expert_bias_E
      )
      if routing_map_TE is not None:
        num_local_E = routing_map_TE.sum(dim=0)
      else:
        from torchtitan.models.common.moe import _tokens_per_expert
        num_local_E = _tokens_per_expert(
            topk_expert_ids_TK, self.moe.tokens_per_expert_E.numel()
        )
      if self.moe.training:
        with torch.no_grad():
          self.moe.tokens_per_expert_E.add_(num_local_E)
      return (
          base_TD,
          normed_TD,
          topk_scores_TK,
          topk_expert_ids_TK,
          num_local_E,
      )

    if self.moe_enabled:
      moe_kwargs = (
          {"padding_mask_T": padding_mask} if padding_mask is not None else {}
      )
      x_TD = x_TD + self.moe(normed_TD, **moe_kwargs)
    else:
      x_TD = x_TD + self.feed_forward(normed_TD)
    return x_TD


class TpuQwen35Model(Qwen35Model):
  """``Qwen35Model`` that wires TPU EP execution and CP input sharding.

  Its config applies TPU expert parallelism (``use_expert_parallel``). Under
  context parallelism, ``preprocess_inputs`` delegates input sharding to the
  CP inner attention's ``cp_shard``, as core ``Decoder.preprocess_inputs``
  does, instead of upstream's own ``prepare_context_parallel_input``. The TPU
  KV all-gather ``cp_shard`` lays every sequence out head-tail (upstream would
  head-tail the folded ``[B * S]`` token stream), caches the CP-rank tensor and
  precomputes the full-sequence ``segment_ids``; the CP GatedDeltaNet
  (``cp_gated_delta``) relies on the same layout.
  ``preprocess_inputs`` also passes the unsharded positions as
  ``cp_full_positions``, so the CP attention and GatedDeltaNet layers get the
  whole sequence's document boundaries without per-layer all-gathers.
  """

  # `forward` hands a `TpuLayerLoop` container its layers (layer stacking /
  # scan); see `layer_loop.runs_layer_loop`.
  runs_tpu_layer_loop = True

  @dataclass(kw_only=True, slots=True)
  class Config(Qwen35Model.Config):

    def update_from_config(self, *, config, **kwargs) -> None:
      Qwen35Model.Config.update_from_config(self, config=config, **kwargs)
      use_expert_parallel_from_config(self, config)

  def forward(  # pyrefly: ignore [bad-override]
      self,
      tokens: torch.Tensor,
      *,
      attention_masks: Any = None,
      positions: torch.Tensor | None = None,
      cp_full_positions: torch.Tensor | None = None,
      cp_full_segment_ids: torch.Tensor | None = None,
      padding_mask: torch.Tensor | None = None,
      **kwargs,
  ):
    """``Qwen35Model.forward`` plus CP document-boundary and MoE padding inputs.

    Args:
      tokens: Token ids (or embeddings when ``tok_embeddings`` is ``None``).
      attention_masks: As upstream.
      positions: As upstream; under CP, this rank's shard.
      cp_full_positions: Under context parallelism, the positions of every token
        of the unsharded sequence, in sequence order (the CP-sharded
        ``positions`` before ``cp_shard``). The CP attention and GatedDeltaNet
        layers derive the whole sequence's document boundaries from them instead
        of all-gathering ``positions`` in every layer. Used by GatedDeltaNet.
      cp_full_segment_ids: Under context parallelism, the whole sequence's
        segment_ids in the CP attention's layout (computed once by
        ``cp_shard``). Used by the full-attention layers.
      padding_mask: Optional bool mask, true for padding tokens of this rank,
        ``[T]`` or ``[B, L]`` (flattened). Passed to the MoE layers as
        ``padding_mask_T``: they route padding to no expert, so the grouped
        matmuls skip the padded tail, and zero the padded rows. EP=1 only.
        Under CP the caller passes this rank's shard in the same (head-tail)
        token order as ``tokens``.
      **kwargs: Upstream's multimodal arguments.

    Returns:
      As upstream.
    """
    if isinstance(self.layers, TpuLayerLoop):
      # Layer stacking / scan replaced `layers` with a container that runs the
      # layers itself: the text-only `Qwen35Model.forward`, handing it the
      # layers (upstream loops over them inline, which a stacked model, whose
      # layer modules hold no weights, must not do).
      unsupported = sorted(
          k
          for k, v in kwargs.items()
          if v is not None and k != "special_tokens"
      )
      if (
          unsupported
          or cp_full_positions is not None
          or cp_full_segment_ids is not None
          or padding_mask is not None
      ):
        raise NotImplementedError(
            "stacked/scanned Qwen3.5 layers support text-only batches without"
            " context parallelism or padding masks; got"
            f" {unsupported or 'CP/padding inputs'}."
        )
      with spmd_local_context("dp"):
        x = (
            self.tok_embeddings(tokens)
            if self.tok_embeddings is not None
            else tokens
        )
      if spmd.is_type_checking():
        spmd.assert_type(
            x,
            {"dp": spmd.V, "cp": spmd.V, "tp": spmd.R},
            spmd.PartitionSpec(("dp", "cp"), None),
        )
      x = self.layers(x, attention_masks, positions)
      x = self.norm(x) if self.norm is not None else x
      if self._skip_lm_head:
        return x
      return self.lm_head(x) if self.lm_head is not None else x
    if (
        cp_full_positions is None
        and cp_full_segment_ids is None
        and padding_mask is None
    ):
      return super().forward(
          tokens,
          attention_masks=attention_masks,
          positions=positions,
          **kwargs,
      )
    unsupported = sorted(
        k for k, v in kwargs.items() if v is not None and k != "special_tokens"
    )
    if unsupported:
      raise NotImplementedError(
          "cp_full_positions / cp_full_segment_ids / padding_mask support"
          f" text-only batches; got {unsupported}."
      )
    # Text-only `Qwen35Model.forward` that also passes the CP and padding_mask
    # inputs.
    with spmd_local_context("dp"):
      x = (
          self.tok_embeddings(tokens)
          if self.tok_embeddings is not None
          else tokens
      )
    if spmd.is_type_checking():
      spmd.assert_type(
          x,
          {"dp": spmd.V, "cp": spmd.V, "tp": spmd.R},
          spmd.PartitionSpec(("dp", "cp"), None),
      )
    for layer in self.layers.values():
      x = layer(
          x,
          attention_masks,
          positions,
          full_positions=cp_full_positions,
          full_segment_ids=cp_full_segment_ids,
          padding_mask=padding_mask,
      )
    x = self.norm(x) if self.norm is not None else x
    if self._skip_lm_head:
      return x
    return self.lm_head(x) if self.lm_head is not None else x

  def preprocess_inputs(
      self,
      input_dict: dict[str, torch.Tensor],
      *,
      parallel_dims: ParallelDims,
      parallelism: ParallelismConfig,
      max_num_documents: int | None = None,
      max_context_length: int | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    if not parallel_dims.cp_enabled:
      return super().preprocess_inputs(
          input_dict,
          parallel_dims=parallel_dims,
          parallelism=parallelism,
          max_num_documents=max_num_documents,
          max_context_length=max_context_length,
      )
    batch: dict[str, Any] = dict(input_dict)
    padding_mask = batch.pop("padding_mask", None)
    if batch.pop("mrope_positions", None) is not None:
      # TPU: CP shards text tokens only; vision tokens would need scattering
      # into the sequence before sharding.
      raise NotImplementedError(
          "Qwen3.5 context parallelism on TPU is text-only (no"
          " mrope_positions)."
      )
    positions = batch.get("positions")
    if positions is None:
      # Not an assert (stripped under `python -O`): RoPE on each rank's token
      # shard, the KV all-gather cp_shard and the GatedDeltaNet document
      # resets all need the global positions.
      raise ValueError(
          "Qwen3.5 context parallelism on TPU needs RoPE positions in the"
          " batch."
      )
    inner = self.config.first_full_attention_backend
    if isinstance(
        inner, (FlexInnerAttention.Config, VarlenInnerAttention.Config)
    ):
      batch["attention_masks"] = self.get_attention_masks(
          positions=positions,
          padding_mask=padding_mask,
          max_num_documents=max_num_documents,
          max_context_length=max_context_length,
      )
    input_sharding = {**decoder_input_sharding(), **multimodal_input_sharding()}
    # TPU: the CP inner attention shards the inputs (see the class docstring).
    batch = self._cp_shard_inputs(
        batch, input_sharding, parallel_dims, parallelism
    )
    # Unsharded positions and the segment_ids cp_shard computed from them:
    # identical on every CP rank. Explicit inputs, so compiled blocks see them.
    batch["cp_full_positions"] = positions
    full_segment_ids = getattr(batch["positions"], "_cp_full_segment_ids", None)
    if full_segment_ids is not None:
      batch["cp_full_segment_ids"] = full_segment_ids
    for key in ("cp_full_positions", "cp_full_segment_ids"):
      if key in batch:
        # Rows (dim 0) are this data-parallel rank's; KV all-gather
        # segment_ids are (B, S).
        trailing = (None,) * (batch[key].ndim - 1)
        input_sharding[key] = SpmdType(
            {DP: spmd.V, CP: spmd.R, TP: spmd.R},
            partition_spec=spmd.PartitionSpec(DP, *trailing),
        )
    batch = annotate_input_spmd_types(parallel_dims, batch, input_sharding)
    attention_masks = batch.get("attention_masks")
    if attention_masks is not None:
      with set_current_spmd_mesh(parallel_dims.spmd_dense_mesh()):
        annotate_deltanet_cu_seqlens(attention_masks)
    inputs = batch.pop("input")
    labels = batch.pop("labels")
    return inputs, labels, batch
