from collections.abc import Callable
import dataclasses
from dataclasses import dataclass
from typing import ClassVar

import spmd_types as spmd
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor, Replicate
from torch.nn.attention import sdpa_kernel

from torchtitan.distributed.spmd_types import (
    annotate_input_spmd_types,
    current_spmd_mesh,
    spmd_mesh_size,
)
from torchtitan.models.common.attention import (
    AttentionMasksType,
    FlexInnerAttention,
    FusedQKVLinear,
    get_causal_mask_mod,
    get_efficient_causal_mask_mod_for_packed_document,
    get_sliding_window_mask_mod,
    GQAttention,
    ScaledDotProductInnerAttention,
    segment_ids_from_positions,
    VarlenInnerAttention,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.embedding import Embedding
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.moe import (
    _tokens_per_expert,
    MoE,
    TokenChoiceTopKRouter,
)
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import CosSinRoPE
from torchtitan.models.common.vision_encoder_sharding import (
    multimodal_input_sharding,
)
from torchtitan.experiments.tpu.examples.gemma4.vision import (
    fuse_image_tokens,
    Gemma4MultimodalEmbedder,
    Gemma4VisionEncoder,
    image_block_ids_from_mask,
)
from torchtitan.tools.logging import logger


class Gemma4Embedding(Embedding):
    """Token embedding scaled by ``sqrt(embedding_dim)`` as in Gemma models."""

    @dataclass(kw_only=True, slots=True)
    class Config(Embedding.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.embed_scale: float = config.embedding_dim**0.5

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input) * self.embed_scale


class Gemma4RoPE(CosSinRoPE):
    """RoPE with optional proportional rotary factor for Gemma4 global layers."""

    @dataclass(kw_only=True, slots=True)
    class Config(CosSinRoPE.Config):
        partial_rotary_factor: float = 1.0

    def __init__(self, config: Config) -> None:
        self.partial_rotary_factor = config.partial_rotary_factor
        super().__init__(config)

    def _precompute_cache(self) -> torch.Tensor:
        cfg = self.config
        dim = cfg.dim
        max_seq_len = cfg.max_context_length
        base = cfg.theta
        assert cfg.scaling == "none", f"RoPE scaling {cfg.scaling} is not supported"
        rope_angles = int(self.partial_rotary_factor * (dim // 2))
        inv_freq_rot = 1.0 / (
            base
            ** (
                torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32)
                / float(dim)
            )
        )
        nop_angles = (dim // 2) - rope_angles
        if nop_angles > 0:
            inv_freq = torch.cat(
                [
                    inv_freq_rot,
                    torch.zeros(nop_angles, dtype=torch.float32),
                ],
                dim=0,
            )
        else:
            inv_freq = inv_freq_rot
        t = torch.arange(max_seq_len, dtype=inv_freq.dtype, device=inv_freq.device)
        freqs = torch.outer(t, inv_freq).float()
        theta = torch.cat([freqs, freqs], dim=-1)
        return torch.cat([theta.cos(), theta.sin()], dim=-1)


class _FusedQKInit:
    """Slice-wise initializer for ``FusedQKVLinearKeqV.wqkv``.

    Mirrors ``torchtitan.models.common.config_utils._FusedQKVInit`` for two
    slices: Q and K are initialized as if they were separate ``wq`` / ``wk``
    parameters and interleaved per KV group into the fused ``[n_kv, R, hd]``
    layout (R = heads_per_kv + 1).
    """

    def __init__(
        self,
        base_init: Callable,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
    ) -> None:
        self.base_init = base_init
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.heads_per_kv = n_heads // n_kv_heads

    def __call__(self, t: torch.Tensor) -> None:
        n_kv_heads, head_dim = self.n_kv_heads, self.head_dim
        tail = t.shape[1:]
        q = t.new_empty(self.n_heads * head_dim, *tail)
        k = t.new_empty(n_kv_heads * head_dim, *tail)
        self.base_init(q)
        self.base_init(k)
        fused = torch.cat(
            [
                q.view(n_kv_heads, self.heads_per_kv, head_dim, *tail),
                k.view(n_kv_heads, 1, head_dim, *tail),
            ],
            dim=1,
        ).view(-1, *tail)
        with torch.no_grad():
            if not isinstance(t, DTensor) and (tp_size := spmd_mesh_size("tp")) > 1:
                mesh = current_spmd_mesh()
                assert mesh is not None
                fused = fused.chunk(tp_size, dim=0)[mesh.get_local_rank("tp")]
            t.copy_(fused)


def fused_qk_param_init(
    base_param_init: dict[str, Callable],
    *,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
) -> dict[str, Callable]:
    """``_fused_qkv_param_init`` counterpart for ``FusedQKVLinearKeqV`` (Q, K)."""
    return {
        param: _FusedQKInit(base_init, n_heads, n_kv_heads, head_dim)
        for param in ("weight", "bias")
        if (base_init := base_param_init.get(param)) is not None
    }


class FusedQKVLinearKeqV(FusedQKVLinear):
    """Single fused Q/K projection, reusing K as V (global K=V layers).

    Like :class:`FusedQKVLinear`, but ``wqkv`` holds only Q and K rows:
    ``out_features = (n_heads + n_kv_heads) * head_dim``, split along
    R = heads_per_kv + 1 (Q heads per KV group + K). ``forward`` returns
    ``(xq, xk, xk)``. Checkpoints expose only ``wq.*`` / ``wk.*`` (no ``wv``),
    matching the HF checkpoint, which has no ``v_proj`` on these layers.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(FusedQKVLinear.Config):
        k_eq_v: ClassVar[bool] = True

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.r_dim = self.heads_per_kv + 1
        expected_rows = (config.n_heads + config.n_kv_heads) * config.head_dim
        if config.wqkv.out_features != expected_rows:
            raise ValueError(
                f"wqkv.out_features ({config.wqkv.out_features}) must equal "
                f"(n_heads + n_kv_heads) * head_dim ({expected_rows}) for K=V"
            )

    @spmd.local_map(
        out_types=(
            (
                {"dp": spmd.V, "cp": spmd.V, "tp": spmd.V},
                spmd.PartitionSpec(("dp", "cp"), "tp", None),
            ),
        )
        * 3
    )
    def forward(  # pyrefly: ignore[bad-override]
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_tokens = x.shape[0]
        # [T, n_kv_heads * R * head_dim] -> [T, n_kv_heads, R, head_dim]; -1 for
        # n_kv_heads so TP head sharding is handled automatically.
        qk = self.wqkv(x)
        with spmd.local():
            qk = qk.view(num_tokens, -1, self.r_dim, self.head_dim)
            if spmd.is_type_checking():
                spmd.assert_type(
                    qk,
                    spmd.V,
                    spmd.PartitionSpec(("dp", "cp"), "tp", None, None),
                )

        local_num_tokens = qk.shape[0]
        xq, xk = torch.split(qk, [self.heads_per_kv, 1], dim=-2)
        xq = xq.reshape(local_num_tokens, -1, self.head_dim).contiguous()
        xk = xk.reshape(local_num_tokens, -1, self.head_dim).contiguous()
        return xq, xk, xk

    @staticmethod
    def _split_qkv_on_save(module, state_dict, prefix, local_metadata) -> None:
        """Split fused ``wqkv`` into ``wq`` / ``wk`` (weight and bias)."""
        hd, hpk, r = module.head_dim, module.heads_per_kv, module.r_dim

        for param, ndim in (("weight", 4), ("bias", 3)):
            key = f"{prefix}wqkv.{param}"
            if key not in state_dict:
                continue
            tensor = state_dict.pop(key)
            if isinstance(tensor, DTensor):
                tensor = tensor.redistribute(
                    tensor.device_mesh, [Replicate()] * tensor.device_mesh.ndim
                )
            n_kv = tensor.shape[0] // (r * hd)
            tail = (tensor.shape[1],) if ndim == 4 else ()
            w = tensor.reshape(n_kv, r, hd, *tail)
            state_dict[f"{prefix}wq.{param}"] = (
                w[:, :hpk].reshape(-1, *tail).contiguous()
            )
            state_dict[f"{prefix}wk.{param}"] = (
                w[:, hpk].reshape(-1, *tail).contiguous()
            )

    @staticmethod
    def _merge_qkv_on_load(module, state_dict, prefix, *args) -> None:
        """Merge ``wq`` / ``wk`` back into fused ``wqkv`` (weight and bias)."""
        hd, hpk = module.head_dim, module.heads_per_kv

        for param, ndim in (("weight", 4), ("bias", 3)):
            keys = [f"{prefix}{w}.{param}" for w in ("wq", "wk")]
            if not all(k in state_dict for k in keys):
                continue
            wq, wk = (state_dict.pop(k) for k in keys)
            if isinstance(wq, DTensor):
                wq, wk = (
                    t.redistribute(t.device_mesh, [Replicate()] * t.device_mesh.ndim)
                    for t in (wq, wk)
                )
            n_kv = wk.shape[0] // hd
            tail = (wq.shape[1],) if ndim == 4 else ()
            q = wq.reshape(n_kv, hpk, hd, *tail)
            k = wk.reshape(n_kv, 1, hd, *tail)
            fused = torch.cat([q, k], dim=1)
            state_dict[f"{prefix}wqkv.{param}"] = fused.reshape(-1, *tail)


class SlidingWindowScaledDotProductAttention(ScaledDotProductInnerAttention):
    """``ScaledDotProductInnerAttention`` that honors ``sliding_window_size`` and packed documents.

    Upstream SDPA only supports plain causal attention. When
    ``sliding_window_size`` is set, each query attends to itself and the
    ``sliding_window_size`` previous keys, via an explicit band mask. When
    ``image_block_ids`` is provided, tokens of the same image block
    (id >= 0) also attend to each other in both directions; the window
    still bounds how far back a query looks. When
    ``segment_ids`` is provided, queries also only attend to keys from the same
    packed document (computed once per step in ``Decoder.forward``). This
    matches the attribute and packed-document convention the TPU splash and
    tokamax patches use, and the class name keeps matching their
    ``"ScaledDotProduct"`` lookup, so enabling a splash kernel still replaces
    this module.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ScaledDotProductInnerAttention.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.sliding_window_size: int | None = None

    def forward(
        self,
        q_BLHK: torch.Tensor,
        k_BLHK: torch.Tensor,
        v_BLHV: torch.Tensor,
        *,
        attention_masks: AttentionMasksType | None = None,
        scale: float | None = None,
        enable_gqa: bool = False,
        is_causal: bool = True,
        segment_ids: torch.Tensor | None = None,
        image_block_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if (
            self.sliding_window_size is None
            and segment_ids is None
            and image_block_ids is None
        ):
            return super().forward(
                q_BLHK,
                k_BLHK,
                v_BLHV,
                attention_masks=attention_masks,
                scale=scale,
                enable_gqa=enable_gqa,
                is_causal=is_causal,
                **kwargs,
            )
        if attention_masks is not None:
            raise ValueError(
                "SlidingWindowScaledDotProductAttention does not support "
                "attention_masks."
            )
        was_3d = q_BLHK.ndim == 3
        if was_3d:
            seq_len = None
            try:
                from torchtitan.experiments.tpu.components.unflatten_shim import (
                    get_unflatten_seq_len,
                )

                seq_len = get_unflatten_seq_len()
            except ImportError:
                pass
            num_tokens = q_BLHK.shape[0]
            if seq_len is None:
                seq_len = num_tokens
            elif num_tokens % seq_len != 0:
                raise ValueError(
                    f"TT-UNFLATTEN-SHIM: num_tokens ({num_tokens}) is not cleanly "
                    f"divisible by seq_len ({seq_len})."
                )
            batch_size = num_tokens // seq_len
            q_BLHK = q_BLHK.reshape(batch_size, seq_len, *q_BLHK.shape[1:])
            k_BLHK = k_BLHK.reshape(batch_size, seq_len, *k_BLHK.shape[1:])
            v_BLHV = v_BLHV.reshape(batch_size, seq_len, *v_BLHV.shape[1:])
        batch_size, seq_len = q_BLHK.shape[:2]
        pos = torch.arange(seq_len, device=q_BLHK.device)
        dist = pos[:, None] - pos[None, :]
        mask: torch.Tensor = (
            dist >= 0
            if is_causal
            else torch.ones_like(dist, dtype=torch.bool)
        )
        if image_block_ids is not None:
            # OR before the window and document ANDs, as in the reference:
            # window AND (causal OR same image block).
            block_local = (
                image_block_ids.to_local()
                if hasattr(image_block_ids, "to_local")
                else image_block_ids
            )
            block_BL = block_local.reshape(batch_size, seq_len)
            same_block_BLL = (block_BL.unsqueeze(2) == block_BL.unsqueeze(1)) & (
                block_BL.unsqueeze(2) >= 0
            )
            mask = mask.unsqueeze(0) | same_block_BLL
        if self.sliding_window_size is not None:
            mask = mask & (dist <= self.sliding_window_size)
        if segment_ids is not None:
            seg_local = (
                segment_ids.to_local()
                if hasattr(segment_ids, "to_local")
                else segment_ids
            )
            seg_BL = seg_local.reshape(batch_size, seq_len)
            same_doc_BLL = seg_BL.unsqueeze(2) == seg_BL.unsqueeze(1)
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            mask = mask & same_doc_BLL
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        with sdpa_kernel(self.sdpa_backends, set_priority=True):
            out_BHLV = F.scaled_dot_product_attention(
                q_BLHK.transpose(1, 2),
                k_BLHK.transpose(1, 2),
                v_BLHV.transpose(1, 2),
                attn_mask=mask,
                scale=scale,
                enable_gqa=enable_gqa,
            )
        out_BLHV = out_BHLV.transpose(1, 2)
        if was_3d:
            return out_BLHV.reshape(-1, *out_BLHV.shape[2:])
        return out_BLHV


class Gemma4Attention(GQAttention):
    """Gemma4 attention supporting hybrid sliding/global layers, K=V, and Q/K/V norms."""

    @dataclass(kw_only=True, slots=True)
    class Config(GQAttention.Config):
        v_norm: RMSNorm.Config
        is_sliding: bool = True
        sliding_window_size: int | None = None

    def __init__(self, config: Config) -> None:
        if (
            type(config.inner_attention)
            is ScaledDotProductInnerAttention.Config
        ):
            # Plain ScaledDotProductInnerAttention is causal-only and ignores
            # positions / segment_ids, silently attending across packed-document
            # boundaries on global layers (and only applying the sliding-window
            # band mask on sliding layers). All Gemma 4 recipes use packed C4 rows
            # where documents are delimited by positions resetting to 0. Wrapping
            # all layers in SlidingWindowScaledDotProductAttention aligns the
            # SDPA training baseline with Splash/Tokamax packed-document masking.
            config = dataclasses.replace(
                config,
                inner_attention=SlidingWindowScaledDotProductAttention.Config(
                    param_init=config.inner_attention.param_init,
                    sharding_config=config.inner_attention.sharding_config,
                ),
            )
        super().__init__(config)
        self.v_norm = config.v_norm.build()
        self.is_sliding = config.is_sliding
        self.sliding_window_size = config.sliding_window_size
        # Gemma4 normalizes Q, K, and V with RMSNorm and uses a softmax scale of 1.0.
        self.scaling = 1.0
        if self.is_sliding and self.sliding_window_size is not None:
            # HF's sliding_window includes the current token (0 <= q - kv < W),
            # while SlidingWindowScaledDotProductAttention and the TPU splash
            # kernels read inner_attention.sliding_window_size as the number of
            # *previous* keys (splash: LocalMask(window_size=(left, 0))).
            self.inner_attention.sliding_window_size = self.sliding_window_size - 1

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_masks: AttentionMasksType | None,
        positions: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        image_block_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xq_THK, xk_THK, xv_THV = self.qkv_linear(x_TD)

        if self.q_norm is not None or self.k_norm is not None:
            assert self.q_norm is not None and self.k_norm is not None
            xq_THK = self.q_norm(xq_THK)
            xk_THK = self.k_norm(xk_THK)
        xv_THV = self.v_norm(xv_THV)

        if self.rope is not None:
            xq_THK, xk_THK = self.rope(xq_THK, xk_THK, positions)

        mask: AttentionMasksType | None
        if isinstance(attention_masks, dict):
            mask = (
                attention_masks["sliding_window_mask"]
                if self.is_sliding
                else attention_masks["basic_mask"]
            )
        else:
            mask = attention_masks

        # Image tokens attend bidirectionally within their image on sliding
        # layers only; global layers stay causal.
        image_kwargs = {}
        if image_block_ids is not None and self.is_sliding:
            if not isinstance(
                self.inner_attention, SlidingWindowScaledDotProductAttention
            ):
                raise NotImplementedError(
                    "Image-block bidirectional attention is implemented for "
                    "the SDPA backend only; got "
                    f"{type(self.inner_attention).__name__}."
                )
            image_kwargs["image_block_ids"] = image_block_ids

        out_THV = self.inner_attention(
            xq_THK,
            xk_THK,
            xv_THV,
            attention_masks=mask,
            scale=self.scaling,
            enable_gqa=self.enable_gqa,
            positions=positions,
            segment_ids=segment_ids,
            **image_kwargs,
        ).contiguous()
        out_TD = out_THV.view(out_THV.shape[0], -1)
        return self.wo(out_TD)


class Gemma4FeedForward(FeedForward):
    """GeGLU feed-forward network (GELU with tanh approximation)."""

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.gelu(self.w1(x), approximate="tanh") * self.w3(x))


class Gemma4Router(TokenChoiceTopKRouter):
    """Gemma4 top-k router with input RMSNorm, learned input scale, and per-expert scale."""

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        dim: int
        norm: RMSNorm.Config

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.dim = config.dim
        self.root_size: float = config.dim**-0.5
        self.norm = config.norm.build()
        self.scale = nn.Parameter(torch.ones(config.dim))
        self.per_expert_scale = nn.Parameter(torch.ones(config.num_experts))

    def forward(
        self,
        x_TD: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        x_normed = self.norm(x_TD) * self.root_size * self.scale.to(x_TD.dtype)
        topk_scores_TK, topk_expert_ids_TK, routing_map_TE = super().forward(
            x_normed, expert_bias_E, **router_kwargs
        )
        expert_scales_TK = (
            topk_scores_TK.new_zeros(
                topk_scores_TK.shape[0],
                self.per_expert_scale.shape[0],
                dtype=topk_scores_TK.dtype,
            )
            + self.per_expert_scale.to(topk_scores_TK.dtype)
        ).gather(dim=-1, index=topk_expert_ids_TK)
        topk_scores_TK = topk_scores_TK * expert_scales_TK
        return topk_scores_TK, topk_expert_ids_TK, routing_map_TE


class Gemma4MoE(MoE):
    """Gemma4 MoE module applying ``pre_feedforward_layernorm_2`` to expert inputs while routing on residual ``x_TD``."""

    @dataclass(kw_only=True, slots=True)
    class Config(MoE.Config):
        pre_feedforward_layernorm_2: RMSNorm.Config | None = None

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.pre_feedforward_layernorm_2 = (
            config.pre_feedforward_layernorm_2.build()
            if config.pre_feedforward_layernorm_2 is not None
            else None
        )

    def forward(self, x_TD: torch.Tensor, **router_kwargs) -> torch.Tensor:
        # Router receives unnormalized residual x_TD (applies its own scale-free RMSNorm).
        (
            topk_scores_TK,
            topk_expert_ids_TK,
            routing_map_TE,
        ) = self.router(x_TD, self.expert_bias_E, **router_kwargs)
        num_local_tokens_per_expert_E = (
            routing_map_TE.sum(dim=0)
            if routing_map_TE is not None
            else _tokens_per_expert(
                topk_expert_ids_TK, self.tokens_per_expert_E.numel()
            )
        )

        if self.training:
            with torch.no_grad():
                self.tokens_per_expert_E.add_(num_local_tokens_per_expert_E)

        # Routed experts receive pre_feedforward_layernorm_2(x_TD).
        x_experts_TD = (
            self.pre_feedforward_layernorm_2(x_TD)
            if self.pre_feedforward_layernorm_2 is not None
            else x_TD
        )
        out_TD = self.routed_experts(
            x_experts_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            num_local_tokens_per_expert_E,
        )

        shared_out_TD = (
            self.shared_experts(x_TD) if self.shared_experts is not None else None
        )

        if shared_out_TD is not None:
            out_TD = out_TD + shared_out_TD
        return out_TD


class Gemma4TransformerBlock(TransformerBlock):
    """Gemma4 Transformer block with pre/post norms, layer_scalar, and parallel dense + MoE FFN."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        post_attention_layernorm: RMSNorm.Config
        post_feedforward_layernorm: RMSNorm.Config
        moe: Gemma4MoE.Config | None = None
        post_feedforward_layernorm_1: RMSNorm.Config | None = None
        post_feedforward_layernorm_2: RMSNorm.Config | None = None

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.attention = config.attention.build()
        self.attention_norm = config.attention_norm.build()
        self.post_attention_layernorm = config.post_attention_layernorm.build()

        self.ffn_norm = config.ffn_norm.build()
        self.post_feedforward_layernorm = config.post_feedforward_layernorm.build()
        assert config.feed_forward is not None
        self.feed_forward = config.feed_forward.build()

        self.moe_enabled = config.moe is not None
        self.moe: Gemma4MoE | None = None
        self.post_feedforward_layernorm_1: RMSNorm | None = None
        self.post_feedforward_layernorm_2: RMSNorm | None = None
        if self.moe_enabled:
            assert config.moe is not None
            assert config.post_feedforward_layernorm_1 is not None
            assert config.post_feedforward_layernorm_2 is not None
            self.moe = config.moe.build()
            self.post_feedforward_layernorm_1 = (
                config.post_feedforward_layernorm_1.build()
            )
            self.post_feedforward_layernorm_2 = (
                config.post_feedforward_layernorm_2.build()
            )

        self.register_buffer("layer_scalar", torch.ones(1), persistent=True)

    def _init_self_buffers(
        self, *, buffer_device: torch.device | None = None
    ) -> None:
        device = buffer_device or self.layer_scalar.device
        self.layer_scalar = torch.ones(
            1, dtype=self.layer_scalar.dtype, device=device
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_masks: AttentionMasksType | None,
        positions: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        image_block_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_attn = self.attention(
            self.attention_norm(x),
            attention_masks,
            positions,
            segment_ids=segment_ids,
            image_block_ids=image_block_ids,
        )
        h = x + self.post_attention_layernorm(h_attn)

        h_mlp = self.feed_forward(self.ffn_norm(h))
        if self.moe_enabled:
            assert self.moe is not None
            assert self.post_feedforward_layernorm_1 is not None
            assert self.post_feedforward_layernorm_2 is not None
            h_mlp = self.post_feedforward_layernorm_1(h_mlp)
            h_moe = self.post_feedforward_layernorm_2(self.moe(h))
            h_ffn = h_mlp + h_moe
        else:
            h_ffn = h_mlp

        out = h + self.post_feedforward_layernorm(h_ffn)
        return out * self.layer_scalar.to(out.dtype)


class Gemma4Model(Decoder):
    """Gemma4 text decoder model supporting hybrid sliding/global attention and dense/MoE blocks."""

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 5376
        vocab_size: int = 262144
        enable_weight_tying: bool = True
        sliding_window_size: int = 1024

        def update_from_config(
            self,
            *,
            config,
            **kwargs,
        ) -> None:
            from torchtitan.experiments.tpu.examples.gemma4.sharding import (
                set_gemma4_sharding_config,
            )
            from torchtitan.models.common import config_utils

            Decoder.Config.update_from_config(self, config=config, **kwargs)
            parallelism = config.parallelism
            max_context_length = config.training.max_context_length
            tp = parallelism.tensor_parallel_degree
            if tp > 1:
                for idx, layer in enumerate(self.layers):
                    attn = layer.attention
                    assert isinstance(attn, Gemma4Attention.Config)
                    if attn.n_heads % tp != 0 or (
                        attn.n_kv_heads is not None and attn.n_kv_heads % tp != 0
                    ):
                        raise ValueError(
                            f"Tensor parallel degree (tp={tp}) must divide "
                            f"layer {idx} n_heads ({attn.n_heads}) and "
                            f"n_kv_heads ({attn.n_kv_heads})."
                        )
            if parallelism.context_parallel_degree > 1:
                raise NotImplementedError(
                    "Context parallelism is not supported for Gemma4 on TPU yet."
                )

            if hasattr(config_utils, "moe_load_balance_aux_loss_configs"):
                if config_utils.moe_load_balance_aux_loss_configs(self.layers):
                    missing = [
                        name
                        for name in (
                            "local_global_batch_size",
                            "global_batch_size",
                        )
                        if kwargs.get(name) is None
                    ]
                    if missing:
                        raise ValueError(
                            "MoELoadBalanceAuxLoss is configured, so "
                            "update_from_config needs "
                            f"{' and '.join(missing)} (in samples, as Trainer "
                            "passes them)."
                        )
                    config_utils.update_moe_aux_loss_configs(
                        self.layers,
                        pp_enabled=parallelism.pipeline_parallel_degree > 1,
                        local_global_batch_size=kwargs[
                            "local_global_batch_size"
                        ],
                        global_batch_size=kwargs["global_batch_size"],
                        seq_len=max_context_length,
                    )
            else:
                local_global_batch_size = kwargs.get(
                    "local_global_batch_size",
                    config.training.num_tokens_per_microbatch_per_dp_rank
                    // max_context_length,
                )
                global_batch_size = kwargs.get("global_batch_size")
                if global_batch_size is None:
                    global_batch_size = config.training.num_tokens_per_train_step
                    if global_batch_size > 0:
                        global_batch_size //= max_context_length
                if global_batch_size < 0:
                    global_batch_size = local_global_batch_size
                config_utils.update_moe_aux_loss_configs(
                    self.layers,
                    pp_enabled=parallelism.pipeline_parallel_degree > 1,
                    local_global_batch_size=local_global_batch_size,
                    global_batch_size=global_batch_size,
                )

            for layer in self.layers:
                assert isinstance(layer, Gemma4TransformerBlock.Config)
                attn = layer.attention
                assert isinstance(attn, Gemma4Attention.Config)
                if (
                    isinstance(attn.inner_attention, VarlenInnerAttention.Config)
                    and attn.is_sliding
                    and attn.sliding_window_size is not None
                ):
                    attn.inner_attention = VarlenInnerAttention.Config(
                        window_size=(attn.sliding_window_size - 1, 0)
                    )
                if (
                    layer.moe is not None
                    and hasattr(config, "debug")
                    and hasattr(config.debug, "moe_force_load_balance")
                ):
                    layer.moe.router._debug_force_load_balance = (
                        config.debug.moe_force_load_balance
                    )

            if (
                self.enable_weight_tying
                and parallelism.pipeline_parallel_degree > 1
            ):
                raise NotImplementedError(
                    "Weight tying is not supported with Pipeline Parallelism."
                )

            if isinstance(
                self.layers[0].attention.inner_attention,
                FlexInnerAttention.Config,
            ):
                block_size = self.layers[0].attention.inner_attention.block_size
                if (
                    isinstance(block_size, int)
                    and max_context_length % block_size != 0
                ):
                    logger.warning(
                        f"training.max_context_length ({max_context_length}) is not divisible by "
                        f"FlexInnerAttention block_size ({block_size})."
                    )

            set_gemma4_sharding_config(
                self,
                enable_sp=parallelism.enable_sequence_parallel,
                enable_ep=parallelism.expert_parallel_degree > 1,
            )

        def get_nparams_and_flops(
            self, model: nn.Module, seq_len: int
        ) -> tuple[int, int]:
            """Parameter count and MaxText-style training FLOPs per token."""
            if seq_len <= 0:
                raise ValueError("Sequence length must be positive")
            if not self.layers:
                raise ValueError("Model must have at least one decoder layer")

            nparams = sum(parameter.numel() for parameter in model.parameters())

            dim = self.dim
            # MaxText counts the LM-head projection but not the embedding lookup.
            forward_weight_flops = 2 * dim * self.vocab_size
            forward_attention_flops = 0

            for layer in self.layers:
                if not isinstance(layer, Gemma4TransformerBlock.Config):
                    raise ValueError("Expected Gemma4TransformerBlock.Config")
                attention = layer.attention
                if not isinstance(attention, Gemma4Attention.Config):
                    raise ValueError("Expected Gemma4Attention.Config")

                n_heads = attention.n_heads
                n_kv_heads = attention.n_kv_heads or n_heads
                head_dim = attention.head_dim or dim // n_heads

                if isinstance(attention.qkv_linear, FusedQKVLinearKeqV.Config) or getattr(
                    attention.qkv_linear, "k_eq_v", False
                ):
                    # Global K=V layers have only Q, K, and O projections (no V projection).
                    qkv_out = (n_heads + n_kv_heads) * head_dim
                else:
                    qkv_out = (n_heads + 2 * n_kv_heads) * head_dim
                forward_weight_flops += 2 * dim * (qkv_out + n_heads * head_dim)

                eff_seq_len = (
                    min(seq_len, attention.sliding_window_size)
                    if attention.is_sliding and attention.sliding_window_size
                    else seq_len
                )
                forward_attention_flops += 2 * eff_seq_len * n_heads * head_dim

                feed_forward = layer.feed_forward
                if feed_forward is not None:
                    if not isinstance(feed_forward, FeedForward.Config):
                        raise ValueError("Expected FeedForward.Config")
                    forward_weight_flops += 6 * dim * feed_forward.w1.out_features

                moe = layer.moe
                if moe is not None:
                    if not isinstance(moe, MoE.Config):
                        raise ValueError("Expected MoE.Config")
                    experts_hidden_dim = (
                        moe.routed_experts.inner_experts.hidden_dim
                    )
                    forward_weight_flops += (
                        2 * dim * moe.num_experts
                        + 6 * dim * experts_hidden_dim * moe.router.top_k
                    )

            return nparams, 3 * (forward_weight_flops + forward_attention_flops)

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.sliding_window_size = config.sliding_window_size

    def get_attention_masks(
        self,
        positions: torch.Tensor,
        *,
        padding_mask: torch.Tensor | None = None,
        max_num_documents: int | None = None,
        max_context_length: int | None = None,
    ) -> AttentionMasksType | None:
        attn_config = self.config.first_attention
        if attn_config is None:
            return None
        inner_attn = attn_config.inner_attention
        if isinstance(inner_attn, FlexInnerAttention.Config):
            base_mods = [
                get_causal_mask_mod(),
                get_efficient_causal_mask_mod_for_packed_document(positions),
            ]
            basic_mask = self._create_flex_attention_mask(
                positions,
                attn_config,
                base_mods,
            )
            sliding_window_mask = self._create_flex_attention_mask(
                positions,
                attn_config,
                [
                    *base_mods,
                    get_sliding_window_mask_mod(self.sliding_window_size),
                ],
            )
            return {
                "basic_mask": basic_mask,
                "sliding_window_mask": sliding_window_mask,
            }
        return super().get_attention_masks(
            positions,
            padding_mask=padding_mask,
            max_num_documents=max_num_documents,
            max_context_length=max_context_length,
        )


class Gemma4MultimodalModel(Gemma4Model):
    """``Gemma4Model`` with a vision tower, for image input.

    A subclass, so that text-only ``Gemma4Model`` is unchanged and keeps the
    stock ``Decoder`` forward.

    With ``pixel_values``, the forward replaces the embeddings at
    ``image_token_id`` tokens with the images' soft tokens, and sliding-window
    layers let the tokens of one image attend to each other in both
    directions (global layers stay causal). Without images it is the
    text-only forward.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4Model.Config):
        vision_encoder: Gemma4VisionEncoder.Config
        # Projects the tower's soft tokens into the text embedding space.
        embed_vision: Gemma4MultimodalEmbedder.Config
        # Placeholder token whose embeddings are replaced by soft tokens; one
        # per soft token. HF ``Gemma4Config.image_token_id``.
        image_token_id: int = 258_880

        def update_from_config(
            self,
            *,
            config,
            **kwargs,
        ) -> None:
            Gemma4Model.Config.update_from_config(self, config=config, **kwargs)
            # The tower has no sharding config yet.
            if config.parallelism.tensor_parallel_degree > 1:
                raise NotImplementedError(
                    "Tensor parallelism is not supported for the Gemma4 "
                    "vision tower yet."
                )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.vision_encoder = config.vision_encoder.build()
        self.embed_vision = config.embed_vision.build()

    def encode_images(
        self,
        pixel_values: torch.Tensor,
        pixel_position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode padded image patches into text-space soft tokens.

        Args:
            pixel_values: ``(N, P, 3 * patch_size**2)`` patches in ``[0, 1]``.
            pixel_position_ids: ``(N, P, 2)`` patch ``(x, y)`` positions, with
                ``(-1, -1)`` for padding patches.

        Returns:
            ``(soft_tokens, valid)``: ``(N, L, dim)`` embeddings and the
            ``(N, L)`` mask of the rows that hold image content.
        """
        soft_tokens, valid = self.vision_encoder(pixel_values, pixel_position_ids)
        return self.embed_vision(soft_tokens), valid

    def forward(  # pyrefly: ignore[bad-override]
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_masks: AttentionMasksType | None = None,
        *,
        pixel_values: torch.Tensor | None = None,
        pixel_position_ids: torch.Tensor | None = None,
        special_tokens: dict[str, int] | None = None,
    ):
        """Decoder forward with optional image input.

        Args:
            tokens: token ids, with a run of ``image_token_id`` per image: as
                many placeholders as the image has valid soft tokens, images
                in the order of ``pixel_values``.
            positions: as in ``Decoder.forward``.
            attention_masks: as in ``Decoder.forward``.
            pixel_values: ``(N, P, 3 * patch_size**2)`` padded patches, or None
                for a text-only batch.
            pixel_position_ids: ``(N, P, 2)`` patch positions, ``(-1, -1)`` on
                padding.
            special_tokens: the data pipeline's special token ids. Its
                ``image_id`` must be this model's ``image_token_id``.
        """
        if special_tokens is not None:
            data_image_id = special_tokens.get("image_id")
            if data_image_id != self.config.image_token_id:
                raise ValueError(
                    f"The data pipeline marks images with token {data_image_id} "
                    f"but the model expects {self.config.image_token_id}."
                )
        if pixel_values is None:
            return super().forward(tokens, positions, attention_masks)
        if pixel_position_ids is None:
            raise ValueError("pixel_values requires pixel_position_ids.")

        is_image = tokens == self.config.image_token_id
        h = self.tok_embeddings(tokens)
        soft_tokens, valid = self.encode_images(pixel_values, pixel_position_ids)
        h = fuse_image_tokens(h, is_image, soft_tokens, valid)
        image_block_ids = image_block_ids_from_mask(is_image)

        segment_ids = (
            segment_ids_from_positions(positions) if positions is not None else None
        )
        for layer in self.layers.values():
            h = layer(h, attention_masks, positions, segment_ids, image_block_ids)
        h = self.norm(h) if self.norm is not None else h
        if self._skip_lm_head:
            return h
        return self.lm_head(h) if self.lm_head is not None else h

    def preprocess_inputs(
        self,
        input_dict: dict[str, torch.Tensor],
        *,
        parallel_dims,
        parallelism,
        max_num_documents: int | None = None,
        max_context_length: int | None = None,
    ):
        """``Decoder.preprocess_inputs`` plus the SPMD layout of the image inputs.

        The image tensors are local to each DP rank, like the other VLMs'.
        """
        batch = dict(input_dict)
        image_inputs = {
            name: batch.pop(name)
            for name in ("pixel_values", "pixel_position_ids")
            if name in batch
        }
        inputs, labels, extra_kwargs = super().preprocess_inputs(
            batch,
            parallel_dims=parallel_dims,
            parallelism=parallelism,
            max_num_documents=max_num_documents,
            max_context_length=max_context_length,
        )
        if image_inputs:
            layout = multimodal_input_sharding()["pixel_values"]
            annotate_input_spmd_types(
                parallel_dims, image_inputs, {name: layout for name in image_inputs}
            )
            extra_kwargs.update(image_inputs)
        return inputs, labels, extra_kwargs


__all__ = [
    "FusedQKVLinearKeqV",
    "Gemma4Attention",
    "Gemma4Embedding",
    "Gemma4FeedForward",
    "Gemma4MoE",
    "Gemma4Model",
    "Gemma4MultimodalModel",
    "Gemma4RoPE",
    "Gemma4Router",
    "Gemma4TransformerBlock",
    "fused_qk_param_init",
]
