"""Gemma 4 vision tower and multimodal projector (image input).

Port of HuggingFace ``Gemma4VisionModel`` and ``Gemma4MultimodalEmbedder``.
The 31B and 26B-A4B checkpoints share one tower: 27 layers, width 1152,
16 heads, MLP 4304, 16 x 16 pixel patches, 3 x 3 pooling.

Images stay padded end to end, so every shape is static:

* ``pixel_values`` is ``(N, P, 3 * patch_size**2)`` in ``[0, 1]`` and
  ``pixel_position_ids`` is ``(N, P, 2)`` holding each patch's ``(x, y)``,
  with ``(-1, -1)`` marking padding patches. ``P`` is the patch budget
  (2520 for the released processor).
* The encoder returns ``(N, P // pooling_kernel_size**2, D)`` soft tokens and a
  ``(N, P // pooling_kernel_size**2)`` validity mask. HuggingFace instead drops
  the invalid rows with boolean indexing; callers here mask them.

An image whose patches are all padding (a filler slot in a fixed-size batch)
yields finite values and an all-False mask.

Shape suffixes: N = images, P = patches, L = soft tokens, D = vision width,
H = heads, K = head dim.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.protocols.module import Module, ModuleDict


def axial_rope_cos_sin(
    pixel_position_ids_NP2: torch.Tensor, head_dim: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cos and sin tables ``(N, P, K)`` of the 2-D axial RoPE.

    The first half of the head dim rotates by the patch's x position and the
    second half by its y position, both with the same ``K // 4`` frequencies.
    """
    spatial_dim = head_dim // 2
    exponents = (
        torch.arange(
            0,
            spatial_dim,
            2,
            dtype=torch.float32,
            device=pixel_position_ids_NP2.device,
        )
        / spatial_dim
    )
    inv_freq = 1.0 / (theta**exponents)
    angles_NP2F = pixel_position_ids_NP2[..., None].float() * inv_freq
    angles_x, angles_y = angles_NP2F[:, :, 0], angles_NP2F[:, :, 1]
    angles_NPK = torch.cat([angles_x, angles_x, angles_y, angles_y], dim=-1)
    return angles_NPK.cos(), angles_NPK.sin()


def apply_axial_rope(
    x_NPHK: torch.Tensor, cos_NPK: torch.Tensor, sin_NPK: torch.Tensor
) -> torch.Tensor:
    """Rotate the x half and the y half of the head dim independently."""
    x = x_NPHK.unflatten(-1, (2, -1))
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    cos = cos_NPK.to(x.dtype).unflatten(-1, (2, -1)).unsqueeze(2)
    sin = sin_NPK.to(x.dtype).unflatten(-1, (2, -1)).unsqueeze(2)
    return (x * cos + rotated * sin).flatten(-2)


def image_block_ids_from_mask(is_image: torch.Tensor) -> torch.Tensor:
    """Number each contiguous run of image tokens along the last dim; text is -1.

    Tokens of one image are consecutive placeholders, so a run is one image.
    Sliding-window layers let the tokens of a run attend to each other in both
    directions.
    """
    previous = F.pad(is_image[..., :-1], (1, 0), value=False)
    starts = is_image & ~previous
    block_ids = starts.to(torch.int32).cumsum(dim=-1) - 1
    return block_ids.masked_fill(~is_image, -1)


def fuse_image_tokens(
    h: torch.Tensor,
    is_image: torch.Tensor,
    soft_tokens_NLD: torch.Tensor,
    valid_NL: torch.Tensor,
) -> torch.Tensor:
    """Replace the embeddings at image tokens with the images' soft tokens.

    The r-th image token of the batch (in ``h``'s flattened order) takes the
    r-th valid soft token (images in batch order, raster order within an
    image). The number of image tokens must equal ``valid_NL.sum()``; that is
    data dependent, so it is the data pipeline's contract and is not checked
    here.

    Args:
        h: ``(..., D)`` token embeddings.
        is_image: ``(...)`` bool, True at image placeholder tokens.
        soft_tokens_NLD: padded soft tokens from ``encode_images``.
        valid_NL: which soft tokens hold image content.
    """
    dim = h.shape[-1]
    h_TD = h.reshape(-1, dim)
    is_image_T = is_image.reshape(-1)
    soft_SD = soft_tokens_NLD.reshape(-1, dim).to(h.dtype)
    valid_count_S = valid_NL.reshape(-1).to(torch.int64).cumsum(dim=0)
    # 1-based rank of each image token among the image tokens.
    rank_T = is_image_T.to(torch.int64).cumsum(dim=0).clamp(min=1)
    # The first soft-token row whose running valid count reaches that rank.
    source_T = torch.searchsorted(valid_count_S, rank_T).clamp(
        max=soft_SD.shape[0] - 1
    )
    fused_TD = torch.where(is_image_T.unsqueeze(-1), soft_SD[source_T], h_TD)
    return fused_TD.reshape(h.shape)


class Gemma4VisionAttention(Module):
    """Bidirectional self-attention with q/k/v norms, axial RoPE and no softmax scale."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        n_heads: int
        head_dim: int
        wq: Linear.Config
        wk: Linear.Config
        wv: Linear.Config
        wo: Linear.Config
        q_norm: RMSNorm.Config
        k_norm: RMSNorm.Config
        v_norm: RMSNorm.Config

    def __init__(self, config: Config) -> None:
        super().__init__()
        if config.head_dim % 4 != 0:
            raise ValueError(
                f"Axial RoPE needs head_dim divisible by 4; got {config.head_dim}"
            )
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.wq = config.wq.build()
        self.wk = config.wk.build()
        self.wv = config.wv.build()
        self.wo = config.wo.build()
        self.q_norm = config.q_norm.build()
        self.k_norm = config.k_norm.build()
        self.v_norm = config.v_norm.build()

    def forward(
        self,
        x_NPD: torch.Tensor,
        cos_NPK: torch.Tensor,
        sin_NPK: torch.Tensor,
        key_mask_N11P: torch.Tensor,
    ) -> torch.Tensor:
        n, p, _ = x_NPD.shape
        head_shape = (n, p, self.n_heads, self.head_dim)
        q = self.q_norm(self.wq(x_NPD).view(head_shape))
        k = self.k_norm(self.wk(x_NPD).view(head_shape))
        v = self.v_norm(self.wv(x_NPD).view(head_shape))
        q = apply_axial_rope(q, cos_NPK, sin_NPK)
        k = apply_axial_rope(k, cos_NPK, sin_NPK)
        out_NHPK = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=key_mask_N11P,
            scale=1.0,
        )
        return self.wo(out_NHPK.transpose(1, 2).reshape(n, p, -1))


class Gemma4VisionBlock(Module):
    """Sandwich-norm block: ``x + norm(attn(norm(x)))`` then the same for the MLP."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        attention: Gemma4VisionAttention.Config
        feed_forward: FeedForward.Config
        attention_norm: RMSNorm.Config
        post_attention_layernorm: RMSNorm.Config
        ffn_norm: RMSNorm.Config
        post_feedforward_layernorm: RMSNorm.Config

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.post_attention_layernorm = config.post_attention_layernorm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.post_feedforward_layernorm = config.post_feedforward_layernorm.build()

    def forward(
        self,
        x_NPD: torch.Tensor,
        cos_NPK: torch.Tensor,
        sin_NPK: torch.Tensor,
        key_mask_N11P: torch.Tensor,
    ) -> torch.Tensor:
        h = x_NPD + self.post_attention_layernorm(
            self.attention(self.attention_norm(x_NPD), cos_NPK, sin_NPK, key_mask_N11P)
        )
        return h + self.post_feedforward_layernorm(self.feed_forward(self.ffn_norm(h)))


class Gemma4VisionPatchEmbedder(Module):
    """Linear patch projection plus a learned position embedding per axis."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        input_proj: Linear.Config
        position_embedding_size: int

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.input_proj = config.input_proj.build()
        self.position_embedding_table = nn.Parameter(
            torch.empty(
                2, config.position_embedding_size, config.input_proj.out_features
            )
        )

    def forward(
        self,
        pixel_values_NPC: torch.Tensor,
        pixel_position_ids_NP2: torch.Tensor,
        padding_NP: torch.Tensor,
    ) -> torch.Tensor:
        # The processor does not normalize; [0, 1] is mapped to [-1, 1] here.
        pixel_values_NPC = 2 * (pixel_values_NPC - 0.5)
        h_NPD = self.input_proj(pixel_values_NPC.to(self.input_proj.weight.dtype))
        # Padding positions are -1: clamp them for the lookup, then zero them.
        positions = pixel_position_ids_NP2.clamp(min=0)
        pos_NPD = F.embedding(
            positions[..., 0], self.position_embedding_table[0]
        ) + F.embedding(positions[..., 1], self.position_embedding_table[1])
        pos_NPD = pos_NPD.masked_fill(padding_NP.unsqueeze(-1), 0.0)
        return h_NPD + pos_NPD


class Gemma4VisionEncoder(Module):
    """Gemma 4 vision tower: patch embedding, transformer, pooling, standardization."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        patch_size: int = 16
        pooling_kernel_size: int = 3
        rope_theta: float = 100.0
        # The 31B / 26B-A4B tower rescales its soft tokens with stored
        # per-channel statistics (``std_bias`` / ``std_scale`` buffers).
        standardize: bool = True
        patch_embedder: Gemma4VisionPatchEmbedder.Config
        layers: list  # list[Gemma4VisionBlock.Config]

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.dim = config.dim
        self.pooling_kernel_size = config.pooling_kernel_size
        self.rope_theta = config.rope_theta
        self.head_dim = config.layers[0].attention.head_dim
        self.patch_embedder = config.patch_embedder.build()
        self.layers = ModuleDict()
        for i, layer_config in enumerate(config.layers):
            self.layers[str(i)] = layer_config.build()
        self.standardize = config.standardize
        if self.standardize:
            self.register_buffer("std_bias", torch.zeros(config.dim), persistent=True)
            self.register_buffer("std_scale", torch.ones(config.dim), persistent=True)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if not self.standardize:
            return
        device = buffer_device or self.std_bias.device
        self.std_bias = torch.zeros(
            self.dim, dtype=self.std_bias.dtype, device=device
        )
        self.std_scale = torch.ones(
            self.dim, dtype=self.std_scale.dtype, device=device
        )

    def _pool(
        self,
        h_NPD: torch.Tensor,
        pixel_position_ids_NP2: torch.Tensor,
        valid_NP: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Average each ``k x k`` patch window into one soft token, in float32.

        Soft tokens are in raster order of the pooled grid, so an image of
        ``W x H`` patches fills the first ``(W // k) * (H // k)`` of the ``L``
        slots.
        """
        k = self.pooling_kernel_size
        num_soft_tokens = h_NPD.shape[1] // (k * k)
        positions = pixel_position_ids_NP2.clamp(min=0)
        width_N1 = positions[..., 0].max(dim=-1, keepdim=True)[0] + 1
        cells = torch.div(positions, k, rounding_mode="floor")
        cell_index_NP = cells[..., 0] + (width_N1 // k) * cells[..., 1]
        weights_NPL = F.one_hot(cell_index_NP, num_soft_tokens).float()
        weights_NPL = weights_NPL * valid_NP.unsqueeze(-1)
        pooled_NLD = weights_NPL.transpose(1, 2) @ h_NPD.float() / (k * k)
        return pooled_NLD, weights_NPL.sum(dim=1) > 0

    def forward(
        self, pixel_values_NPC: torch.Tensor, pixel_position_ids_NP2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode padded patches into padded soft tokens.

        Returns:
            ``(soft_tokens_NLD, valid_NL)``. Rows where ``valid_NL`` is False
            hold no image content and must be ignored.
        """
        k = self.pooling_kernel_size
        if pixel_values_NPC.shape[1] % (k * k) != 0:
            raise ValueError(
                f"The patch budget ({pixel_values_NPC.shape[1]}) must be a "
                f"multiple of pooling_kernel_size**2 ({k * k})."
            )
        padding_NP = (pixel_position_ids_NP2 == -1).all(dim=-1)
        valid_NP = ~padding_NP
        h_NPD = self.patch_embedder(pixel_values_NPC, pixel_position_ids_NP2, padding_NP)
        # Padding patches are never attended to. An all-padding image keeps
        # every key instead, so its softmax stays finite.
        key_mask_N11P = (valid_NP | ~valid_NP.any(dim=-1, keepdim=True))[
            :, None, None, :
        ]
        cos_NPK, sin_NPK = axial_rope_cos_sin(
            pixel_position_ids_NP2, self.head_dim, self.rope_theta
        )
        for layer in self.layers.values():
            h_NPD = layer(h_NPD, cos_NPK, sin_NPK, key_mask_N11P)
        h_NPD = h_NPD.masked_fill(padding_NP.unsqueeze(-1), 0.0)
        pooled_NLD, valid_NL = self._pool(h_NPD, pixel_position_ids_NP2, valid_NP)
        # The sqrt(dim) scale can exceed the float16 range; it and the
        # standardization that cancels it run in float32.
        pooled_NLD = pooled_NLD * self.dim**0.5
        if self.standardize:
            pooled_NLD = (pooled_NLD - self.std_bias.float()) * self.std_scale.float()
        return pooled_NLD.to(h_NPD.dtype), valid_NL


class Gemma4MultimodalEmbedder(Module):
    """Projects soft tokens into the text embedding space (HF ``embed_vision``)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        norm: RMSNorm.Config
        projection: Linear.Config

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.norm = config.norm.build()
        self.projection = config.projection.build()

    def forward(self, soft_tokens: torch.Tensor) -> torch.Tensor:
        return self.projection(self.norm(soft_tokens))


__all__ = [
    "Gemma4MultimodalEmbedder",
    "Gemma4VisionAttention",
    "Gemma4VisionBlock",
    "Gemma4VisionEncoder",
    "Gemma4VisionPatchEmbedder",
    "apply_axial_rope",
    "axial_rope_cos_sin",
    "fuse_image_tokens",
    "image_block_ids_from_mask",
]
