# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LingBot-VA video-action transformer (training path).

Port of ``wan_va/modules/model.py::WanTransformer3DModel.forward_train`` from
https://github.com/Robbyant/lingbot-va. Submodule names match the released
checkpoint, so its state dict loads without key remapping.

Every sample contributes four token groups to one flat sequence, in this
order: noisy video, clean video, noisy actions, clean actions. All samples of
a batch are concatenated into a single sequence of length ``L`` and kept
apart by the attention mask (see ``mask.py``).

Shape suffixes: B batch, F latent frames, L packed sequence length, T text
tokens, D model width, H heads.
"""

import math
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn, Tensor

from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import GELU, Identity, RMSNorm, SiLU
from torchtitan.models.utils import quadratic_attention_flops_per_token
from torchtitan.protocols import BaseModel
from torchtitan.protocols.module import Module, ModuleList

# Text tokens per sample produced by the cached Wan2.2 text encoder.
TEXT_TOKENS_PER_SAMPLE = 512


# Explicit initializers for every parameter. Without them, initialization falls
# back to ``reset_parameters()``, which reads parameters through attribute
# access; under SimpleFSDP that returns a gathered copy, so the stored
# parameter would stay uninitialized. Training starts from the released
# checkpoint, so these only matter for random-init runs.
_LINEAR_INIT = {"weight": partial(nn.init.normal_, std=0.02), "bias": nn.init.zeros_}
_NORM_INIT = {"weight": nn.init.ones_, "bias": nn.init.zeros_}


def _scale_shift_init(param: nn.Parameter) -> None:
    nn.init.normal_(param, std=param.shape[-1] ** -0.5)


def _linear(in_features: int, out_features: int) -> Linear:
    return Linear.Config(
        in_features=in_features,
        out_features=out_features,
        bias=True,
        param_init=_LINEAR_INIT,
    ).build()


class FP32LayerNorm(nn.LayerNorm, Module):
    """LayerNorm computed in float32 and cast back to the input dtype."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        normalized_shape: int
        eps: float = 1e-6
        elementwise_affine: bool = False

    def __init__(self, config: Config):
        super().__init__(
            config.normalized_shape,
            eps=config.eps,
            elementwise_affine=config.elementwise_affine,
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(
            x.float(),
            self.normalized_shape,
            self.weight.float() if self.weight is not None else None,
            self.bias.float() if self.bias is not None else None,
            self.eps,
        ).to(x.dtype)


def sinusoidal_timestep_embedding(timesteps: Tensor, dim: int) -> Tensor:
    """diffusers ``Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0)``."""
    half = dim // 2
    exponent = -math.log(10000) * torch.arange(
        half, dtype=torch.float32, device=timesteps.device
    )
    freqs = torch.exp(exponent / half)
    args = timesteps[:, None].float() * freqs[None, :]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class MLPEmbedder(Module):
    """Two linear layers with an activation in between (diffusers key names)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        in_dim: int
        hidden_dim: int
        activation: str  # "silu" or "gelu_tanh"

    def __init__(self, config: Config):
        super().__init__()
        self.linear_1 = _linear(config.in_dim, config.hidden_dim)
        if config.activation == "silu":
            self.act = SiLU.Config().build()
        elif config.activation == "gelu_tanh":
            self.act = GELU.Config(approximate="tanh").build()
        else:
            raise ValueError(f"Unsupported activation: {config.activation}")
        self.linear_2 = _linear(config.hidden_dim, config.hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_2(self.act(self.linear_1(x)))


class TimeTextEmbedding(Module):
    """Per-token timestep embedding and the text projection."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        time_freq_dim: int
        time_proj_dim: int
        text_embed_dim: int

    def __init__(self, config: Config):
        super().__init__()
        self.time_freq_dim = config.time_freq_dim
        self.time_embedder = MLPEmbedder.Config(
            in_dim=config.time_freq_dim, hidden_dim=config.dim, activation="silu"
        ).build()
        self.act_fn = SiLU.Config().build()
        self.time_proj = _linear(config.dim, config.time_proj_dim)
        self.text_embedder = MLPEmbedder.Config(
            in_dim=config.text_embed_dim, hidden_dim=config.dim, activation="gelu_tanh"
        ).build()

    def forward(self, timesteps_L: Tensor) -> tuple[Tensor, Tensor]:
        freq = sinusoidal_timestep_embedding(timesteps_L, self.time_freq_dim)
        freq = freq.to(self.time_embedder.linear_1.weight.dtype)
        temb_LD = self.time_embedder(freq)
        timestep_proj = self.time_proj(self.act_fn(temb_LD))
        return temb_LD, timestep_proj


def get_mesh_id(num_frames: int, height: int, width: int, *, action: bool) -> Tensor:
    """(frame, row, column) position of every token, as a ``[3, N]`` float64 tensor.

    Action tokens sit at fractional frame positions inside their frame and use
    -1 for both spatial axes, as in the reference implementation.
    """
    f_idx = torch.arange(num_frames, dtype=torch.float64, device="cpu")
    h_idx = torch.arange(height, dtype=torch.float64, device="cpu")
    w_idx = torch.arange(width, dtype=torch.float64, device="cpu")
    ff, hh, ww = torch.meshgrid(f_idx, h_idx, w_idx, indexing="ij")
    if action:
        # The reference forms these fractional positions in float32.
        offset = torch.ones([height], dtype=torch.float32, device="cpu").cumsum(0)
        offset = offset / (height + 1)
        ff = (ff.float() + offset.view(1, -1, 1)).double()
        hh = torch.full_like(hh, -1)
        ww = torch.full_like(ww, -1)
    return torch.stack([ff, hh, ww], dim=0).flatten(1)


class RotaryPosEmbed(Module):
    """3D rotary embedding over (frame, row, column) positions."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        attention_head_dim: int
        theta: float = 10000.0

    def __init__(self, config: Config):
        super().__init__()
        head_dim = config.attention_head_dim
        self.h_dim = head_dim // 3
        self.w_dim = head_dim // 3
        self.f_dim = head_dim - 2 * (head_dim // 3)
        self.theta = config.theta

    def _freqs_base(self, dim: int) -> Tensor:
        exponent = torch.arange(0, dim, 2, dtype=torch.float64, device="cpu")
        return 1.0 / (self.theta ** (exponent[: dim // 2] / dim))

    def forward(self, grid_ids_3L: Tensor, device: torch.device) -> Tensor:
        """Returns ``[L, head_dim // 2, 2]`` float32 (cos, sin) pairs.

        Angles are formed in float64 on the host, as in the reference, and
        rounded to float32 before the trigonometric functions.
        """
        with torch.no_grad():
            angles = torch.cat(
                [
                    grid_ids_3L[axis].unsqueeze(-1) * self._freqs_base(dim)
                    for axis, dim in enumerate((self.f_dim, self.h_dim, self.w_dim))
                ],
                dim=-1,
            ).float()
            return torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1).to(
                device
            )


def apply_rotary_emb(x_LHK: Tensor, cos_sin: Tensor) -> Tensor:
    """Rotates adjacent feature pairs of ``x`` by the per-token angles.

    Real-valued equivalent of the reference's complex multiplication. The
    reference multiplies in float64; here the product is formed in float32,
    which only differs before rounding to the model's bfloat16.
    """
    cos = cos_sin[..., 0][:, None, :]
    sin = cos_sin[..., 1][:, None, :]
    x = x_LHK.float().unflatten(-1, (-1, 2))
    x0, x1 = x[..., 0], x[..., 1]
    out = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)
    return out.flatten(-2).to(x_LHK.dtype)


class MaskedInnerAttention(Module):
    """Scaled dot-product attention with a dense boolean mask.

    ``attn_mask`` is ``[L_q, L_k]`` with True where attention is allowed, or
    None for full attention. This is the portable reference kernel; it holds
    the full ``H x L_q x L_k`` score matrix in memory.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()

    def forward(
        self, q_LHK: Tensor, k_LHK: Tensor, v_LHK: Tensor, attn_mask: Tensor | None
    ) -> Tensor:
        out_1HLK = F.scaled_dot_product_attention(
            q_LHK.transpose(0, 1).unsqueeze(0),
            k_LHK.transpose(0, 1).unsqueeze(0),
            v_LHK.transpose(0, 1).unsqueeze(0),
            attn_mask=attn_mask,
        )
        return out_1HLK.squeeze(0).transpose(0, 1)


class WanAttention(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        num_heads: int
        eps: float = 1e-6

    def __init__(self, config: Config):
        super().__init__()
        dim = config.dim
        self.num_heads = config.num_heads
        self.to_q = _linear(dim, dim)
        self.to_k = _linear(dim, dim)
        self.to_v = _linear(dim, dim)
        # Index 1 is the reference's Dropout(0.0); kept so keys stay `to_out.0.*`.
        self.to_out = ModuleList([_linear(dim, dim), Identity.Config().build()])
        norm_cfg = RMSNorm.Config(
            normalized_shape=dim,
            eps=config.eps,
            elementwise_affine=True,
            param_init={"weight": nn.init.ones_},
        )
        self.norm_q = norm_cfg.build()
        self.norm_k = norm_cfg.build()
        self.inner_attention = MaskedInnerAttention.Config().build()

    def forward(
        self,
        q_LD: Tensor,
        kv_LD: Tensor,
        rotary_emb: Tensor | None,
        attn_mask: Tensor | None,
    ) -> Tensor:
        query = self.norm_q(self.to_q(q_LD)).unflatten(-1, (self.num_heads, -1))
        key = self.norm_k(self.to_k(kv_LD)).unflatten(-1, (self.num_heads, -1))
        value = self.to_v(kv_LD).unflatten(-1, (self.num_heads, -1))
        if rotary_emb is not None:
            query = apply_rotary_emb(query, rotary_emb)
            key = apply_rotary_emb(key, rotary_emb)
        out = self.inner_attention(query, key, value, attn_mask)
        out = out.flatten(-2).to(query.dtype)
        return self.to_out[1](self.to_out[0](out))


class GELUProjection(Module):
    """Linear followed by tanh-GELU (diffusers ``GELU`` activation block)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim_in: int
        dim_out: int

    def __init__(self, config: Config):
        super().__init__()
        self.proj = _linear(config.dim_in, config.dim_out)

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        inner_dim: int

    def __init__(self, config: Config):
        super().__init__()
        # Index 1 is the reference's Dropout(0.0); kept so keys stay `net.2.*`.
        self.net = ModuleList(
            [
                GELUProjection.Config(
                    dim_in=config.dim, dim_out=config.inner_dim
                ).build(),
                Identity.Config().build(),
                _linear(config.inner_dim, config.dim),
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.net:
            x = layer(x)
        return x


class WanTransformerBlock(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        ffn_dim: int
        num_heads: int
        cross_attn_norm: bool = True
        eps: float = 1e-6

    def __init__(self, config: Config):
        super().__init__()
        dim = config.dim
        attn_cfg = WanAttention.Config(
            dim=dim, num_heads=config.num_heads, eps=config.eps
        )
        self.norm1 = FP32LayerNorm.Config(normalized_shape=dim, eps=config.eps).build()
        self.attn1 = attn_cfg.build()
        self.attn2 = attn_cfg.build()
        self.norm2 = (
            FP32LayerNorm.Config(
                normalized_shape=dim,
                eps=config.eps,
                elementwise_affine=True,
                param_init=_NORM_INIT,
            ).build()
            if config.cross_attn_norm
            else Identity.Config().build()
        )
        self.ffn = FeedForward.Config(dim=dim, inner_dim=config.ffn_dim).build()
        self.norm3 = FP32LayerNorm.Config(normalized_shape=dim, eps=config.eps).build()
        self.scale_shift_table = nn.Parameter(torch.empty(1, 6, dim))
        self._param_init = {"scale_shift_table": _scale_shift_init}

    def forward(
        self,
        hidden_LD: Tensor,
        text_TD: Tensor,
        timestep_proj_L6D: Tensor,
        rotary_emb: Tensor,
        self_attn_mask: Tensor | None,
        cross_attn_mask: Tensor | None,
    ) -> Tensor:
        modulation = self.scale_shift_table + timestep_proj_L6D.float()
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
            modulation.unbind(dim=1)
        )

        # 1. Self-attention
        norm_hidden = (
            self.norm1(hidden_LD.float()) * (1.0 + scale_msa) + shift_msa
        ).to(hidden_LD.dtype)
        attn_output = self.attn1(norm_hidden, norm_hidden, rotary_emb, self_attn_mask)
        hidden_LD = (hidden_LD.float() + attn_output * gate_msa).to(hidden_LD.dtype)

        # 2. Cross-attention to the text tokens
        norm_hidden = self.norm2(hidden_LD.float()).to(hidden_LD.dtype)
        hidden_LD = hidden_LD + self.attn2(norm_hidden, text_TD, None, cross_attn_mask)

        # 3. Feed-forward
        norm_hidden = (
            self.norm3(hidden_LD.float()) * (1.0 + c_scale_msa) + c_shift_msa
        ).to(hidden_LD.dtype)
        ff_output = self.ffn(norm_hidden)
        return (hidden_LD.float() + ff_output.float() * c_gate_msa).to(hidden_LD.dtype)


class LingBotVAModel(BaseModel):
    """Shared-backbone video-action flow-matching transformer."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        patch_size: tuple[int, int, int] = (1, 2, 2)
        num_attention_heads: int = 24
        attention_head_dim: int = 128
        in_channels: int = 48
        out_channels: int = 48
        action_dim: int = 30
        text_dim: int = 4096
        freq_dim: int = 256
        ffn_dim: int = 14336
        num_layers: int = 30
        cross_attn_norm: bool = True
        eps: float = 1e-6

        @property
        def dim(self) -> int:
            return self.num_attention_heads * self.attention_head_dim

        def update_from_config(self, *, config, **kwargs) -> None:
            pass

        def get_nparams_and_flops(
            self, model: nn.Module, seq_len: int
        ) -> tuple[int, int]:
            """Analytic training FLOPs per sequence token.

            Dense estimate: 6 FLOPs per matmul weight a token passes through
            (forward and backward), plus dense self- and cross-attention
            contractions. It ignores the sparsity of the block-causal mask,
            activation-checkpoint recompute, and the K/V projections of the
            text tokens, so it is an upper bound on masked-attention work and
            a lower bound on recompute.
            """
            nparams = sum(p.numel() for p in model.parameters())
            dim = self.dim
            per_block = 4 * dim * dim + 2 * dim * dim + 2 * dim * self.ffn_dim
            # Each token uses one of the two timestep embedders.
            per_token_embed = self.freq_dim * dim + dim * dim + dim * 6 * dim
            flops = 6 * (per_block * self.num_layers + per_token_embed)
            attention = quadratic_attention_flops_per_token(
                num_heads=self.num_attention_heads,
                qk_head_dim=self.attention_head_dim,
                v_head_dim=self.attention_head_dim,
                seq_len=seq_len,
            ) + quadratic_attention_flops_per_token(
                num_heads=self.num_attention_heads,
                qk_head_dim=self.attention_head_dim,
                v_head_dim=self.attention_head_dim,
                seq_len=TEXT_TOKENS_PER_SAMPLE,
            )
            return nparams, flops + attention * self.num_layers

    def __init__(self, config: Config):
        super().__init__()
        self.patch_size = tuple(config.patch_size)
        dim = config.dim
        self.rope = RotaryPosEmbed.Config(
            attention_head_dim=config.attention_head_dim
        ).build()
        self.patch_embedding_mlp = _linear(
            config.in_channels * math.prod(self.patch_size), dim
        )
        self.action_embedder = _linear(config.action_dim, dim)
        embed_cfg = TimeTextEmbedding.Config(
            dim=dim,
            time_freq_dim=config.freq_dim,
            time_proj_dim=dim * 6,
            text_embed_dim=config.text_dim,
        )
        self.condition_embedder = embed_cfg.build()
        self.condition_embedder_action = embed_cfg.build()
        block_cfg = WanTransformerBlock.Config(
            dim=dim,
            ffn_dim=config.ffn_dim,
            num_heads=config.num_attention_heads,
            cross_attn_norm=config.cross_attn_norm,
            eps=config.eps,
        )
        self.blocks = ModuleList([block_cfg.build() for _ in range(config.num_layers)])
        self.norm_out = FP32LayerNorm.Config(
            normalized_shape=dim, eps=config.eps
        ).build()
        self.proj_out = _linear(dim, config.out_channels * math.prod(self.patch_size))
        self.action_proj_out = _linear(dim, config.action_dim)
        self.scale_shift_table = nn.Parameter(torch.empty(1, 2, dim))
        self._param_init = {"scale_shift_table": _scale_shift_init}

    def patchify(self, latents_BCFHW: Tensor) -> Tensor:
        """``[B, C, F, H, W]`` to ``[B * tokens, C * prod(patch)]``."""
        p_f, p_h, p_w = self.patch_size
        B, C, Fr, H, W = latents_BCFHW.shape
        x = latents_BCFHW.reshape(B, C, Fr // p_f, p_f, H // p_h, p_h, W // p_w, p_w)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)
        return x.reshape(-1, C * p_f * p_h * p_w)

    def grid_ids(self, latent_shape, action_shape) -> Tensor:
        """Token positions of the packed sequence, ``[3, L]`` float64 on the host."""
        p_f, p_h, p_w = self.patch_size
        B, _, l_f, l_h, l_w = latent_shape
        _, _, a_f, a_h, a_w = action_shape
        latent_ids = get_mesh_id(l_f // p_f, l_h // p_h, l_w // p_w, action=False)
        action_ids = get_mesh_id(a_f, a_h, a_w, action=True)
        return torch.cat(
            [latent_ids.repeat(1, B)] * 2 + [action_ids.repeat(1, B)] * 2, dim=1
        )

    def forward(
        self,
        noisy_latents: Tensor,
        cond_latents: Tensor,
        noisy_actions: Tensor,
        cond_actions: Tensor,
        text_emb: Tensor,
        latent_timesteps: Tensor,
        latent_cond_timesteps: Tensor,
        action_timesteps: Tensor,
        action_cond_timesteps: Tensor,
        self_attn_mask: Tensor | None,
        cross_attn_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Predicts the flow-matching velocity for video and action tokens.

        Args:
            noisy_latents, cond_latents: ``[B, C, F, H, W]`` video latents.
            noisy_actions, cond_actions: ``[B, action_dim, F, N, 1]`` actions.
            text_emb: ``[B, T, text_dim]`` cached text-encoder output.
            *_timesteps: ``[B, F]`` per-frame timesteps of each token group.
            self_attn_mask: ``[L, L]`` bool, True where attention is allowed.
            cross_attn_mask: ``[L, B * T]`` bool, or None when ``B == 1``.

        Returns:
            ``[B, video tokens, out_channels * prod(patch)]`` and
            ``[B, action tokens, action_dim]``.
        """
        B = noisy_latents.shape[0]
        dtype = self.patch_embedding_mlp.weight.dtype
        device = noisy_latents.device
        p_f, p_h, p_w = self.patch_size
        latent_tokens_per_frame = (noisy_latents.shape[-2] // p_h) * (
            noisy_latents.shape[-1] // p_w
        )
        action_tokens_per_frame = noisy_actions.shape[-2] * noisy_actions.shape[-1]

        def embed_actions(actions: Tensor) -> Tensor:
            tokens = actions.permute(0, 2, 3, 4, 1).reshape(-1, actions.shape[1])
            return self.action_embedder(tokens.to(dtype))

        noisy_latent_LD = self.patch_embedding_mlp(self.patchify(noisy_latents.to(dtype)))
        cond_latent_LD = self.patch_embedding_mlp(self.patchify(cond_latents.to(dtype)))
        noisy_action_LD = embed_actions(noisy_actions)
        cond_action_LD = embed_actions(cond_actions)
        num_latent, num_action = noisy_latent_LD.shape[0], noisy_action_LD.shape[0]
        hidden_LD = torch.cat(
            [noisy_latent_LD, cond_latent_LD, noisy_action_LD, cond_action_LD], dim=0
        )
        text_TD = self.condition_embedder.text_embedder(text_emb.to(dtype)).flatten(0, 1)

        rotary_emb = self.rope(
            self.grid_ids(noisy_latents.shape, noisy_actions.shape), device
        )

        latent_t = torch.cat(
            [latent_timesteps.flatten(), latent_cond_timesteps.flatten()]
        ).repeat_interleave(latent_tokens_per_frame)
        action_t = torch.cat(
            [action_timesteps.flatten(), action_cond_timesteps.flatten()]
        ).repeat_interleave(action_tokens_per_frame)
        latent_temb, latent_proj = self.condition_embedder(latent_t)
        action_temb, action_proj = self.condition_embedder_action(action_t)
        temb_LD = torch.cat([latent_temb, action_temb], dim=0)
        timestep_proj_L6D = torch.cat([latent_proj, action_proj], dim=0).unflatten(
            1, (6, -1)
        )

        for block in self.blocks:
            hidden_LD = block(
                hidden_LD,
                text_TD,
                timestep_proj_L6D,
                rotary_emb,
                self_attn_mask,
                cross_attn_mask,
            )

        shift, scale = (self.scale_shift_table + temb_LD[:, None, :]).unbind(dim=1)
        hidden_LD = (self.norm_out(hidden_LD.float()) * (1.0 + scale) + shift).to(
            hidden_LD.dtype
        )
        latent_out = self.proj_out(hidden_LD[:num_latent])
        action_out = self.action_proj_out(
            hidden_LD[2 * num_latent : 2 * num_latent + num_action]
        )
        return latent_out.unflatten(0, (B, -1)), action_out.unflatten(0, (B, -1))
