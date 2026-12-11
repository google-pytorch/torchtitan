# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Alternative FLOP-counting conventions for TPU MFU reporting."""

import functools
import logging
from typing import Literal

import torch.nn as nn

from torchtitan.config import derive
from torchtitan.experiments.tpu.components.layer_loop import model_subclass
from torchtitan.models.common.attention import GQAttention
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.moe import MoE

logger = logging.getLogger(__name__)

MfuFlopsMode = Literal["default", "maxtext"]


@functools.cache
def _extended_attention_config_types() -> tuple[type, type, type]:
    """Lazily import Qwen3.5/3.8 and DeepSeek-V3 attention config classes.

    Imports ``attn_gym_stub`` before ``torchtitan.models.qwen3_5`` so this
    works on CPU and TPU without CUDA-only ``attn_gym`` installed.
    """
    # pylint: disable=g-import-not-at-top,unused-import
    from torchtitan.experiments.tpu.qwen3_5 import attn_gym_stub
    from torchtitan.models.deepseek_v3.model import Attention as DeepSeekAttention
    from torchtitan.models.qwen3_5.gdn import GatedDeltaNet
    from torchtitan.models.qwen3_5.model import Qwen35Attention
    # pylint: enable=g-import-not-at-top,unused-import

    return Qwen35Attention.Config, GatedDeltaNet.Config, DeepSeekAttention.Config


def _layer_attention_flops(
    layer,
    *,
    dim: int,
    seq_len: int,
) -> tuple[int, int]:
    """Return forward ``(weight_flops, attention_flops)`` per token for one layer."""
    attention = getattr(layer, "attention", None)
    delta_net = getattr(layer, "delta_net", None)

    if attention is not None and delta_net is not None:
        raise ValueError(
            "MaxText decoder FLOPs do not support layers with both attention "
            "and delta_net"
        )
    if attention is None and delta_net is None:
        raise ValueError(
            "MaxText decoder FLOPs require each layer to have attention or "
            "delta_net"
        )

    if isinstance(attention, GQAttention.Config):
        n_heads = attention.n_heads
        n_kv_heads = attention.n_kv_heads or n_heads
        head_dim = attention.head_dim or dim // n_heads
        # Q/K/V and output projections.
        weight_flops = 2 * dim * (
            (n_heads + 2 * n_kv_heads) * head_dim + n_heads * head_dim
        )
        # MaxText halves the usual non-causal attention FLOPs for causal masks.
        attn_flops = 2 * seq_len * n_heads * head_dim
        return weight_flops, attn_flops

    qwen35_attn_cls, gdn_cls, dsv3_attn_cls = _extended_attention_config_types()

    if isinstance(attention, qwen35_attn_cls):
        n_heads = attention.n_heads
        n_kv_heads = attention.n_kv_heads
        head_dim = attention.head_dim
        # Matches MaxText's DecoderBlockType.QWEN3_5 formula: uses standard GQA
        # QKV width (n_heads + 2 * n_kv_heads, omitting the extra output-gate
        # half of wq) and causal-halved attention.
        weight_flops = 2 * dim * (
            (n_heads + 2 * n_kv_heads) * head_dim + n_heads * head_dim
        )
        attn_flops = 2 * seq_len * n_heads * head_dim
        return weight_flops, attn_flops

    if isinstance(delta_net, gdn_cls):
        key_dim = delta_net.in_proj_q.out_features
        value_dim = delta_net.in_proj_v.out_features
        if delta_net.in_proj_k.out_features != key_dim:
            raise ValueError(
                "GatedDeltaNet in_proj_k out_features "
                f"({delta_net.in_proj_k.out_features}) != in_proj_q ({key_dim})"
            )
        if delta_net.in_proj_z.out_features != value_dim:
            raise ValueError(
                "GatedDeltaNet in_proj_z out_features "
                f"({delta_net.in_proj_z.out_features}) != in_proj_v ({value_dim})"
            )
        if (
            delta_net.out_proj.in_features != value_dim
            or delta_net.out_proj.out_features != dim
        ):
            raise ValueError(
                "GatedDeltaNet out_proj shape "
                f"({delta_net.out_proj.in_features} -> "
                f"{delta_net.out_proj.out_features}) does not match "
                f"value_dim={value_dim}, dim={dim}"
            )
        if (
            key_dim % delta_net.key_head_dim != 0
            or value_dim % delta_net.value_head_dim != 0
        ):
            raise ValueError(
                "GatedDeltaNet projection dims must be divisible by head dims: "
                f"key_dim={key_dim}, key_head_dim={delta_net.key_head_dim}, "
                f"value_dim={value_dim}, value_head_dim={delta_net.value_head_dim}"
            )
        n_value_heads = value_dim // delta_net.value_head_dim
        if (
            delta_net.in_proj_a.out_features != n_value_heads
            or delta_net.in_proj_b.out_features != n_value_heads
        ):
            raise ValueError(
                "GatedDeltaNet in_proj_a/b out_features "
                f"({delta_net.in_proj_a.out_features}, "
                f"{delta_net.in_proj_b.out_features}) != "
                f"n_value_heads ({n_value_heads})"
            )
        # Matches MaxText's calculate_gated_delta_net_flops_per_device:
        # in_proj_qkvz (2*K + 2*V) + in_proj_ba (2*H_v) + out_proj (V)
        # + depthwise conv1d over (2*K + V) channels.
        proj_flops = (
            2 * dim * (2 * key_dim + 2 * value_dim + 2 * n_value_heads)
            + 2 * dim * value_dim
        )
        conv_flops = 2 * delta_net.conv_kernel_size * (2 * key_dim + value_dim)
        # Recurrent state-update view: 4 O(D^2) ops * 2 FMA = 8 * H_v * D_k * D_v.
        core_flops = (
            8 * n_value_heads * delta_net.key_head_dim * delta_net.value_head_dim
        )
        return proj_flops + conv_flops, core_flops

    if isinstance(attention, dsv3_attn_cls):
        # Matches MaxText's calculate_mla_tflops_per_device.
        n_heads = attention.n_heads
        qk_head_dim = attention.qk_nope_head_dim + attention.qk_rope_head_dim
        v_head_dim = attention.v_head_dim
        if attention.q_lora_rank == 0:
            q_flops = 2 * dim * n_heads * qk_head_dim
        else:
            q_flops = 2 * (
                dim * attention.q_lora_rank
                + attention.q_lora_rank * n_heads * qk_head_dim
            )
        kv_flops = 2 * (
            dim * (attention.kv_lora_rank + attention.qk_rope_head_dim)
            + attention.kv_lora_rank
            * n_heads
            * (attention.qk_nope_head_dim + v_head_dim)
        )
        out_flops = 2 * dim * n_heads * v_head_dim
        # Causal-halved MLA attention: 2 * seq_len * H * (D_qk + D_v) / 2.
        attn_flops = seq_len * n_heads * (qk_head_dim + v_head_dim)
        return q_flops + kv_flops + out_flops, attn_flops

    raise ValueError(
        "MaxText decoder FLOPs do not support attention="
        f"{type(attention).__qualname__}, delta_net={type(delta_net).__qualname__}"
    )


def _layer_ffn_flops(layer, *, dim: int) -> int:
    """Return forward FFN/MoE weight FLOPs per token for one layer."""
    moe = getattr(layer, "moe", None)
    feed_forward = getattr(layer, "feed_forward", None)

    if moe is not None and feed_forward is not None:
        raise ValueError(
            "MaxText decoder FLOPs do not support layers with both "
            "feed_forward and moe"
        )

    if moe is None:
        if not isinstance(feed_forward, FeedForward.Config):
            raise ValueError("MaxText decoder FLOPs require a SwiGLU FFN")
        # SwiGLU has two input projections (fused in w13) and one output
        # projection.
        return 3 * dim * feed_forward.w13.out_features

    if not isinstance(moe, MoE.Config):
        raise ValueError(
            f"MaxText decoder FLOPs do not support MoE type {type(moe).__qualname__}"
        )

    # Router gate and top-k activated routed experts.
    # Upstream d771abb0 moved the grouped experts behind `RoutedExperts`.
    ffn_flops = (
        2 * dim * moe.num_experts
        + 6 * dim * moe.routed_experts.inner_experts.hidden_dim * moe.router.top_k
    )

    if moe.shared_experts is not None:
        if not isinstance(moe.shared_experts, FeedForward.Config):
            raise ValueError(
                "MaxText decoder FLOPs require SwiGLU shared experts, got "
                f"{type(moe.shared_experts).__qualname__}"
            )
        # Matches MaxText's calculate_routed_and_shared_ffn_tflops_per_device:
        # counts the shared expert SwiGLU matmuls (w13 has width
        # 2 * shared_hidden_dim) and omits SigmoidGatedFeedForward's [dim, 1]
        # scalar gate.
        ffn_flops += 3 * dim * moe.shared_experts.w13.out_features

    return ffn_flops


def get_maxtext_decoder_nparams_and_flops(
    model_config: Decoder.Config,
    model: nn.Module,
    seq_len: int,
) -> tuple[int, int]:
    """Return parameter count and MaxText-style FLOPs for supported decoders.

    This is an independent port of MaxText's ``calculate_tflops_training_per_device``
    (AI-Hypercomputer/maxtext commit 0416a435f611d611b91b087204db49845ba467d4).
    Supports standard GQA decoders (Qwen3), Qwen3.5/Qwen3.8 hybrid decoders
    (GatedDeltaNet + gated full attention + routed & shared experts), and
    DeepSeek-V3 decoders (MLA + dense prefix + routed & shared experts + MTP).
    Counts dense matmuls, GDN depthwise conv1d + recurrent core, routed & shared
    MoE matmuls, and causally masked attention, then uses the conventional 3x
    multiplier for forward plus backward. Rejects unsupported layer, attention,
    or MoE blocks rather than silently applying a formula that may not match
    MaxText.
    """
    if not isinstance(model_config, Decoder.Config):
        raise ValueError(
            "MaxText decoder FLOPs require a Decoder.Config, got "
            f"{type(model_config).__qualname__}"
        )
    if seq_len <= 0:
        raise ValueError("Sequence length must be positive")
    if not model_config.layers:
        raise ValueError("Model must have at least one decoder layer")

    nparams = sum(parameter.numel() for parameter in model.parameters())

    dim = model_config.dim
    # MaxText counts the LM-head projection but not the embedding lookup.
    forward_weight_flops = 2 * dim * model_config.vocab_size
    forward_attention_flops = 0

    # Include MTP layers (DeepSeek-V3): MaxText adds each MTP layer's FFN/MoE,
    # attention projections, and causal attention, omitting eh_proj and the
    # shared lm_head matmul.
    mtp_layers = getattr(model_config, "mtp_layers", ()) or ()
    for layer in (*model_config.layers, *mtp_layers):
        attn_weight_flops, attn_op_flops = _layer_attention_flops(
            layer, dim=dim, seq_len=seq_len
        )
        forward_weight_flops += attn_weight_flops + _layer_ffn_flops(layer, dim=dim)
        forward_attention_flops += attn_op_flops

    # MaxText's training convention is one forward plus two backward FLOPs.
    return nparams, 3 * (forward_weight_flops + forward_attention_flops)


@functools.cache
def _maxtext_model_class(config_cls: type) -> type:
    """Build a model+Config subclass whose get_nparams_and_flops uses MaxText."""
    model_cls = config_cls._owner

    def get_nparams_and_flops(
        self, model: nn.Module, seq_len: int
    ) -> tuple[int, int]:
        nparams, flops = get_maxtext_decoder_nparams_and_flops(
            self, model, seq_len
        )
        logger.info(
            "Using MaxText-style FLOPs convention: %.3f GFLOPs/token (seq_len=%d)",
            flops / 1e9,
            seq_len,
        )
        return nparams, flops

    return model_subclass(
        model_cls,
        config_cls,
        f"MaxText{model_cls.__name__}",
        config_body={
            "_uses_maxtext_flops": True,
            "get_nparams_and_flops": get_nparams_and_flops,
        },
    )


def with_maxtext_flops(model_config: Decoder.Config) -> Decoder.Config:
    """Return ``model_config`` wrapped so it reports MaxText-style FLOPs.

    Uses ``model_subclass`` so ``Config._owner`` points to the wrapped model
    class, keeping MaxText FLOP accounting intact through
    ``with_tpu_stacked_layers`` (both periodic and segmented scan).
    """
    if not isinstance(model_config, Decoder.Config):
        raise ValueError(
            "MaxText FLOPs require a Decoder.Config, got "
            f"{type(model_config).__qualname__}"
        )
    if getattr(type(model_config), "_uses_maxtext_flops", False):
        return model_config
    return derive(model_config, _maxtext_model_class(type(model_config)).Config)


def maybe_apply_mfu_flops_mode(
    model_config: Decoder.Config,
    mfu_flops_mode: MfuFlopsMode,
) -> Decoder.Config:
    """Apply the configured ``tpu_config.mfu_flops_mode`` to ``model_config``."""
    if mfu_flops_mode == "default":
        return model_config
    if mfu_flops_mode == "maxtext":
        return with_maxtext_flops(model_config)
    raise ValueError(
        f"Unknown mfu_flops_mode {mfu_flops_mode!r}; expected 'default' or 'maxtext'"
    )
