from collections.abc import Callable
import copy
import dataclasses
from functools import partial

import torch.nn as nn

from torchtitan.components.optimizer import register_moe_load_balancing_hook
from torchtitan.distributed.pipeline_parallel import pipeline_llm
from torchtitan.experiments.tpu.examples.gemma4.infra.parallelize import (
    parallelize_gemma4,
)
from torchtitan.experiments.tpu.components.grouped_experts import TpuGroupedExperts
from torchtitan.models.common.attention import FusedQKVLinear
from torchtitan.models.common.config_utils import (
    _fused_qkv_param_init,
    get_attention_config,
    make_token_dispatcher_config,
)
from torchtitan.models.common.linear import Linear, RouterGateLinear
from torchtitan.models.common.moe import MoELoadBalanceAuxLoss, RoutedExperts
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.param_init import skip_param_init
from torchtitan.models.muse_glimmer.model import SoftCappedLinear
from torchtitan.config import derive
from torchtitan.models.utils import validate_converter_order
from torchtitan.protocols.model import ModelConfigConverter
from torchtitan.protocols.model_spec import ModelSpec

from .model import (
    FusedQKVLinearKeqV,
    fused_qk_param_init,
    Gemma4Attention,
    Gemma4Embedding,
    Gemma4FeedForward,
    Gemma4MoE,
    Gemma4Model,
    Gemma4MultimodalModel,
    Gemma4RoPE,
    Gemma4Router,
    Gemma4TransformerBlock,
)
from .sharding import set_gemma4_sharding_config
from .vision import (
    Gemma4MultimodalEmbedder,
    Gemma4VisionAttention,
    Gemma4VisionBlock,
    Gemma4VisionEncoder,
    Gemma4VisionPatchEmbedder,
)
from .state_dict_adapter import Gemma4StateDictAdapter

__all__ = [
    "FusedQKVLinearKeqV",
    "Gemma4Attention",
    "Gemma4Embedding",
    "Gemma4FeedForward",
    "Gemma4MoE",
    "Gemma4Model",
    "Gemma4RoPE",
    "Gemma4Router",
    "Gemma4StateDictAdapter",
    "Gemma4TransformerBlock",
    "Gemma4MultimodalEmbedder",
    "Gemma4MultimodalModel",
    "Gemma4VisionEncoder",
    "gemma4_vision_configs",
    "gemma4_large_vision_configs",
    "parallelize_gemma4",
    "gemma4_configs",
    "model_registry",
]

_NORM_INIT: dict[str, Callable] = {"weight": nn.init.ones_}
_EMBEDDING_INIT: dict[str, Callable] = {
    "weight": partial(nn.init.normal_, mean=0.0, std=0.02)
}
_EMBEDDING_SKIP_INIT: dict[str, Callable] = {"weight": skip_param_init}
_OUTPUT_INIT: dict[str, Callable] = {
    "weight": partial(nn.init.normal_, mean=0.0, std=0.02)
}
_LOGIT_SOFT_CAP = 30.0


def _gemma4_lm_head(dim: int, vocab_size: int) -> SoftCappedLinear.Config:
    return SoftCappedLinear.Config(
        in_features=dim,
        out_features=vocab_size,
        param_init=_OUTPUT_INIT,
        output_soft_cap_temp=_LOGIT_SOFT_CAP,
    )


def _gemma4_norm(dim: int, eps: float = 1e-6) -> RMSNorm.Config:
    return RMSNorm.Config(
        normalized_shape=dim, eps=eps, param_init=_NORM_INIT
    )


def _make_param_init(depth: int) -> dict[str, dict[str, Callable]]:
    """Create standard parameter initializers scaled by depth."""
    init_std = 0.02 / (2 * (depth + 1)) ** 0.5
    return {
        "linear_in": {"weight": partial(nn.init.trunc_normal_, std=0.02)},
        "linear_out": {"weight": partial(nn.init.trunc_normal_, std=init_std)},
        "experts": {
            "w1_EFD": partial(nn.init.trunc_normal_, std=0.02),
            "w2_EDF": partial(nn.init.trunc_normal_, std=init_std),
            "w3_EFD": partial(nn.init.trunc_normal_, std=init_std),
        },
        "router": {
            "scale": nn.init.ones_,
            "per_expert_scale": nn.init.ones_,
        },
    }


def _make_moe_config(
    *,
    dim: int,
    hidden_dim: int,
    num_experts: int,
    top_k: int,
    norm_eps: float,
    param_init: dict[str, dict[str, Callable]],
    comm_backend: str = "standard",
    non_blocking_capacity_factor: float | None = None,
    load_balance_coeff: float | None = None,
    aux_loss_coeff: float = 0.0,
) -> Gemma4MoE.Config:
    return Gemma4MoE.Config(
        num_experts=num_experts,
        load_balance_coeff=load_balance_coeff,
        pre_feedforward_layernorm_2=_gemma4_norm(dim, eps=norm_eps),
        router=Gemma4Router.Config(
            dim=dim,
            num_experts=num_experts,
            top_k=top_k,
            score_func="softmax",
            route_norm=True,
            aux_loss=MoELoadBalanceAuxLoss.Config(
                type="sequence_wise",
                coeff=aux_loss_coeff,
                top_k=top_k,
            )
            if aux_loss_coeff > 0
            else None,
            norm=RMSNorm.Config(
                normalized_shape=dim,
                eps=norm_eps,
                elementwise_affine=False,
            ),
            gate=RouterGateLinear.Config(
                in_features=dim,
                out_features=num_experts,
                param_init=param_init["linear_out"],
            ),
            param_init=param_init["router"],
        ),
        routed_experts=RoutedExperts.Config(
            inner_experts=TpuGroupedExperts.Config(
                activation="gelu_tanh",
                dim=dim,
                hidden_dim=hidden_dim,
                num_experts=num_experts,
                param_init=param_init["experts"],
            ),
            token_dispatcher=make_token_dispatcher_config(
                num_experts=num_experts,
                top_k=top_k,
                comm_backend=comm_backend,
                non_blocking_capacity_factor=non_blocking_capacity_factor,
                hidden_dim=dim,
            ),
        ),
    )


def _build_gemma4_layers(
    n_layers: int,
    dim: int,
    hidden_dim: int,
    n_heads: int,
    n_kv_heads: int,
    n_global_kv_heads: int,
    head_dim: int,
    global_head_dim: int,
    norm_eps: float,
    local_rope_theta: float = 10_000.0,
    global_rope_theta: float = 1_000_000.0,
    global_partial_rotary_factor: float = 0.25,
    max_seq_len: int = 131072,
    sliding_window_size: int = 1024,
    global_attn_every_n_layers: int = 6,
    use_k_eq_v_on_global: bool = True,
    moe_enabled: bool = False,
    num_experts: int = 128,
    top_k: int = 8,
    moe_inter_dim: int = 704,
    load_balance_coeff: float | None = None,
    aux_loss_coeff: float = 0.0,
    attn_backend: str = "sdpa",
    comm_backend: str = "standard",
    non_blocking_capacity_factor: float | None = None,
) -> list[Gemma4TransformerBlock.Config]:
    layers = []
    for layer_id in range(n_layers):
        p = _make_param_init(layer_id)
        is_global = (layer_id + 1) % global_attn_every_n_layers == 0
        is_sliding = not is_global

        layer_head_dim = global_head_dim if is_global else head_dim
        layer_n_kv_heads = n_global_kv_heads if is_global else n_kv_heads
        layer_use_k_eq_v = use_k_eq_v_on_global if is_global else False
        layer_rope_theta = global_rope_theta if is_global else local_rope_theta
        layer_partial_rotary = (
            global_partial_rotary_factor if is_global else 1.0
        )

        # Fused QKV: one wqkv Linear per layer, split along R in forward.
        # Global K=V layers project only Q and K (R = heads_per_kv + 1); all
        # other layers project Q, K and V (R = heads_per_kv + 2). The fused
        # weight is initialized slice-wise, so it matches separate wq/wk/wv.
        if layer_use_k_eq_v:
            qkv_linear_cls = FusedQKVLinearKeqV
            qkv_out_features = (n_heads + layer_n_kv_heads) * layer_head_dim
            qkv_param_init = fused_qk_param_init
        else:
            qkv_linear_cls = FusedQKVLinear
            qkv_out_features = (n_heads + 2 * layer_n_kv_heads) * layer_head_dim
            qkv_param_init = _fused_qkv_param_init
        qkv_linear_cfg = qkv_linear_cls.Config(
            n_heads=n_heads,
            n_kv_heads=layer_n_kv_heads,
            head_dim=layer_head_dim,
            wqkv=Linear.Config(
                in_features=dim,
                out_features=qkv_out_features,
                param_init=qkv_param_init(
                    p["linear_in"],
                    n_heads=n_heads,
                    n_kv_heads=layer_n_kv_heads,
                    head_dim=layer_head_dim,
                ),
            ),
        )

        norm_cfg = _gemma4_norm(dim, eps=norm_eps)
        layers.append(
            Gemma4TransformerBlock.Config(
                attention_norm=norm_cfg,
                post_attention_layernorm=norm_cfg,
                ffn_norm=norm_cfg,
                post_feedforward_layernorm=norm_cfg,
                attention=Gemma4Attention.Config(
                    dim=dim,
                    n_heads=n_heads,
                    n_kv_heads=layer_n_kv_heads,
                    head_dim=layer_head_dim,
                    is_sliding=is_sliding,
                    sliding_window_size=(
                        sliding_window_size if is_sliding else None
                    ),
                    qk_norm=_gemma4_norm(layer_head_dim, eps=norm_eps),
                    v_norm=RMSNorm.Config(
                        normalized_shape=layer_head_dim,
                        eps=norm_eps,
                        elementwise_affine=False,
                    ),
                    wo=Linear.Config(
                        in_features=n_heads * layer_head_dim,
                        out_features=dim,
                        param_init=p["linear_out"],
                    ),
                    qkv_linear=qkv_linear_cfg,
                    inner_attention=get_attention_config(attn_backend),
                    rope=Gemma4RoPE.Config(
                        dim=layer_head_dim,
                        max_context_length=max_seq_len,
                        theta=layer_rope_theta,
                        partial_rotary_factor=layer_partial_rotary,
                    ),
                ),
                feed_forward=Gemma4FeedForward.Config(
                    w1=Linear.Config(
                        in_features=dim,
                        out_features=hidden_dim,
                        param_init=p["linear_in"],
                    ),
                    w2=Linear.Config(
                        in_features=hidden_dim,
                        out_features=dim,
                        param_init=p["linear_out"],
                    ),
                    w3=Linear.Config(
                        in_features=dim,
                        out_features=hidden_dim,
                        param_init=p["linear_out"],
                    ),
                ),
                moe=_make_moe_config(
                    dim=dim,
                    hidden_dim=moe_inter_dim,
                    num_experts=num_experts,
                    top_k=top_k,
                    norm_eps=norm_eps,
                    param_init=p,
                    comm_backend=comm_backend,
                    non_blocking_capacity_factor=non_blocking_capacity_factor,
                    load_balance_coeff=load_balance_coeff,
                    aux_loss_coeff=aux_loss_coeff,
                )
                if moe_enabled
                else None,
                post_feedforward_layernorm_1=norm_cfg if moe_enabled else None,
                post_feedforward_layernorm_2=norm_cfg if moe_enabled else None,
            )
        )
    return layers


def _testmodel(attn_backend: str = "sdpa") -> Gemma4Model.Config:
    dim = 128
    head_dim = 16
    global_head_dim = 32
    n_layers = 2
    vocab_size = 2048
    sliding_window_size = 64
    config = Gemma4Model.Config(
        vocab_size=vocab_size,
        dim=dim,
        sliding_window_size=sliding_window_size,
        norm=_gemma4_norm(dim),
        tok_embeddings=Gemma4Embedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
        ),
        lm_head=_gemma4_lm_head(dim, vocab_size),
        # pytype: disable=wrong-keyword-args
        layers=_build_gemma4_layers(
            n_layers=n_layers,
            dim=dim,
            hidden_dim=256,
            n_heads=8,
            n_kv_heads=8,
            n_global_kv_heads=8,
            head_dim=head_dim,
            global_head_dim=global_head_dim,
            norm_eps=1e-6,
            max_seq_len=128,
            sliding_window_size=sliding_window_size,
            global_attn_every_n_layers=2,
            attn_backend=attn_backend,
        ),
        # pytype: enable=wrong-keyword-args
    )
    set_gemma4_sharding_config(config, enable_sp=True, enable_ep=False)
    return config


_VISION_LINEAR_INIT: dict[str, Callable] = {
    "weight": partial(nn.init.trunc_normal_, std=0.02)
}
_VISION_PATCH_EMBEDDER_INIT: dict[str, Callable] = {
    "position_embedding_table": partial(nn.init.normal_, mean=0.0, std=0.02)
}


def gemma4_vision_configs(
    *,
    text_dim: int,
    dim: int,
    n_layers: int,
    n_heads: int,
    hidden_dim: int,
    patch_size: int = 16,
    pooling_kernel_size: int = 3,
    position_embedding_size: int = 10 * 1024,
    norm_eps: float = 1e-6,
    standardize: bool = True,
) -> tuple[Gemma4VisionEncoder.Config, Gemma4MultimodalEmbedder.Config]:
    """Configs of a Gemma 4 vision tower and its projector into ``text_dim``."""
    if dim % n_heads != 0:
        raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
    head_dim = dim // n_heads

    def linear(in_features: int, out_features: int) -> Linear.Config:
        return Linear.Config(
            in_features=in_features,
            out_features=out_features,
            param_init=_VISION_LINEAR_INIT,
        )

    norm_cfg = _gemma4_norm(dim, eps=norm_eps)
    layers = [
        Gemma4VisionBlock.Config(
            attention=Gemma4VisionAttention.Config(
                n_heads=n_heads,
                head_dim=head_dim,
                wq=linear(dim, dim),
                wk=linear(dim, dim),
                wv=linear(dim, dim),
                wo=linear(dim, dim),
                q_norm=_gemma4_norm(head_dim, eps=norm_eps),
                k_norm=_gemma4_norm(head_dim, eps=norm_eps),
                v_norm=RMSNorm.Config(
                    normalized_shape=head_dim,
                    eps=norm_eps,
                    elementwise_affine=False,
                ),
            ),
            feed_forward=Gemma4FeedForward.Config(
                w1=linear(dim, hidden_dim),
                w2=linear(hidden_dim, dim),
                w3=linear(dim, hidden_dim),
            ),
            attention_norm=norm_cfg,
            post_attention_layernorm=norm_cfg,
            ffn_norm=norm_cfg,
            post_feedforward_layernorm=norm_cfg,
        )
        for _ in range(n_layers)
    ]
    vision_encoder = Gemma4VisionEncoder.Config(
        dim=dim,
        patch_size=patch_size,
        pooling_kernel_size=pooling_kernel_size,
        standardize=standardize,
        patch_embedder=Gemma4VisionPatchEmbedder.Config(
            input_proj=linear(3 * patch_size**2, dim),
            position_embedding_size=position_embedding_size,
            param_init=_VISION_PATCH_EMBEDDER_INIT,
        ),
        layers=layers,
    )
    embed_vision = Gemma4MultimodalEmbedder.Config(
        norm=RMSNorm.Config(
            normalized_shape=dim, eps=norm_eps, elementwise_affine=False
        ),
        projection=linear(dim, text_dim),
    )
    return vision_encoder, embed_vision


def gemma4_large_vision_configs(
    text_dim: int,
) -> tuple[Gemma4VisionEncoder.Config, Gemma4MultimodalEmbedder.Config]:
    """The vision tower shared by the 31B and 26B-A4B checkpoints."""
    return gemma4_vision_configs(
        text_dim=text_dim,
        dim=1152,
        n_layers=27,
        n_heads=16,
        hidden_dim=4304,
    )


@dataclasses.dataclass(frozen=True)
class _MultimodalFlavor:
    """A text flavor plus a vision tower."""

    base: str
    # Placeholder token id; the default is HF ``Gemma4Config.image_token_id``.
    image_token_id: int = 258_880
    # ``gemma4_vision_configs`` arguments; None for the released tower.
    vision: dict | None = None


_MM_FLAVORS: dict[str, _MultimodalFlavor] = {
    # Tiny tower with 4 x 4 pixel patches, for unit tests.
    "testmodel_mm": _MultimodalFlavor(
        base="testmodel",
        image_token_id=2047,
        vision=dict(
            dim=32,
            n_layers=2,
            n_heads=4,
            hidden_dim=48,
            patch_size=4,
            position_embedding_size=64,
        ),
    ),
    # Small tower with the released image geometry (16 x 16 patches, 3 x 3
    # pooling); the image token is ``<|image|>`` of ``tests/assets/tokenizer``.
    "debugmodel_mm": _MultimodalFlavor(
        base="debugmodel",
        image_token_id=1998,
        vision=dict(dim=64, n_layers=2, n_heads=4, hidden_dim=128),
    ),
    "31B-mm": _MultimodalFlavor(base="31B"),
    "26B-A4B-mm": _MultimodalFlavor(base="26B-A4B"),
}


def _add_vision_tower(
    config: Gemma4Model.Config, flavor: _MultimodalFlavor
) -> Gemma4MultimodalModel.Config:
    if flavor.vision is None:
        vision_encoder, embed_vision = gemma4_large_vision_configs(config.dim)
    else:
        vision_encoder, embed_vision = gemma4_vision_configs(
            text_dim=config.dim, **flavor.vision
        )
    return derive(
        config,
        Gemma4MultimodalModel.Config,
        vision_encoder=vision_encoder,
        embed_vision=embed_vision,
        image_token_id=flavor.image_token_id,
    )


def _testmodel_moe(
    attn_backend: str = "sdpa",
    moe_comm_backend: str = "standard",
) -> Gemma4Model.Config:
    dim = 128
    head_dim = 16
    global_head_dim = 32
    n_layers = 2
    vocab_size = 2048
    sliding_window_size = 64
    config = Gemma4Model.Config(
        vocab_size=vocab_size,
        dim=dim,
        sliding_window_size=sliding_window_size,
        norm=_gemma4_norm(dim),
        tok_embeddings=Gemma4Embedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
        ),
        lm_head=_gemma4_lm_head(dim, vocab_size),
        # pytype: disable=wrong-keyword-args
        layers=_build_gemma4_layers(
            n_layers=n_layers,
            dim=dim,
            hidden_dim=256,
            n_heads=8,
            n_kv_heads=8,
            n_global_kv_heads=8,
            head_dim=head_dim,
            global_head_dim=global_head_dim,
            norm_eps=1e-6,
            max_seq_len=128,
            sliding_window_size=sliding_window_size,
            global_attn_every_n_layers=2,
            moe_enabled=True,
            num_experts=8,
            top_k=2,
            moe_inter_dim=128,
            attn_backend=attn_backend,
            comm_backend=moe_comm_backend,
        ),
        # pytype: enable=wrong-keyword-args
    )
    set_gemma4_sharding_config(config, enable_sp=True, enable_ep=False)
    return config


_gemma4_factories = {
    "debugmodel": partial(
        Gemma4Model.Config,
        vocab_size=2048,
        dim=256,
        sliding_window_size=128,
        tok_embeddings=Gemma4Embedding.Config(
            num_embeddings=2048,
            embedding_dim=256,
        ),
        norm=_gemma4_norm(256, eps=1e-6),
        lm_head=_gemma4_lm_head(256, 2048),
        layers=partial(
            _build_gemma4_layers,
            n_layers=6,
            dim=256,
            hidden_dim=512,
            n_heads=8,
            n_kv_heads=8,
            n_global_kv_heads=8,
            head_dim=64,
            global_head_dim=128,
            norm_eps=1e-6,
            max_seq_len=4096,
            sliding_window_size=128,
            global_attn_every_n_layers=6,
        ),
    ),
    "debugmodel_moe": partial(
        Gemma4Model.Config,
        vocab_size=2048,
        dim=256,
        sliding_window_size=128,
        tok_embeddings=Gemma4Embedding.Config(
            num_embeddings=2048,
            embedding_dim=256,
        ),
        norm=_gemma4_norm(256, eps=1e-6),
        lm_head=_gemma4_lm_head(256, 2048),
        layers=partial(
            _build_gemma4_layers,
            n_layers=6,
            dim=256,
            hidden_dim=512,
            n_heads=8,
            n_kv_heads=8,
            n_global_kv_heads=8,
            head_dim=64,
            global_head_dim=128,
            norm_eps=1e-6,
            max_seq_len=4096,
            sliding_window_size=128,
            global_attn_every_n_layers=6,
            moe_enabled=True,
            num_experts=8,
            top_k=2,
            moe_inter_dim=128,
        ),
    ),
    "31B": partial(
        Gemma4Model.Config,
        vocab_size=262144,
        dim=5376,
        sliding_window_size=1024,
        tok_embeddings=Gemma4Embedding.Config(
            num_embeddings=262144,
            embedding_dim=5376,
        ),
        norm=_gemma4_norm(5376, eps=1e-6),
        lm_head=_gemma4_lm_head(5376, 262144),
        layers=partial(
            _build_gemma4_layers,
            n_layers=60,
            dim=5376,
            hidden_dim=21504,
            n_heads=32,
            n_kv_heads=16,
            n_global_kv_heads=4,
            head_dim=256,
            global_head_dim=512,
            norm_eps=1e-6,
            max_seq_len=131072,
            sliding_window_size=1024,
            global_attn_every_n_layers=6,
        ),
    ),
    "26B-A4B": partial(
        Gemma4Model.Config,
        vocab_size=262144,
        dim=2816,
        sliding_window_size=1024,
        tok_embeddings=Gemma4Embedding.Config(
            num_embeddings=262144,
            embedding_dim=2816,
        ),
        norm=_gemma4_norm(2816, eps=1e-6),
        lm_head=_gemma4_lm_head(2816, 262144),
        layers=partial(
            _build_gemma4_layers,
            n_layers=30,
            dim=2816,
            hidden_dim=2112,
            n_heads=16,
            n_kv_heads=8,
            n_global_kv_heads=2,
            head_dim=256,
            global_head_dim=512,
            norm_eps=1e-6,
            max_seq_len=131072,
            sliding_window_size=1024,
            global_attn_every_n_layers=6,
            moe_enabled=True,
            num_experts=128,
            top_k=8,
            moe_inter_dim=704,
        ),
    ),
}


def _set_weight_tying(config: Gemma4Model.Config, enable: bool) -> None:
    """Tie ``lm_head`` to the token embedding (HF default) or untie it.

    When tied, the shared weight is initialized through ``lm_head``, so the
    embedding's own init is skipped.
    """
    config.enable_weight_tying = enable
    config.tok_embeddings.param_init = (
        _EMBEDDING_SKIP_INIT if enable else _EMBEDDING_INIT
    )


def _build_flavor_config(
    flavor: str,
    attn_backend: str = "sdpa",
    moe_comm_backend: str = "standard",
    non_blocking_capacity_factor: float | None = None,
    enable_sp: bool = True,
    enable_ep: bool = False,
    converters: list[ModelConfigConverter.Config] | None = None,
    enable_weight_tying: bool = True,
) -> Gemma4Model.Config:
    mm_flavor = _MM_FLAVORS.get(flavor)
    if mm_flavor is not None:
        flavor = mm_flavor.base
    if flavor == "testmodel":
        config = _testmodel(attn_backend=attn_backend)
    elif flavor == "testmodel_moe":
        config = _testmodel_moe(
            attn_backend=attn_backend, moe_comm_backend=moe_comm_backend
        )
    else:
        factory = _gemma4_factories[flavor]
        layers_partial = factory.keywords["layers"]
        extra_kw: dict = {"attn_backend": attn_backend}
        if layers_partial.keywords.get("moe_enabled", False):
            extra_kw["comm_backend"] = moe_comm_backend
            extra_kw["non_blocking_capacity_factor"] = (
                non_blocking_capacity_factor
            )
        config = copy.deepcopy(factory(layers=layers_partial(**extra_kw)))

    if mm_flavor is not None:
        config = _add_vision_tower(config, mm_flavor)
    _set_weight_tying(config, enable_weight_tying)
    set_gemma4_sharding_config(
        config, enable_sp=enable_sp, enable_ep=enable_ep
    )

    if converters is not None:
        validate_converter_order(converters)
        for c in converters:
            config = c.build().convert(config)
    return config


gemma4_configs = {
    "testmodel": _build_flavor_config("testmodel", "sdpa"),
    "testmodel_moe": _build_flavor_config("testmodel_moe", "sdpa"),
    "debugmodel": _build_flavor_config("debugmodel", "sdpa"),
    "debugmodel_moe": _build_flavor_config("debugmodel_moe", "sdpa"),
    "31B": _build_flavor_config("31B", "sdpa"),
    "26B-A4B": _build_flavor_config("26B-A4B", "sdpa"),
}


def model_registry(
    flavor: str,
    attn_backend: str = "sdpa",
    moe_comm_backend: str = "standard",
    non_blocking_capacity_factor: float | None = None,
    enable_sp: bool = True,
    enable_ep: bool = False,
    converters: list[ModelConfigConverter.Config] | None = None,
    enable_weight_tying: bool = True,
) -> ModelSpec:
    config = _build_flavor_config(
        flavor,
        attn_backend=attn_backend,
        moe_comm_backend=moe_comm_backend,
        non_blocking_capacity_factor=non_blocking_capacity_factor,
        enable_sp=enable_sp,
        enable_ep=enable_ep,
        converters=converters,
        enable_weight_tying=enable_weight_tying,
    )
    assert config.layers[0].attention.rope is not None
    return ModelSpec(
        name="gemma4",
        flavor=flavor,
        model=config,
        max_context_length=config.layers[0].attention.rope.max_context_length,
        parallelize_fn=parallelize_gemma4,
        pipelining_fn=pipeline_llm,
        post_optimizer_build_fn=register_moe_load_balancing_hook,
        state_dict_adapter=Gemma4StateDictAdapter,
    )
