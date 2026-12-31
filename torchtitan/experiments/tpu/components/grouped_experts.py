import logging
import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
import spmd_types as spmd
import torch.nn.functional as F

from torchtitan.config import derive, override
from torchtitan.distributed.spmd_types import spmd_mesh_size
from torchtitan.experiments.tpu.components.expert_init import init_expert_param
from torchtitan.experiments.tpu.components.prefix_sum import int_cumsum
from torchtitan.experiments.tpu.kernels.expert_segment_matmul import (
    segment_matmul_pallas_2d,
)
from torchtitan.experiments.tpu.kernels.paired_segment_matmul import (
    paired_segment_matmul_pallas_2d,
)
from torchtitan.models.common.decoder_sharding import dense_param_placement
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.models.common.moe_sharding import (
    EP,
    expert_param_placement_sparse,
)
from torchtitan.protocols.module import Module
from torchtitan.config.transform import ModelConfigConverter
from torchtitan.protocols.sharding import ShardingConfig

logger = logging.getLogger(__name__)

_CANONICAL_TO_NATIVE_WEIGHT = {
    "w1_EFD": "w1_EDF",
    "w2_EDF": "w2_EFD",
    "w3_EFD": "w3_EDF",
}


def _transpose_last_two_dims(
    layout: spmd.SpmdType, *, ndim: int = 3
) -> spmd.SpmdType:
    """Transpose tensor-dimension references in an SPMD layout.

    Upstream d771abb0 deleted `torchtitan.protocols.sharding.SpmdLayout` in
    favour of `spmd_types.SpmdType`, renaming the per-axis field
    `axis_types` -> `local_type`.

    This reads the RAW fields rather than upstream's `_per_axis_types()`
    helper. That helper flattens `partition_spec` entries into `S(dim)`
    per-axis types, which is fine for inspection but cannot be fed back into
    `local_type`: `SpmdType.__post_init__` rejects a value that carries both
    `S(i)` entries and an explicit `PartitionSpec`. Permuting the raw fields
    independently keeps the two representations mutually exclusive, exactly as
    they arrived.
    """

    if ndim < 2:
        raise ValueError(f"Expected rank of at least 2, got {ndim}")

    permutation = list(range(ndim))
    permutation[-2], permutation[-1] = permutation[-1], permutation[-2]

    local_type = {}
    for axis, axis_type in layout.local_type.items():
        if isinstance(axis_type, spmd.Shard):
            if not 0 <= axis_type.dim < ndim:
                raise ValueError(
                    f"Tensor dimension {axis_type.dim} is invalid for rank {ndim}"
                )
            axis_type = spmd.S(permutation[axis_type.dim])
        local_type[axis] = axis_type

    partition_spec = layout.partition_spec
    if partition_spec is not None:
        if len(partition_spec) != ndim:
            raise ValueError(
                f"Expected rank-{ndim} partition spec, got {len(partition_spec)} dims"
            )
        partition_spec = tuple(partition_spec[dim] for dim in permutation)
    return replace(
        layout,
        local_type=local_type,
        partition_spec=partition_spec,
    )


def _native_weight_sharding(
    config: ShardingConfig, *, fused_w13: bool = False
) -> ShardingConfig:
    """Map canonical expert state names/layouts to kernel-native storage."""

    state_shardings = dict(config.state_shardings)
    if fused_w13:
        w1_layout = state_shardings.pop("w1_EFD")
        state_shardings.pop("w3_EFD", None)
        state_shardings["w13_ED2F"] = _transpose_last_two_dims(w1_layout)
        state_shardings["w2_EFD"] = _transpose_last_two_dims(
            state_shardings.pop("w2_EDF")
        )
        return replace(config, state_shardings=state_shardings)
    for canonical_name, native_name in _CANONICAL_TO_NATIVE_WEIGHT.items():
        state_shardings[native_name] = _transpose_last_two_dims(
            state_shardings.pop(canonical_name)
        )
    return replace(config, state_shardings=state_shardings)


@torch._dynamo.assume_constant_result
def fused_bwd_gather_vmem_limit() -> int | None:
    """The fused backward gather's VMEM budget, a constant to Dynamo.

    It asks the TPU through a pybind call (``pltpu.get_tpu_info``), which
    Dynamo cannot trace.
    """
    from torchtitan.experiments.tpu.kernels.bf16_bwd_gather import (  # pylint: disable=g-import-not-at-top
        _default_vmem_limit_bytes,
    )

    return _default_vmem_limit_bytes()


class RoeFusedCombine(NamedTuple):
    """Metadata for BF16 RoE fused combine + backward gather (`roe_bf16_fused_bwd_gather`)."""

    token_indices: torch.Tensor
    start_count: torch.Tensor
    sorted_tokens: torch.Tensor
    num_out_tokens: int
    src_rows: torch.Tensor | None = None
    blocks: torch.Tensor | None = None
    reduce_block_size: int = 896
    top_k: int = 8


_GMM_V2_SWIGLU_TILING_FIELDS = (
    "w13_fwd",
    "w13_remat",
    "w2_fwd",
    "w2_dgrad",
    "w13_dgrad",
    "tgmm_w13",
    "tgmm_w2",
)


@dataclass(frozen=True, kw_only=True, slots=True)
class GmmV2SwigluTilings:
    """Per-kernel tile overrides for the BF16 ``gmm_v2``/``tgmm_v2`` SwiGLU bridge.

    Each field is either ``None`` (keep the bridge's default TPU7x heuristic
    or Tokamax auto-tiling) or a 3-tuple ``(tile_m, tile_k, tile_n)`` or
    4-tuple ``(tile_m, tile_k, tile_n, rhs_buffer_count)`` of positive ints
    (with ``rhs_buffer_count >= 2`` when specified).
    """

    w13_fwd: tuple[int, ...] | None = None
    w13_remat: tuple[int, ...] | None = None
    w2_fwd: tuple[int, ...] | None = None
    w2_dgrad: tuple[int, ...] | None = None
    w13_dgrad: tuple[int, ...] | None = None
    tgmm_w13: tuple[int, ...] | None = None
    tgmm_w2: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        for name in _GMM_V2_SWIGLU_TILING_FIELDS:
            vals = getattr(self, name)
            if vals is None:
                continue
            if (
                not isinstance(vals, tuple)
                or len(vals) not in (3, 4)
                or not all(
                    isinstance(v, int) and not isinstance(v, bool) and v > 0
                    for v in vals
                )
            ):
                raise ValueError(
                    f"GmmV2SwigluTilings.{name} must be a 3- or 4-tuple of"
                    " positive ints (tile_m, tile_k, tile_n[,"
                    f" rhs_buffer_count]), got {vals!r}"
                )
            if len(vals) == 4 and vals[3] < 2:
                raise ValueError(
                    f"GmmV2SwigluTilings.{name} rhs_buffer_count must be >= 2,"
                    f" got {vals[3]}"
                )

    def to_tile_spec(self) -> str:
        """Encodes non-None overrides as a deterministic canonical spec string."""
        parts = []
        for name in _GMM_V2_SWIGLU_TILING_FIELDS:
            vals = getattr(self, name)
            if vals is not None:
                parts.append(f"{name}={','.join(str(x) for x in vals)}")
        return ";".join(parts)


class TpuGroupedExperts(GroupedExperts):
    """TPU expert kernels with opt-in Pallas grouped paths.

    The optional kernel-native layout stores each expert weight in the exact
    ``(E, K, N)`` order consumed by Pallas, where ``K`` is the contracted input
    dimension and ``N`` is the output dimension. Thus ``K=D, N=F`` for w1/w3,
    while ``K=F, N=D`` for w2. State-dict hooks retain the canonical Qwen
    ``w1_EFD`` / ``w2_EDF`` / ``w3_EFD`` checkpoint contract.

    Translation hooks register during construction. Later save hooks on this
    module see canonical keys; later load pre-hooks see native keys.

    The paired path changes only W1/W3 execution: their parameters, FSDP
    collectives, checkpoint keys, and the W2 projection remain independent.
    W2's dWeight may tile differently from W1/W3's: a dWeight is tiled along
    ``K``, the weight's input dimension, which is ``F`` for W2 and ``D`` for
    W1/W3, so one K tile cannot suit both.
    The dWeight kernels accumulate in FP32 and store in the BF16 dtype of the
    weights they are given, whatever the param and reduce dtypes are.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GroupedExperts.Config):
        activation: str = "silu"
        use_pallas_grouped_mm: bool = False
        # Share routed-token loads between the equal-shaped W1/W3 projections.
        use_pallas_paired_grouped_mm: bool = False
        # Opt-in: compute the paired path's dInput (dY1 @ W1^T + dY3 @ W3^T)
        # in one kernel instead of two grouped matmuls, bit-identically. Used
        # only when the whole (K, N) expert weights fit in VMEM; otherwise the
        # two-matmul path runs. Ignored unless the BF16 paired path
        # (``use_pallas_paired_grouped_mm``) runs.
        pallas_paired_grouped_mm_fused_dinput: bool = False
        pallas_grouped_mm_tile_m: int = 1024
        pallas_grouped_mm_tile_k: int = 0
        pallas_grouped_mm_tile_n: int = 0
        pallas_grouped_mm_tgmm_tiling: tuple[int, int, int] = (128, 128, 128)
        # TGMM tiling for the W2 (down-projection) dWeight. ``None`` follows
        # ``pallas_grouped_mm_tgmm_tiling``. Set it when W1/W3 want a K tile
        # that W2's shorter K axis cannot hold.
        pallas_grouped_mm_w2_tgmm_tiling: tuple[int, int, int] | None = None
        # W2 dWeight tiling used instead when the parallelizer selects the
        # transposed W2 RHS (W2 FSDP-sharded on its trailing axis). The tuple
        # tiles the same logical dimensions, but the transposed kernel stores
        # them in the other order, so it wants a different shape. ``None``
        # follows ``pallas_grouped_mm_w2_tgmm_tiling``.
        pallas_grouped_mm_w2_transposed_tgmm_tiling: (
            tuple[int, int, int] | None
        ) = None
        use_kernel_native_weight_layout: bool = False
        # Run all expert GEMMs on FP8 operands through tokamax's
        # Mosaic GMM/TGMM (MaxText `fp8_full` numerics). W1/W3 run as one
        # paired GEMM; SwiGLU, its FP8 cast and W2 run as one op on the
        # unsplit [gate | up], so the BF16 hidden never reaches HBM. Takes
        # precedence over the BF16 single and paired Pallas paths.
        use_fp8_grouped_mm: bool = False
        # (tile_m, tile_k, tile_n) per FP8 GEMM, in each kernel's operand
        # order -- forward (M, K, N), dInput (M, N, K), dWeight (M, K, N) --
        # where a zero K/N tile selects the full dimension. W1/W3 run as one
        # paired GEMM over [W1 | W3], so their N is 2F; the N (forward) and
        # K-out (dInput) tiles keep each step's VMEM near the unpaired
        # kernels'. Otherwise these follow MaxText's Qwen3-235B v7x fp8 tiles.
        fp8_w13_tilings: tuple[
            tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]
        ] = ((512, 0, 1536), (512, 0, 2048), (1024, 1024, 0))
        fp8_w2_tilings: tuple[
            tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]
        ] = ((512, 0, 0), (512, 0, 0), (512, 768, 0))
        # Quantize the routed rows inside the W1/W3 forward GEMM (tokamax
        # GMM v2) instead of in standalone XLA amax/cast passes. Needs an
        # FP8 x FP8 MXU (v7x); GMM v2 rejects it on earlier TPUs. Rows that
        # arrive pre-quantized from the dispatcher
        # (`ep_quantize_token_all_gather`) skip it: they are already e4m3 with
        # one scale per row, and W1/W3 use those instead of GMM v2's
        # per-512-K-block scales.
        fp8_w13_fused_lhs_quant: bool = False
        # Under the scan's FSDP, quantize each rank's shard of the expert
        # weights (with the global per-column scale) and all-gather FP8
        # instead of gathering BF16 and quantizing the whole layer on every
        # rank. The scan body fills the ``fp8_*_q``/``_scale`` buffers; the
        # unrolled path, where they stay empty, quantizes as before. Works for
        # homogeneous and periodic (hybrid-layer) scans, and under EP, where
        # the scan gathers each layer's EP-local experts over expert-FSDP only:
        # the per-column scale is then per EP shard, as when the gathered
        # weight is quantized locally.
        fp8_gather_quantized_weights: bool = False
        # Run all FP8 expert GEMMs (fwd, dInput, dWeight) through Tokamax
        # gmm_v2/tgmm_v2 (dynamic M-bucketing, async zero-init, MegaCore
        # N/K parallelism). Kept separate from BF16 `use_gmm_v2`.
        fp8_use_gmm_v2: bool = False
        # Pallas v2 GMM/TGMM via upstream tokamax (packed-group dynamic M
        # tiling, fused act_silu forward). Pair with use_fused_w13=True for a
        # single w13 FSDP all-gather/reduce-scatter per layer.
        use_gmm_v2: bool = False
        use_fused_w13: bool = False
        # Optional per-kernel tile overrides for the BF16 gmm_v2/tgmm_v2 SwiGLU
        # bridge; None keeps the bridge's default TPU7x heuristic / auto-tiling.
        gmm_v2_tilings: GmmV2SwigluTilings | None = None

    def __init__(self, config: Config):
        if config.activation not in ("silu", "gelu_tanh"):
            raise ValueError(
                f"Unsupported expert activation: {config.activation!r}"
            )
        if config.fp8_use_gmm_v2 and not config.use_fp8_grouped_mm:
            raise ValueError(
                "fp8_use_gmm_v2 requires use_fp8_grouped_mm=True"
            )
        if config.use_fused_w13 and not config.use_kernel_native_weight_layout:
            raise ValueError(
                "use_fused_w13 requires use_kernel_native_weight_layout=True"
            )
        if config.use_fused_w13 and not config.use_gmm_v2:
            raise ValueError("use_fused_w13 requires use_gmm_v2=True")
        if config.gmm_v2_tilings is not None and not config.use_gmm_v2:
            raise ValueError("gmm_v2_tilings requires use_gmm_v2=True")
        if config.use_gmm_v2:
            if not config.use_pallas_grouped_mm:
                raise ValueError("use_gmm_v2 requires use_pallas_grouped_mm=True")
            if config.activation != "silu":
                raise ValueError(
                    "use_gmm_v2 supports only the silu activation, got"
                    f" {config.activation!r}"
                )
            if config.use_fp8_grouped_mm:
                raise ValueError(
                    "use_gmm_v2 cannot be combined with use_fp8_grouped_mm"
                )
        if config.use_kernel_native_weight_layout:
            if not config.use_pallas_grouped_mm:
                raise ValueError(
                    "Kernel-native expert weights require Pallas grouped matmul"
                )
            Module.__init__(self)
            self.num_experts = config.num_experts
            if config.use_fused_w13:
                self.w13_ED2F = torch.nn.Parameter(
                    torch.empty(
                        config.num_experts, config.dim, 2 * config.hidden_dim
                    )
                )
                self.w2_EFD = torch.nn.Parameter(
                    torch.empty(
                        config.num_experts, config.hidden_dim, config.dim
                    )
                )
            else:
                self.w1_EDF = torch.nn.Parameter(
                    torch.empty(
                        config.num_experts, config.dim, config.hidden_dim
                    )
                )
                self.w2_EFD = torch.nn.Parameter(
                    torch.empty(
                        config.num_experts, config.hidden_dim, config.dim
                    )
                )
                self.w3_EDF = torch.nn.Parameter(
                    torch.empty(
                        config.num_experts, config.dim, config.hidden_dim
                    )
                )
            # `token_dispatcher` moved to the enclosing `RoutedExperts` in
            # upstream d771abb0; `GroupedExperts` is now dispatch-free.
        else:
            super().__init__(config)

        self.activation = config.activation
        self.use_pallas_grouped_mm = config.use_pallas_grouped_mm
        self.use_pallas_paired_grouped_mm = config.use_pallas_paired_grouped_mm
        self.pallas_paired_grouped_mm_fused_dinput = (
            config.pallas_paired_grouped_mm_fused_dinput
        )
        self.use_gmm_v2 = config.use_gmm_v2
        self.use_fused_w13 = config.use_fused_w13
        self.gmm_v2_tilings = config.gmm_v2_tilings
        self.pallas_grouped_mm_tile_m = config.pallas_grouped_mm_tile_m
        self.pallas_grouped_mm_tile_k = config.pallas_grouped_mm_tile_k
        self.pallas_grouped_mm_tile_n = config.pallas_grouped_mm_tile_n
        self.pallas_grouped_mm_tgmm_tiling = config.pallas_grouped_mm_tgmm_tiling
        self.pallas_grouped_mm_w2_tgmm_tiling = config.pallas_grouped_mm_w2_tgmm_tiling
        self.pallas_grouped_mm_w2_transposed_tgmm_tiling = (
            config.pallas_grouped_mm_w2_transposed_tgmm_tiling
        )
        self.use_kernel_native_weight_layout = config.use_kernel_native_weight_layout
        self._use_transposed_w2_rhs = False
        self.use_fp8_grouped_mm = config.use_fp8_grouped_mm
        self.fp8_w13_tilings = config.fp8_w13_tilings
        self.fp8_w2_tilings = config.fp8_w2_tilings
        self.fp8_w13_fused_lhs_quant = config.fp8_w13_fused_lhs_quant
        self.fp8_gather_quantized_weights = config.fp8_gather_quantized_weights
        self.fp8_use_gmm_v2 = config.fp8_use_gmm_v2
        self._native_sharding_applied = False

        if self.fp8_gather_quantized_weights:
            self._register_prequantized_placeholders()

        if self.use_fp8_grouped_mm and not self.use_pallas_grouped_mm:
            raise ValueError("FP8 grouped matmul requires use_pallas_grouped_mm")
        if self.use_fp8_grouped_mm and self.activation != "silu":
            # The fused SwiGLU + W2 op always computes silu(gate) * up.
            raise ValueError(
                "FP8 grouped matmul supports only the silu activation, got"
                f" {self.activation!r}"
            )

        if self.use_pallas_paired_grouped_mm:
            if not self.use_pallas_grouped_mm:
                raise ValueError("Paired grouped matmul requires Pallas")
            if self.pallas_grouped_mm_tgmm_tiling[2] != 0:
                raise ValueError(
                    "Paired grouped matmul requires a full N TGMM tile"
                )

        if not self.use_kernel_native_weight_layout:
            return
        self.register_state_dict_post_hook(self._canonical_weights_on_save)
        self.register_load_state_dict_pre_hook(self._native_weights_on_load)

    def _init_param(self, name: str, param: torch.nn.Parameter) -> None:
        """Initialize native storage through a canonical contiguous tensor."""

        if not self.use_kernel_native_weight_layout:
            return init_expert_param(self, name, param)

        if name == "w13_ED2F":
            half_f = param.shape[-1] // 2
            w1_part, w3_part = param.split(half_f, dim=-1)
            w1_can = torch.empty_like(w1_part).transpose(-2, -1).contiguous()
            w3_can = torch.empty_like(w3_part).transpose(-2, -1).contiguous()
            init_expert_param(self, "w1_EFD", w1_can)
            init_expert_param(self, "w3_EFD", w3_can)
            with torch.no_grad():
                param.copy_(
                    torch.cat(
                        [w1_can.transpose(-2, -1), w3_can.transpose(-2, -1)],
                        dim=-1,
                    )
                )
            return

        native_to_canonical = {
            native_name: canonical_name
            for canonical_name, native_name in _CANONICAL_TO_NATIVE_WEIGHT.items()
        }
        canonical_name = native_to_canonical[name]
        canonical = torch.empty_like(param).transpose(-2, -1).contiguous()
        init_expert_param(self, canonical_name, canonical)
        with torch.no_grad():
            param.copy_(canonical.transpose(-2, -1))

    def _distribute_states(self, parallelism_context) -> None:
        if (
            self.use_kernel_native_weight_layout
            and not self._native_sharding_applied
            and self._sharding_config is not None
        ):
            self._sharding_config = _native_weight_sharding(
                self._sharding_config, fused_w13=self.use_fused_w13
            )
            self._native_sharding_applied = True
        if self.fp8_gather_quantized_weights and self._sharding_config is not None:
            self._sharding_config = self._with_prequantized_placements(
                self._sharding_config
            )
        super()._distribute_states(parallelism_context)

    @staticmethod
    def _canonical_weights_on_save(module, state_dict, prefix, local_metadata) -> None:
        """Expose kernel-native parameters in canonical checkpoint layout."""

        if getattr(module, "use_fused_w13", False):
            w13 = state_dict.pop(f"{prefix}w13_ED2F")
            half_f = w13.shape[-1] // 2
            state_dict[f"{prefix}w1_EFD"] = w13[..., :half_f].transpose(-2, -1).contiguous()
            state_dict[f"{prefix}w3_EFD"] = w13[..., half_f:].transpose(-2, -1).contiguous()
            w2 = state_dict.pop(f"{prefix}w2_EFD")
            state_dict[f"{prefix}w2_EDF"] = w2.transpose(-2, -1).contiguous()
            return
        for canonical_name, native_name in _CANONICAL_TO_NATIVE_WEIGHT.items():
            native = state_dict.pop(f"{prefix}{native_name}")
            state_dict[f"{prefix}{canonical_name}"] = native.transpose(
                -2, -1
            ).contiguous()

    @staticmethod
    def _native_weights_on_load(module, state_dict, prefix, *args) -> None:
        """Load canonical checkpoint tensors into kernel-native storage."""

        if getattr(module, "use_fused_w13", False):
            w1_key = f"{prefix}w1_EFD"
            w3_key = f"{prefix}w3_EFD"
            if w1_key in state_dict and w3_key in state_dict:
                w1 = state_dict.pop(w1_key).transpose(-2, -1)
                w3 = state_dict.pop(w3_key).transpose(-2, -1)
                state_dict[f"{prefix}w13_ED2F"] = torch.cat([w1, w3], dim=-1).contiguous()
            w2_key = f"{prefix}w2_EDF"
            if w2_key in state_dict:
                state_dict[f"{prefix}w2_EFD"] = state_dict.pop(w2_key).transpose(-2, -1).contiguous()
            return
        for canonical_name, native_name in _CANONICAL_TO_NATIVE_WEIGHT.items():
            canonical_key = f"{prefix}{canonical_name}"
            if canonical_key in state_dict:
                state_dict[f"{prefix}{native_name}"] = state_dict.pop(
                    canonical_key
                ).transpose(-2, -1).contiguous()

    def _native_experts_forward(
        self,
        x_RD: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
        *,
        weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """``GroupedExperts.forward`` with a configurable activation.

        Mirrors ``GroupedExperts.forward`` in
        ``torchtitan/models/common/moe.py`` (keep in sync); upstream hard-codes
        silu.
        """
        if weights is not None:
            w1_EFD, w2_EDF, w3_EFD = weights
        else:
            w1_EFD, w2_EDF, w3_EFD = self.w1_EFD, self.w2_EDF, self.w3_EFD

        offsets_E = int_cumsum(num_tokens_per_expert_E, 0)
        if spmd.is_type_checking() and spmd_mesh_size("ep") == 1:
            for axis in ("dp", "cp"):
                spmd.mutate_type(offsets_E, axis, src=spmd.P, dst=spmd.V)

        h_RF = self._activation_fn(
            self._grouped_mm(A=x_RD.bfloat16(), weight_EOI=w1_EFD, offs=offsets_E)
        )
        h_RF = h_RF * self._grouped_mm(
            A=x_RD.bfloat16(), weight_EOI=w3_EFD, offs=offsets_E
        )
        return self._grouped_mm(A=h_RF, weight_EOI=w2_EDF, offs=offsets_E).type_as(x_RD)

    def _activation_fn(self, gate_RF: torch.Tensor) -> torch.Tensor:
        if self.activation == "gelu_tanh":
            return F.gelu(gate_RF, approximate="tanh")
        return F.silu(gate_RF)

    def unshard_weights(self) -> tuple[torch.Tensor, ...]:
        """Return the local expert weights as ``forward`` uses them.

        Reading the parameters runs SimpleFSDP's all-gathers, so EP token
        chunking calls this once per layer and passes the result to every
        chunk's ``forward(pre_unsharded_weights=...)``. The weights come in the
        layout ``forward`` consumes: kernel-native or transposed for the Pallas
        grouped matmuls, canonical otherwise.

        GraphTrainer's SimpleFSDP bucketing keys the all-gathers on the
        ``module_fqn`` that ``annotate_module_fqns`` attaches to ``forward``.
        This second entry point does not go through ``forward``, so the TPU
        GraphTrainer tags it the same way (``annotate_expert_unshard_fqns``).
        FSDP2 would reshard after the call returns; chunking rejects it.
        """
        if self.use_fused_w13:
            w13_EKN = self.w13_ED2F
            w2_EKN = self.w2_EFD
            if self._use_transposed_w2_rhs:
                w2_EKN = w2_EKN.transpose(-2, -1)
            return w13_EKN, w2_EKN
        if self.use_kernel_native_weight_layout:
            w1_EKN = self.w1_EDF
            w2_EKN = self.w2_EFD
            w3_EKN = self.w3_EDF
        elif self.use_pallas_grouped_mm:
            w1_EKN = self.w1_EFD.transpose(-2, -1)
            w2_EKN = self.w2_EDF.transpose(-2, -1)
            w3_EKN = self.w3_EFD.transpose(-2, -1)
        else:
            return self.w1_EFD, self.w2_EDF, self.w3_EFD
        if self._use_transposed_w2_rhs:
            w2_EKN = w2_EKN.transpose(-2, -1)
        return w1_EKN, w2_EKN, w3_EKN

    def expert_hidden_dim(
        self, experts_params: dict[str, torch.Tensor] | None = None
    ) -> int:
        """Returns the expert FFN hidden dimension ``F`` without unsharding."""
        if experts_params is not None:
            if "w2_EFD" in experts_params:
                return int(experts_params["w2_EFD"].shape[1])
            if "w2_EDF" in experts_params:
                return int(experts_params["w2_EDF"].shape[2])
        if self.use_kernel_native_weight_layout:
            return int(self.w2_EFD.shape[1])
        return int(self.w2_EDF.shape[2])

    def resolve_gmm_v2_weights(
        self,
        *,
        pre_unsharded_weights: tuple[torch.Tensor, ...] | None = None,
        experts_params: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(w13_ED2F, w2_EFD)`` in kernel-native ``(E, K, N)`` layout."""
        if self._use_transposed_w2_rhs:
            raise NotImplementedError(
                "use_gmm_v2 does not support transposed W2 RHS"
            )
        if experts_params is not None:
            if self.use_fused_w13:
                return experts_params["w13_ED2F"], experts_params["w2_EFD"]
            if self.use_kernel_native_weight_layout:
                w1 = experts_params["w1_EDF"]
                w3 = experts_params["w3_EDF"]
                w2 = experts_params["w2_EFD"]
            else:
                w1 = experts_params["w1_EFD"].transpose(-2, -1)
                w3 = experts_params["w3_EFD"].transpose(-2, -1)
                w2 = experts_params["w2_EDF"].transpose(-2, -1)
            return torch.cat([w1, w3], dim=-1), w2
        weights = (
            pre_unsharded_weights
            if pre_unsharded_weights is not None
            else self.unshard_weights()
        )
        if self.use_fused_w13:
            w13_EKN, w2_EKN = weights
            return w13_EKN, w2_EKN
        w1_EKN, w2_EKN, w3_EKN = weights
        return torch.cat([w1_EKN, w3_EKN], dim=-1), w2_EKN

    def overflow_tail_weights_from_params(
        self,
        experts_params: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(w1 [E, D, F], w3 [E, D, F], w2 [E, F, D])`` from ``functional_call`` params."""
        if experts_params is None:
            return self.overflow_tail_weights()
        if self.use_fp8_grouped_mm:
            raise NotImplementedError(
                "ep_overflow_mode='chunked' does not support"
                " use_fp8_grouped_mm=True."
            )
        if self.use_fused_w13:
            w1_EKN, w3_EKN = experts_params["w13_ED2F"].chunk(2, dim=-1)
            w2_EKN = experts_params["w2_EFD"]
        elif self.use_kernel_native_weight_layout:
            w1_EKN = experts_params["w1_EDF"]
            w3_EKN = experts_params["w3_EDF"]
            w2_EKN = experts_params["w2_EFD"]
        else:
            w1_EKN = experts_params["w1_EFD"].transpose(-2, -1)
            w3_EKN = experts_params["w3_EFD"].transpose(-2, -1)
            w2_EKN = experts_params["w2_EDF"].transpose(-2, -1)
        return w1_EKN, w3_EKN, w2_EKN

    def overflow_tail_weights(
        self,
        pre_unsharded_weights: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(w1 [E, D, F], w3 [E, D, F], w2 [E, F, D])`` for the overflow tail.

        ``pre_unsharded_weights`` is an ``unshard_weights`` result (the chunked
        EP path passes its per-chunk view so the gradients accumulate with the
        chunk-0 experts'); otherwise ``unshard_weights`` runs here.
        """
        if self.use_fp8_grouped_mm:
            raise NotImplementedError(
                "ep_overflow_mode='chunked' does not support"
                " use_fp8_grouped_mm=True."
            )
        if not self.use_pallas_grouped_mm:
            w1_EFD, w2_EDF, w3_EFD = (
                pre_unsharded_weights
                if pre_unsharded_weights is not None
                else (self.w1_EFD, self.w2_EDF, self.w3_EFD)
            )
            return (
                w1_EFD.transpose(-2, -1),
                w3_EFD.transpose(-2, -1),
                w2_EDF.transpose(-2, -1),
            )
        weights = (
            pre_unsharded_weights
            if pre_unsharded_weights is not None
            else self.unshard_weights()
        )
        if self.use_fused_w13:
            w13_EKN, w2_EKN = weights
            w1_EKN, w3_EKN = w13_EKN.chunk(2, dim=-1)
        else:
            w1_EKN, w2_EKN, w3_EKN = weights
        if self._use_transposed_w2_rhs:
            w2_EKN = w2_EKN.transpose(-2, -1)
        return w1_EKN, w3_EKN, w2_EKN

    # -- FP8 pre-quantized gathers (only with fp8_gather_quantized_weights) --

    def _register_prequantized_placeholders(self) -> None:
        """Register the empty ``<prefix>_q`` / ``<prefix>_scale`` buffers.

        The scan body replaces them per layer through ``functional_call``
        (see `scan_prequantize_groups`); outside the scan they stay empty and
        the FP8 forward quantizes the gathered weight itself.
        """
        if not (self.use_fp8_grouped_mm and self.use_kernel_native_weight_layout):
            raise ValueError(
                "fp8_gather_quantized_weights needs use_fp8_grouped_mm and "
                "the kernel-native weight layout"
            )
        for key in self.scan_prequantize_groups():
            self.register_buffer(
                f"{key}_q", torch.empty(0, dtype=torch.float8_e4m3fn), persistent=False
            )
            self.register_buffer(
                f"{key}_scale", torch.empty(0, dtype=torch.float32), persistent=False
            )

    def _with_prequantized_placements(self, config: ShardingConfig) -> ShardingConfig:
        """``config`` plus a replicated placement for each placeholder buffer.

        ``_distribute_states`` needs a placement for every buffer. The
        placeholders stay empty and replicated; the scan body swaps each
        layer's gathered FP8 weight in. They use the weights' mesh family:
        sparse (replicated on every axis, EP included) when the weights are
        EP-sharded, dense otherwise.
        """
        state_shardings = dict(config.state_shardings)
        expert_parallel = any(
            EP in getattr(layout, "local_type", {})
            for layout in state_shardings.values()
        )
        if expert_parallel:
            sparse = expert_param_placement_sparse()
            placement = replace(
                sparse, local_type={axis: spmd.R for axis in sparse.local_type}
            )
        else:
            placement = dense_param_placement(tp=spmd.R)
        for key in self.scan_prequantize_groups():
            for suffix in ("_q", "_scale"):
                state_shardings.setdefault(f"{key}{suffix}", placement)
        return replace(config, state_shardings=state_shardings)

    def scan_prequantize_groups(self) -> dict[str, tuple[str, ...]]:
        """Buffer prefix -> the weights quantized together as one FP8 tensor.

        Read by the scan body (``LayerStack.run``) on modules that set
        ``fp8_gather_quantized_weights``: each group's shards are concatenated
        on the last axis, quantized by `scan_prequantize`, and passed in as
        ``<prefix>_q`` / ``<prefix>_scale``.
        """
        if not self.fp8_gather_quantized_weights:
            return {}
        return {"fp8_w13": ("w1_EDF", "w3_EDF"), "fp8_w2": ("w2_EFD",)}

    @staticmethod
    def scan_prequantize(
        shard: torch.Tensor, all_gather, reduce_amax=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(e4m3 weight, FP32 scale [1, N])`` from one shard."""
        # Imported lazily, like the FP8 GEMMs in `_fp8_experts_forward`.
        from torchtitan.experiments.tpu.kernels.fp8_expert_segment_matmul import (
            prequantize_weight_shard,
        )

        return prequantize_weight_shard(
            shard, all_gather, reduce_amax=reduce_amax
        )

    def _prequantized(
        self, key: str
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The scan body's FP8 weight and scale for ``key``, if it set them."""
        q = getattr(self, f"{key}_q", None)
        if q is None or q.numel() == 0:
            return None, None
        return q, getattr(self, f"{key}_scale")

    def forward(
        self,
        x_RD: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
        row_scale_R: torch.Tensor | None = None,
        *,
        pre_unsharded_weights: tuple[torch.Tensor, ...] | None = None,
        lhs_q_RD: torch.Tensor | None = None,
        lhs_scale_R: torch.Tensor | None = None,
        bf16_combine: RoeFusedCombine | None = None,
    ) -> torch.Tensor:
        """Run the experts on expert-sorted rows.

        ``row_scale_R``, if given, multiplies each row's hidden activation
        before the down projection (W2). ``pre_unsharded_weights``, if given,
        is the output of ``unshard_weights`` and is used instead of the
        parameters.
        """
        # The Qwen TPU recipe uses Pallas because native torch._grouped_mm mode-2
        # dWeight is incorrect at M=4096. See
        # https://github.com/google-pytorch/torch_tpu/issues/2668.
        if bf16_combine is not None and not self.use_gmm_v2:
            raise ValueError("bf16_combine requires use_gmm_v2=True")
        if lhs_q_RD is not None and not self.use_fp8_grouped_mm:
            raise ValueError(
                "Pre-quantized LHS (lhs_q_RD) requires use_fp8_grouped_mm=True"
            )
        if not self.use_pallas_grouped_mm:
            if row_scale_R is not None:
                raise ValueError("row_scale_R requires Pallas grouped matmul")
            if self.activation == "silu" and pre_unsharded_weights is None:
                return super().forward(x_RD, num_tokens_per_expert_E)
            return self._native_experts_forward(
                x_RD, num_tokens_per_expert_E, weights=pre_unsharded_weights
            )
        if self.use_gmm_v2:
            if self._use_transposed_w2_rhs:
                raise NotImplementedError(
                    "use_gmm_v2 does not support transposed W2 RHS"
                )
            if self.activation != "silu":
                raise ValueError(
                    f"use_gmm_v2 supports only silu, got {self.activation!r}"
                )
            from torchtitan.experiments.tpu.kernels.gmm_v2_swiglu import (
                gmm_v2_swiglu_combine_mlp,
                gmm_v2_swiglu_mlp,
            )

            weights = (
                pre_unsharded_weights
                if pre_unsharded_weights is not None
                else self.unshard_weights()
            )
            if self.use_fused_w13:
                w13_EKN, w2_EKN = weights
            else:
                w1_EKN, w2_EKN, w3_EKN = weights
                w13_EKN = torch.cat([w1_EKN, w3_EKN], dim=-1)
            if bf16_combine is not None:
                if (
                    row_scale_R is None
                    or bf16_combine.src_rows is None
                    or bf16_combine.blocks is None
                ):
                    raise ValueError(
                        "BF16 fused backward gather requires row_scale_R,"
                        " src_rows, and blocks on RoeFusedCombine."
                    )
                from torchtitan.experiments.tpu.kernels.bf16_bwd_gather import (
                    supports_bf16_bwd_gather,
                )

                if not supports_bf16_bwd_gather(
                    x_RD.shape[0],
                    w2_EKN.shape[1],
                    x_RD.shape[1],
                    vmem_limit_bytes=fused_bwd_gather_vmem_limit(),
                ):
                    raise ValueError(
                        "BF16 fused backward gather does not support shape"
                        f" (M={x_RD.shape[0]}, F={w2_EKN.shape[1]},"
                        f" D={x_RD.shape[1]})."
                    )
                return gmm_v2_swiglu_combine_mlp(
                    x_RD.bfloat16(),
                    w13_EKN.bfloat16(),
                    w2_EKN.bfloat16(),
                    num_tokens_per_expert_E,
                    row_scale_R,
                    token_indices=bf16_combine.token_indices,
                    start_count=bf16_combine.start_count,
                    src_rows=bf16_combine.src_rows,
                    tokens=bf16_combine.sorted_tokens,
                    blocks=bf16_combine.blocks,
                    num_out_tokens=bf16_combine.num_out_tokens,
                    top_k=bf16_combine.top_k,
                    reduce_block_size=bf16_combine.reduce_block_size,
                    tilings=self.gmm_v2_tilings,
                ).type_as(x_RD)
            return gmm_v2_swiglu_mlp(
                x_RD.bfloat16(),
                w13_EKN.bfloat16(),
                w2_EKN.bfloat16(),
                num_tokens_per_expert_E,
                row_scale=row_scale_R,
                tilings=self.gmm_v2_tilings,
            ).type_as(x_RD)

        w1_EKN, w2_EKN, w3_EKN = (
            pre_unsharded_weights
            if pre_unsharded_weights is not None
            else self.unshard_weights()
        )

        # Match GroupedExperts: expert compute is BF16 even when the surrounding
        # model is FP32, and the final result is restored to the caller's dtype.
        x_bf16 = x_RD.bfloat16()
        tile_m = self.pallas_grouped_mm_tile_m
        tile_k = self.pallas_grouped_mm_tile_k
        tile_n = self.pallas_grouped_mm_tile_n
        tgmm_tiling = self.pallas_grouped_mm_tgmm_tiling
        w2_tgmm_tiling = self.pallas_grouped_mm_w2_tgmm_tiling or tgmm_tiling
        if self._use_transposed_w2_rhs:
            w2_tgmm_tiling = (
                self.pallas_grouped_mm_w2_transposed_tgmm_tiling or w2_tgmm_tiling
            )
        # The kernels need a row count divisible by tile_m and by both dWeight
        # M tiles. Append zero rows but leave num_tokens_per_expert_E alone:
        # every kernel skips rows past its sum, so the pad rows add nothing to
        # dWeight and are sliced off the output. Growing the last expert's
        # group over them instead would also pull in any rows between that sum
        # and num_rows, such as the stale tail of a static-size EP receive
        # buffer. A no-op for aligned batches.
        if self.use_fp8_grouped_mm:
            # The FP8 path runs none of the BF16 kernels; it needs the rows
            # divisible by the M tile of each of its own forward, dInput and
            # dWeight GEMMs (the W1/W3 dWeight tile is 1024 by default), and at
            # least 32 rows for 8-bit sublane alignment when v2 auto-tiling (0)
            # is used. Its kernels skip the pad rows like the BF16 ones.
            row_tiles = tuple(
                max(32, tiling[0])
                for tiling in (*self.fp8_w13_tilings, *self.fp8_w2_tilings)
            )
        else:
            row_tiles = (tile_m, max(1, tgmm_tiling[0]), max(1, w2_tgmm_tiling[0]))
        row_align = math.lcm(*row_tiles)
        # M tiles that divide each other, like powers of two, need only the
        # largest tile. Others can need a large multiple of it, all zero rows,
        # so refuse an lcm past twice the largest.
        if row_align > 2 * max(row_tiles):
            raise ValueError(
                f"Pallas grouped matmul M tiles {row_tiles} would pad the rows "
                f"to a multiple of their lcm, {row_align}, more than twice the "
                "largest tile; use M tiles that divide each other"
            )
        num_rows = x_bf16.shape[0]
        pad_rows = -num_rows % row_align
        if pad_rows:
            x_bf16 = F.pad(x_bf16, (0, 0, 0, pad_rows))
        if self.use_fp8_grouped_mm:
            if self._use_transposed_w2_rhs:
                raise NotImplementedError(
                    "FP8 grouped matmul does not support the transposed W2 RHS"
                    " used for uneven SimpleFSDP expert sharding"
                )
            if row_scale_R is not None and pad_rows:
                row_scale_R = F.pad(row_scale_R, (0, pad_rows))
            fp8_extra = {}
            if lhs_q_RD is not None:
                if lhs_scale_R is None:
                    raise ValueError("lhs_q_RD requires lhs_scale_R")
                if pad_rows:
                    # `F.pad` cannot pad float8_e4m3fn rows on TPU, and a
                    # bitcast to int8 and back would copy them twice.
                    from torchtitan.experiments.tpu.kernels.fp8_expert_segment_matmul import (
                        pad_fp8_rows,
                    )

                    lhs_q_RD = pad_fp8_rows(lhs_q_RD, pad_rows)
                    lhs_scale_R = F.pad(
                        lhs_scale_R.reshape(-1, 1), (0, 0, 0, pad_rows)
                    )
                fp8_extra["lhs_q_RD"] = lhs_q_RD
                fp8_extra["lhs_scale_R"] = lhs_scale_R
            # Rows past sum(num_tokens_per_expert_E) -- the pad rows and, under
            # EP, the receive buffer's stale tail -- are undefined in the
            # output and sliced off or ignored by combine.
            return self._fp8_experts_forward(
                x_bf16,
                w1_EKN,
                w2_EKN,
                w3_EKN,
                num_tokens_per_expert_E,
                row_scale_R=row_scale_R,
                **fp8_extra,
            )[:num_rows].type_as(x_RD)
        if self.use_pallas_paired_grouped_mm:
            # Every expert kernel gets BF16 weights and returns BF16 dWeights.
            # FP32 FSDP reductions widen those gradients after the kernel; BF16
            # reductions consume them as-is.
            gate_RF, up_RF = paired_segment_matmul_pallas_2d(
                x_bf16,
                w1_EKN.bfloat16(),
                w3_EKN.bfloat16(),
                num_tokens_per_expert_E,
                tile_m=tile_m,
                tgmm_tile_m=tgmm_tiling[0],
                tgmm_tile_k=tgmm_tiling[1],
                fused_dinput=self.pallas_paired_grouped_mm_fused_dinput,
            )
        else:
            gate_RF = segment_matmul_pallas_2d(
                x_bf16,
                w1_EKN.bfloat16(),
                num_tokens_per_expert_E,
                tile_m=tile_m,
                tile_k=tile_k,
                tile_n=tile_n,
                tgmm_tiling=tgmm_tiling,
            )
            up_RF = segment_matmul_pallas_2d(
                x_bf16,
                w3_EKN.bfloat16(),
                num_tokens_per_expert_E,
                tile_m=tile_m,
                tile_k=tile_k,
                tile_n=tile_n,
                tgmm_tiling=tgmm_tiling,
            )
        hidden_RF = self._activation_fn(gate_RF) * up_RF
        if row_scale_R is not None:
            if pad_rows:
                row_scale_R = F.pad(row_scale_R, (0, pad_rows))
            hidden_RF = (hidden_RF.float() * row_scale_R.reshape(-1, 1)).to(
                hidden_RF.dtype
            )
        return segment_matmul_pallas_2d(
            hidden_RF,
            w2_EKN.bfloat16(),
            num_tokens_per_expert_E,
            tile_m=tile_m,
            tile_k=tile_k,
            tile_n=tile_n,
            tgmm_tiling=w2_tgmm_tiling,
            transpose_rhs=self._use_transposed_w2_rhs,
        )[:num_rows].type_as(x_RD)

    def _fp8_experts_forward(
        self,
        x_RD: torch.Tensor,
        w1_EKN: torch.Tensor,
        w2_EKN: torch.Tensor,
        w3_EKN: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
        row_scale_R: torch.Tensor | None = None,
        lhs_q_RD: torch.Tensor | None = None,
        lhs_scale_R: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """SwiGLU experts with every GEMM on FP8 operands (BF16 in and out).

        ``row_scale_R`` multiplies each hidden row (in FP32, before its FP8
        quantization) ahead of W2, as the BF16 path does. ``lhs_q_RD``
        (``float8_e4m3fn``) and ``lhs_scale_R``, when passed from a quantized
        token dispatch, skip W1/W3's LHS quantization (and
        ``fp8_w13_fused_lhs_quant``) and use ``x_RD`` only to route dInput.
        """
        # Imported lazily: the FP8 kernels pull in tokamax and register custom
        # ops, which costs host memory in every process that imports this
        # module even when FP8 is off.
        from torchtitan.experiments.tpu.kernels.fp8_expert_segment_matmul import (
            fp8_paired_segment_matmul_pallas_2d,
            fp8_swiglu_segment_matmul_pallas_2d,
        )

        fwd_tiling, dlhs_tiling, drhs_tiling = self.fp8_w13_tilings
        w13_q, w13_scale = self._prequantized("fp8_w13")
        gate_up_RF2 = fp8_paired_segment_matmul_pallas_2d(
            x_RD,
            w1_EKN.bfloat16(),
            w3_EKN.bfloat16(),
            num_tokens_per_expert_E,
            fwd_tiling=fwd_tiling,
            dlhs_tiling=dlhs_tiling,
            drhs_tiling=drhs_tiling,
            split=False,
            fused_lhs_quant=self.fp8_w13_fused_lhs_quant,
            rhs_q=w13_q,
            rhs_scale=w13_scale,
            lhs_q=lhs_q_RD,
            lhs_scale=lhs_scale_R,
            use_gmm_v2=self.fp8_use_gmm_v2,
        )
        fwd_tiling, dlhs_tiling, drhs_tiling = self.fp8_w2_tilings
        w2_q, w2_scale = self._prequantized("fp8_w2")
        return fp8_swiglu_segment_matmul_pallas_2d(
            gate_up_RF2,
            w2_EKN.bfloat16(),
            num_tokens_per_expert_E,
            fwd_tiling=fwd_tiling,
            dlhs_tiling=dlhs_tiling,
            drhs_tiling=drhs_tiling,
            rhs_q=w2_q,
            rhs_scale=w2_scale,
            row_scale=row_scale_R,
            use_gmm_v2=self.fp8_use_gmm_v2,
        )

class TpuGroupedExpertsConverter(ModelConfigConverter):
    """Select the TPU grouped-expert implementation before construction."""

    @dataclass(kw_only=True, slots=True)
    class Config(ModelConfigConverter.Config):
        pass

    def __init__(self, config: Config):
        pass

    def convert(self, model_config):
        from torchtitan.models.common.moe import RoutedExperts

        count = 0
        matches = list(model_config.traverse(GroupedExperts.Config))
        for _, config, parent, field_name in matches:
            replacement = derive(config, TpuGroupedExperts.Config)
            if parent is None:
                model_config = replacement
            elif isinstance(parent, list):
                assert isinstance(field_name, int)
                parent[field_name] = replacement
            else:
                assert isinstance(field_name, str)
                setattr(parent, field_name, replacement)
            count += 1

        for _, routed_cfg, _, _ in list(model_config.traverse(RoutedExperts.Config)):
            if grouped_linears_to_tpu_experts(routed_cfg):
                count += 1

        logger.info("Replaced %d GroupedExperts configuration(s) for TPU", count)
        return model_config


def grouped_linears_to_tpu_experts(routed_cfg) -> bool:
    """Moves upstream's ``w13`` / ``w2`` GroupedLinears into ``inner_experts``.

    Upstream's routed experts are first-class grouped linears (#4872); the TPU
    expert paths (Pallas grouped matmuls, Ring-of-Experts, token chunking) work
    on the pluggable ``inner_experts`` module instead. Returns whether the
    config was converted (False when it already has ``inner_experts``).
    """
    if routed_cfg.inner_experts is not None or routed_cfg.w13 is None:
        return False
    w13 = routed_cfg.w13
    w2 = routed_cfg.w2
    assert w2 is not None
    param_init = {}
    if w13.param_init and "weight" in w13.param_init:
        w13_init = w13.param_init["weight"]
        # `fused_grouped_gate_up_param_init` wraps the per-weight
        # initializers in a picklable `_FusedGroupedGateUpInit` object
        # carrying `w1_init` / `w3_init`; older versions used a closure
        # over the original `param_init` dict.
        w1_init = getattr(w13_init, "w1_init", None)
        w3_init = getattr(w13_init, "w3_init", None)
        if w1_init is not None and w3_init is not None:
            param_init["w1_EFD"] = w1_init
            param_init["w3_EFD"] = w3_init
        elif getattr(w13_init, "__closure__", None):
            for cell in w13_init.__closure__:
                val = cell.cell_contents
                if isinstance(val, dict) and {"w1_EFD", "w3_EFD"} <= val.keys():
                    param_init["w1_EFD"] = val["w1_EFD"]
                    param_init["w3_EFD"] = val["w3_EFD"]
        if "w1_EFD" not in param_init or "w3_EFD" not in param_init:
            raise ValueError(
                f"Unsupported w13.param_init['weight'] initializer: {w13_init!r}"
            )
    if w2.param_init and "weight" in w2.param_init:
        param_init["w2_EDF"] = w2.param_init["weight"]
    # The grouped linears' ``weight`` placements (EP shards the expert dim 0
    # of both layouts) carry over to the per-matrix expert weights.
    sharding_config = None
    w13_placement = (
        (w13.sharding_config.state_shardings or {}).get("weight")
        if w13.sharding_config is not None
        else None
    )
    w2_placement = (
        (w2.sharding_config.state_shardings or {}).get("weight")
        if w2.sharding_config is not None
        else None
    )
    if w13_placement is not None and hasattr(w13_placement, "local_type"):
        if any(
            isinstance(t, spmd.Shard) and t.dim >= 1
            for t in w13_placement.local_type.values()
        ):
            raise ValueError(
                f"Unsupported w13 weight sharding on dim >= 1: {w13_placement!r}"
            )
    if w13_placement is not None or w2_placement is not None:
        sharding_config = ShardingConfig(
            state_shardings={
                name: placement
                for name, placement in (
                    ("w1_EFD", w13_placement),
                    ("w3_EFD", w13_placement),
                    ("w2_EDF", w2_placement),
                )
                if placement is not None
            }
        )
    routed_cfg.inner_experts = TpuGroupedExperts.Config(
        dim=w13.in_features,
        hidden_dim=w13.out_features,
        num_experts=w13.group_size,
        activation_fn=routed_cfg.activation_fn,
        param_init=param_init or None,
        sharding_config=sharding_config,
    )
    routed_cfg.w13 = None
    routed_cfg.w2 = None
    return True


@override(
    target=TpuGroupedExperts.Config,
    description=(
        "Set whether the paired Pallas grouped matmul fuses its dInput into"
        " one kernel."
    ),
)
def paired_grouped_mm_fused_dinput(
    cfg: TpuGroupedExperts.Config, *, enabled: bool = True
) -> TpuGroupedExperts.Config:
    """Sets ``pallas_paired_grouped_mm_fused_dinput`` on TPU grouped experts.

    Activate with ``override.imports`` entry
    ``("torchtitan.experiments.tpu.components.grouped_experts."
    "paired_grouped_mm_fused_dinput", {"enabled": True})``. It only has an
    effect on experts that use ``use_pallas_paired_grouped_mm``.
    """
    return replace(cfg, pallas_paired_grouped_mm_fused_dinput=enabled)


__all__ = [
    "GmmV2SwigluTilings",
    "RoeFusedCombine",
    "TpuGroupedExperts",
    "TpuGroupedExpertsConverter",
    "fused_bwd_gather_vmem_limit",
    "grouped_linears_to_tpu_experts",
    "paired_grouped_mm_fused_dinput",
]
