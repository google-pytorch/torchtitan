from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import pytest
# With torch_tpu, torch must be imported before spmd_types to avoid a circular
# import error. Import of torch autoloads torch_tpu which imports
# torch.distributed.fsdp which imports spmd_types still initializing.
import torch  # isort: skip
import spmd_types as spmd
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.debug import CommDebugMode
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.config.override import apply_overrides, OverrideConfig
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.experiments.tpu.components.grouped_experts import (
    _native_weight_sharding,
    _transpose_last_two_dims,
    grouped_linears_to_tpu_experts,
    TpuGroupedExperts,
    TpuGroupedExpertsConverter,
)
from torchtitan.experiments.tpu.graph_trainer import qwen3 as graph_trainer_qwen3
from torchtitan.experiments.tpu.kernels import expert_segment_matmul
from torchtitan.experiments.tpu.qwen3.config_registry import (
    qwen3_moe_30b_fsdp_only_full_ac_benchmark,
    qwen3_moe_30b_fsdp_only_full_ac_profile,
)
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.models.base.sharding import ShardingConfig


_FUSED_DINPUT_OVERRIDE = (
    "torchtitan.experiments.tpu.components.grouped_experts."
    "paired_grouped_mm_fused_dinput"
)


def _build_experts(
    num_experts=1,
    *,
    use_pallas_grouped_mm=False,
    use_pallas_paired_grouped_mm=False,
    use_kernel_native_weight_layout=False,
    use_fused_w13=False,
    param_init=None,
):
    config = TpuGroupedExperts.Config(
        dim=16,
        hidden_dim=24,
        num_experts=num_experts,
        use_pallas_grouped_mm=use_pallas_grouped_mm,
        use_pallas_paired_grouped_mm=use_pallas_paired_grouped_mm,
        pallas_grouped_mm_tgmm_tiling=(
            (128, 0, 0) if use_pallas_paired_grouped_mm else (128, 128, 128)
        ),
        use_kernel_native_weight_layout=use_kernel_native_weight_layout,
        use_gmm_v2=use_fused_w13,
        use_fused_w13=use_fused_w13,
        param_init=param_init,
    )
    experts = config.build()
    if param_init is None:
        for param in experts.parameters():
            torch.nn.init.normal_(param)
    return experts


def test_model_converter_preserves_config_fields():
    class RootConfig:
        def __init__(self):
            self.experts = GroupedExperts.Config(
                dim=16,
                hidden_dim=24,
                num_experts=8,
            )

        def traverse(self, config_type):
            if isinstance(self.experts, config_type):
                yield "experts", self.experts, self, "experts"

    root = RootConfig()
    original = root.experts
    with patch("torchtitan.experiments.tpu.components.grouped_experts.logger.info") as log_info:
        converted = TpuGroupedExpertsConverter.Config().build().convert(root)

    assert converted is root
    assert isinstance(root.experts, TpuGroupedExperts.Config)
    assert root.experts.dim == original.dim
    assert root.experts.hidden_dim == original.hidden_dim
    assert root.experts.num_experts == original.num_experts
    assert not root.experts.use_pallas_paired_grouped_mm
    assert root.experts.pallas_grouped_mm_tile_k == 0
    assert root.experts.pallas_grouped_mm_tile_n == 0
    assert root.experts.pallas_grouped_mm_tgmm_tiling == (128, 128, 128)
    log_info.assert_called_once_with(
        "Replaced %d GroupedExperts configuration(s) for TPU", 1
    )


def test_fsdp_recipe_preserves_global_aux_contract_and_selects_tpu_experts():
    config = qwen3_moe_30b_fsdp_only_full_ac_profile()

    from torchtitan.models.common.moe import BatchWiseLoadBalanceLoss, MoE, MoELoadBalanceAuxLoss

    assert config.model is not None
    moes = list(config.model.traverse(MoE.Config))
    assert moes and all(m.load_balance_coeff is None for _, m, _, _ in moes)
    assert all(
        (
            isinstance(m.router.aux_loss, BatchWiseLoadBalanceLoss.Config)
            or (
                isinstance(m.router.aux_loss, MoELoadBalanceAuxLoss.Config)
                and m.router.aux_loss.type == "batch_wise"
            )
        )
        and m.router.aux_loss.coeff == 1e-3
        for _, m, _, _ in moes
    )
    assert config.metrics.enable_moe_routing
    assert config.precision.reduce_dtype == "float32"
    assert config.optim.optimizer.param_groups[0].optimizer_kwargs["lr"] == 8e-4
    experts = list(config.model.traverse(TpuGroupedExperts.Config))
    assert len(experts) == 48
    assert all(expert.use_pallas_grouped_mm for _, expert, _, _ in experts)
    assert all(
        expert.use_pallas_paired_grouped_mm for _, expert, _, _ in experts
    )
    assert all(expert.pallas_grouped_mm_tile_m == 256 for _, expert, _, _ in experts)
    assert all(
        expert.pallas_grouped_mm_tgmm_tiling == (256, 0, 0)
        for _, expert, _, _ in experts
    )
    assert all(expert.use_kernel_native_weight_layout for _, expert, _, _ in experts)

    benchmark = qwen3_moe_30b_fsdp_only_full_ac_benchmark()
    assert config.profiler.trace is not None
    assert benchmark.profiler.trace is None
    assert benchmark.tpu_config.enable_mfu_benchmark
    assert benchmark.tpu_config.mfu_benchmark_start_step == 10


@pytest.mark.parametrize("weight_dtype", [jnp.bfloat16, jnp.float32])
def test_pallas_dweight_is_stored_in_the_weight_dtype(weight_dtype):
    backward = expert_segment_matmul._grouped_mm_bwd._init_fn.jit_fn
    grad_lhs, grad_rhs = jax.eval_shape(
        backward,
        jax.ShapeDtypeStruct((128, 64), weight_dtype),
        jax.ShapeDtypeStruct((128, 32), weight_dtype),
        jax.ShapeDtypeStruct((2, 32, 64), weight_dtype),
        jax.ShapeDtypeStruct((2,), jnp.int32),
        128,
        0,
        0,
        128,
        32,
        64,
        False,
    )

    assert grad_lhs.shape == (128, 32)
    assert grad_lhs.dtype == weight_dtype
    assert grad_rhs.shape == (2, 32, 64)
    assert grad_rhs.dtype == weight_dtype


@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float32])
def test_unpaired_kernels_get_bf16_weights_whatever_the_param_dtype(param_dtype):
    """The dWeight store follows the kernel's weight dtype, which is always BF16.

    Neither ``param_dtype`` nor ``reduce_dtype`` reaches the
    kernel: the experts cast to BF16 themselves, so the gradient autograd wants
    is BF16 in every configuration.
    """
    experts = _build_experts(num_experts=2, use_pallas_grouped_mm=True).to(
        param_dtype
    )
    counts = torch.tensor([3, 5], dtype=torch.int32)
    x = torch.randn(8, experts.w1_EFD.shape[-1], dtype=param_dtype)

    def grouped_mm(x, weight, counts, **kwargs):
        del kwargs
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        return torch._grouped_mm(x, weight, offs=offsets)

    with patch(
        "torchtitan.experiments.tpu.components.grouped_experts.segment_matmul_pallas_2d",
        side_effect=grouped_mm,
    ) as unpaired:
        out = experts.forward(x, counts)

    assert out.dtype == param_dtype
    assert unpaired.call_count == 3
    for call in unpaired.call_args_list:
        assert call.args[0].dtype == torch.bfloat16
        assert call.args[1].dtype == torch.bfloat16
        assert "dweight_output_dtype" not in call.kwargs


def test_graph_trainer_parallelize_forwards_to_the_graph_trainer():
    experts = _build_experts(
        use_pallas_grouped_mm=True,
    )
    model = torch.nn.Sequential(experts)
    precision = SimpleNamespace(
        param_dtype="bfloat16", reduce_dtype="float32"
    )
    parallelism_context = SimpleNamespace(dp_shard=1, cp=1, ep_enabled=False)

    with patch.object(
        graph_trainer_qwen3,
        "graph_trainer_parallelize_qwen3",
        return_value=model,
    ) as delegate:
        result = graph_trainer_qwen3.parallelize_qwen3(
            model,
            precision=precision,
            parallelism_context=parallelism_context,
            marker="forwarded",
        )

    assert result is model
    delegate.assert_called_once_with(
        model,
        precision=precision,
        parallelism_context=parallelism_context,
        marker="forwarded",
    )


def test_kernel_native_layout_requires_pallas():
    with pytest.raises(ValueError, match="Kernel-native expert weights require Pallas"):
        _build_experts(use_kernel_native_weight_layout=True)


def test_paired_grouped_mm_validates_supported_configuration():
    with pytest.raises(ValueError, match="requires Pallas"):
        _build_experts(use_pallas_paired_grouped_mm=True)

    config = TpuGroupedExperts.Config(
        dim=16,
        hidden_dim=24,
        num_experts=1,
        use_pallas_grouped_mm=True,
        use_pallas_paired_grouped_mm=True,
    )
    with pytest.raises(ValueError, match="requires a full N TGMM tile"):
        config.build()

    # A K tile is allowed: the paired dWeight kernel tiles K on its own grid axis.
    TpuGroupedExperts.Config(
        dim=16,
        hidden_dim=24,
        num_experts=1,
        use_pallas_grouped_mm=True,
        use_pallas_paired_grouped_mm=True,
        pallas_grouped_mm_tgmm_tiling=(128, 128, 0),
    ).build()

    _build_experts(
        use_pallas_grouped_mm=True,
        use_pallas_paired_grouped_mm=True,
    )


@pytest.mark.parametrize("fused_dinput", [False, True])
def test_paired_grouped_mm_forwards_tgmm_tile_k(fused_dinput):
    """The K tile and dInput mode configured on the experts reach the kernel.

    Construction and the kernel's own tests each pass on their own if this
    wiring is lost; only a forward with the kernel stubbed out can see the
    keyword the experts actually hand over.
    """
    experts = TpuGroupedExperts.Config(
        dim=16,
        hidden_dim=24,
        num_experts=2,
        use_pallas_grouped_mm=True,
        use_pallas_paired_grouped_mm=True,
        pallas_grouped_mm_tgmm_tiling=(128, 8, 0),
        pallas_paired_grouped_mm_fused_dinput=fused_dinput,
    ).build()
    for param in experts.parameters():
        torch.nn.init.normal_(param, std=0.02)
    x = torch.randn(7, 16)
    counts = torch.tensor([3, 4], dtype=torch.int32)

    def grouped_mm(x, weight, counts, **kwargs):
        del kwargs
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        return torch._grouped_mm(x, weight, offs=offsets)

    def paired_grouped_mm(x, w1, w3, counts, **kwargs):
        del kwargs
        return grouped_mm(x, w1, counts), grouped_mm(x, w3, counts)

    with patch(
        "torchtitan.experiments.tpu.components.grouped_experts.segment_matmul_pallas_2d",
        side_effect=grouped_mm,
    ) as unpaired, patch(
        "torchtitan.experiments.tpu.components.grouped_experts.paired_segment_matmul_pallas_2d",
        side_effect=paired_grouped_mm,
    ) as paired:
        experts.forward(x, counts)

    paired.assert_called_once()
    assert paired.call_args.kwargs["tgmm_tile_m"] == 128
    assert paired.call_args.kwargs["tgmm_tile_k"] == 8
    assert paired.call_args.kwargs["fused_dinput"] is fused_dinput
    # The down projection stays on the unpaired kernel and gets the full tuple.
    unpaired.assert_called_once()
    assert unpaired.call_args.kwargs["tgmm_tiling"] == (128, 8, 0)


@pytest.mark.parametrize(
    "entry, want",
    [
        (_FUSED_DINPUT_OVERRIDE, True),
        ((_FUSED_DINPUT_OVERRIDE, {"enabled": True}), True),
        ((_FUSED_DINPUT_OVERRIDE, {"enabled": False}), False),
    ],
)
def test_paired_grouped_mm_fused_dinput_override(entry, want):
    """``override.imports`` reaches every TPU expert config; default is off."""
    model = qwen3_moe_30b_fsdp_only_full_ac_benchmark().model

    def values():
        return [
            e.pallas_paired_grouped_mm_fused_dinput
            for _, e, _, _ in model.traverse(TpuGroupedExperts.Config)
        ]

    assert values() and not any(values())
    apply_overrides(OverrideConfig(imports=[entry]), model)
    assert values() == [want] * len(values())


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("paired", [True, False])
def test_w2_tgmm_tiling_reaches_only_the_w2_dweight(paired, transposed):
    """``pallas_grouped_mm_w2_tgmm_tiling`` tiles W2 and nothing else.

    Its N tile is non-zero here: the full-N rule is the paired kernel's, and W2
    is never paired. The transposed-RHS tiling replaces it only when the W2 RHS
    is transposed.
    """
    shared, w2_own, w2_transposed = (128, 8, 0), (64, 4, 4), (32, 0, 8)
    experts = TpuGroupedExperts.Config(
        dim=16,
        hidden_dim=24,
        num_experts=2,
        use_pallas_grouped_mm=True,
        use_pallas_paired_grouped_mm=paired,
        pallas_grouped_mm_tgmm_tiling=shared,
        pallas_grouped_mm_w2_tgmm_tiling=w2_own,
        pallas_grouped_mm_w2_transposed_tgmm_tiling=w2_transposed,
    ).build()
    experts._use_transposed_w2_rhs = transposed
    for param in experts.parameters():
        torch.nn.init.normal_(param, std=0.02)
    x = torch.randn(7, 16)
    counts = torch.tensor([3, 4], dtype=torch.int32)

    def grouped_mm(x, weight, counts, **kwargs):
        if kwargs.get("transpose_rhs"):
            weight = weight.transpose(-2, -1)
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        return torch._grouped_mm(x, weight, offs=offsets)

    def paired_grouped_mm(x, w1, w3, counts, **kwargs):
        del kwargs
        return grouped_mm(x, w1, counts), grouped_mm(x, w3, counts)

    with patch(
        "torchtitan.experiments.tpu.components.grouped_experts.segment_matmul_pallas_2d",
        side_effect=grouped_mm,
    ) as unpaired, patch(
        "torchtitan.experiments.tpu.components.grouped_experts.paired_segment_matmul_pallas_2d",
        side_effect=paired_grouped_mm,
    ) as paired_kernel:
        experts.forward(x, counts)

    if paired:
        paired_kernel.assert_called_once()
        assert paired_kernel.call_args.kwargs["tgmm_tile_m"] == shared[0]
        assert paired_kernel.call_args.kwargs["tgmm_tile_k"] == shared[1]
        unpaired.assert_called_once()
    else:
        paired_kernel.assert_not_called()
        gate, up, _ = unpaired.call_args_list
        assert gate.kwargs["tgmm_tiling"] == shared
        assert up.kwargs["tgmm_tiling"] == shared
    # W2 is always the last unpaired call.
    w2_call = unpaired.call_args_list[-1].kwargs
    assert w2_call["transpose_rhs"] is transposed
    assert w2_call["tgmm_tiling"] == (w2_transposed if transposed else w2_own)


@pytest.mark.parametrize(
    "tgmm_tiling, w2_tgmm_tiling, transposed, padded_rows",
    [
        # The W1/W3 dWeight M tile is larger than tile_m.
        ((256, 0, 0), None, False, 512),
        # So is W2's own...
        ((128, 0, 0), (512, 0, 0), False, 512),
        # ...unless the transposed-RHS tiling replaces it.
        ((128, 0, 0), (512, 0, 0), True, 384),
    ],
)
@pytest.mark.parametrize("paired", [False, True])
def test_pallas_padding_keeps_unrouted_tail_rows_out_of_the_last_expert(
    paired, tgmm_tiling, w2_tgmm_tiling, transposed, padded_rows
):
    """Every kernel gets the counts unchanged and rows padded to every M tile.

    The last 10 of 300 rows are not routed, like the stale tail of a static-size
    EP receive buffer, and hold NaN. Growing the last expert's group over the
    padding would sweep them into its forward and dWeight, so the experts must
    pass the counts as given and the routed rows' outputs and every gradient
    must equal a run on the 290 routed rows alone.
    """
    experts = TpuGroupedExperts.Config(
        dim=16,
        hidden_dim=24,
        num_experts=2,
        use_pallas_grouped_mm=True,
        use_pallas_paired_grouped_mm=paired,
        pallas_grouped_mm_tile_m=128,
        pallas_grouped_mm_tgmm_tiling=tgmm_tiling,
        pallas_grouped_mm_w2_tgmm_tiling=w2_tgmm_tiling,
        pallas_grouped_mm_w2_transposed_tgmm_tiling=(384, 0, 0),
    ).build()
    experts._use_transposed_w2_rhs = transposed
    for param in experts.parameters():
        torch.nn.init.normal_(param, std=0.02)
    counts = torch.tensor([120, 170], dtype=torch.int32)
    routed = int(counts.sum())
    x = torch.randn(routed, 16)
    row_scale = torch.rand(routed)
    grad_out = torch.randn(routed, 16)
    kernel_calls = []

    def grouped_mm(x, weight, counts, **kwargs):
        kernel_calls.append((x.shape[0], counts.clone()))
        if kwargs.get("transpose_rhs"):
            weight = weight.transpose(-2, -1)
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        return torch._grouped_mm(x, weight, offs=offsets)

    def paired_grouped_mm(x, w1, w3, counts, **kwargs):
        del kwargs
        return grouped_mm(x, w1, counts), grouped_mm(x, w3, counts)

    def run(unrouted_rows):
        kernel_calls.clear()
        x_leaf = x.clone().requires_grad_()
        scale_leaf = row_scale.clone().requires_grad_()
        nan = float("nan")
        x_rows = torch.cat([x_leaf, torch.full((unrouted_rows, 16), nan)])
        scale_rows = torch.cat([scale_leaf, torch.full((unrouted_rows,), nan)])
        with patch(
            "torchtitan.experiments.tpu.components.grouped_experts.segment_matmul_pallas_2d",
            side_effect=grouped_mm,
        ), patch(
            "torchtitan.experiments.tpu.components.grouped_experts.paired_segment_matmul_pallas_2d",
            side_effect=paired_grouped_mm,
        ):
            out = experts.forward(x_rows, counts, scale_rows)[:routed]
        inputs = (x_leaf, *experts.parameters(), scale_leaf)
        return out, torch.autograd.grad(out, inputs, grad_out), list(kernel_calls)

    out, grads, calls = run(10)
    want_out, want_grads, _ = run(0)

    assert len(calls) == 3
    for rows, kernel_counts in calls:
        assert rows == padded_rows
        assert torch.equal(kernel_counts, counts)
    torch.testing.assert_close(out, want_out, rtol=0, atol=0)
    for grad, want in zip(grads, want_grads, strict=True):
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad, want, rtol=0, atol=0)


@pytest.mark.parametrize(
    "tile_m, tgmm_m, w2_tgmm_m, padded_rows",
    [
        # M tiles that divide each other pad to the largest one.
        (128, 512, 256, 512),
        # Twice the largest tile is still allowed: lcm(256, 384) = 768.
        (256, 384, 384, 768),
        # lcm(384, 512) = 1536 is three times the largest tile.
        (384, 512, 512, None),
    ],
)
def test_pallas_row_alignment_is_capped_at_twice_the_largest_m_tile(
    tile_m, tgmm_m, w2_tgmm_m, padded_rows
):
    """The rows are padded to the lcm of the M tiles, at most twice the largest.

    Tiles that divide each other, like the power-of-two tiles every recipe
    uses, need only the largest tile. Others can need a large multiple of it,
    all zero rows, so the experts refuse them before calling a kernel.
    """
    experts = TpuGroupedExperts.Config(
        dim=16,
        hidden_dim=24,
        num_experts=2,
        use_pallas_grouped_mm=True,
        pallas_grouped_mm_tile_m=tile_m,
        pallas_grouped_mm_tgmm_tiling=(tgmm_m, 0, 0),
        pallas_grouped_mm_w2_tgmm_tiling=(w2_tgmm_m, 0, 0),
    ).build()
    for param in experts.parameters():
        torch.nn.init.normal_(param, std=0.02)
    x = torch.randn(7, 16)
    counts = torch.tensor([3, 4], dtype=torch.int32)
    kernel_rows = []

    def grouped_mm(x, weight, counts, **kwargs):
        del kwargs
        kernel_rows.append(x.shape[0])
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        return torch._grouped_mm(x, weight, offs=offsets)

    with patch(
        "torchtitan.experiments.tpu.components.grouped_experts.segment_matmul_pallas_2d",
        side_effect=grouped_mm,
    ):
        if padded_rows is None:
            with pytest.raises(ValueError, match="lcm, 1536, more than twice"):
                experts.forward(x, counts)
        else:
            experts.forward(x, counts)

    assert kernel_rows == ([] if padded_rows is None else [padded_rows] * 3)


def test_kernel_native_layout_preserves_initialization_and_state_dict():
    param_init = {
        "w1_EFD": lambda x: torch.nn.init.normal_(x, std=0.02),
        "w2_EDF": lambda x: torch.nn.init.normal_(x, std=0.01),
        "w3_EFD": lambda x: torch.nn.init.normal_(x, std=0.03),
    }
    torch.manual_seed(0)
    stock = _build_experts(num_experts=3, param_init=param_init)
    stock.init_states()
    torch.manual_seed(0)
    native = _build_experts(
        num_experts=3,
        use_pallas_grouped_mm=True,
        use_kernel_native_weight_layout=True,
        param_init=param_init,
    )
    native.init_states()

    assert native.w1_EDF.is_contiguous()
    assert native.w2_EFD.is_contiguous()
    assert native.w3_EDF.is_contiguous()
    stock_state = stock.state_dict()
    native_state = native.state_dict()
    assert set(native_state) == set(stock_state)
    for name in stock_state:
        torch.testing.assert_close(
            native_state[name], stock_state[name], rtol=0, atol=0
        )

    restored = _build_experts(
        num_experts=3,
        use_pallas_grouped_mm=True,
        use_kernel_native_weight_layout=True,
    )
    restored.load_state_dict(stock_state)
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, stock_state[name], rtol=0, atol=0)


@pytest.fixture
def fake_ep_mesh():
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
    try:
        yield init_device_mesh("cpu", (2,), mesh_dim_names=("ep",))
    finally:
        dist.destroy_process_group()


def _shard_experts(experts, mesh):
    """Replace each expert weight by this rank's empty Shard(0) piece of it."""
    for name, param in list(experts.named_parameters()):
        local = torch.empty(param.shape[0] // mesh.size(), *param.shape[1:])
        sharded = DTensor.from_local(local, mesh, [Shard(0)], run_check=False)
        setattr(experts, name, torch.nn.Parameter(sharded))


# DeepSeek V3's expert init (models/deepseek_v3 _depth_experts_init): the
# default bounds a, b = -2, 2 are at least 100 std out.
_TRUNC_NORMAL_EXPERTS_INIT = {
    "w1_EFD": partial(torch.nn.init.trunc_normal_, std=0.02),
    "w2_EDF": partial(torch.nn.init.trunc_normal_, std=0.01),
    "w3_EFD": partial(torch.nn.init.trunc_normal_, std=0.01),
}


@pytest.mark.parametrize(
    "native_layout, fused_w13", [(False, False), (True, False), (True, True)]
)
def test_sharded_trunc_normal_init_matches_trunc_normal_without_collectives(
    fake_ep_mesh, native_layout, fused_w13
):
    build = partial(
        _build_experts,
        use_pallas_grouped_mm=native_layout,
        use_kernel_native_weight_layout=native_layout,
        use_fused_w13=fused_w13,
        param_init=_TRUNC_NORMAL_EXPERTS_INIT,
    )
    torch.manual_seed(0)
    sharded = build(num_experts=4)
    _shard_experts(sharded, fake_ep_mesh)
    with CommDebugMode() as comm_mode:
        sharded.init_states()
    # trunc_normal_'s mask.any() would all-gather the whole mask.
    assert comm_mode.get_total_counts() == 0

    # Reference: plain trunc_normal_ on an unsharded tensor of the local shape.
    torch.manual_seed(0)
    local = build(num_experts=2)
    local.init_states()
    for name, param in local.named_parameters():
        torch.testing.assert_close(
            getattr(sharded, name).to_local(), param, rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "w2_kwargs",
    [
        # Reachable bounds: 3 std out.
        dict(std=0.02, a=-0.06, b=0.06),
        # std == 0: stock trunc_normal_ raises, so the shortcut must not hide it.
        dict(std=0.0),
    ],
)
def test_sharded_trunc_normal_init_keeps_trunc_normal_when_shortcut_unsafe(
    fake_ep_mesh, w2_kwargs
):
    param_init = {
        **_TRUNC_NORMAL_EXPERTS_INIT,
        "w2_EDF": partial(torch.nn.init.trunc_normal_, **w2_kwargs),
    }
    experts = _build_experts(num_experts=4, param_init=param_init)
    _shard_experts(experts, fake_ep_mesh)
    with patch.object(
        torch.nn.init, "_no_grad_trunc_normal_", side_effect=lambda t, *a, **k: t
    ) as trunc_normal:
        experts.init_states()
    # Only w2 reaches trunc_normal_; w1 and w3 take the shortcut.
    trunc_normal.assert_called_once()


def test_kernel_native_layout_checkpoint_hook_order():
    native = _build_experts(
        num_experts=2,
        use_pallas_grouped_mm=True,
        use_kernel_native_weight_layout=True,
    )
    save_keys = set()

    def observe_save(module, state_dict, prefix, local_metadata):
        save_keys.update(key.removeprefix(prefix) for key in state_dict)

    native.register_state_dict_post_hook(observe_save)
    state = native.state_dict()
    assert {"w1_EFD", "w2_EDF", "w3_EFD"} <= save_keys
    assert not {"w1_EDF", "w2_EFD", "w3_EDF"} & save_keys

    load_keys = set()

    def observe_load(module, state_dict, prefix, *args):
        load_keys.update(key.removeprefix(prefix) for key in state_dict)

    native.register_load_state_dict_pre_hook(observe_load)
    native.load_state_dict(state)
    assert {"w1_EDF", "w2_EFD", "w3_EDF"} <= load_keys
    assert not {"w1_EFD", "w2_EDF", "w3_EFD"} & load_keys


@pytest.mark.parametrize("use_pair", [False, True])
def test_kernel_native_layout_pallas_forward_and_backward(use_pair):
    param_init = {
        name: lambda x: torch.nn.init.normal_(x, std=0.02)
        for name in ("w1_EFD", "w2_EDF", "w3_EFD")
    }
    torch.manual_seed(0)
    stock = _build_experts(num_experts=2, param_init=param_init)
    stock.init_states()
    native = _build_experts(
        num_experts=2,
        use_pallas_grouped_mm=True,
        use_pallas_paired_grouped_mm=use_pair,
        use_kernel_native_weight_layout=True,
        param_init=param_init,
    )
    native.load_state_dict(stock.state_dict())
    x = torch.randn(7, 16, requires_grad=True)
    x_native = x.detach().clone().requires_grad_(True)
    counts = torch.tensor([3, 4], dtype=torch.int32)

    def grouped_mm(x, weight, counts, **kwargs):
        del kwargs
        assert weight.is_contiguous()
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        return torch._grouped_mm(x, weight, offs=offsets)

    def paired_grouped_mm(x, w1, w3, counts, **kwargs):
        return grouped_mm(x, w1, counts), grouped_mm(x, w3, counts)

    expected = stock.forward(x, counts)
    with patch(
        "torchtitan.experiments.tpu.components.grouped_experts.segment_matmul_pallas_2d",
        side_effect=grouped_mm,
    ), patch(
        "torchtitan.experiments.tpu.components.grouped_experts.paired_segment_matmul_pallas_2d",
        side_effect=paired_grouped_mm,
    ):
        actual = native.forward(x_native, counts)
    torch.testing.assert_close(actual, expected)

    actual.float().square().sum().backward()
    expected.float().square().sum().backward()
    torch.testing.assert_close(x_native.grad, x.grad, rtol=0.01, atol=1e-6)
    for name, grad in (
        ("w1_EFD", native.w1_EDF.grad.transpose(-2, -1)),
        ("w2_EDF", native.w2_EFD.grad.transpose(-2, -1)),
        ("w3_EFD", native.w3_EDF.grad.transpose(-2, -1)),
    ):
        expected_param = getattr(stock, name)
        torch.testing.assert_close(grad, expected_param.grad, rtol=0.01, atol=1e-6)


def _dense_tp_placement(tp_placement):
    # Upstream 610bb6f6 deprecated pure TP on routed experts and dropped
    # `expert_param_placement_dense`; the layout transpose is still exercised
    # on a TP-sharded placement here.
    return spmd.SpmdType(
        {
            MeshAxisName.DP: spmd.R,
            MeshAxisName.CP: spmd.R,
            MeshAxisName.TP: tp_placement,
        }
    )


def test_kernel_native_layout_transposes_tp_sharding_axes():
    config = ShardingConfig(
        state_shardings={
            "w1_EFD": _dense_tp_placement(spmd.S(1)),
            "w2_EDF": _dense_tp_placement(spmd.S(2)),
            "w3_EFD": _dense_tp_placement(spmd.S(1)),
        }
    )
    native = _native_weight_sharding(config)
    assert set(native.state_shardings) == {"w1_EDF", "w2_EFD", "w3_EDF"}
    assert native.state_shardings["w1_EDF"].local_type[MeshAxisName.TP] == spmd.S(2)
    assert native.state_shardings["w2_EFD"].local_type[MeshAxisName.TP] == spmd.S(1)
    assert native.state_shardings["w3_EDF"].local_type[MeshAxisName.TP] == spmd.S(2)


def test_kernel_native_layout_transposes_rank_aware_partition_spec():
    # Upstream d771abb0 deleted `protocols.sharding.SpmdLayout` in favour of
    # `spmd_types.SpmdType`, renaming the per-axis field `axis_types` ->
    # `local_type`.
    layout = spmd.SpmdType(
        {
            MeshAxisName.DP_SHARD: spmd.V,
            MeshAxisName.TP: spmd.V,
        },
        partition_spec=(MeshAxisName.DP_SHARD, None, MeshAxisName.TP),
    )

    native = _transpose_last_two_dims(layout)

    assert native.partition_spec == (
        MeshAxisName.DP_SHARD,
        MeshAxisName.TP,
        None,
    )


def test_grouped_linears_to_tpu_experts_converts_and_guards():
    from functools import partial
    from torchtitan.models.common.config_utils import (
        fused_grouped_gate_up_param_init,
    )
    from torchtitan.models.common.linear import GroupedLinear
    from torchtitan.models.common.moe import RoutedExperts
    from torchtitan.models.common.moe.token_dispatcher import LocalTokenDispatcher

    w1_init = partial(torch.nn.init.normal_, std=0.01)
    w3_init = partial(torch.nn.init.normal_, std=0.02)
    w2_init = partial(torch.nn.init.normal_, std=0.03)
    ep_layout = spmd.SpmdType({MeshAxisName.EP: spmd.S(0)})

    cfg = RoutedExperts.Config(
        token_dispatcher=LocalTokenDispatcher.Config(num_experts=4, top_k=2),
        w13=GroupedLinear.Config(
            in_features=16,
            out_features=32,
            group_size=4,
            num_linears=2,
            param_init=fused_grouped_gate_up_param_init(
                {"w1_EFD": w1_init, "w3_EFD": w3_init}
            ),
            sharding_config=ShardingConfig(state_shardings={"weight": ep_layout}),
        ),
        w2=GroupedLinear.Config(
            in_features=32,
            out_features=16,
            group_size=4,
            param_init={"weight": w2_init},
            sharding_config=ShardingConfig(state_shardings={"weight": ep_layout}),
        ),
    )

    assert grouped_linears_to_tpu_experts(cfg) is True
    assert cfg.w13 is None and cfg.w2 is None
    assert isinstance(cfg.inner_experts, TpuGroupedExperts.Config)
    assert cfg.inner_experts.param_init == {
        "w1_EFD": w1_init,
        "w3_EFD": w3_init,
        "w2_EDF": w2_init,
    }
    assert cfg.inner_experts.sharding_config.state_shardings == {
        "w1_EFD": ep_layout,
        "w3_EFD": ep_layout,
        "w2_EDF": ep_layout,
    }
    # Second call is a no-op because inner_experts is already set.
    assert grouped_linears_to_tpu_experts(cfg) is False

    # Empty param_init passes without raising.
    empty_init_cfg = RoutedExperts.Config(
        token_dispatcher=LocalTokenDispatcher.Config(num_experts=4, top_k=2),
        w13=GroupedLinear.Config(
            in_features=16,
            out_features=32,
            group_size=4,
            num_linears=2,
            param_init={},
        ),
        w2=GroupedLinear.Config(
            in_features=32, out_features=16, group_size=4, param_init={}
        ),
    )
    assert grouped_linears_to_tpu_experts(empty_init_cfg) is True
    assert empty_init_cfg.inner_experts.param_init is None

    # Unsupported Shard(1) on w13 raises ValueError.
    bad_shard_cfg = RoutedExperts.Config(
        token_dispatcher=LocalTokenDispatcher.Config(num_experts=4, top_k=2),
        w13=GroupedLinear.Config(
            in_features=16,
            out_features=32,
            group_size=4,
            num_linears=2,
            sharding_config=ShardingConfig(
                state_shardings={"weight": _dense_tp_placement(spmd.S(1))}
            ),
        ),
        w2=GroupedLinear.Config(in_features=32, out_features=16, group_size=4),
    )
    with pytest.raises(ValueError, match="dim >= 1"):
        grouped_linears_to_tpu_experts(bad_shard_cfg)

    # Unsupported w13.param_init["weight"] raises ValueError.
    bad_init_cfg = RoutedExperts.Config(
        token_dispatcher=LocalTokenDispatcher.Config(num_experts=4, top_k=2),
        w13=GroupedLinear.Config(
            in_features=16,
            out_features=32,
            group_size=4,
            num_linears=2,
            param_init={"weight": w1_init},
        ),
        w2=GroupedLinear.Config(in_features=32, out_features=16, group_size=4),
    )
    with pytest.raises(ValueError, match="Unsupported w13.param_init"):
        grouped_linears_to_tpu_experts(bad_init_cfg)
