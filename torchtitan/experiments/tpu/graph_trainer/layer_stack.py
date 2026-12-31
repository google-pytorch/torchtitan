"""Store sibling decoder layers' weights in one stacked tensor per parameter.

Each layer used to own its weights. Now there is one tensor per *kind* of
weight, with one row per layer:

    before:  layers.0.attention.wq.weight ... layers.n-1.attention.wq.weight
             n separate [d, d] tensors, one per layer
    after:   layer_stacks.attention__wq__weight
             one [n, d, d] tensor, row i belonging to layer i

A later PR runs the layers as a single ``scan``. That leading axis is the reason
to stack them at all.

What changes for a reader:

* The layer modules are still there, and still run one at a time in a Python
  ``for``. They just have no parameters of their own.
  ``layers.7.attention.wq.weight`` does not resolve, and ``named_parameters()``
  reports the stack instead.
* The per-layer names come back, as views onto their rows, in exactly three
  windows: ``init_weights``, ``state_dict()`` and ``load_state_dict()``. So
  weights initialize as they did unstacked, and checkpoints keep their
  ``layers.i....`` keys -- a checkpoint moves freely between a stacked and an
  unstacked run. Everywhere else the views are down, the forward and backward
  included: those read rows out of the stack and never restore the names.
* Anything keyed off *live* parameter names sees the difference: the optimizer
  state dict and DCP's ``get_model_state_dict`` both do. Neither is handled
  yet: optimizer state does not carry across a stacked/unstacked switch, and
  ``get_model_state_dict`` does not work on a stacked model.
  https://github.com/google-pytorch/torchtitan/issues/21
  https://github.com/google-pytorch/torchtitan/issues/23
* Stacks whose axis 1 does not divide by the FSDP mesh degree (e.g. expert
  stacks ``[n, E, X, ...]`` when the mesh degree exceeds ``E``) can be
  flattened before sharding via ``LayerStackHolder.flatten_for(degree)`` into
  ``[n, E*X, ...]``. This allows FSDP to shard along axis 1 instead of an inner
  axis, avoiding transpose copies during all-gather and reduce-scatter.
  Per-layer views in ``init_weights`` and ``state_dict()`` still see
  ``[E, X, ...]`` via DTensors on split meshes, while the scan body gathers
  contiguous rows and views them back to ``[E, X, ...]``. Live parameters (and
  thus optimizer state) reflect the flattened shape.

Stacking happens in the model's ``__init__`` (:func:`with_tpu_stacked_layers`),
which is always before FSDP shards anything.
"""

import contextlib
import dataclasses
import functools
import inspect
import logging
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import nn
from torch._higher_order_ops.scan import scan_op
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torch.func import functional_call
from torch.fx.traceback import annotate

from torchtitan.config import derive
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuEpDispatchMetadata,
    begin_routed_experts_capture,
    end_routed_experts_capture,
    TpuRoutedExperts,
)
from torchtitan.experiments.tpu.components.unflatten_shim import (
    get_unflatten_seq_len,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    check_grad_reduce_deferrable,
    gather_like,
    gather_slice,
    gather_slice_deferred,
    gathered_shape,
    pending_grad,
    plan_stacked_gathers,
    reduce_max_like,
    ScanFSDPSpec,
)
from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
    _torch_has_scan_sac_fixes,
    _validate_saved_regions,
    scan_with_remat_policy,
)
from torchtitan.experiments.tpu.components.layer_loop import (
    model_subclass,
    tpu_model_class,
    runs_layer_loop,
    TpuLayerLoop,
)
from torchtitan.experiments.tpu.components.remat_regions import (
    annotate_region,
    LAYER_OUTPUT,
)
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.moe import MoE
from torchtitan.protocols.module import Module

logger = logging.getLogger(__name__)

# FX annotation key on the 2-microbatch MoE pipeline's forward tie barriers,
# so a graph pass can find their recompute in a backward scan body
# (`passes/scan_backward_pipeline_ties.py`).
MOE_PIPELINE_TIE = "moe_pipeline_tie"

def _can_emit_tpu_barrier(t: torch.Tensor) -> bool:
    tpu_mod = getattr(torch, "tpu", None)
    if tpu_mod is None or not hasattr(
        getattr(tpu_mod, "ops", None), "optimization_barrier"
    ):
        return False
    return (
        isinstance(t, torch._subclasses.fake_tensor.FakeTensor)
        or t.device.type == "tpu"
    )


class _PipelineBarrierFwd(torch.autograd.Function):
    """Forward-only XLA optimization barrier tying phase tensors."""

    @staticmethod
    def forward(ctx, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        del ctx
        if len(tensors) >= 2 and _can_emit_tpu_barrier(tensors[0]):
            return tuple(torch.tpu.ops.optimization_barrier(list(tensors)))
        return tensors

    @staticmethod
    def backward(
        ctx, *grads: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        del ctx
        return grads


class _PipelineBarrierBidirectional(torch.autograd.Function):
    """Forward + backward XLA optimization barrier tying mirrored pipeline phases."""

    @staticmethod
    def forward(ctx, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        del ctx
        if len(tensors) >= 2 and _can_emit_tpu_barrier(tensors[0]):
            return tuple(torch.tpu.ops.optimization_barrier(list(tensors)))
        return tensors

    @staticmethod
    def backward(
        ctx, *grads: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        del ctx
        active_idx = [
            i for i, g in enumerate(grads) if isinstance(g, torch.Tensor)
        ]
        if len(active_idx) >= 2 and _can_emit_tpu_barrier(grads[active_idx[0]]):
            tied = list(
                torch.tpu.ops.optimization_barrier(
                    [grads[i] for i in active_idx]
                )
            )
            out = list(grads)
            for idx, val in zip(active_idx, tied):
                out[idx] = val
            return tuple(out)
        return grads


def _pipeline_barrier_tie(
    mode: int, *tensors: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    if mode <= 0 or len(tensors) < 2:
        return tensors
    with annotate({MOE_PIPELINE_TIE: True}):
        if mode == 1:
            return _PipelineBarrierFwd.apply(*tensors)
        return _PipelineBarrierBidirectional.apply(*tensors)


class _DifferentiableZero(torch.autograd.Function):
    """Zero tensor with ``requires_grad=True`` whose backward drops gradients.

    Used for carry[1] (``prev_partial_b``) on iteration 0 of cross-layer 2-MB
    MoE scan pipelining: ``scan`` requires differentiable carries to keep the
    inter-layer gradient chain alive across iterations 1..L-1, while iteration
    0's dummy zero partial has no producer outside the scan.
    """

    @staticmethod
    def forward(
        ctx,
        ref: torch.Tensor,
        shape: tuple[int, ...],
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        del ctx
        return ref.new_zeros(shape, dtype=dtype or ref.dtype)

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[None, None, None]:
        del ctx, grad_output
        return None, None, None


def _has_routed_ep_experts(module: nn.Module) -> bool:
    """Whether ``module`` contains TPU EP routed experts (or a staged stand-in)."""
    return any(
        isinstance(m, TpuRoutedExperts) or hasattr(m, "ep_dispatch_ag_stage")
        for _, m in module.named_modules()
    )


def _effective_stack_dtype(
    name: str,
    fsdp_plan: dict[str, ScanFSDPSpec],
    xs: dict[str, torch.Tensor],
) -> torch.dtype | None:
    """Gathered parameter dtype for stacked parameter ``name``."""
    key = _mangle(name)
    spec = fsdp_plan.get(key)
    if spec is not None and spec.param_dtype is not None:
        return spec.param_dtype
    if key in xs:
        return xs[key].dtype
    return None


def _infer_roe_partial_dtypes(
    template: nn.Module,
    routed_prefix: str,
    h_mb: torch.Tensor,
    stacked_names: list[str],
    fsdp_plan: dict[str, ScanFSDPSpec],
    xs: dict[str, torch.Tensor],
) -> tuple[torch.dtype, torch.dtype]:
    """Expected ``(normed_b.dtype, partial_b.dtype)`` for cross-layer carry init.

    ``dispatch_roe_gather`` selects the 3D vs 2D RoE layout from
    ``normed_b.element_size()``, while ``ep_gather_experts_reduce_stage``
    returns ``partial_b`` in the routed-experts compute dtype. Under FP32
    residuals with BF16 norms/weights (e.g. ``D = 7168``), using ``h_mb.dtype``
    picks both the wrong carry dtype and the wrong 3D/2D rank.
    """
    prefix_dot = (
        routed_prefix
        if (not routed_prefix or routed_prefix.endswith("."))
        else f"{routed_prefix}."
    )
    routed_dtypes = {
        dt
        for name in stacked_names
        if name.startswith(prefix_dot)
        and (dt := _effective_stack_dtype(name, fsdp_plan, xs)) is not None
        and dt.is_floating_point
        and dt.itemsize >= 2
    }
    norm_dtypes = {
        dt
        for name in stacked_names
        if name.startswith(("ffn_norm.", "mlp_norm."))
        and (dt := _effective_stack_dtype(name, fsdp_plan, xs)) is not None
        and dt.is_floating_point
        and dt.itemsize >= 2
    }
    if not norm_dtypes:
        for attr in ("ffn_norm", "mlp_norm"):
            norm_mod = getattr(template, attr, None)
            if isinstance(norm_mod, nn.Module):
                for p in norm_mod.parameters():
                    if p.dtype.is_floating_point and p.dtype.itemsize >= 2:
                        norm_dtypes.add(p.dtype)

    routed_dtype = next(iter(routed_dtypes)) if len(routed_dtypes) == 1 else None
    norm_dtype = next(iter(norm_dtypes)) if len(norm_dtypes) == 1 else None

    autocast_dtype: torch.dtype | None = None
    if h_mb.is_floating_point():
        try:
            if torch.is_autocast_enabled(h_mb.device.type):
                autocast_dtype = torch.get_autocast_dtype(h_mb.device.type)
        except (RuntimeError, ValueError):
            pass

    if autocast_dtype is not None:
        normed_dtype = (
            norm_dtype
            if (
                norm_dtype is not None
                and norm_dtype.itemsize <= h_mb.element_size()
            )
            else h_mb.dtype
        )
        partial_dtype = autocast_dtype
    elif routed_dtype is not None and routed_dtype != h_mb.dtype:
        normed_dtype = routed_dtype
        partial_dtype = routed_dtype
    elif norm_dtype is not None and norm_dtype.itemsize < h_mb.element_size():
        normed_dtype = norm_dtype
        partial_dtype = norm_dtype
    else:
        normed_dtype = h_mb.dtype
        partial_dtype = h_mb.dtype

    return normed_dtype, partial_dtype


def _roe_partial_shape(
    routed: nn.Module,
    h_mb: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
) -> tuple[int, ...]:
    """Expected ``partial_GD`` shape returned by ``ep_gather_experts_reduce_stage``."""
    hidden_dim = h_mb.shape[-1]
    num_tokens = h_mb.numel() // hidden_dim
    dispatcher = getattr(routed, "token_dispatcher", None)
    ep_mesh = getattr(dispatcher, "ep_mesh", None)
    ep_size = (
        ep_mesh.size()
        if (ep_mesh is not None and hasattr(ep_mesh, "size"))
        else None
    )
    if dispatcher is None or not isinstance(ep_size, int):
        return tuple(h_mb.shape)
    g_tokens = ep_size * num_tokens
    resolve_3d = getattr(dispatcher, "_resolve_roe_3d_tokens", None)
    itemsize = dtype.itemsize if dtype is not None else h_mb.element_size()
    tokens_3d = (
        bool(resolve_3d(hidden_dim, itemsize))
        if resolve_3d is not None
        else False
    )
    if tokens_3d:
        return (g_tokens, hidden_dim // 128, 128)
    return (g_tokens, hidden_dim)


class _PipelineBarrierWithCarrier(torch.autograd.Function):
    """Pipeline barrier for quantized tokens and their gradient carrier.

    Forward ties ``x_q``, ``x_scale`` and the rest of ``tensors`` (the
    ``float8_e4m3fn``/FP32 token gathers are marked non-differentiable).
    ``carrier`` is a storage-free gradient stand-in (the dispatch stage's
    ``_EpGradReduceScatterCarrier``, or the routed carrier of the quantized
    Ring-of-Experts gather): it passes through the forward untouched, since a
    forward barrier would materialize it, and with ``mode >= 2`` its gradient
    joins the mirrored backward barrier, so the backward collective or
    gather-reduce it feeds stays in its stage. A carrier that does not
    require grad stays that way (its passthrough is non-differentiable).
    Gradients are not materialized: the token rows' would be FP8 zeros,
    which torch_tpu cannot build, and the backward barrier ties only real
    gradients.
    """

    @staticmethod
    def forward(ctx, mode, carrier, *tensors):
        ctx.mode = mode
        ctx.set_materialize_grads(False)
        if len(tensors) >= 2 and _can_emit_tpu_barrier(tensors[0]):
            out = tuple(torch.tpu.ops.optimization_barrier(list(tensors)))
        else:
            out = tensors
        carrier_out = carrier.view_as(carrier)
        non_diff = [o for t, o in zip(tensors, out) if not t.requires_grad]
        if not carrier.requires_grad:
            non_diff.append(carrier_out)
        if non_diff:
            ctx.mark_non_differentiable(*non_diff)
        return (carrier_out, *out)

    @staticmethod
    def backward(ctx, *grads):
        grads = list(grads)
        if ctx.mode >= 2:
            active_idx = [
                i for i, g in enumerate(grads) if isinstance(g, torch.Tensor)
            ]
            if len(active_idx) >= 2 and _can_emit_tpu_barrier(
                grads[active_idx[0]]
            ):
                tied = list(
                    torch.tpu.ops.optimization_barrier(
                        [grads[i] for i in active_idx]
                    )
                )
                for idx, val in zip(active_idx, tied):
                    grads[idx] = val
        return (None, *grads)


def _pipeline_barrier_tie_dispatch(
    mode: int, x_all: Any, *rest: torch.Tensor
) -> tuple[Any, ...]:
    """`_pipeline_barrier_tie` for a dispatch stage's gathered tokens.

    ``x_all`` is the BF16 all-gather output, or the quantized
    ``(x_q, x_scale, carrier)`` tuple of ``ep_quantize_token_all_gather``.
    """
    if not isinstance(x_all, tuple):
        return _pipeline_barrier_tie(mode, x_all, *rest)
    if mode <= 0:
        return (x_all, *rest)
    x_q, x_scale, carrier = x_all
    with annotate({MOE_PIPELINE_TIE: True}):
        tied = _PipelineBarrierWithCarrier.apply(
            mode, carrier, x_q, x_scale, *rest
        )
    return ((tied[1], tied[2], tied[0]), *tied[3:])


def _pipeline_barrier_tie_routed(
    mode: int, disp: tuple[Any, ...], *rest: torch.Tensor
) -> tuple[Any, ...]:
    """`_pipeline_barrier_tie` for an ``ep_dispatch_stage`` output.

    ``disp`` is ``(routed, counts, metadata)``. The BF16 dispatch's routed
    rows are tied as before. A quantized Ring-of-Experts dispatch
    (``ep_quantize_token_all_gather``) instead returns a storage-free routed
    carrier, and the experts read the ``float8_e4m3fn`` rows and their scales
    from the metadata (``lhs_q_RD``/``lhs_scale_R``).
    Tying the carrier would materialize it and leave the rows the GEMM reads
    untied, so this ties the rows and scales, passes the carrier through, and
    rebuilds the metadata around the tied rows. With ``mode >= 2`` the
    carrier's gradient (the routed rows' BF16 ``dInput``) joins the backward
    barrier, as the BF16 rows' gradient does.
    """
    if mode <= 0:
        return (disp, *rest)
    routed, *others = disp
    meta = others[-1] if others else None
    if not (
        isinstance(meta, TpuEpDispatchMetadata) and meta.lhs_q_RD is not None
    ):
        routed, *rest = _pipeline_barrier_tie(mode, routed, *rest)
        return ((routed, *others), *rest)
    with annotate({MOE_PIPELINE_TIE: True}):
        carrier, x_q, x_scale, *rest = _PipelineBarrierWithCarrier.apply(
            mode, routed, meta.lhs_q_RD, meta.lhs_scale_R, *rest
        )
    meta = dataclasses.replace(meta, lhs_q_RD=x_q, lhs_scale_R=x_scale)
    return ((carrier, *others[:-1], meta), *rest)


@dataclasses.dataclass(frozen=True)
class _MoePipelinePlan:
    mode: int
    barriers: int
    pure_sc_tc: bool
    subchunks: int
    seq_len: int | None
    routed_specs: tuple[tuple[str, nn.Module], ...]
    full_seq_len: int | None = None
    cp_degree: int = 1
    arg_split_modes: tuple[str, ...] = ()
    kwarg_split_modes: tuple[tuple[str, str], ...] = ()


def _unwrap_forward_fn(module: nn.Module) -> Callable[..., Any] | None:
    """Return the underlying ``forward`` function, skipping SimpleFSDP ``(*args, **kwargs)`` wrappers."""
    for cls in type(module).__mro__:
        fwd = cls.__dict__.get("forward")
        if fwd is None:
            continue
        try:
            params = list(inspect.signature(fwd).parameters.values())
        except (TypeError, ValueError):
            continue
        # Skip `self` and wrapper forwards that only accept `*args, **kwargs`.
        named = [
            p
            for p in params[1:]
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        if named:
            return fwd
    return None


def _find_pipeline_routed_experts(
    template: nn.Module, h: torch.Tensor, *, pure_sc_tc: bool
) -> tuple[str, nn.Module] | None:
    """Locate the unique pipeline-capable ``TpuRoutedExperts`` inside a stock ``MoE``."""
    from torchtitan.models.common.moe import (
        MicrobatchWiseLoadBalanceLoss,
        MoE,
        MoELoadBalanceAuxLoss,
    )

    # Returning zeros from `routed.forward` in Phase 1 and adding `routed_out`
    # after Phase 4 is exact only when the enclosing block adds `self.moe(...)`
    # linearly to the residual stream. Gate off blocks that apply post-MoE
    # transforms (e.g. DeepSeek-V4's `hc_post` or post-FFN norms).
    if any(
        getattr(template, attr, None) is not None
        for attr in (
            "hc_post",
            "post_ffn_norm",
            "post_feedforward_layernorm",
            "post_moe_norm",
        )
    ):
        return None

    matches: list[tuple[str, nn.Module]] = []
    for path, mod in template.named_modules():
        if hasattr(mod, "ep_dispatch_stage") and hasattr(
            mod, "token_dispatcher"
        ):
            matches.append((path, mod))
    if len(matches) != 1:
        return None
    routed_path, routed = matches[0]
    # Gate off subclasses that override `MoE.forward` (e.g. post-routed norms/projections).
    parent_path = routed_path.rsplit(".", 1)[0] if "." in routed_path else ""
    parent = template.get_submodule(parent_path) if parent_path else template
    if not isinstance(parent, MoE) or _unwrap_forward_fn(parent) is not MoE.forward:
        return None
    # `MoE.Config.skip_padding_tokens` gives padded tokens a sentinel expert id
    # and zeroes their rows around the routed experts inside `MoE.forward`;
    # the pipelined stages run the routed experts outside of it and do
    # neither. Without it a padding mask only changes the router's expert
    # counts and aux loss, which the intercepted block forward computes.
    if getattr(parent, "skip_padding_tokens", False):
        return None
    # Batch-wise load-balance aux loss does not commute across microbatches.
    aux_loss = getattr(getattr(parent, "router", None), "aux_loss", None)
    if isinstance(aux_loss, MicrobatchWiseLoadBalanceLoss) or (
        isinstance(aux_loss, MoELoadBalanceAuxLoss)
        and getattr(aux_loss, "type", None) == "batch_wise"
    ):
        return None
    prefix = f"{routed_path}." if routed_path else ""
    dispatcher = getattr(routed, "token_dispatcher", None)
    if dispatcher is None or getattr(dispatcher, "ep_mesh", None) is None:
        return None
    # Staged combine helpers do not attach chunked-overflow tail weights, except
    # pure-SC/TC mode 3 when the routed experts run the unified chunked TC stage.
    if (
        getattr(dispatcher, "ep_overflow_mode", None) == "chunked"
        and getattr(dispatcher, "ep_capacity_factor", None) is not None
    ):
        supports_chunked_tc = (
            pure_sc_tc
            and callable(getattr(routed, "supports_chunked_pure_tc_stage", None))
            and routed.supports_chunked_pure_tc_stage(h)
        )
        if not supports_chunked_tc:
            return None
    if pure_sc_tc:
        resolve = getattr(dispatcher, "resolve_ep_transport", None)
        if (
            not hasattr(routed, "ep_dispatch_ag_stage")
            or resolve is None
            or resolve(h) != "ring_of_experts"
        ):
            return None
    return prefix, routed


def _detect_pipeline_cp_degree(templates: list[nn.Module]) -> int | None:
    """Returns consistent KVAllGather CP degree across ``templates``, or None if unsupported."""
    from torchtitan.experiments.tpu.distributed.cp_attention import (  # pylint: disable=g-import-not-at-top
        KVAllGatherCPInnerAttention,
        UlyssesCPInnerAttention,
        module_cp_group,
    )

    cp_degrees: set[int] = set()
    for template in templates:
        for mod in template.modules():
            if isinstance(mod, UlyssesCPInnerAttention):
                group = module_cp_group(mod)
                if group is not None and group.size() > 1:
                    return None
            elif isinstance(mod, KVAllGatherCPInnerAttention):
                group = module_cp_group(mod)
                cp_degrees.add(1 if group is None else int(group.size()))
    if not cp_degrees:
        return 1
    if len(cp_degrees) != 1:
        return None
    return next(iter(cp_degrees))


def _classify_pipeline_arg(
    arg: Any,
    *,
    leading_size: int,
    local_seq_len: int | None,
    full_seq_len: int | None,
    cp_degree: int,
) -> str | None:
    """Classifies how one pipeline arg/kwarg splits across 2 microbatches.

    Returns one of ``"keep"``, ``"local"``, ``"full_1d"``, ``"full_2d"``, or
    ``None`` when the tensor shape cannot be safely split.
    """
    if not isinstance(arg, torch.Tensor) or arg.ndim == 0:
        return "keep"
    if arg.shape[0] == leading_size:
        return "local"
    if local_seq_len is not None and full_seq_len is not None:
        bsz = leading_size // local_seq_len
        if (
            cp_degree > 1
            and arg.ndim == 1
            and arg.shape[0] == leading_size * cp_degree
        ):
            return "full_1d"
        if arg.ndim == 2 and arg.shape == (bsz, full_seq_len):
            return "full_2d"
        if cp_degree > 1 and (
            arg.numel() == bsz * full_seq_len
            or arg.numel() == leading_size
            or arg.shape == (bsz, local_seq_len)
            or (arg.ndim >= 2 and arg.numel() % local_seq_len == 0)
        ):
            return None
    return "keep"


def _prepare_moe_pipeline(
    templates: list[nn.Module],
    h: torch.Tensor,
    args: tuple[Any, ...],
    kwargs: dict[str, Any] | None = None,
    *,
    pipeline_mode: int,
    pipeline_barriers: int = 0,
) -> _MoePipelinePlan | None:
    """Build a model-agnostic 2-microbatch MoE pipeline plan if enabled and eligible.

    ``args`` and ``kwargs`` are the layers' positional and keyword inputs after
    the hidden state. A ``padding_mask`` among them does not turn the pipeline
    off: each microbatch gets its own part of it. Under load-balanced KV
    all-gather CP, local token tensors split by ``full_seq_len // cp`` while
    full-sequence ``segment_ids`` (folded 1-D ``[B * S]`` or 2-D ``[B, S]``)
    split in matching interleaved sequence order. Qwen3.5's ``full_positions`` /
    ``full_segment_ids`` remain gated off. ``pipeline_mode`` and
    ``pipeline_barriers`` are ``compile.scan_moe_pipeline`` and
    ``compile.scan_moe_pipeline_barriers``.
    """
    if pipeline_mode < 1:
        return None
    pure_sc_tc = pipeline_mode == 3
    subchunks = 2 if pipeline_mode == 2 else 1

    def _reject(reason: str) -> None:
        logger.info(
            "LayerStack: 2-Microbatch MoE Pipelining disabled (mode=%d): %s",
            pipeline_mode,
            reason,
        )
        return None

    if h.ndim not in (2, 3) or h.shape[0] == 0:
        return _reject(f"unsupported hidden shape {tuple(h.shape)}")

    cp_degree = _detect_pipeline_cp_degree(templates)
    if cp_degree is None:
        return _reject("unsupported or mixed CP attention mode across templates")

    full_seq_len: int | None = None
    if h.ndim == 2:
        full_seq_len = get_unflatten_seq_len()
        if full_seq_len is None or full_seq_len <= 0:
            return _reject(f"missing unflatten seq_len ({full_seq_len})")
        if cp_degree > 1:
            if full_seq_len % cp_degree != 0:
                return _reject(
                    f"seq_len={full_seq_len} not divisible by cp={cp_degree}"
                )
            seq_len = full_seq_len // cp_degree
        else:
            seq_len = full_seq_len
        if h.shape[0] % (2 * seq_len) != 0:
            return _reject(
                f"leading_size={h.shape[0]} not divisible by "
                f"2 * local_seq_len={2 * seq_len} (full_seq={full_seq_len}, cp={cp_degree})"
            )
        if subchunks == 2 and (h.shape[0] < 4 or (h.shape[0] // 2) % 2 != 0):
            return _reject(
                f"subchunks=2 requires even half tokens >= 2, got leading_size={h.shape[0]}"
            )
    else:
        if cp_degree > 1:
            return _reject(f"3-D hidden state {tuple(h.shape)} unsupported with cp={cp_degree}")
        divisor = 4 if subchunks == 2 else 2
        if h.shape[0] % divisor != 0:
            return _reject(
                f"3-D batch size {h.shape[0]} not divisible by {divisor}"
            )
        seq_len = None

    # Non-tensor args (e.g. BlockMask, VarlenMetadata, Mapping of attention
    # masks) cannot be split by `_split_pipeline_arg`.
    layer_inputs = (*args, *(kwargs or {}).values())
    if any(
        a is not None and not isinstance(a, torch.Tensor) for a in layer_inputs
    ):
        return _reject("non-tensor layer input present")
    # The CP inputs hold every CP rank's tokens, not this rank's, so
    # `_split_pipeline_arg` would hand each microbatch all of them.
    cp_inputs = ("full_positions", "full_segment_ids")
    if any((kwargs or {}).get(name) is not None for name in cp_inputs):
        return _reject("full_positions/full_segment_ids CP kwargs present")

    leading_size = h.shape[0]
    arg_split_modes: list[str] = []
    for i, a in enumerate(args):
        split_mode = _classify_pipeline_arg(
            a,
            leading_size=leading_size,
            local_seq_len=seq_len,
            full_seq_len=full_seq_len,
            cp_degree=cp_degree,
        )
        if split_mode is None:
            return _reject(
                f"unsupported positional arg[{i}] shape {tuple(a.shape)} "
                f"for cp={cp_degree}, full_seq={full_seq_len}"
            )
        arg_split_modes.append(split_mode)
    kwarg_split_modes: list[tuple[str, str]] = []
    for name, value in (kwargs or {}).items():
        split_mode = _classify_pipeline_arg(
            value,
            leading_size=leading_size,
            local_seq_len=seq_len,
            full_seq_len=full_seq_len,
            cp_degree=cp_degree,
        )
        if split_mode is None:
            return _reject(
                f"unsupported kwarg {name!r} shape {tuple(value.shape)} "
                f"for cp={cp_degree}, full_seq={full_seq_len}"
            )
        kwarg_split_modes.append((name, split_mode))

    routed_specs: list[tuple[str, nn.Module]] = []
    for t in templates:
        spec = _find_pipeline_routed_experts(t, h, pure_sc_tc=pure_sc_tc)
        if spec is None:
            return _reject("template has no pipeline-eligible TpuRoutedExperts")
        routed_specs.append(spec)

    logger.info(
        "LayerStack: model-agnostic 2-Microbatch MoE Pipelining active "
        "(mode=%d, barriers=%d, shape=%s, seq_len=%s, full_seq_len=%s, cp=%d, period=%d, subchunks=%d)",
        pipeline_mode,
        pipeline_barriers,
        tuple(h.shape),
        seq_len,
        full_seq_len,
        cp_degree,
        len(templates),
        subchunks,
    )
    return _MoePipelinePlan(
        mode=pipeline_mode,
        barriers=pipeline_barriers,
        pure_sc_tc=pure_sc_tc,
        subchunks=subchunks,
        seq_len=seq_len,
        routed_specs=tuple(routed_specs),
        full_seq_len=full_seq_len,
        cp_degree=cp_degree,
        arg_split_modes=tuple(arg_split_modes),
        kwarg_split_modes=tuple(kwarg_split_modes),
    )


def _split_for_microbatches(
    tensor: torch.Tensor, seq_len: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
    if seq_len is not None:
        u = tensor.unflatten(0, (-1, 2, seq_len))
        return u[:, 0].flatten(0, 1), u[:, 1].flatten(0, 1)
    a, b = tensor.chunk(2, dim=0)
    return a, b


def _merge_microbatches(
    h_a: torch.Tensor, h_b: torch.Tensor, seq_len: int | None
) -> torch.Tensor:
    if seq_len is not None:
        return torch.stack(
            [
                h_a.unflatten(0, (-1, seq_len)),
                h_b.unflatten(0, (-1, seq_len)),
            ],
            dim=1,
        ).flatten(0, 2)
    return torch.cat([h_a, h_b], dim=0)


def _split_pipeline_arg(
    arg: Any,
    split_mode: str,
    *,
    local_seq_len: int | None,
    full_seq_len: int | None,
):
    if split_mode == "local":
        return _split_for_microbatches(arg, local_seq_len)
    if split_mode == "full_1d":
        return _split_for_microbatches(arg, full_seq_len)
    if split_mode == "full_2d":
        return arg.unflatten(0, (-1, 2)).unbind(1)
    return arg, arg


def _inner_experts_params_for(
    layer_params: dict[str, torch.Tensor], routed_prefix: str
) -> dict[str, torch.Tensor]:
    inner_prefix = f"{routed_prefix}inner_experts."
    plen = len(inner_prefix)
    return {
        name[plen:]: val
        for name, val in layer_params.items()
        if name.startswith(inner_prefix)
    }


def _run_attn_route_intercept(
    template: nn.Module,
    layer_params: dict[str, torch.Tensor],
    routed: nn.Module,
    h_mb: torch.Tensor,
    args_mb: list[Any],
    kwargs_mb: dict[str, Any],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Run unmodified block forward, intercepting ``routed.forward`` to capture its inputs."""
    slot, prev = begin_routed_experts_capture(routed)
    try:
        base_mb = functional_call(
            template, layer_params, (h_mb, *args_mb), kwargs_mb
        )
    finally:
        end_routed_experts_capture(prev)
    if slot[1] is None:
        raise RuntimeError(
            f"2-microbatch MoE pipelining expected {type(template).__name__} "
            "to call its TpuRoutedExperts submodule during forward."
        )
    normed_mb, scores_mb, ids_mb, counts_mb = slot[1]
    return base_mb, normed_mb, scores_mb, ids_mb, counts_mb


def _ep_load_stat_paths(template: nn.Module) -> list[str]:
    """Paths of the ``TpuRoutedExperts`` in ``template`` that record load."""
    return [
        path
        for path, mod in template.named_modules()
        if isinstance(mod, TpuRoutedExperts)
        and mod.ep_load_stats_supported
        and mod.collect_ep_load_stats
    ]


def _ep_drop_stat_paths(template: nn.Module) -> list[str]:
    """Paths of the ``TpuRoutedExperts`` in ``template`` that record drops."""
    return [
        path
        for path, mod in template.named_modules()
        if isinstance(mod, TpuRoutedExperts)
        and mod.ep_capacity_bounded
        and mod.collect_ep_drop_stats
    ]


def _ep_drop_overflow_mask(template: nn.Module) -> list[bool]:
    """For each recording drop-stat MoE in ``template``, whether it is chunked."""
    return [
        getattr(mod.token_dispatcher, "ep_overflow_mode", "drop") == "chunked"
        for _, mod in template.named_modules()
        if isinstance(mod, TpuRoutedExperts)
        and mod.ep_capacity_bounded
        and mod.collect_ep_drop_stats
    ]


def _bind_ep_load_stat_buffers(
    paths: list[str],
    params: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
    """Allocates fresh per-MoE sink buffers and binds them into ``params``.

    A scan body may only write tensors it allocated itself; passing a fresh
    buffer through ``functional_call`` lets ``TpuRoutedExperts`` record its
    ``[routed, balanced]`` counts without mutating any captured module.
    The buffers start at -1, so a layer that never records stays negative
    and the trainer rejects it instead of logging a factor of 0.
    """
    bufs = [torch.full((2,), -1, dtype=dtype, device=device) for _ in paths]
    if not bufs:
        return params, bufs
    merged = dict(params)
    for path, buf in zip(paths, bufs):
        key = f"{path}._ep_load_stats_out_2" if path else "_ep_load_stats_out_2"
        merged[key] = buf
    return merged, bufs


def _bind_ep_drop_stat_buffers(
    paths: list[str],
    params: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
    """Allocates fresh per-MoE drop-stat sink buffers and binds them in ``params``.

    Each sink holds ``[dropped, total, overflow, received]`` initialized to -1
    so a layer path that fails to record stays negative and is caught by the
    trainer's collective sentinel check.
    """
    bufs = [torch.full((4,), -1, dtype=dtype, device=device) for _ in paths]
    if not bufs:
        return params, bufs
    merged = dict(params)
    for path, buf in zip(paths, bufs):
        key = f"{path}._ep_drop_stats_out_4" if path else "_ep_drop_stats_out_4"
        merged[key] = buf
    return merged, bufs


def _clear_ep_dispatcher_drop_refs(routed: nn.Module) -> None:
    """Clears dispatcher drop-stat refs inside a scan/pipeline body."""
    dispatcher = getattr(routed, "token_dispatcher", None)
    if dispatcher is None:
        return
    if hasattr(dispatcher, "last_dropped_count"):
        dispatcher.last_dropped_count = None
    if hasattr(dispatcher, "last_overflow_count"):
        dispatcher.last_overflow_count = None


def _run_moe_pipelined_layers(
    carry: torch.Tensor,
    args: tuple[Any, ...],
    templates: list[nn.Module],
    params_for_pos: Callable[[int], dict[str, torch.Tensor]],
    plan: _MoePipelinePlan,
    *,
    save_outputs: bool,
    kwargs: dict[str, Any] | None = None,
    collect_load_stats: bool = False,
    collect_drop_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Model-agnostic 2-microbatch MoE pipelined execution over ``templates``.

    ``kwargs`` are the layers' keyword inputs (e.g. ``padding_mask``); like
    ``args``, per-token tensors among them are split per microbatch. When
    ``collect_load_stats`` / ``collect_drop_stats`` are True, appends the
    per-layer int32 ``[n_recording, 2]`` load stats and/or ``[n_recording, 4]``
    drop stats (``[dropped, total, overflow, received]``) to the returned tuple.
    """
    seq_len = plan.seq_len
    full_seq_len = plan.full_seq_len
    h_a, h_b = _split_for_microbatches(carry, seq_len)
    args_a, args_b = [], []
    for a, split_mode in zip(args, plan.arg_split_modes, strict=True):
        aa, ab = _split_pipeline_arg(
            a, split_mode, local_seq_len=seq_len, full_seq_len=full_seq_len
        )
        args_a.append(aa)
        args_b.append(ab)
    kwargs_a, kwargs_b = {}, {}
    kw_modes = dict(plan.kwarg_split_modes)
    for name, value in (kwargs or {}).items():
        kwargs_a[name], kwargs_b[name] = _split_pipeline_arg(
            value,
            kw_modes[name],
            local_seq_len=seq_len,
            full_seq_len=full_seq_len,
        )

    pending_b = None
    layer_stats: list[torch.Tensor] = []
    layer_drop_stats: list[torch.Tensor] = []
    for position, template in enumerate(templates):
        layer_params = params_for_pos(position)
        routed_prefix, routed = plan.routed_specs[position]
        experts_params = _inner_experts_params_for(layer_params, routed_prefix)
        record_pos_load = (
            collect_load_stats
            and isinstance(routed, TpuRoutedExperts)
            and routed.ep_load_stats_supported
            and routed.collect_ep_load_stats
        )
        record_pos_drop = (
            collect_drop_stats
            and isinstance(routed, TpuRoutedExperts)
            and routed.ep_capacity_bounded
            and routed.collect_ep_drop_stats
        )

        # Stage 1: prev mb1 Combine RS || mb0 Attn + Router + Shared
        if pending_b is not None:
            (
                prev_routed,
                prev_h_b0,
                prev_routed_out_b,
                prev_meta_b,
                prev_normed_b,
                prev_base_b,
            ) = pending_b
            if plan.pure_sc_tc:
                comb_b = prev_routed.ep_combine_rs_stage(
                    prev_routed_out_b, prev_normed_b
                )
            else:
                comb_b = prev_routed.ep_combine_stage(
                    prev_routed_out_b, prev_meta_b, prev_normed_b
                )
            h_b_tail = prev_base_b + comb_b.reshape_as(prev_base_b)
            h_b = (
                torch.cat([prev_h_b0, h_b_tail], dim=0)
                if prev_h_b0 is not None
                else h_b_tail
            )
            if save_outputs:
                with annotate_region(LAYER_OUTPUT):
                    h_b = h_b.clone()
            pending_b = None

        base_a, normed_a, scores_a, ids_a, counts_a = _run_attn_route_intercept(
            template, layer_params, routed, h_a, args_a, kwargs_a
        )
        if plan.barriers > 0:
            h_b, normed_a = _pipeline_barrier_tie(plan.barriers, h_b, normed_a)

        if plan.pure_sc_tc:
            # Pure-SC || pure-TC 4-phase schedule:
            metas_sc_tc: list[Any] | None = (
                [] if (record_pos_load or record_pos_drop) else None
            )
            h_a, partial_b, base_b, normed_b = _run_pure_sc_tc_stages_2_to_4(
                template,
                layer_params,
                routed,
                experts_params,
                plan,
                base_a,
                normed_a,
                scores_a,
                ids_a,
                h_b,
                args_b,
                kwargs_b,
                metadata_out=metas_sc_tc,
            )
            if metas_sc_tc is not None:
                chunk_toks = normed_a.numel() // normed_a.shape[-1]
                if record_pos_load:
                    layer_stats.append(
                        routed.ep_load_stats_from_metadata(
                            metas_sc_tc, chunk_toks
                        )
                    )
                if record_pos_drop:
                    layer_drop_stats.append(
                        routed.ep_drop_stats_from_metadata(
                            metas_sc_tc, chunk_toks
                        )
                    )
            _clear_ep_dispatcher_drop_refs(routed)
            if save_outputs and position < len(templates) - 1:
                with annotate_region(LAYER_OUTPUT):
                    h_a = h_a.clone()
            pending_b = (routed, None, partial_b, None, normed_b, base_b)
            continue

        if plan.subchunks == 2:
            from torchtitan.models.common.moe import _tokens_per_expert

            num_experts = counts_a.numel()
            ba0, ba1 = base_a.chunk(2, dim=0)
            na0, na1 = normed_a.chunk(2, dim=0)
            sa0, sa1 = scores_a.chunk(2, dim=0)
            ia0, ia1 = ids_a.chunk(2, dim=0)
            counts_a0 = _tokens_per_expert(ia0, num_experts)
            counts_a1 = _tokens_per_expert(ia1, num_experts)
            # Stage 2: dispatch(a0) || attn_route(h_b)
            disp_a0 = routed.ep_dispatch_stage(na0, sa0, ia0, counts_a0)
            base_b, normed_b, scores_b, ids_b, counts_b = (
                _run_attn_route_intercept(
                    template, layer_params, routed, h_b, args_b, kwargs_b
                )
            )
            bb0, bb1 = base_b.chunk(2, dim=0)
            nb0, nb1 = normed_b.chunk(2, dim=0)
            sb0, sb1 = scores_b.chunk(2, dim=0)
            ib0, ib1 = ids_b.chunk(2, dim=0)
            counts_b0 = _tokens_per_expert(ib0, num_experts)
            counts_b1 = _tokens_per_expert(ib1, num_experts)
            # Stage 3a: dispatch(a1) || gmm(a0)
            disp_a1 = routed.ep_dispatch_stage(na1, sa1, ia1, counts_a1)
            out_a0 = routed.ep_experts_stage(
                *disp_a0, experts_params=experts_params
            )
            # Stage 3b: combine(a0) || dispatch(b0) || gmm(a1)
            h_a0 = ba0 + routed.ep_combine_stage(
                out_a0, disp_a0[2], na0
            ).reshape_as(ba0)
            disp_b0 = routed.ep_dispatch_stage(nb0, sb0, ib0, counts_b0)
            out_a1 = routed.ep_experts_stage(
                *disp_a1, experts_params=experts_params
            )
            # Stage 4a: combine(a1) || dispatch(b1) || gmm(b0)
            h_a1 = ba1 + routed.ep_combine_stage(
                out_a1, disp_a1[2], na1
            ).reshape_as(ba1)
            h_a = torch.cat([h_a0, h_a1], dim=0)
            if save_outputs and position < len(templates) - 1:
                with annotate_region(LAYER_OUTPUT):
                    h_a = h_a.clone()
            disp_b1 = routed.ep_dispatch_stage(nb1, sb1, ib1, counts_b1)
            out_b0 = routed.ep_experts_stage(
                *disp_b0, experts_params=experts_params
            )
            # Stage 4b: combine(b0) || gmm(b1); carry b1 to next layer
            h_b0 = bb0 + routed.ep_combine_stage(
                out_b0, disp_b0[2], nb0
            ).reshape_as(bb0)
            out_b1 = routed.ep_experts_stage(
                *disp_b1, experts_params=experts_params
            )
            if record_pos_load or record_pos_drop:
                sub_metas = [disp_a0[2], disp_a1[2], disp_b0[2], disp_b1[2]]
                sub_toks = na0.numel() // na0.shape[-1]
                if record_pos_load:
                    layer_stats.append(
                        routed.ep_load_stats_from_metadata(sub_metas, sub_toks)
                    )
                if record_pos_drop:
                    layer_drop_stats.append(
                        routed.ep_drop_stats_from_metadata(sub_metas, sub_toks)
                    )
            _clear_ep_dispatcher_drop_refs(routed)
            pending_b = (routed, h_b0, out_b1, disp_b1[2], nb1, bb1)
            continue

        # Stage 2: mb0 Dispatch AG || mb1 Attn + Router + Shared
        disp_a = routed.ep_dispatch_stage(normed_a, scores_a, ids_a, counts_a)
        base_b, normed_b, scores_b, ids_b, counts_b = _run_attn_route_intercept(
            template, layer_params, routed, h_b, args_b, kwargs_b
        )
        if plan.barriers > 0:
            disp_a, normed_b = _pipeline_barrier_tie_routed(
                plan.barriers, disp_a, normed_b
            )
        # Stage 3: mb1 Dispatch AG || mb0 MoE GMMs
        disp_b = routed.ep_dispatch_stage(normed_b, scores_b, ids_b, counts_b)
        routed_out_a = routed.ep_experts_stage(
            *disp_a, experts_params=experts_params
        )
        if plan.barriers > 0:
            disp_b, routed_out_a = _pipeline_barrier_tie_routed(
                plan.barriers, disp_b, routed_out_a
            )
        # Stage 4: mb0 Combine RS || mb1 MoE GMMs
        h_a = base_a + routed.ep_combine_stage(
            routed_out_a, disp_a[2], normed_a
        ).reshape_as(base_a)
        routed_out_b = routed.ep_experts_stage(
            *disp_b, experts_params=experts_params
        )
        if plan.barriers > 0:
            h_a, routed_out_b = _pipeline_barrier_tie(
                plan.barriers, h_a, routed_out_b
            )
        if save_outputs and position < len(templates) - 1:
            with annotate_region(LAYER_OUTPUT):
                h_a = h_a.clone()
        if record_pos_load or record_pos_drop:
            mb_metas = [disp_a[2], disp_b[2]]
            mb_toks = normed_a.numel() // normed_a.shape[-1]
            if record_pos_load:
                layer_stats.append(
                    routed.ep_load_stats_from_metadata(mb_metas, mb_toks)
                )
            if record_pos_drop:
                layer_drop_stats.append(
                    routed.ep_drop_stats_from_metadata(mb_metas, mb_toks)
                )
        _clear_ep_dispatcher_drop_refs(routed)
        pending_b = (routed, None, routed_out_b, disp_b[2], normed_b, base_b)

    if pending_b is not None:
        (
            prev_routed,
            prev_h_b0,
            prev_routed_out_b,
            prev_meta_b,
            prev_normed_b,
            prev_base_b,
        ) = pending_b
        if plan.pure_sc_tc:
            comb_b = prev_routed.ep_combine_rs_stage(
                prev_routed_out_b, prev_normed_b
            )
        else:
            comb_b = prev_routed.ep_combine_stage(
                prev_routed_out_b, prev_meta_b, prev_normed_b
            )
        h_b_tail = prev_base_b + comb_b.reshape_as(prev_base_b)
        h_b = (
            torch.cat([prev_h_b0, h_b_tail], dim=0)
            if prev_h_b0 is not None
            else h_b_tail
        )
    merged = _merge_microbatches(h_a, h_b, seq_len)
    if collect_load_stats and collect_drop_stats:
        return merged, torch.stack(layer_stats), torch.stack(layer_drop_stats)
    if collect_load_stats:
        return merged, torch.stack(layer_stats)
    if collect_drop_stats:
        return merged, torch.stack(layer_drop_stats)
    return merged


def _run_pure_sc_tc_stages_2_to_4(
    template: nn.Module,
    layer_params: dict[str, torch.Tensor],
    routed: nn.Module,
    experts_params: dict[str, torch.Tensor] | None,
    plan: _MoePipelinePlan,
    base_a: torch.Tensor,
    normed_a: torch.Tensor,
    scores_a: torch.Tensor,
    ids_a: torch.Tensor,
    h_b: torch.Tensor,
    args_b: list[Any],
    kwargs_b: dict[str, Any],
    *,
    metadata_out: list[Any] | None = None,
    require_plain_partial: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-SC || pure-TC Stages 2-4 shared by unrolled and cross-layer scan.

    Returns ``(h_a_next, partial_b, base_b, normed_b)``.
    """
    # Stage 2: MB0 pure-SC Dispatch AG || MB1 Attn + Router + Shared.
    x_all_a, scores_all_a, ids_all_a = routed.ep_dispatch_ag_stage(
        normed_a, scores_a, ids_a
    )
    base_b, normed_b, scores_b, ids_b, _counts_b = _run_attn_route_intercept(
        template, layer_params, routed, h_b, args_b, kwargs_b
    )
    if plan.barriers > 0:
        x_all_a, scores_all_a, normed_b = _pipeline_barrier_tie_dispatch(
            plan.barriers, x_all_a, scores_all_a, normed_b
        )

    # Stage 3: MB1 pure-SC Dispatch AG || MB0 pure-TC (routing+gather+GMM+reduce).
    stage_meta_kwargs = (
        {"metadata_out": metadata_out} if metadata_out is not None else {}
    )
    x_all_b, scores_all_b, ids_all_b = routed.ep_dispatch_ag_stage(
        normed_b, scores_b, ids_b
    )
    partial_a = routed.ep_gather_experts_reduce_stage(
        x_all_a,
        scores_all_a,
        ids_all_a,
        normed_a,
        experts_params=experts_params,
        **stage_meta_kwargs,
    )
    if require_plain_partial and (
        partial_a is None or isinstance(partial_a, tuple)
    ):
        raise ValueError(
            "compile.scan_moe_cross_layer requires a plain tensor partial from "
            "ep_gather_experts_reduce_stage (got None or tuple carrier)."
        )
    if plan.barriers > 0:
        x_all_b, scores_all_b, partial_a = _pipeline_barrier_tie_dispatch(
            plan.barriers, x_all_b, scores_all_b, partial_a
        )

    # Stage 4: MB0 pure-SC Combine RS || MB1 pure-TC (routing+gather+GMM+reduce).
    comb_a = routed.ep_combine_rs_stage(partial_a, normed_a)
    h_a_next = base_a + comb_a.reshape_as(base_a)
    partial_b = routed.ep_gather_experts_reduce_stage(
        x_all_b,
        scores_all_b,
        ids_all_b,
        normed_b,
        experts_params=experts_params,
        **stage_meta_kwargs,
    )
    if require_plain_partial and (
        partial_b is None or isinstance(partial_b, tuple)
    ):
        raise ValueError(
            "compile.scan_moe_cross_layer requires a plain tensor partial_b "
            "from ep_gather_experts_reduce_stage (got None or tuple carrier)."
        )
    if plan.barriers > 0:
        h_a_next, partial_b = _pipeline_barrier_tie(
            plan.barriers, h_a_next, partial_b
        )
    return h_a_next, partial_b, base_b, normed_b


def _run_moe_cross_layer_step(
    carry: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    args_a: list[Any],
    args_b: list[Any],
    kwargs_a: dict[str, Any],
    kwargs_b: dict[str, Any],
    template: nn.Module,
    layer_params: dict[str, torch.Tensor],
    plan: _MoePipelinePlan,
    *,
    collect_drop_stats: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
):
    """One pure-SC/TC scan step carrying MB1's combine RS into the next layer.

    Carry layout: ``(h_a, prev_partial_b, prev_base_b)``.
    Stage 1 overlaps the previous layer's MB1 combine reduce-scatter with the
    current layer's MB0 attention/router/shared block, then tags ``h_b`` with
    ``LAYER_OUTPUT`` so backward starts MB1 from the saved ``h_b`` (offloaded
    to host) rather than saving ``prev_partial_b`` / ``prev_base_b`` in HBM.
    """
    h_a, prev_partial_b, prev_base_b = carry
    routed_prefix, routed = plan.routed_specs[0]
    experts_params = _inner_experts_params_for(layer_params, routed_prefix)

    # Stage 1: prev layer MB1 Combine RS || current layer MB0 Attn+Router+Shared.
    prev_base_2d = prev_base_b.reshape(-1, prev_base_b.shape[-1])
    comb_b = routed.ep_combine_rs_stage(prev_partial_b, prev_base_2d)
    h_b = prev_base_b + comb_b.reshape_as(prev_base_b)
    with annotate_region(LAYER_OUTPUT):
        h_b = h_b.clone()
    base_a, normed_a, scores_a, ids_a, _counts_a = _run_attn_route_intercept(
        template, layer_params, routed, h_a, args_a, kwargs_a
    )
    if plan.barriers > 0:
        h_b, normed_a = _pipeline_barrier_tie(plan.barriers, h_b, normed_a)

    metas_sc_tc: list[Any] | None = [] if collect_drop_stats else None
    h_a_next, partial_b, base_b, _normed_b = _run_pure_sc_tc_stages_2_to_4(
        template,
        layer_params,
        routed,
        experts_params,
        plan,
        base_a,
        normed_a,
        scores_a,
        ids_a,
        h_b,
        args_b,
        kwargs_b,
        metadata_out=metas_sc_tc,
        require_plain_partial=True,
    )
    row_drop_stats = None
    if metas_sc_tc is not None:
        chunk_toks = normed_a.numel() // normed_a.shape[-1]
        row_drop_stats = routed.ep_drop_stats_from_metadata(
            metas_sc_tc, chunk_toks
        )
    _clear_ep_dispatcher_drop_refs(routed)
    if (
        partial_b.shape != prev_partial_b.shape
        or partial_b.dtype != prev_partial_b.dtype
    ):
        raise ValueError(
            "compile.scan_moe_cross_layer carry shape/dtype mismatch: "
            f"expected ({tuple(prev_partial_b.shape)}, {prev_partial_b.dtype}), "
            f"got ({tuple(partial_b.shape)}, {partial_b.dtype})"
        )
    next_carry = (h_a_next, partial_b, base_b)
    if collect_drop_stats:
        assert row_drop_stats is not None
        return next_carry, row_drop_stats
    return next_carry


__all__ = [
    "check_layers_are_stackable",
    "find_layer_period",
    "LayerStack",
    "StackedLayers",
    "EXPERT_STACK_ATTR",
    "shard_expert_stacks",
    "STACK_ATTR",
    "with_tpu_stacked_layers",
]


# Where the stacks' own module hangs off the model -- see `LayerStackHolder`.
STACK_ATTR = "layer_stacks"
# Routed-expert stacks go on a second holder, so they can be sharded on the
# expert meshes (EP, edp_shard) while everything else stays on the dense FSDP mesh:
# SimpleFSDP shards a module on one mesh. See `shard_expert_stacks`.
EXPERT_STACK_ATTR = "layer_expert_stacks"
_EXPERT_STACK_PREFIX = "moe.routed_experts."


class _GradToNextLayerRow(torch.autograd.Function):
    """``stack`` itself, with each row's gradient moved to the next layer's row.

    With a deferred reduction, backward scan step i reduce-scatters layer
    i+1's gradient into row i (see ``LayerStack._defer_grad_reduce``), so this
    shifts the incoming gradient one row on. The last row holds layer 0's
    gradient, reduced after the loop, and wraps to row 0.
    """

    @staticmethod
    def forward(ctx, stack):
        del ctx
        return stack.view_as(stack)

    @staticmethod
    def backward(ctx, grad):
        return torch.roll(grad, shifts=1, dims=0)


def _is_expert_stack(name: str) -> bool:
    """Whether per-layer parameter ``name`` is a routed-expert weight."""
    return name.startswith(_EXPERT_STACK_PREFIX)


# An MoE's load-balancing state, relative to the MoE: the bias (`MoE.__init__`)
# steers this layer's routing, and the router's counter
# (`TokenChoiceTopKRouter.__init__`) collects this layer's routing for the
# optimizer pre-hook that updates the bias. Each layer keeps its own; see
# `LayerStack.run`.
_BALANCER_BUFFERS = ("expert_bias_E", "router.tokens_per_expert_E")


def _balanced_moes(layer: nn.Module) -> list[str]:
    """Paths of the MoEs in ``layer`` with load balancing on, e.g. ``["moe"]``."""
    return [
        path
        for path, m in layer.named_modules()
        if isinstance(m, MoE) and m.load_balance_coeff is not None
    ]


# The y keys of a scan row's EP load/drop stats when the row returns a dict
# (no clash with balancer buffer names). Drop stats are always keyed in a dict
# so drop-only and load-only modes cannot be confused.
_EP_LOAD_STATS_Y = "_ep_load_stats"
_EP_DROP_STATS_Y = "_ep_drop_stats"


def _scan_row_y(
    out: torch.Tensor,
    counts: dict[str, torch.Tensor],
    row_stats: torch.Tensor | None,
    row_drop_stats: torch.Tensor | None = None,
):
    """A scan row's y: its balancer counts and/or EP load/drop stats, or scalar.

    Preserves the bare load-stats tensor when only load stats are present and
    the scalar when nothing is on; always uses a keyed dict when drop stats are
    present.
    """
    if row_drop_stats is None:
        if row_stats is None:
            return counts or out.new_zeros(())
        if not counts:
            return row_stats
        return {**counts, _EP_LOAD_STATS_Y: row_stats}
    result = dict(counts)
    if row_stats is not None:
        result[_EP_LOAD_STATS_Y] = row_stats
    result[_EP_DROP_STATS_Y] = row_drop_stats
    return result


def _split_scan_ys_full(
    ys,
    has_load_stats: bool,
    has_drop_stats: bool = False,
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
    """Splits stacked ``_scan_row_y`` outputs into (counts, load, drop)."""
    if not has_load_stats and not has_drop_stats:
        return (ys if isinstance(ys, dict) else {}), None, None
    if isinstance(ys, dict):
        counts = dict(ys)
        load_ys = counts.pop(_EP_LOAD_STATS_Y) if has_load_stats else None
        drop_ys = counts.pop(_EP_DROP_STATS_Y) if has_drop_stats else None
        return counts, load_ys, drop_ys
    if has_drop_stats:
        raise RuntimeError(
            "expected dict scan y carrying _ep_drop_stats, got bare tensor"
        )
    return {}, ys, None


def _split_scan_ys(
    ys, has_load_stats: bool
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
    """Splits stacked ``_scan_row_y`` outputs into (counts, load stats)."""
    counts, load_ys, _ = _split_scan_ys_full(ys, has_load_stats, False)
    return counts, load_ys


# `register_parameter` rejects names with a dot in them, so a per-layer FQN like
# `attention.wq.weight` can't be used as a stack's name as-is. The mangled name
# never leaves this module: the state-dict hooks below emit the real FQNs.
def _mangle(name: str) -> str:
    return name.replace(".", "__")


def _layer_spec(layer: nn.Module) -> dict[str, tuple]:
    named = [*layer.named_parameters(), *layer.named_buffers()]
    return {n: (tuple(t.shape), t.dtype, t.requires_grad) for n, t in named}


def find_layer_period(layers: nn.ModuleDict) -> int:
    """The smallest ``p`` such that layer ``i`` matches layer ``i % p`` in shape.

    1 for homogeneous layers. A hybrid model that repeats a block of different
    layers (Qwen3.5/3.8: three GatedDeltaNet layers and one attention layer)
    stacks each position of that block separately and scans over the blocks.
    Returns ``len(layers)`` when no shorter repeating period fits.
    """
    specs = [_layer_spec(layer) for layer in layers.values()]
    n = len(specs)
    for period in range(1, n + 1):
        if n % period == 0 and all(
            specs[i] == specs[i % period] for i in range(n)
        ):
            return period
    return n


def check_layers_are_stackable(layers: nn.ModuleDict, period: int = 1) -> None:
    """Every layer must match its period template, or they cannot share a stack.

    Parameters become rows of one tensor, so they have to agree on name, shape,
    dtype and ``requires_grad``. Dtype matters because the stack is allocated
    from the first layer at each position of the period, so a layer with a
    different dtype would be silently cast into it.

    Buffers aren't stacked at all -- every layer runs with its position's
    template -- so they have to agree on *value* too, not just shape. The
    exception is an MoE's load-balancing state, which ``LayerStack.run``
    passes per layer.

    ``layers`` is all of ``model.layers``, or one segment of it (see
    ``segment_lengths`` in :func:`with_tpu_stacked_layers`), so the first layer
    is not always ``layers["0"]``. Errors name layers by their key.

    Raises:
        ValueError: if any layer differs from its period template.
    """
    items = list(layers.items())
    specs = [_layer_spec(layer) for _, layer in items]
    buffers = [dict(layer.named_buffers()) for _, layer in items]
    for i, (key, layer) in enumerate(items):
        # Layer `i` shares a stack with position `i % period`'s first layer.
        first_idx = i % period
        first_key = items[first_idx][0]
        template, first_buffers = specs[first_idx], buffers[first_idx]
        # `LayerStack.run` passes each layer its own balancer buffers only for
        # period 1; `_run_periodic` would run every layer with its position
        # template's.
        if period > 1 and _balanced_moes(layer):
            raise ValueError(
                f"layer {key} holds an MoE with load balancing on, and stacking "
                "supports MoE load balancing only for homogeneous layers, not "
                "a period > 1 "
                "(https://github.com/google-pytorch/torchtitan/issues/22); "
                "drop --compile.use-scan-layers, or set "
                "load_balance_coeff to None."
            )
        # A logged DeepSeek-V3.2 `IndexerLoss` adds its value to its
        # `instance_acc` buffer in the forward (`AuxLoss.inject`), and a scan
        # body cannot write a tensor it closed over. Imported here so this
        # generic module does not load the V3.2 model.
        from torchtitan.experiments.tpu.deepseek_v32.model import IndexerLoss

        logging_indexer_losses = sorted(
            {
                type(m).__name__
                for m in layer.modules()
                if isinstance(m, IndexerLoss) and "instance_acc" in m._buffers
            }
        )
        if logging_indexer_losses:
            raise ValueError(
                f"layer {key} holds {logging_indexer_losses}, which log their "
                "value by writing a buffer in the forward, and a scan body "
                "cannot write a buffer. Drop --compile.use-scan-layers, or "
                "stop logging the loss (IndexerLoss.Config(log_metric=False)) "
                "or turn it off (indexer_loss=None)."
            )
        got = specs[i]
        if got != template:
            # key=str: torch.dtype is not orderable.
            differences = sorted(set(template.items()) ^ set(got.items()), key=str)
        else:
            # Skip meta: nothing to compare, and refusing there would reject
            # every real model. Skip the balancer's buffers: they are meant to
            # differ, and each layer runs with its own.
            per_layer = {
                f"{path}.{b}"
                for path in _balanced_moes(layer)
                for b in _BALANCER_BUFFERS
            }
            differences = [
                f"buffer {n} holds different values"
                for n, b in layer.named_buffers()
                if n not in per_layer
                and not (b.is_meta or first_buffers[n].is_meta)
                and not torch.equal(first_buffers[n], b)
            ]
        if differences:
            raise ValueError(
                f"layer {key} does not match layer {first_key}, so their weights "
                f"cannot share a stack: {differences}. Stacking needs identical "
                "layers or at least two repeats of the period; for runs of "
                "different layers, set scan_segment_lengths "
                "(https://github.com/google-pytorch/torchtitan/issues/24)."
            )


def _shard_dim(param: torch.Tensor, degree: int) -> int:
    """Which axis of one stack `degree` ranks should split it on."""
    # Dim 0 is the scan axis; sharding it would split one layer across ranks.
    if param.ndim < 2:
        # A stack is [n_layers, *weight.shape], so this needs a 0-D weight.
        raise ValueError(
            f"cannot shard a {param.ndim}-D stack; dim 0 is the scan axis"
        )
    # Outermost first: it leaves the minor axis whole, so the body's all-gather
    # stays a contiguous copy, and it picks the same axis the unrolled path
    # would. Preferring the *widest* divisible axis instead would send w2_EFD to
    # dim 3 while w1_EDF goes to dim 2, which no other lane does.
    # For 3-D stacks (2-D per-layer weights `[n_layers, rows, cols]`), prefer an
    # axis whose per-rank shard is a multiple of 8 (the TPU MXU row tile) so
    # `scan_fsdp` does not need `_fold_rows` reshapes around collectives, unless
    # `dim 1` has one entry per rank (`num_experts == degree` on a router).
    if param.ndim == 3 and param.shape[1] != degree:
        for d in range(1, param.ndim):
            if param.shape[d] % (degree * 8) == 0:
                return d
    for d in range(1, param.ndim):
        if param.shape[d] % degree == 0:
            return d
    # Nothing divides: the widest axis. `data_parallel` replicates it if it is
    # narrower than the mesh, and `plan_stacked_gathers` refuses it if not.
    return max(range(1, param.ndim), key=lambda d: param.shape[d])


class LayerStackHolder(Module):
    """``model.layer_stacks``: the stacks, and nothing else.

    The stacks live in the model tree so they count as ordinary parameters:
    found by ``model.parameters()``, sharded by FSDP, seen by the optimizer,
    written to the checkpoint.

    A ``Module`` rather than a bare ``nn.Module``, because the model stacks
    itself in its own ``__init__`` and so the holder is already in the tree when
    ``verify_module_protocol`` walks it.

    Put nothing else in here: SimpleFSDP skips a module once it has sharded it,
    so anything else parked here would silently go unsharded.
    """

    # Dim 1 for every stack, until someone calls `plan_shard_dims` with the mesh
    # width and replaces this with an axis per stack (`None` = replicate).
    _fsdp_shard_dim: int | dict[str, int | None] = 1

    def __init__(self, *, replicate_1d_params: bool = False):
        super().__init__()
        self.replicate_1d_params = replicate_1d_params
        # Original per-layer shape of each stack that `flatten_for` flattened,
        # keyed by parameter name. Stacks not listed here are stored unchanged.
        self.layer_shapes: dict[str, torch.Size] = {}
        # Meshes used to view one layer of a flattened stack in its original
        # shape, keyed by (FSDP mesh, size of the first per-layer axis).
        self.split_meshes: dict[tuple[DeviceMesh, int], DeviceMesh] = {}

    def flatten_for(self, degree: int) -> dict[str, torch.Size]:
        """Flattens axes 1 and 2 of stacks that can't be sharded evenly on axis 1.

        FSDP shards a stack ``[L, A, B, ...]`` on axis 1 when ``degree`` divides
        ``A``, and the scan body then all-gathers each layer along its leading
        axis without a transpose. Otherwise ``_shard_dim`` picks an inner axis,
        and every gather and reduce-scatter in the body needs a transpose.
        Storing the stack as ``[L, A*B, ...]`` makes axis 1 divisible again at
        no cost, because the data is already contiguous.

        A stack is flattened only when ``degree`` is a multiple of ``A`` and each
        rank's shard stays within one index of ``A``, so that one layer can
        still be viewed as ``[A, B, ...]`` (see ``as_layer_shape``).

        This replaces the flattened parameters, so call it before sharding, while
        the stacks are plain tensors and nothing else references them. Calling
        it again with the same ``degree`` is a no-op.

        Args:
          degree: Number of ranks FSDP shards each stack across.

        Returns:
          A copy of ``layer_shapes``.
        """

        # Flatten `[L, dim1_len, dim2_len, ...]` only if each rank's shard of the
        # flattened axis stays inside one entry of axis 1. Otherwise a layer
        # can't be viewed in its original shape without a copy (see
        # `as_layer_shape`).
        def can_flatten(dim1_len: int, dim2_len: int) -> bool:
            if dim1_len % degree == 0:  # Axis 1 already shards evenly.
                return False
            ranks_per_entry, rem = divmod(degree, dim1_len)
            return rem == 0 and dim2_len % ranks_per_entry == 0

        for name, param in list(self._parameters.items()):
            if isinstance(param, DTensor):
                # Already distributed by another parallelism (e.g. expert
                # stacks sharded over (efsdp, ep) before dense FSDP planning);
                # flattening would need a redistribute, so leave it as is.
                continue
            # Flattened by an earlier call (`layer_shapes` is only set below).
            if name in self.layer_shapes:
                if not can_flatten(*self.layer_shapes[name][:2]):
                    raise ValueError(
                        f"{name} is already flattened to {list(param.shape)}, "
                        f"which doesn't fit {degree} ranks"
                    )
                continue
            # 2-D stacks (e.g. norm weights `[L, dim]`) have no axis 2 to merge.
            if (
                param is None
                or param.dim() < 3
                or not can_flatten(*param.shape[1:3])
            ):
                continue
            logger.info(
                "Flattening %s from %s to %s to shard it over %d ranks",
                name,
                list(param.shape),
                [param.shape[0], param.shape[1] * param.shape[2], *param.shape[3:]],
                degree,
            )
            self.layer_shapes[name] = param.shape[1:]
            # `view`, not `flatten`: on a non-contiguous stack `flatten`
            # silently copies, and the new parameter would no longer share
            # storage with the old one. `view` raises instead.
            self._parameters[name] = nn.Parameter(
                param.detach().view(
                    param.shape[0], param.shape[1] * param.shape[2], *param.shape[3:]
                ),
                requires_grad=param.requires_grad,
            )
        return dict(self.layer_shapes)

    def plan_shard_dims(
        self, degree: int, *, replicate_1d_params: bool | None = None
    ) -> dict[str, int | None]:
        """Returns the axis ``apply_simple_fsdp`` shards each stack on.

        Read-only. The result reflects the stacks as currently stored, so call
        ``flatten_for`` first. Covers every stack, so a missing key downstream
        is a bug, not a default. When ``replicate_1d_params`` is enabled,
        unflattened 2-D stacks (i.e. stacked 1-D per-layer params like RMSNorm
        weights) return ``None`` so SimpleFSDP keeps them ``Replicate()``;
        flattened 2-D/3-D stacks (e.g. router gates) are in ``self.layer_shapes``
        and stay sharded on dim 1.
        """
        use_replicate_1d = (
            self.replicate_1d_params
            if replicate_1d_params is None
            else replicate_1d_params
        )
        plan: dict[str, int | None] = {}
        replicated: list[str] = []
        for name, param in self._parameters.items():
            if param is None:
                continue
            if name in self.layer_shapes:
                plan[name] = 1
            elif use_replicate_1d and param.ndim == 2:
                plan[name] = None
                replicated.append(name)
            else:
                plan[name] = _shard_dim(param, degree)
        if replicated:
            logger.info(
                "Replicating %d stacked 1D parameter(s) across FSDP ranks: %s",
                len(replicated),
                replicated,
            )
        return plan

    @staticmethod
    def _is_ep_sharded_dtensor(tensor: object) -> bool:
        """True when ``tensor`` is a DTensor sharded on a trailing ``ep`` axis."""
        if not isinstance(tensor, DTensor):
            return False
        mesh = tensor.device_mesh
        return (
            mesh.ndim >= 2
            and mesh.mesh_dim_names is not None
            and mesh.mesh_dim_names[-1] == "ep"
            and isinstance(tensor.placements[-1], Shard)
        )

    def build_split_meshes(self) -> None:
        """Creates the meshes ``as_layer_shape`` uses.

        For each flattened stack, splits the shard axis of its FSDP mesh into
        ``(A, ranks // A)`` (or ``(A // ep, efsdp // (A // ep))`` for EP stacks
        on ``(..., efsdp, ep)``). This creates process groups, so all ranks must
        call it at the same point; call it right after ``apply_simple_fsdp``.
        """
        for name, shape in self.layer_shapes.items():
            param = self._parameters.get(name)
            if not isinstance(param, DTensor):
                continue
            mesh, dim1_len = param.device_mesh, shape[0]
            if (mesh, dim1_len) in self.split_meshes:
                continue
            if self._is_ep_sharded_dtensor(param):
                ep_size = mesh.size(mesh.ndim - 1)
                fsdp_axis = mesh.ndim - 2
                local_dim1_len = dim1_len // ep_size
                ranks_per_entry = mesh.size(fsdp_axis) // local_dim1_len
                assert mesh.mesh_dim_names is not None
                axis = mesh.mesh_dim_names[fsdp_axis]
                base = f"{axis}_{local_dim1_len}x{ranks_per_entry}"
                # pylint: disable-next=protected-access
                self.split_meshes[(mesh, dim1_len)] = mesh._unflatten(
                    fsdp_axis,
                    (local_dim1_len, ranks_per_entry),
                    (f"{base}_outer", f"{base}_inner"),
                )
            else:
                ranks_per_entry = mesh.size(mesh.ndim - 1) // dim1_len
                axis = (mesh.mesh_dim_names or ("dp",))[-1]
                base = f"{axis}_{dim1_len}x{ranks_per_entry}"
                # pylint: disable-next=protected-access
                self.split_meshes[(mesh, dim1_len)] = mesh._unflatten(
                    mesh.ndim - 1,
                    (dim1_len, ranks_per_entry),
                    (f"{base}_outer", f"{base}_inner"),
                )

    def as_layer_shape(self, name: str, layer: torch.Tensor) -> torch.Tensor:
        """Returns ``layer``, one layer of stack ``name``, in its original shape.

        Returns ``layer`` unchanged if the stack wasn't flattened. Otherwise the
        result is a view, so writes to it update the stack. Used by weight
        initialization and the state-dict hooks; the scan body reshapes plain
        tensors instead (see ``LayerStack.run``).

        A sharded layer is an ``[A*B, ...]`` DTensor with ``Shard(0)`` (or
        ``(_StridedShard(0, split_factor=ep), Shard(0))`` on ``(..., efsdp, ep)``).
        When ``A`` is smaller than the mesh, splitting the FSDP shard axis into
        ``(A_local, ranks_per_entry)`` describes the same local data without a
        ``redistribute`` copy.
        """
        shape = self.layer_shapes.get(name)
        if shape is None:
            return layer
        if not isinstance(layer, DTensor):
            return layer.view(shape)
        mesh, (dim1_len, dim2_len) = layer.device_mesh, shape[:2]
        if self._is_ep_sharded_dtensor(layer):
            *outer, efsdp_p, ep_p = layer.placements
            ep_size = mesh.size(mesh.ndim - 1)
            efsdp_size = mesh.size(mesh.ndim - 2)
            if (
                ep_p != Shard(0)
                or not isinstance(efsdp_p, _StridedShard)
                or efsdp_p.dim != 0
                or efsdp_p.split_factor != ep_size
            ):
                raise ValueError(
                    "expected (_StridedShard(0, split_factor=ep), Shard(0)) on "
                    f"(efsdp, ep), got {layer.placements}"
                )
            if dim1_len % ep_size:
                raise ValueError(
                    f"ep={ep_size} does not divide dim1={dim1_len} of {list(shape)}"
                )
            local_dim1_len = dim1_len // ep_size
            ranks_per_entry = efsdp_size // local_dim1_len
            if efsdp_size % local_dim1_len or dim2_len % ranks_per_entry:
                raise ValueError(
                    f"efsdp={efsdp_size} x ep={ep_size} don't split "
                    f"{list(shape)} by whole entries"
                )
            if (mesh, dim1_len) not in self.split_meshes:
                raise RuntimeError(
                    f"no split mesh for {name}; call build_split_meshes() on every "
                    "rank right after apply_simple_fsdp"
                )
            return DTensor.from_local(
                layer.to_local().view(1, dim2_len // ranks_per_entry, *shape[2:]),
                self.split_meshes[(mesh, dim1_len)],
                (*outer, _StridedShard(0, split_factor=ep_size), Shard(1), Shard(0)),
                run_check=False,
                shape=shape,
                stride=torch.empty(shape, device="meta").stride(),
            )
        # SimpleFSDP shards on the last mesh axis. Earlier axes, such as HSDP's
        # replicate axis, are kept as they are.
        *outer, last = layer.placements
        if last != Shard(0):
            raise ValueError(
                f"expected SimpleFSDP's Shard(0) on the last mesh axis, got "
                f"{layer.placements}"
            )
        ranks = mesh.size(mesh.ndim - 1)
        ranks_per_entry = ranks // dim1_len
        if ranks % dim1_len or dim2_len % ranks_per_entry:
            raise ValueError(
                f"{ranks} ranks don't split {list(shape)} by whole entries"
            )
        if (mesh, dim1_len) not in self.split_meshes:
            # Not built lazily here: that creates process groups, and only the
            # ranks that reach this line would join them, so the job hangs.
            raise RuntimeError(
                f"no split mesh for {name}; call build_split_meshes() on every "
                "rank right after apply_simple_fsdp"
            )
        return DTensor.from_local(
            layer.to_local().view(1, dim2_len // ranks_per_entry, *shape[2:]),
            self.split_meshes[(mesh, dim1_len)],
            (*outer, Shard(0), Shard(1)),
            run_check=False,
            shape=shape,
            stride=torch.empty(shape, device="meta").stride(),
        )


class StackedLayers(TpuLayerLoop):
    """``model.layers``, running its layers out of the stacks.

    A ``TpuLayerLoop`` runs its own layers, so swapping the container is all it
    takes to change how they run: as ``n_layers`` ``functional_call``s, or as
    one ``scan`` over the stacks. Either way the layer modules inside are the
    same objects as before, so their parameters, FQNs and SimpleFSDP
    parametrizations are untouched.

    Usually there is one stack. A model whose layers come in runs of different
    shapes has one per run, in layer order, each its own ``scan``.
    """

    def __init__(
        self,
        layers: nn.ModuleDict,
        stacks: "list[LayerStack]",
        *,
        use_scan: bool,
        save_regions: tuple[str, ...] = (),
        deferred_grad_reduce: tuple[str, ...] = (),
        cross_layer_moe_carry: bool = False,
        replicate_1d_params: bool = False,
    ):
        super().__init__(layers)
        self.stacks = stacks
        self.use_scan = use_scan
        self.save_regions = save_regions
        self.deferred_grad_reduce = deferred_grad_reduce
        self.cross_layer_moe_carry = cross_layer_moe_carry
        self.replicate_1d_params = replicate_1d_params

    def forward(self, h: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        multi_stack = len(self.stacks) > 1
        all_saved: set[str] | None = set() if multi_stack else None
        for stack in self.stacks:
            h = stack.run(
                h,
                *args,
                use_scan=self.use_scan,
                save_regions=self.save_regions,
                deferred_grad_reduce=self.deferred_grad_reduce,
                require_all_save_regions=not multi_stack,
                saved_regions_out=all_saved,
                cross_layer_moe_carry=self.cross_layer_moe_carry,
                replicate_1d_params=self.replicate_1d_params,
                **kwargs,
            )
        if (
            multi_stack
            and self.use_scan
            and self.save_regions
            and torch.is_grad_enabled()
            and _torch_has_scan_sac_fixes()
        ):
            assert all_saved is not None
            _validate_saved_regions(
                self.save_regions, all_saved, scope="any scan segment"
            )
        return h


@contextlib.contextmanager
def _scan_spmd_mesh_window():
    """Enter the EP sparse mesh once, around the ``scan`` rather than inside it.

    The EP dispatcher and routed experts enter the sparse mesh in every layer
    (``maybe_set_sparse_mesh`` -> ``set_current_spmd_mesh``), which pushes onto
    a module-level stack. A ``scan`` body is traced by Dynamo and may not
    mutate state from outside it ("Unsafe side effect"). For the duration of
    the scan, ``set_current_spmd_mesh`` is a no-op when the mesh it is asked
    for is already current, and the window enters the sparse mesh first, so
    the regions inside the body change nothing. A no-op without EP (no sparse
    mesh). Process-global, hence a window that closes when the scan returns.
    """
    # pylint: disable-next=g-import-not-at-top
    from torchtitan.distributed import spmd_types

    original = spmd_types.set_current_spmd_mesh

    @contextlib.contextmanager
    def reentrant(mesh):
        stack = spmd_types._spmd_mesh_stack()  # pylint: disable=protected-access
        if mesh is not None and stack and stack[-1] is mesh:
            yield
            return
        with original(mesh):
            yield

    spmd_types.set_current_spmd_mesh = reentrant
    try:
        with spmd_types.maybe_set_sparse_mesh():
            yield
    finally:
        spmd_types.set_current_spmd_mesh = original


class LayerStack:
    """Owns the stacks, and switches the model between the two layouts.

    ``unrolled`` is the only method called from outside, by ``init_states`` and
    the state-dict hooks. ``_apply_stacked_layers`` below drives the rest, in the
    one order that works. Each step asserts what has already run, so getting the
    order wrong fails loudly.
    """

    def __init__(
        self,
        layers: nn.ModuleDict,
        holder: LayerStackHolder,
        expert_holder: LayerStackHolder | None = None,
        moe_pipeline: int = 0,
        moe_pipeline_barriers: int = 0,
    ):
        # All of `model.layers`, or one segment of it, keyed as in the model.
        self.layers = layers
        # The `LayerStackHolder` the stacks are registered on, and the one the
        # routed-expert stacks go on (see `EXPERT_STACK_ATTR`).
        self.holder = holder
        self.expert_holder = expert_holder
        # `compile.scan_moe_pipeline` and `compile.scan_moe_pipeline_barriers`;
        # see `_prepare_moe_pipeline`.
        self.moe_pipeline = moe_pipeline
        self.moe_pipeline_barriers = moe_pipeline_barriers
        self.n_layers = len(layers)
        # Per-layer parameter FQNs relative to a layer, e.g. "attention.wq.weight"
        # (of position 0 when the layers repeat with a period > 1).
        self.names: list[str] = []
        # Layers repeat with this period (1: homogeneous). Layer `i` is row
        # `i // period` of its position `i % period`'s stacks.
        self.period = 1
        # (position, per-layer FQN, stack key) for every stack.
        self.entries: list[tuple[int, str, str]] = []
        # Paths of the MoEs with load balancing on, relative to a layer, e.g.
        # ["moe"]. Their buffers are passed per layer; see `run`.
        self.balanced_moes: list[str] = []
        # What has already run, so a caller can't reorder the steps.
        self._unregistered = False
        self._views_attached = False
        # Where the stacks wait while the views stand in for them, inside
        # `unrolled()`, and the views themselves, to check nothing swapped them.
        self._hidden: list[tuple[LayerStackHolder, dict[str, nn.Parameter]]] = []
        self._views: dict[tuple[int, int, str], nn.Parameter] = {}
        # The DTensor attributes each stack is sharded with, saved because the
        # scan body only ever sees plain tensors. Filled on the first scan, not
        # here; see `scan_fsdp`.
        self.fsdp_plan: dict[str, ScanFSDPSpec] = {}
        # Latest forward's per-layer EP load/drop stats, populated by `run()`
        # when template layers enable `collect_ep_load_stats` /
        # `collect_ep_drop_stats`.
        self._last_ep_load_stats_L2: torch.Tensor | None = None
        self._last_ep_drop_stats_L2: torch.Tensor | None = None
        self._last_ep_overflow_L: torch.Tensor | None = None
        self._last_ep_received_L: torch.Tensor | None = None

    def has_recording_ep_load_stats(self) -> bool:
        """Whether any template layer in this stack records EP load stats."""
        templates = list(self.layers.values())[: self.period]
        return any(_ep_load_stat_paths(t) for t in templates)

    def has_recording_ep_drop_stats(self) -> bool:
        """Whether any template layer in this stack records EP drop stats."""
        templates = list(self.layers.values())[: self.period]
        return any(_ep_drop_stat_paths(t) for t in templates)

    def has_recording_ep_overflow_stats(self) -> bool:
        """Whether any template layer records chunked-overflow EP drop stats."""
        templates = list(self.layers.values())[: self.period]
        return any(
            is_chunked
            for t in templates
            for is_chunked in _ep_drop_overflow_mask(t)
        )

    def _store_ep_drop_stats(
        self, drop_ys: torch.Tensor, overflow_mask: list[bool]
    ) -> None:
        drop_i32 = drop_ys.to(torch.int32)
        flat = drop_i32.reshape(-1, 4)
        self._last_ep_drop_stats_L2 = flat[:, :2]
        self._last_ep_received_L = flat[:, 3]
        if overflow_mask and all(overflow_mask):
            self._last_ep_overflow_L = flat[:, 2]
        elif any(overflow_mask):
            per_row = drop_i32.reshape(self.n_rows, len(overflow_mask), 4)
            idx = [i for i, is_chunked in enumerate(overflow_mask) if is_chunked]
            self._last_ep_overflow_L = per_row[:, idx, 2].reshape(-1)
        else:
            self._last_ep_overflow_L = None

    def _key(self, position: int, name: str) -> str:
        """Stack name of per-layer parameter ``name`` at ``position``."""
        if self.period == 1:
            return _mangle(name)
        return f"p{position}__{_mangle(name)}"

    @property
    def n_rows(self) -> int:
        return self.n_layers // self.period

    def _period_slots(self) -> Iterator[tuple[int, int, str, nn.Module, str]]:
        """Every per-layer parameter, as (row, position, FQN, module, attribute)."""
        position_names: dict[int, list[str]] = {}
        for position, name, _ in self.entries:
            position_names.setdefault(position, []).append(name)
        for i, layer in enumerate(self.layers.values()):
            position = i % self.period
            for name in position_names[position]:
                *path, attr = name.split(".")
                mod = layer
                for part in path:
                    mod = getattr(mod, part)
                yield i // self.period, position, name, mod, attr

    @property
    def template(self) -> nn.Module:
        """The first layer's module, which runs every row (see ``run``)."""
        return next(iter(self.layers.values()))

    def holders(self) -> list[LayerStackHolder]:
        """The holders that own stacks: the dense one, then the expert one."""
        return [
            h for h in (self.holder, self.expert_holder)
            if h is not None and (h is self.holder or h._parameters)
        ]

    def holder_of(self, name: str) -> LayerStackHolder:
        """The holder that owns the stack of per-layer parameter ``name``."""
        if self.expert_holder is not None and _is_expert_stack(name):
            return self.expert_holder
        return self.holder

    # -- construction ------------------------------------------------------

    def unregister_and_allocate(self) -> None:
        """Replace each *kind* of per-layer weight with one stacked tensor.

        Every layer holds the same kinds of weight: ``n_layers`` separate
        ``attention.wq.weight``, ``n_layers`` separate ``feed_forward.w1.weight``
        and so on. Each of those groups becomes one ``[n_layers, *shape]``
        tensor, which is why the first loop below is over kinds and not over
        layers. The second loop deletes the originals, leaving the layer modules
        with no parameters of their own.

        The originals have to go. A stack and its rows are the same memory, so if
        FSDP found both it would shard both, and one weight would collect two
        sets of gradients.

        Nothing is really allocated here. The model is still on meta, so these
        are shape-and-dtype placeholders that ``to_empty`` will materialize.
        """
        assert not self._unregistered, "unregister_and_allocate() ran twice"
        period = find_layer_period(self.layers)
        if period == self.n_layers and self.n_layers > 1:
            # No repeating period fits this segment (e.g. mixed sliding/global
            # or dense/MoE layers without `scan_segment_lengths`). Refuse via
            # `check_layers_are_stackable` so the error names the first
            # mismatching layer and points to `scan_segment_lengths`.
            check_layers_are_stackable(self.layers, period=1)
        self.period = period
        if self.moe_pipeline >= 1:
            # Trace-time TpuRoutedExperts interception sets and restores a
            # module-level slot symmetrically inside checkpointed scan bodies.
            torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True
        check_layers_are_stackable(self.layers, self.period)
        self.balanced_moes = _balanced_moes(self.template)
        templates = list(self.layers.values())[: self.period]
        default_shard_dims: dict[LayerStackHolder, dict[str, int]] = {}
        for position, template in enumerate(templates):
            for name, p in template.named_parameters():
                if position == 0:
                    self.names.append(name)
                key = self._key(position, name)
                self.entries.append((position, name, key))
                holder = self.holder_of(name)
                holder.register_parameter(
                    key,
                    nn.Parameter(
                        torch.empty(
                            self.n_rows, *p.shape, dtype=p.dtype, device=p.device
                        ),
                        requires_grad=p.requires_grad,
                    ),
                )
                mod = template
                for part in name.split(".")[:-1]:
                    mod = getattr(mod, part)
                # Stacked linears ([L, num_linears, F, D]) keep num_linears on dim 1;
                # skip it so SimpleFSDP shards F instead of replicating when
                # num_linears < world_size (unless configure_simple_fsdp_shard_dims overrides).
                default_shard_dims.setdefault(holder, {})[key] = (
                    2 if getattr(mod, "num_linears", 1) > 1 else 1
                )
        for holder, dims in default_shard_dims.items():
            holder._fsdp_shard_dim = dims
        # Row i of the stack is now the only copy. `layers.i.attention.wq.weight`
        # no longer resolves to a parameter, and nothing walking the tree finds
        # it.
        for _, _, _, mod, attr in self._period_slots():
            del mod._parameters[attr]
        self._unregistered = True

    # -- the two layouts ---------------------------------------------------

    @contextlib.contextmanager
    def unrolled(self):
        """Make the model look unstacked for the duration of a block.

        Inside the block the model is indistinguishable from the unrolled one:
        same parameters, same names, same ``state_dict``, and writes land in the
        stack. It's a scope rather than two calls so the views still come down
        if the block raises.
        """
        self._attach_views()
        try:
            yield
        finally:
            self._drop_views()

    def _attach_views(self) -> None:
        """Put the per-layer names back, each aliasing its row of a stack.

        Only ever after ``to_empty``, which reallocates storage without
        preserving aliasing: a view taken while the model is still on meta
        would point at nothing, and every write to it would be lost.
        """
        assert self._unregistered and not self._views_attached
        for i, position, name, mod, attr in self._period_slots():
            # Read out of `_parameters`, not with `getattr`: after SimpleFSDP
            # the attribute returns the *gathered* tensor, and a view of that
            # would alias a temporary, not this rank's shard.
            key = self._key(position, name)
            stack = self.holder_of(name)._parameters[key]
            # `stack[i]` is basic indexing -- a plain integer, no mask, no index
            # tensor -- which in torch always returns a view, never a copy. So
            # this parameter shares storage with row i, and writing the "layer"
            # writes the stack. That is what makes `init_weights` land in the
            # stack rather than in a temporary; `test_init_differs_per_row`
            # checks it.
            #
            # Registered by hand, because `setattr` would go through SimpleFSDP's
            # parametrization instead of the raw slot.
            layer = self.holder_of(name).as_layer_shape(key, stack[i])
            view = nn.Parameter(layer, requires_grad=stack.requires_grad)
            mod._parameters[attr] = view
            self._views[(i, position, name)] = view
        # Move the stacks aside while the views stand in for them. Both would
        # otherwise be registered parameters of the same model pointing at the
        # same memory, so `model.parameters()` would yield every weight twice and
        # the optimizer would step it twice. `_drop_views` puts them back.
        self._hidden = []
        for holder in self.holders():
            self._hidden.append((holder, dict(holder._parameters)))
            holder._parameters.clear()
        self._views_attached = True

    def _drop_views(self) -> None:
        """Exact inverse of ``_attach_views``."""
        assert self._views_attached
        keys = list(self.layers.keys())
        for i, position, name, mod, attr in self._period_slots():
            # `load_state_dict(assign=True)` puts the checkpoint's tensor in the
            # slot instead of copying into the view. The stack would keep its old
            # values and the loaded weights would be deleted on the next line --
            # wrong weights, no error. Nothing in torchtitan passes `assign`, so
            # this only has to be loud.
            if mod._parameters[attr] is not self._views[(i, position, name)]:
                raise RuntimeError(
                    f"layers.{keys[i * self.period + position]}.{name} was "
                    "replaced rather than written to, so the stack never saw "
                    "the new value. `assign=True` is not supported on a "
                    "stacked model."
                )
            del mod._parameters[attr]
        for holder, hidden in self._hidden:
            holder._parameters.update(hidden)
        self._hidden = []
        self._views = {}
        self._views_attached = False

    # -- installation ------------------------------------------------------

    def install(self, model: nn.Module) -> None:
        """Attach the stack to the model, at the end of its ``__init__``.

        Two attachments: initialization runs with the views up, and checkpoints
        keep the unrolled keys. The third, ``model.layers`` running its layers
        out of the stacks, is one container for all of a model's stacks, so
        ``_apply_stacked_layers`` attaches it.

        The state-dict hooks call the two halves of ``unrolled`` instead of the
        context manager, because torch's API is a pre-hook and a post-hook with
        the caller's own ``state_dict`` call in between, so there is no block to
        wrap. They are plain closures and not bound methods, because registering
        a hook sets an attribute on whatever it is given and a bound method
        rejects that.
        """
        assert self._unregistered, "install() before unregister_and_allocate()"
        # `init_states` (torchtitan/protocols/module.py) is torchtitan's weight
        # initializer. The trainer builds the model on meta, calls `to_empty` to
        # give it real but uninitialized storage, then calls `init_states` once.
        # That walks the tree and has each module fill in its own parameters and
        # buffers. It is the only thing that writes initial weights, so it is
        # the only place the per-layer views need to be up. Wrap it, and every
        # write lands in the right row of the stack.
        inner = model.init_states

        def init_states(**kwargs):
            with self.unrolled():
                inner(**kwargs)

        def attach(*args):
            self._attach_views()

        def drop(*args):
            self._drop_views()

        model.init_states = init_states
        # Save and load in the unrolled format, so a run with the flag on can
        # load a checkpoint written with it off and vice versa. Stacking is an
        # execution detail, not a change to the model.
        #
        # This puts the views up and lets the model produce its own state dict,
        # rather than translating keys afterwards, which is what keeps every
        # other hook in the tree working. The fused-QKV split is the one that
        # matters: it emits wq/wk/wv from a single wqkv parameter, and anything
        # rewriting keys from outside would bypass it.
        model.register_state_dict_pre_hook(attach)
        model.register_state_dict_post_hook(drop)
        model.register_load_state_dict_pre_hook(attach)
        model.register_load_state_dict_post_hook(drop)

    # -- running the layers ------------------------------------------------

    def _run_periodic(
        self,
        h: torch.Tensor,
        *args,
        use_scan: bool,
        save_regions: tuple[str, ...] = (),
        require_all_save_regions: bool = True,
        saved_regions_out: set[str] | None = None,
        replicate_1d_params: bool = False,
        **kwargs,
    ):
        """``run`` for layers that repeat with a period > 1.

        One step runs a whole period: position ``p``'s template (layer ``p``)
        with row ``r`` of its stacks, for ``p`` in order. ``scan`` then loops
        over ``n_rows`` periods, so a hybrid model's body is one period of its
        different layers (Qwen3.5/3.8: three GatedDeltaNet layers and one
        attention layer) and compile time stays flat in depth as for
        homogeneous layers.
        """
        templates = list(self.layers.values())[: self.period]
        layer_shapes = {
            key: self._effective_layer_shape(self.holder_of(name), key)
            for _, name, key in self.entries
            if key in self.holder_of(name).layer_shapes
        }
        unmatched = {
            n for holder in self.holders() for n in holder.layer_shapes
        } - set(layer_shapes)
        if unmatched:
            raise RuntimeError(
                f"flattened stacks with no layer name: {sorted(unmatched)}"
            )
        by_position: dict[int, list[tuple[str, str]]] = {}
        for position, name, key in self.entries:
            by_position.setdefault(position, []).append((name, key))
        save_outputs = use_scan and LAYER_OUTPUT in save_regions
        moe_pipeline_plan = _prepare_moe_pipeline(
            templates,
            h,
            args,
            kwargs,
            pipeline_mode=self.moe_pipeline,
            pipeline_barriers=self.moe_pipeline_barriers,
        )
        load_stat_paths_by_pos = [_ep_load_stat_paths(t) for t in templates]
        drop_stat_paths_by_pos = [_ep_drop_stat_paths(t) for t in templates]
        drop_overflow_mask = [
            is_chunked
            for t in templates
            for is_chunked in _ep_drop_overflow_mask(t)
        ]
        has_load_stats = any(load_stat_paths_by_pos)
        has_drop_stats = any(drop_stat_paths_by_pos)
        # `torch._higher_order_ops.scan` autograd requires floating-point `y`
        # outputs alongside a differentiating carry; float32 represents integer
        # route counts up to 2**24 exactly, and we cast back to int32 outside
        # the scan.
        stat_dtype = torch.float32 if use_scan else torch.int32
        if has_load_stats:
            self._last_ep_load_stats_L2 = None
        if has_drop_stats:
            self._last_ep_drop_stats_L2 = None
            self._last_ep_overflow_L = None
            self._last_ep_received_L = None

        def body(carry, params, extra=None):
            if moe_pipeline_plan is not None:
                def _params_for_pos(position: int) -> dict[str, torch.Tensor]:
                    layer_params = {
                        name: (
                            params[key].view(layer_shapes[key])
                            if key in layer_shapes
                            else params[key]
                        )
                        for name, key in by_position[position]
                    }
                    if extra:
                        layer_params.update(extra.get(position, {}))
                    return layer_params

                pipelined_out = _run_moe_pipelined_layers(
                    carry,
                    args,
                    templates,
                    _params_for_pos,
                    moe_pipeline_plan,
                    save_outputs=save_outputs,
                    kwargs=kwargs,
                    collect_load_stats=has_load_stats,
                    collect_drop_stats=has_drop_stats,
                )
                if has_load_stats and has_drop_stats:
                    carry_out, period_load, period_drop = pipelined_out
                    return (
                        carry_out,
                        period_load.to(stat_dtype),
                        period_drop.to(stat_dtype),
                    )
                if has_load_stats or has_drop_stats:
                    carry_out, period_stats = pipelined_out
                    return carry_out, period_stats.to(stat_dtype)
                return pipelined_out

            period_load_bufs: list[torch.Tensor] = []
            period_drop_bufs: list[torch.Tensor] = []
            for position, template in enumerate(templates):
                layer_params = {
                    name: (
                        params[key].view(layer_shapes[key])
                        if key in layer_shapes
                        else params[key]
                    )
                    for name, key in by_position[position]
                }
                if extra:
                    layer_params.update(extra.get(position, {}))
                if has_load_stats and load_stat_paths_by_pos[position]:
                    layer_params, pos_bufs = _bind_ep_load_stat_buffers(
                        load_stat_paths_by_pos[position],
                        layer_params,
                        carry.device,
                        stat_dtype,
                    )
                    period_load_bufs.extend(pos_bufs)
                if has_drop_stats and drop_stat_paths_by_pos[position]:
                    layer_params, pos_drop_bufs = _bind_ep_drop_stat_buffers(
                        drop_stat_paths_by_pos[position],
                        layer_params,
                        carry.device,
                        stat_dtype,
                    )
                    period_drop_bufs.extend(pos_drop_bufs)
                carry = functional_call(
                    template, layer_params, (carry, *args), kwargs
                )
                if save_outputs and position < len(templates) - 1:
                    # A marked copy for the policy to save: backward then
                    # starts the next layer from it, not from a replay.
                    with annotate_region(LAYER_OUTPUT):
                        carry = carry.clone()
            if has_load_stats and has_drop_stats:
                return (
                    carry,
                    torch.stack(period_load_bufs),
                    torch.stack(period_drop_bufs),
                )
            if has_load_stats:
                return carry, torch.stack(period_load_bufs)
            if has_drop_stats:
                return carry, torch.stack(period_drop_bufs)
            return carry

        if not use_scan:
            stacks = {
                key: getattr(self.holder_of(name), key)
                for _, name, key in self.entries
            }
            if has_load_stats or has_drop_stats:
                rows_load_stats = []
                rows_drop_stats = []
                for row in range(self.n_rows):
                    res = body(
                        h, {key: stack[row] for key, stack in stacks.items()}
                    )
                    if has_load_stats and has_drop_stats:
                        h, row_load, row_drop = res
                        rows_load_stats.append(row_load)
                        rows_drop_stats.append(row_drop)
                    elif has_load_stats:
                        h, row_load = res
                        rows_load_stats.append(row_load)
                    else:
                        h, row_drop = res
                        rows_drop_stats.append(row_drop)
                if has_load_stats:
                    self._last_ep_load_stats_L2 = torch.stack(
                        rows_load_stats
                    ).reshape(-1, 2)
                if has_drop_stats:
                    self._store_ep_drop_stats(
                        torch.stack(rows_drop_stats), drop_overflow_mask
                    )
                return h
            for row in range(self.n_rows):
                h = body(h, {key: stack[row] for key, stack in stacks.items()})
            return h

        if not self.fsdp_plan:
            self.fsdp_plan = {
                name: spec
                for holder in self.holders()
                for name, spec in plan_stacked_gathers(holder).items()
            }
        # Opt-in FP8 path, per position: see `_plan_periodic_prequantized_gathers`.
        prequant = self._plan_periodic_prequantized_gathers(templates, layer_shapes)
        if templates[0].training and not h.requires_grad:
            raise RuntimeError(
                "the scan init carry does not require grad, so every layer's "
                "weight gradient would reflect only itself"
            )
        xs = {}
        for _, name, key in self.entries:
            param = self.holder_of(name)._parameters[key]
            xs[key] = param.to_local() if isinstance(param, DTensor) else param

        body_plan = (
            self._hoist_replicated_xs(xs)
            if replicate_1d_params
            else self.fsdp_plan
        )

        def scan_body(carry, slices):
            gathered = {
                key: gather_slice(slices[key], body_plan.get(key))
                for key in slices
            }
            extra = self._periodic_prequantized(slices, prequant)
            out = body(carry, gathered, extra)
            period_load = None
            period_drop = None
            if has_load_stats and has_drop_stats:
                out, period_load, period_drop = out
            elif has_load_stats:
                out, period_load = out
            elif has_drop_stats:
                out, period_drop = out
            return out, _scan_row_y(out, {}, period_load, period_drop)

        # The remat policy and the EP mesh window as in `run`.
        with _scan_spmd_mesh_window():
            carry, ys = scan_with_remat_policy(
                scan_body,
                h,
                xs,
                frozenset(save_regions),
                require_all=require_all_save_regions,
                saved_out=saved_regions_out,
            )
        _, load_ys, drop_ys = _split_scan_ys_full(
            ys, has_load_stats, has_drop_stats
        )
        if load_ys is not None:
            self._last_ep_load_stats_L2 = load_ys.reshape(-1, 2).to(torch.int32)
        if drop_ys is not None:
            self._store_ep_drop_stats(drop_ys, drop_overflow_mask)
        return carry

    def _plan_periodic_prequantized_gathers(self, templates, layer_shapes):
        """``(position, buffer prefix, stack keys, spec, quantize, target_prefix)`` per group.

        `_plan_prequantized_gathers` for a periodic stack: each position's
        template opts in on its own, with that position's stacks (hybrid models
        such as Qwen3.5 have an MoE in every position). Groups are chosen by
        the same `_prequantize_groups` planner.
        """
        key_of = {(position, name): key for position, name, key in self.entries}
        plan = [
            (position, prefix, keys, spec, quantize, target_prefix)
            for position, template in enumerate(templates)
            for prefix, _, keys, spec, quantize, target_prefix in (
                self._prequantize_groups(
                    template,
                    key_for=lambda n, p=position: key_of.get((p, n)),
                    layer_shape=lambda n, k: layer_shapes.get(k),
                    where=f"position {position} ",
                )
            )
        ]
        if plan:
            logger.info(
                "Scan body quantizes and gathers FP8: %s",
                [(p[0], p[1]) for p in plan],
            )
        return plan

    @staticmethod
    def _quantize_and_gather(shard, spec, quantize, target_prefix):
        """FP8 ``(q, scale)`` of one group: ``shard`` quantized with the global
        per-column scale and gathered in FP8 over ``spec``'s group, reshaped
        back to ``(*target_prefix, N_total)`` when the stacks were flattened."""
        all_gather = functools.partial(gather_like, spec=spec)
        reduce_amax = (
            functools.partial(reduce_max_like, spec=spec)
            if spec is not None
            else None
        )
        q, scale = quantize(shard, all_gather, reduce_amax)
        if target_prefix is not None:
            q = q.view((*target_prefix, q.shape[-1]))
        return q, scale

    @staticmethod
    def _periodic_prequantized(slices, prequant):
        """``{position: {<prefix>_q, <prefix>_scale}}`` for one periodic row.

        Each group's shards (this rank's row of each stack) are concatenated on
        the last axis, quantized with the global per-column scale and gathered
        in FP8 over the stacks' FSDP group, as in `_prequantized_scan_body`.
        """
        extra: dict[int, dict[str, torch.Tensor]] = {}
        for position, prefix, keys, spec, quantize, target_prefix in prequant:
            shard = torch.cat([slices[k].detach() for k in keys], dim=-1)
            q, scale = LayerStack._quantize_and_gather(
                shard, spec, quantize, target_prefix
            )
            params = extra.setdefault(position, {})
            params[f"{prefix}_q"] = q
            params[f"{prefix}_scale"] = scale
        return extra

    def _prequantize_groups(self, template, *, key_for, layer_shape, where=""):
        """``(buffer prefix, layer param names, stack keys, spec, quantize, target_prefix)``.

        The one planner for the FP8 pre-quantized gathers of both scans. A
        submodule of ``template`` opts in with ``scan_prequantize_groups()``
        (buffer prefix -> weight names) and ``scan_prequantize(shard,
        all_gather, reduce_amax)``. A group is used when every weight in it has
        a stack (``key_for(name)`` is not None) sharded along the same
        non-column axis by one group: either unflattened with
        ``0 <= gather_dim < slice_ndim - 1`` (including EP ``gather_dim=1``
        when ``efsdp * ep > num_experts``), or all flattened
        (``layer_shape(name, key)`` is not None) with the same leading
        dimensions and ``gather_dim == 0`` (reshaped back to
        ``(*target_prefix, N_total)`` after gathering). Otherwise the module
        quantizes the gathered weight itself.
        """
        groups = []
        for path, mod in template.named_modules():
            groups_fn = getattr(mod, "scan_prequantize_groups", None)
            if groups_fn is None:
                continue
            for key, weights in groups_fn().items():
                names = [f"{path}.{w}" if path else w for w in weights]
                keys = [key_for(n) for n in names]
                specs = [self.fsdp_plan.get(k) if k else None for k in keys]
                # An empty group would pass `all` vacuously and index specs[0].
                if not names or not all(
                    k is not None
                    and s is not None
                    and s.sharded
                    and s.group_name == specs[0].group_name
                    and s.gather_dim == specs[0].gather_dim
                    for k, s in zip(keys, specs)
                ):
                    logger.warning(
                        "Not pre-quantizing %s%s.%s in the scan: its weights "
                        "aren't all sharded on the same axis and group",
                        where,
                        path,
                        key,
                    )
                    continue
                gather_dim = specs[0].gather_dim
                slice_ndims = []
                for w, n, k in zip(weights, names, keys):
                    holder = self.holder_of(n)
                    if holder is not None and k in holder._parameters:
                        slice_ndims.append(holder._parameters[k].ndim - 1)
                    else:
                        param = getattr(mod, w, None)
                        if isinstance(param, torch.Tensor):
                            slice_ndims.append(param.ndim)
                if slice_ndims and any(
                    gather_dim < 0 or gather_dim >= nd - 1 for nd in slice_ndims
                ):
                    logger.warning(
                        "Not pre-quantizing %s%s.%s in the scan: gather_dim=%d "
                        "shards the trailing column axis",
                        where,
                        path,
                        key,
                        gather_dim,
                    )
                    continue
                shapes = [layer_shape(n, k) for n, k in zip(names, keys)]
                target_prefix = None
                if any(shape is not None for shape in shapes):
                    if None in shapes or gather_dim != 0:
                        logger.warning(
                            "Not pre-quantizing %s%s.%s in the scan: flattened "
                            "weights must all be flattened with gather_dim=0",
                            where,
                            path,
                            key,
                        )
                        continue
                    prefixes = {tuple(shape[:-1]) for shape in shapes}
                    if len(prefixes) != 1:
                        logger.warning(
                            "Not pre-quantizing %s%s.%s in the scan: flattened "
                            "weights have mismatched leading shapes %s",
                            where,
                            path,
                            key,
                            sorted(prefixes),
                        )
                        continue
                    target_prefix = next(iter(prefixes))
                prefix = f"{path}.{key}" if path else key
                groups.append(
                    (
                        prefix,
                        names,
                        keys,
                        specs[0],
                        mod.scan_prequantize,
                        target_prefix,
                    )
                )
        return groups

    def _plan_prequantized_gathers(self, template: nn.Module, layer_shapes):
        """``(buffer prefix, layer param names, spec, quantize, target_prefix)`` per group.

        The groups `_prequantize_groups` picks for the single-template scan.
        """
        names = set(self.names)
        plan = [
            (prefix, group_names, spec, quantize, target_prefix)
            for prefix, group_names, _, spec, quantize, target_prefix in (
                self._prequantize_groups(
                    template,
                    key_for=lambda n: _mangle(n) if n in names else None,
                    layer_shape=lambda n, k: layer_shapes.get(n),
                )
            )
        ]
        if plan:
            logger.info(
                "Scan body quantizes and gathers FP8: %s",
                [p[0] for p in plan],
            )
        return plan

    def _hoist_replicated_xs(
        self, xs: dict[str, torch.Tensor]
    ) -> dict[str, ScanFSDPSpec]:
        """Hoists replicated stacks' backward all-reduce outside the scan loop.

        Returns a local copy of ``self.fsdp_plan`` (never mutating
        ``self.fsdp_plan``) where hoisted stacks drop their collective groups
        inside the scan body while keeping ``param_dtype`` so per-layer compute
        casting and ``scan_fuse_fp32_grad_accum`` stay bit-equivalent.
        """
        body_plan = dict(self.fsdp_plan)
        for key, spec in self.fsdp_plan.items():
            if (
                key in xs
                and not spec.sharded
                and (spec.group is not None or spec.replicate_group is not None)
            ):
                mid_dtype = torch.promote_types(
                    xs[key].dtype,
                    spec.reduce_dtype or spec.param_dtype or xs[key].dtype,
                )
                xs[key] = gather_slice(
                    xs[key], dataclasses.replace(spec, param_dtype=mid_dtype)
                )
                body_plan[key] = dataclasses.replace(
                    spec,
                    group_name="",
                    group=None,
                    replicate_group_name=None,
                    replicate_group=None,
                )
        return body_plan

    def _prequantized_scan_body(
        self,
        body,
        prequant,
        *,
        has_load_stats: bool = False,
        has_drop_stats: bool = False,
        fsdp_plan: dict[str, ScanFSDPSpec] | None = None,
    ):
        """``run``'s scan body, plus each layer's pre-quantized FP8 weights.

        Like the plain body in ``run`` -- make every row whole with
        ``gather_slice``, add the row's balancer state, run the layer, return
        ``_scan_row_y`` (its token counts and/or EP load/drop stats, or a
        scalar) -- but each group in ``prequant`` is also quantized from this
        rank's shard, gathered in FP8, reshaped back to its unflattened leading
        dims when flattened, and passed in as ``<prefix>_q`` /
        ``<prefix>_scale``. The BF16 gathers stay for their gradient routing.
        """
        plan = self.fsdp_plan if fsdp_plan is None else fsdp_plan

        def scan_body(carry, slices):
            params = {
                name: gather_slice(
                    slices[_mangle(name)], plan.get(_mangle(name))
                )
                for name in self.names
            }
            for prefix, names, spec, quantize, target_prefix in prequant:
                shard = torch.cat(
                    [slices[_mangle(n)].detach() for n in names], dim=-1
                )
                q, scale = LayerStack._quantize_and_gather(
                    shard, spec, quantize, target_prefix
                )
                params[f"{prefix}_q"] = q
                params[f"{prefix}_scale"] = scale
            biases, counts = self._row_balancer_state(slices)
            out = body(carry, {**params, **biases, **counts})
            row_stats = None
            row_drop_stats = None
            if has_load_stats and has_drop_stats:
                out, row_stats, row_drop_stats = out
            elif has_load_stats:
                out, row_stats = out
            elif has_drop_stats:
                out, row_drop_stats = out
            # As in the plain body in ``run``.
            return out, _scan_row_y(out, counts, row_stats, row_drop_stats)

        return scan_body

    def _defer_grad_reduce(
        self, xs: dict[str, torch.Tensor], deferred: list[str]
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Size]]:
        """Sets ``xs`` up to reduce each ``deferred`` gradient one step later.

        A layer's expert gradients finish late in its backward step, and their
        reduce-scatters then wait at the end of the step: torch's scan autograd
        writes every reduced gradient in the step that made it. So the body
        carries them instead, unreduced, as Lineage's backward scan does
        (``maxtext/experimental/lineage/ops.py:806-815``)::

            forward carry   (h, pending)    pending: zeros, never read
            backward carry  (dh, d pending) d pending = layer i's gradient

            step i:  w_i     = gather_slice_deferred(shard_i, pending)
                     h       = layer_i(h, w_i)
                     pending = pending_grad(shard_i)  # bwd: reduce d pending

        Backward step i therefore reduce-scatters layer i+1's gradient into
        row i, and ``_GradToNextLayerRow`` shifts it onto row i+1. Layer 0's
        gradient leaves the loop in the backward carry and is reduced after
        it, into the last row: that is the initial ``pending``. The first
        backward step reduce-scatters the zero gradient of the final carry,
        the price of not peeling a step out of the loop.

        Returns the initial ``pending`` and the gathered shape of each, by
        per-layer name. Both empty when nothing is deferred.
        """
        pending, shapes = {}, {}
        for name in deferred:
            key = _mangle(name)
            spec = self.fsdp_plan.get(key)
            check_grad_reduce_deferrable(name, spec)
            xs[key] = _GradToNextLayerRow.apply(xs[key])
            shapes[name] = gathered_shape(xs[key].shape[1:], spec)
            pending[name] = pending_grad(xs[key][-1], spec, shapes[name])
        return pending, shapes

    def _row_balancer_state(
        self, slices: dict[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """One scan row's MoE balancer buffers, by per-layer name.

        Returns the row's slice of each stacked bias, and zeros for each token
        counter. ``MoE.forward`` adds into the counter, and a scan body may
        only write a tensor it allocated itself (the rule
        ``discarded_token_counter`` works around), so the row counts into
        fresh zeros and returns them as y. Both empty with load balancing off.
        """
        biases, counts = {}, {}
        for path in self.balanced_moes:
            bias = slices[_mangle(f"{path}.expert_bias_E")]
            biases[f"{path}.expert_bias_E"] = bias
            # Same shape and dtype as the counter buffer
            # (`TokenChoiceTopKRouter.__init__`).
            counts[f"{path}.router.tokens_per_expert_E"] = torch.zeros_like(bias)
        return biases, counts

    @staticmethod
    def _effective_layer_shape(
        holder: LayerStackHolder, key: str
    ) -> torch.Size:
        """Per-layer shape for a flattened stack (EP-local when sharded on ``ep``).

        Both the scan body (``gather_slice`` over ``efsdp``) and the non-scan
        loop (SimpleFSDP ``replicate_compute`` returning the EP-local tensor)
        receive only this rank's ``shape[0] // ep_size`` local experts.
        """
        shape = holder.layer_shapes[key]
        param = holder._parameters.get(key)
        if LayerStackHolder._is_ep_sharded_dtensor(param):
            assert isinstance(param, DTensor)
            ep_size = param.device_mesh.size(-1)
            if shape[0] % ep_size != 0:
                raise ValueError(
                    f"ep={ep_size} does not divide dim0={shape[0]} of "
                    f"{list(shape)} for flattened stack {key!r}"
                )
            return torch.Size((shape[0] // ep_size, *shape[1:]))
        return shape

    def run(
        self,
        h: torch.Tensor,
        *args,
        use_scan: bool,
        save_regions: tuple[str, ...] = (),
        deferred_grad_reduce: tuple[str, ...] = (),
        require_all_save_regions: bool = True,
        saved_regions_out: set[str] | None = None,
        cross_layer_moe_carry: bool = False,
        replicate_1d_params: bool = False,
        **kwargs,
    ):
        """Run the layers out of the stacks, one at a time or as one ``scan``.

        Both paths run the same ``body``. The first layer acts as the template:
        ``functional_call`` runs its ``forward`` with another layer's weights.
        The layers' own buffers (the RoPE cache) are identical across layers, so
        the template's are correct on every iteration.

        An MoE's load-balancing buffers are the exception: each layer routes
        off its own ``expert_bias_E`` and counts into its own
        ``tokens_per_expert_E``, which the optimizer pre-hook then reads and
        resets. The loop passes layer i's buffers to the body. The scan takes
        the biases as one more ``[n_layers, E]`` input and returns the counts
        as its ``[n_layers, E]`` output, which are added to each layer's
        counter after the scan (as MaxText's scanned DeepSeek sows its bias
        update, ``models/deepseek.py``).

        One difference is who slices the stacks. The loop indexes them itself;
        ``scan`` takes them as its ``xs``, slicing along their leading layer
        axis with the hidden state as the carry. That collapses ``n_layers``
        copies of the block into a single ``stablehlo.while`` body, so compile
        time and program size stop growing with depth.

        The other is where the all-gather happens. The loop reads each stack
        with ``getattr``, which runs SimpleFSDP's parametrization and gathers
        the whole ``[n_layers, ...]`` tensor. Every layer's weights are then
        resident until the backward is done: about 137 GiB per chip at
        llama3-70b, which does not fit. ``scan`` instead passes this rank's
        *shard* of each stack and gathers one layer inside the body, so only
        one layer is ever whole. See ``scan_fsdp``.

        ``deferred_grad_reduce`` names per-layer parameters whose gradient
        reduce-scatter runs one backward scan step later; see
        ``_defer_grad_reduce``. Those this stack does not have are ignored.
        """
        assert self._unregistered and not self._views_attached
        deferred = [n for n in self.names if n in deferred_grad_reduce]
        if deferred and (self.period > 1 or not use_scan):
            raise ValueError(
                "compile.scan_deferred_grad_reduce needs a scan of layers with "
                f"period 1; this stack has period {self.period}, use_scan="
                f"{use_scan}"
            )
        if cross_layer_moe_carry and not use_scan:
            raise ValueError(
                "compile.scan_moe_cross_layer requires use_scan=True"
            )
        if self.period > 1:
            templates = list(self.layers.values())[: self.period]
            if cross_layer_moe_carry and any(
                _has_routed_ep_experts(t) for t in templates
            ):
                raise ValueError(
                    "compile.scan_moe_cross_layer is not supported on "
                    f"period > 1 routed stacks (got period={self.period})"
                )
            return self._run_periodic(
                h,
                *args,
                use_scan=use_scan,
                save_regions=save_regions,
                require_all_save_regions=require_all_save_regions,
                saved_regions_out=saved_regions_out,
                replicate_1d_params=replicate_1d_params,
                **kwargs,
            )
        template = self.template
        # Original per-layer shape of each flattened stack, by per-layer name.
        # The body views a gathered layer back to it. Under EP, both scan
        # (`gather_slice`) and non-scan SimpleFSDP (`replicate_compute`) gather
        # only `efsdp` (not `ep`), so a stack sharded on `ep` has
        # `shape[0] // ep_size` local experts in the body. Stacks that weren't
        # flattened aren't listed and pass through as they are.
        layer_shapes = {
            name: self._effective_layer_shape(
                self.holder_of(name), _mangle(name)
            )
            for name in self.names
            if _mangle(name) in self.holder_of(name).layer_shapes
        }
        # Ensure every flattened stack in the holder maps to a layer parameter.
        # Otherwise, it would enter `body` still flattened without being reshaped.
        unmatched = {
            n for holder in self.holders() for n in holder.layer_shapes
        } - {_mangle(n) for n in layer_shapes}
        if unmatched:
            raise RuntimeError(
                f"flattened stacks with no layer name: {sorted(unmatched)}"
            )

        moe_pipeline_plan = _prepare_moe_pipeline(
            [template],
            h,
            args,
            kwargs,
            pipeline_mode=self.moe_pipeline,
            pipeline_barriers=self.moe_pipeline_barriers,
        )
        load_stat_paths = _ep_load_stat_paths(template)
        drop_stat_paths = _ep_drop_stat_paths(template)
        drop_overflow_mask = _ep_drop_overflow_mask(template)
        has_load_stats = bool(load_stat_paths)
        has_drop_stats = bool(drop_stat_paths)
        # Same float32 scan-output rule as `_run_periodic`.
        stat_dtype = torch.float32 if use_scan else torch.int32
        if has_load_stats:
            self._last_ep_load_stats_L2 = None
        if has_drop_stats:
            self._last_ep_drop_stats_L2 = None
            self._last_ep_overflow_L = None
            self._last_ep_received_L = None

        def body(carry, params):
            # The first layer's module stands in for every layer, one row at a
            # time. That is what makes the scan body a single traced graph
            # instead of n_layers of them. It has no parameters of its own to
            # collide with, because they were unregistered when the stacks were
            # allocated.
            params = {
                n: t.view(layer_shapes[n]) if n in layer_shapes else t
                for n, t in params.items()
            }
            if moe_pipeline_plan is not None:
                pipelined_out = _run_moe_pipelined_layers(
                    carry,
                    args,
                    [template],
                    lambda _pos: params,
                    moe_pipeline_plan,
                    save_outputs=False,
                    kwargs=kwargs,
                    collect_load_stats=has_load_stats,
                    collect_drop_stats=has_drop_stats,
                )
                if has_load_stats and has_drop_stats:
                    carry_out, row_load, row_drop = pipelined_out
                    return (
                        carry_out,
                        row_load.to(stat_dtype),
                        row_drop.to(stat_dtype),
                    )
                if has_load_stats or has_drop_stats:
                    carry_out, row_stats = pipelined_out
                    return carry_out, row_stats.to(stat_dtype)
                return pipelined_out
            load_bufs: list[torch.Tensor] = []
            drop_bufs: list[torch.Tensor] = []
            if has_load_stats:
                params, load_bufs = _bind_ep_load_stat_buffers(
                    load_stat_paths, params, carry.device, stat_dtype
                )
            if has_drop_stats:
                params, drop_bufs = _bind_ep_drop_stat_buffers(
                    drop_stat_paths, params, carry.device, stat_dtype
                )
            out = functional_call(template, params, (carry, *args), kwargs)
            if has_load_stats and has_drop_stats:
                return out, torch.stack(load_bufs), torch.stack(drop_bufs)
            if has_load_stats:
                return out, torch.stack(load_bufs)
            if has_drop_stats:
                return out, torch.stack(drop_bufs)
            return out

        # One [n_layers, *shape] stack per parameter, keyed by its mangled
        # name. For llama3-70B, unsharded, that is
        #
        #     {"attention__wq__weight":     [80, 8192, 8192],
        #      "attention__wk__weight":     [80, 1024, 8192],
        #      ...
        #      "feed_forward__w1__weight":  [80, 28672, 8192]}
        #
        # `scan` slices each one along its leading axis, so iteration i gets a
        # dict with the same keys holding row i: [8192, 8192], [1024, 8192], ...
        if use_scan:
            # On the first forward, not at install time: the stacks are sharded
            # after `__init__`, so a plan built there would see meta tensors,
            # find nothing sharded, and silently run every layer on this rank's
            # shard of it.
            if not self.fsdp_plan:
                self.fsdp_plan = {
                    name: spec
                    for holder in self.holders()
                    for name, spec in plan_stacked_gathers(holder).items()
                }
            if template.training and not h.requires_grad:
                # When the init carry doesn't require grad, `scan`'s backward
                # returns `zeros_like(carry)`. That cuts the gradient chain
                # between layers while leaving the loss bit-exact, so nothing
                # looks wrong. Fail loudly instead.
                raise RuntimeError(
                    "the scan init carry does not require grad, so every layer's "
                    "weight gradient would reflect only itself -- with a correct "
                    "loss and no error"
                )
            # `xs` is the body's input, one layer per step. `getattr` would
            # fire SimpleFSDP's parametrization and gather the whole stack
            # here, outside the loop. `_parameters` passes this rank's shard
            # instead, and the body gathers one layer.
            xs = {}
            for name in self.names:
                param = self.holder_of(name)._parameters[_mangle(name)]
                xs[_mangle(name)] = (
                    param.to_local() if isinstance(param, DTensor) else param
                )
            for path in self.balanced_moes:
                name = f"{path}.expert_bias_E"
                xs[_mangle(name)] = torch.stack(
                    [layer.get_buffer(name) for layer in self.layers.values()]
                )

            body_plan = (
                self._hoist_replicated_xs(xs)
                if replicate_1d_params
                else self.fsdp_plan
            )

            # Before `scan_body` reads `xs`: this swaps in the deferred stacks.
            pending, pending_shapes = self._defer_grad_reduce(xs, deferred)

            def scan_body(carry, slices):
                if deferred:
                    carry, pending = carry
                # `scan` hands the body row i of every stack, under the same
                # keys, and `gather_slice` makes each row whole.
                params = {
                    name: gather_slice_deferred(
                        slices[_mangle(name)],
                        pending[name],
                        body_plan[_mangle(name)],
                    )
                    if name in deferred
                    else gather_slice(
                        slices[_mangle(name)], body_plan.get(_mangle(name))
                    )
                    for name in self.names
                }
                biases, counts = self._row_balancer_state(slices)
                out = body(carry, {**params, **biases, **counts})
                row_stats = None
                row_drop_stats = None
                if has_load_stats and has_drop_stats:
                    out, row_stats, row_drop_stats = out
                elif has_load_stats:
                    out, row_stats = out
                elif has_drop_stats:
                    out, row_drop_stats = out
                y = _scan_row_y(out, counts, row_stats, row_drop_stats)
                if deferred:
                    # In the backward, reduce-scatter the gradient carried in
                    # from layer i+1's step, which ran just before.
                    out = (
                        out,
                        {
                            name: pending_grad(
                                slices[_mangle(name)],
                                body_plan[_mangle(name)],
                                pending_shapes[name],
                            )
                            for name in deferred
                        },
                    )
                # A `scan` body returns (next_carry, y), and `scan` stacks the y
                # of every iteration into one `[n_layers, ...]` output. We only
                # want the last hidden state, which is the carry. Returning `out`
                # as y as well would stack all n_layers of them -- for llama3-70B
                # that is 80 x the full activation -- and then throw the whole
                # thing away. `scan` does not accept a body with no y, so return
                # a scalar and drop it -- or the row's balancer token counts
                # and/or EP load/drop stats (see `_scan_row_y`).
                return out, y

            # Opt-in FP8 path: modules that define `scan_prequantize_groups`
            # get their weights quantized per shard and gathered in FP8. With
            # no such module, `prequant` is empty and the body above runs as is.
            prequant = self._plan_prequantized_gathers(template, layer_shapes)
            if prequant:
                if deferred:
                    raise ValueError(
                        "compile.scan_deferred_grad_reduce does not support the "
                        "FP8 pre-quantized scan body"
                    )
                scan_body = self._prequantized_scan_body(
                    body,
                    prequant,
                    has_load_stats=has_load_stats,
                    has_drop_stats=has_drop_stats,
                    fsdp_plan=body_plan,
                )

            use_cross_layer = (
                cross_layer_moe_carry
                and moe_pipeline_plan is not None
                and moe_pipeline_plan.pure_sc_tc
                and not prequant
                and len(self.layers) >= 2
            )
            if cross_layer_moe_carry and not use_cross_layer:
                if _has_routed_ep_experts(template):
                    reasons = []
                    if moe_pipeline_plan is None:
                        reasons.append("no MoE pipeline plan")
                    elif not moe_pipeline_plan.pure_sc_tc:
                        reasons.append("not mode=3 pure_sc_tc")
                    if prequant:
                        reasons.append("prequantized FP8 weights active")
                    if len(self.layers) < 2:
                        reasons.append(f"n_layers={len(self.layers)} < 2")
                    raise ValueError(
                        "compile.scan_moe_cross_layer cannot run on routed "
                        f"stack ({', '.join(reasons)}); disable "
                        "compile.scan_moe_cross_layer or satisfy the "
                        "requirements."
                    )
            if use_cross_layer:
                if has_load_stats:
                    raise ValueError(
                        "compile.scan_moe_cross_layer is not compatible with "
                        "log_required_ep_capacity_factor (EP load stats); "
                        "disable log_required_ep_capacity_factor or "
                        "compile.scan_moe_cross_layer."
                    )
                if LAYER_OUTPUT not in save_regions:
                    raise ValueError(
                        "compile.scan_moe_cross_layer requires 'layer_output' "
                        "in compile.save_regions (and compile.scan_offload) so "
                        "backward does not save carried partial_b tensors in "
                        "HBM."
                    )
                seq_len = moe_pipeline_plan.seq_len
                leading_size = h.shape[0]
                h_a0, h_b0 = _split_for_microbatches(h, seq_len)
                args_a, args_b = [], []
                for a in args:
                    aa, ab = _split_pipeline_arg(a, seq_len, leading_size)
                    args_a.append(aa)
                    args_b.append(ab)
                kwargs_a, kwargs_b = {}, {}
                for kname, kval in kwargs.items():
                    kwargs_a[kname], kwargs_b[kname] = _split_pipeline_arg(
                        kval, seq_len, leading_size
                    )
                routed_prefix, routed = moe_pipeline_plan.routed_specs[0]
                normed_dtype, partial_dtype = _infer_roe_partial_dtypes(
                    template, routed_prefix, h_b0, self.names, self.fsdp_plan, xs
                )
                partial_shape = _roe_partial_shape(
                    routed, h_b0, dtype=normed_dtype
                )
                if h_b0.requires_grad:
                    zeros_partial = _DifferentiableZero.apply(
                        h_b0, partial_shape, partial_dtype
                    )
                else:
                    zeros_partial = h_b0.new_zeros(
                        partial_shape, dtype=partial_dtype
                    )

                def cross_layer_scan_body(carry, slices):
                    if deferred:
                        cl_carry, cl_pending = carry
                    else:
                        cl_carry = carry
                        cl_pending = None
                    params = {
                        name: gather_slice_deferred(
                            slices[_mangle(name)],
                            cl_pending[name],
                            body_plan[_mangle(name)],
                        )
                        if name in deferred
                        else gather_slice(
                            slices[_mangle(name)],
                            body_plan.get(_mangle(name)),
                        )
                        for name in self.names
                    }
                    params = {
                        n: t.view(layer_shapes[n]) if n in layer_shapes else t
                        for n, t in params.items()
                    }
                    biases, counts = self._row_balancer_state(slices)
                    step_out = _run_moe_cross_layer_step(
                        cl_carry,
                        args_a,
                        args_b,
                        kwargs_a,
                        kwargs_b,
                        template,
                        {**params, **biases, **counts},
                        moe_pipeline_plan,
                        collect_drop_stats=has_drop_stats,
                    )
                    if has_drop_stats:
                        next_carry, row_drop_stats = step_out
                        row_drop_stats = row_drop_stats.to(stat_dtype)
                    else:
                        next_carry, row_drop_stats = step_out, None
                    y = _scan_row_y(
                        next_carry[0], counts, None, row_drop_stats
                    )
                    if deferred:
                        next_carry = (
                            next_carry,
                            {
                                name: pending_grad(
                                    slices[_mangle(name)],
                                    body_plan[_mangle(name)],
                                    pending_shapes[name],
                                )
                                for name in deferred
                            },
                        )
                    return next_carry, y

                logger.info(
                    "LayerStack: cross-layer 2-MB MoE scan carry active "
                    "(n_layers=%d, partial_shape=%s, dtype=%s, barriers=%d, "
                    "deferred=%d, drop_stats=%s)",
                    len(self.layers),
                    partial_shape,
                    partial_dtype,
                    moe_pipeline_plan.barriers,
                    len(deferred),
                    has_drop_stats,
                )
                init_cl = (
                    ((h_a0, zeros_partial, h_b0), pending)
                    if deferred
                    else (h_a0, zeros_partial, h_b0)
                )
                with _scan_spmd_mesh_window():
                    cl_out, ys = scan_with_remat_policy(
                        cross_layer_scan_body,
                        init_cl,
                        xs,
                        frozenset(save_regions),
                        require_all=require_all_save_regions,
                        saved_out=saved_regions_out,
                    )
                    if deferred:
                        cl_out, _ = cl_out
                    h_a_last, partial_b_last, base_b_last = cl_out
                    base_b_2d = base_b_last.reshape(-1, base_b_last.shape[-1])
                    comb_b_last = routed.ep_combine_rs_stage(
                        partial_b_last, base_b_2d
                    )
                    h_b_last = base_b_last + comb_b_last.reshape_as(base_b_last)
                carry = _merge_microbatches(h_a_last, h_b_last, seq_len)
            else:
                # The policy picks what the body saves for backward, by region.
                # Left alone, the partitioner would save the gathered weight, and
                # the saved copy is carried out of the loop: the whole memory win
                # gone. See `scan_remat_policy`.
                # The EP mesh window: see `_scan_spmd_mesh_window`.
                init = (h, pending) if deferred else h
                with _scan_spmd_mesh_window():
                    carry, ys = scan_with_remat_policy(
                        scan_body,
                        init,
                        xs,
                        frozenset(save_regions),
                        require_all=require_all_save_regions,
                        saved_out=saved_regions_out,
                    )
                if deferred:
                    carry, _ = carry
            counts_ys, stats_ys, drop_ys = _split_scan_ys_full(
                ys, has_load_stats, has_drop_stats
            )
            # Outside the scan, so a plain write to each layer's own counter.
            # Only the forward's counts land here: backward's recompute counts
            # into its own zeros, so nothing is counted twice.
            for name, rows in counts_ys.items():
                for layer, row in zip(self.layers.values(), rows, strict=True):
                    layer.get_buffer(name).add_(row)
            if stats_ys is not None:
                self._last_ep_load_stats_L2 = stats_ys.reshape(-1, 2).to(
                    torch.int32
                )
            if drop_ys is not None:
                self._store_ep_drop_stats(drop_ys, drop_overflow_mask)
            return carry

        stacks = {
            _mangle(n): getattr(self.holder_of(n), _mangle(n)) for n in self.names
        }
        rows_load_stats = []
        rows_drop_stats = []
        for i, layer in enumerate(self.layers.values()):
            # Layer i's own balancer buffers, so its routing reads its bias and
            # its counts land in its counter.
            balancer = {
                f"{path}.{b}": layer.get_buffer(f"{path}.{b}")
                for path in self.balanced_moes
                for b in _BALANCER_BUFFERS
            }
            params = {n: stacks[_mangle(n)][i] for n in self.names}
            h = body(h, {**params, **balancer})
            if has_load_stats and has_drop_stats:
                h, row_load, row_drop = h
                rows_load_stats.append(row_load)
                rows_drop_stats.append(row_drop)
            elif has_load_stats:
                h, row_load = h
                rows_load_stats.append(row_load)
            elif has_drop_stats:
                h, row_drop = h
                rows_drop_stats.append(row_drop)
        if has_load_stats:
            self._last_ep_load_stats_L2 = torch.stack(rows_load_stats).reshape(
                -1, 2
            )
        if has_drop_stats:
            self._store_ep_drop_stats(
                torch.stack(rows_drop_stats), drop_overflow_mask
            )
        return h


def shard_expert_stacks(
    model: nn.Module, *, parallelism_context: Any, training: Any
) -> bool:
  """Shards the routed-expert stacks on the expert meshes, as EP + SimpleFSDP do.

  Unstacked, each layer's experts get EP from their own sharding config (the
  expert axis, dim 0, over ``ep``) and then ``apply_simple_fsdp`` shards them
  over ``edp_shard`` with ``ep`` as the model-parallel axis. Stacked, those modules
  have no parameters, so both walks find nothing. This does the same for each
  expert holder (one per scan segment that has routed experts), one axis
  further in (dim 0 of a stack is the layer axis), and must run before
  ``apply_simple_fsdp``, whose own walk then skips the holders.

  Returns:
    Whether anything was sharded (False without EP or on an unstacked model).

  Raises:
    ValueError: if EP is enabled on a stacked model but no routed-expert
      stacks were found under ``_EXPERT_STACK_PREFIX``.
  """
  if not getattr(parallelism_context, "ep_enabled", False):
    return False
  if not isinstance(getattr(model, "layers", None), StackedLayers):
    return False
  holders = [
      stack.expert_holder
      for stack in model.layers.stacks
      if stack.expert_holder is not None
  ]
  if not holders:
    raise ValueError(
        f"expert parallelism (ep={parallelism_context.ep}) is enabled on a stacked "
        f"model, but no routed-expert stacks were found under prefix "
        f"{_EXPERT_STACK_PREFIX!r}"
    )
  for holder in holders:
    _shard_expert_holder(holder, parallelism_context=parallelism_context, training=training)
  return True


def _shard_expert_holder(
    holder: nn.Module, *, parallelism_context: Any, training: Any
) -> None:
  """Shards one expert holder's stacks over ``ep`` (dim 1), then ``edp_shard``."""
  # pylint: disable=g-import-not-at-top
  import spmd_types as spmd
  from spmd_types import SpmdType

  from torchtitan.config import TORCH_DTYPE_MAP
  from torchtitan.experiments.graph_trainer.simple_fsdp import (
      data_parallel,
      MixedPrecisionPolicy,
  )
  from torchtitan.models.common.moe_sharding import DP_REPLICATE, EDP_SHARD, EP
  # pylint: enable=g-import-not-at-top

  replicate = parallelism_context.dp_replicate_enabled
  edp_mesh = parallelism_context.get_optional_mesh(
      ["dp_replicate", "edp_shard"] if replicate else ["edp_shard"]
  )
  assert edp_mesh is not None
  edp_shard_size = edp_mesh["edp_shard"].size()
  total_expert_ranks = edp_shard_size * parallelism_context.ep

  # When edp_shard * ep > num_experts (e.g. 64 * 8 = 512 > 256 on TPU7x 4x8x8)
  # and divides evenly into [E, K], flatten `[L, E, K, N] -> [L, E*K, N]`
  # before EP/eFSDP sharding so both EP and eFSDP split contiguous dim-1
  # blocks. This avoids `gather_dim=1` / `movedim(1, 0).contiguous()` transpose
  # copies and lets EP stacks reuse the contiguous `dim=0` collective and
  # pre-quantized scan-gather paths.
  if hasattr(holder, "flatten_for"):
    holder.flatten_for(total_expert_ranks)

  # `expert_param_placement_sparse` with the expert axis moved to dim 1.
  layout = SpmdType({DP_REPLICATE: spmd.R, EDP_SHARD: spmd.R, EP: spmd.S(1)})
  dim1_sizes = []
  for name, param in list(holder._parameters.items()):
    if param is None:
      continue
    dim1_sizes.append(param.shape[1])
    holder._spmd_distribute_state(
        parallelism_context, name, param, layout, is_param=True
    )
  assert dim1_sizes
  # As `apply_simple_fsdp`: dim 1 while edp_shard x ep divides it (either
  # `edp_shard * ep <= num_experts` or flattened above), else dim 2.
  shard_dim = (
      1 if all(s % total_expert_ranks == 0 for s in dim1_sizes) else 2
  )
  data_parallel(
      holder,
      edp_mesh,
      "hybrid_shard" if replicate else "fully_shard",
      mp_policy=MixedPrecisionPolicy(
          param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
          reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
      ),
      shard_dim=shard_dim,
      non_dp_mesh=parallelism_context.get_optional_mesh("ep"),
  )
  logger.info(
      "Sharded %d routed-expert stacks over ep=%d (dim 1) and edp_shard=%d (dim %d%s)",
      len(holder._parameters),
      parallelism_context.ep,
      edp_shard_size,
      shard_dim,
      ", flattened" if getattr(holder, "layer_shapes", None) else "",
  )


def _segments(
    layers: nn.ModuleDict, segment_lengths: tuple[int, ...]
) -> list[nn.ModuleDict]:
    """Splits ``layers`` into consecutive runs of ``segment_lengths`` layers.

    No lengths means one run of every layer. Each run keeps the model's keys,
    so errors and checkpoints still say ``layers.<i>``.
    """
    keys = list(layers.keys())
    lengths = segment_lengths or (len(keys),)
    if sum(lengths) != len(keys) or min(lengths) < 1:
        raise ValueError(
            f"segment lengths {list(lengths)} must be positive and add up to "
            f"the model's {len(keys)} layers"
        )
    segments, start = [], 0
    for length in lengths:
        segments.append(
            nn.ModuleDict({k: layers[k] for k in keys[start : start + length]})
        )
        start += length
    return segments


def _apply_stacked_layers(
    model: nn.Module,
    *,
    use_scan: bool,
    save_regions: tuple[str, ...] = (),
    segment_lengths: tuple[int, ...] = (),
    deferred_grad_reduce: tuple[str, ...] = (),
    moe_pipeline: int = 0,
    moe_pipeline_barriers: int = 0,
    cross_layer_moe_carry: bool = False,
    replicate_1d_params: bool = False,
) -> None:
    """Stack the decoder layers' weights, and with ``use_scan`` run them as one.

    Called from the model's own ``__init__`` (see
    :func:`with_tpu_stacked_layers`), so the model is stacked from the moment it
    exists. Everything downstream, sharding included, just sees a model whose
    layer weights happen to have a leading axis. Mutates ``model``.

    What the model has to provide, i.e. the checklist for porting a new one:

    * It runs its layers through its layers container instead of looping over
      them itself, which means its config went through ``tpu_model_class``.
      Stacking works by swapping that container for one that runs the layers out
      of the stacks.
    * The layers are homogeneous or repeat a fixed period at least twice (e.g.
      Qwen3.5's 3 GatedDeltaNet + 1 attention), checked by
      :func:`check_layers_are_stackable`. An MoE's load-balancing buffers are
      the exception; ``LayerStack.run`` passes each layer its own (period 1
      only). A model whose layers come in runs of different shapes
      (DeepSeek-V3: 3 dense, then 58 MoE) passes the run lengths as
      ``segment_lengths``. Each run gets its own stacks, on its own holder, and
      its own ``scan``; each
      run only has to be homogeneous or periodic.
    * The layer signature is ``(h, *args)``, where ``h`` is the hidden state and
      layer ``i`` takes layer ``i-1``'s output. ``h`` is the only argument that
      changes between layers; ``*args`` (RoPE cache, attention masks) has to be
      the same for all of them.
    * ``model.init_states`` exists and is where the weights are initialized. It
      gets wrapped so the per-layer views are up while it runs.

    Two more requirements apply with ``use_scan``, and they come from ``scan``
    rather than from the stack:

    * The layer must not mutate its inputs. ``scan`` is a higher-order op, and a
      body that writes to what it was handed raises
      ``UncapturedHigherOrderOpError`` at trace time.
    * The step has to be traced: ``--compile.mode=aot_fx_trace``.
      Eager ``scan`` doesn't materialize on TPU.

    What does and does not change:

    * ``state_dict()``, ``load_state_dict()`` and the on-disk model checkpoint
      keep the unrolled ``layers.i.<p>`` keys, so a checkpoint moves freely
      between a stacked and an unstacked run. ``assign=True`` is the exception,
      and is refused.
    * ``named_parameters()`` does *not*. It reports the stacks, under
      ``layer_stacks.<mangled>``, and the per-layer attributes no longer exist.
      Anything keyed off live parameter names sees the difference; see the
      module docstring.

    With ``use_scan=False`` the layers still run one at a time, just out of the
    stacks. That's the storage change without the loop change, which is what the
    reshard and checkpoint tests compare against.
    """
    if use_scan:
        # Here because every scanning model comes through here. Without the
        # patch the backward reverses by copy and OOMs some steps later, so
        # fail at build time instead.
        from torchtitan.experiments.tpu.components.scan_backward_patch import (  # pylint: disable=g-import-not-at-top
            apply_scan_reverse_backward_patch,
        )

        if not apply_scan_reverse_backward_patch():
            raise RuntimeError(
                "scanned decoder layers need the scan backward patch and it did"
                " not install; the warning above says which case this is."
            )
        # Let scan run under torch.autocast("tpu"), as PyTorch already does for
        # CUDA; autocast still casts the ops inside the body. Remove once
        # PyTorch's HOP fallthrough list includes AutocastPrivateUse1.
        autocast_tpu = torch._C.DispatchKey.AutocastPrivateUse1
        if autocast_tpu not in scan_op.py_kernels:
            scan_op.fallthrough(autocast_tpu)

    # Only a rewritten model calls its layers container. A stock `Decoder`
    # loops over the layers directly, so it would ignore the stacks and
    # quietly train nothing.
    if not runs_layer_loop(model):
        raise TypeError(
            f"{type(model).__name__} does not run its layers through its "
            "layers container, so stacking them would have no effect; the "
            "model config has to go through `tpu_model_class` first."
        )
    if cross_layer_moe_carry and not use_scan:
        raise ValueError("compile.scan_moe_cross_layer requires use_scan=True")
    segments = _segments(model.layers, segment_lengths)
    stacks = []
    any_routed_stack = False
    for i, layers in enumerate(segments):
        # One segment keeps the plain name, so existing models are unchanged.
        # Each holder is its own module, and the sharding code finds every
        # holder by walking `model.modules()`.
        suffix = "" if len(segments) == 1 else f"_{i}"
        holder = LayerStackHolder(replicate_1d_params=replicate_1d_params)
        setattr(model, STACK_ATTR + suffix, holder)
        expert_holder = LayerStackHolder()
        stack = LayerStack(
            layers,
            holder,
            expert_holder,
            moe_pipeline=moe_pipeline,
            moe_pipeline_barriers=moe_pipeline_barriers,
        )
        stack.unregister_and_allocate()
        if (
            LAYER_OUTPUT in save_regions
            and stack.period == 1
            and not cross_layer_moe_carry
        ):
            raise ValueError(
                f"save region {LAYER_OUTPUT!r} needs layers that repeat with a "
                "period > 1 (or compile.scan_moe_cross_layer=True); a "
                "one-layer scan body already saves its input"
            )
        templates = list(stack.layers.values())[: stack.period]
        stack_has_routed = any(_has_routed_ep_experts(t) for t in templates)
        if cross_layer_moe_carry and stack_has_routed:
            any_routed_stack = True
            if stack.period > 1:
                raise ValueError(
                    "compile.scan_moe_cross_layer requires period=1 routed "
                    f"MoE segments (got period={stack.period} for layers "
                    f"{next(iter(layers.keys()))}-{next(reversed(layers.keys()))})"
                )
        if expert_holder._parameters:
            setattr(model, EXPERT_STACK_ATTR + suffix, expert_holder)
        else:
            stack.expert_holder = None
        stack.install(model)
        stacks.append(stack)
        logger.info(
            "Stacked %d weights across layers %s-%s (period %d), run as a %s",
            len(stack.entries),
            next(iter(layers.keys())),
            next(reversed(layers.keys())),
            stack.period,
            "scan" if use_scan else "loop",
        )
    if cross_layer_moe_carry and not any_routed_stack:
        raise ValueError(
            "compile.scan_moe_cross_layer requires TPU routed experts "
            "(TpuRoutedExperts or ep_dispatch_ag_stage) in at least one scan "
            "segment"
        )
    if use_scan:
        # Logged because `compile.memory_policy` does not reach the
        # body's nodes; only `save_regions` does. See `scan_remat_policy`.
        has_moe = any(isinstance(m, MoE) for m in model.layers.modules())
        logger.info(
            "Decoder layers run as %d scan(s): the body recomputes everything "
            "but %ssave regions %s",
            len(stacks),
            "its MoE expert counts (if all-reduced) and " if has_moe else "",
            list(save_regions),
        )
    # Checked here, at build time: a misspelt name would otherwise defer
    # nothing and look like a run with no effect.
    stacked_names = {n for stack in stacks for n in stack.names}
    unknown = set(deferred_grad_reduce) - stacked_names
    if unknown:
        raise ValueError(
            f"compile.scan_deferred_grad_reduce names {sorted(unknown)}, which "
            f"are not stacked layer parameters; those are {sorted(stacked_names)}"
        )
    # The container holds the same layer modules, so each stack's `layers`
    # keeps working and is deliberately not repointed at it.
    model.layers = StackedLayers(
        model.layers,
        stacks,
        use_scan=use_scan,
        save_regions=save_regions,
        deferred_grad_reduce=deferred_grad_reduce,
        cross_layer_moe_carry=cross_layer_moe_carry,
        replicate_1d_params=replicate_1d_params,
    )


@functools.cache
def _stacked_model_class(
    config_cls: type,
    use_scan: bool,
    save_regions: tuple[str, ...] = (),
    segment_lengths: tuple[int, ...] = (),
    deferred_grad_reduce: tuple[str, ...] = (),
    moe_pipeline: int = 0,
    moe_pipeline_barriers: int = 0,
    cross_layer_moe_carry: bool = False,
    replicate_1d_params: bool = False,
) -> type:
    """Build the ``Stacked<Model>`` subclass that stacks itself on construction.

    It subclasses whatever layer-loop class ``tpu_model_class`` builds, because
    the model has to run its layers through its layers container for stacking to
    do anything. Its ``__init__`` builds the model as usual and then stacks it.

    One class per (config class, ``use_scan``, ``save_regions``,
    ``segment_lengths``, ``deferred_grad_reduce``, ``moe_pipeline``,
    ``moe_pipeline_barriers``, ``cross_layer_moe_carry``,
    ``replicate_1d_params``), cached.
    """
    base = tpu_model_class(config_cls)

    def __init__(self, *args, **kwargs):
        base.__init__(self, *args, **kwargs)
        _apply_stacked_layers(
            self,
            use_scan=use_scan,
            save_regions=save_regions,
            segment_lengths=segment_lengths,
            deferred_grad_reduce=deferred_grad_reduce,
            moe_pipeline=moe_pipeline,
            moe_pipeline_barriers=moe_pipeline_barriers,
            cross_layer_moe_carry=cross_layer_moe_carry,
            replicate_1d_params=replicate_1d_params,
        )

    def parallelize(self, **kwargs):
        if use_scan:
            from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (  # pylint: disable=g-import-not-at-top
                configure_simple_fsdp_shard_dims,
            )

            pdims = kwargs.get("parallelism_context")
            shard_expert_stacks(
                self,
                parallelism_context=pdims,
                training=kwargs.get("training"),
            )
            configure_simple_fsdp_shard_dims(self, pdims)
        model = base.parallelize(self, **kwargs)
        if use_scan:
            for holder in model.modules():
                if hasattr(holder, "build_split_meshes"):
                    holder.build_split_meshes()
        return model

    def get_nparams_and_flops(
        self, model: nn.Module, seq_len: int
    ) -> tuple[int, int]:
        """Count on the unstacked model this config describes.

        Stacking moves each layer's weights out of the layer's modules into one
        tensor per weight. Upstream's active-parameter count applies the top-k
        discount to the parameters an MoE module owns, so on a stacked model it
        would count every expert as active (7.6x the FLOPs on the Qwen3-235B
        scan proxy). FLOPs depend on the model, not on how its weights are
        stored, so count on an unstacked build of the same config. It is built
        on the meta device: no memory, no initialization.
        """
        del model
        unstacked_config = derive(self, base.Config)
        with torch.device("meta"):
            unstacked = unstacked_config.build()
        return unstacked_config.get_nparams_and_flops(unstacked, seq_len)

    name = f"{'Scanned' if use_scan else 'Stacked'}{base.__name__}"
    return model_subclass(
        base,
        base.Config,
        name,
        config_body={"get_nparams_and_flops": get_nparams_and_flops},
        __init__=__init__,
        parallelize=parallelize,
    )


def with_tpu_stacked_layers(
    model_config: Decoder.Config,
    *,
    use_scan: bool,
    save_regions: tuple[str, ...] = (),
    segment_lengths: tuple[int, ...] = (),
    deferred_grad_reduce: tuple[str, ...] = (),
    moe_pipeline: int = 0,
    moe_pipeline_barriers: int = 0,
    cross_layer_moe_carry: bool = False,
    replicate_1d_params: bool = False,
) -> Decoder.Config:
    """Put ``model_config`` on a model that arrives already stacked.

    Stacking is a property of the model, not of how it gets parallelized. The
    model is built stacked, and ``apply_simple_fsdp`` then shards the stacks it
    finds like any other parameter, on the axis ``_fsdp_shard_dim`` names above.
    Nothing in the parallelize path has to know that stacking exists.

    ``use_scan`` additionally runs the layers as one ``scan`` rather than one
    at a time; it is fixed at construction because it decides which container
    ``model.layers`` becomes. ``save_regions`` names the regions the scan body
    keeps for backward; see ``scan_remat_policy``. ``segment_lengths`` splits
    the layers into consecutive runs, each stacked and scanned on its own, for
    models whose layers are not all the same shape; empty means one run.
    ``deferred_grad_reduce`` names per-layer parameters whose gradient
    reduce-scatter moves to the next backward scan step; see
    ``LayerStack._defer_grad_reduce``.
    ``moe_pipeline`` and ``moe_pipeline_barriers`` are
    ``compile.scan_moe_pipeline`` and ``compile.scan_moe_pipeline_barriers``.
    ``cross_layer_moe_carry`` enables cross-layer 2-microbatch MoE combine
    reduce-scatter carry across period-1 routed MoE segments.

    Builds on :func:`tpu_model_class`, and has to be applied in the same place
    and for the same reasons; see its docstring.
    """
    return derive(
        model_config,
        _stacked_model_class(
            type(model_config),
            use_scan,
            save_regions,
            segment_lengths,
            deferred_grad_reduce,
            moe_pipeline,
            moe_pipeline_barriers,
            cross_layer_moe_carry,
            replicate_1d_params,
        ).Config,
    )
