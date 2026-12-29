# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TpuGraphTrainer subclass for TPU with optional optimizer compilation.

Note there are 2 ways of compiling the optimizer graph on TPU:
1. Together with fwd+bwd+loss (when ``optimizer_compile='in_graph'``):
   TpuGraphTrainingEngine directly traces the fused step,
   accessing the functional AdamW math and state buffer helpers from
   `torchtitan.experiments.tpu.compiled_optimizers.functional`.
2. As a separate graph (when ``optimizer_compile='separate_graph'`` on either
   TPU trainer): `apply_compiled_optimizer` handles DTensor subclass
   wrapping/unwrapping and compiles `optimizer.step()` as a standalone graph,
   reusing the same functional AdamW math.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import enum
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
import logging
import os
from typing import Any, cast, NamedTuple

import torch
import torch.utils._pytree as pytree
from torch import nn
from torch.distributed.tensor import DTensor, Replicate

from torchtitan.components.data.types import TrainingMicrobatch
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optim.optimizer import (
    collect_moe_routing_metric_tensors,
    set_moe_routing_metric_tensors,
)
from torchtitan.distributed import utils as dist_utils
from torchtitan.experiments.graph_trainer.configs import (
    GraphTrainerCompileConfig,
    to_graph_trainer_config,
)
from torchtitan.experiments.graph_trainer.trainer import (
    FwdBwdOutputs,
    GraphTrainer,
    GraphTrainingEngine,
)
from torchtitan.experiments.tpu.components.static_tokens import static_random_tokens
from torchtitan.experiments.tpu import goodput
from torchtitan.experiments.tpu.checkpointer import mtc_dcp
from torchtitan.experiments.tpu.compiled_optimizers.separate_graph import (
    apply_compiled_optimizer,
)
from torchtitan.experiments.tpu.components.grad_norm import CompiledGradNorm
from torchtitan.experiments.tpu.graph_trainer.config import (
    TpuGraphTrainerCompileConfig,
    apply_tpu_graph_trainer_model_transforms,
    maybe_use_maxtext_flops,
)
from torchtitan.experiments.tpu.graph_trainer.graph_split import (
    GraphSplitter,
)
from torchtitan.experiments.tpu.graph_trainer.mfu_benchmark import MfuBenchmark
from torchtitan.experiments.tpu.graph_trainer.tpu_backend_pass import (
    PASS_PIPELINE_REGISTRY,
    construct_tpu_forward_pass_pipeline,
    construct_tpu_transform_passes,
    register as register_tpu_pipeline,
)
from torchtitan.experiments.tpu.profiling.step_marker import training_step_marker
from torchtitan.experiments.tpu.tpu_job_config import (
    align_model_context_length,
    TPUTrainerConfig,
)
from torchtitan.experiments.tpu.parallelize import install_tpu_parallelize
from torchtitan.experiments.tpu.utils import split_optimizers_by_mesh
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.protocols.model import BaseModel
from torchtitan.training_engine import ForwardBackwardResult, TrainingEngine

logger = logging.getLogger(__name__)


_TRACE_CACHE_KEY_ARGS = ("inputs", "labels", "global_valid_tokens", "extra_kwargs")


# Non-tensor values allowed in the trace cache key: compared by value, or singletons
# (dtype, device, enum members), so an equal value hits the cache on every step.
_PLAIN_KEY_TYPES = (bool, int, float, str, type(None), torch.dtype, torch.device, enum.Enum)


class FwdOutputs(NamedTuple):
    """Outputs of the traced forward-only step (``make_fwd_step``)."""

    loss: torch.Tensor
    # Whatever the loss function returned next to the loss, e.g. per-token
    # log-probs for an RL old-log-prob or reference pass.
    loss_metrics: Any


def make_fwd_step(model, loss_fn):
    """Return a plain function that traces the model forward and the loss, without backward.

    For passes that only need the loss function's outputs (e.g. RL old-log-prob
    or reference-model log-probs, or validation). It runs under
    ``torch.no_grad()``, so the traced graph has no autograd and keeps no
    activations for a backward. MoE routing metrics are not collected: they
    describe the training step's batch.
    """
    from torchtitan.experiments.graph_trainer.common_utils import (
        compute_annotated_loss,
    )

    def fwd_step(inputs, labels, global_valid_tokens, extra_kwargs):
        with torch.no_grad():
            pred = model(inputs, **extra_kwargs)
            loss, loss_metrics = compute_annotated_loss(
                loss_fn,
                pred,
                labels,
                {"global_valid_tokens": global_valid_tokens},
            )
        return FwdOutputs(loss, loss_metrics)

    return fwd_step


def forward_cache_key(cache_tag: Any, input_key: Any) -> Any:
    """Trace-cache key of a forward-only step; never equal to a training step's key."""
    return ("forward", cache_tag, input_key)


@contextlib.contextmanager
def _forward_only_trace_mode(model: nn.Module) -> Iterator[None]:
    """Trace a forward-only graph in eval mode and without EP step-stat collection.

    Eval mode, as TorchTitan's validator runs forward-only passes: a forward-only
    pass has no backward or optimizer step, so the training-only bookkeeping that
    modules run when ``training`` is set (the MoE router's load-balancing counter
    and aux loss, QK-clip statistics, the scanned layer stack's gradient checks,
    and module attributes those branches set) must not be traced. EP drop and
    load stats are recorded whenever ``collect_ep_drop_stats`` /
    ``collect_ep_load_stats`` is set, whatever the mode, and would leave
    trace-time tensors on the modules (and a load-stats scan output), so those
    are turned off too. All are restored right after tracing; the traced graph
    does not read them at run time, so the forward graph is the same whatever
    the caller's ``model.training``. Models whose training-mode forward computes differently
    (e.g. Kimi K3's quantile-balanced router, dropout) produce eval-mode outputs.
    """
    modules = list(model.modules())
    training = [module.training for module in modules]
    stat_flags = ("collect_ep_drop_stats", "collect_ep_load_stats")
    stat_modules = [
        (module, flag)
        for module in modules
        for flag in stat_flags
        if getattr(module, flag, False)
    ]
    try:
        model.eval()
        for module, flag in stat_modules:
            setattr(module, flag, False)
        yield
    finally:
        for module, was_training in zip(modules, training):
            module.training = was_training
        for module, flag in stat_modules:
            setattr(module, flag, True)


def _leaf_cache_signature(leaf: Any) -> Any:
    if isinstance(leaf, torch.Tensor):
        # Everything the trace depends on: make_fx fakeifies inputs with their
        # strides and requires_grad, and minimal_fx_tracer unwraps a DTensor to
        # its local shard and stores its layout. A DTensor's shape is global, so
        # its mesh and placements must be keyed too.
        signature = (
            torch.Tensor,
            tuple(leaf.shape),
            leaf.dtype,
            leaf.device.type,
            tuple(leaf.stride()),
            leaf.requires_grad,
        )
        if isinstance(leaf, DTensor):
            signature += (leaf.device_mesh, tuple(leaf.placements))
        return signature
    if not isinstance(leaf, _PLAIN_KEY_TYPES):
        # Anything else (e.g. an options object or a closure rebuilt every step)
        # may compare by identity, so equal inputs would miss the cache each step.
        raise TypeError(f"{type(leaf).__qualname__} is not a plain value type")
    # Key by value, not by hash(leaf): the dict compares keys with ==, so values
    # whose hashes collide (e.g. hash(-1) == hash(-2)) still get separate traces.
    return (type(leaf), leaf)


def _flatten_with_path_text(tree: Any) -> tuple[list[tuple[str, Any]], Any]:
    """``([(readable path, leaf), ...], spec)`` of ``tree``; ``leaf #i`` paths if keys are unavailable."""
    try:
        flat, spec = pytree.tree_flatten_with_path(tree)
        return [
            (_TRACE_CACHE_KEY_ARGS[path[0].idx] + pytree.keystr(path[1:]), leaf)
            for path, leaf in flat
        ], spec
    except Exception:  # a custom pytree node registered without key support
        flat, spec = pytree.tree_flatten(tree)
        return [(f"leaf #{index}", leaf) for index, leaf in enumerate(flat)], spec


def _format_leaf_signature(signature: Any) -> str:
    if signature[0] is torch.Tensor:
        _, shape, dtype, _device, stride, requires_grad, *dtensor = signature
        text = f"shape {tuple(shape)} {str(dtype).removeprefix('torch.')}"
        # Only the parts that differ from a plain contiguous input, to keep it short.
        if stride != _contiguous_stride(shape):
            text += f" stride {stride}"
        if requires_grad:
            text += " requires_grad"
        if dtensor:
            mesh, placements = dtensor
            names = f" {mesh.mesh_dim_names}" if mesh.mesh_dim_names else ""
            text += (
                f" mesh {tuple(mesh.shape)}{names}"
                f" placements ({', '.join(repr(p) for p in placements)})"
            )
        return text
    return repr(signature[1])[:60]


def _contiguous_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    stride, step = [], 1
    for size in reversed(shape):
        stride.append(step)
        step *= max(size, 1)
    return tuple(reversed(stride))


class _TraceCacheKey(NamedTuple):
    """``TpuGraphTrainer._trace_cache_key``: compares and hashes as a plain tuple.

    ``leaves`` holds ``(readable path, signature)`` per input leaf. Paths follow
    from ``spec``, so they never make equal inputs miss; they let a cache miss
    name the changed leaves without recomputing anything.
    """

    spec: Any
    leaves: tuple[tuple[str, Any], ...]


def _key_summary(key: Any) -> list[tuple[str, str]] | None:
    """``[(path, short signature), ...]`` of the ``_TraceCacheKey`` in ``key``.

    Callers may wrap the key (e.g. ``(tag, key)`` for a forward-only step, or a
    subclass adding a slot length), so nested tuples are searched.
    """
    if isinstance(key, _TraceCacheKey):
        return [(path, _format_leaf_signature(sig)) for path, sig in key.leaves]
    if isinstance(key, tuple):
        for part in key:
            summary = _key_summary(part)
            if summary is not None:
                return summary
    return None


def _describe_key_change(
    new: list[tuple[str, str]] | None, old: list[tuple[str, str]] | None
) -> str:
    """What differs between two input summaries (``[(path, short signature), ...]``).

    E.g. ``extra_kwargs['attention_masks'].max_q: 1530 -> 1700``; for the first
    graph, the inputs themselves. Used instead of the full key, whose pytree
    structure and values can be kilobytes long.
    """
    if new is None:
        return "new inputs"
    if old is None:
        return ", ".join(f"{path} {sig}" for path, sig in new)
    if [path for path, _ in new] != [path for path, _ in old]:
        return "input structure changed"
    changed = [f"{path}: {o} -> {n}" for (path, n), (_, o) in zip(new, old) if n != o]
    return "; ".join(changed) or (
        "inputs unchanged (a caller-added part of the key changed, e.g. a row-slot length)"
    )


class TpuGraphTrainingEngine(GraphTrainingEngine):
    """Branched specialization of GraphTrainingEngine for TPU/PJRT execution.

    Core Extensions and Overrides over GraphTrainingEngine:
    1. __init__ / _initialize_*:
       - Registers TPU pass pipeline (PASS_PIPELINE_REGISTRY["tpu"]).
       - Initializes compiled optimizer or optimizer-in-graph state.
    2. _make_fx_forward_backward_microbatch (Overridden):
       - Lowers joint fwd+loss+bwd trace applying PASS_PIPELINE_REGISTRY["tpu"]
         graph passes, optionally through GraphSplitter.
    3. _preprocess_microbatch_groups / _forward_backward_body / optim_step
       (Overridden conditionally):
       - Without PP, run upstream's eager TrainingEngine path (the GraphRuntime
         is a GPU construct) with the fx trace as the per-microbatch body.
       - Use the fused optimizer path when optimizer_compile='in_graph': the
         joint graph already applied AdamW, so optim_step only advances the LR
         scheduler and the step counter.

    New TPU/PJRT Methods:
    - _register_optimizer_buffers: Registers persistent in-graph optstate buffers.
    - _fwd_bwd_adamw_microbatch: Joint fwd+loss+bwd+opt execution.
    """

    config: "TpuGraphTrainer.Config"

    def __init__(
        self,
        config: "TpuGraphTrainer.Config",
        *,
        model_config: Any,
        max_num_documents: int | None,
        output_dir: str,
    ) -> None:
        # Ensure the 'tpu' pass pipeline is registered before the engine
        # validates, traces or compiles anything.
        register_tpu_pipeline()
        super().__init__(
            config,
            model_config=model_config,
            max_num_documents=max_num_documents,
            output_dir=output_dir,
        )
        # Trace cache for aot_fx_trace: _trace_cache_key(...) -> traced step, at
        # most compile.max_traced_shapes entries. XLA compiles static shapes, so
        # each input signature gets its own executable. _select_active_trace
        # makes an entry the active trace (self._traced_step, run with
        # run_traced; the TPU paths never use GraphTrainer's _graph_runner), and
        # _cache_active_trace saves it.
        self._trace_cache: dict[Any, Any] = {}
        if config.compile.dual_sc_collectives.enabled:
            from torchtitan.experiments.tpu.graph_trainer.mlir_passes.dual_sc_collectives import (  # pylint: disable=g-import-not-at-top
                register_parallel_meshes,
            )

            register_parallel_meshes(
                self.parallelism_context.world_mesh,
                self.parallelism_context._global_meshes,
                self.parallelism_context._single_axis_meshes,
            )
        self._optimizer_in_graph = config.compile.optimizer_compile == "in_graph"
        if self._optimizer_in_graph and self.parallelism_context.pp_enabled:
            raise ValueError(
                "optimizer_compile='in_graph' does not support pipeline "
                "parallelism or gradient accumulation."
            )
        if self._optimizer_in_graph and config.sdc_replayer is not None:
            raise ValueError(
                "sdc_replayer is not supported with "
                "compile.optimizer_compile='in_graph': the joint graph updates "
                "the parameters, which SDC replay does not restore."
            )
        self._optimizer_separate_graph = (
            config.compile.optimizer_compile == "separate_graph"
        )
        self._compiled_grad_norm = (
            CompiledGradNorm() if config.compile.compile_grad_norm else None
        )
        self._graph_splitter = GraphSplitter.from_trainer_config(
            config,
            optimizer_in_graph=self._optimizer_in_graph,
        )
        self._opt_state_registered = False
        self._optstate_param_fqns: list[str] = []
        self._optstate_fqn_to_canonical: dict[str, str] = {}
        # Capacity-bounded EP: compiled steps return each MoE layer's dropped
        # and total routes as one extra output, kept here for logging. Enabled
        # once the model is built (``_initialize_model``).
        self._ep_drop_stats_L2: torch.Tensor | None = None
        # `ep_overflow_mode="chunked"` layers: routes their overflow tail ran.
        self._ep_overflow_L: torch.Tensor | None = None
        # Receiving-rank routes (`valid + dropped + overflow`) per layer.
        self._ep_received_L: torch.Tensor | None = None
        self._ep_drop_stats_enabled = False
        self._last_grad_norm: torch.Tensor | None = None
        # `tpu_config.log_required_ep_capacity_factor`: compiled steps also
        # return each MoE layer's most-loaded token chunk, logged on metrics
        # steps as the required capacity factor.
        self._ep_load_stats_L2: torch.Tensor | None = None
        self._ep_load_stats_enabled = False
        # Models with aux losses: compiled steps return each ``AuxLoss``
        # buffer in the loss metrics (``_with_aux_loss_outputs``). Enabled
        # once the model is built (``_initialize_model``).
        self._aux_loss_outputs_enabled = False
        # Fork divergence from upstream pytorch/torchtitan: upstream's
        # GraphTrainingEngine runs PP=1 through ``GraphRuntime`` (#4666). The
        # TPU engine keeps tracing the whole step itself, so it owns the lazy
        # trace state and the trace-input hooks upstream dropped.
        self._traced_step = None
        self._trainable_params: tuple[torch.Tensor, ...] | None = None
        # The loss function's metrics from the latest forward_backward_step
        # (``FwdBwdOutputs.loss_metrics``); with gradient accumulation, the
        # last microbatch's.
        self.last_loss_metrics: Any = None

    def _initialize_distributed_runtime(self) -> None:
        """Records process group and device setup as goodput TPU init.

        Also starts goodput training preparation, which covers model build,
        parallelization and compilation setup. It ends when checkpoint load
        starts (load is recorded as checkpoint restore), or at the first train
        step.
        """
        with goodput.maybe_record(goodput.GoodputEvent.TPU_INIT):
            super()._initialize_distributed_runtime()
        goodput.start_training_preparation()

    def _initialize_forward_backward(self) -> None:
        if self.parallelism_context.pp_enabled:
            super()._initialize_forward_backward()
            return
        TrainingEngine._initialize_forward_backward(self)

    def _get_trainable_parameters(
        self,
        model: nn.Module,
    ) -> tuple[torch.Tensor, ...]:
        if self._trainable_params is None:
            self._trainable_params = tuple(
                parameter
                for _, parameter in model.named_parameters(remove_duplicate=False)
                if parameter.requires_grad
            )
        return self._trainable_params

    def _non_pp_forward_backward_microbatch(
        self,
        *,
        inputs: Any,
        labels: Any,
        model_kwargs: Any,
        loss_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        model = self.model_parts[0]
        params = self._get_trainable_parameters(model)
        loss_kwargs = dict(loss_kwargs)
        global_valid_tokens = loss_kwargs.pop("global_valid_tokens")
        if loss_kwargs:
            raise ValueError(
                "TpuGraphTrainingEngine does not support extra loss_kwargs: "
                f"{sorted(loss_kwargs)}"
            )
        return self._make_fx_forward_backward_microbatch(
            model,
            inputs,
            labels,
            global_valid_tokens,
            params,
            model_kwargs,
        )

    def _load_precompiled_fx_trace(
        self,
        model: nn.Module,
        runtime_args: tuple[Any, ...],
    ) -> None:
        """Load a precompiled aot_fx_trace artifact from disk.

        Upstream's GraphTrainingEngine lost this with GraphRuntime (#4666); the
        TPU engine still runs the traced step itself.
        """
        from torchtitan.experiments.graph_trainer.precompile import (
            _FX_TRACE_ARTIFACT_KEY,
            compute_config_fingerprint,
            flatten_runtime_inputs,
            get_spmd_precompile_meshes,
            precompile_fx_trace_load,
        )
        from torchtitan.experiments.graph_trainer.storage import DiskStorageAdapter

        compile_config = self.config.compile
        storage = DiskStorageAdapter(compile_config.precompile_artifact_dir)

        if not storage.exists(_FX_TRACE_ARTIFACT_KEY):
            raise ValueError(
                f"Precompiled fx_trace artifact not found at "
                f"'{compile_config.precompile_artifact_dir}/{_FX_TRACE_ARTIFACT_KEY}'. "
                "Run precompile_main first."
            )

        config_fingerprint = compute_config_fingerprint(
            model, compile_config, self.parallelism_context
        )
        precompile_meshes = get_spmd_precompile_meshes(self.parallelism_context)

        self._traced_step = precompile_fx_trace_load(
            storage,
            expected_fingerprint=config_fingerprint,
            example_inputs=flatten_runtime_inputs(
                model,
                runtime_args,
                {},
                precompile_meshes=precompile_meshes,
            ),
        )

    def _build_model(self) -> BaseModel:
        model = super()._build_model()
        # TPU model patches, right before the model parallelizes itself.
        install_tpu_parallelize(model, self.config)
        return model

    def _initialize_model(
        self,
        *,
        compile_config: Any,
        hf_assets_path: str,
        create_seed_checkpoint: bool = False,
    ) -> None:
        super()._initialize_model(
            compile_config=compile_config,
            hf_assets_path=hf_assets_path,
            create_seed_checkpoint=create_seed_checkpoint,
        )
        # Only dump weight/buffer statistics when debug logging is explicitly
        # enabled per review comment.
        if logger.isEnabledFor(logging.DEBUG):
            _dump_weight_stats(self.model_parts)
        self._ep_drop_stats_enabled = self._configure_ep_drop_stats()
        self._ep_load_stats_enabled = self._configure_ep_load_stats()
        self._aux_loss_outputs_enabled = self._configure_aux_loss_outputs()

    def _ep_step_stats_unavailable(
        self, *, allow_stacked: bool = False
    ) -> str | None:
        """Why a compiled step can't return per-layer EP stats, or ``None``."""
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (  # pylint: disable=g-import-not-at-top
            StackedLayers,
        )

        if self.config.compile.precompile_artifact_dir:
            return "a precompiled step does not return them"
        if not allow_stacked and any(
            isinstance(module, StackedLayers)
            for part in self.model_parts
            for module in part.modules()
        ):
            return "stacked layers all run through layer 0's modules"
        return None

    def _register_optimizer_hooks(self, optimizers) -> None:
        self.model_cls._register_optimizer_hooks(
            optimizers, self.model_parts, self.parallelism_context
        )
        # Under EP, split optimizer param groups by device mesh, before the
        # engine builds the LR schedulers and the checkpointer.
        split_optimizers_by_mesh(optimizers)

    def _initialize_optim(self) -> None:
        self.optim = self.config.optim.build(
            model_parts=self.model_parts,
            parallelism_context=self.parallelism_context,
            training_steps=self.config.training.steps,
            pp_has_last_stage=self.pp_has_last_stage,
            post_optimizer_build=self._register_optimizer_hooks,
        )
        if self._optimizer_in_graph:
            for opt in self.optim.optimizers.optimizers:
                for group in opt.param_groups:
                    group["capturable"] = True
        if self._optimizer_separate_graph:
            apply_compiled_optimizer(self)
        if self._compiled_grad_norm is not None:
            # Upstream's Optim clips in its own ``clip_grad_norm`` hook (fork
            # addition); route it through the compiled DTensor-aware norm.
            compiled_grad_norm = self._compiled_grad_norm
            optim = self.optim
            optim.clip_grad_norm = lambda: compiled_grad_norm.clip_grad_norm_(
                optim.parameters, optim.config.max_norm
            )

    def _preprocess_microbatch_groups(
        self,
        microbatch_groups: list[list[TrainingMicrobatch]],
    ) -> list[tuple[Any, ...]]:
        """Preprocess for the TPU fx path; GraphRuntime inputs only under PP."""
        if self._optimizer_in_graph:
            if self.parallelism_context.pp_enabled:
                raise ValueError(
                    "optimizer_compile='in_graph' does not support pipeline "
                    "parallelism or gradient accumulation."
                )
            # The joint AdamW graph preprocesses its own microbatch, so hand the
            # raw microbatches through.
            if len(microbatch_groups) != 1 or len(microbatch_groups[0]) != 1:
                raise ValueError(
                    "optimizer_compile='in_graph' does not support pipeline "
                    "parallelism or gradient accumulation."
                )
            if microbatch_groups[0][0].loss_kwargs():
                raise ValueError(
                    "TpuGraphTrainingEngine does not support per-microbatch "
                    "loss arguments."
                )
            return [(microbatch_groups[0][0],)]
        from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len
        from torchtitan.experiments.tpu.distributed.cp_attention import (
            get_model_cp_headtail_stripes,
            set_cp_headtail_stripes,
        )

        with (
            set_unflatten_seq_len(self.config.training.max_context_length),
            set_cp_headtail_stripes(
                get_model_cp_headtail_stripes(getattr(self.config, "model", None))
            ),
        ):
            if self.parallelism_context.pp_enabled:
                return super()._preprocess_microbatch_groups(microbatch_groups)
            return TrainingEngine._preprocess_microbatch_groups(
                self, microbatch_groups
            )

    def _forward_backward_body(
        self,
        microbatch_groups: list[tuple[Any, ...]],
        global_valid_tokens: torch.Tensor,
        *,
        defer_fsdp_gradient_reduction: bool,
    ) -> ForwardBackwardResult:
        """Run the TPU fx trace (optionally with AdamW inside the graph)."""
        from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len
        from torchtitan.experiments.tpu.distributed.cp_attention import (
            get_model_cp_headtail_stripes,
            set_cp_headtail_stripes,
        )

        with (
            set_unflatten_seq_len(self.config.training.max_context_length),
            set_cp_headtail_stripes(
                get_model_cp_headtail_stripes(getattr(self.config, "model", None))
            ),
        ):
            if self.parallelism_context.pp_enabled:
                return super()._forward_backward_body(
                    microbatch_groups,
                    global_valid_tokens,
                    defer_fsdp_gradient_reduction=defer_fsdp_gradient_reduction,
                )
            if not self._optimizer_in_graph:
                return TrainingEngine._forward_backward_body(
                    self,
                    microbatch_groups,
                    global_valid_tokens,
                    defer_fsdp_gradient_reduction=defer_fsdp_gradient_reduction,
                )
            (microbatch,) = microbatch_groups[0]
            # The joint graph reads the learning rate from a model buffer;
            # refresh it once per optimizer step.
            self._register_optimizer_buffers()
            lr = self.optim.lr_schedulers.schedulers[0].get_last_lr()[0]
            self.model_parts[0]._optstate_lr.fill_(lr)
            loss = self._fwd_bwd_adamw_microbatch(
                microbatch=microbatch,
                global_valid_tokens=global_valid_tokens,
            )
            return ForwardBackwardResult(
                loss.detach(),
                [
                    {k: v.detach().clone() for k, v in self.loss_metrics.items()}
                ],
            )

    def optim_step(self) -> torch.Tensor:
        """Advance the schedule when the joint graph already applied AdamW."""
        if not self._optimizer_in_graph:
            return super().optim_step()
        # The gradient norm is clipped inside the joint graph; return the saved
        # pre-clip norm (reduced if DTensor), or zero when clipping is off.
        grad_norm = self._last_grad_norm
        if grad_norm is None:
            grad_norm = torch.zeros((), device=self.device)
        elif isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        # Match Optim._update's non-finite guard so an in-graph NaN/Inf step
        # halts on the next stream sync before advancing LR/EMA/step counters
        # (note: AdamW already ran inside the joint graph and grad_norm is
        # checked when gradient clipping is enabled).
        step_is_finite = torch.isfinite(grad_norm).all()
        if self.loss is not None:
            loss_is_finite = torch.isfinite(self.loss).all().to(torch.int32)
            # The "loss" mesh is the flattened ("dp", "cp") mesh
            # (ParallelismContext). All-reduce with MIN (matching
            # Optim._update) so a NaN/Inf loss on any DP/CP rank causes all
            # ranks to abort together rather than hanging on a later collective.
            loss_mesh = self.parallelism_context.get_optional_mesh("loss")
            if loss_mesh is not None:
                torch.distributed.all_reduce(
                    loss_is_finite,
                    op=torch.distributed.ReduceOp.MIN,
                    group=loss_mesh.get_group(),
                )
            step_is_finite = loss_is_finite.logical_and(step_is_finite)
        torch._assert_async(
            step_is_finite,
            "Loss or gradient norm is not finite. Stopping before advancing the step.",
        )

        if hasattr(self, "checkpointer"):
            self.checkpointer.maybe_wait_for_staging()
        self.optim.lr_schedulers.step()
        current_step = self.num_completed_steps + 1
        if getattr(self.optim, "ema", None) is not None:
            self.optim.ema.step(current_step)
        self.num_completed_steps = current_step
        return grad_norm

    def _configure_ep_drop_stats(self) -> bool:
        """Turns on dropped-route counts when any MoE layer is capacity-bounded.

        Returns whether they are collected. Warns when they can't be, since a
        capacity-bounded run must report its drop rate.
        """
        from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
            configure_ep_drop_stats,
            ep_capacity_bounded,
        )

        if not ep_capacity_bounded(self.model_parts):
            return False
        unavailable = self._ep_step_stats_unavailable(allow_stacked=True)
        if unavailable is not None:
            logger.warning(
                "[ep_capacity] EP is capacity-bounded, but dropped-route stats "
                f"are unavailable: {unavailable}"
            )
            return False
        return configure_ep_drop_stats(self.model_parts, enabled=True)

    def _configure_ep_load_stats(self) -> bool:
        """Turns on EP load stats for ``log_required_ep_capacity_factor``.

        Returns whether they are collected, and warns when the flag is set but
        they can't be.
        """
        from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
            configure_ep_load_stats,
        )

        if not self.config.tpu_config.log_required_ep_capacity_factor:
            return False
        unavailable = self._ep_step_stats_unavailable(allow_stacked=True)
        if unavailable is None and not configure_ep_load_stats(
            self.model_parts, enabled=True
        ):
            unavailable = "no MoE layer runs a TPU EP transport"
        if unavailable is not None:
            logger.warning(
                "[ep_load] tpu_config.log_required_ep_capacity_factor is set, "
                f"but EP load stats are unavailable: {unavailable}"
            )
            return False
        return True

    def _configure_aux_loss_outputs(self) -> bool:
        """Whether compiled steps return the ``AuxLoss`` buffers for logging.

        Warns when the model has aux losses but their metrics can't be logged;
        their gradients are unaffected.
        """
        if not any(_aux_losses_with_buffer(part) for part in self.model_parts):
            return False
        unavailable = None
        if self.config.compile.precompile_artifact_dir:
            # precompile_main traces the plain loss function.
            unavailable = "a precompiled step does not return them"
        elif self._optimizer_in_graph:
            # It never runs the optimizer pre-hook that zeroes the buffers
            # (``register_aux_loss_zero_hook``), nor logs them.
            unavailable = "the in-graph optimizer step does not log them"
        elif self._optimizer_separate_graph:
            # ``apply_compiled_optimizer`` replaces ``OptimizersContainer.step``,
            # which skips its step pre-hooks, so the buffers are never rolled
            # into the logged metric (it stays 0) nor zeroed.
            unavailable = "the separate-graph optimizer step does not log them"
        if unavailable is not None:
            logger.warning(
                f"[aux_loss] aux-loss metrics are not logged: {unavailable}"
            )
            return False
        return True

    def _pop_aux_loss_outputs(self, model: nn.Module, loss_metrics: Any) -> Any:
        """Unwraps ``_with_aux_loss_outputs``'s ``(metrics, aux_loss_buffers)``.

        Copies each ``AuxLoss`` buffer's in-graph value into the eager buffer
        and returns the loss function's own metrics.
        """
        if not self._aux_loss_outputs_enabled:
            return loss_metrics
        loss_metrics, aux_loss_buffers = loss_metrics
        modules = dict(model.named_modules())
        for fqn, value in aux_loss_buffers.items():
            modules[fqn].instance_acc.copy_(value)
        return loss_metrics

    def _pop_ep_drop_stat_outputs(self, outputs: Any) -> Any:
        """Unwraps ``_with_ep_drop_stat_outputs``'s 4-tuple.

        Keeps ``(stats, overflow, received)`` for logging and returns the
        step's own outputs.
        """
        if not self._ep_drop_stats_enabled:
            return outputs
        outputs, self._ep_drop_stats_L2, overflow, received = outputs
        self._ep_overflow_L = overflow[0] if overflow else None
        self._ep_received_L = received[0] if received else None
        return outputs

    def _maybe_log_ep_drop_stats(self) -> torch.Tensor | None:
        """Logs global, worst-layer, and worst-rank EP dropped-route rates.

        Sums the latest step's per-layer ``[dropped, total]`` route counts over
        every rank holding distinct tokens (the loss mesh, plus tp under EP)
        and logs one line; with gradient accumulation that is the last
        microbatch. Runs on steps ``(1, 5, steps)`` and also on metrics steps
        when ``log_required_ep_capacity_factor`` is enabled (metrics steps
        already wait for the device; with ``log_freq=1`` this adds small
        all-reduces and host copies every step). Returns the summed int64
        ``[n_moe_layers, 2]`` counts on the CPU, or ``None`` when the counts
        aren't collected.
        """
        if not self._ep_drop_stats_enabled:
            return None
        local_L2 = self._ep_drop_stats_L2
        overflow_L = getattr(self, "_ep_overflow_L", None)
        received_L = getattr(self, "_ep_received_L", None)
        if local_L2 is None:
            # Untraced step (compile.mode is not aot_fx_trace): the forward
            # left the counts on the MoE layers.
            from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
                collect_ep_drop_stat_tensors,
                collect_ep_overflow_stat_tensors,
                collect_ep_received_stat_tensors,
            )

            (local_L2,) = collect_ep_drop_stat_tensors(self.model_parts)
            overflow = collect_ep_overflow_stat_tensors(self.model_parts)
            overflow_L = overflow[0] if overflow else None
            received = collect_ep_received_stat_tensors(self.model_parts)
            received_L = received[0] if received else None
        if overflow_L is not None and overflow_L.shape[0] != local_L2.shape[0]:
            # Only some layers are chunked: no per-layer column to attach.
            overflow_L = None
        if received_L is not None and received_L.shape[0] != local_L2.shape[0]:
            received_L = None
        with torch.no_grad():
            # A rank counts dropped routes for the rows it receives and total
            # routes for the tokens it sends, so the sum must span every rank
            # that holds distinct tokens: dp_replicate x dp_shard x cp, the
            # `loss` mesh (None when it has size 1). EP can also span tp
            # (edp_shard * ep = dp_shard * cp * tp), and under EP the tp axis
            # splits the routed tokens like a sequence split (as for upstream's
            # MoE load-balance counts), so tp is summed too when EP is on.
            # Without that split, tp ranks would hold the same tokens and must
            # not be summed; drop stats only exist under EP. pp stages hold
            # different layers and are not summed.
            loss_mesh = self.parallelism_context.get_optional_mesh("loss")
            tp_mesh = (
                self.parallelism_context.get_optional_mesh("tp")
                if self.parallelism_context.ep_enabled
                else None
            )
            tp_pg = tp_mesh.get_group() if tp_mesh is not None else None
            local_counts = local_L2.detach().to(torch.int64)
            # Scan sink buffers start at -1 (see layer_stack). Reduce a
            # per-layer missing flag in the same all-reduce so every rank
            # raises together instead of hanging healthy ranks.
            missing_mask = (local_counts < 0).any(dim=1)
            if overflow_L is not None:
                # Sum the overflow routes in the same all-reduce, as a third
                # column, and split them off afterwards.
                ov_i64 = overflow_L.detach().to(torch.int64)
                missing_mask = missing_mask | (ov_i64 < 0)
                local_counts = torch.cat([local_counts, ov_i64[:, None]], dim=1)
            if received_L is not None:
                missing_mask = missing_mask | (received_L.detach() < 0)
            local_counts = torch.cat(
                [local_counts, missing_mask.to(torch.int64)[:, None]], dim=1
            )
            global_counts = dist_utils.dist_sum_tensor(
                local_counts,
                loss_mesh,
                extra_pg=tp_pg,
            ).cpu()
            missing_L = global_counts[:, -1]
            if (missing_L > 0).any():
                missing = (missing_L > 0).nonzero().flatten().tolist()
                raise RuntimeError(
                    "EP drop stats were not recorded for MoE layer(s) "
                    f"{missing}; a stacked or scanned layer skipped its stats."
                )
            global_L2 = global_counts[:, :2]
            max_rank_str = ""
            if received_L is not None:
                # Per-rank drop rate on the receiving rank (dropped / received),
                # bounded in [0, 100%] and represented as int32 ppm [0, 1_000_000]
                # for a safe all-reduce max on every backend.
                recv_i64 = received_L.detach().to(torch.int64)
                dropped_i64 = local_L2[:, 0].detach().to(torch.int64)
                rank_drop_ppm_L = (
                    torch.where(
                        recv_i64 > 0,
                        (dropped_i64 * 1_000_000) // recv_i64.clamp_min(1),
                        torch.zeros_like(dropped_i64),
                    )
                    .to(torch.int32)
                    .contiguous()
                )
                max_rank_ppm_L = (
                    _dist_max_tensor(
                        rank_drop_ppm_L,
                        loss_mesh,
                        extra_pg=tp_pg,
                    )
                    .cpu()
                    .to(torch.int64)
                )
                max_rank_pct = float(max_rank_ppm_L.max().item()) / 10_000.0
                max_rank_layer_idx = int(max_rank_ppm_L.argmax().item())
                max_rank_str = (
                    f" max_rank_drop_of_received={max_rank_pct:.4f}%"
                    f" (moe_layer={max_rank_layer_idx})"
                )
        dropped_L = global_L2[:, 0].to(torch.float64)
        routes_L = global_L2[:, 1].to(torch.float64)
        total_dropped = int(global_L2[:, 0].sum().item())
        total_routes = int(global_L2[:, 1].sum().item())
        if total_routes <= 0:
            logger.warning(
                f"[ep_capacity] step={self.num_completed_steps} recorded no routed tokens"
            )
            return global_L2
        layer_rates = dropped_L / routes_L.clamp_min(1.0) * 100.0
        max_layer_pct = float(layer_rates.max().item())
        max_layer_idx = int(layer_rates.argmax().item())
        overall_pct = total_dropped / total_routes * 100.0
        logger.info(
            f"[ep_capacity] step={self.num_completed_steps} "
            f"dropped_routes={total_dropped}/{total_routes} "
            f"({overall_pct:.4f}%) "
            f"max_layer_drop={max_layer_pct:.4f}% (moe_layer={max_layer_idx}) "
            f"layers_with_drops={int((dropped_L > 0).sum().item())}"
            f"/{global_L2.shape[0]}{max_rank_str}"
        )
        if overflow_L is not None:
            # Chunked overflow drops nothing; this is the tail's depth.
            overflow_routes_L = global_counts[:, 2].to(torch.float64)
            overflow_rates = overflow_routes_L / routes_L.clamp_min(1.0) * 100.0
            logger.info(
                f"[ep_capacity] step={self.num_completed_steps} "
                f"overflow_routes={int(global_counts[:, 2].sum().item())}"
                f"/{total_routes} "
                f"max_layer_overflow={float(overflow_rates.max().item()):.4f}% "
                f"(moe_layer={int(overflow_rates.argmax().item())})"
            )
        return global_L2

    def _pop_ep_load_stat_outputs(self, outputs: Any) -> Any:
        """Unwraps ``_with_ep_load_stat_outputs``'s ``(outputs, stats)`` pair.

        Keeps the stats for logging and returns the step's own outputs.
        """
        if not self._ep_load_stats_enabled:
            return outputs
        outputs, self._ep_load_stats_L2 = outputs
        return outputs

    def _maybe_log_ep_load_stats(self) -> torch.Tensor | None:
        """Logs each MoE layer's required EP capacity factor for the last step.

        A layer's factor is the smallest ``ep_capacity_factor`` that would have
        dropped none of its routes: its most-loaded token chunk's routes to one
        rank's experts over the chunk's balanced share, maxed over the ranks
        holding distinct tokens (the ranks the drop stats sum over).
        Ring-of-Experts also rounds its buffer up to 1024 rows, so it can keep
        a few more. With gradient accumulation it covers the last microbatch.
        ``median_layer`` is the lower median for an even layer count.
        Returns the max-reduced int64 ``[n_moe_layers, 2]`` ``[routed,
        balanced]`` rows on the CPU, or ``None`` when they aren't collected.
        """
        if not self._ep_load_stats_enabled:
            return None
        local_L2 = self._ep_load_stats_L2
        if local_L2 is None:
            # Untraced step (compile.mode is not aot_fx_trace): the forward
            # left the stats on the MoE layers.
            from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
                collect_ep_load_stat_tensors,
            )

            (local_L2,) = collect_ep_load_stat_tensors(self.model_parts)
        with torch.no_grad():
            # Every EP rank sees its own experts' load, so the max spans the
            # same ranks as the drop-stat sum (see _maybe_log_ep_drop_stats).
            # Row counts fit int32, a safe all-reduce max on every backend.
            loss_mesh = self.parallelism_context.get_optional_mesh("loss")
            tp_mesh = (
                self.parallelism_context.get_optional_mesh("tp")
                if self.parallelism_context.ep_enabled
                else None
            )
            global_L2 = (
                _dist_max_tensor(
                    local_L2.detach().to(torch.int32),
                    loss_mesh,
                    extra_pg=tp_mesh.get_group() if tp_mesh is not None else None,
                )
                .cpu()
                .to(torch.int64)
            )
        if (global_L2 < 0).any():
            # The scan sink buffers start at -1 (see layer_stack).
            missing = (global_L2 < 0).any(dim=1).nonzero().flatten().tolist()
            raise RuntimeError(
                "EP load stats were not recorded for MoE layer(s) "
                f"{missing}; a stacked or scanned layer skipped its stats."
            )
        factor_L = global_L2[:, 0].to(torch.float64) / global_L2[:, 1].to(
            torch.float64
        ).clamp_min(1.0)
        max_layer_idx = int(factor_L.argmax().item())
        per_layer = ",".join(f"{factor:.2f}" for factor in factor_L.tolist())
        logger.info(
            f"[ep_load] step={self.num_completed_steps} "
            f"required_capacity_factor={float(factor_L[max_layer_idx]):.4f} "
            f"(moe_layer={max_layer_idx}) "
            f"median_layer={float(factor_L.median()):.4f} "
            f"per_layer=[{per_layer}]"
        )
        return global_L2

    def _register_optimizer_buffers(self) -> None:
        """Register persistent optstate buffers for the in-graph optimizer."""
        if self._opt_state_registered:
            return
        assert len(self.model_parts) == 1, (
            "optimizer_compile='in_graph' supports exactly one model part."
        )
        model = self.model_parts[0]
        seen_ids: dict[int, str] = {}
        param_fqns: list[str] = []
        fqn_to_canonical: dict[str, str] = {}
        for name, p in model.named_parameters(remove_duplicate=False):
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen_ids:
                fqn_to_canonical[name] = seen_ids[pid]
                continue
            seen_ids[pid] = name
            fqn_to_canonical[name] = name
            param_fqns.append(name)
            parent_path, _, leaf = name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            parent.register_buffer(
                f"_optstate_{leaf}_exp_avg",
                torch.zeros_like(p, requires_grad=False),
                persistent=True,
            )
            parent.register_buffer(
                f"_optstate_{leaf}_exp_avg_sq",
                torch.zeros_like(p, requires_grad=False),
                persistent=True,
            )
        model.register_buffer(
            "_optstate_step",
            torch.zeros((), dtype=torch.float32, device=self.device),
            persistent=True,
        )
        lr0 = float(self.optim.lr_schedulers.schedulers[0].get_last_lr()[0])
        model.register_buffer(
            "_optstate_lr",
            torch.tensor(lr0, dtype=torch.float32, device=self.device),
            persistent=False,
        )
        self._optstate_param_fqns = param_fqns
        self._optstate_fqn_to_canonical = fqn_to_canonical
        self._opt_state_registered = True

    def load_checkpoint(self) -> bool:
        if self._optimizer_in_graph:
            self._register_optimizer_buffers()
        return super().load_checkpoint()

    def forward_step(
        self,
        *,
        input_dict: dict[str, Any],
        global_valid_tokens: torch.Tensor,
        loss_fn: Any = None,
        cache_tag: Any = None,
    ) -> torch.Tensor:
        """Run the traced model forward and loss without backward (``aot_fx_trace`` only).

        For passes that need only the loss function's outputs, e.g. RL
        old-log-prob or reference-model log-probs, read from
        ``self.last_loss_metrics`` afterwards. Gradients, the optimizer,
        ``ntokens_seen``, the EP drop and load stats and the MoE routing
        metrics are untouched: they stay those of the last training step.

        ``loss_fn`` defaults to ``self.loss_fn``. It is traced into the graph,
        which is cached per input signature and ``cache_tag`` in the same
        trace cache as the training step (forward entries count towards
        ``compile.max_traced_shapes``). The cache key does not include
        ``loss_fn`` itself, so a custom ``loss_fn`` needs a ``cache_tag`` that
        names it and changes whenever it would trace differently (e.g. its
        constants); ``cache_tag=None`` is reserved for ``self.loss_fn``.
        """
        from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len
        from torchtitan.experiments.tpu.distributed.cp_attention import (
            get_model_cp_headtail_stripes,
            set_cp_headtail_stripes,
        )
        from torchtitan.protocols.model import BaseModel

        if loss_fn is not None and cache_tag is None:
            raise ValueError(
                "forward_step(loss_fn=...) needs a cache_tag: the loss is traced "
                "into the cached graph, and an untagged custom loss would reuse "
                "the graph cached for another loss function"
            )
        if self.parallelism_context.pp_enabled or self.config.compile.mode != "aot_fx_trace":
            raise NotImplementedError(
                "forward_step needs compile.mode=aot_fx_trace without pipeline parallelism"
            )
        if self.config.compile.precompile_artifact_dir:
            raise NotImplementedError(
                "forward_step does not support compile.precompile_artifact_dir"
            )
        assert len(self.model_parts) == 1
        model = self.model_parts[0]
        if self._optimizer_in_graph:
            # The in-graph optimizer's state buffers are module state, i.e. graph
            # inputs: register them before a forward-only trace so its inputs do
            # not change when the first training step registers them.
            self._register_optimizer_buffers()
        with (
            set_unflatten_seq_len(self.config.training.max_context_length),
            self.parallelism_context.activate_spmd(),
            set_cp_headtail_stripes(
                get_model_cp_headtail_stripes(getattr(self.config, "model", None))
            ),
        ):
            inputs, labels, extra_kwargs = cast(BaseModel, model).preprocess_inputs(
                input_dict,
                parallelism_context=self.parallelism_context,
                parallelism=self.config.parallelism,
            )
            return self._make_fx_forward_step(
                model,
                inputs,
                labels,
                global_valid_tokens,
                extra_kwargs,
                loss_fn=self.loss_fn if loss_fn is None else loss_fn,
                cache_tag=cache_tag,
            )

    def _make_fx_forward_step(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        labels: Any,
        global_valid_tokens: torch.Tensor,
        extra_kwargs: dict[str, Any],
        *,
        loss_fn: Any,
        cache_tag: Any = None,
    ) -> torch.Tensor:
        """Trace (once per cache key), compile with the TPU forward pass pipeline, and run the forward step."""
        from torchtitan.experiments.graph_trainer.make_fx_tracer import (
            minimal_fx_tracer,
            run_traced,
        )
        from torchtitan.experiments.graph_trainer.passes import apply_graph_passes
        from torchtitan.experiments.graph_trainer.remove_noop_passes import (
            remove_parameter_gradient_markers_pass,
        )

        # The forward-only step ignores compile.graph_split and always compiles the
        # whole forward as one executable, even when the training step is split:
        # GraphSplitter partitions a joint forward/backward graph (it first splits
        # off the backward and always runs it), and the forward-only graph has no
        # backward or saved activations, so its unsplit peak memory stays well
        # below a training step's.
        # TODO: per-layer forward-only executables (reuse split_forward_graph_by_layer
        # and tpu_backend_compile_partitioned_pass with a forward-only wrapper) if
        # the unsplit forward's compile time or parameter all-gather memory becomes
        # a problem on large models.
        cache_key = forward_cache_key(
            cache_tag,
            self._trace_cache_key(inputs, labels, global_valid_tokens, extra_kwargs),
        )
        if self._select_active_trace(cache_key):
            fwd_fn = make_fwd_step(model, loss_fn)
            with (
                dist_utils.get_spmd_context(
                    parallelism_context=self.parallelism_context,
                    spmd_typechecking=False,
                ),
                _forward_only_trace_mode(model),
            ):
                self._traced_step = minimal_fx_tracer(
                    fwd_fn,
                    module=model,
                )(inputs, labels, global_valid_tokens, extra_kwargs)
            if self.config.compile.enable_passes:
                # apply_tpu_graph_trainer_model_transforms requires
                # compile.pass_pipeline == "tpu", so the forward pipeline is the
                # TPU one.
                self._traced_step.gm = apply_graph_passes(
                    self._traced_step.gm,
                    self._traced_step.example_inputs,
                    construct_tpu_forward_pass_pipeline(self._traced_step, self.config),
                    compile_config=self.config.compile,
                )
            else:
                self._traced_step.gm = remove_parameter_gradient_markers_pass(
                    self._traced_step.gm, self._traced_step.example_inputs
                )
            self._cache_active_trace(cache_key)
        with dist_utils.get_spmd_context(
            parallelism_context=self.parallelism_context,
            spmd_typechecking=self.config.debug.spmd_typechecking,
        ):
            outputs = run_traced(self._traced_step, module=model)(
                inputs, labels, global_valid_tokens, extra_kwargs
            )
        if not isinstance(outputs, FwdOutputs):
            raise RuntimeError(
                "The traced forward step did not return FwdOutputs (got "
                f"{type(outputs).__name__})"
            )
        self.last_loss_metrics = outputs.loss_metrics
        self.loss_metrics = (
            outputs.loss_metrics
            if isinstance(outputs.loss_metrics, dict)
            else {}
        )
        return outputs.loss

    def _trace_cache_key(
        self,
        inputs: torch.Tensor | tuple[torch.Tensor, ...],
        labels: Any,
        global_valid_tokens: torch.Tensor,
        extra_kwargs: dict[str, Any],
    ) -> Any:
        """Cache key for the traced step: pytree structure plus per-leaf signatures.

        Keyed per step input: tensors by shape, dtype, device type, stride and
        requires_grad, plus mesh and placements for a DTensor (whose shape is
        global); plain values (``_PLAIN_KEY_TYPES``) by value. Module parameters,
        buffers and optimizer state are not keyed: their shapes and sharding are
        fixed once the model is parallelized, and the traced graph reads them
        from the module at every call.

        Plain values are baked into the traced graph as constants (make_fx
        specializes on Python numbers; it has no traced-scalar mode like JAX),
        so each distinct value is its own graph and counts toward
        ``compile.max_traced_shapes``. A value that changes every step (e.g. a
        per-batch maximum sequence length) uses up the cap quickly: pass it as
        a 0-d tensor if the model only uses it in tensor ops (keyed by shape
        and dtype, read at run time), or pad it to a constant (e.g. the
        sequence length) if an op needs it as a Python value.
        """
        from torchtitan.experiments.graph_trainer.common_utils import (
            maybe_register_blockmask_pytree_node,
        )

        # Register flex-attention's BlockMask before flattening, as the trace does:
        # otherwise the first step's key holds the BlockMask as one opaque leaf
        # (compared by identity) and every later key, computed after the trace
        # registered it, has a different structure and never matches.
        maybe_register_blockmask_pytree_node()
        tree = (inputs, labels, global_valid_tokens, extra_kwargs)
        leaves, spec = _flatten_with_path_text(tree)
        sigs = []
        for path, leaf in leaves:
            try:
                sig = _leaf_cache_signature(leaf)
            except TypeError as e:
                raise TypeError(
                    f"TpuGraphTrainer trace cache key: input leaf {path} of type "
                    f"{type(leaf).__qualname__} cannot be part of the trace cache "
                    "key: only tensors and plain values (bool, int, float, str, "
                    "None, torch.dtype, torch.device, enum) can. Pass it as a "
                    "tensor or plain value, or register its type as a pytree node."
                ) from e
            sigs.append((path, sig))
        return _TraceCacheKey(spec, tuple(sigs))

    def _select_active_trace(self, cache_key: Any) -> bool:
        """Make the cached trace for ``cache_key`` the active trace.

        Returns False on a hit (the active trace is ready to run). On a miss,
        resets the active trace to None and returns True so the caller traces
        and compiles; the existing cache entries are kept.

        Misses are handled lazily: the step that first needs a new signature
        stalls for a full trace + XLA compile, and an exceeded
        ``compile.max_traced_shapes`` is only reported at that step.

        TODO: optionally warm the cache at init. Given caller-provided example
        inputs per expected signature, trace + lower each with StaticCompiler
        without executing it (so parameters and in-graph optimizer state are
        untouched), store them here, and fail at launch if they exceed
        max_traced_shapes. Pair with per-key precompile artifacts so
        restarts skip tracing as well.
        """
        cache = getattr(self, "_trace_cache", None)
        if cache is None:
            # Bare object.__new__ test stubs bypass __init__ and pre-populate _traced_step.
            return getattr(self, "_traced_step", None) is None
        entry = cache.get(cache_key)
        if entry is not None:
            self._traced_step = entry
            return False
        max_shapes = int(getattr(self.config.compile, "max_traced_shapes", 1))
        # Formatted only on a miss: what differs from the last traced inputs.
        change = _describe_key_change(
            _key_summary(cache_key),
            _key_summary(getattr(self, "_last_traced_key", None)),
        )
        if len(cache) >= max_shapes:
            raise RuntimeError(
                f"TpuGraphTrainer already cached {len(cache)} graph(s) "
                f"(compile.max_traced_shapes={max_shapes}) and these inputs need a "
                f"new one: {change}. Tensor shapes and non-tensor input values "
                "are part of the traced graph: keep non-tensor values constant "
                "(e.g. pad a per-batch maximum length to the sequence length), or "
                "raise --compile.max_traced_shapes / bucket inputs into fewer shapes."
            )
        logger.info(
            "TpuGraphTrainer tracing a new graph (%d/%d): %s",
            len(cache) + 1,
            max_shapes,
            change,
        )
        self._traced_step = None
        return True

    def _cache_active_trace(self, cache_key: Any) -> None:
        """Save the active trace under ``cache_key`` once it has been traced."""
        cache = getattr(self, "_trace_cache", None)
        if cache is not None and self._traced_step is not None:
            cache[cache_key] = self._traced_step
            self._last_traced_key = cache_key

    def close(self) -> None:
        super().close()
        if hasattr(self, "_trace_cache"):
            self._trace_cache.clear()
        self._traced_step = None
        self._last_traced_key = None

    def _make_fx_forward_backward_microbatch(
        self,
        model: nn.Module,
        inputs: torch.Tensor | tuple[torch.Tensor, ...],
        labels: torch.Tensor | tuple[torch.Tensor, ...],
        global_valid_tokens: torch.Tensor,
        params: tuple[torch.Tensor, ...],
        extra_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        """Override applying the TPU pipeline graph passes."""
        from torchtitan.experiments.graph_trainer.common_utils import (
            accumulate_param_grads_,
            maybe_register_blockmask_pytree_node,
        )
        from torchtitan.experiments.graph_trainer.make_fx_tracer import (
            run_traced,
            minimal_fx_tracer,
        )
        from torchtitan.experiments.graph_trainer.trainer import make_fwd_bwd_step
        from torchtitan.experiments.graph_trainer.passes import (
            apply_graph_passes,
        )
        from torchtitan.experiments.graph_trainer.remove_noop_passes import (
            remove_parameter_gradient_markers_pass,
        )
        cache_key = self._trace_cache_key(
            inputs, labels, global_valid_tokens, extra_kwargs
        )
        if self._select_active_trace(cache_key):
            if self.config.compile.precompile_artifact_dir:
                self._load_precompiled_fx_trace(
                    model,
                    (inputs, labels, global_valid_tokens, extra_kwargs),
                )
            else:
                fwd_bwd_fn = make_fwd_bwd_step(
                    model,
                    self._traced_loss_fn(model),
                    collect_moe_routing_metrics=self._collect_moe_routing_metrics,
                )
                fwd_bwd_fn = _with_aux_loss_denominator(fwd_bwd_fn)
                if self._ep_drop_stats_enabled:
                    fwd_bwd_fn = _with_ep_drop_stat_outputs(fwd_bwd_fn, model)
                if self._ep_load_stats_enabled:
                    fwd_bwd_fn = _with_ep_load_stat_outputs(fwd_bwd_fn, model)
                maybe_register_blockmask_pytree_node()
                # Unlike upstream's GraphTrainingEngine, tracing honors
                # `debug.spmd_typechecking`, like the traced run below.
                with dist_utils.get_spmd_context(
                    parallelism_context=self.parallelism_context,
                    spmd_typechecking=self.config.debug.spmd_typechecking,
                ):
                    self._traced_step = minimal_fx_tracer(
                        fwd_bwd_fn,
                        module=model,
                    )(
                        inputs,
                        labels,
                        global_valid_tokens,
                        extra_kwargs,
                    )
            if self.config.compile.enable_passes:
                if self._graph_splitter.enabled:
                    # Remat and FSDP transforms annotate the joint graph and must
                    # run before partitioning. The terminal compiler is omitted
                    # here because each child graph is compiled independently below.
                    passes = construct_tpu_transform_passes(
                        self._traced_step, self.config
                    )
                else:
                    pipeline_fn = PASS_PIPELINE_REGISTRY[
                        self.config.compile.pass_pipeline
                    ]
                    passes = pipeline_fn(self._traced_step, self.config)
                self._traced_step.gm = apply_graph_passes(
                    self._traced_step.gm,
                    self._traced_step.example_inputs,
                    passes,
                    compile_config=self.config.compile,
                )
            else:
                self._traced_step.gm = remove_parameter_gradient_markers_pass(
                    self._traced_step.gm, self._traced_step.example_inputs
                )
            if self._graph_splitter.enabled:
                self._traced_step.gm = self._graph_splitter.split_and_compile(
                    self._traced_step
                )
            self._cache_active_trace(cache_key)
        with dist_utils.get_spmd_context(
            parallelism_context=self.parallelism_context,
            spmd_typechecking=self.config.debug.spmd_typechecking,
        ):
            outputs = run_traced(self._traced_step, module=model)(
                inputs,
                labels,
                global_valid_tokens,
                extra_kwargs,
            )
        # The load-stat wrapper is the outer one, so it unwraps first. Must run
        # before the precompiled-list/tuple check below so the (outputs, stats)
        # wrapper tuple is not misread as [loss, *grads].
        outputs = self._pop_ep_load_stat_outputs(outputs)
        outputs = self._pop_ep_drop_stat_outputs(outputs)
        if isinstance(outputs, (list, tuple)) and not isinstance(outputs, FwdBwdOutputs):
            # precompile_main traces graph_builder.make_fwd_bwd_step: [loss, *grads].
            if self._collect_moe_routing_metrics:
                raise ValueError(
                    "MoE routing metrics are not returned by a precompiled step"
                )
            loss, *grads = outputs
            outputs = FwdBwdOutputs(
                loss=loss, grads=grads, routing_metrics=(), loss_metrics={}
            )
        loss_metrics = self._pop_aux_loss_outputs(model, outputs.loss_metrics)
        self.last_loss_metrics = loss_metrics
        self.loss_metrics = (
            loss_metrics if isinstance(loss_metrics, dict) else {}
        )
        if self._collect_moe_routing_metrics:
            set_moe_routing_metric_tensors([model], list(outputs.routing_metrics))

        # Sum, not assign, so gradient accumulation keeps every microbatch.
        # Each microbatch loss is divided by the whole step's token count, so
        # the sum is the full-batch mean.
        uniq_params, uniq_grads = _unique_param_grads(params, outputs.grads)
        if self.config.compile.foreach_grad_accum:
            _accumulate_param_grads_foreach_(
                uniq_params, uniq_grads, accumulate_param_grads_
            )
        else:
            accumulate_param_grads_(uniq_params, uniq_grads)

        return outputs.loss

    def _traced_loss_fn(self, model: nn.Module) -> Callable:
        """The loss function a traced step calls: ``self.loss_fn``, plus the
        ``AuxLoss`` buffers when the model has aux losses."""
        if not self._aux_loss_outputs_enabled:
            return self.loss_fn
        return _with_aux_loss_outputs(self.loss_fn, model)
    def _fwd_bwd_adamw_microbatch(
        self,
        *,
        microbatch: TrainingMicrobatch,
        global_valid_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """TPU/PJRT addition: lowers and runs joint forward, backward, and AdamW optimizer FX graph step."""
        from torchtitan.experiments.graph_trainer.make_fx_tracer import (
            run_traced,
            minimal_fx_tracer,
        )
        from torchtitan.experiments.graph_trainer.passes import apply_graph_passes
        from torchtitan.protocols.model import BaseModel

        assert len(self.model_parts) == 1
        model = self.model_parts[0]

        input_dict = self._to_device(microbatch)
        with self.parallelism_context.activate_spmd():
            inputs, labels, extra_kwargs = cast(BaseModel, model).preprocess_inputs(
                input_dict,
                parallelism_context=self.parallelism_context,
                parallelism=self.config.parallelism,
                max_num_documents=self.max_num_documents,
                max_context_length=self.config.training.max_context_length,
            )
        self.ntokens_seen += (
            self.config.training.num_tokens_per_microbatch_per_dp_rank
            // self.parallelism_context.cp
        )

        cache_key = self._trace_cache_key(
            inputs, labels, global_valid_tokens, extra_kwargs
        )
        if self._select_active_trace(cache_key):
            param_fqns = list(self._optstate_param_fqns)
            optimizer = self.optim.optimizers.optimizers[0]
            betas = tuple(optimizer.param_groups[0]["betas"])
            wd = float(optimizer.param_groups[0]["weight_decay"])
            eps = float(optimizer.param_groups[0]["eps"])
            max_norm_val = getattr(self.config.optim, "max_norm", None)
            max_norm = float(max_norm_val) if max_norm_val is not None else None

            fwd_bwd_adamw = _make_fwd_bwd_adamw_fn(
                model,
                loss_fn=self.loss_fn,
                param_fqns=param_fqns,
                beta1=float(betas[0]),
                beta2=float(betas[1]),
                eps=eps,
                weight_decay=wd,
                max_norm=max_norm,
                collect_moe_routing_metrics=self._collect_moe_routing_metrics,
            )
            fwd_bwd_adamw = _with_aux_loss_denominator(fwd_bwd_adamw)
            if self._ep_drop_stats_enabled:
                fwd_bwd_adamw = _with_ep_drop_stat_outputs(fwd_bwd_adamw, model)
            if self._ep_load_stats_enabled:
                fwd_bwd_adamw = _with_ep_load_stat_outputs(fwd_bwd_adamw, model)

            with dist_utils.get_spmd_context(
                parallelism_context=self.parallelism_context,
                spmd_typechecking=self.config.debug.spmd_typechecking,
            ):
                self._traced_step = minimal_fx_tracer(
                    fwd_bwd_adamw,
                    module=model,
                )(
                    inputs,
                    labels,
                    global_valid_tokens,
                    extra_kwargs,
                )
            pipeline_fn = PASS_PIPELINE_REGISTRY[
                self.config.compile.pass_pipeline
            ]
            passes = pipeline_fn(self._traced_step, self.config)
            self._traced_step.gm = apply_graph_passes(
                self._traced_step.gm,
                self._traced_step.example_inputs,
                passes,
                compile_config=self.config.compile,
            )
            self._cache_active_trace(cache_key)

        with dist_utils.get_spmd_context(
            parallelism_context=self.parallelism_context,
            spmd_typechecking=self.config.debug.spmd_typechecking,
        ):
            outputs = run_traced(self._traced_step, module=model)(
                inputs,
                labels,
                global_valid_tokens,
                extra_kwargs,
            )

        # The load-stat wrapper is the outer one, so it unwraps first.
        outputs = self._pop_ep_load_stat_outputs(outputs)
        outputs = self._pop_ep_drop_stat_outputs(outputs)
        self.last_loss_metrics = outputs.loss_metrics
        self.loss_metrics = (
            outputs.loss_metrics
            if isinstance(outputs.loss_metrics, dict)
            else {}
        )
        self._last_grad_norm = outputs.grad_norm
        if self._collect_moe_routing_metrics:
            set_moe_routing_metric_tensors([model], list(outputs.routing_metrics))

        from torchtitan.experiments.tpu.compiled_optimizers.functional import update_model_and_optstate_buffers

        update_model_and_optstate_buffers(
            model,
            self._optstate_param_fqns,
            outputs.params,
            outputs.exp_avgs,
            outputs.exp_avg_sqs,
        )
        new_step = outputs.step
        model._optstate_step.copy_(
            new_step.detach() if isinstance(new_step, torch.Tensor) else new_step
        )

        return outputs.loss


def _data_id(t: torch.Tensor) -> int:
    # run_traced wraps each DTensor output on its own, so two DTensor grads
    # can share one local tensor behind different wrappers.
    return id(t._local_tensor if isinstance(t, DTensor) else t)


def _unique_param_grads(
    params: Sequence[torch.Tensor], grads: Sequence[torch.Tensor | None]
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Pairs each trainable param once with a grad tensor it does not share.

    A tied weight is listed once per name, each time with its full gradient,
    so it is kept only once. The graph can also return one tensor as two
    params' grads; the second gets a copy, or the next microbatch's in-place
    add would land in both.
    """
    seen_params: set[int] = set()
    seen_grads: set[int] = set()
    unique_params, unique_grads = [], []
    for param, grad in zip(params, grads, strict=True):
        if not param.requires_grad or grad is None or id(param) in seen_params:
            continue
        seen_params.add(id(param))
        if _data_id(grad) in seen_grads:
            grad = grad.clone()
        seen_grads.add(_data_id(grad))
        unique_params.append(param)
        unique_grads.append(grad)
    return unique_params, unique_grads


def _check_in_graph_optimizer_grad_accum(
    gradient_accumulation_steps: int,
) -> None:
    # The in-graph step runs AdamW inside every fwd/bwd call, so GA=k would
    # take k optimizer steps per training step instead of one.
    if gradient_accumulation_steps > 1:
        raise ValueError(
            "compile.optimizer_compile='in_graph' does not support gradient "
            f"accumulation (got {gradient_accumulation_steps} steps). Use "
            "'separate_graph', or set training.num_tokens_per_train_step so "
            "that gradient accumulation is 1."
        )


def _aux_losses_with_buffer(model: nn.Module) -> dict[str, AuxLoss]:
    """The model's ``AuxLoss`` modules that keep an ``instance_acc`` buffer, by FQN.

    ``MoELoadBalanceAuxLoss`` deletes it (models/common/moe.py:254): it logs
    through the MoE routing metrics instead.
    """
    return {
        fqn: module
        for fqn, module in model.named_modules()
        if isinstance(module, AuxLoss) and "instance_acc" in module._buffers
    }


def _with_aux_loss_outputs(loss_fn: Callable, model: nn.Module) -> Callable:
    """Returns ``loss_fn`` with each ``AuxLoss`` buffer added to its metrics.

    An aux loss adds its value to its ``instance_acc`` buffer in the forward,
    but in a traced step that write does not reach the eager buffer, so the
    logged ``<aux loss>/mean`` stayed 0. The wrapped loss returns
    ``(loss, (metrics, {fqn: instance_acc}))``, read after the forward, and
    ``TpuGraphTrainingEngine._pop_aux_loss_outputs`` copies the values back. A
    layer whose aux loss does not run in this step returns its buffer
    unchanged.
    """

    def loss_with_aux_loss_outputs(pred, labels, **kwargs):
        result = loss_fn(pred, labels, **kwargs)
        # Same convention as ``compute_annotated_loss``: a bare loss has no metrics.
        loss, metrics = result if isinstance(result, tuple) else (result, {})
        aux_loss_buffers = {
            fqn: module.instance_acc.clone()
            for fqn, module in _aux_losses_with_buffer(model).items()
        }
        return loss, (metrics, aux_loss_buffers)

    return loss_with_aux_loss_outputs


def _with_aux_loss_denominator(step_fn: Callable) -> Callable:
    """Returns ``step_fn`` with ``AuxLoss``'s step denominator bound to its
    ``global_valid_tokens`` argument.

    ``AuxLoss.inject`` reads the class variable ``AuxLoss._step_denominator``,
    which ``TrainingEngine.prepare_step`` sets eagerly. Read while tracing, it
    is a tensor from outside the graph, so the graph kept step 1's value as a
    constant and the cached step scaled every later aux loss by step 1's
    token count. Bound to the traced argument, it is a graph input. Restored
    afterwards so eager code never sees a traced tensor.
    """

    def step_with_aux_loss_denominator(
        inputs, labels, global_valid_tokens, extra_kwargs
    ):
        eager_denominator = AuxLoss._step_denominator
        AuxLoss._step_denominator = global_valid_tokens
        try:
            return step_fn(inputs, labels, global_valid_tokens, extra_kwargs)
        finally:
            AuxLoss._step_denominator = eager_denominator

    return step_with_aux_loss_denominator


def _with_ep_drop_stat_outputs(step_fn: Callable, model: nn.Module) -> Callable:
    """Returns ``step_fn`` with the MoE layers' EP drop stats as an extra output.

    The step's own outputs (a ``FwdBwdOutputs`` / ``FwdBwdAdamWOutputs``) stay
    nested as the first element of an ``(outputs, stats, overflow, received)``
    tuple (``overflow`` is ``[overflow_L]`` for chunked overflow, else ``[]``;
    ``received`` is ``[received_L]`` when available, else ``[]``), so the
    traced output spec rebuilds them with their field names, and
    ``TpuGraphTrainingEngine._pop_ep_drop_stat_outputs`` unwraps the tuple.
    """
    from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
        collect_ep_drop_stat_tensors,
        collect_ep_overflow_stat_tensors,
        collect_ep_received_stat_tensors,
    )

    def step_with_ep_drop_stats(inputs, labels, global_valid_tokens, extra_kwargs):
        outputs = step_fn(inputs, labels, global_valid_tokens, extra_kwargs)
        (stats_L2,) = collect_ep_drop_stat_tensors([model])
        # `[overflow_L]` with `ep_overflow_mode="chunked"`, else `[]`.
        overflow = collect_ep_overflow_stat_tensors([model])
        # `[received_L]` for receiving-rank drop rates, else `[]`.
        received = collect_ep_received_stat_tensors([model])
        return outputs, stats_L2, overflow, received

    return step_with_ep_drop_stats


class TpuGraphTrainer(GraphTrainer):
    """Branched specialization of GraphTrainer for TPU/PJRT execution.

    The training loop is upstream's; TPU execution lives in
    :class:`TpuGraphTrainingEngine`. This class owns the TPU config
    (``from_tpu_trainer_config``), the pre-build model transforms, the loss
    vocab-size fill, and the optional MFU benchmark bracket.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GraphTrainer.Config, TPUTrainerConfig):
        compile: TpuGraphTrainerCompileConfig = field(
            default_factory=TpuGraphTrainerCompileConfig
        )

        def __post_init__(self) -> None:
            if self.compile is None:
                # Upstream ``Trainer.Config.compile`` is optional; the graph
                # trainer always needs its compile policy.
                self.compile = TpuGraphTrainerCompileConfig()
            elif not isinstance(self.compile, TpuGraphTrainerCompileConfig):
                source_compile = self.compile
                source_fields = {
                    f.name for f in dataclasses.fields(source_compile)
                }
                if isinstance(source_compile, GraphTrainerCompileConfig):
                    names = {
                        f.name
                        for f in dataclasses.fields(TpuGraphTrainerCompileConfig)
                    } & source_fields
                else:
                    names = {
                        "enable",
                        "components",
                        "backend",
                        "enabled_components",
                    } & source_fields
                values = {
                    name: getattr(source_compile, name) for name in names
                }
                if "enable" not in source_fields and isinstance(
                    source_compile, GraphTrainerCompileConfig
                ):
                    # Upstream GraphTrainerCompileConfig has no ``enable``: when
                    # present, it compiles. Plain LocalCompileConfig is always
                    # present by default after #4895 and stays disabled here.
                    values["enable"] = True
                # A generic GraphTrainer pipeline cannot lower a TPU graph.
                values["pass_pipeline"] = "tpu"
                self.compile = TpuGraphTrainerCompileConfig(**values)
            super(TpuGraphTrainer.Config, self).__post_init__()

        @classmethod
        def from_tpu_trainer_config(
            cls,
            base_config: TPUTrainerConfig,
            model_source: type[BaseModel.Config] | Callable[[str], BaseModel.Config],
        ) -> TpuGraphTrainer.Config:
            """Convert a TPU recipe to the final GraphTrainer config type.

            The upstream converter copies shared job fields, replaces the model
            config, and deliberately drops the regular Trainer compile config so
            this class supplies its GraphTrainer-specific default.
            """
            if isinstance(model_source, type):
                model_config_cls = model_source
            elif hasattr(model_source, "_model_config_cls"):
                model_config_cls = getattr(model_source, "_model_config_cls")
            else:
                model_config_cls = type(model_source("debugmodel"))
            config = cast(
                TpuGraphTrainer.Config,
                to_graph_trainer_config(
                    base_config,
                    model_config_cls,
                    target_cls=cls,
                ),
            )
            maybe_use_maxtext_flops(base_config, config)
            return config

    engine_cls = TpuGraphTrainingEngine
    engine: TpuGraphTrainingEngine

    def __init__(self, config: Config) -> None:
        """Override of GraphTrainer.__init__ adding TPU model transforms, Pallas loss, and the MFU bracket."""
        if isinstance(config.loss, ChunkedLossWrapper.Config):
            raise ValueError(
                "TPU GraphTrainer does not support ChunkedLossWrapper because "
                "FX unrolls its loop and defeats bounded-memory execution; use "
                "CrossEntropyLoss or PallasCrossEntropyLoss"
            )
        apply_tpu_graph_trainer_model_transforms(config)
        assert config.model is not None

        # The engine builds `loss_fn` from `config.loss`; fill
        # `global_vocab_size` (spmd_types loss-parallel CE under TP) from the
        # final model config first, as TPUTrainer.__init__ does.
        from torchtitan.experiments.tpu.components.loss import set_global_vocab_size  # pylint: disable=g-import-not-at-top

        set_global_vocab_size(config.loss, config.model)
        # Recipes may set training.max_context_length or the model after
        # construction, past the config's own alignment.
        align_model_context_length(config)

        with mtc_dcp.defer_checkpointer_if_mtc(config) as mtc_enabled:
            super().__init__(config)
        if mtc_enabled:
            mtc_dcp.build_trainer_mtc_checkpointer(self)

        if self.engine._optimizer_in_graph:  # pylint: disable=protected-access
            _check_in_graph_optimizer_grad_accum(self.gradient_accumulation_steps)

        self._mfu_benchmark = None
        if config.tpu_config.enable_mfu_benchmark:
            self._mfu_benchmark = MfuBenchmark(
                self.metrics_processor,
                start_step=config.tpu_config.mfu_benchmark_start_step,
                final_step=config.training.steps,
            )
        self._wrap_goodput_badput()

    def microbatch_generator(self, data_iterable):
        """Records each blocking batch fetch as goodput data loading
        (`TT_STATIC_RANDOM_TOKENS`: the static uniform-token workload,
        `components/static_tokens.py`)."""
        return goodput.record_data_loading(
            static_random_tokens(super().microbatch_generator(data_iterable))
        )

    def _wrap_goodput_badput(self) -> None:
        """Records checkpoint save/restore and eval badput.

        Checkpoint saves and restores go to the library's native checkpoint
        buckets; eval (validation) is custom badput.
        """
        if not goodput.enabled():
            return
        goodput.wrap_checkpointer(
            getattr(self.engine, "checkpointer", None),
            get_step=lambda: self.engine.num_completed_steps,
            # maybe_wait_for_staging() runs in optimizer_step() before
            # num_completed_steps increments for the current step.
            get_staging_step=lambda: self.engine.num_completed_steps + 1,
        )
        validator = getattr(self, "validator", None)
        if validator is not None and hasattr(validator, "validate"):
            validator.validate = goodput.wrap_with_custom_badput(
                validator.validate, goodput.EVAL_BADPUT
            )

    def train_step(self, data_iterator: Iterator[TrainingMicrobatch]) -> None:
        goodput.record_step_start(self.engine.num_completed_steps + 1)
        with training_step_marker(self.engine.num_completed_steps + 1):
            super().train_step(data_iterator)
        if self._mfu_benchmark is not None:
            self._mfu_benchmark.record(
                self.engine.num_completed_steps, self.engine.ntokens_seen
            )
        step = self.engine.num_completed_steps
        # Metrics steps already wait for the device to log the loss.
        log_metrics_step = self.metrics_processor.should_log(step)
        if step in (1, 5, self.config.training.steps) or (
            self.engine._ep_load_stats_enabled  # pylint: disable=protected-access
            and log_metrics_step
        ):
            self.engine._maybe_log_ep_drop_stats()  # pylint: disable=protected-access
        if (
            self.engine._ep_load_stats_enabled  # pylint: disable=protected-access
            and log_metrics_step
        ):
            self.engine._maybe_log_ep_load_stats()  # pylint: disable=protected-access


def _with_ep_load_stat_outputs(step_fn: Callable, model: nn.Module) -> Callable:
    """Returns ``step_fn`` with the MoE layers' EP load stats as an extra output.

    The same ``(outputs, stats)`` nesting as ``_with_ep_drop_stat_outputs``;
    ``TpuGraphTrainingEngine._pop_ep_load_stat_outputs`` unwraps it.
    """
    from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
        collect_ep_load_stat_tensors,
    )

    def step_with_ep_load_stats(inputs, labels, global_valid_tokens, extra_kwargs):
        outputs = step_fn(inputs, labels, global_valid_tokens, extra_kwargs)
        (stats_L2,) = collect_ep_load_stat_tensors([model])
        return outputs, stats_L2

    return step_with_ep_load_stats


def _dist_max_tensor(
    x: torch.Tensor,
    mesh: Any,
    extra_pg: Any = None,
) -> torch.Tensor:
    """Max-reduces ``x`` over ``extra_pg``, then ``mesh``, keeping it on device.

    The max counterpart of ``dist_utils.dist_sum_tensor``; no reduction when
    both are ``None``.
    """
    from torch.distributed import _functional_collectives as funcol  # pylint: disable=g-import-not-at-top

    if extra_pg is None and mesh is None:
        return x
    if extra_pg is not None:
        x = funcol.all_reduce(x, reduceOp="MAX", group=extra_pg)
    if mesh is not None:
        x = funcol.all_reduce(x, reduceOp="MAX", group=mesh)
    return funcol.wait_tensor(x)


_GRAD_CLIP_EPS = 1e-6
_GRAD_CLIP_MAX_SCALE = 1.0


class FwdBwdAdamWOutputs(NamedTuple):
    """Outputs of the traced forward, backward and AdamW step (``_make_fwd_bwd_adamw_fn``).

    Flattened in field order in the traced graph and rebuilt by ``run_traced``.
    """

    loss: torch.Tensor
    # Updated parameters and optimizer state, in ``param_fqns`` order.
    params: Sequence[torch.Tensor]
    exp_avgs: Sequence[torch.Tensor]
    exp_avg_sqs: Sequence[torch.Tensor]
    step: torch.Tensor
    routing_metrics: Sequence[torch.Tensor]
    # The loss function's metrics (``{}`` for the built-in losses).
    loss_metrics: Any
    # Total L2 norm of the gradients before clipping, as the out-of-graph
    # optimizer path logs it, or ``None`` when clipping is disabled. Always a
    # plain (globally reduced) ``torch.Tensor`` since gradients may span
    # multiple DeviceMeshes.
    grad_norm: torch.Tensor | None


def _make_fwd_bwd_adamw_fn(
    model: nn.Module,
    *,
    loss_fn,
    param_fqns: list[str],
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    max_norm: float | None = None,
    collect_moe_routing_metrics: bool = False,
    capturable: bool = True,
):
    from torchtitan.experiments.graph_trainer.common_utils import (
        compute_annotated_loss,
        compute_parameter_gradients,
    )
    from torchtitan.experiments.tpu.compiled_optimizers.functional import (
        _get_param_by_fqn,
        _get_optstate_buffer,
        functional_adamw_step,
    )

    def fwd_bwd_adamw(
        inputs, labels, global_valid_tokens, extra_kwargs
    ):
        pred = model(inputs, **extra_kwargs)
        routing_metrics = (
            collect_moe_routing_metric_tensors([model])
            if collect_moe_routing_metrics
            else []
        )
        loss, loss_metrics = compute_annotated_loss(
            loss_fn,
            pred,
            labels,
            {"global_valid_tokens": global_valid_tokens},
        )

        canonical_params: list[torch.Tensor] = [
            _get_param_by_fqn(model, fqn) for fqn in param_fqns
        ]
        grads = compute_parameter_gradients(
            loss, zip(param_fqns, canonical_params, strict=True)
        )

        total_norm: torch.Tensor | None = None
        if max_norm is not None and max_norm > 0.0:
            # Gradients may span multiple DeviceMeshes (e.g. dense fsdp vs
            # expert edp_shard×ep). Group per-grad norms by DeviceMesh and reduce
            # once per mesh via full_tensor() so aten.stack never mixes
            # distinct meshes and only O(num_meshes) collectives are traced,
            # then re-wrap clip_coef_clamped onto each grad's mesh.
            norms_by_mesh: dict[int | None, list[torch.Tensor]] = {}
            for g in grads:
                key = id(g.device_mesh) if isinstance(g, DTensor) else None
                norms_by_mesh.setdefault(key, []).append(
                    torch.linalg.vector_norm(g, dtype=torch.float32)
                )
            mesh_norms = []
            for mesh_grad_norms in norms_by_mesh.values():
                mn = torch.linalg.vector_norm(
                    torch.stack(mesh_grad_norms),
                    2.0,
                )
                if isinstance(mn, DTensor):
                    mn = mn.full_tensor()
                mesh_norms.append(mn)
            total_norm = (
                mesh_norms[0]
                if len(mesh_norms) == 1
                else torch.linalg.vector_norm(torch.stack(mesh_norms), 2.0)
            )
            clip_coef = max_norm / (total_norm + _GRAD_CLIP_EPS)
            clip_coef_clamped = torch.clamp(clip_coef, max=_GRAD_CLIP_MAX_SCALE)
            mesh_clip: dict[int, torch.Tensor] = {}
            scaled_grads = []
            for g in grads:
                if isinstance(g, DTensor):
                    mesh = g.device_mesh
                    c = mesh_clip.get(id(mesh))
                    if c is None:
                        c = DTensor.from_local(
                            clip_coef_clamped,
                            mesh,
                            tuple(Replicate() for _ in range(mesh.ndim)),
                        )
                        mesh_clip[id(mesh)] = c
                    scaled_grads.append(g * c)
                else:
                    scaled_grads.append(g * clip_coef_clamped)
            grads = tuple(scaled_grads)

        exp_avgs = [
            _get_optstate_buffer(model, fqn, "exp_avg") for fqn in param_fqns
        ]
        exp_avg_sqs = [
            _get_optstate_buffer(model, fqn, "exp_avg_sq") for fqn in param_fqns
        ]
        step_t = model._optstate_step
        lr_t = model._optstate_lr

        n = len(canonical_params)
        steps = [step_t for _ in range(n)]
        new_params, new_eas, new_eass, new_steps = functional_adamw_step(
            canonical_params,
            grads,
            exp_avgs,
            exp_avg_sqs,
            steps,
            lr_t,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            maximize=False,
            foreach=False,
            capturable=capturable,
        )
        return FwdBwdAdamWOutputs(
            loss,
            list(new_params),
            list(new_eas),
            list(new_eass),
            new_steps[0],
            routing_metrics,
            loss_metrics,
            total_norm.detach() if total_norm is not None else None,
        )

    return fwd_bwd_adamw


def _accumulate_param_grads_foreach_(
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor | None],
    fallback_fn: Callable[..., None],
) -> None:
    """Accumulates ``grads`` into ``param.grad`` with ``torch._foreach_add_``.

    Pairs whose existing ``param.grad`` matches ``grad`` in (local) shape,
    stride, dtype, device and DTensor mesh/placements are summed in place, one
    ``_foreach_add_`` per ``(device, dtype)`` group. Everything else (no
    ``param.grad`` yet, or any layout mismatch) goes to ``fallback_fn``, which
    must have ``accumulate_param_grads_``'s semantics.
    """
    fallback_params: list[torch.Tensor] = []
    fallback_grads: list[torch.Tensor | None] = []
    grouped_dst: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = (
        collections.defaultdict(list)
    )
    grouped_src: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = (
        collections.defaultdict(list)
    )
    for param, grad in zip(params, grads, strict=True):
        if grad is None:
            continue
        p_grad = param.grad
        if p_grad is None:
            fallback_params.append(param)
            fallback_grads.append(grad)
            continue
        if isinstance(p_grad, DTensor) and isinstance(grad, DTensor):
            if (
                p_grad.device_mesh == grad.device_mesh
                and p_grad.placements == grad.placements
            ):
                dst_t = p_grad._local_tensor
                src_t = grad._local_tensor
                if (
                    dst_t.shape == src_t.shape
                    and dst_t.stride() == src_t.stride()
                    and dst_t.dtype == src_t.dtype
                    and dst_t.device == src_t.device
                ):
                    key = (dst_t.device, dst_t.dtype)
                    grouped_dst[key].append(dst_t)
                    grouped_src[key].append(src_t)
                    continue
            fallback_params.append(param)
            fallback_grads.append(grad)
        elif not isinstance(p_grad, DTensor) and not isinstance(grad, DTensor):
            if (
                p_grad.shape == grad.shape
                and p_grad.stride() == grad.stride()
                and p_grad.dtype == grad.dtype
                and p_grad.device == grad.device
            ):
                key = (p_grad.device, p_grad.dtype)
                grouped_dst[key].append(p_grad)
                grouped_src[key].append(grad)
                continue
            fallback_params.append(param)
            fallback_grads.append(grad)
        else:
            fallback_params.append(param)
            fallback_grads.append(grad)

    for key, dst_list in grouped_dst.items():
        torch._foreach_add_(dst_list, grouped_src[key])
    if fallback_params:
        fallback_fn(fallback_params, fallback_grads)


def _dump_weight_stats(model_parts) -> None:
  rank = int(os.environ.get("RANK", "0"))
  if rank != 0:
    return
  try:
    from torch.distributed.tensor import DTensor
  except Exception:
    DTensor = None
  logger.debug("[debug_weights] === post-init weight stats (rank 0) ===")
  for model in model_parts:
    for name, p in model.named_parameters():
      t = p
      if DTensor is not None and isinstance(p, DTensor):
        t = p._local_tensor
      try:
        t_cpu = t.detach().to("cpu").float()
        has_nan = bool(torch.isnan(t_cpu).any().item())
        has_inf = bool(torch.isinf(t_cpu).any().item())
        lo = float(t_cpu.min().item())
        hi = float(t_cpu.max().item())
        me = float(t_cpu.mean().item())
        st = float(t_cpu.std().item())
        logger.debug(
                    f"[debug_weights]   {name}: shape={tuple(t.shape)} "
                    f"min={lo:+.4f} max={hi:+.4f} mean={me:+.5f} std={st:.5f} "
                    f"nan={has_nan} inf={has_inf}"
                )
      except Exception as e:
        logger.debug(f"[debug_weights]   {name}: <error {type(e).__name__}: {e}>")
  for model in model_parts:
    for name, buf in model.named_buffers():
      t = buf
      if DTensor is not None and isinstance(buf, DTensor):
        t = buf._local_tensor
      try:
        t_cpu = t.detach().to("cpu").float()
        has_nan = bool(torch.isnan(t_cpu).any().item())
        lo = float(t_cpu.min().item())
        hi = float(t_cpu.max().item())
        logger.debug(
                    f"[debug_weights]   buf {name}: shape={tuple(t.shape)} "
                    f"min={lo:+.4f} max={hi:+.4f} nan={has_nan}"
                )
      except Exception as e:
        logger.debug(f"[debug_weights]   buf {name}: <error {type(e).__name__}: {e}>")
  logger.debug("[debug_weights] === end ===")
