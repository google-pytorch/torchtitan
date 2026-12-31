# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TpuGraphTrainer subclass for TPU with optional optimizer compilation.

Note there are 2 ways of compiling the optimizer graph on TPU:
1. Together with fwd+bwd+loss (when ``optimizer_compile='in_graph'`` or
   ``compile.trace_optimizer_step=True``):
   TpuGraphTrainingEngine delegates to upstream ``TracedOptimizerStep`` and
   ``make_optimizer_capturable`` so ``Optim._update`` is traced directly into
   the joint step via ``minimal_fx_tracer(..., optimizers=...)`` and mutates
   parameters and optimizer state in place.
2. As a separate graph (when ``optimizer_compile='separate_graph'`` on either
   TPU trainer): `apply_compiled_optimizer` handles DTensor subclass
   wrapping/unwrapping and compiles `optimizer.step()` as a standalone graph,
   reusing `torchtitan.experiments.tpu.compiled_optimizers.functional`.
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
from torch.distributed.tensor import DTensor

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
    GraphTrainer,
    GraphTrainingEngine,
)
from torchtitan.experiments.graph_trainer.traced_optimizer import (
    TracedOptimizerStep,
    make_optimizer_capturable,
)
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
    TPUTrainerFields,
)
from torchtitan.experiments.tpu.parallelize import install_tpu_parallelize
from torchtitan.experiments.tpu.utils import split_optimizers_by_mesh
from torchtitan.models.base.model import BaseModel
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.training_engine import LossAndMetrics, TrainingEngine

logger = logging.getLogger(__name__)


_TRACE_CACHE_KEY_ARGS = ("inputs", "labels", "global_loss_token_counts", "extra_kwargs")


# Non-tensor values allowed in the trace cache key: compared by value, or singletons
# (dtype, device, enum members), so an equal value hits the cache on every step.
_PLAIN_KEY_TYPES = (bool, int, float, str, type(None), torch.dtype, torch.device, enum.Enum)


class FwdBwdOutputs(NamedTuple):
    """Outputs of the traced forward/backward step when not tracing the optimizer."""

    loss: torch.Tensor
    grads: Sequence[torch.Tensor | None]
    routing_metrics: Sequence[torch.Tensor]
    loss_metrics: Any


class FwdOutputs(NamedTuple):
    """Outputs of the traced forward-only step (``make_fwd_step``)."""

    loss: torch.Tensor
    # Whatever the loss function returned next to the loss, e.g. per-token
    # log-probs for an RL old-log-prob or reference pass.
    loss_metrics: Any


def _compute_annotated_loss_with_metrics(
    loss_fn: Any,
    pred: torch.Tensor,
    labels: Any,
    loss_kwargs: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, Any]:
    """Compute ``(loss, metrics)`` with GraphTrainer's loss annotation."""
    from torch.fx.traceback import annotate_fn
    from torchtitan.experiments.graph_trainer.common_utils import _MODULE_FQN

    annotated_loss_fn = annotate_fn({_MODULE_FQN: "loss"})(loss_fn)
    result = annotated_loss_fn(pred, labels, **(loss_kwargs or {}))
    if not isinstance(result, tuple):
        return result, {}
    if len(result) != 2:
        raise ValueError(
            "GraphTrainer loss functions must return a loss tensor or "
            "(loss tensor, metrics)."
        )
    loss, metrics = result
    non_tensors = [
        type(leaf).__name__
        for leaf in pytree.tree_leaves(metrics)
        if not isinstance(leaf, torch.Tensor)
    ]
    if non_tensors:
        raise ValueError(
            "GraphTrainer loss metrics must be tensors, got leaves of type "
            f"{sorted(set(non_tensors))}."
        )
    return loss, metrics


def _make_tpu_fwd_bwd_step(
    model: nn.Module,
    loss_fn: Any,
    *,
    collect_moe_routing_metrics: bool = False,
):
    """TPU fwd+bwd trace wrapper returning ``FwdBwdOutputs`` (with loss/routing metrics)."""
    from torchtitan.experiments.graph_trainer.common_utils import (
        compute_parameter_gradients,
    )

    def fwd_bwd_step(inputs, labels, global_loss_token_counts, extra_kwargs):
        pred = model(inputs, **extra_kwargs)
        routing_metrics = (
            collect_moe_routing_metric_tensors([model])
            if collect_moe_routing_metrics
            else []
        )
        loss, loss_metrics = _compute_annotated_loss_with_metrics(
            loss_fn,
            pred,
            labels,
            {"global_loss_token_counts": global_loss_token_counts},
        )
        named_params = [
            (name, parameter)
            for name, parameter in model.named_parameters(remove_duplicate=False)
            if parameter.requires_grad
        ]
        grads = compute_parameter_gradients(loss, named_params)
        return FwdBwdOutputs(loss, grads, routing_metrics, loss_metrics)

    return fwd_bwd_step


def make_fwd_step(model, loss_fn):
    """Return a plain function that traces the model forward and the loss, without backward.

    For passes that only need the loss function's outputs (e.g. RL old-log-prob
    or reference-model log-probs, or validation). It runs under
    ``torch.no_grad()``, so the traced graph has no autograd and keeps no
    activations for a backward. MoE routing metrics are not collected: they
    describe the training step's batch.
    """

    def fwd_step(inputs, labels, global_loss_token_counts, extra_kwargs):
        with torch.no_grad():
            pred = model(inputs, **extra_kwargs)
            loss, loss_metrics = _compute_annotated_loss_with_metrics(
                loss_fn,
                pred,
                labels,
                {"global_loss_token_counts": global_loss_token_counts},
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
       - Splits optimizer param groups by mesh before LR scheduler creation.
       - For ``optimizer_compile='in_graph'`` (``compile.trace_optimizer_step``),
         marks optimizers capturable via upstream ``make_optimizer_capturable``
         and wires ``TracedOptimizerStep`` into ``make_fwd_bwd_step``.
    2. _make_fx_forward_backward_microbatch (Overridden):
       - Lowers joint fwd+loss+bwd (and optional ``TracedOptimizerStep``) trace
         applying PASS_PIPELINE_REGISTRY["tpu"], optionally via GraphSplitter.
    3. _preprocess_microbatch_groups / _forward_backward_body:
       - Without PP, run upstream's eager TrainingEngine path (the GraphRuntime
         is a GPU construct) with the fx trace as the per-microbatch body.
    """

    config: "TpuGraphTrainer.Config"

    def __init__(
        self,
        config: "TpuGraphTrainer.Config",
        *,
        model_config: Any,
        max_num_documents: int | None,
        output_dir: str,
        **kwargs: Any,
    ) -> None:
        # Ensure the 'tpu' pass pipeline is registered before the engine
        # validates, traces or compiles anything.
        register_tpu_pipeline()
        if hasattr(config.compile, "sync_optimizer_compile"):
            config.compile.sync_optimizer_compile()
            self._optimizer_in_graph = (
                config.compile.optimizer_compile == "in_graph"
            )
        else:
            if (
                config.compile.optimizer_compile == "separate_graph"
                and bool(getattr(config.compile, "trace_optimizer_step", False))
            ):
                raise ValueError(
                    "compile.trace_optimizer_step=True cannot be combined with "
                    "compile.optimizer_compile='separate_graph'."
                )
            self._optimizer_in_graph = (
                config.compile.optimizer_compile == "in_graph"
                or bool(getattr(config.compile, "trace_optimizer_step", False))
            )
            if self._optimizer_in_graph:
                config.compile.optimizer_compile = "in_graph"
                config.compile.trace_optimizer_step = True
        self._optimizer_separate_graph = (
            config.compile.optimizer_compile == "separate_graph"
        )
        super().__init__(
            config,
            model_config=model_config,
            max_num_documents=max_num_documents,
            output_dir=output_dir,
            **kwargs,
        )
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
        if self._optimizer_in_graph and getattr(
            self, "_collect_moe_routing_metrics", False
        ):
            logger.warning(
                "[moe_routing] MoE routing metrics are not logged: "
                "the in-graph optimizer step (TracedOptimizerStep) does not "
                "return them from the traced step."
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
        self._compiled_grad_norm = (
            CompiledGradNorm()
            if config.compile.compile_grad_norm and not self._optimizer_in_graph
            else None
        )
        self._graph_splitter = GraphSplitter.from_trainer_config(
            config,
            optimizer_in_graph=self._optimizer_in_graph,
        )
        # Capacity-bounded EP: compiled steps return each MoE layer's dropped
        # and total routes as one extra output, kept here for logging. Enabled
        # once the model is built (``_initialize_model``).
        self._ep_drop_stats_L2: torch.Tensor | None = None
        # `ep_overflow_mode="chunked"` layers: routes their overflow tail ran.
        self._ep_overflow_L: torch.Tensor | None = None
        # Receiving-rank routes (`valid + dropped + overflow`) per layer.
        self._ep_received_L: torch.Tensor | None = None
        self._ep_drop_stats_enabled = False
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
        if self._optimizer_in_graph:
            optimizer_step = TracedOptimizerStep(self.optim)
            self.optim._run_update = optimizer_step.recorded_grad_norm
            self._optimizer_step = optimizer_step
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
        global_loss_token_counts = loss_kwargs.pop("global_loss_token_counts")
        if loss_kwargs:
            raise ValueError(
                "TpuGraphTrainingEngine does not support extra loss_kwargs: "
                f"{sorted(loss_kwargs)}"
            )
        return self._make_fx_forward_backward_microbatch(
            model,
            inputs,
            labels,
            global_loss_token_counts,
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
        hf_assets_path: str,
        create_seed_checkpoint: bool = False,
        **kwargs: Any,
    ) -> None:
        super()._initialize_model(
            hf_assets_path=hf_assets_path,
            create_seed_checkpoint=create_seed_checkpoint,
            **kwargs,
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
        if self._optimizer_in_graph:
            # ``_configure_aux_loss_outputs`` already disabled aux-loss logging
            # and warned that ``optimizer_compile='in_graph'`` never runs the
            # aux-loss zeroing pre-hook. Drop only that hook so
            # ``TracedOptimizerStep`` accepts MoE models with ``AuxLoss`` while
            # still rejecting training-math hooks (e.g. MoE bias balancing,
            # ``qk_clip``, or bf16 moment initialization).
            from torchtitan.models.common.aux_loss import (  # pylint: disable=g-import-not-at-top
                _AuxLossZeroHook,
            )

            pre_hooks = getattr(optimizers, "_optimizer_step_pre_hooks", None)
            if isinstance(pre_hooks, dict):
                for handle_id in [
                    k
                    for k, hook in pre_hooks.items()
                    if isinstance(hook, _AuxLossZeroHook)
                ]:
                    del pre_hooks[handle_id]
        # Under EP, split optimizer param groups by device mesh, before the
        # engine builds the LR schedulers and the checkpointer.
        split_optimizers_by_mesh(optimizers)

    def _initialize_optim(self) -> None:
        self.optim = self.config.optim.build(
            model_parts=self.model_parts,
            parallelism_context=self.parallelism_context,
            training_steps=self.config.training.steps,
            pp_has_last_stage=self.pp_has_last_stage,
            cuda_graph_annotation_config=self.config.profiler.maybe_cuda_graph_annotation_config(),
            post_optimizer_build=self._register_optimizer_hooks,
        )
        if self._optimizer_in_graph:
            # Must run after split_optimizers_by_mesh (in post_optimizer_build)
            # and after LR schedulers are built inside self.config.optim.build
            # so initial_lr stays a host float for _HostLRScheduler.
            for opt in self.optim.optimizers:
                make_optimizer_capturable(opt)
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
        *,
        global_routing_token_counts: torch.Tensor,
    ) -> list[tuple[Any, ...]]:
        """Preprocess for the TPU fx path; GraphRuntime inputs only under PP."""
        if self._optimizer_in_graph:
            if self.parallelism_context.pp_enabled:
                raise ValueError(
                    "optimizer_compile='in_graph' does not support pipeline "
                    "parallelism or gradient accumulation."
                )
            if len(microbatch_groups) != 1 or len(microbatch_groups[0]) != 1:
                raise ValueError(
                    "optimizer_compile='in_graph' does not support pipeline "
                    "parallelism or gradient accumulation."
                )
        from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len

        with set_unflatten_seq_len(self.config.model.max_context_length):
            if self.parallelism_context.pp_enabled:
                return super()._preprocess_microbatch_groups(
                    microbatch_groups,
                    global_routing_token_counts=global_routing_token_counts,
                )
            return TrainingEngine._preprocess_microbatch_groups(
                self,
                microbatch_groups,
                global_routing_token_counts=global_routing_token_counts,
            )

    def _forward_backward_body(
        self,
        microbatch_groups: list[tuple[Any, ...]],
        global_loss_token_counts: torch.Tensor,
        *,
        defer_fsdp_gradient_reduction: bool,
        **kwargs: Any,
    ) -> LossAndMetrics:
        """Run the TPU fx trace (optionally with TracedOptimizerStep inside the graph)."""
        from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len

        with set_unflatten_seq_len(self.config.model.max_context_length):
            if self.parallelism_context.pp_enabled:
                return super()._forward_backward_body(
                    microbatch_groups,
                    global_loss_token_counts,
                    defer_fsdp_gradient_reduction=defer_fsdp_gradient_reduction,
                    **kwargs,
                )
            return TrainingEngine._forward_backward_body(
                self,
                microbatch_groups,
                global_loss_token_counts,
                defer_fsdp_gradient_reduction=defer_fsdp_gradient_reduction,
                **kwargs,
            )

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

    def forward_step(
        self,
        *,
        input_dict: dict[str, Any],
        global_loss_token_counts: torch.Tensor | None = None,
        global_valid_tokens: torch.Tensor | None = None,
        loss_fn: Any = None,
        cache_tag: Any = None,
    ) -> torch.Tensor:
        """Run the traced model forward and loss without backward (``aot_fx_trace`` only)."""
        from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len

        if global_loss_token_counts is None:
            global_loss_token_counts = global_valid_tokens
        assert global_loss_token_counts is not None, (
            "forward_step requires global_loss_token_counts"
        )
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
        with (
            set_unflatten_seq_len(
                getattr(getattr(self.config, "model", None), "max_context_length", None)
            ),
            self._activate_spmd(),
        ):
            inputs, labels, extra_kwargs, _ = cast(BaseModel, model).preprocess_inputs(
                input_dict,
                parallelism_context=self.parallelism_context,
                parallelism=self.config.parallelism,
                max_num_documents=self.max_num_documents,
            )
            return self._make_fx_forward_step(
                model,
                inputs,
                labels,
                global_loss_token_counts,
                extra_kwargs,
                loss_fn=self.loss_fn if loss_fn is None else loss_fn,
                cache_tag=cache_tag,
            )

    def _activate_spmd(self, **kwargs):
        if self.parallelism_context is None:
            return contextlib.nullcontext()
        return self.parallelism_context.activate_spmd(**kwargs)

    def _make_fx_forward_step(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        labels: Any,
        global_loss_token_counts: torch.Tensor,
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

        cache_key = forward_cache_key(
            cache_tag,
            self._trace_cache_key(inputs, labels, global_loss_token_counts, extra_kwargs),
        )
        if self._select_active_trace(cache_key):
            fwd_fn = make_fwd_step(model, loss_fn)
            with (
                self._activate_spmd(typechecking=False),
                _forward_only_trace_mode(model),
            ):
                self._traced_step = minimal_fx_tracer(
                    fwd_fn,
                    module=model,
                )(inputs, labels, global_loss_token_counts, extra_kwargs)
            if self.config.compile.enable_passes:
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
        with self._activate_spmd(
            typechecking=self.config.debug.spmd_typechecking,
        ):
            outputs = run_traced(self._traced_step, module=model)(
                inputs, labels, global_loss_token_counts, extra_kwargs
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
        global_loss_token_counts: torch.Tensor,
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
            maybe_register_attention_metadata_pytree_nodes,
        )

        # Register attention-metadata pytree nodes (e.g. BlockMask) before
        # flattening, as the trace does: otherwise the first step's key holds
        # the BlockMask as one opaque leaf (compared by identity) and every
        # later key, computed after the trace registered it, has a different
        # structure and never matches.
        maybe_register_attention_metadata_pytree_nodes()
        tree = (inputs, labels, global_loss_token_counts, extra_kwargs)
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
        global_loss_token_counts: torch.Tensor,
        params: tuple[torch.Tensor, ...],
        extra_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        """Override applying the TPU pipeline graph passes (and optional TracedOptimizerStep)."""
        from torchtitan.experiments.graph_trainer.common_utils import (
            accumulate_param_grads_,
            maybe_register_attention_metadata_pytree_nodes,
        )
        from torchtitan.experiments.graph_trainer.make_fx_tracer import (
            run_traced,
            minimal_fx_tracer,
        )
        from torchtitan.experiments.graph_trainer.spmd_graph_builder import (
            make_fwd_bwd_step,
        )
        from torchtitan.experiments.graph_trainer.passes import (
            apply_graph_passes,
        )
        from torchtitan.experiments.graph_trainer.remove_noop_passes import (
            remove_parameter_gradient_markers_pass,
        )

        optimizer_step = getattr(self, "_optimizer_step", None)
        optimizers = optimizer_step.optimizers if optimizer_step is not None else ()
        cache_key = self._trace_cache_key(
            inputs, labels, global_loss_token_counts, extra_kwargs
        )
        if self._select_active_trace(cache_key):
            if self.config.compile.precompile_artifact_dir:
                self._load_precompiled_fx_trace(
                    model,
                    (inputs, labels, global_loss_token_counts, extra_kwargs),
                )
            else:
                if optimizer_step is not None:
                    optimizer_step.initialize_state()
                    fwd_bwd_fn = make_fwd_bwd_step(
                        model,
                        self.loss_fn,
                        optimizer_step=optimizer_step,
                    )
                else:
                    fwd_bwd_fn = _make_tpu_fwd_bwd_step(
                        model,
                        self._traced_loss_fn(model),
                        collect_moe_routing_metrics=self._collect_moe_routing_metrics,
                    )
                if self._ep_drop_stats_enabled:
                    fwd_bwd_fn = _with_ep_drop_stat_outputs(fwd_bwd_fn, model)
                if self._ep_load_stats_enabled:
                    fwd_bwd_fn = _with_ep_load_stat_outputs(fwd_bwd_fn, model)
                maybe_register_attention_metadata_pytree_nodes()
                # Unlike upstream's GraphTrainingEngine, tracing honors
                # `debug.spmd_typechecking`, like the traced run below.
                with self._activate_spmd(
                    typechecking=self.config.debug.spmd_typechecking,
                ):
                    self._traced_step = minimal_fx_tracer(
                        fwd_bwd_fn,
                        module=model,
                        optimizers=optimizers,
                    )(
                        inputs,
                        labels,
                        global_loss_token_counts,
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
                    passes = pipeline_fn(
                        self._traced_step,
                        self.config,
                        parallelism_context=self.parallelism_context,
                    )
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
        with self._activate_spmd(
            typechecking=self.config.debug.spmd_typechecking,
        ):
            outputs = run_traced(
                self._traced_step, module=model, optimizers=optimizers
            )(
                inputs,
                labels,
                global_loss_token_counts,
                extra_kwargs,
            )
        # The load-stat wrapper is the outer one, so it unwraps first. Must run
        # before the precompiled-list/tuple check below so the (outputs, stats)
        # wrapper tuple is not misread as [loss, *grads].
        outputs = self._pop_ep_load_stat_outputs(outputs)
        outputs = self._pop_ep_drop_stat_outputs(outputs)
        if optimizer_step is not None:
            loss, grad_norm = outputs
            optimizer_step.record_grad_norm(grad_norm)
            self.last_loss_metrics = {}
            self.loss_metrics = {}
            return loss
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


def _with_ep_drop_stat_outputs(step_fn: Callable, model: nn.Module) -> Callable:
    """Returns ``step_fn`` with the MoE layers' EP drop stats as an extra output.

    The step's own outputs (a ``FwdBwdOutputs``) stay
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
    class Config(GraphTrainer.Config, TPUTrainerFields):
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
            self._prepare_tpu_config()
            if self.model is not None:
                from torchtitan.experiments.graph_trainer.common_utils import (
                    disable_inplace_wgrad_accum,
                )

                disable_inplace_wgrad_accum(self.model)
            GraphTrainer.Config.__post_init__(self)
            self._finalize_tpu_config()
            self._validate_tpu_fields()

        @classmethod
        def from_tpu_trainer_config(
            cls,
            base_config: TPUTrainerConfig,
            model_source: type[BaseModel.Config] | Callable[..., BaseModel.Config],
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
                try:
                    model_config_cls = type(
                        model_source("debugmodel", parallelism=base_config.parallelism)
                    )
                except TypeError:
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
        # Recipes may set model.max_context_length or the model after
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
        """Records each blocking batch fetch as goodput data loading."""
        return goodput.record_data_loading(
            super().microbatch_generator(data_iterable)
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
                validator.validate,
                goodput.EVAL_BADPUT,
                get_step=lambda: self.engine.num_completed_steps,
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
