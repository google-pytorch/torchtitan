# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, cast, NamedTuple

import torch
import torch.nn as nn
import torch.utils._pytree as pytree

from torchtitan.components.optimizer.optimizer import (
    collect_moe_routing_metric_tensors,
    set_moe_routing_metric_tensors,
)

from torchtitan.distributed import utils as dist_utils
from torchtitan.distributed.cudagraph import cudagraph_teardown, CUDAGraphWrapper
from torchtitan.experiments.graph_trainer.common_utils import (
    accumulate_param_grads_,
    compute_annotated_loss,
    compute_parameter_gradients,
    log_timer,
    maybe_register_blockmask_pytree_node,
)
from torchtitan.experiments.graph_trainer.configs import (
    GraphTrainerCompileConfig,
    trace_input_preparer_keys,
)
from torchtitan.experiments.graph_trainer.gradient_accumulation import (
    GraphGradientState,
)
from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
    TracedResult,
)
from torchtitan.experiments.graph_trainer.memory_policy import (
    validate_memory_policy_config,
)
from torchtitan.experiments.graph_trainer.passes import (
    apply_graph_passes,
    construct_default_graph_passes,
    construct_mandatory_graph_passes,
)
from torchtitan.experiments.graph_trainer.registry import (
    PASS_PIPELINE_REGISTRY,
    POST_INIT_HOOKS,
    PRE_TRAIN_STEP_HOOKS,
    TRACE_CALL_INPUT_PREPARERS,
    TRACE_INPUT_PREPARERS,
)
from torchtitan.experiments.graph_trainer.runner import GraphRunner
from torchtitan.observability import structured_logger as sl
from torchtitan.protocols import BaseModel
from torchtitan.tools.logging import logger
from torchtitan.trainer import Trainer


def _leaf_cache_signature(leaf: Any) -> Any:
    if isinstance(leaf, torch.Tensor):
        return (torch.Tensor, tuple(leaf.shape), leaf.dtype, leaf.device.type)
    try:
        hash(leaf)
        return (type(leaf), leaf)
    except TypeError:
        return (type(leaf), id(leaf))


def _maybe_apply_numa_binding(device_index: int, device_type: str) -> None:
    """Pin this process to the NUMA node of its GPU for local memory bandwidth.

    On multi-NUMA machines (e.g. GB200 NVLink-C2C), pinned-memory allocations
    that land on the GPU's local NUMA node get ~350 GB/s D2H bandwidth vs
    ~120 GB/s cross-NUMA. Must run before any pinned memory is allocated.
    """
    if device_type != "cuda":
        return
    from torch.numa.binding import (
        _maybe_apply_numa_binding_to_current_process,
        AffinityMode,
        NumaOptions,
    )

    _maybe_apply_numa_binding_to_current_process(
        device_index=device_index,
        numa_options=NumaOptions(
            affinity_mode=AffinityMode.NODE,
            should_fall_back_if_binding_fails=True,
        ),
    )
    logger.info("NUMA binding applied for GPU %d", device_index)


class FwdBwdOutputs(NamedTuple):
    """Outputs of the traced forward-backward step (``make_fwd_bwd_step``).

    The traced graph returns these flattened in field order, and ``run_traced``
    / ``GraphRunner`` rebuild the tuple, so call sites read fields by name.
    """

    loss: torch.Tensor
    # Parameter gradients, in ``named_parameters`` order; empty when the step
    # accumulates them into gradient buffers itself.
    grads: Sequence[torch.Tensor]
    routing_metrics: Sequence[torch.Tensor]
    # Whatever the loss function returned next to the loss (``{}`` for the
    # built-in losses, which then add no graph outputs).
    loss_metrics: Any


def make_fwd_bwd_step(
    model,
    loss_fn,
    *,
    accumulate_gradients: bool = False,
    collect_moe_routing_metrics: bool = False,
):
    """Return a plain function that traces the entire fwd+loss+bwd step.

    ``model`` and ``loss_fn`` are captured in the closure so neither shows up
    as a graph input. Pass ``model`` through ``minimal_fx_tracer(fn, module=model)``
    to thread its parameters/buffers as static graph inputs.

    The step returns ``FwdBwdOutputs``; its ``loss_metrics`` are the loss
    function's metrics (see ``compute_annotated_loss``).
    """

    def compute_step(inputs, labels, global_valid_tokens, extra_kwargs):
        pred = model(inputs, **extra_kwargs)
        routing_metrics = (
            collect_moe_routing_metric_tensors([model])
            if collect_moe_routing_metrics
            else []
        )
        # The loss function is not a submodule of the model, so
        # annotate_module_fqns won't tag it. Annotate it here so that
        # downstream passes (bucketing, SAC, kernel annotations) can
        # attribute loss nodes in the traced graph.
        loss, loss_metrics = compute_annotated_loss(
            loss_fn,
            pred,
            labels,
            {"global_valid_tokens": global_valid_tokens},
        )
        named_params = [
            (name, parameter)
            for name, parameter in model.named_parameters(remove_duplicate=False)
            if parameter.requires_grad
        ]
        grads = compute_parameter_gradients(loss, named_params)
        return loss, named_params, grads, routing_metrics, loss_metrics

    if not accumulate_gradients:

        def fwd_bwd_step(inputs, labels, global_valid_tokens, extra_kwargs):
            loss, _named_params, grads, routing_metrics, loss_metrics = (
                compute_step(inputs, labels, global_valid_tokens, extra_kwargs)
            )
            return FwdBwdOutputs(loss, list(grads), routing_metrics, loss_metrics)

        return fwd_bwd_step

    def fwd_bwd_step(
        gradient_buffers, inputs, labels, global_valid_tokens, extra_kwargs
    ):
        loss, named_params, grads, routing_metrics, loss_metrics = compute_step(
            inputs, labels, global_valid_tokens, extra_kwargs
        )
        for (fqn, _parameter), grad in zip(named_params, grads, strict=True):
            gradient_buffers[fqn].add_(grad)
        return FwdBwdOutputs(loss, [], routing_metrics, loss_metrics)

    return fwd_bwd_step


class GraphTrainer(Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        compile: GraphTrainerCompileConfig = field(
            default_factory=GraphTrainerCompileConfig
        )

    def __init__(self, config):
        super().__init__(config)

        validate_memory_policy_config(self.config.compile)

        _maybe_apply_numa_binding(self.device.index, self.device.type)

        # Lazy state for aot_fx_trace mode, keyed by _trace_cache_key.
        if self.config.compile.max_traced_shapes < 1:
            raise ValueError(
                "compile.max_traced_shapes must be >= 1, got "
                f"{self.config.compile.max_traced_shapes}"
            )
        # Input signature of the precompile artifact, read on first use.
        self._precompiled_input_signature: str | None = None
        # Active trace: the traced step and runner used by the current call. On a
        # cache miss they are reset to None so the trace path builds new ones.
        self._traced_step: TracedResult | None = None
        self._graph_runner: GraphRunner | None = None
        # Trace cache: _trace_cache_key(...) -> (traced step, graph runner), at
        # most compile.max_traced_shapes entries. _select_active_trace copies an
        # entry into the active trace; _cache_active_trace saves it back.
        self._trace_cache: dict[Any, tuple[TracedResult, GraphRunner | None]] = {}
        self._trainable_params: tuple[torch.Tensor, ...] | None = None
        self._graph_gradient_state: GraphGradientState | None = None
        # The loss function's metrics from the latest forward_backward_step
        # (``FwdBwdOutputs.loss_metrics``); with gradient accumulation, the
        # last microbatch's.
        self.last_loss_metrics: Any = None
        self._validate_inplace_graph_gradient_accumulation_config()
        if self.config.compile.enable_inplace_graph_gradient_accumulation:
            self._ensure_graph_gradient_state(self.model_parts[0])

        if self.config.compile.memory_policy == "sac_and_offload":
            from torch._functorch._activation_offloading.offload_ops import (
                pinned_memory_pool,
            )

            self._pinned_pool_ctx = pinned_memory_pool()
            self._pinned_pool_ctx.__enter__()
        else:
            self._pinned_pool_ctx = None

        # Run post-init hook for the active pass pipeline
        POST_INIT_HOOKS.get(self.config.compile.pass_pipeline, lambda _: None)(self)

    def forward_backward_step(
        self,
        *,
        input_dict: dict[str, Any] | list[dict[str, Any]],
        global_valid_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if self.parallel_dims.pp_enabled or self.config.compile.mode != "aot_fx_trace":
            return super().forward_backward_step(
                input_dict=input_dict,
                global_valid_tokens=global_valid_tokens,
            )

        assert isinstance(input_dict, dict)
        assert len(self.model_parts) == 1
        model = self.model_parts[0]

        with sl.log_trace_span("preprocess_inputs"):
            inputs, labels, extra_kwargs = cast(BaseModel, model).preprocess_inputs(
                input_dict,
                parallel_dims=self.parallel_dims,
                parallelism=self.config.parallelism,
            )
            # MTP returns one labels tensor per prediction; index 0 contains
            # the complete main-model labels used for token accounting.
            self.ntokens_seen += (
                labels[0].numel() if isinstance(labels, tuple) else labels.numel()
            )
        # remove_duplicate=False to preserve duplicate parameter entries
        # from weight tying (e.g. shared embedding/output weights).
        params = self._get_trainable_parameters(model)
        return self._make_fx_forward_backward_step(
            model,
            inputs,
            labels,
            global_valid_tokens,
            params,
            extra_kwargs,
        )

    def _load_precompiled_fx_trace(
        self,
        model: nn.Module,
        runtime_args: tuple[Any, ...],
    ) -> None:
        """Load a precompiled aot_fx_trace artifact from disk."""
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
                f"Run precompile_main with --compile.mode aot_fx_trace first."
            )

        config_fingerprint = compute_config_fingerprint(
            model, compile_config, self.parallel_dims
        )
        precompile_meshes = get_spmd_precompile_meshes(self.parallel_dims)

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

    def _trace_cache_key(
        self,
        inputs: torch.Tensor | tuple[torch.Tensor, ...],
        labels: Any,
        global_valid_tokens: torch.Tensor,
        extra_kwargs: dict[str, Any],
    ) -> Any:
        """Cache key for the traced step: flattened pytree structure and leaf shapes/dtypes."""
        flat, spec = pytree.tree_flatten(
            (inputs, labels, global_valid_tokens, extra_kwargs)
        )
        sigs = tuple(_leaf_cache_signature(x) for x in flat)
        return (spec, sigs)

    def _select_active_trace(self, cache_key: Any) -> bool:
        """Make the cached trace for ``cache_key`` the active trace.

        Returns False on a hit (the active trace is ready to run). On a miss,
        resets the active trace to None and returns True so the caller traces
        and compiles; the existing cache entries are kept.
        """
        cache = getattr(self, "_trace_cache", None)
        if cache is None:
            # Bare object.__new__ test stubs bypass __init__ and pre-populate _traced_step.
            return getattr(self, "_traced_step", None) is None
        if cache_key in cache:
            self._traced_step, self._graph_runner = cache[cache_key]
            return False
        max_shapes = int(getattr(self.config.compile, "max_traced_shapes", 1))
        if len(cache) >= max_shapes:
            raise RuntimeError(
                f"GraphTrainer already cached {len(cache)} shape(s) "
                f"(compile.max_traced_shapes={max_shapes}); cannot trace new "
                f"input shape {cache_key}. Raise --compile.max_traced_shapes or "
                "bucket inputs into fewer shapes."
            )
        logger.info(
            "GraphTrainer tracing new input shape (%d/%d): %s",
            len(cache) + 1,
            max_shapes,
            cache_key,
        )
        self._traced_step = None
        self._graph_runner = None
        return True

    def _cache_active_trace(self, cache_key: Any) -> None:
        """Save the active trace under ``cache_key`` once it has been traced."""
        cache = getattr(self, "_trace_cache", None)
        if cache is not None and self._traced_step is not None:
            cache[cache_key] = (self._traced_step, self._graph_runner)

    def _should_load_precompiled(
        self,
        inputs: torch.Tensor | tuple[torch.Tensor, ...],
        labels: Any,
        global_valid_tokens: torch.Tensor,
        extra_kwargs: dict[str, Any],
    ) -> bool:
        """On a trace-cache miss: load the precompile artifact (True) or trace live (False).

        The artifact holds one graph, traced by ``precompile_main`` for one set
        of input shapes recorded as its input signature. With
        ``compile.max_traced_shapes == 1`` the artifact is always loaded, as
        before; a signature mismatch is logged. With more shapes, only the miss
        whose inputs match the signature loads it; other shapes trace live.
        """
        compile_config = self.config.compile
        if not compile_config.precompile_artifact_dir:
            return False
        from torchtitan.experiments.graph_trainer.precompile import (
            compute_input_signature,
            describe_input_signature_mismatch,
            read_precompiled_input_signature,
        )
        from torchtitan.experiments.graph_trainer.storage import DiskStorageAdapter

        if getattr(self, "_precompiled_input_signature", None) is None:
            signature = read_precompiled_input_signature(
                DiskStorageAdapter(compile_config.precompile_artifact_dir)
            )
            if signature is None:
                # No artifact: _load_precompiled_fx_trace raises the usual error.
                return True
            self._precompiled_input_signature = signature
        artifact_signature = self._precompiled_input_signature
        max_shapes = int(getattr(compile_config, "max_traced_shapes", 1))
        if not artifact_signature:
            if max_shapes > 1:
                raise ValueError(
                    "The precompile artifact in "
                    f"'{compile_config.precompile_artifact_dir}' has no input "
                    "signature, so it cannot be matched to one of several "
                    "traced shapes (compile.max_traced_shapes="
                    f"{max_shapes}). Re-run precompile_main to save a new artifact."
                )
            return True
        signature = compute_input_signature(
            (inputs, labels, global_valid_tokens, extra_kwargs)
        )
        if signature == artifact_signature:
            return True
        mismatch = describe_input_signature_mismatch(artifact_signature, signature)
        if max_shapes == 1:
            logger.warning(
                "Loading the precompile artifact although it was traced for "
                "different inputs; re-run precompile_main if this is "
                "unexpected:\n%s",
                mismatch,
            )
            return True
        logger.info(
            "Inputs differ from the precompile artifact; tracing this shape "
            "in-process:\n%s",
            mismatch,
        )
        return False

    def _make_fx_forward_backward_step(
        self,
        model: nn.Module,
        inputs: torch.Tensor | tuple[torch.Tensor, ...],
        labels: torch.Tensor | tuple[torch.Tensor, ...],
        global_valid_tokens: torch.Tensor,
        params: tuple[torch.Tensor, ...],
        extra_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        maybe_register_blockmask_pytree_node()
        gradient_state = self._graph_gradient_state
        if gradient_state is not None:
            gradient_state.prepare_for_backward()
        cache_key = self._trace_cache_key(
            inputs, labels, global_valid_tokens, extra_kwargs
        )
        if self._select_active_trace(cache_key):
            if self._should_load_precompiled(
                inputs, labels, global_valid_tokens, extra_kwargs
            ):
                self._load_precompiled_fx_trace(
                    model,
                    (inputs, labels, global_valid_tokens, extra_kwargs),
                )
            else:
                fwd_bwd_fn = make_fwd_bwd_step(
                    model,
                    self.loss_fn,
                    accumulate_gradients=gradient_state is not None,
                    collect_moe_routing_metrics=self._collect_moe_routing_metrics,
                )
                trace_context = dist_utils.get_spmd_context(
                    parallel_dims=self.parallel_dims,
                    spmd_typechecking=False,
                )
                with trace_context(), log_timer("minimal_fx_tracer"):
                    self._traced_step = minimal_fx_tracer(
                        fwd_bwd_fn,
                        module=model,
                        graph_state=(
                            gradient_state.graph_state
                            if gradient_state is not None
                            else None
                        ),
                        prepare_inputs=self._prepare_trace_inputs,
                        prepare_call_inputs=self._prepare_trace_call_inputs,
                    )(
                        inputs,
                        labels,
                        global_valid_tokens,
                        extra_kwargs,
                    )
            if self.config.compile.enable_passes:
                pipeline_fn = PASS_PIPELINE_REGISTRY.get(
                    self.config.compile.pass_pipeline,
                    construct_default_graph_passes,
                )
                passes = pipeline_fn(
                    self._traced_step,
                    self.config,
                    parallel_dims=self.parallel_dims,
                )
            else:
                passes = construct_mandatory_graph_passes()
            self._traced_step.gm = apply_graph_passes(
                self._traced_step.gm,
                self._traced_step.example_inputs,
                passes,
                compile_config=self.config.compile,
                respect_disable_passes=self.config.compile.enable_passes,
            )
            self._cache_active_trace(cache_key)
        assert self._traced_step is not None
        if self._graph_runner is None:
            runtime_meshes = ()
            if self._traced_step.loaded_from_precompile:
                from torchtitan.experiments.graph_trainer.precompile import (
                    get_spmd_precompile_meshes,
                )

                runtime_meshes = tuple(get_spmd_precompile_meshes(self.parallel_dims))
            self._graph_runner = GraphRunner(
                self._traced_step,
                module=model,
                graph_state=(
                    gradient_state.graph_state if gradient_state is not None else None
                ),
                runtime_meshes=runtime_meshes,
            )
            self._cache_active_trace(cache_key)
        with self.train_context():
            outputs = self._graph_runner(
                inputs,
                labels,
                global_valid_tokens,
                extra_kwargs,
            )
        if not isinstance(outputs, FwdBwdOutputs):
            raise RuntimeError(
                "The traced step did not return FwdBwdOutputs (got "
                f"{type(outputs).__name__}); re-generate precompiled artifacts "
                "saved before this output format."
            )
        self.last_loss_metrics = outputs.loss_metrics
        if self._collect_moe_routing_metrics:
            set_moe_routing_metric_tensors([model], list(outputs.routing_metrics))
        if gradient_state is None:
            accumulate_param_grads_(
                params,
                outputs.grads,
                clone_grads_to_initialize_param_grad=isinstance(
                    self._traced_step.gm.forward, CUDAGraphWrapper
                ),
            )
        return outputs.loss

    def _ensure_graph_gradient_state(
        self,
        model: nn.Module,
    ) -> GraphGradientState:
        if self._graph_gradient_state is None:
            self._graph_gradient_state = GraphGradientState.create(
                model,
                self.optimizers,
            )
        return self._graph_gradient_state

    def _get_trainable_parameters(
        self,
        model: nn.Module,
    ) -> tuple[torch.Tensor, ...]:
        if self._graph_gradient_state is not None:
            return self._graph_gradient_state.parameters
        if self._trainable_params is None:
            # remove_duplicate=False preserves duplicate parameter entries from
            # weight tying (for example, shared embedding/output weights).
            self._trainable_params = tuple(
                parameter
                for _, parameter in model.named_parameters(remove_duplicate=False)
                if parameter.requires_grad
            )
        return self._trainable_params

    def _validate_inplace_graph_gradient_accumulation_config(self) -> None:
        if not self.config.compile.enable_inplace_graph_gradient_accumulation:
            return
        if self.config.compile.mode != "aot_fx_trace":
            raise ValueError(
                "GraphTrainer in-graph gradient accumulation requires "
                "compile.mode='aot_fx_trace'"
            )
        if self.parallel_dims.pp_enabled:
            raise ValueError(
                "GraphTrainer in-graph gradient accumulation does not yet "
                "support pipeline parallelism"
            )
        if len(self.model_parts) != 1:
            raise ValueError(
                "GraphTrainer in-graph gradient accumulation requires one model"
            )
        if self.config.compile.precompile_artifact_dir:
            raise ValueError(
                "GraphTrainer in-graph gradient accumulation does not yet "
                "support precompiled artifacts"
            )
        if self.config.compile.pass_pipeline in PASS_PIPELINE_REGISTRY:
            raise ValueError(
                "GraphTrainer in-graph gradient accumulation does not yet "
                "support custom pass pipelines"
            )

    def _prepare_trace_inputs(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        for pass_name in trace_input_preparer_keys(self.config.compile):
            prepare = TRACE_INPUT_PREPARERS.get(pass_name)
            if prepare is not None:
                prepare(self.config.compile, args, kwargs)

    def _prepare_trace_call_inputs(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        for pass_name in trace_input_preparer_keys(self.config.compile):
            prepare = TRACE_CALL_INPUT_PREPARERS.get(pass_name)
            if prepare is not None:
                prepared = prepare(self.config.compile, args, kwargs)
                if prepared is not None:
                    args, kwargs = prepared
        return args, kwargs

    def train_step(self, data_iterator: Iterator[dict[str, Any]]):
        PRE_TRAIN_STEP_HOOKS.get(self.config.compile.pass_pipeline, lambda _: None)(
            self
        )
        if self._graph_gradient_state is not None:
            self._graph_gradient_state.validate_grad_bindings()
        super().train_step(data_iterator)

    def close(self) -> None:
        if self._pinned_pool_ctx is not None:
            self._pinned_pool_ctx.__exit__(None, None, None)
            self._pinned_pool_ctx = None

        super().close()

        self._graph_runner = None
        if hasattr(self, "_trace_cache"):
            self._trace_cache.clear()
        self._trainable_params = None

        # See Note [explicit cudagraph teardown] in cudagraph.py
        cudagraph_teardown()
