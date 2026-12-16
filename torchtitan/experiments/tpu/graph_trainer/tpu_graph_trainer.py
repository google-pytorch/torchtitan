# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TpuGraphTrainer subclass for TPU with optional optimizer compilation.

Note there are 2 ways of compiling the optimizer graph on TPU:
1. Together with fwd+bwd+loss (when ``optimizer_compile='in_graph'``):
   TpuGraphTrainer directly traces the fused step,
   accessing the functional AdamW math and state buffer helpers from
   `torchtitan.experiments.tpu.compiled_optimizers.functional`.
2. As a separate graph (when ``optimizer_compile='separate_graph'`` on either
   TPU trainer): `apply_compiled_optimizer` handles DTensor subclass
   wrapping/unwrapping and compiles `optimizer.step()` as a standalone graph,
   reusing the same functional AdamW math.
"""

from __future__ import annotations

import base64
import collections
import contextlib
import dataclasses
import enum
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
import logging
import os
from typing import Any, cast, NamedTuple
import zlib

import torch
import torch.utils._pytree as pytree
from torch import nn
from torch.distributed.tensor import DTensor, Replicate

from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optimizer.optimizer import (
    collect_moe_routing_metric_tensors,
    set_moe_routing_metric_tensors,
)
from torchtitan.distributed import utils as dist_utils
from torchtitan.experiments.graph_trainer.configs import (
    GraphTrainerCompileConfig,
    to_graph_trainer_config,
)
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer
from torchtitan.experiments.tpu import goodput
from torchtitan.experiments.tpu import workarounds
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
from torchtitan.experiments.tpu.tpu_job_config import TPUTrainerConfig
from torchtitan.experiments.tpu.utils import with_split_optimizers_by_mesh
from torchtitan.protocols.model_spec import ModelSpec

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


class TpuGraphTrainer(GraphTrainer):
    """Branched specialization of GraphTrainer for TPU/PJRT execution.

    Core Extensions and Overrides over GraphTrainer:
    1. __init__:
       - Registers TPU pass pipeline (PASS_PIPELINE_REGISTRY["tpu"]).
       - Rejects chunked loss until it can preserve sequential chunk lifetimes.
       - Splits optimizer param groups by device mesh before the LR
         schedulers are built (split_optimizers_by_mesh).
       - Hooks TPU-specific metrics and profiling brackets.
       - Initializes compiled optimizer or optimizer-in-graph state.
    2. _make_fx_forward_backward_step (Overridden):
       - Lowers joint fwd+loss+bwd trace applying PASS_PIPELINE_REGISTRY["tpu"] graph passes.
    3. train_step and forward_backward_step (Overridden conditionally):
       - Delegates to super() when standard tracing is used.
       - Uses the fused optimizer path when optimizer_compile='in_graph'.

    New TPU/PJRT Methods:
    - _compiled_optimizer_step: Executes compiled_optimizer groups across meshes.
    - _register_optimizer_buffers: Registers persistent in-graph optstate buffers.
    - _train_step_optimizer_in_graph and _fwd_bwd_adamw_step: Joint
      fwd+loss+bwd+opt execution loop.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GraphTrainer.Config, TPUTrainerConfig):
        compile: TpuGraphTrainerCompileConfig = field(
            default_factory=TpuGraphTrainerCompileConfig
        )

        def __post_init__(self) -> None:
            if not isinstance(self.compile, TpuGraphTrainerCompileConfig):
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
                    names = {"enable", "components", "backend"} & source_fields
                values = {
                    name: getattr(source_compile, name) for name in names
                }
                # A generic GraphTrainer pipeline cannot lower a TPU graph.
                values["pass_pipeline"] = "tpu"
                self.compile = TpuGraphTrainerCompileConfig(**values)
            super(TpuGraphTrainer.Config, self).__post_init__()

        @classmethod
        def from_tpu_trainer_config(
            cls,
            base_config: TPUTrainerConfig,
            model_registry: Callable[[str], ModelSpec],
        ) -> TpuGraphTrainer.Config:
            """Convert a TPU recipe to the final GraphTrainer config type.

            The upstream converter copies shared job fields, replaces the model
            spec, and deliberately drops the regular Trainer compile config so
            this class supplies its GraphTrainer-specific default.
            """
            config = cast(
                TpuGraphTrainer.Config,
                to_graph_trainer_config(
                    base_config,
                    model_registry,
                    target_cls=cls,
                ),
            )
            maybe_use_maxtext_flops(base_config, config)
            return config

    def __init__(self, config: Config) -> None:
        """Override of GraphTrainer.__init__ adding TPU pipeline registration, Pallas loss, and opt-in-graph setup."""
        if isinstance(config.loss, ChunkedLossWrapper.Config):
            raise ValueError(
                "TPU GraphTrainer does not support ChunkedLossWrapper because "
                "FX unrolls its loop and defeats bounded-memory execution; use "
                "CrossEntropyLoss or PallasCrossEntropyLoss"
            )
        apply_tpu_graph_trainer_model_transforms(config)
        assert config.model_spec is not None
        parallelize_fn = config.model_spec.parallelize_fn
        assert parallelize_fn is not None

        def tpu_graph_parallelize(model, *args, **kwargs):
            workarounds.apply_patches(model, config)
            kwargs.pop("tpu_compile_mode", None)
            return parallelize_fn(model, *args, **kwargs)

        config.model_spec = dataclasses.replace(
            config.model_spec,
            parallelize_fn=tpu_graph_parallelize,
            post_optimizer_build_fn=with_split_optimizers_by_mesh(
                config.model_spec.post_optimizer_build_fn
            ),
        )
        # Ensure the 'tpu' pass pipeline is registered before GraphTrainer traces/compiles
        register_tpu_pipeline()

        # Trainer.__init__ builds `self.loss_fn` from `config.loss`; fill
        # `global_vocab_size` (spmd_types loss-parallel CE under TP) from the
        # final model config first, as TPUTrainer.__init__ does.
        from torchtitan.experiments.tpu.components.loss import set_global_vocab_size  # pylint: disable=g-import-not-at-top

        set_global_vocab_size(config.loss, config.model_spec.model)

        super().__init__(config)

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
                self.parallel_dims.world_mesh,
                self.parallel_dims._global_meshes,
                self.parallel_dims._single_axis_meshes,
            )

        self._optimizer_in_graph = (
            config.compile.optimizer_compile == "in_graph"
        )
        if self._optimizer_in_graph:
            _check_in_graph_optimizer_grad_accum(
                self.gradient_accumulation_steps
            )
            for opt in self.optimizers.optimizers:
                for group in opt.param_groups:
                    group["capturable"] = True
        self._compiled_grad_norm = (
            CompiledGradNorm() if config.compile.compile_grad_norm else None
        )

        # Only dump weight/buffer statistics when debug logging is explicitly enabled per review comment.
        if logger.isEnabledFor(logging.DEBUG):
            _dump_weight_stats(self.model_parts)

        if self._optimizer_in_graph:
            self._opt_state_registered = False

        self._optimizer_separate_graph = (
            config.compile.optimizer_compile == "separate_graph"
        )
        self._graph_splitter = GraphSplitter.from_trainer_config(
            config,
            optimizer_in_graph=self._optimizer_in_graph,
        )
        if self._optimizer_separate_graph:
            apply_compiled_optimizer(self)

        self._mfu_benchmark = None
        if config.tpu_config.enable_mfu_benchmark:
            self._mfu_benchmark = MfuBenchmark(
                self.metrics_processor,
                start_step=config.tpu_config.mfu_benchmark_start_step,
                final_step=config.training.steps,
            )

        # Capacity-bounded EP: compiled steps return each MoE layer's dropped
        # and total routes as one extra output, kept here for logging.
        self._ep_drop_stats_L2: torch.Tensor | None = None
        # `ep_overflow_mode="chunked"` layers: routes their overflow tail ran.
        self._ep_overflow_L: torch.Tensor | None = None
        self._ep_drop_stats_enabled = self._configure_ep_drop_stats(config)
        # `tpu_config.log_required_ep_capacity_factor`: compiled steps also
        # return each MoE layer's most-loaded token chunk, logged on metrics
        # steps as the required capacity factor.
        self._ep_load_stats_L2: torch.Tensor | None = None
        # `tpu_config.log_ep_expert_load_freq`: the load stats also carry each
        # MoE layer's routes per expert, summed here over the step's
        # microbatches and summarized every `freq` steps
        # (`_ep_expert_load_freq`, set by `_configure_ep_load_stats`).
        self._ep_expert_counts_LE: torch.Tensor | None = None
        self._ep_expert_load_tracker = None
        self._ep_load_stats_enabled = self._configure_ep_load_stats(config)

        self._wrap_goodput_badput()

    def init_distributed(self):
        """Records process group and device setup as goodput TPU init.

        Also starts goodput training preparation, which covers model build,
        parallelization and compilation setup. It ends when checkpoint load
        starts (load is recorded as checkpoint restore), or at the first train
        step.
        """
        with goodput.maybe_record(goodput.GoodputEvent.TPU_INIT):
            parallel_dims = super().init_distributed()
        goodput.start_training_preparation()
        return parallel_dims

    def batch_generator(self, data_iterable):
        """Records each blocking batch fetch as goodput data loading."""
        return goodput.record_data_loading(super().batch_generator(data_iterable))

    def _wrap_goodput_badput(self) -> None:
        """Records checkpoint save/restore and eval badput.

        Checkpoint saves and restores go to the library's native checkpoint
        buckets; eval (validation) is custom badput.
        """
        if not goodput.enabled():
            return
        goodput.wrap_checkpointer(
            getattr(self, "checkpointer", None), get_step=lambda: self.step
        )
        validator = getattr(self, "validator", None)
        if validator is not None and hasattr(validator, "validate"):
            validator.validate = goodput.wrap_with_custom_badput(
                validator.validate, goodput.EVAL_BADPUT
            )

    def train_step(
        self, data_iterator: Iterator[tuple[dict[str, torch.Tensor], torch.Tensor]]
    ) -> None:
        """Run the in-graph optimizer loop when that execution mode is selected."""
        goodput.record_step_start(self.step)
        # Per-expert counts are summed over this step's microbatches only.
        self._ep_expert_counts_LE = None
        if not self._optimizer_in_graph:
            super().train_step(data_iterator)
        else:
            self._train_step_optimizer_in_graph(data_iterator)
        if self._mfu_benchmark is not None:
            self._mfu_benchmark.record(self.step, self.ntokens_seen)
        if self.step in (1, 5, self.config.training.steps):
            self._maybe_log_ep_drop_stats()
        # Metrics steps already wait for the device to log the loss.
        if (
            self._ep_load_stats_enabled
            and getattr(self, "_log_required_ep_capacity_factor", True)
            and self.metrics_processor.should_log(self.step)
        ):
            self._maybe_log_ep_load_stats()
        expert_load_freq = getattr(self, "_ep_expert_load_freq", 0)
        if (
            self._ep_load_stats_enabled
            and expert_load_freq > 0
            and self.step % expert_load_freq == 0
        ):
            self._maybe_log_ep_expert_load()

    def _ep_step_stats_unavailable(
        self, config: Config, *, allow_stacked: bool = False
    ) -> str | None:
        """Why a compiled step can't return per-layer EP stats, or ``None``."""
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (  # pylint: disable=g-import-not-at-top
            StackedLayers,
        )

        if config.compile.precompile_artifact_dir:
            return "a precompiled step does not return them"
        if not allow_stacked and any(
            isinstance(module, StackedLayers)
            for part in self.model_parts
            for module in part.modules()
        ):
            return "stacked layers all run through layer 0's modules"
        return None

    def _configure_ep_drop_stats(self, config: Config) -> bool:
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
        unavailable = self._ep_step_stats_unavailable(config)
        if unavailable is not None:
            logger.warning(
                "[ep_capacity] EP is capacity-bounded, but dropped-route stats "
                f"are unavailable: {unavailable}"
            )
            return False
        return configure_ep_drop_stats(self.model_parts, enabled=True)

    def _configure_ep_load_stats(self, config: Config) -> bool:
        """Turns on EP load stats for the EP load logging flags.

        ``log_required_ep_capacity_factor`` needs each layer's
        ``[routed, balanced]`` rows; ``log_ep_expert_load_freq`` also its
        routes per expert. Returns whether they are collected, and warns when
        a flag is set but they can't be.
        """
        from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
            configure_ep_load_stats,
        )

        self._log_required_ep_capacity_factor = bool(
            config.tpu_config.log_required_ep_capacity_factor
        )
        self._ep_expert_load_freq = max(
            int(config.tpu_config.log_ep_expert_load_freq or 0), 0
        )
        want_counts = self._ep_expert_load_freq > 0
        if not (self._log_required_ep_capacity_factor or want_counts):
            return False
        unavailable = self._ep_step_stats_unavailable(
            config, allow_stacked=True
        )
        if unavailable is None and not configure_ep_load_stats(
            self.model_parts, enabled=True, expert_counts=want_counts
        ):
            unavailable = "no MoE layer runs a TPU EP transport"
        if unavailable is not None:
            logger.warning(
                "[ep_load] tpu_config.log_required_ep_capacity_factor or "
                "log_ep_expert_load_freq is set, but EP load stats are "
                f"unavailable: {unavailable}"
            )
            self._ep_expert_load_freq = 0
            return False
        return True

    def _pop_ep_drop_stat_outputs(self, outputs: Any) -> Any:
        """Unwraps ``_with_ep_drop_stat_outputs``'s ``(outputs, stats, overflow)``.

        Keeps the stats for logging and returns the step's own outputs.
        """
        if not self._ep_drop_stats_enabled:
            return outputs
        outputs, self._ep_drop_stats_L2, overflow = outputs
        self._ep_overflow_L = overflow[0] if overflow else None
        return outputs

    def _maybe_log_ep_drop_stats(self) -> torch.Tensor | None:
        """Logs global and worst-layer EP dropped-route rates when capacity-bounded.

        Sums the latest step's per-layer ``[dropped, total]`` route counts over
        every rank holding distinct tokens (the loss mesh, plus tp under EP)
        and logs one line; with gradient accumulation that is
        the last microbatch. Runs at only a few steps because it waits for the
        device. Returns the summed int64 ``[n_moe_layers, 2]`` counts on the
        CPU, or ``None`` when the counts aren't collected.
        """
        if not self._ep_drop_stats_enabled:
            return None
        local_L2 = self._ep_drop_stats_L2
        overflow_L = getattr(self, "_ep_overflow_L", None)
        if local_L2 is None:
            # Untraced step (compile.mode is not aot_fx_trace): the forward
            # left the counts on the MoE layers.
            from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
                collect_ep_drop_stat_tensors,
                collect_ep_overflow_stat_tensors,
            )

            (local_L2,) = collect_ep_drop_stat_tensors(self.model_parts)
            overflow = collect_ep_overflow_stat_tensors(self.model_parts)
            overflow_L = overflow[0] if overflow else None
        if overflow_L is not None and overflow_L.shape[0] != local_L2.shape[0]:
            # Only some layers are chunked: no per-layer column to attach.
            overflow_L = None
        with torch.no_grad():
            # A rank counts dropped routes for the rows it receives and total
            # routes for the tokens it sends, so the sum must span every rank
            # that holds distinct tokens: dp_replicate x dp_shard x cp, the
            # `loss` mesh (None when it has size 1). EP can also span tp
            # (efsdp * ep = dp_shard * cp * tp), and under EP the tp axis
            # splits the routed tokens like a sequence split (as for upstream's
            # MoE load-balance counts), so tp is summed too when EP is on.
            # Without that split, tp ranks would hold the same tokens and must
            # not be summed; drop stats only exist under EP. pp stages hold
            # different layers and are not summed.
            loss_mesh = self.parallel_dims.get_optional_mesh("loss")
            tp_mesh = (
                self.parallel_dims.get_optional_mesh("tp")
                if self.parallel_dims.ep_enabled
                else None
            )
            local_counts = local_L2.detach().to(torch.int64)
            if overflow_L is not None:
                # Sum the overflow routes in the same all-reduce, as a third
                # column, and split them off afterwards.
                local_counts = torch.cat(
                    [local_counts, overflow_L.detach().to(torch.int64)[:, None]],
                    dim=1,
                )
            global_counts = dist_utils.dist_sum_tensor(
                local_counts,
                loss_mesh,
                extra_pg=tp_mesh.get_group() if tp_mesh is not None else None,
            ).cpu()
            global_L2 = global_counts[:, :2]
        dropped_L = global_L2[:, 0].to(torch.float64)
        routes_L = global_L2[:, 1].to(torch.float64)
        total_dropped = int(global_L2[:, 0].sum().item())
        total_routes = int(global_L2[:, 1].sum().item())
        if total_routes <= 0:
            logger.warning(
                f"[ep_capacity] step={self.step} recorded no routed tokens"
            )
            return global_L2
        layer_rates = dropped_L / routes_L.clamp_min(1.0) * 100.0
        max_layer_pct = float(layer_rates.max().item())
        max_layer_idx = int(layer_rates.argmax().item())
        overall_pct = total_dropped / total_routes * 100.0
        logger.info(
            f"[ep_capacity] step={self.step} "
            f"dropped_routes={total_dropped}/{total_routes} "
            f"({overall_pct:.4f}%) "
            f"max_layer_drop={max_layer_pct:.4f}% (moe_layer={max_layer_idx}) "
            f"layers_with_drops={int((dropped_L > 0).sum().item())}"
            f"/{global_L2.shape[0]}"
        )
        if overflow_L is not None:
            # Chunked overflow drops nothing; this is the tail's depth.
            overflow_routes_L = global_counts[:, 2].to(torch.float64)
            overflow_rates = overflow_routes_L / routes_L.clamp_min(1.0) * 100.0
            logger.info(
                f"[ep_capacity] step={self.step} "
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
        stats = self._ep_load_stats_L2
        if (
            getattr(self, "_ep_expert_load_freq", 0) > 0
            and stats is not None
            and stats.shape[-1] > 2
        ):
            # Summed on the device: no host sync until the logging step.
            counts_LE = stats[:, 2:]
            self._ep_expert_counts_LE = (
                counts_LE
                if self._ep_expert_counts_LE is None
                else self._ep_expert_counts_LE + counts_LE
            )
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
        # Columns past the first two are the per-expert counts, if collected.
        local_L2 = local_L2[:, :2]
        with torch.no_grad():
            # Every EP rank sees its own experts' load, so the max spans the
            # same ranks as the drop-stat sum (see _maybe_log_ep_drop_stats).
            # Row counts fit int32, a safe all-reduce max on every backend.
            loss_mesh = self.parallel_dims.get_optional_mesh("loss")
            tp_mesh = (
                self.parallel_dims.get_optional_mesh("tp")
                if self.parallel_dims.ep_enabled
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
            f"[ep_load] step={self.step} "
            f"required_capacity_factor={float(factor_L[max_layer_idx]):.4f} "
            f"(moe_layer={max_layer_idx}) "
            f"median_layer={float(factor_L.median()):.4f} "
            f"per_layer=[{per_layer}]"
        )
        return global_L2

    def _maybe_log_ep_expert_load(self) -> dict[str, float] | None:
        """Logs how hot the experts were in the last step, and dumps the counts.

        Sums each MoE layer's routes per expert over this step's microbatches
        and over one EP group (the routes that group's ranks process) and over
        every rank holding distinct tokens (the job), then summarizes them
        with ``ep_placement.ExpertLoadTracker``: concentration, the busiest
        rank's load over the mean under the contiguous, strided, balanced
        (permutation) and replicated placements, and persistence against the
        previous logged step. Imbalances are maxed over the EP groups. Rank 0
        also saves both ``[n_moe_layers, E]`` histograms to
        ``<dump_folder>/ep_expert_load/step_<step>.pt`` for offline analysis.
        Returns the logged digest (``None`` when nothing is collected).
        """
        from torchtitan.experiments.tpu.components.ep_placement import (  # pylint: disable=g-import-not-at-top
            ExpertLoadTracker,
        )

        local_LE = self._ep_expert_counts_LE
        if local_LE is None:
            # Untraced step: the forward left the last microbatch's stats on
            # the MoE layers.
            from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
                collect_ep_load_stat_tensors,
            )

            stats = collect_ep_load_stat_tensors(self.model_parts)
            if not stats or stats[0].shape[-1] <= 2:
                return None
            local_LE = stats[0][:, 2:]
        ep_mesh = self.parallel_dims.get_optional_mesh("ep")
        ep_size = ep_mesh.size() if ep_mesh is not None else 1
        num_experts = local_LE.shape[-1]
        if num_experts % ep_size != 0:
            logger.warning(
                f"[ep_expert_load] {num_experts} experts do not divide over "
                f"ep={ep_size}; not summarizing"
            )
            return None
        with torch.no_grad():
            # Same token-holding ranks as the drop-stat sum.
            loss_mesh = self.parallel_dims.get_optional_mesh("loss")
            tp_mesh = (
                self.parallel_dims.get_optional_mesh("tp")
                if self.parallel_dims.ep_enabled
                else None
            )
            extra_pg = tp_mesh.get_group() if tp_mesh is not None else None
            group_LE, global_LE = _ep_group_and_global_sums(
                local_LE.detach(), ep_mesh, loss_mesh, extra_pg
            )
        if self._ep_expert_load_tracker is None:
            # One redundant slot per rank: the smallest replication budget.
            self._ep_expert_load_tracker = ExpertLoadTracker(
                ep=ep_size, num_redundant=ep_size if ep_size > 1 else 0
            )
        _, digest = self._ep_expert_load_tracker.update(group_LE, global_LE)
        # Worst EP group: max-reduce the per-group maxima.
        max_keys = sorted(
            k
            for k in digest
            if k.endswith("_max") and not k.startswith("spearman")
        )
        if max_keys:
            with torch.no_grad():
                worst = _dist_max_tensor(
                    torch.tensor(
                        [digest[k] for k in max_keys],
                        dtype=torch.float32,
                        device=local_LE.device,
                    ),
                    loss_mesh,
                    extra_pg=extra_pg,
                ).cpu()
            digest.update(zip(max_keys, worst.tolist()))

        def fmt(name: str) -> str:
            mx, med = digest.get(f"{name}_max"), digest.get(f"{name}_median")
            if mx is None:
                return ""
            return f"{name}={mx:.3f}/{med:.3f} "

        persistence = ""
        if "spearman_prev_median" in digest:
            persistence = (
                f"spearman_prev={digest['spearman_prev_median']:.3f}"
                f"/{digest['spearman_prev_min']:.3f} "
                f"top5%_jaccard_prev={digest['top_jaccard_prev_median']:.3f}"
            )
        logger.info(
            f"[ep_expert_load] step={self.step} ep={ep_size} "
            f"layers={global_LE.shape[0]} experts={num_experts} "
            "(imbalance max/median over layers) "
            f"{fmt('contiguous')}{fmt('strided')}{fmt('balanced_oracle')}"
            f"{fmt('balanced_stale')}{fmt('replicated_oracle')}"
            f"{fmt('hottest_x_ep')}"
            f"layers_hottest_over_rank_share="
            f"{int(digest.get('layers_hottest_over_rank_share', 0))} "
            f"top1%/5%/10%_share="
            f"{digest.get('top0.01_share_median', 0.0):.3f}/"
            f"{digest.get('top0.05_share_median', 0.0):.3f}/"
            f"{digest.get('top0.1_share_median', 0.0):.3f} "
            f"{persistence}"
        )
        if getattr(self.config.tpu_config, "log_ep_expert_load_counts", False):
            # One compact line for runs whose dump folder is not kept (e.g.
            # cluster pods): zlib-compressed int32 [n_moe_layers, E], base64.
            payload = base64.b64encode(
                zlib.compress(
                    global_LE.to(torch.int32).numpy().tobytes(), level=9
                )
            ).decode("ascii")
            logger.info(
                f"[ep_expert_load_counts] step={self.step} ep={ep_size} "
                f"shape={global_LE.shape[0]}x{num_experts} int32_zlib_b64={payload}"
            )
        if not torch.distributed.is_initialized() or (
            torch.distributed.get_rank() == 0
        ):
            dump_dir = os.path.join(self.config.dump_folder, "ep_expert_load")
            os.makedirs(dump_dir, exist_ok=True)
            torch.save(
                {
                    "step": self.step,
                    "ep": ep_size,
                    "group_LE": group_LE.to(torch.int32),
                    "global_LE": global_LE.to(torch.int32),
                    "digest": dict(digest),
                },
                os.path.join(dump_dir, f"step_{self.step:07d}.pt"),
            )
        return digest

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
        lr0 = float(self.lr_schedulers.schedulers[0].get_last_lr()[0])
        model.register_buffer(
            "_optstate_lr",
            torch.tensor(lr0, dtype=torch.float32, device=self.device),
            persistent=False,
        )
        self._optstate_param_fqns = param_fqns
        self._optstate_fqn_to_canonical = fqn_to_canonical
        self._opt_state_registered = True

    def _train_step_optimizer_in_graph(
        self,
        data_iterator: Iterator[tuple[dict[str, torch.Tensor], torch.Tensor]],
    ) -> None:
        """Run the TPU/PJRT joint fwd+loss+bwd+optimizer training loop."""
        from torchtitan.components.loss import IGNORE_INDEX
        from torchtitan.models.common.aux_loss import AuxLoss

        self._register_optimizer_buffers()

        lr = self.lr_schedulers.schedulers[0].get_last_lr()[0]
        parallel_dims = self.parallel_dims

        model = self.model_parts[0]
        model._optstate_lr.fill_(lr)

        should_log = self.metrics_processor.should_log(self.step)
        microbatches = []
        local_valid_tokens = torch.tensor(0, dtype=torch.int64)
        for _ in range(self.gradient_accumulation_steps):
            batch = next(data_iterator)
            if isinstance(batch, tuple):
                input_dict, labels = batch
                input_dict = dict(input_dict)
                input_dict["labels"] = labels
            else:
                input_dict = dict(batch)
            num_valid = input_dict.pop("num_valid_tokens", None)
            if num_valid is not None:
                local_valid_tokens += int(num_valid)
            else:
                local_valid_tokens += (input_dict["labels"] != IGNORE_INDEX).sum()
            microbatches.append(input_dict)
        local_valid_tokens = local_valid_tokens.to(self.device)
        if parallel_dims.dp_enabled:
            batch_mesh = parallel_dims.get_mesh("batch")
            global_valid_tokens = dist_utils.dist_sum_tensor(
                local_valid_tokens, batch_mesh
            )
        else:
            global_valid_tokens = local_valid_tokens.float()
        AuxLoss.set_step_denominator(global_valid_tokens)

        accumulated_losses = []
        for input_dict in microbatches:
            for k, v in input_dict.items():
                if isinstance(v, torch.Tensor):
                    input_dict[k] = v.to(self.device)
            loss = self.forward_backward_step(
                input_dict=input_dict,
                global_valid_tokens=global_valid_tokens,  # type: ignore[arg-type]
            )
            accumulated_losses.append(loss.detach())

        self.lr_schedulers.step()
        loss = torch.sum(torch.stack(accumulated_losses))

        if not should_log:
            return

        if parallel_dims.dp_cp_enabled:
            loss_mesh = parallel_dims.get_optional_mesh("loss")
            global_avg_loss = dist_utils.dist_sum(loss.detach(), loss_mesh)
            global_max_loss = global_avg_loss
        else:
            global_avg_loss = global_max_loss = float(loss.detach().item())

        # Read only on logging steps, so other steps add no device-to-host sync.
        grad_norm_t = self._last_grad_norm
        if grad_norm_t is None:
            grad_norm = 0.0
        else:
            if isinstance(grad_norm_t, DTensor):
                # Reduce across the mesh if still partial (no-op if already
                # replicated), matching dist_utils.clip_grad_norm_.
                grad_norm_t = grad_norm_t.full_tensor()
            grad_norm = float(grad_norm_t.item())

        self.metrics_processor.log(
            self.step,
            global_avg_loss,
            global_max_loss,
            grad_norm,
            extra_metrics={"lr": lr, "n_tokens_seen": self.ntokens_seen},
        )

    def forward_backward_step(
        self,
        *,
        input_dict: dict[str, Any] | list[dict[str, Any]],
        global_valid_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Include AdamW when the in-graph optimizer mode is selected."""
        from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len

        with set_unflatten_seq_len(self.config.training.max_context_length):
            if not self._optimizer_in_graph:
                return super().forward_backward_step(
                    input_dict=input_dict,
                    global_valid_tokens=global_valid_tokens,
                )
            assert isinstance(input_dict, dict)
            return self._fwd_bwd_adamw_step(
                input_dict=input_dict,
                global_valid_tokens=global_valid_tokens,
            )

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
        from torchtitan.protocols.model import BaseModel

        if loss_fn is not None and cache_tag is None:
            raise ValueError(
                "forward_step(loss_fn=...) needs a cache_tag: the loss is traced "
                "into the cached graph, and an untagged custom loss would reuse "
                "the graph cached for another loss function"
            )
        if self.parallel_dims.pp_enabled or self.config.compile.mode != "aot_fx_trace":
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
        with set_unflatten_seq_len(self.config.training.max_context_length):
            inputs, labels, extra_kwargs = cast(BaseModel, model).preprocess_inputs(
                input_dict,
                parallel_dims=self.parallel_dims,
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
            trace_context = dist_utils.get_spmd_context(
                parallel_dims=self.parallel_dims,
                spmd_typechecking=False,
            )
            with self.train_context(), trace_context(), _forward_only_trace_mode(model):
                self._traced_step = minimal_fx_tracer(
                    fwd_fn,
                    module=model,
                    prepare_inputs=self._prepare_trace_inputs,
                    prepare_call_inputs=self._prepare_trace_call_inputs,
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
        with self.train_context():
            outputs = run_traced(self._traced_step, module=model)(
                inputs, labels, global_valid_tokens, extra_kwargs
            )
        if not isinstance(outputs, FwdOutputs):
            raise RuntimeError(
                "The traced forward step did not return FwdOutputs (got "
                f"{type(outputs).__name__})"
            )
        self.last_loss_metrics = outputs.loss_metrics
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

    def _make_fx_forward_backward_step(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        labels: torch.Tensor,
        global_valid_tokens: torch.Tensor,
        params: list[torch.Tensor],
        extra_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        """Override of GraphTrainer._make_fx_forward_backward_step applying TPU pipeline graph passes."""
        from torchtitan.experiments.graph_trainer.common_utils import (
            accumulate_param_grads_,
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
                    self.loss_fn,
                    collect_moe_routing_metrics=self._collect_moe_routing_metrics,
                )
                if self._ep_drop_stats_enabled:
                    fwd_bwd_fn = _with_ep_drop_stat_outputs(fwd_bwd_fn, model)
                if self._ep_load_stats_enabled:
                    fwd_bwd_fn = _with_ep_load_stat_outputs(fwd_bwd_fn, model)
                trace_context = dist_utils.get_spmd_context(
                    parallel_dims=self.parallel_dims,
                    spmd_typechecking=False,
                )
                with self.train_context(), trace_context():
                    self._traced_step = minimal_fx_tracer(
                        fwd_bwd_fn,
                        module=model,
                        prepare_inputs=self._prepare_trace_inputs,
                        prepare_call_inputs=self._prepare_trace_call_inputs,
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
        with self.train_context():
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

    def _clip_grad_norm(self) -> torch.Tensor:
        if self._compiled_grad_norm is None:
            return super()._clip_grad_norm()
        parameters = [p for m in self.model_parts for p in m.parameters()]
        return self._compiled_grad_norm.clip_grad_norm_(
            parameters,
            self.config.training.max_norm,
        )

    def _fwd_bwd_adamw_step(
        self,
        *,
        input_dict: dict[str, Any],
        global_valid_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """TPU/PJRT addition: lowers and runs joint forward, backward, and AdamW optimizer FX graph step."""
        from torchtitan.experiments.graph_trainer.make_fx_tracer import (
            run_traced,
            minimal_fx_tracer,
        )
        from torchtitan.experiments.graph_trainer.passes import apply_graph_passes
        from torchtitan.protocols.model import BaseModel
        from typing import cast

        assert len(self.model_parts) == 1
        model = self.model_parts[0]

        inputs, labels, extra_kwargs = cast(BaseModel, model).preprocess_inputs(
            input_dict,
            parallel_dims=self.parallel_dims,
            parallelism=self.config.parallelism,
            max_num_documents=self.dataloader.max_num_documents,
            max_context_length=self.config.training.max_context_length,
        )
        self.ntokens_seen += (
            labels[0].numel() if isinstance(labels, tuple) else labels.numel()
        )

        cache_key = self._trace_cache_key(
            inputs, labels, global_valid_tokens, extra_kwargs
        )
        if self._select_active_trace(cache_key):
            param_fqns = list(self._optstate_param_fqns)
            betas = tuple(self.optimizers.optimizers[0].param_groups[0]["betas"])
            wd = float(self.optimizers.optimizers[0].param_groups[0]["weight_decay"])
            eps = float(self.optimizers.optimizers[0].param_groups[0]["eps"])
            max_norm_val = getattr(self.config.training, "max_norm", None)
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
            if self._ep_drop_stats_enabled:
                fwd_bwd_adamw = _with_ep_drop_stat_outputs(fwd_bwd_adamw, model)
            if self._ep_load_stats_enabled:
                fwd_bwd_adamw = _with_ep_load_stat_outputs(fwd_bwd_adamw, model)

            trace_context = dist_utils.get_spmd_context(
                parallel_dims=self.parallel_dims,
                spmd_typechecking=False,
            )
            with self.train_context(), trace_context():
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

        with self.train_context():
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


def _with_ep_drop_stat_outputs(step_fn: Callable, model: nn.Module) -> Callable:
    """Returns ``step_fn`` with the MoE layers' EP drop stats as an extra output.

    The step's own outputs (a ``FwdBwdOutputs`` / ``FwdBwdAdamWOutputs``) stay
    nested as the first element of an ``(outputs, stats, overflow)`` triple
    (``overflow`` is ``[overflow_L]`` for chunked overflow, else ``[]``), so
    the traced output spec rebuilds them with their field names, and
    ``TpuGraphTrainer._pop_ep_drop_stat_outputs`` unwraps the triple.
    """
    from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
        collect_ep_drop_stat_tensors,
        collect_ep_overflow_stat_tensors,
    )

    def step_with_ep_drop_stats(inputs, labels, global_valid_tokens, extra_kwargs):
        outputs = step_fn(inputs, labels, global_valid_tokens, extra_kwargs)
        (stats_L2,) = collect_ep_drop_stat_tensors([model])
        # `[overflow_L]` with `ep_overflow_mode="chunked"`, else `[]`.
        overflow = collect_ep_overflow_stat_tensors([model])
        return outputs, stats_L2, overflow

    return step_with_ep_drop_stats


def _with_ep_load_stat_outputs(step_fn: Callable, model: nn.Module) -> Callable:
    """Returns ``step_fn`` with the MoE layers' EP load stats as an extra output.

    The same ``(outputs, stats)`` nesting as ``_with_ep_drop_stat_outputs``;
    ``TpuGraphTrainer._pop_ep_load_stat_outputs`` unwraps it.
    """
    from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
        collect_ep_load_stat_tensors,
    )

    def step_with_ep_load_stats(inputs, labels, global_valid_tokens, extra_kwargs):
        outputs = step_fn(inputs, labels, global_valid_tokens, extra_kwargs)
        (stats_L2,) = collect_ep_load_stat_tensors([model])
        return outputs, stats_L2

    return step_with_ep_load_stats


def _ep_group_and_global_sums(
    local_LE: torch.Tensor,
    ep_mesh: Any,
    loss_mesh: Any,
    extra_pg: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sums ``local_LE`` over this rank's EP group and over every rank.

    Uses only collectives over ``loss_mesh`` (and ``extra_pg``), never over the
    EP group itself. On TPU, an eager all-reduce over the EP process group
    between compiled steps corrupts the next step's backward when the scan's
    2-microbatch MoE pipeline is on: the grad norm jumps ~300x and stays there.
    So each EP group gets a slot keyed by its lowest global rank: a max-reduce
    of a one-hot ``[world]`` vector finds the groups present, then one int32
    sum of the ``[n_groups, L, E]`` slots gives every group's counts at once.
    Counts fit int32, a safe all-reduce on every backend. Assumes each EP group
    lies within ``loss_mesh``'s ranks, as the drop-stat sums do.

    Returns int64 CPU ``(group_LE, global_LE)``.
    """
    local = local_LE.to(torch.int32)
    distributed = torch.distributed
    if ep_mesh is not None and distributed.is_initialized():
        key = min(distributed.get_process_group_ranks(ep_mesh.get_group()))
        world = distributed.get_world_size()
    else:
        key, world = 0, 1
    present = torch.zeros(world, dtype=torch.int32, device=local.device)
    present[key] = 1
    present = _dist_max_tensor(present, loss_mesh, extra_pg=extra_pg).cpu()
    keys = present.nonzero().flatten().tolist()
    slot = keys.index(key)
    slots = torch.zeros(
        (len(keys), *local.shape), dtype=torch.int32, device=local.device
    )
    slots[slot] = local
    slots = (
        dist_utils.dist_sum_tensor(slots, loss_mesh, extra_pg=extra_pg)
        .cpu()
        .to(torch.int64)
    )
    return slots[slot], slots.sum(dim=0)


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
            # expert efsdp×ep). Group per-grad norms by DeviceMesh and reduce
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
