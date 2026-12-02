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

import dataclasses
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
import logging
import os
from typing import Any, cast, NamedTuple

import torch
from torch import nn
from torch.distributed.tensor import DTensor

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
    construct_tpu_transform_passes,
    register as register_tpu_pipeline,
)
from torchtitan.experiments.tpu.tpu_job_config import TPUTrainerConfig
from torchtitan.experiments.tpu.utils import with_split_optimizers_by_mesh
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.tools.logging import logger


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
        self._ep_drop_stats_enabled = self._configure_ep_drop_stats(config)
        # ep_overflow_retry: micro-batches re-run with the dropless program,
        # and each capped traced step's dropless twin, by id of the capped one.
        self._ep_overflow_retry = self._configure_ep_overflow_retry(config)
        self.ep_overflow_retries = 0
        self._ep_dropless_steps: dict[int, tuple[Any, Any]] = {}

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
        if not self._optimizer_in_graph:
            super().train_step(data_iterator)
        else:
            self._train_step_optimizer_in_graph(data_iterator)
        if self._mfu_benchmark is not None:
            self._mfu_benchmark.record(self.step, self.ntokens_seen)
        if self.step in (1, 5, self.config.training.steps):
            self._maybe_log_ep_drop_stats()

    def _configure_ep_drop_stats(self, config: Config) -> bool:
        """Turns on dropped-route counts when any MoE layer is capacity-bounded.

        Returns whether they are collected. Warns when they can't be, since a
        capacity-bounded run must report its drop rate.
        """
        from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
            configure_ep_drop_stats,
            ep_capacity_bounded,
        )
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (  # pylint: disable=g-import-not-at-top
            StackedLayers,
        )

        if not ep_capacity_bounded(self.model_parts):
            return False
        unavailable = None
        if config.compile.precompile_artifact_dir:
            unavailable = "a precompiled step does not return them"
        elif any(
            isinstance(module, StackedLayers)
            for part in self.model_parts
            for module in part.modules()
        ):
            unavailable = "stacked layers all run through layer 0's modules"
        if unavailable is not None:
            logger.warning(
                "[ep_capacity] EP is capacity-bounded, but dropped-route stats "
                f"are unavailable: {unavailable}"
            )
            return False
        return configure_ep_drop_stats(self.model_parts, enabled=True)

    def _configure_ep_overflow_retry(self, config: Config) -> bool:
        """Whether micro-batches that drop EP routes are re-run dropless.

        Requested by ``tpu_config.ep_overflow_retry`` or a capacity-bounded
        dispatcher's ``ep_overflow_retry``. Raises when requested but the
        retry cannot run, since the run would then silently drop routes.
        """
        from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
            ep_capacity_bounded,
            ep_overflow_retry_requested,
        )

        requested = bool(
            getattr(config.tpu_config, "ep_overflow_retry", None)
        ) or ep_overflow_retry_requested(self.model_parts)
        if not requested:
            return False
        if not ep_capacity_bounded(self.model_parts):
            logger.warning(
                "[ep_capacity] ep_overflow_retry is on, but no MoE layer has a"
                " capacity-bounded EP buffer (dropless): nothing to retry"
            )
            return False
        reason = None
        if not self._ep_drop_stats_enabled:
            reason = (
                "it reads the per-layer dropped-route counts, which are"
                " unavailable (see the [ep_capacity] warning above)"
            )
        elif self._optimizer_in_graph:
            reason = "the in-graph optimizer steps before the overflow is known"
        elif self.parallel_dims.pp_enabled:
            reason = "pipeline parallelism does not run the traced step"
        elif config.compile.mode != "aot_fx_trace":
            reason = (
                f"it needs compile.mode='aot_fx_trace', got"
                f" {config.compile.mode!r}"
            )
        if reason is not None:
            raise ValueError(
                f"[ep_capacity] ep_overflow_retry cannot run: {reason}"
            )
        logger.info(
            "[ep_capacity] ep_overflow_retry: micro-batches that drop a route"
            " on any rank re-run with a dropless program (compiled on first"
            " overflow)"
        )
        return True

    def _ep_global_dropped_routes(self) -> int:
        """Routes the latest step dropped on every rank: one all-reduce and sync.

        Sums over the same ranks as ``_maybe_log_ep_drop_stats`` (the loss
        mesh, plus tp under EP), which with pp disabled is every rank, so all
        ranks agree on whether to re-run and their collectives stay matched.
        """
        local_L2 = self._ep_drop_stats_L2
        if local_L2 is None:
            raise RuntimeError(
                "ep_overflow_retry: the traced step returned no EP drop stats"
            )
        if isinstance(local_L2, DTensor):
            local_L2 = local_L2.to_local()
        with torch.no_grad():
            # FP32: only "> 0" matters, and int32 could overflow the global sum.
            local = local_L2.detach()[:, 0].to(torch.float32).sum().reshape(1)
            loss_mesh = self.parallel_dims.get_optional_mesh("loss")
            tp_mesh = (
                self.parallel_dims.get_optional_mesh("tp")
                if self.parallel_dims.ep_enabled
                else None
            )
            total = dist_utils.dist_sum_tensor(
                local,
                loss_mesh,
                extra_pg=tp_mesh.get_group() if tp_mesh is not None else None,
            )
            return int(total.cpu().item())

    def _pop_ep_drop_stat_outputs(self, outputs: Any) -> Any:
        """Unwraps ``_with_ep_drop_stat_outputs``'s ``(outputs, stats)`` pair.

        Keeps the stats for logging and returns the step's own outputs.
        """
        if not self._ep_drop_stats_enabled:
            return outputs
        outputs, self._ep_drop_stats_L2 = outputs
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
        if local_L2 is None:
            # Untraced step (compile.mode is not aot_fx_trace): the forward
            # left the counts on the MoE layers.
            from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
                collect_ep_drop_stat_tensors,
            )

            (local_L2,) = collect_ep_drop_stat_tensors(self.model_parts)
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
            global_L2 = dist_utils.dist_sum_tensor(
                local_L2.detach().to(torch.int64),
                loss_mesh,
                extra_pg=tp_mesh.get_group() if tp_mesh is not None else None,
            ).cpu()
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

        self.metrics_processor.log(
            self.step,
            global_avg_loss,
            global_max_loss,
            0.0,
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

    def _make_fx_forward_backward_step(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        labels: torch.Tensor,
        global_valid_tokens: torch.Tensor,
        params: list[torch.Tensor],
        extra_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        """Override of GraphTrainer._make_fx_forward_backward_step applying TPU pipeline graph passes.

        Runs the traced step and adds its gradients to ``param.grad``. With
        ``ep_overflow_retry``, the gradients are added only when no rank
        dropped an EP route; otherwise they are discarded and the micro-batch
        re-runs with the dropless twin of the traced step
        (``ep_dropless_context``), whose gradients, loss and metrics replace
        the capped run's.
        """
        step_args = (
            model,
            inputs,
            labels,
            global_valid_tokens,
            params,
            extra_kwargs,
        )
        loss, uniq_params, uniq_grads = self._run_fx_forward_backward_step(
            *step_args
        )
        if self._ep_overflow_retry:
            dropped = self._ep_global_dropped_routes()
            if dropped > 0:
                del uniq_grads
                loss, uniq_params, uniq_grads = self._rerun_ep_dropless(
                    step_args, dropped
                )
        # Sum, not assign, so gradient accumulation keeps every microbatch.
        # Each microbatch loss is divided by the whole step's token count, so
        # the sum is the full-batch mean.
        self._accumulate_graph_grads(uniq_params, uniq_grads)
        return loss

    def _rerun_ep_dropless(
        self, step_args: tuple[Any, ...], dropped: int
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Re-runs one micro-batch with the dropless twin of the current traced step.

        The twin is traced and compiled under ``ep_dropless_context`` on the
        first overflow of each capped traced step (e.g. each plugin slot
        length), then cached; the capped step is restored afterwards.
        """
        from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
            ep_dropless_context,
        )

        self.ep_overflow_retries += 1
        capped_step, capped_runner = self._traced_step, self._graph_runner
        key = id(capped_step)
        cached = self._ep_dropless_steps.get(key)
        logger.warning(
            f"[ep_capacity] step={self.step} micro-batch dropped {dropped}"
            " routes; re-running it dropless (retry"
            f" #{self.ep_overflow_retries}"
            f"{', compiling the dropless step' if cached is None else ''})"
        )
        self._traced_step, self._graph_runner = (
            (None, None) if cached is None else cached[1]
        )
        try:
            with ep_dropless_context(self.model_parts):
                result = self._run_fx_forward_backward_step(*step_args)
            # Keep the capped step alive with its twin so its id stays unique.
            self._ep_dropless_steps[key] = (
                capped_step,
                (self._traced_step, self._graph_runner),
            )
        finally:
            self._traced_step, self._graph_runner = capped_step, capped_runner
        return result

    def _accumulate_graph_grads(
        self, uniq_params: list[torch.Tensor], uniq_grads: list[torch.Tensor]
    ) -> None:
        from torchtitan.experiments.graph_trainer.common_utils import (  # pylint: disable=g-import-not-at-top
            accumulate_param_grads_,
        )

        if os.environ.get("TT_FOREACH_GRAD_ACCUM", "0") == "1":
            _accumulate_param_grads_foreach_(
                uniq_params, uniq_grads, accumulate_param_grads_
            )
        else:
            accumulate_param_grads_(uniq_params, uniq_grads)

    def _run_fx_forward_backward_step(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        labels: torch.Tensor,
        global_valid_tokens: torch.Tensor,
        params: list[torch.Tensor],
        extra_kwargs: dict[str, Any],
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Traces (once) and runs the step; returns its loss and unique param grads."""
        from torchtitan.experiments.graph_trainer.common_utils import (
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
        if self._traced_step is None:
            if self.config.compile.precompile_artifact_dir:
                self._load_precompiled_fx_trace(model)
            else:
                fwd_bwd_fn = make_fwd_bwd_step(
                    model,
                    self.loss_fn,
                    collect_moe_routing_metrics=self._collect_moe_routing_metrics,
                )
                if self._ep_drop_stats_enabled:
                    fwd_bwd_fn = _with_ep_drop_stat_outputs(fwd_bwd_fn, model)
                maybe_register_blockmask_pytree_node()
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
        with self.train_context():
            outputs = run_traced(self._traced_step, module=model)(
                inputs,
                labels,
                global_valid_tokens,
                extra_kwargs,
            )
        outputs = self._pop_ep_drop_stat_outputs(outputs)
        self.last_loss_metrics = outputs.loss_metrics
        if self._collect_moe_routing_metrics:
            set_moe_routing_metric_tensors([model], list(outputs.routing_metrics))

        uniq_params, uniq_grads = _unique_param_grads(params, outputs.grads)
        return outputs.loss, uniq_params, uniq_grads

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
        from torchtitan.experiments.graph_trainer.common_utils import (
            maybe_register_blockmask_pytree_node,
        )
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

        if self._traced_step is None:
            maybe_register_blockmask_pytree_node()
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

        with self.train_context():
            outputs = run_traced(self._traced_step, module=model)(
                inputs,
                labels,
                global_valid_tokens,
                extra_kwargs,
            )

        outputs = self._pop_ep_drop_stat_outputs(outputs)
        self.last_loss_metrics = outputs.loss_metrics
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
    nested as the first element of a ``(outputs, stats)`` pair, so the traced
    output spec rebuilds them with their field names, and
    ``TpuGraphTrainer._pop_ep_drop_stat_outputs`` unwraps the pair.
    """
    from torchtitan.experiments.tpu.components.token_dispatcher import (  # pylint: disable=g-import-not-at-top
        collect_ep_drop_stat_tensors,
    )

    def step_with_ep_drop_stats(inputs, labels, global_valid_tokens, extra_kwargs):
        outputs = step_fn(inputs, labels, global_valid_tokens, extra_kwargs)
        (stats_L2,) = collect_ep_drop_stat_tensors([model])
        return outputs, stats_L2

    return step_with_ep_drop_stats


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

        if max_norm is not None and max_norm > 0.0:
            total_norm = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(g) for g in grads]),
                2.0,
            )
            clip_coef = max_norm / (total_norm + _GRAD_CLIP_EPS)
            clip_coef_clamped = torch.clamp(clip_coef, max=_GRAD_CLIP_MAX_SCALE)
            grads = tuple(g * clip_coef_clamped for g in grads)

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
        )

    return fwd_bwd_adamw


def _accumulate_param_grads_foreach_(
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor | None],
    fallback_fn: Callable[..., None],
) -> None:
    """Fast C++ ``torch._foreach_add_`` gradient accumulation across local shards."""
    from collections import defaultdict

    fallback_params: list[torch.Tensor] = []
    fallback_grads: list[torch.Tensor | None] = []
    grouped_dst: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = (
        defaultdict(list)
    )
    grouped_src: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = (
        defaultdict(list)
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
                if dst_t.shape == src_t.shape and dst_t.stride() == src_t.stride():
                    key = (dst_t.device, dst_t.dtype)
                    grouped_dst[key].append(dst_t)
                    grouped_src[key].append(src_t)
                    continue
            fallback_params.append(param)
            fallback_grads.append(grad)
        elif not isinstance(p_grad, DTensor) and not isinstance(grad, DTensor):
            if p_grad.shape == grad.shape and p_grad.stride() == grad.stride():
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
