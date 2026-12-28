# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import dataclasses
import json
import logging
import os as os
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Any

import torch
from torch.distributed.elastic.multiprocessing.errors import record

from torchtitan.components.data.loader import BaseDataLoader, DataloaderExhaustedError
from torchtitan.components.data.types import TrainingMicrobatch
from torchtitan.components.optim.optimizer import get_moe_load_balancing_metrics
from torchtitan.components.tokenizer import BaseTokenizer, HuggingFaceTokenizer
from torchtitan.components.validate import BaseValidator, Validator
from torchtitan.config import apply_overrides, Configurable
from torchtitan.config.validation import validate_model_training_config
from torchtitan.distributed import (
    DistributedTopology,
    ParallelismContext,
    utils as dist_utils,
)
from torchtitan.distributed.cuda_graph import cuda_graphs_supported
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.aux_loss import AuxLoss, collect_aux_loss_metrics
from torchtitan.observability import structured_logger as sl
from torchtitan.observability.metrics import ensure_pp_loss_visible, MetricsProcessor
from torchtitan.protocols.model import BaseModel
from torchtitan.training_engine import TrainingEngine


logger = logging.getLogger(__name__)


@dataclass
class StepMetrics:
    """Device-side metrics of one logged step, reduced but not yet on the host.

    ``Trainer._reduce_step_metrics`` only enqueues device work, so a subclass can
    defer ``Trainer._log_step_metrics`` (which waits for the device) until the
    next step is already queued, letting host logging overlap device compute.
    """

    step: int
    global_valid_tokens: torch.Tensor
    global_avg_loss: torch.Tensor
    global_max_loss: torch.Tensor
    global_ntokens_seen: torch.Tensor | int
    grad_norm: torch.Tensor
    lr_metrics: dict[str, Any]
    # Throughput bookkeeping of the steps up to ``step``, taken from the
    # metrics processor when the reductions are queued so that steps fetched
    # before a deferred log is written are not counted as this step's.
    ntokens_since_last_log: int = 0
    data_loading_times: list[float] = field(default_factory=list)


def prepare_model_config(
    config: "Trainer.Config", *, dp_degree: int | None = None
) -> None:
    """Fork divergence from upstream pytorch/torchtitan: run the model config's
    runtime hooks after ``set_sharding_``.

    Upstream #4908 removed ``Model.Config.update_from_config``; sharding is now
    set by ``set_sharding_`` and everything else is decided in the recipe. The
    fork models keep two runtime dependencies on the trainer config:

    * ``MoELoadBalanceAuxLoss`` (see ``models/common/moe.py``) weights each
      forward by ``B / global_batch_size`` in samples, which depends on the DP
      degree. The engine builds the mesh later, so resolve the degrees from
      the config here (no mesh needed).
    * TPU-lane model configs (Gemma4, the TPU HF backend, Mamba) still expose
      ``update_from_config(config=..., **batch_sizes)`` for config-time setup
      that needs the whole trainer config (HF model id, Splash kernel tuning,
      per-layer validation). It is called with the same batch sizes.

    ``dp_degree`` overrides the DP degree derived from ``WORLD_SIZE`` (the
    minimal trainers know their batch mesh).
    """
    from torchtitan.models.common.config_utils import (
        moe_load_balance_aux_loss_configs,
        update_moe_aux_loss_configs,
    )

    model_config = config.model
    if dp_degree is None:
        # Resolve the logical world size as ``init_distributed`` does: the fake
        # backends take it from ``NGPU``.
        if config.comm.backend in {"fake", "real_pp_fake_spmd"}:
            ngpu_str = os.environ.get("NGPU")
            if ngpu_str is None:
                raise ValueError(
                    "NGPU environment variable must be set when using "
                    f"comm.backend={config.comm.backend}"
                )
            world_size = int(ngpu_str)
        else:
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
        dims = ParallelismContext.from_config(
            config.parallelism, DistributedTopology(world_size=world_size)
        )
        dp_degree = dims.dp_replicate * dims.dp_shard
    max_context_length = config.training.max_context_length
    local_global_batch_size = (
        config.training.num_tokens_per_microbatch_per_dp_rank // max_context_length
    ) * dp_degree
    global_batch_size = config.training.num_tokens_per_train_step
    if global_batch_size < 0:
        # One gradient accumulation step.
        global_batch_size = local_global_batch_size
    else:
        global_batch_size //= max_context_length

    update_from_config = getattr(model_config, "update_from_config", None)
    if update_from_config is not None:
        update_from_config(
            config=config,
            local_global_batch_size=local_global_batch_size,
            global_batch_size=global_batch_size,
        )
    layers = getattr(model_config, "layers", None)
    if not layers or not moe_load_balance_aux_loss_configs(layers):
        return
    update_moe_aux_loss_configs(
        layers,
        pp_enabled=config.parallelism.pipeline_parallel_degree > 1,
        local_global_batch_size=local_global_batch_size,
        global_batch_size=global_batch_size,
        seq_len=max_context_length,
    )


class Trainer(Configurable):
    """Dataset-driven training application that owns a :class:`TrainingEngine`.

    The trainer owns input, validation, and reporting policy. Its training engine
    owns model execution, optimization, checkpointing, profiling, and replay.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(TrainingEngine.Config):
        """
        Default container for training configuration.
        """

        model: BaseModel.Config

        hf_assets_path: str = "./tests/assets/tokenizer"
        """
        Path to HF assets folder. This folder contains local copies of Hugging Face assets,
        including model weights in .safetensors format, the model.safetensor.index.json file
        (fqn to file mapping), the config.json file, generation_config.json, and tokenizer files.
        """

        metrics: MetricsProcessor.Config = field(
            default_factory=MetricsProcessor.Config
        )
        tokenizer: BaseTokenizer.Config = field(
            default_factory=HuggingFaceTokenizer.Config
        )
        dataloader: BaseDataLoader.Config = field(default_factory=BaseDataLoader.Config)
        compile: LocalCompileConfig = field(default_factory=LocalCompileConfig)
        validator: Validator.Config | None = None
        dump_folder: str = "./outputs"

        create_seed_checkpoint: bool = False
        """Initialize and save an unsharded model-only checkpoint, then exit."""

        def __post_init__(self):
            TrainingEngine.Config.__post_init__(self)
            if self.debug.batch_invariant:
                raise ValueError(
                    "Batch-invariant mode is not needed in supervised learning."
                )

            if (
                not self.training.disable_cuda_graphs
                and cuda_graphs_supported()
                and self.parallelism.pipeline_parallel_degree > 1
                and self.validator is not None
            ):
                raise ValueError(
                    "CUDA graphs with pipeline parallelism do not support "
                    "validation because validation reinitializes the shared "
                    "pipeline schedule. Disable validation or CUDA graphs."
                )

            if self.model is not None:
                validate_model_training_config(
                    self.model,
                    parallelism=self.parallelism,
                    training=self.training,
                    debug=self.debug,
                    activation_checkpoint=self.activation_checkpoint,
                    local_compile_config=self.compile,
                    max_num_documents=self.dataloader.max_num_documents,
                )

        def to_dict(self) -> dict[str, Any]:
            d = {}
            for f in dataclasses.fields(self):
                val = getattr(self, f.name)
                if hasattr(val, "to_dict"):
                    d[f.name] = val.to_dict()
                elif dataclasses.is_dataclass(val):
                    d[f.name] = asdict(val)
                else:
                    d[f.name] = val
            return d

        def maybe_log(self) -> None:
            if self.debug.print_config:
                logger.info(
                    f"Running with configs: {json.dumps(self.to_dict(), indent=2, ensure_ascii=False)}"
                )

            if self.debug.save_config_file is not None:
                config_file = os.path.join(
                    self.dump_folder, self.debug.save_config_file
                )
                if torch.distributed.is_initialized():
                    if torch.distributed.get_rank() == 0:
                        os.makedirs(os.path.dirname(config_file), exist_ok=True)
                        with open(config_file, "w") as f:
                            json.dump(self.to_dict(), f, indent=2)
                    logger.info(f"Saved job configs to {config_file}")
                else:
                    logger.warning(
                        "Job configs logging is disabled due to torch.distributed not initialized."
                    )

    config: Config
    engine: TrainingEngine
    engine_cls: type[TrainingEngine] = TrainingEngine

    tokenizer: BaseTokenizer
    dataloader: BaseDataLoader
    validator: BaseValidator
    metrics_processor: MetricsProcessor
    # Logged step whose host-side logging was deferred by
    # ``_should_defer_step_metrics``; logged after the next step is queued.
    _deferred_step_metrics: StepMetrics | None = None
    gradient_accumulation_steps: int
    num_pp_microbatches: int

    # Enable debug tracing on failure: https://pytorch.org/docs/stable/elastic/errors.html
    @record
    def __init__(self, config: Config):
        self.config = config
        model_config = copy.deepcopy(config.model)
        model_config.set_sharding_(config.parallelism)
        config.model = model_config
        prepare_model_config(config)
        if config.override.imports:
            apply_overrides(config.override, config)
        model_config = config.model
        validate_model_training_config(
            model_config,
            parallelism=config.parallelism,
            training=config.training,
            debug=config.debug,
            activation_checkpoint=config.activation_checkpoint,
            local_compile_config=config.compile,
            max_num_documents=config.dataloader.max_num_documents,
        )

        self.engine = self.engine_cls(
            config,
            model_config=model_config,
            max_num_documents=config.dataloader.max_num_documents,
            output_dir=config.dump_folder,
        )
        engine = self.engine
        parallelism_context = engine.parallelism_context

        # Logging needs to happen after distributed initialized
        config.maybe_log()

        if parallelism_context.dp_enabled:
            dp_mesh = parallelism_context.get_mesh("dp")
            dp_degree, dp_rank = dp_mesh.size(), dp_mesh.get_local_rank()
        else:
            dp_degree, dp_rank = 1, 0

        # metrics logging
        self.metrics_processor = config.metrics.build(
            parallelism_context=parallelism_context,
            device_memory_monitor=engine.device_memory_monitor,
            dump_folder=config.dump_folder,
            pp_schedule=config.parallelism.pipeline_parallel_schedule,
            config_dict=config.to_dict(),
            has_quantization=engine.has_quantization,
        )
        color = self.metrics_processor.color

        self.num_pp_microbatches = (
            config.parallelism.num_pp_microbatches
            if parallelism_context.pp_enabled
            else 1
        )
        num_tokens_per_dp_rank = (
            config.training.num_tokens_per_microbatch_per_dp_rank
            * self.num_pp_microbatches
        )
        num_tokens_per_train_step = config.training.num_tokens_per_train_step
        if num_tokens_per_train_step < 0:
            num_tokens_per_train_step = num_tokens_per_dp_rank * dp_degree
        if num_tokens_per_train_step % (num_tokens_per_dp_rank * dp_degree) != 0:
            raise ValueError(
                "training.num_tokens_per_train_step "
                f"({num_tokens_per_train_step}) must be divisible by the number "
                "of tokens processed globally in one gradient accumulation "
                f"iteration ({num_tokens_per_dp_rank * dp_degree})."
            )
        self.gradient_accumulation_steps = num_tokens_per_train_step // (
            num_tokens_per_dp_rank * dp_degree
        )

        self.tokenizer = config.tokenizer.build(tokenizer_path=config.hf_assets_path)
        num_tokens_per_microbatch = (
            config.training.num_tokens_per_microbatch_per_dp_rank
        )
        self.dataloader = config.dataloader.build(
            dp_world_size=dp_degree,
            dp_rank=dp_rank,
            tokenizer=self.tokenizer,
            max_context_length=config.training.max_context_length,
            num_tokens_per_microbatch=num_tokens_per_microbatch,
        )

        engine.initialize(
            compile_config=config.compile,
            dataloader=self.dataloader,
            hf_assets_path=config.hf_assets_path,
            create_seed_checkpoint=config.create_seed_checkpoint,
        )

        if parallelism_context.pp_enabled:
            ensure_pp_loss_visible(
                parallelism_context=parallelism_context,
                pp_schedule=config.parallelism.pipeline_parallel_schedule,
                color=color,
            )
        self.metrics_processor.num_flops_per_token = engine.num_flops_per_token
        self.metrics_processor.optimizers = engine.optim.optimizers
        self.metrics_processor.model_parts = engine.model_parts

        logger.info(
            "Peak FLOPS used for computing MFU: "
            f"{self.metrics_processor.gpu_peak_flops:.3e}"
        )
        logger.info(
            f"{engine.device.type.upper()} memory usage for model: "
            f"{engine.model_device_mem_stats.max_reserved_gib:.2f}GiB"
            f"({engine.model_device_mem_stats.max_reserved_pct:.2f}%)"
        )

        # Build validator if validation is configured
        if config.validator is not None:
            pp_schedule, pp_has_first_stage, pp_has_last_stage = (
                (
                    engine.pp_schedule,
                    engine.pp_has_first_stage,
                    engine.pp_has_last_stage,
                )
                if parallelism_context.pp_enabled
                else (None, None, None)
            )

            self.validator = config.validator.build(
                parallelism=config.parallelism,
                dp_world_size=dp_degree,
                dp_rank=dp_rank,
                tokenizer=self.tokenizer,
                parallelism_context=parallelism_context,
                loss_fn=engine.loss_fn,
                metrics_processor=self.metrics_processor,
                seq_len=config.training.max_context_length,
                num_tokens_per_microbatch=num_tokens_per_microbatch,
                pp_schedule=pp_schedule,
                pp_has_first_stage=pp_has_first_stage,
                pp_has_last_stage=pp_has_last_stage,
            )

        logger.info(
            "Trainer is initialized with "
            f"{num_tokens_per_dp_rank} tokens per DP rank, "
            f"{num_tokens_per_train_step} tokens per train step, "
            f"gradient accumulation steps {self.gradient_accumulation_steps}, "
            f"maximum context length {config.training.max_context_length}, "
            f"total steps {config.training.steps} "
            f"(warmup {config.optim.lr_scheduler.warmup_steps})"
        )

    def microbatch_generator(
        self, data_iterable: Iterable[TrainingMicrobatch]
    ) -> Iterator[TrainingMicrobatch]:
        """Return microbatches while recording data-loading metrics.

        Note: Tensors are yielded on CPU. The caller is responsible for moving
        them to GPU when needed. This allows for more efficient memory usage
        when doing gradient accumulation.
        """
        data_iterator = iter(data_iterable)

        while True:
            data_load_start = time.perf_counter()
            try:
                microbatch = next(data_iterator)
            except StopIteration as ex:
                # If data runs out during gradient accumulation, that
                # entire step will not be executed.
                raise DataloaderExhaustedError() from ex
            ntokens_microbatch = (
                self.config.training.num_tokens_per_microbatch_per_dp_rank
            )
            self.metrics_processor.ntokens_since_last_log += ntokens_microbatch
            self.metrics_processor.data_loading_times.append(
                time.perf_counter() - data_load_start
            )

            # Tensors stay on CPU; moved to GPU per-microbatch during training
            yield microbatch

    def train_step(self, data_iterator: Iterator[TrainingMicrobatch]):
        engine = self.engine
        current_step = engine.num_completed_steps + 1
        should_log = self.metrics_processor.should_log(current_step)

        # Keep these variables local to shorten the code as these are
        # the major variables that are used in the training loop.
        parallelism_context = engine.parallelism_context
        # All groups form one optimizer step. Each microbatch group forms one
        # complete PP step, or one local forward/backward when PP is disabled.
        microbatch_groups: list[list[TrainingMicrobatch]] = []
        local_valid_tokens = 0
        for _ in range(self.gradient_accumulation_steps):
            microbatch_group = []
            for _ in range(self.num_pp_microbatches):
                with sl.log_trace_span("fetching_batch"):
                    microbatch = next(data_iterator)
                local_valid_tokens += microbatch.num_valid_tokens
                microbatch_group.append(microbatch)
            microbatch_groups.append(microbatch_group)
        sl.log_trace_scalar({"local_valid_tokens": local_valid_tokens})

        # Keep the global token count on device so loss normalization does not
        # introduce a CPU synchronization in the training path.
        local_valid_tokens_tensor = torch.tensor(
            local_valid_tokens,
            dtype=torch.int64,
            device=engine.device,
        )
        if parallelism_context.dp_enabled:
            dp_mesh = parallelism_context.get_mesh("dp")
            global_valid_tokens = dist_utils.dist_sum_tensor(
                local_valid_tokens_tensor, dp_mesh
            )
        else:
            global_valid_tokens = local_valid_tokens_tensor

        forward_backward_result = engine.forward_backward(
            microbatch_groups=microbatch_groups,
            global_valid_tokens=global_valid_tokens,
        )

        # Capture the learning rates used by this optimizer update before the
        # scheduler advances in engine.optim_step().
        lr_metrics = engine.optim.lr_schedulers.get_metrics() if should_log else {}
        grad_norm = engine.optim_step()

        # This step is now queued on the device, so logging a deferred earlier
        # step only waits for that step and overlaps this one's execution.
        self._flush_deferred_step_metrics()

        # log metrics
        if not should_log:
            return

        step_metrics = self._reduce_step_metrics(
            accumulated_loss=forward_backward_result.loss,
            global_valid_tokens=global_valid_tokens,
            local_valid_tokens=local_valid_tokens,
            grad_norm=grad_norm,
            lr_metrics=lr_metrics,
        )
        if self._should_defer_step_metrics(step_metrics.step):
            self._deferred_step_metrics = step_metrics
        else:
            self._log_step_metrics(step_metrics)

    def _reduce_step_metrics(
        self,
        *,
        accumulated_loss: torch.Tensor,
        global_valid_tokens: torch.Tensor,
        local_valid_tokens: int,
        grad_norm: torch.Tensor,
        lr_metrics: dict[str, Any],
    ) -> StepMetrics:
        """Enqueue the loss reductions of the step just run without a host sync."""
        engine = self.engine
        metrics_processor = self.metrics_processor
        ntokens_since_last_log = metrics_processor.ntokens_since_last_log
        data_loading_times = list(metrics_processor.data_loading_times)
        metrics_processor.ntokens_since_last_log = 0
        metrics_processor.data_loading_times.clear()
        parallelism_context = engine.parallelism_context
        global_ntokens_seen: torch.Tensor | int = engine.ntokens_seen
        global_avg_loss = global_max_loss = accumulated_loss
        if parallelism_context.dp_cp_enabled:
            loss_mesh = parallelism_context.get_optional_mesh("loss")

            # For global_avg_loss, we want the average loss across all ranks:
            # accumulated_loss = local_loss_sum / global_valid_tokens
            # global_avg_loss = sum(local_loss_sum) / global_valid_tokens
            #                 = sum(accumulated_loss)
            #
            # For global_max_loss, we want the max of local average losses across ranks:
            # local_avg_loss = local_loss_sum / local_valid_tokens
            #                = (accumulated_loss * global_valid_tokens) / local_valid_tokens
            # global_max_loss = max(local_avg_loss)
            local_avg_loss = accumulated_loss * global_valid_tokens / local_valid_tokens
            global_avg_loss = dist_utils.dist_sum_tensor(accumulated_loss, loss_mesh)
            global_max_loss = dist_utils.dist_max_tensor(local_avg_loss, loss_mesh)
            global_ntokens_seen = dist_utils.dist_sum_tensor(
                torch.tensor(
                    engine.ntokens_seen,
                    dtype=torch.int64,
                    device=engine.device,
                ),
                loss_mesh,
            )
        return StepMetrics(
            step=engine.num_completed_steps,
            global_valid_tokens=global_valid_tokens,
            global_avg_loss=global_avg_loss,
            global_max_loss=global_max_loss,
            global_ntokens_seen=global_ntokens_seen,
            grad_norm=grad_norm,
            lr_metrics=lr_metrics,
            ntokens_since_last_log=ntokens_since_last_log,
            data_loading_times=data_loading_times,
        )

    def _should_defer_step_metrics(self, step: int) -> bool:
        """Whether to log ``step``'s metrics after the next step is queued.

        Never by default. Subclasses that opt in should not defer the final
        step or steps whose logging must drain the device. Metrics that read
        per-step module state at log time (auxiliary-loss accumulators and MoE
        routing metrics) would see the next step's state, so they always log
        immediately.
        """
        del step
        return False

    def _can_defer_step_metrics(self) -> bool:
        """Whether this run logs only metrics that ``StepMetrics`` captures."""
        has_aux_loss_metrics = bool(AuxLoss._group_counts)  # pylint: disable=protected-access
        return not (has_aux_loss_metrics or self.config.metrics.enable_moe_routing)

    def _flush_deferred_step_metrics(self) -> None:
        """Log the deferred step's metrics, if any."""
        step_metrics = self._deferred_step_metrics
        if step_metrics is not None:
            self._deferred_step_metrics = None
            self._log_step_metrics(step_metrics)

    def _log_step_metrics(self, step_metrics: StepMetrics) -> None:
        """Copy a step's reduced metrics to the host and log them."""
        engine = self.engine
        with sl.log_trace_span("collect_dist_metrics"):
            sl.log_trace_scalar(
                {"global_valid_tokens": int(step_metrics.global_valid_tokens)}
            )
            global_avg_loss = float(step_metrics.global_avg_loss.item())
            global_max_loss = float(step_metrics.global_max_loss.item())
            global_ntokens_seen = step_metrics.global_ntokens_seen
            if isinstance(global_ntokens_seen, torch.Tensor):
                global_ntokens_seen = int(global_ntokens_seen.item())

        extra_metrics = {
            "n_tokens_seen": global_ntokens_seen,
            **step_metrics.lr_metrics,
            **collect_aux_loss_metrics(engine.parallelism_context),
        }
        extra_metrics.update(get_moe_load_balancing_metrics(engine.model_parts))
        # Log with this step's throughput bookkeeping, then hand back what later
        # steps fetched meanwhile (``log`` resets the counters).
        metrics_processor = self.metrics_processor
        later_ntokens = metrics_processor.ntokens_since_last_log
        later_data_loading_times = list(metrics_processor.data_loading_times)
        metrics_processor.ntokens_since_last_log = step_metrics.ntokens_since_last_log
        metrics_processor.data_loading_times[:] = step_metrics.data_loading_times
        metrics_processor.log(
            step_metrics.step,
            global_avg_loss,
            global_max_loss,
            float(step_metrics.grad_norm.item()),
            extra_metrics=extra_metrics,
        )
        metrics_processor.ntokens_since_last_log = later_ntokens
        metrics_processor.data_loading_times[:] = later_data_loading_times

    @record
    def train(self):
        config = self.config
        engine = self.engine

        sl.log_trace_instant("training_start")

        engine.load_checkpoint()

        # Capture loaded step for relative_step calculation.
        # After checkpoint load, this is the restored number of completed updates.
        loaded_step = engine.num_completed_steps

        logger.info(f"Training starts at step {engine.num_completed_steps + 1}")

        engine.start_profiler()
        try:
            data_iterator = self.microbatch_generator(self.dataloader)
            while self.should_continue_training():
                current_step = engine.num_completed_steps + 1
                sl.set_step(current_step, relative_step=current_step - loaded_step)

                with sl.log_trace_span("step"):
                    try:
                        self.train_step(data_iterator)
                    except DataloaderExhaustedError:
                        logger.warning("Ran out of data; last step was canceled.")
                        break

                    engine.save_checkpoint(
                        last_step=(engine.num_completed_steps == config.training.steps)
                    )

                    # Run validation if validator is available
                    if (
                        self.config.validator is not None
                        and self.validator.should_validate(engine.num_completed_steps)
                    ):
                        self.validator.validate(
                            engine.model_parts, engine.num_completed_steps
                        )

                    engine.step_profiler()

                    # Reduce timeout after the first train step of THIS process
                    # (assuming lazy init and compilation are finished). Use the
                    # relative step so this fires on resumed runs too.
                    if (
                        engine.num_completed_steps - loaded_step == 1
                        and engine.device.type != "tpu"
                        and engine.device.type != "cpu"
                    ):
                        # TODO(vlasenkoalexey): TPU doesn't support set_pg_timeouts yet.
                        dist_utils.set_pg_timeouts(
                            timeout=timedelta(
                                seconds=config.comm.train_timeout_seconds
                            ),
                            parallelism_context=engine.parallelism_context,
                        )
            # Log a step deferred before the dataloader ran out.
            self._flush_deferred_step_metrics()
        finally:
            # The entry point also calls close() for checkpoint and graph
            # cleanup; close the profiler here so direct train() callers get
            # balanced lifecycle handling.
            engine.close_profiler()

        if torch.distributed.get_rank() == 0:
            logger.info("Sleeping 2 seconds for other ranks to complete")
            time.sleep(2)

        logger.info("Training completed")

    def should_continue_training(self) -> bool:
        return self.engine.num_completed_steps < self.config.training.steps

    def close(self) -> None:
        if hasattr(self, "dataloader") and self.dataloader:
            self.dataloader.close()
        if hasattr(self, "engine"):
            self.engine.close()
        if hasattr(self, "metrics_processor") and self.metrics_processor:
            self.metrics_processor.close()
