# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Trainer compatible with TorchTpu."""

import contextlib
import dataclasses
import json
import logging
from typing import Any, cast

import os
import torch
import torch.distributed as dist
from torchtitan.config.configurable import Configurable
from torchtitan.experiments.tpu import gmain
from torchtitan.experiments.tpu import goodput
from torchtitan.experiments.tpu.components.grad_norm import CompiledGradNorm
import torchtitan.experiments.tpu.profiling.profiler_workaround as profiler_workaround
import torchtitan.experiments.tpu.deepseek_v3   # trigger model registration
import torchtitan.experiments.tpu.flux  # trigger model registration
import torchtitan.experiments.tpu.examples.gemma4  # trigger model registration
from torchtitan.experiments.tpu.graph_trainer.scan_guards import check_scan_was_applied
from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
    TpuGraphTrainer,
)
import torchtitan.experiments.tpu.llama3  # trigger model registration
import torchtitan.experiments.tpu.muse_glimmer  # trigger model registration
import torchtitan.experiments.tpu.qwen3   # trigger model registration
import torchtitan.experiments.tpu.qwen3_5  # trigger model registration
import torchtitan.experiments.tpu.qwen3_8  # trigger model registration
import torchtitan.experiments.tpu.tpu_job_config as tpu_job_config_module
from torchtitan.experiments.tpu.utils import with_split_optimizers_by_mesh
from torchtitan.observability.logging import init_logger
import torchtitan.train

logger = logging.getLogger(__name__)


class TPUTrainer(torchtitan.train.Trainer):
  """Trainer subclass with TPU-specific optimizations.

  Adds the following optional behaviors controlled by ``compile`` policy:

  compile.materialize_forward_before_backward:
    Inserts a `synchronize(loss, wait=False)` call between the forward+loss
    computation and the backward pass. This splits the monolithic XLA
    computation graph into two smaller graphs (forward and backward),
    significantly reducing first-step XLA compilation time.
    The torch_tpu synchronize() materializes the forward graph without
    breaking autograd, so loss.backward() still propagates gradients
    correctly through the full model.

  compile.compile_grad_norm:
    Compiles the DTensor-aware global gradient norm as a standalone static XLA
    graph. In-place clipping remains on PyTorch's eager path.
  """

  def __init__(self, job_config: Configurable.Config):
    if isinstance(job_config, tpu_job_config_module.TPUTrainerConfig):
      # Trainer.__init__ builds `loss_fn` from `job_config.loss` (and, under
      # pipeline parallelism, binds it into the PP schedule), so fill
      # `global_vocab_size` from the final model config first.
      from torchtitan.experiments.tpu.components.loss import set_global_vocab_size  # pylint: disable=g-import-not-at-top

      if job_config.model_spec is not None:
        set_global_vocab_size(job_config.loss, job_config.model_spec.model)
    # Under EP, split optimizer param groups by device mesh; the base trainer
    # runs this hook before it builds the LR schedulers.
    model_spec = getattr(job_config, "model_spec", None)
    if model_spec is not None:
      # TODO(#195): remove TpuPackedFeedForward and this converter call.
      # Upstream pytorch/torchtitan#4808 stores w13 stacked as [2, F, D] with
      # contiguous gate/up halves, which lands with PR #195; re-check dense
      # step time there before deleting.
      from torchtitan.experiments.tpu.components.ffn import TpuPackedFeedForwardConverter  # pylint: disable=g-import-not-at-top

      parallelism = getattr(job_config, "parallelism", None)
      tp_degree = (
          max(1, parallelism.tensor_parallel_degree)
          if parallelism is not None
          else 1
      )
      model = (
          TpuPackedFeedForwardConverter.Config(tp_degree=tp_degree)
          .build()
          .convert(model_spec.model)
      )
      job_config.model_spec = dataclasses.replace(
          model_spec,
          model=model,
          post_optimizer_build_fn=with_split_optimizers_by_mesh(
              model_spec.post_optimizer_build_fn
          ),
      )
    super().__init__(job_config)

    self._compiled_grad_norm: CompiledGradNorm | None = None
    if isinstance(job_config, tpu_job_config_module.TPUTrainerConfig):
      from torchtitan.experiments.tpu.components.loss import build_cross_entropy_loss
      self.loss_fn = build_cross_entropy_loss(job_config)

      if not job_config.tpu_config.enable_amp:
        logger.info("AMP is disabled, using uniform precision training.")
      self._compiled_grad_norm = (
          CompiledGradNorm() if job_config.compile.compile_grad_norm else None
      )
      if job_config.compile.optimizer_compile == "separate_graph":
        from torchtitan.experiments.tpu.compiled_optimizers.separate_graph import apply_compiled_optimizer  # pylint: disable=g-import-not-at-top
        apply_compiled_optimizer(self)

    self._wrap_goodput_badput()

  # Goodput hooks: the same recording as TpuGraphTrainer's, on the base
  # Trainer's hooks. All of them are no-ops unless goodput recording is on.

  def init_distributed(self):
    """Records process group and device setup as goodput TPU init.

    Also starts goodput training preparation, which covers model build,
    parallelization and compilation setup. It ends when checkpoint load starts
    (load is recorded as checkpoint restore), or at the first train step.
    """
    with goodput.maybe_record(goodput.GoodputEvent.TPU_INIT):
      parallel_dims = super().init_distributed()
    goodput.start_training_preparation()
    return parallel_dims

  def batch_generator(self, data_iterable):
    """Records each blocking batch fetch as goodput data loading."""
    return goodput.record_data_loading(super().batch_generator(data_iterable))

  def train_step(self, data_iterator):
    """Records the goodput step start, then runs the regular train step."""
    goodput.record_step_start(self.step)
    super().train_step(data_iterator)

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

  def _clip_grad_norm(self) -> torch.Tensor:
    if self._compiled_grad_norm is None:
      return super()._clip_grad_norm()
    parameters = [p for m in self.model_parts for p in m.parameters()]
    return self._compiled_grad_norm.clip_grad_norm_(
        parameters,
        self.config.training.max_norm,
    )

  def forward_backward_step(
      self,
      *,
      input_dict: dict[str, Any] | list[dict[str, Any]],
      global_valid_tokens: torch.Tensor,
  ) -> torch.Tensor:
    from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len  # pylint: disable=g-import-not-at-top
    from torchtitan.protocols.model import BaseModel  # pylint: disable=g-import-not-at-top

    config = self.config
    with set_unflatten_seq_len(config.training.max_context_length):
      materialize_forward_before_backward = (
          isinstance(config, tpu_job_config_module.TPUTrainerConfig)
          and config.compile.materialize_forward_before_backward
          and not self.parallel_dims.pp_enabled
      )
      if not materialize_forward_before_backward:
        return super().forward_backward_step(
            input_dict=input_dict,
            global_valid_tokens=global_valid_tokens,
        )

      # Materialize forward/backward separately for the regular TPUTrainer:
      # The forward pass and loss computation are materialized as one XLA graph,
      # and the backward pass is compiled separately. This reduces peak
      # compilation time vs. one monolithic forward+backward graph.
      from torch_tpu._internal.sync import synchronize  # pylint: disable=g-import-not-at-top

      assert len(self.model_parts) == 1
      assert isinstance(input_dict, dict)
      inputs, labels, extra_kwargs = cast(
          BaseModel, self.model_parts[0]
      ).preprocess_inputs(
          input_dict,
          parallel_dims=self.parallel_dims,
          parallelism=self.config.parallelism,
          max_num_documents=self.dataloader.max_num_documents,
          max_context_length=self.config.training.max_context_length,
      )
      self.ntokens_seen += (
          labels[0].numel() if isinstance(labels, tuple) else labels.numel()
      )

      with self.train_context():
        pred = self.model_parts[0](inputs, **extra_kwargs)
        loss_kwargs = {}
        if "positions" in extra_kwargs:
          loss_kwargs["positions"] = extra_kwargs["positions"]
        loss, _ = self.loss_fn(pred, labels, global_valid_tokens, **loss_kwargs)
        del pred

        # Materialize the forward graph without waiting for execution to
        # complete. This splits the deferred-op graph so the backward pass
        # compiles as a separate (smaller) XLA program. Autograd state is
        # unaffected — loss.backward() can still propagate gradients.
        synchronize(loss, wait=False)

        loss.backward()

      return loss


def _apply_flux_img_size(
    train_config: tpu_job_config_module.TPUTrainerConfig,
) -> None:
  """Applies `--flux.img_size` to the dataset processors and context length."""
  img_size = train_config.flux.img_size
  if img_size is None:
    return
  import dataclasses  # pylint: disable=g-import-not-at-top
  from torchtitan.models.flux import utils as flux_utils  # pylint: disable=g-import-not-at-top

  def _with_img_size(dataset):
    if hasattr(dataset, "processor"):
      return dataclasses.replace(
          dataset,
          processor=dataclasses.replace(dataset.processor, img_size=img_size),
      )
    if hasattr(dataset, "dataset"):  # e.g. FluxValidationDatasetConfig
      return dataclasses.replace(dataset, dataset=_with_img_size(dataset.dataset))
    return dataset

  dataloader = train_config.dataloader
  train_config.dataloader = dataclasses.replace(
      dataloader, dataset=_with_img_size(dataloader.dataset)
  )
  validator = getattr(train_config, "validator", None)
  if validator is not None and getattr(validator, "dataloader", None):
    validator.dataloader = dataclasses.replace(
        validator.dataloader,
        dataset=_with_img_size(validator.dataloader.dataset),
    )
  latent = img_size // flux_utils.IMAGE_LATENT_SIZE_RATIO
  train_config.training.max_context_length = (
      latent // flux_utils.PATCH_HEIGHT
  ) * (latent // flux_utils.PATCH_WIDTH) + (
      train_config.tokenizer.max_t5_encoding_len
  )
  logger.info(
      f"--flux.img_size={img_size}: max_context_length="
      f"{train_config.training.max_context_length}"
  )


def _fit_rope_to_context(model_config: Any, max_context_length: int) -> None:
  """Sizes every RoPE cache to `max_context_length` (pre-d771abb0 behaviour).

  Upstream d771abb0 dropped the resize from `Decoder.Config.update_from_config`
  and expects callers to pass `seq_len=` to `model_registry`; the TPU configs do
  not, so caches were built for the flavor's full context (e.g. 131072 for
  llama3), which ran llama3-70b on tpu7x-2x2x4 out of program HBM.
  """
  import dataclasses  # pylint: disable=g-import-not-at-top
  from torchtitan.models.common.rope import RoPE  # pylint: disable=g-import-not-at-top

  if model_config is None or max_context_length <= 0:
    return
  for _, rope, parent, attr in model_config.traverse(RoPE.Config):
    if parent is None or rope.max_context_length <= max_context_length:
      continue
    new_rope = dataclasses.replace(rope, max_context_length=max_context_length)
    if isinstance(parent, list):
      parent[attr] = new_rope
    else:
      setattr(parent, attr, new_rope)


def start_trainer(
    train_config: tpu_job_config_module.TPUTrainerConfig
    | TpuGraphTrainer.Config,
):
  """Starts the training process."""
  rank = int(os.getenv("RANK", "0"))
  if rank == 0:
    init_logger()

  from torchtitan.experiments.tpu.distributed import cloud_distributed_utils  # pylint: disable=g-import-not-at-top
  from torchtitan.experiments.tpu import workarounds  # pylint: disable=g-import-not-at-top

  workarounds.raise_dynamo_recompile_limits(train_config.model_spec.model)
  profiler_workaround.init(train_config)

  # Reject a replicate degree that would straddle DCN, before ParallelDims is
  # built from this config. No-op on a single slice.
  cloud_distributed_utils.maybe_validate_multislice_parallelism(
      train_config.parallelism
  )
  if cloud_distributed_utils.is_multi_slice():
    # The MegaScale PJRT client cannot serve pinned host memory.
    workarounds.disable_pinned_host_memory()

  trainer: torchtitan.trainer.Trainer | None = None
  model_spec = train_config.model_spec
  assert model_spec is not None
  model_name = model_spec.name
  if model_name != "flux":
    _fit_rope_to_context(
        model_spec.model, train_config.training.max_context_length
    )
  is_graph_trainer = isinstance(train_config, TpuGraphTrainer.Config)
  goodput_config = (
      getattr(train_config, "goodput", None) or goodput.GoodputConfig()
  )
  if model_name != "flux":
    # TPUTrainer and TpuGraphTrainer both have the goodput recording hooks.
    goodput.initialize(goodput_config)
    goodput.record_start(goodput.GoodputEvent.JOB)
  else:
    # TODO: b/577216307 - instrument FluxTrainer too; it has its own train loop
    # without the goodput recording hooks of TPUTrainer / TpuGraphTrainer.
    if (
        goodput_config.enable_goodput_recording
        or goodput_config.enable_goodput_monitoring
    ):
      logger.warning(
          "Goodput is not supported with FluxTrainer; goodput is disabled."
      )
    goodput_config = dataclasses.replace(
        goodput_config,
        enable_goodput_recording=False,
        enable_goodput_monitoring=False,
    )
  if model_name == "flux":
    # FluxTrainer owns a separate train_step and bypasses the TPU integration.
    if train_config.compile.compile_grad_norm:
      raise ValueError("compile.compile_grad_norm does not support FluxTrainer")
    from torchtitan.models.flux.trainer import FluxTrainer
    _apply_flux_img_size(train_config)
    trainer_cls = FluxTrainer
  elif is_graph_trainer:
    trainer_cls = TpuGraphTrainer
  else:
    if isinstance(train_config, tpu_job_config_module.TPUTrainerConfig):
      if train_config.compile.mode == "fullgraph":
        logger.warning(
            "Running fullgraph compile mode (`%s`) on regular TPUTrainer. "
            "Note: this wraps forward+backward together via `torch.compile(model, fullgraph=True, backend='tpu')`, "
            "but does NOT capture the optimizer step right inside the graph.",
            train_config.compile.mode,
        )
    trainer_cls = TPUTrainer

  # Synchronize all ranks before trainer initialization. On TPU (XLA), the
  # device-setup graph for rank 0 may compile faster than for other ranks,
  # letting rank 0 race past set_determinism's broadcast_object_list into
  # train_step. There rank 0 waits at an XLA all_reduce while the other ranks
  # are still compiling their broadcast graph — a distributed deadlock. This
  # barrier forces all ranks to flush their pending device-init XLA ops
  # simultaneously before any trainer code runs.
  if dist.is_initialized():
    dist.barrier()

  # TODO: b/498659628 - Remove once hanging is fixed.
  if train_config.debug.seed is None:
    train_config.debug.seed = 42
    logger.info(
        f"Setting default seed {train_config.debug.seed} to avoid hang on TPU"
    )

  # Apply TPU-specific workarounds before model parallelization
  # Moved from deprecated args.py files
  orig_parallelize = model_spec.parallelize_fn

  def patched_parallelize(model, *args, **kwargs):
    from torchtitan.experiments.tpu import workarounds

    workarounds.apply_patches(model, train_config)
    if isinstance(train_config, tpu_job_config_module.TPUTrainerConfig):
      if model_spec.name in (
          "deepseek_v3",
          "llama3",
          "muse_glimmer",
          "qwen3",
          "qwen3_5",
          "qwen3_8",
          "gemma4",
      ):
        kwargs["tpu_compile_mode"] = train_config.compile.mode
    return orig_parallelize(model, *args, **kwargs)

  if not is_graph_trainer:
    model_spec.parallelize_fn = patched_parallelize

  try:
    with contextlib.ExitStack() as stack:
      # Started before the trainer touches the TPU; stopped (with a final
      # flush) last, after the recorder flush registered just below.
      stack.enter_context(
          goodput.maybe_monitor_goodput(
              config=goodput_config,
              # Default to a subfolder of TorchTitan's metrics folder:
              # i.e. <dump_folder>/<save_tb_folder>/goodput.
              default_tensorboard_dir=os.path.join(
                  train_config.dump_folder, train_config.metrics.save_tb_folder
              ),
          )
      )
      stack.callback(goodput.shutdown)
      torchtitan.train._maybe_enable_min_cost_redistribute(  # pylint: disable=protected-access
          stack,
          train_config.parallelism,
      )
      # TODO: Make TPUTrainerConfig owned by TPUTrainer so all TPU trainer
      # variants can use the upstream-native ``config.build()`` construction
      # path.
      trainer = trainer_cls(train_config)
      # Asked of the built model rather than wrapped around `parallelize_fn`:
      # graph-trainer recipes already carry their graph-specific model spec and
      # parallelize_fn, so the regular trainer wrapper above is not installed.
      for part in trainer.model_parts:
        check_scan_was_applied(
            part,
            use_scan_layers=(
                train_config.compile.use_scan_layers
                if is_graph_trainer
                else False
            ),
        )
      train_config.maybe_log()

      if train_config.checkpoint.create_seed_checkpoint:
        assert int(os.environ["WORLD_SIZE"]) == 1, (
            "Must create seed checkpoint using a single device, to disable"
            " sharding."
        )
        assert (
            train_config.checkpoint.enable
        ), "Must enable checkpointing when creating a seed checkpoint."
        trainer.checkpointer.save(curr_step=0, last_step=True)
        logger.info("Created seed checkpoint")
      else:
        if rank == 0:
          logger.info(
              "Training with config: %s",
              json.dumps(train_config.to_dict(), indent=2),
          )
        # TT-UNFLATTEN-SHIM:
        from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len
        # Upstream d771abb0 renamed training.seq_len ->
        # training.max_context_length.
        with set_unflatten_seq_len(train_config.training.max_context_length):
          trainer.train()
        # Only a run that finished training ends the goodput job; a crash or
        # preemption leaves it open so a restart resumes the same job.
        goodput.record_end(goodput.GoodputEvent.JOB)
  except Exception:
    if trainer:
      trainer.close()
    raise
  else:
    trainer.close()
    if torch.distributed.is_initialized():
      torch.distributed.barrier()
      torch.distributed.destroy_process_group()
    logger.info("Process group destroyed")
  finally:
    goodput.shutdown()


if __name__ == "__main__":
  gmain.handle_main(start_trainer)
