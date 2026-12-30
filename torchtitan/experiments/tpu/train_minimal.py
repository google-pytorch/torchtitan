"""Minimal trainer for TorchTitan models."""

import argparse
import logging
from collections.abc import Sequence
import json
import os
import time
import traceback
import typing
from typing import Callable, List, Optional, Tuple

from absl import flags
from absl.flags import argparse_flags
import torch
import torch.distributed as dist
from torch import nn
import torchtitan.observability.logging
import torchtitan.components.tokenizer
import torchtitan.config
import torchtitan.distributed
from torchtitan.components.data.types import TrainingMicrobatch
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.distributed import utils as dist_utils
from torchtitan.experiments.tpu import gmain
from torchtitan.experiments.tpu.components import loss as tpu_loss
from torchtitan.experiments.tpu.distributed import distributed_utils
from torchtitan.experiments.tpu.distributed.cp_attention import reorder_sequence
import torchtitan.experiments.tpu.deepseek_v3   # trigger model registration
import torchtitan.experiments.tpu.flux  # trigger model registration
import torchtitan.experiments.tpu.examples.gemma4  # trigger model registration
import torchtitan.experiments.tpu.llama3  # trigger model registration
import torchtitan.experiments.tpu.profiling.profiler_workaround as profiler_workaround
import torchtitan.experiments.tpu.qwen3   # trigger model registration
import torchtitan.experiments.tpu.qwen3_5  # trigger model registration
import torchtitan.experiments.tpu.qwen3_8  # trigger model registration
import torchtitan.experiments.tpu.tpu_job_config
import torchtitan.experiments.tpu.workarounds as workarounds
from torchtitan.tools import utils
import torchtitan.observability.profiler as torchtitan_profiler
import torchtitan.trainer
# import torchtitan.tools.profiling  # Deprecated upstream


TORCH_DTYPE_MAP = torchtitan.config.TORCH_DTYPE_MAP
JobConfig = torchtitan.trainer.Trainer.Config
ParallelismContext = torchtitan.distributed.ParallelismContext
logger = logging.getLogger(__name__)

TrainStepCallback = Callable[[int, nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], None]


def _gather_along_first_dim(tensor: torch.Tensor, group) -> torch.Tensor:
  """Gathers a standard PyTorch tensor along its first (batch) dimension across ranks.

  This is used to reconstruct the full global batch of tokens/labels from the sharded
  local batches on each rank, allowing the step callback to record/verify the global state.
  """
  world_size = dist.get_world_size(group)
  if world_size <= 1:
    return tensor

  output_shape = list(tensor.shape)
  output_shape[0] *= world_size
  output_tensor = torch.empty(output_shape, dtype=tensor.dtype, device=tensor.device)

  dist.all_gather_into_tensor(output_tensor, tensor, group=group)
  return output_tensor


class TrainerMinimal:
  """Minimal trainer for TorchTitan models.

  This class sets up the model, tokenizer, dataloader, optimizer, and loss
  function for a basic training loop.
  """

  def __init__(
      self,
      device: torch.device,
      rank: int,
      world_size: int,
      job_config: JobConfig,
      step_callback: Optional[TrainStepCallback] = None,
  ):
    """Initializes the TrainerMinimal.

    Args:
      device: The device to run the training on.
      rank: The rank of the current process.
      world_size: The size of the world.
      job_config: The JobConfig object containing training and model
        configuration.
      step_callback: An optional function to be called after each optimizer
        step. It must accept three arguments: (step, model, loss).
    """
    self.device = device
    self.rank = rank
    self.world_size = world_size
    self.job_config = job_config

    if world_size > 1:
      dist_utils.init_distributed(
          job_config.comm,
          enable_cpu_backend=job_config.parallelism.storage_sharding.enable_cpu_offloading,
          base_folder=job_config.dump_folder,
      )
    else:
      # spmd_types builds the device mesh from the default process group, so a
      # single-process run still needs one (see init_single_rank_process_group).
      distributed_utils.init_single_rank_process_group()

    parallelism_config = self.job_config.parallelism
    self.parallelism_context = ParallelismContext(
        dp_shard=parallelism_config.data_parallel_shard_degree,
        dp_replicate=parallelism_config.data_parallel_replicate_degree,
        cp=parallelism_config.context_parallel_degree,
        tp=parallelism_config.tensor_parallel_degree,
        pp=parallelism_config.pipeline_parallel_degree,
        ep=parallelism_config.expert_parallel_degree,
        world_size=self.world_size,
        enable_sequence_parallel=parallelism_config.enable_sequence_parallel,
        enable_tpu_topo_mesh=parallelism_config.enable_tpu_topo_mesh,
        storage_sharding=parallelism_config.storage_sharding,
    )

    logger.info(f"parallelism_context: {self.parallelism_context}")

    # Workaround if we run without distrubuted training.
    batch_degree, batch_rank = 1, 0
    self.batch_mesh = None
    self.cp_mesh = None
    self.loss_mesh = None
    if world_size > 1:
      if self.parallelism_context.dp_enabled:
        # Upstream ec953b36 removed the "batch" mesh; "dp" folds
        # dp_replicate and dp_shard the same way.
        self.batch_mesh = self.parallelism_context.get_mesh("dp")
        batch_degree, batch_rank = (
            self.batch_mesh.size(), self.batch_mesh.get_local_rank())
      else:
        batch_degree, batch_rank = 1, 0
      if self.parallelism_context.cp_enabled:
        self.cp_mesh = self.parallelism_context.get_mesh("cp")
      if self.parallelism_context.dp_cp_enabled:
        # Labels are sharded over DP and CP, so token counts sum over both.
        self.loss_mesh = self.parallelism_context.get_mesh("loss")

      logger.info(f"world_mesh: {self.parallelism_context.world_mesh}")

      seed = job_config.debug.seed or 42
      torch.manual_seed(seed)
      logger.info(
          "Set manual seed to %d on all ranks (workaround for set_determinism"
          " hang)",
          seed,
      )
      # TODO b/498659628: Re-enable set_determinism once the hang is fixed.
      # # Set random seed, and maybe enable deterministic mode
      # # (mainly for debugging, expect perf loss).
      # dist_utils.set_determinism(
      #     self.parallelism_context,
      #     self.device,
      #     job_config.debug,
      #     distinct_seed_mesh_dims=["pp"],
      # )

    assert job_config.model is not None

    self.tokenizer = typing.cast(
        torchtitan.components.tokenizer.HuggingFaceTokenizer,
        job_config.tokenizer.build(tokenizer_path=job_config.hf_assets_path)
    )

    # Upstream d771abb0 renamed training.seq_len -> training.max_context_length
    # and replaced training.local_batch_size with the token-based
    # training.num_tokens_per_microbatch_per_dp_rank; the dataloader is now
    # components.data.GrainDataLoader, which takes max_context_length /
    # num_tokens_per_microbatch instead of seq_len / local_batch_size.
    self.dataloader = job_config.dataloader.build(
        dp_world_size=batch_degree,
        dp_rank=batch_rank,
        tokenizer=self.tokenizer,
        max_context_length=job_config.model.max_context_length,
        num_tokens_per_microbatch=(
            job_config.training.num_tokens_per_microbatch_per_dp_rank),
    )

    model_config = job_config.model
    # As Trainer.__init__: run the fork's runtime hooks
    # (MoELoadBalanceAuxLoss batch sizes, TPU-model update_from_config) with
    # the batch mesh's degree as the data-parallel degree.
    torchtitan.trainer.prepare_model_config(job_config, dp_degree=batch_degree)
    self.model_config = model_config

    # TODO(jerryx99): Consider stop widening model_config.vocab_size to the
    # tokenizer's here and fail fast instead/always give the debug configs a
    # vocab that matches the tokenizer they run with (see #158 review)
    if (
        hasattr(self.model_config, "vocab_size")
        and self.model_config.vocab_size is not None
        and self.tokenizer.vocab_size > self.model_config.vocab_size
    ):
      logger.warning(
          "Vocab size for tokenizer is %d while model config vocab size is %d."
          " Expanding model config vocab size to match tokenizer vocab size.",
          self.tokenizer.vocab_size,
          self.model_config.vocab_size,
      )
      self.model_config.vocab_size = self.tokenizer.vocab_size  # pyrefly: ignore[missing-attribute]

    logger.info(
        f"Building {type(self.model_config).__qualname__}"
        f" with {self.model_config}"
    )

    if (
        getattr(job_config.compile, "enable", False)
        or getattr(job_config.parallelism, "use_simple_fsdp", False)
        or getattr(getattr(job_config, "tpu", None), "use_simple_fsdp", False)
    ):
      from torchtitan.experiments.graph_trainer.common_utils import disable_inplace_wgrad_accum  # pylint: disable=g-import-not-at-top

      disable_inplace_wgrad_accum(model_config)
    with (
        torch.device("meta"),
        utils.set_default_dtype(TORCH_DTYPE_MAP[job_config.precision.dtype]),
    ):
      model = model_config.build()

    # calculate model size and flops per token
    # Upstream d771abb0 renamed training.seq_len -> training.max_context_length.
    if hasattr(model_config, "get_nparams_and_flops"):
      model_param_count, _ = model_config.get_nparams_and_flops(
          model, job_config.model.max_context_length
      )
    elif hasattr(model, "get_nparams_and_flops"):
      model_param_count, _ = model.get_nparams_and_flops(
          job_config.model.max_context_length
      )
    else:
      model_param_count = sum(p.numel() for p in model.parameters())

    logger.info(
        f"Model {type(model).__name__} "
        f"size: {model_param_count:,} total parameters"
    )

    # Fill ``global_vocab_size`` from the final model config (the vocab may
    # have been widened to the tokenizer's above).
    from torchtitan.experiments.tpu.components.loss import set_global_vocab_size  # pylint: disable=g-import-not-at-top

    set_global_vocab_size(job_config.loss, self.model_config)
    self.loss_fn = tpu_loss.build_loss(job_config.loss, job_config.compile)

    # Apply TPU-specific patches/workarounds
    workarounds.apply_patches(model, job_config)
    workarounds.raise_dynamo_recompile_limits(model_config)

    if self.world_size > 1:
      from torchtitan.experiments.tpu.parallelize import tpu_parallelize_fn  # pylint: disable=g-import-not-at-top

      # The TPU wrapper of the model's family, as the regular TPUTrainer
      # uses; other models parallelize themselves. All of them parallelize the
      # model in place.
      parallelize = tpu_parallelize_fn(model) or type(model).parallelize
      parallelize(
          model,
          parallelism_context=self.parallelism_context,
          precision=job_config.precision,
          parallelism=job_config.parallelism,
          local_compile=job_config.compile,
          activation_remat=job_config.activation_remat,
          dump_folder=job_config.dump_folder,
      )

    logger.info(
        f"Moving model {type(model).__name__} to device {self.device}"
    )
    self.model = model.to_empty(device=self.device)
    with torch.no_grad():
      self.model.init_weights()
    from torchtitan.components.loss import ChunkedLossWrapper
    if isinstance(self.loss_fn, ChunkedLossWrapper):
      lm_head = self.model.lm_head
      assert lm_head is not None, "Model must have lm_head for ChunkedLossWrapper"
      self.loss_fn.set_lm_head(lm_head)
      self.model._skip_lm_head = True

    assert (
        self.device.type != "tpu"
        or getattr(job_config.optim.optimizer, "implementation", None)
        != "fused"
    ), (
        "Fused optimizer is not supported on TPU. "
        "You can disable this by setting --optim.optimizer.implementation=foreach"
    )
    from torchtitan.components.optim import OptimizersContainer

    opt_cfg = job_config.optim.optimizer
    if not isinstance(opt_cfg, OptimizersContainer.Config):
      opt_cfg = OptimizersContainer.Config(optimizers=[opt_cfg])
    self.optimizers = opt_cfg.build(model_parts=[self.model])

    # get_spmd_context sets the process-wide SPMD mesh the spmd_types
    # collectives read, so components such as ChunkedLossWrapper support loss
    # parallelism without the training loop handling it explicitly.
    self.train_context = lambda: dist_utils.get_spmd_context(
        parallelism_context=self.parallelism_context,
    )
    self.step_callback = step_callback

  def train(self):
    """Runs a simple training loop on the specified device."""
    from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len  # pylint: disable=g-import-not-at-top
    from torchtitan.models.common.decoder import Decoder  # pylint: disable=g-import-not-at-top
    from torchtitan.models.base.model import BaseModel  # pylint: disable=g-import-not-at-top

    data_iterator = iter(self.dataloader)
    seq_len = self.job_config.model.max_context_length

    try:

      # Models that implement preprocess_inputs get their forward inputs built
      # exactly as Trainer builds them (positions, masks, SPMD annotations);
      # the protocol default raises, so bespoke-pipeline models keep the bare
      # tokens path below.
      uses_preprocess_inputs = (
          type(self.model).preprocess_inputs is not BaseModel.preprocess_inputs
      )

      def get_batch():
        """One microbatch as ``(tokens, labels, forward_kwargs, loss_kwargs)``."""
        batch = next(data_iterator)
        routing_token_counts = None
        if isinstance(batch, TrainingMicrobatch):
          # Upstream ec953b36: dataloaders yield TrainingMicrobatch objects.
          input_dict = batch.as_input_dict()
          labels_raw = batch.labels
          routing_token_counts = batch.routing_token_counts
        elif isinstance(batch, tuple):
          input_dict, labels_raw = batch
        else:
          input_dict = batch
          labels_raw = batch["labels"]
        if uses_preprocess_inputs:
          preprocess_kwargs = {}
          if routing_token_counts is None:
            padding_mask = input_dict.get("padding_mask")
            if padding_mask is not None:
              local_count = (~padding_mask).sum().to(torch.int64)
            else:
              local_count = torch.tensor(
                  input_dict["input"].numel(), dtype=torch.int64
              )
            num_mtp_layers = len(getattr(self.model, "mtp_layers", None) or ())
            routing_token_counts = (
                local_count.reshape(1).expand(1 + num_mtp_layers).clone()
            )
          global_routing_token_counts = routing_token_counts.to(
              self.device, non_blocking=True
          )
          if self.parallelism_context.dp_enabled:
            global_routing_token_counts = dist_utils.dist_sum_tensor(
                global_routing_token_counts,
                self.parallelism_context.get_mesh("dp"),
            )
          preprocess_kwargs["global_routing_token_counts"] = (
              global_routing_token_counts
          )
          batch = {
              k: v.to(self.device) if isinstance(v, torch.Tensor) else v
              for k, v in {**input_dict, "labels": labels_raw}.items()
              if k != "num_valid_tokens"
          }
          return self.model.preprocess_inputs(
              batch,
              parallelism_context=self.parallelism_context,
              parallelism=self.job_config.parallelism,
              max_num_documents=getattr(self.dataloader, "max_num_documents", None),
              **preprocess_kwargs,
          )
        tokens = input_dict["input"].to(self.device)
        labels = labels_raw.to(self.device)
        positions = input_dict.get("positions")
        if positions is not None:
          positions = positions.to(self.device)
        if not isinstance(self.model, Decoder) and tokens.ndim == 1:
          tokens = tokens.reshape(-1, seq_len)
          labels = labels.reshape(-1, seq_len)
        forward_kwargs = {}
        if isinstance(self.model, Decoder) and positions is not None:
          forward_kwargs["positions"] = positions
        return tokens, labels, forward_kwargs, {}

      def _get_dummy_batch():
        vocab_size = getattr(self.model_config, "vocab_size", 32000)
        # Upstream d771abb0 renamed training.seq_len ->
        # training.max_context_length and replaced training.local_batch_size
        # with the token-based training.num_tokens_per_microbatch_per_dp_rank.
        local_batch_size = (
            self.job_config.training.num_tokens_per_microbatch_per_dp_rank
            // seq_len)
        tokens = torch.randint(
            0,
            vocab_size,
            (
                local_batch_size,
                seq_len,
            ),
            device=self.device,
        )
        labels = torch.randint(
            0,
            vocab_size,
            (
                local_batch_size,
                seq_len,
            ),
            device=self.device,
        )
        return tokens, labels

      total_tokens = 0
      total_time = 0.0

      with (
          set_unflatten_seq_len(seq_len),
          torchtitan_profiler.Profiler(
              self.job_config.profiler,
              global_step=0,
              base_folder=self.job_config.dump_folder,
          ) as profiler,
      ):
        for step in range(self.job_config.training.steps):
          step_start_time = time.time()
          self.optimizers.zero_grad()
          # preprocess_inputs runs inside train_context so spmd_types
          # annotations see the mesh.
          with self.train_context():  # pytype: disable=not-callable
            tokens, labels, forward_kwargs, loss_kwargs = get_batch()
          # In distributed settings, we sum locally calculated valid tokens
          # across all data-parallel ranks to get the global token count,
          # which is used to scale the loss and gradients.
          # We need this global count because TorchTitan's FSDP
          # implementation disables automatic gradient division in favor of
          # global token-based scaling.
          # Valid tokens exclude those marked with IGNORE_INDEX (pytorch
          # default is -100), representing padding or ignored tokens.
          local_valid_tokens = (labels != IGNORE_INDEX).sum().to(self.device)
          if self.world_size > 1 and self.loss_mesh is not None:
            # On device, as Trainer keeps it: spmd_types losses type-check it.
            global_valid_tokens = dist_utils.dist_sum_tensor(
                local_valid_tokens, self.loss_mesh
            )
          else:
            global_valid_tokens = local_valid_tokens.float()

          # train_context would take care of converting labels to DTensors using
          # https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html#torch.distributed.tensor.parallel.loss_parallel
          with self.train_context():  # pytype: disable=not-callable
            pred = self.model(tokens, **forward_kwargs)
            loss, _ = self.loss_fn(
                pred, labels, global_valid_tokens, **loss_kwargs
            )
            # need to free pred before bwd to avoid peaking memory
            del pred
            loss.backward()
          self.optimizers.step()

          step_time = time.time() - step_start_time

          if self.step_callback is not None:
            gathered_tokens = tokens
            gathered_labels = labels
            gathered_positions = forward_kwargs.get("positions")
            # Undo the CP shard first, then the DP shard.
            for mesh in (self.cp_mesh, self.batch_mesh):
              if mesh is None:
                continue
              group = mesh.get_group()
              gathered_tokens = _gather_along_first_dim(gathered_tokens, group)
              gathered_labels = _gather_along_first_dim(gathered_labels, group)
              if gathered_positions is not None:
                gathered_positions = _gather_along_first_dim(
                    gathered_positions, group
                )
              if (
                  mesh is self.cp_mesh
                  and self.job_config.parallelism.context_parallel_load_balancer
                  == "headtail"
              ):

                cp_degree = group.size()

                def _undo_headtail(t: torch.Tensor) -> torch.Tensor:
                  orig_shape = list(t.shape)
                  rest = orig_shape[1:]
                  bsz = orig_shape[0] // seq_len
                  t_bs = (
                      t.reshape([cp_degree, bsz, seq_len // cp_degree] + rest)
                      .movedim(0, 1)
                      .reshape([bsz, seq_len] + rest)
                  )
                  t_contig = reorder_sequence(
                      t_bs, cp_size=cp_degree, seq_dim=1, to_contiguous=True
                  )
                  return t_contig.reshape(orig_shape)

                gathered_tokens = _undo_headtail(gathered_tokens)
                gathered_labels = _undo_headtail(gathered_labels)
                if gathered_positions is not None:
                  gathered_positions = _undo_headtail(gathered_positions)
            callback_kwargs = {}
            if gathered_positions is not None:
              callback_kwargs["positions"] = gathered_positions
            self.step_callback(step, self.model, loss, gathered_tokens, gathered_labels, **callback_kwargs)

          # Upstream d771abb0 replaced training.local_batch_size *
          # training.seq_len with the single token-based
          # training.num_tokens_per_microbatch_per_dp_rank.
          num_tokens_per_step = (
              self.job_config.training.num_tokens_per_microbatch_per_dp_rank)

          if step >= self.job_config.optim.lr_scheduler.warmup_steps:
            total_tokens += num_tokens_per_step
            total_time += step_time

          tokens_per_sec = num_tokens_per_step / step_time

          logger.info(
              "Step %d/%d | Loss: %.4f | Step time: %.2f sec | "
              "Throughput: %.2f tokens/sec",
              step + 1,
              self.job_config.training.steps,
              loss.item(),
              step_time,
              tokens_per_sec,
          )
          if profiler:
            profiler.step()

      # Calculate average throughput excluding burn-in steps
      avg_throughput = total_tokens / total_time if total_time > 0 else 0
      logger.info(
          "\nAverage throughput on %s: %.2f tokens/sec",
          self.device,
          avg_throughput,
      )
      return avg_throughput

    except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
      logger.error("An error occurred: %s\n%s", e, traceback.format_exc())
      raise e


def start_trainer(config: JobConfig):
  """Initializes and starts the training process.

  Args:
    config: The JobConfig object containing training and model configuration.
  """
  rank = int(os.environ.get("RANK", 0))
  world_size = int(os.environ.get("WORLD_SIZE", 1))

  if rank == 0:
    torchtitan.observability.logging.init_logger()

  torchtitan.experiments.tpu.tpu_job_config.validate_compile_components(
      getattr(config, "compile", None)
  )
  device = utils.get_local_device()

  if (
      getattr(config.optim.optimizer, "implementation", None) == "fused"
      and device.type == "tpu"
  ):
    logger.warning(
        "Fused optimizer is not supported on TPU, changing to foreach."
    )
    config.optim.optimizer.implementation = "foreach"

  import sys
  logger.info("JAX LOADED BEFORE INIT: %s", "jax" in sys.modules)
  profiler_workaround.init(config)
  logger.info("JAX LOADED AFTER INIT: %s", "jax" in sys.modules)
  try:
    trainer = TrainerMinimal(device, rank, world_size, config)
    if rank == 0:
      logger.info(
          "Training with config: %s",
          json.dumps(config.to_dict(), indent=2)
      )
    # TT-UNFLATTEN-SHIM:
    from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len
    # Upstream d771abb0 renamed training.seq_len ->
    # training.max_context_length.
    with set_unflatten_seq_len(config.model.max_context_length):
      trainer.train()
  finally:
    if torch.distributed.is_initialized():
      torch.distributed.barrier()
      torch.distributed.destroy_process_group()
    logger.info("Process group destroyed")


if __name__ == "__main__":
  gmain.handle_main(start_trainer)
