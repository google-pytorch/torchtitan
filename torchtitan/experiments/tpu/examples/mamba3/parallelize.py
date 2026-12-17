# Copyright 2026 Google LLC
"""Parallelization strategies for Mamba-3 architecture on TPU."""

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config import PrecisionConfig
from torchtitan.config import TrainingConfig
from torchtitan.distributed.parallel_dims import ParallelDims
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.experiments.tpu.components.compile import apply_compile
from torchtitan.experiments.tpu.parallelize import apply_storage_sharding_to_decoder
from .model import Mamba3LM


def parallelize_mamba3(
    model: Mamba3LM,
    *,
    parallel_dims: ParallelDims | None = None,
    parallelism_context: ParallelDims | None = None,
    training: TrainingConfig | None = None,
    precision: PrecisionConfig | None = None,
    parallelism: ParallelismConfig,
    compile_config: LocalCompileConfig | None = None,
    local_compile: LocalCompileConfig | None = None,
    ac_config: ActivationRematConfig | None = None,
    activation_remat: ActivationRematConfig | None = None,
    dump_folder: str = "",
    skip_dp: bool = False,
):
  """Applies FSDP, compilation, and activation checkpointing to Mamba-3."""
  del training, dump_folder
  if parallel_dims is None:
    parallel_dims = parallelism_context
  assert parallel_dims is not None
  if precision is None:
    precision = PrecisionConfig()
  if compile_config is None:
    compile_config = local_compile
  effective_ac = activation_remat if activation_remat is not None else ac_config
  if parallel_dims.tp_enabled:
    raise NotImplementedError(
        "Tensor parallelism is not yet supported for Mamba-3."
    )
  if parallel_dims.cp_enabled:
    raise NotImplementedError(
        "Context parallelism is not yet supported for Mamba-3."
    )

  if effective_ac is not None:
    effective_ac.apply(model)

  apply_compile(model, compile_config)

  if skip_dp:
    return model

  apply_storage_sharding_to_decoder(
      model,
      parallelism_context=parallel_dims,
      precision=precision,
      parallelism=parallelism,
  )

  return model
