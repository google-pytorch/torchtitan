"""Parallelization utilities for Flux models on TPU."""

from torch import nn
import torchtitan.config
import torchtitan.distributed
import torchtitan.trainer


def parallelize_flux(
    model: nn.Module,
    parallelism_context: torchtitan.distributed.ParallelismContext,
    job_config: torchtitan.trainer.Trainer.Config,
) -> nn.Module:
  """Parallelizes the Flux model based on the provided configuration.

  Args:
    model: The nn.Module to be parallelized.
    parallelism_context: Contains the world mesh and other parallelization dimensions.
    job_config: The job configuration.

  Returns:
    The parallelized nn.Module.
  """
  # For now, we delegate to the native implementation.
  # If TPU-specific optimizations are needed, we can implement them here.
  return model.parallelize(
      activation_remat=job_config.activation_remat,
      local_compile=job_config.compile,
      dump_folder="",
      parallelism_context=parallelism_context,
      parallelism=job_config.parallelism,
      precision=job_config.precision,
  )
