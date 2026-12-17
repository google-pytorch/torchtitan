"""Parallelization utilities for Qwen3 models on TPU."""

import dataclasses
import torch
from torch import nn
import torchtitan.config
from torchtitan.config.parallelism import ParallelismConfig
import torchtitan.distributed

from torchtitan.experiments.graph_trainer.common_utils import (
    apply_simple_fsdp,
)
from torchtitan.experiments.tpu.components.activation_checkpoint import tpu_selective_ac_config
from torchtitan.experiments.tpu.graph_trainer.simple_fsdp import (
    install_tpu_replicate_computation,
)
from torchtitan.experiments.tpu.qwen3_sharding import (
    configure_qwen_simple_fsdp_shard_dims,
)
from torchtitan.experiments.tpu.components.compile import apply_compile
from torchtitan.experiments.tpu.distributed.spmd_utils import apply_spmd_safe
from torchtitan.experiments.tpu.parallelize import parallelize_without_fsdp
from torchtitan.distributed.local_compile import LocalCompileConfig


def parallelize_qwen3(
    model: nn.Module,
    *,
    parallel_dims: torchtitan.distributed.parallel_dims.ParallelDims | None = None,
    parallelism_context: torchtitan.distributed.parallel_dims.ParallelDims | None = None,
    training: torchtitan.config.TrainingConfig | None = None,
    precision: torchtitan.config.PrecisionConfig | None = None,
    parallelism: ParallelismConfig,
    compile_config: LocalCompileConfig | None = None,
    local_compile: LocalCompileConfig | None = None,
    ac_config: "torchtitan.distributed.activation_remat.ActivationRematConfig | None" = None,
    activation_remat: "torchtitan.distributed.activation_remat.ActivationRematConfig | None" = None,
    dump_folder: str = "",
    skip_dp: bool = False,
    tpu_compile_mode: str = "layer",
    **kwargs,
) -> nn.Module:
  """Parallelizes the Qwen3 model, optionally applying Simple FSDP."""
  del training, kwargs
  if parallel_dims is None:
    parallel_dims = parallelism_context
  assert parallel_dims is not None
  if precision is None:
    precision = torchtitan.config.PrecisionConfig()
  if compile_config is None:
    compile_config = local_compile if local_compile is not None else LocalCompileConfig()
  effective_ac = activation_remat if activation_remat is not None else ac_config
  compile_mode = tpu_compile_mode
  compile_enabled = bool(getattr(compile_config, "enable", False))
  effective_compile_config = compile_config
  if parallel_dims.cp_enabled:
    # Ulysses CP's all-to-alls are collectives that core SelectiveAC saves,
    # which torch-tpu cannot compile; see TPUSelectiveAC.
    effective_ac = tpu_selective_ac_config(effective_ac)
  if compile_mode in ("fullgraph", "aot_fx_trace") and compile_enabled:
    effective_compile_config = dataclasses.replace(compile_config, enable=False)
  if getattr(effective_compile_config, "enable", False) and hasattr(model, "layers"):
    from torchtitan.models.common.moe import MoE

    for layer in model.layers.values():
      has_moe = any(isinstance(m, MoE) for m in layer.modules())
      if not has_moe:
        apply_spmd_safe(layer)

  if parallelism.use_simple_fsdp or skip_dp:
    parallelize_without_fsdp(
        model,
        parallelism_context=parallel_dims,
        local_compile=effective_compile_config,
        activation_remat=effective_ac,
    )
    apply_compile(model, effective_compile_config)
    if parallelism.use_simple_fsdp and not skip_dp:
      # Configure expert sharding after upstream parallelization has installed
      # any wrappers, but before SimpleFSDP selects parameter shard dimensions.
      configure_qwen_simple_fsdp_shard_dims(model, parallel_dims)
      model = apply_simple_fsdp(
          model,
          parallelism_context=parallel_dims,
          precision=precision,
      )
      # Creates process groups, so every rank runs it here, right after sharding.
      for holder in model.modules():
        if hasattr(holder, "build_split_meshes"):
          holder.build_split_meshes()
      install_tpu_replicate_computation(model)
  else:
    model.parallelize(
        activation_remat=effective_ac,
        local_compile=effective_compile_config,
        dump_folder=dump_folder,
        parallelism_context=parallel_dims,
        parallelism=parallelism,
        precision=precision,
    )
    apply_compile(model, effective_compile_config)
  if compile_mode == "fullgraph" and compile_enabled:
    apply_spmd_safe(model)
    model = torch.compile(model, fullgraph=True, backend="tpu")
  return model
