"""Parallelization utilities for Qwen3 models on TPU."""

import dataclasses
import torch
from torch import nn
import torchtitan.config
import torchtitan.distributed
from torchtitan.models.qwen3 import parallelize as dtensor_parallelize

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
from torchtitan.experiments.tpu.distributed.spmd_utils import apply_spmd_safe


def parallelize_qwen3(
    model: nn.Module,
    *,
    parallel_dims: torchtitan.distributed.ParallelDims,
    training: torchtitan.config.TrainingConfig,
    parallelism: torchtitan.config.ParallelismConfig,
    compile_config: torchtitan.config.CompileConfig,
    ac_config: "torchtitan.distributed.activation_checkpoint.ActivationCheckpointing.Config",
    dump_folder: str,
    skip_dp: bool = False,
    tpu_compile_mode: str = "layer",
    **kwargs,
) -> nn.Module:
  """Parallelizes the Qwen3 model, optionally applying Simple FSDP.

  This wrapper delegates to the upstream Qwen3 parallelize function. If
  `--parallelism.use_simple_fsdp` is set, it skips upstream Data Parallelism
  and instead applies the TPU-specific Simple FSDP implementation.
  """
  compile_mode = tpu_compile_mode
  effective_compile_config = compile_config
  if parallel_dims.cp_enabled:
    # Ulysses CP's all-to-alls are collectives that core SelectiveAC saves,
    # which torch-tpu cannot compile; see TPUSelectiveAC.
    ac_config = tpu_selective_ac_config(ac_config)
  if effective_compile_config.enable and hasattr(model, "layers"):
    from torchtitan.models.common.moe import MoE

    for layer in model.layers.values():
      has_moe = any(isinstance(m, MoE) for m in layer.modules())
      if not has_moe:
        apply_spmd_safe(layer)

  if compile_mode in ("fullgraph", "aot_fx_trace") and compile_config.enable:
    effective_compile_config = dataclasses.replace(compile_config, enable=False)

  if parallelism.use_simple_fsdp:
    # Apply all other parallelisms but skip data parallelism
    dtensor_parallelize.parallelize_qwen3(
          model,  # pyrefly: ignore[bad-argument-type]
          ac_config=ac_config,
          compile_config=effective_compile_config,
          dump_folder=dump_folder,
          parallel_dims=parallel_dims,
          parallelism=parallelism,
          skip_dp=True,
          training=training,
      )

    # Configure expert sharding after upstream parallelization has installed
    # any wrappers, but before SimpleFSDP selects parameter shard dimensions.
    configure_qwen_simple_fsdp_shard_dims(
        model, parallel_dims, min_param_bytes=parallelism.fsdp_min_param_bytes
    )
    model = apply_simple_fsdp(
        model,
        parallel_dims=parallel_dims,
        training=training,
        min_param_bytes=parallelism.fsdp_min_param_bytes,
    )
    # Creates process groups, so every rank runs it here, right after sharding.
    for holder in model.modules():
      if hasattr(holder, "build_split_meshes"):
        holder.build_split_meshes()
    install_tpu_replicate_computation(model)
  else:
    dtensor_parallelize.parallelize_qwen3(
          model,  # pyrefly: ignore[bad-argument-type]
          ac_config=ac_config,
          compile_config=effective_compile_config,
          dump_folder=dump_folder,
          parallel_dims=parallel_dims,
          parallelism=parallelism,
          skip_dp=skip_dp,
          training=training,
      )
  if compile_mode == "fullgraph":
    apply_spmd_safe(model)
    model = torch.compile(model, fullgraph=True, backend="tpu")
  return model
