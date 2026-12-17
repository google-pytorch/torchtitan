"""Parallelization utilities for Gemma4 models on TPU."""

import dataclasses
import logging
import torch
from torch import nn
import torchtitan.config
from torchtitan.config.parallelism import ParallelismConfig
import torchtitan.distributed
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.experiments.tpu.components.compile import maybe_regional_inductor_backend
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.experiments.tpu.parallelize import apply_storage_sharding_to_decoder
from torchtitan.experiments.graph_trainer.common_utils import (
    apply_simple_fsdp,
)
from torchtitan.experiments.tpu.components.activation_checkpoint import (
    tpu_selective_ac_config,
)
from torchtitan.experiments.tpu.distributed.spmd_utils import apply_spmd_safe
from torchtitan.experiments.tpu.components.grouped_experts import (
    GroupedExperts,
    TpuGroupedExperts,
)
from torchtitan.models.common.moe import MoE

logger = logging.getLogger(__name__)


def _apply_ac_gemma4(
    model: nn.Module,
    ac_config: ActivationRematConfig | None,
    dump_folder: str,
) -> None:
  del dump_folder
  if ac_config is None:
    return
  tpu_selective_ac_config(ac_config).apply(model)


def _apply_compile_gemma4(
    model: nn.Module, compile_config: LocalCompileConfig
) -> None:
  """Apply torch.compile to each Gemma4TransformerBlock with dynamic=False.

  Gemma4 mixes sliding-window layers (smaller head_dim) and global attention
  layers (larger head_dim) using the same Gemma4TransformerBlock class. Leaving
  `dynamic` at None causes TorchDynamo's automatic dynamic shapes to mark the
  differing head_dim / rope_cache dimensions as SymInt on the first global
  layer, which is unsupported by the TPU backend.
  """
  torch._dynamo.config.capture_scalar_outputs = True
  torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = (
      True  # pyrefly: ignore [bad-assignment]
  )
  backend = maybe_regional_inductor_backend(model, compile_config.backend)
  # pyrefly: ignore [missing-attribute]
  for _, transformer_block in model.layers.named_children():
    transformer_block.compile(backend=backend, fullgraph=True, dynamic=False)
  logger.info(
      "Compiling each Gemma4TransformerBlock with torch.compile (dynamic=False)"
  )


def _parallelize_gemma4(
    model: nn.Module,
    *,
    parallel_dims: torchtitan.distributed.parallel_dims.ParallelDims,
    training: torchtitan.config.TrainingConfig | None = None,
    precision: torchtitan.config.PrecisionConfig | None = None,
    parallelism: ParallelismConfig,
    compile_config: LocalCompileConfig,
    ac_config: "ActivationRematConfig | None",
    dump_folder: str,
    skip_dp: bool = False,
) -> nn.Module:
  """Apply DTensor/SPMD TP, EP, AC, compile, and FSDP to Gemma4."""
  del training
  if precision is None:
    precision = torchtitan.config.PrecisionConfig()
  if parallel_dims.cp_enabled:
    raise NotImplementedError(
        "Context parallelism is not supported for Gemma4 on TPU yet."
    )
  model_compile_enabled = bool(
      getattr(compile_config, "enable", False)
      and "model" in getattr(compile_config, "components", ())
  )

  model._parallelize(parallel_dims)

  if ac_config is not None:
    _apply_ac_gemma4(model, ac_config, dump_folder=dump_folder)

  if model_compile_enabled:
    _apply_compile_gemma4(model, compile_config)

  if skip_dp:
    return model

  apply_storage_sharding_to_decoder(
      model,
      parallelism_context=parallel_dims,
      precision=precision,
      parallelism=parallelism,
  )

  return model


def configure_gemma4_simple_fsdp_shard_dims(
    model: nn.Module,
    parallel_dims: torchtitan.distributed.parallel_dims.ParallelDims,
) -> None:
  """Use divisible hidden axes for uneven Gemma4 parameters under SimpleFSDP."""
  fsdp_degree = parallel_dims.dp_shard
  if fsdp_degree <= 1:
    return

  stacks = [m for m in model.modules() if hasattr(m, "plan_shard_dims")]
  for holder in stacks:
    holder._fsdp_shard_dim = holder.plan_shard_dims(fsdp_degree)

  hidden_axis_modules: list[str] = []
  for module_fqn in ("tok_embeddings", "lm_head"):
    module = getattr(model, module_fqn, None)
    if module is None:
      continue
    weight = module.weight
    if weight.shape[0] % fsdp_degree == 0:
      continue
    if weight.ndim != 2 or weight.shape[1] % fsdp_degree != 0:
      raise ValueError(
          f"Cannot FSDP-shard {module_fqn}.weight with shape "
          f"{tuple(weight.shape)} over {fsdp_degree} ranks"
      )
    setattr(module, "_fsdp_shard_dim", 1)
    hidden_axis_modules.append(module_fqn)

  if not parallel_dims.ep_enabled:
    expert_modules = [
        (module_fqn, module)
        for module_fqn, module in model.named_modules()
        if isinstance(module, (TpuGroupedExperts, GroupedExperts))
    ]
    for module_fqn, module in expert_modules:
      if module.num_experts % fsdp_degree == 0:
        continue

      parameters = list(module.named_parameters(recurse=False))
      if not parameters:
        if stacks:
          continue
        raise ValueError(f"{module_fqn} has no direct parameters to FSDP-shard")
      incompatible = [
          f"{name}{tuple(parameter.shape)}"
          for name, parameter in parameters
          if (
              parameter.ndim != 3
              or parameter.shape[0] != module.num_experts
              or parameter.shape[1] % fsdp_degree != 0
          )
      ]
      if incompatible:
        raise ValueError(
            f"Cannot FSDP-shard {module_fqn} on Gemma4's hidden dimension 1 "
            f"over {fsdp_degree} ranks; incompatible expert parameters: "
            f"{incompatible}"
        )
      setattr(module, "_fsdp_shard_dim", 1)
      hidden_axis_modules.append(module_fqn)

  if hidden_axis_modules:
    logger.info(
        "Using SimpleFSDP dimension 1 for %d uneven Gemma4 modules",
        len(hidden_axis_modules),
    )


def parallelize_gemma4(
    model: nn.Module,
    *,
    parallel_dims: torchtitan.distributed.parallel_dims.ParallelDims | None = None,
    parallelism_context: torchtitan.distributed.parallel_dims.ParallelDims | None = None,
    training: torchtitan.config.TrainingConfig | None = None,
    precision: torchtitan.config.PrecisionConfig | None = None,
    parallelism: ParallelismConfig,
    compile_config: LocalCompileConfig | None = None,
    local_compile: LocalCompileConfig | None = None,
    ac_config: "ActivationRematConfig | None" = None,
    activation_remat: "ActivationRematConfig | None" = None,
    dump_folder: str = "",
    skip_dp: bool = False,
    tpu_compile_mode: str = "layer",
    **kwargs,
) -> nn.Module:
  """Parallelizes the Gemma4 model, optionally applying Simple FSDP."""
  del training, kwargs
  if parallel_dims is None:
    parallel_dims = parallelism_context
  assert parallel_dims is not None
  if precision is None:
    precision = torchtitan.config.PrecisionConfig()
  if compile_config is None:
    compile_config = local_compile if local_compile is not None else LocalCompileConfig()
  effective_ac = activation_remat if activation_remat is not None else ac_config
  if parallel_dims.cp_enabled:
    raise NotImplementedError(
        "Context parallelism is not supported for Gemma4 on TPU yet."
    )
  compile_mode = tpu_compile_mode
  compile_enabled = bool(getattr(compile_config, "enable", False))
  effective_compile_config = compile_config
  if compile_mode in ("fullgraph", "aot_fx_trace") and compile_enabled:
    effective_compile_config = dataclasses.replace(compile_config, enable=False)
  if getattr(effective_compile_config, "enable", False) and hasattr(model, "layers"):
    for layer in model.layers.values():
      has_moe = any(isinstance(m, MoE) for m in layer.modules())
      if not (has_moe and parallel_dims.ep_enabled):
        apply_spmd_safe(layer)

  if parallelism.use_simple_fsdp:
    # SimpleFSDP wraps tok_embeddings with a read-only `weight` property, which
    # is incompatible with Decoder.init_states re-tying tok_embeddings.weight.
    if getattr(model, "enable_weight_tying", False):
      raise ValueError(
          "SimpleFSDP requires an untied Gemma4 model; build it with "
          "model_registry(..., enable_weight_tying=False)."
      )

    disabled_compile = (
        dataclasses.replace(effective_compile_config, enable=False)
        if hasattr(effective_compile_config, "enable")
        else effective_compile_config
    )
    _parallelize_gemma4(
        model,
        ac_config=None,
        compile_config=disabled_compile,
        dump_folder=dump_folder,
        parallel_dims=parallel_dims,
        parallelism=parallelism,
        skip_dp=True,
        precision=precision,
    )

    configure_gemma4_simple_fsdp_shard_dims(model, parallel_dims)
    model = apply_simple_fsdp(
        model,
        parallelism_context=parallel_dims,
        precision=precision,
    )
    if effective_ac is not None:
      _apply_ac_gemma4(model, effective_ac, dump_folder=dump_folder)
    if (
        getattr(effective_compile_config, "enable", False)
        and "model" in getattr(effective_compile_config, "components", ())
    ):
      _apply_compile_gemma4(model, effective_compile_config)
  else:
    _parallelize_gemma4(
        model,
        ac_config=effective_ac,
        compile_config=effective_compile_config,
        dump_folder=dump_folder,
        parallel_dims=parallel_dims,
        parallelism=parallelism,
        skip_dp=skip_dp,
        precision=precision,
    )
  if compile_mode == "fullgraph" and compile_enabled:
    apply_spmd_safe(model)
    model = torch.compile(model, fullgraph=True, backend="tpu")
  return model
