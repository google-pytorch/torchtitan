"""Parallelization for Qwen3.5 models on TPU."""

import dataclasses
import logging

import torch
from torch import nn
import torchtitan.config
from torchtitan.config.parallelism import ParallelismConfig
import torchtitan.distributed
from torch.distributed.fsdp import MixedPrecisionPolicy
from torchtitan.experiments.graph_trainer.common_utils import apply_simple_fsdp
from torchtitan.experiments.graph_trainer.simple_fsdp import data_parallel
from torchtitan.experiments.tpu.components.activation_checkpoint import tpu_selective_ac_config
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import configure_simple_fsdp_shard_dims
logger = logging.getLogger(__name__)
from torchtitan.tools.utils import device_type

# Before `torchtitan.models.qwen3_5`, which imports the CUDA-only `attn_gym`.
from torchtitan.experiments.tpu.qwen3_5 import attn_gym_stub  # pylint: disable=unused-import
from torchtitan.experiments.tpu.distributed.spmd_utils import apply_spmd_safe
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.multimodal import MultimodalModel


def apply_qwen3_5_simple_fsdp(
    model: nn.Module,
    *,
    parallelism_context: torchtitan.distributed.ParallelismContext,
    training: torchtitan.config.TrainingConfig | None = None,
    precision: torchtitan.config.PrecisionConfig | None = None,
) -> nn.Module:
  """Applies SimpleFSDP to Qwen3.5, using ``edp_mesh`` for routed experts.

  Upstream ``apply_simple_fsdp`` checks ``isinstance(block, TransformerBlock)``
  before wrapping ``moe.routed_experts.inner_experts`` on ``edp_mesh``. Since
  ``Qwen35TransformerBlock`` subclasses ``Module`` (and may be wrapped in a
  ``CheckpointWrapper``), we wrap every ``MoE`` submodule's ``inner_experts`` on
  ``edp_mesh`` first and then delegate the remaining parameters to
  ``apply_simple_fsdp``.

  TODO: Upstream pytorch/torchtitan already makes ``Qwen35TransformerBlock``
  subclass ``TransformerBlock``, and its ``apply_simple_fsdp`` walks
  ``model.modules()`` (so it also sees checkpoint-wrapped blocks). Once that
  reaches this fork in an upstream sync, delete this wrapper and call
  ``apply_simple_fsdp`` directly.
  """
  del training
  assert parallelism_context is not None
  if precision is None:
    precision = torchtitan.config.PrecisionConfig()
  if parallelism_context.ep_enabled:
    if parallelism_context.dp_replicate_enabled:
      dp_mode = (
          "hybrid_shard"
          if (parallelism_context.dp_shard_enabled or parallelism_context.cp_enabled)
          else "replicate"
      )
      edp_mesh_names = ["dp_replicate", "edp_shard"]
    else:
      dp_mode = "fully_shard"
      edp_mesh_names = ["edp_shard"]
    edp_mesh = parallelism_context.get_optional_mesh(edp_mesh_names)
    assert edp_mesh is not None
    edp_shard_degree = edp_mesh["edp_shard"].size()
    mp_policy = MixedPrecisionPolicy(
        param_dtype=torchtitan.config.TORCH_DTYPE_MAP[precision.param_dtype],
        reduce_dtype=torchtitan.config.TORCH_DTYPE_MAP[precision.reduce_dtype],
    )
    non_dp_mesh = parallelism_context.get_optional_mesh("ep")

    for module_fqn, moe in model.named_modules():
      if not isinstance(moe, MoE):
        continue
      inner_experts = moe.routed_experts.inner_experts
      if inner_experts.num_experts % (edp_shard_degree * parallelism_context.ep) == 0:
        experts_shard_dim = 0
      else:
        incompatible = [
            f"{name}{tuple(parameter.shape)}"
            for name, parameter in inner_experts.named_parameters(recurse=False)
            if parameter.ndim != 3 or parameter.shape[1] % edp_shard_degree != 0
        ]
        if incompatible:
          raise ValueError(
              f"Cannot FSDP-shard {module_fqn}.routed_experts.inner_experts on "
              f"dimension 1 over {edp_shard_degree} edp_shard ranks; incompatible "
              f"expert parameters: {incompatible}"
          )
        experts_shard_dim = 1

      moe.routed_experts.inner_experts = data_parallel(
          inner_experts,
          edp_mesh,
          dp_mode,
          mp_policy=mp_policy,
          shard_dim=experts_shard_dim,
          non_dp_mesh=non_dp_mesh,
      )

  return apply_simple_fsdp(
      model,
      parallelism_context=parallelism_context,
      precision=precision,
  )


def _parallelize_text_qwen3_5_with_cp(
    model: nn.Module,
    *,
    parallelism_context: torchtitan.distributed.ParallelismContext,
    precision: torchtitan.config.PrecisionConfig,
    parallelism: ParallelismConfig,
    compile_config: LocalCompileConfig,
    ac_config: "torchtitan.distributed.activation_remat.ActivationRematConfig | None",
    dump_folder: str,
    skip_dp: bool,
) -> nn.Module:
  """``Qwen35Model.parallelize`` for a text-only model, allowing CP."""
  if getattr(model, "vision_encoder", None) is not None:
    raise NotImplementedError(
        "Qwen3.5 context parallelism on TPU is text-only."
    )
  if skip_dp:
    from torchtitan.experiments.tpu.parallelize import parallelize_without_fsdp  # pylint: disable=g-import-not-at-top

    return parallelize_without_fsdp(
        model,
        parallelism_context=parallelism_context,
        local_compile=compile_config,
        activation_remat=ac_config,
    )
  return MultimodalModel.parallelize(
      model,  # pyrefly: ignore[bad-argument-type]
      parallelism_context=parallelism_context,
      precision=precision,
      parallelism=parallelism,
      local_compile=compile_config,
      activation_remat=ac_config,
      dump_folder=dump_folder,
  )


def parallelize_qwen3_5(
    model: nn.Module,
    *,
    parallelism_context: torchtitan.distributed.ParallelismContext,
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
  """Parallelizes a text-only Qwen3.5 model on TPU, optionally with SimpleFSDP."""
  from torchtitan.experiments.tpu.components.compile import apply_compile  # pylint: disable=g-import-not-at-top
  from torchtitan.experiments.tpu.parallelize import parallelize_without_fsdp  # pylint: disable=g-import-not-at-top

  del training, kwargs
  assert parallelism_context is not None
  if precision is None:
    precision = torchtitan.config.PrecisionConfig()
  if compile_config is None:
    compile_config = local_compile if local_compile is not None else LocalCompileConfig()
  effective_ac = activation_remat if activation_remat is not None else ac_config
  compile_enabled = bool(getattr(compile_config, "enable", False))

  if (
      parallelism_context.cp_enabled
      and parallelism_context.dp_shard > 1
      and not compile_enabled
      and device_type == "tpu"
  ):
    logger.warning(
        "Eager Qwen3.5 context parallelism with dp_shard > 1 can produce"
        " wrong or non-finite gradients on the current torch_tpu build; run"
        " it compiled (--compile.enable, or the TpuGraphTrainer recipes)."
    )
  if parallelism_context.cp_enabled:
    # TPU: the CP all-to-alls are collectives that core SelectiveAC saves,
    # which torch-tpu cannot compile; see TPUSelectiveAC (as in tpu/qwen3).
    effective_ac = tpu_selective_ac_config(effective_ac)
  effective_compile_config = compile_config
  if (
      tpu_compile_mode in ("fullgraph", "aot_fx_trace")
      and compile_enabled
  ):
    effective_compile_config = dataclasses.replace(compile_config, enable=False)
  if getattr(effective_compile_config, "enable", False) and hasattr(model, "layers"):
    per_block = tpu_compile_mode not in ("fullgraph", "aot_fx_trace") and (
        getattr(compile_config, "mode", None) != "aot_fx_trace"
    )
    for layer in model.layers.values():
      has_moe = any(isinstance(m, MoE) for m in layer.modules())
      if not has_moe or per_block:
        apply_spmd_safe(layer)

  def _compile_model_and_encoders(target: nn.Module) -> None:
    apply_compile(target, effective_compile_config)
    for encoder_fqn in getattr(target, "multimodal_encoder_fqns", ()):
      encoder = getattr(target, encoder_fqn, None)
      if encoder is not None:
        apply_compile(encoder, effective_compile_config)

  should_skip_dp = skip_dp or parallelism.use_simple_fsdp
  if parallelism_context.cp_enabled:
    _parallelize_text_qwen3_5_with_cp(
        model,
        ac_config=effective_ac,
        compile_config=effective_compile_config,
        dump_folder=dump_folder,
        parallelism_context=parallelism_context,
        parallelism=parallelism,
        skip_dp=should_skip_dp,
        precision=precision,
    )
    if should_skip_dp:
      _compile_model_and_encoders(model)
  elif should_skip_dp:
    parallelize_without_fsdp(
        model,
        parallelism_context=parallelism_context,
        local_compile=effective_compile_config,
        activation_remat=effective_ac,
    )
    _compile_model_and_encoders(model)
  else:
    type(model).parallelize(
        model,  # pyrefly: ignore[bad-argument-type]
        activation_remat=effective_ac,  # pyrefly: ignore[bad-argument-type]
        local_compile=effective_compile_config,
        dump_folder=dump_folder,
        parallelism_context=parallelism_context,
        parallelism=parallelism,
        precision=precision,
    )
  if parallelism.use_simple_fsdp and not skip_dp:
    configure_simple_fsdp_shard_dims(model, parallelism_context)
    model = apply_qwen3_5_simple_fsdp(
        model,
        parallelism_context=parallelism_context,
        precision=precision,
    )

  if tpu_compile_mode == "fullgraph" and compile_enabled:
    apply_spmd_safe(model)
    model = torch.compile(model, fullgraph=True, backend="tpu")
  return model
