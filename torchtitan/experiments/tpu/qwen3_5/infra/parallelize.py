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
    training: torchtitan.config.TrainingConfig,
    min_param_bytes: int = 0,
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
        param_dtype=torchtitan.config.TORCH_DTYPE_MAP[
            training.mixed_precision_param
        ],
        reduce_dtype=torchtitan.config.TORCH_DTYPE_MAP[
            training.mixed_precision_reduce
        ],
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
          min_param_bytes=min_param_bytes,
      )

  return apply_simple_fsdp(
      model,
      parallelism_context=parallelism_context,
      training=training,
      min_param_bytes=min_param_bytes,
  )


def _parallelize_text_qwen3_5_with_cp(
    model: nn.Module,
    *,
    parallelism_context: torchtitan.distributed.ParallelismContext,
    training: torchtitan.config.TrainingConfig,
    parallelism: ParallelismConfig,
    compile_config: LocalCompileConfig,
    ac_config: "torchtitan.distributed.activation_checkpoint.ActivationCheckpointingConfig | None",
    dump_folder: str,
    skip_dp: bool,
) -> nn.Module:
  """``Qwen35Model.parallelize`` for a text-only model, allowing CP.

  Upstream's ``Qwen35Model.parallelize`` rejects context parallelism because
  its GatedDeltaNet needs the whole sequence; the TPU CP recipes run it
  head-parallel instead (``cp_gated_delta``) and validate that in
  ``validate_tpu_context_parallel``. This skips only that check and runs the
  shared ``MultimodalModel.parallelize`` lifecycle that
  ``Qwen35Model.parallelize`` delegates to: sharding annotations, the MoE
  auxiliary-loss mesh check, activation checkpointing, per-block compile and
  FSDP2 (on the ``(dp_shard, cp)`` mesh).
  """
  if model.vision_encoder is not None:
    raise NotImplementedError(
        "Qwen3.5 context parallelism on TPU is text-only."
    )
  return MultimodalModel.parallelize(
      model,  # pyrefly: ignore[bad-argument-type]
      parallelism_context=parallelism_context,
      training=training,
      parallelism=parallelism,
      compile_config=compile_config,
      ac_config=ac_config,
      dump_folder=dump_folder,
      skip_dp=skip_dp,
  )


def parallelize_qwen3_5(
    model: nn.Module,
    *,
    parallelism_context: torchtitan.distributed.ParallelismContext,
    training: torchtitan.config.TrainingConfig,
    parallelism: ParallelismConfig,
    compile_config: LocalCompileConfig,
    ac_config: "torchtitan.distributed.activation_checkpoint.ActivationCheckpointingConfig | None",
    dump_folder: str,
    skip_dp: bool = False,
    tpu_compile_mode: str = "layer",
    **kwargs,
) -> nn.Module:
  """Parallelizes a text-only Qwen3.5 model on TPU, optionally with SimpleFSDP.

  Delegates to upstream ``parallelize_qwen3_5`` (with context parallelism, to
  ``_parallelize_text_qwen3_5_with_cp``). With ``--parallelism.use_simple_fsdp``
  it skips upstream data parallelism and applies SimpleFSDP instead, as
  ``tpu/qwen3`` does.

  Args:
    model: The model to parallelize.
    parallelism_context: Parallel dimensions.
    training: Training configuration.
    parallelism: Parallelism configuration.
    compile_config: Compile configuration.
    ac_config: Activation checkpointing configuration.
    dump_folder: Folder for dumped artifacts.
    skip_dp: Whether to skip data parallelism.
    tpu_compile_mode: TPU compile mode (``layer``, ``fullgraph`` or
      ``aot_fx_trace``).
    **kwargs: Unused.

  Returns:
    The parallelized model.
  """
  del kwargs  # Unused.
  assert parallelism_context is not None

  if (
      parallelism_context.cp_enabled
      and parallelism_context.dp_shard > 1
      and not compile_config.enable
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
    ac_config = tpu_selective_ac_config(ac_config)
  effective_compile_config = compile_config
  if compile_config.enable and hasattr(model, "layers"):
    # TPU: torch_tpu `spmd_safe` for compiled blocks. Per-block compile wraps
    # every block, MoE included: without it, SplitCompiler splits a block at
    # every SimpleFSDP/CP/EP collective, and with CP and EP together the split
    # blocks give run-to-run different, sometimes non-finite, losses on TPU
    # (8 of 8 repeated runs bit-identical with it). The whole-model modes keep
    # MoE blocks unwrapped, including TpuGraphTrainer, which drops
    # `tpu_compile_mode` and sets `compile.mode="aot_fx_trace"`.
    per_block = tpu_compile_mode not in ("fullgraph", "aot_fx_trace") and (
        getattr(compile_config, "mode", None) != "aot_fx_trace"
    )
    for layer in model.layers.values():
      has_moe = any(isinstance(m, MoE) for m in layer.modules())
      if not has_moe or per_block:
        apply_spmd_safe(layer)
  if (
      tpu_compile_mode in ("fullgraph", "aot_fx_trace")
      and compile_config.enable
  ):
    # TPU: whole-model compile modes replace upstream's per-block compile.
    effective_compile_config = dataclasses.replace(compile_config, enable=False)

  parallelize = (
      _parallelize_text_qwen3_5_with_cp
      if parallelism_context.cp_enabled
      else type(model).parallelize
  )
  parallelize(
      model,  # pyrefly: ignore[bad-argument-type]
      ac_config=ac_config,  # pyrefly: ignore[bad-argument-type]
      compile_config=effective_compile_config,
      dump_folder=dump_folder,
      parallelism_context=parallelism_context,
      parallelism=parallelism,
      # TPU: SimpleFSDP (below) replaces upstream's FSDP2.
      skip_dp=skip_dp or parallelism.use_simple_fsdp,
      training=training,
  )
  if parallelism.use_simple_fsdp:
    # TPU: SimpleFSDP instead of FSDP2, on shard dims that divide the mesh.
    configure_simple_fsdp_shard_dims(
        model, parallelism_context, min_param_bytes=parallelism.fsdp_min_param_bytes
    )
    model = apply_qwen3_5_simple_fsdp(
        model,
        parallelism_context=parallelism_context,
        training=training,
        min_param_bytes=parallelism.fsdp_min_param_bytes,
    )

  if tpu_compile_mode == "fullgraph" and compile_config.enable:
    # TPU: compile the whole sharded model once with the torch_tpu backend.
    apply_spmd_safe(model)
    model = torch.compile(model, fullgraph=True, backend="tpu")
  return model
