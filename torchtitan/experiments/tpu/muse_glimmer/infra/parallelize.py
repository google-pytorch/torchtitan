"""Parallelization for Muse Glimmer models on TPU.

TPU-owned replacement for upstream
``torchtitan.models.muse_glimmer.parallelize.parallelize_muse_glimmer`` that
adds SimpleFSDP and the TPU compile modes (``fullgraph`` / ``aot_fx_trace``):

  TP (``Module.parallelize``) -> AC -> per-block compile -> SimpleFSDP / FSDP2.

Scope: text-only flavors with FSDP/HSDP and TP. CP, PP and the multimodal
(vision) flavors are rejected explicitly until they are validated on TPU.
"""

import dataclasses
import logging

import torch
from torch import nn
import torchtitan.config
from torchtitan.config.parallelism import ParallelismConfig
import torchtitan.distributed
from torchtitan.experiments.tpu.components.compile import apply_compile
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.fsdp import (
    apply_fsdp_to_decoder,
    resolve_fsdp_mesh,
)
from torchtitan.experiments.graph_trainer.common_utils import apply_simple_fsdp
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import configure_simple_fsdp_shard_dims
from torchtitan.experiments.tpu.distributed.spmd_utils import apply_spmd_safe

logger = logging.getLogger(__name__)

# Muse Glimmer's ``tok_embeddings`` is an ``EmbeddingWithNorm``; its weight
# lives on ``tok_embeddings.embedding``, which the generic
# ``configure_simple_fsdp_shard_dims`` (it looks at ``tok_embeddings.weight``)
# does not see.
_EMBEDDING_FQN = "tok_embeddings.embedding"


def configure_muse_glimmer_simple_fsdp_shard_dims(
    model: nn.Module,
    parallelism_context: torchtitan.distributed.ParallelismContext,
    *,
    min_param_bytes: int = 0,
) -> list[str]:
  """Selects SimpleFSDP dim 1 for vocab-sized weights with an uneven dim 0.

  Muse Glimmer's vocab (202048) is not divisible by large FSDP degrees (e.g. 128
  on tpu7x-4x4x4). ``lm_head`` (and any layer stacks) are handled by the shared
  ``configure_simple_fsdp_shard_dims``; this adds the same rule for the
  embedding weight nested inside ``EmbeddingWithNorm``.

  Args:
    model: The Muse Glimmer model (or a pipeline stage of it).
    parallelism_context: Parallel dimensions; the FSDP degree is ``dp_shard``.

  Returns:
    FQNs of the modules switched to dim-1 sharding.

  Raises:
    NotImplementedError: If context parallelism is enabled.
    ValueError: If neither dim 0 nor dim 1 is divisible by the FSDP degree.
  """
  if parallelism_context.cp_enabled:
    raise NotImplementedError(
        "Context parallelism is not supported for Muse Glimmer on TPU yet."
    )
  fsdp_degree = parallelism_context.dp_shard
  if fsdp_degree <= 1:
    return []

  hidden_axis_modules: list[str] = []
  try:
    embedding = model.get_submodule(_EMBEDDING_FQN)
  except AttributeError:
    embedding = None  # Absent on this pipeline stage.
  if embedding is not None:
    weight = embedding.weight
    if weight.shape[0] % fsdp_degree != 0:
      # Same rule as the shared helper: dim 1 must divide, or be narrower than
      # the FSDP degree (SimpleFSDP then replicates it).
      if weight.ndim != 2 or (
          weight.shape[1] % fsdp_degree != 0 and weight.shape[1] >= fsdp_degree
      ):
        raise ValueError(
            f"Cannot FSDP-shard {_EMBEDDING_FQN}.weight with shape "
            f"{tuple(weight.shape)} over {fsdp_degree} ranks"
        )
      # apply_simple_fsdp's documented per-submodule shard-axis hook.
      setattr(embedding, "_fsdp_shard_dim", 1)
      hidden_axis_modules.append(_EMBEDDING_FQN)

  hidden_axis_modules.extend(
      configure_simple_fsdp_shard_dims(
          model, parallelism_context, min_param_bytes=min_param_bytes
      )
  )

  if hidden_axis_modules:
    logger.info(
        "Using SimpleFSDP dimension 1 for uneven Muse Glimmer modules: %s",
        hidden_axis_modules,
    )
  return hidden_axis_modules


def _validate_supported(
    model: nn.Module, parallelism_context: torchtitan.distributed.ParallelismContext
) -> None:
  if getattr(model, "vision_encoder", None) is not None:
    raise NotImplementedError(
        "Multimodal Muse Glimmer flavors are not supported on TPU yet; use a"
        " text-only flavor."
    )
  if parallelism_context.cp_enabled:
    raise NotImplementedError(
        "Context parallelism is not supported for Muse Glimmer on TPU yet."
    )
  if parallelism_context.pp_enabled:
    raise NotImplementedError(
        "Pipeline parallelism is not supported for Muse Glimmer on TPU yet."
    )
  if parallelism_context.tp_enabled and hasattr(model, "layers"):
    for layer_id, layer in model.layers.items():
      n_kv_heads = layer.attention.n_kv_heads
      if n_kv_heads % parallelism_context.tp != 0:
        raise ValueError(
            f"Layer {layer_id}: n_kv_heads ({n_kv_heads}) must be divisible by"
            f" the TP degree ({parallelism_context.tp})."
        )


def parallelize_muse_glimmer(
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
  """Parallelizes a text-only Muse Glimmer model for TPU.

  Args:
    model: The ``MuseGlimmerModel`` to parallelize (may be on meta device).
    parallelism_context: Parallel dimensions for this run.
    training: Training config (mixed-precision dtypes, CPU offload).
    parallelism: Parallelism config; ``use_simple_fsdp`` selects SimpleFSDP
      instead of FSDP2.
    compile_config: ``torch.compile`` config.
    ac_config: Activation checkpointing config, or None.
    dump_folder: Dump folder for AC debugging artifacts.
    skip_dp: Skip data parallelism (e.g. for inference).
    tpu_compile_mode: One of ``layer``, ``fullgraph`` or ``aot_fx_trace``.
    **kwargs: Ignored; accepted for signature compatibility with train.py.

  Returns:
    The parallelized model.
  """
  del kwargs  # Unused.
  assert parallelism_context is not None
  _validate_supported(model, parallelism_context)

  effective_compile_config = compile_config
  if compile_config.enable and hasattr(model, "layers"):
    for layer in model.layers.values():
      apply_spmd_safe(layer)
  if tpu_compile_mode in ("fullgraph", "aot_fx_trace") and compile_config.enable:
    effective_compile_config = dataclasses.replace(compile_config, enable=False)

  model._parallelize(parallelism_context)

  if ac_config is not None:
    ac_config.build(dump_folder=dump_folder).apply(model)

  if (
      effective_compile_config.enable
      and "model" in effective_compile_config.components
  ):
    apply_compile(
        model,
        compile_config=effective_compile_config,
        parallelism_context=parallelism_context,
    )

  if not skip_dp:
    if parallelism.use_simple_fsdp:
      # Like the FSDP2 branch below, run even without a DP axis:
      # `model.parallelize` only annotates the parameters, and the SimpleFSDP
      # wrapper is what adds the mixed-precision casts and the backward
      # reductions over the TP axis for replicated / SP-norm weights. The
      # `fsdp` mesh always exists, even at degree 1 (ParallelismContext._mesh_exist).
      configure_muse_glimmer_simple_fsdp_shard_dims(
          model, parallelism_context, min_param_bytes=parallelism.fsdp_min_param_bytes
      )
      model = apply_simple_fsdp(
          model,
          parallelism_context=parallelism_context,
          training=training,
          min_param_bytes=parallelism.fsdp_min_param_bytes,
      )
    else:
      # Run FSDP2 even without a DP axis (TP-only / single device):
      # `model.parallelize` above only annotates the parameters, and
      # `fully_shard` is what turns them into DTensors on the mesh.
      dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
      apply_fsdp_to_decoder(
          model,
          dp_mesh,
          param_dtype=torchtitan.config.TORCH_DTYPE_MAP[
              training.mixed_precision_param
          ],
          reduce_dtype=torchtitan.config.TORCH_DTYPE_MAP[
              training.mixed_precision_reduce
          ],
          pp_enabled=parallelism_context.pp_enabled,
          cpu_offload=training.enable_cpu_offload,
          reshard_after_forward_policy=parallelism.fsdp_reshard_after_forward,
          dp_mesh_dims=dp_mesh_dims,
          symm_mem_scope=parallelism.fsdp_symm_mem_scope,
      )

  if tpu_compile_mode == "fullgraph" and compile_config.enable:
    apply_spmd_safe(model)
    model = torch.compile(model, fullgraph=True, backend="tpu")
  return model
