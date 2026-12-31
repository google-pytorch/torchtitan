# Copyright 2026 Google LLC

"""Routes ``model.parallelize(...)`` through the TPU parallelization steps.

Upstream #4810 moved parallelization ownership onto ``BaseModel.parallelize``
and removed ``ModelSpec.parallelize_fn``. This file serves two roles:

1. Pre-parallelize patching (all TPU models): ``install_tpu_parallelize`` runs
   ``workarounds.apply_patches`` right before parallelization, outside the
   meta-device context.
2. Temporary regular-trainer bridge: ``TpuGraphTrainer`` models already use
   ``TpuGraphTrainer*Model`` subclasses that override ``parallelize()``, whereas
   the 5 regular-trainer families still instantiate upstream model classes.
   ``tpu_parallelize_fn`` routes them to their existing TPU wrappers (and passes
   ``tpu_compile_mode``) to avoid adding 5 new ``Tpu*Model`` subclasses here.

TODO(jerryx99): Remove ``tpu_parallelize_fn`` and ``_takes_tpu_compile_mode``
once synced past upstream pytorch/torchtitan#4894 (``LocalCompileConfig`` for
TPU compile options) and pytorch/torchtitan#5842 (``StorageShardingConfig`` /
``parallelism.storage_sharding`` on ``ParallelismContext`` from #4905 for TPU
parallelisms). Also move ``workarounds.apply_patches`` into a smaller
pre-parallelize hook outside this file.
"""

from collections.abc import Callable
import sys
import types
from typing import Any

from torchtitan.models.base.model import BaseModel


def tpu_parallelize_fn(model: BaseModel) -> Callable[..., Any] | None:
  """Returns the regular-trainer TPU parallelize wrapper for ``model``, if any.

  The wrappers call back into the model class's ``parallelize``. Gemma4 owns
  its TPU lifecycle in ``Gemma4Model.parallelize``; Flux and the HF backend use
  their own ``parallelize`` unchanged.
  """
  # pylint: disable=g-import-not-at-top
  from torchtitan.models.deepseek_v3 import DeepSeekV3Model
  from torchtitan.models.llama3 import Llama3Model
  from torchtitan.models.muse_glimmer import MuseGlimmerModel
  from torchtitan.models.qwen3 import Qwen3Model

  if isinstance(model, DeepSeekV3Model):
    from torchtitan.experiments.tpu.deepseek_v3.infra.parallelize import parallelize_deepseekv3

    return parallelize_deepseekv3
  if isinstance(model, Llama3Model):
    from torchtitan.experiments.tpu.llama3.infra.parallelize import parallelize_llama

    return parallelize_llama
  if isinstance(model, Qwen3Model):
    from torchtitan.experiments.tpu.qwen3.infra.parallelize import parallelize_qwen3

    return parallelize_qwen3
  # Qwen3.5 imports attn_gym at module load, which is unavailable in Google3
  # CPU/non-qwen3.5 targets; only check isinstance if already imported.
  qwen3_5_mod = sys.modules.get("torchtitan.models.qwen3_5.model")
  if qwen3_5_mod is not None and isinstance(model, qwen3_5_mod.Qwen35Model):
    from torchtitan.experiments.tpu.qwen3_5.infra.parallelize import parallelize_qwen3_5

    return parallelize_qwen3_5
  if isinstance(model, MuseGlimmerModel):
    from torchtitan.experiments.tpu.muse_glimmer.infra.parallelize import parallelize_muse_glimmer

    return parallelize_muse_glimmer
  # pylint: enable=g-import-not-at-top
  return None


def _takes_tpu_compile_mode(model: BaseModel) -> bool:
  # By name: importing Gemma4 would register it; TPUHFTransformerModel pulls
  # in transformers.
  return any(
      cls.__name__ in ("Gemma4Model", "TPUHFTransformerModel")
      for cls in type(model).__mro__
  )


def install_tpu_parallelize(
    model: BaseModel,
    config: Any,
    *,
    tpu_compile_mode: str | None = None,
) -> None:
  """Makes the engine's ``model.parallelize(...)`` call run the TPU steps.

  Installs a one-shot override on the instance. When the engine calls it, it
  applies the TPU model patches (right before parallelization, outside the
  meta-device context the model is built in) and then parallelizes.

  Args:
    model: The freshly built model.
    config: The trainer config, for ``workarounds.apply_patches``.
    tpu_compile_mode: The regular TPU trainer's ``compile.mode``. When set, the
      model's family wrapper (``tpu_parallelize_fn``) replaces the model's own
      ``parallelize`` and receives the mode, as does ``Gemma4Model``. ``None``
      (TpuGraphTrainer, whose models own their TPU lifecycle, and non-TPU
      configs) only applies the patches.
  """
  from torchtitan.experiments.tpu import workarounds  # pylint: disable=g-import-not-at-top

  tpu_fn = tpu_parallelize_fn(model) if tpu_compile_mode is not None else None

  def tpu_parallelize(self_model: BaseModel, **kwargs: Any):
    # Drop the override first: the TPU wrappers delegate to
    # `model.parallelize(...)`, which must reach the model class's method.
    del self_model.parallelize
    workarounds.apply_patches(self_model, config)
    if tpu_fn is not None:
      return tpu_fn(self_model, tpu_compile_mode=tpu_compile_mode, **kwargs)
    if tpu_compile_mode is not None and _takes_tpu_compile_mode(self_model):
      kwargs["tpu_compile_mode"] = tpu_compile_mode
    return self_model.parallelize(**kwargs)

  model.parallelize = types.MethodType(tpu_parallelize, model)


def parallelize_without_fsdp(
    model: BaseModel,
    *,
    parallelism_context: Any,
    local_compile: Any,
    activation_remat: Any = None,
) -> BaseModel:
  """Runs ``BaseModel.parallelize`` lifecycle without ``_apply_fsdp``."""
  from torchtitan.models.common.moe import configure_moe_aux_loss_reduction  # pylint: disable=g-import-not-at-top

  if hasattr(local_compile, "apply"):
    local_compile.apply()
  with parallelism_context.activate_spmd():
    model._parallelize(parallelism_context)  # pylint: disable=protected-access
    configure_moe_aux_loss_reduction(model, parallelism_context)
    if activation_remat is not None:
      activation_remat.apply(
          model,
          block_container_fqns=model._remat_block_container_fqns(),  # pylint: disable=protected-access
      )
  return model


def apply_storage_sharding_to_decoder(
    model: Any,
    *,
    parallelism_context: Any,
    precision: Any,
    parallelism: Any,
) -> None:
  """Applies configured ``StorageShardingConfig`` (FSDP2/FlexShard) to a decoder."""
  from torchtitan.distributed.fsdp import resolve_fsdp_mesh  # pylint: disable=g-import-not-at-top
  from torchtitan.distributed.fsdp import resolve_sparse_fsdp_mesh  # pylint: disable=g-import-not-at-top

  dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
  edp_mesh, edp_mesh_dims = resolve_sparse_fsdp_mesh(parallelism_context)
  storage_sharding = getattr(
      parallelism_context, "storage_sharding", None
  ) or parallelism.storage_sharding
  storage_sharding.apply_to_decoder(
      model,
      dp_mesh=dp_mesh,
      dp_mesh_dims=dp_mesh_dims,
      edp_mesh=edp_mesh,
      edp_mesh_dims=edp_mesh_dims,
      pp_enabled=parallelism_context.pp_enabled,
      precision=precision,
  )
