"""SPMD utilities for TPU."""

import torch
from torch.distributed.tensor import DTensor, Shard
from torchtitan.tools.logging import logger

try:
  spmd_safe = torch.tpu.distributed.spmd_safe
except AttributeError as e:
  logger.warning(
      "Unable to find spmd_safe decorator in torch.tpu. Compiled modules "
      f"will fall back to skinny collective behavior.\nDetails: {e}"
  )
  def spmd_safe(func):
    return func


# Set on a module whose forward `apply_spmd_safe` wrapped, so that
# `check_spmd_safe_shards` can find it once the parameters are sharded.
_SPMD_SAFE_ATTR = "_tpu_spmd_safe"


def apply_spmd_safe(mod: torch.nn.Module) -> torch.nn.Module:
  """Monkey patches a module's forward method with torch_tpu spmd_safe decorator.

  `spmd_safe` fuses the collectives issued inside `forward` into the compiled
  program around them, which is only correct when every rank issues the same
  operations with the same shapes. Call `check_spmd_safe_shards` on the model
  after its parameters are sharded to verify the shapes half of that.
  """
  orig_forward = mod.forward
  mod.forward = spmd_safe(orig_forward)
  setattr(mod, _SPMD_SAFE_ATTR, True)
  return mod


def _shard_layout(
    param: torch.Tensor,
) -> tuple[tuple[int, ...], list[tuple[int, int]]] | None:
  """Returns a sharded parameter's global shape and its (dim, degree) shards.

  Args:
    param: A parameter as stored on its module.

  Returns:
    None when `param` is not a DTensor; otherwise its global shape and one
    `(tensor dim, mesh axis size)` pair per `Shard` placement.
  """
  if not isinstance(param, DTensor):
    return None
  spec = param._spec  # pylint: disable=protected-access
  shards = [
      (placement.dim, spec.mesh.size(mesh_dim))
      for mesh_dim, placement in enumerate(spec.placements)
      if isinstance(placement, Shard)
  ]
  return tuple(param.shape), shards


def find_uneven_spmd_safe_shards(
    model: torch.nn.Module, *, whole_model: bool = False
) -> list[str]:
  """Lists unevenly sharded parameters whose collectives are fused.

  A parameter sharded on a dimension its mesh axis does not divide has local
  shards of different sizes, so the padding around its all-gather differs by
  rank. Where that all-gather is fused into the surrounding program, the ranks
  then compile different programs around a collective, and the device deadlocks
  without raising.

  Args:
    model: The model, after its parameters have been sharded.
    whole_model: Check every parameter instead of only those under modules
      `apply_spmd_safe` wrapped. For GraphTrainer, which compiles the traced
      step with its collectives inside and never calls `apply_spmd_safe`.

  Returns:
    One description per offending parameter, e.g.
    `layers.0.feed_forward.w1.weight: shape (2112, 2816), dim 0 over 128 ranks`.
  """
  # Keyed by parameter identity: a wrapper that forwards attribute lookups
  # (activation checkpointing, torch.compile) looks marked too, and reaches the
  # same parameters under a second name.
  uneven: dict[int, str] = {}
  for mod_fqn, mod in model.named_modules():
    if whole_model:
      if mod is not model:  # The root's named_parameters covers everything.
        break
    elif not getattr(mod, _SPMD_SAFE_ATTR, False):
      continue
    for param_name, param in mod.named_parameters():
      if id(param) in uneven:
        continue
      layout = _shard_layout(param)
      if layout is None:
        continue
      shape, shards = layout
      fqn = f"{mod_fqn}.{param_name}" if mod_fqn else param_name
      for dim, degree in shards:
        if shape[dim] % degree != 0:
          uneven[id(param)] = (
              f"{fqn}: shape {shape}, dim {dim} over {degree} ranks"
          )
  return list(uneven.values())


def check_spmd_safe_shards(
    model: torch.nn.Module, *, whole_model: bool = False
) -> None:
  """Raises if a parameter with fused collectives is sharded unevenly.

  Args:
    model: The model, after parallelization.
    whole_model: See `find_uneven_spmd_safe_shards`; pass True for GraphTrainer.

  Raises:
    ValueError: If `find_uneven_spmd_safe_shards` finds any parameter.
  """
  uneven = find_uneven_spmd_safe_shards(model, whole_model=whole_model)
  if not uneven:
    return
  shown = "; ".join(uneven[:5])
  more = f" (and {len(uneven) - 5} more)" if len(uneven) > 5 else ""
  where = "in this GraphTrainer model" if whole_model else "inside spmd_safe modules"
  remedy = (
      "GraphTrainer compiles its collectives into the traced step, so the "
      "only remedy is an even shard axis."
      if whole_model
      else "Alternatively, do not apply spmd_safe to the modules that own them."
  )
  raise ValueError(
      f"{len(uneven)} parameters {where} are sharded unevenly: {shown}{more}. "
      "Uneven shards give each rank a different program around the fused FSDP "
      "collectives, which deadlocks on TPU. Shard these parameters on a "
      "dimension the FSDP degree divides (set `_fsdp_shard_dim` on the owning "
      f"module before apply_simple_fsdp). {remedy}"
  )
