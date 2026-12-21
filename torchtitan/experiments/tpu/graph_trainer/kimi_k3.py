"""Kimi K3 (text-only) on the TPU GraphTrainer: model classes, registry and
``parallelize_kimi_k3`` (upstream GraphTrainer's ``parallelize_deepseekv3``
with the TPU SimpleFSDP policy and explicit per-parameter FSDP placements).
"""

import dataclasses
from dataclasses import dataclass
import functools

import torch
from torch import nn
from torch.distributed.tensor import DTensor, Placement, Shard
from torchtitan.config import (
    ParallelismConfig,
    TORCH_DTYPE_MAP,
    TrainingConfig,
)
from torchtitan.distributed import ParallelDims
from torchtitan.distributed.activation_checkpoint import (
    ActivationCheckpointingConfig,
)
from torchtitan.experiments.graph_trainer.common_utils import (
    annotate_module_fqns,
    annotate_moe_ep_regions,
    apply_simple_fsdp,
    get_simple_fsdp_mesh,
)
from torchtitan.experiments.graph_trainer.compile import apply_compile
from torchtitan.experiments.graph_trainer.configs import (
    GraphTrainerCompileConfig,
)
from torchtitan.experiments.graph_trainer.simple_fsdp import (
    data_parallel,
    disable_active_parametrization,
    MixedPrecisionPolicy,
)
from torchtitan.experiments.tpu import kimi_k3 as tpu_kimi_k3
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    configure_simple_fsdp_shard_dims,
)
from torchtitan.experiments.tpu.graph_trainer.simple_fsdp import (
    install_tpu_replicate_computation,
)
from torchtitan.models.kimi_k3 import KimiK3Model
from torchtitan.protocols.model_spec import ModelSpec


class GraphTrainerKimiK3Model(KimiK3Model):
  """``KimiK3Model`` that initializes the sharded, not the gathered, states."""

  @dataclass(kw_only=True, slots=True)
  class Config(KimiK3Model.Config):
    pass

  def init_states(self, *, buffer_device: torch.device | None = None) -> None:
    with disable_active_parametrization():
      super().init_states(buffer_device=buffer_device)


def _shard_routed_experts(
    model: GraphTrainerKimiK3Model,
    parallel_dims: ParallelDims,
    mp_policy: MixedPrecisionPolicy,
) -> None:
  """SimpleFSDP for the EP-sharded experts on the expert-FSDP mesh (upstream's
  ``apply_simple_fsdp`` does this only inside ``TransformerBlock``)."""
  edp_mesh = parallel_dims.get_optional_mesh(["efsdp"])
  assert edp_mesh is not None
  for block in model.layers.values():
    if block.moe is None:
      continue
    routed = block.moe.routed_experts
    # Expert dim only if it splits evenly over eFSDP (56 local experts over 16
    # or 64 do not); else dim 1 of the kernel-native weights.
    num_local_experts = routed.inner_experts.num_experts // parallel_dims.ep
    shard_dim = 1 if num_local_experts % edp_mesh.size() else 0
    routed.inner_experts = data_parallel(
        routed.inner_experts,
        edp_mesh,
        "fully_shard",
        mp_policy=mp_policy,
        shard_dim=shard_dim,
        non_dp_mesh=parallel_dims.get_optional_mesh("ep"),
    )


# SimpleFSDP placement per (owner module type, parameter path), e.g.
# ``{(KDA, "A_log"): Replicate()}``; see ``kimi_k3.kimi_k3_tpu_configs``.
FsdpPlacements = dict[tuple[type[nn.Module], str], Placement]


def configure_kimi_k3_simple_fsdp_shard_dims(
    model: GraphTrainerKimiK3Model,
    parallel_dims: ParallelDims,
    mp_policy: MixedPrecisionPolicy,
    fsdp_placements: FsdpPlacements,
) -> None:
  """Before ``apply_simple_fsdp``: ``Shard(d)`` sets the holder's
  ``_fsdp_shard_dim``; ``Replicate()`` holders are wrapped here (it skips them).
  """
  placements_by_owner: dict[type[nn.Module], dict[str, Placement]] = {}
  for (owner, path), placement in fsdp_placements.items():
    placements_by_owner.setdefault(owner, {})[path] = placement
  replicated: dict[nn.Module, set[nn.Parameter]] = {}
  for module in model.modules():
    for owner in type(module).__mro__:
      for path, placement in placements_by_owner.get(owner, {}).items():
        holder_path, _, name = path.rpartition(".")
        try:
          holder = module.get_submodule(holder_path)
        except AttributeError:
          continue  # e.g. layer 0 has no attention_res_proj
        param = getattr(holder, name)
        if placement.is_replicate():
          replicated.setdefault(holder, set()).add(param)
        else:
          assert list(holder.parameters()) == [param], path
          holder._fsdp_shard_dim = placement.dim  # pylint: disable=protected-access
  fsdp_mesh = get_simple_fsdp_mesh(parallel_dims)
  for holder, params in replicated.items():
    data_parallel(
        holder,
        fsdp_mesh,
        "replicate",
        mp_policy=mp_policy,
        ignored_params=set(holder.parameters()) - params,
    )


def check_kimi_k3_simple_fsdp_placements(model: nn.Module) -> None:
  """Raises for a parameter SimpleFSDP replicated without a declared
  ``Replicate()`` (dim below the degree) or sharded unevenly on a ``Shard(d)``.
  """
  # TODO: pad / unpad uneven shards in the TPU SimpleFSDP all-gather (it
  # gathers wrong rows for them, unlike DTensor and FSDP2); then drop this.
  for module_name, module in model.named_modules():
    # A declared Replicate() is the only "replicate" data_parallel wrap here.
    declared_replicate = any(
        computation.mode == "replicate"
        for computation in getattr(
            module, "_simple_fsdp_parametrization_list", ()
        )
    )
    for param_name, param in module.named_parameters(recurse=False):
      if not isinstance(param, DTensor):
        continue
      name = f"{module_name}.{param_name}" if module_name else param_name
      if not declared_replicate and all(
          placement.is_replicate() for placement in param.placements
      ):
        raise ValueError(
            f"{name} {tuple(param.shape)} is smaller than the FSDP degree on"
            " its shard dim, so SimpleFSDP replicated it implicitly; declare"
            " Replicate() (or an even Shard(d)) for it in the flavor's FSDP"
            " placements"
        )
      num_shards = [1] * param.ndim
      for axis, placement in enumerate(param.placements):
        if isinstance(placement, Shard):
          num_shards[placement.dim] *= param.device_mesh.size(axis)
      for dim, n in enumerate(num_shards):
        if param.shape[dim] % n:
          raise ValueError(
              f"{name} {tuple(param.shape)} is sharded unevenly on dim {dim}"
              f" ({n} shards, placements {param.placements}), which the TPU"
              " SimpleFSDP all-gather gathers wrong; set a placement for it in"
              " the flavor's FSDP placements"
          )


def parallelize_kimi_k3(
    model: GraphTrainerKimiK3Model,
    *,
    parallel_dims: ParallelDims,
    training: TrainingConfig,
    parallelism: ParallelismConfig,
    compile_config: GraphTrainerCompileConfig,
    ac_config: ActivationCheckpointingConfig,
    dump_folder: str,
    fsdp_placements: FsdpPlacements,
) -> nn.Module:
  """Applies EP, SimpleFSDP and GraphTrainer compile to text-only K3."""
  # GraphTrainer recomputes per `compile.memory_policy`.
  del ac_config
  # The TPU registry has no pipelining_fn; CP is not wired for KDA / MLA.
  if parallel_dims.cp_enabled or parallel_dims.pp_enabled:
    raise NotImplementedError("TPU GraphTrainer K3 does not support CP or PP.")
  if parallel_dims.tp_enabled:
    raise ValueError("TP is not supported for TPU K3 yet.")
  # `_shard_routed_experts` and `configure_kimi_k3_simple_fsdp_shard_dims` use
  # the FSDP meshes only.
  if parallel_dims.dp_replicate_enabled:
    raise NotImplementedError("TPU GraphTrainer K3 does not support HSDP.")
  annotate_moe_ep_regions()
  annotate_module_fqns(model)

  model.parallelize(parallel_dims)
  configure_simple_fsdp_shard_dims(model, parallel_dims)
  mp_policy = MixedPrecisionPolicy(
      param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
      reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
  )
  if parallel_dims.ep_enabled:
    _shard_routed_experts(model, parallel_dims, mp_policy)
  configure_kimi_k3_simple_fsdp_shard_dims(
      model, parallel_dims, mp_policy, fsdp_placements
  )
  model = apply_simple_fsdp(
      model, parallel_dims=parallel_dims, training=training
  )  # pyrefly: ignore[bad-assignment]
  check_kimi_k3_simple_fsdp_placements(model)
  # Creates process groups, so every rank runs it here, right after sharding.
  for holder in model.modules():
    if hasattr(holder, "build_split_meshes"):
      holder.build_split_meshes()
  install_tpu_replicate_computation(model)

  return apply_compile(
      model,
      compile_config=compile_config,
      parallelism=parallelism,
      parallel_dims=parallel_dims,
      dump_folder=dump_folder,
  )


def model_registry(flavor: str) -> ModelSpec:
  """GraphTrainer ``ModelSpec`` for a TPU K3 flavor (the trainer takes only
  the model class, ``parallelize_fn`` and ``pipelining_fn`` from it)."""
  model_spec = tpu_kimi_k3.model_registry(flavor)
  _, _, fsdp_placements = tpu_kimi_k3.kimi_k3_tpu_configs[flavor]
  model_config = GraphTrainerKimiK3Model.Config(**{
      field.name: getattr(model_spec.model, field.name)
      for field in dataclasses.fields(model_spec.model)
  })
  return dataclasses.replace(
      model_spec,
      model=model_config,
      parallelize_fn=functools.partial(
          parallelize_kimi_k3, fsdp_placements=fsdp_placements
      ),
      pipelining_fn=None,
  )
