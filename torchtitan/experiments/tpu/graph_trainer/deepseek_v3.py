"""DeepSeek-V3 on the TPU GraphTrainer path.

Wraps upstream ``torchtitan.experiments.graph_trainer.deepseek_v3`` with the TPU
SimpleFSDP policy, as ``graph_trainer/qwen3.py`` does for Qwen3:

* Before upstream's SimpleFSDP setup, uneven weights move to an axis that
  divides the FSDP degree (``configure_deepseek_v3_simple_fsdp_shard_dims``).
* After it, the split meshes are built and the TPU collectives for non-leading
  shards are installed.
"""

import dataclasses
from dataclasses import dataclass

from torch import nn
from torchtitan.config import TrainingConfig
from torchtitan.distributed import ParallelDims
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.graph_trainer.deepseek_v3 import (
    build_model_config as graph_trainer_build_model_config,
)
from torchtitan.experiments.graph_trainer.deepseek_v3.model import (
    GraphTrainerDeepSeekV3Model,
)
from torchtitan.experiments.tpu.components.expert_parallel import (
    use_expert_parallel_from_config,
)
from torchtitan.experiments.tpu.deepseek_v3.infra.parallelize import (
    configure_deepseek_v3_simple_fsdp_shard_dims,
)
from torchtitan.experiments.tpu.graph_trainer.simple_fsdp import (
    install_tpu_replicate_computation,
)


class TpuGraphTrainerDeepSeekV3Model(GraphTrainerDeepSeekV3Model):
  """GraphTrainer DeepSeek-V3 with TPU uneven-FSDP policy and EP config."""

  @dataclass(kw_only=True, slots=True)
  class Config(GraphTrainerDeepSeekV3Model.Config):
    """GraphTrainer counterpart of `deepseek_v3.model.TpuDeepSeekV3Config`."""

    def update_from_config(self, *, config, **kwargs) -> None:
      del kwargs
      # Upstream #4908 removed ``GraphTrainerDeepSeekV3Model.Config.update_from_config``.
      self.set_sharding_(config.parallelism)
      use_expert_parallel_from_config(self, config)

  def parallelize(
      self,
      *,
      training: TrainingConfig,
      parallel_dims: ParallelDims | None = None,
      parallelism_context: ParallelDims | None = None,
      **kwargs,
  ) -> nn.Module:
    if parallel_dims is None:
      parallel_dims = parallelism_context
    assert parallel_dims is not None
    return parallelize_deepseekv3(
        self,
        training=training,
        parallelism_context=parallel_dims,
        **kwargs,
    )


def parallelize_deepseekv3(
    model: GraphTrainerDeepSeekV3Model,
    *,
    training: TrainingConfig,
    parallel_dims: ParallelDims | None = None,
    parallelism_context: ParallelDims | None = None,
    **kwargs,
) -> nn.Module:
  """Applies the TPU uneven-FSDP policy around upstream's setup."""
  if parallel_dims is None:
    parallel_dims = parallelism_context
  assert parallel_dims is not None
  if parallel_dims.tp_enabled or parallel_dims.pp_enabled:
    # Upstream's GraphTrainer TP goes through Module.parallelize (spmd_types),
    # which this fork does not use (see graph_trainer/muse_glimmer.py).
    raise NotImplementedError(
        "TPU GraphTrainer DeepSeek-V3 supports SimpleFSDP/HSDP only; TP and"
        " PP are not supported."
    )
  if parallel_dims.ep_enabled:
    # Imported here: `graph_trainer.qwen3_5` imports the Qwen3.5 package and
    # its recipes, which only EP (token chunking / chunked overflow) needs.
    from torchtitan.experiments.tpu.graph_trainer.qwen3_5 import (  # pylint: disable=g-import-not-at-top
        annotate_expert_unshard_fqns,
    )

    annotate_expert_unshard_fqns(model)
  configure_deepseek_v3_simple_fsdp_shard_dims(model, parallel_dims)
  if "ac_config" in kwargs and "activation_remat" not in kwargs:
    kwargs["activation_remat"] = kwargs.pop("ac_config")
  if "precision" not in kwargs:
    from torchtitan.config import PrecisionConfig  # pylint: disable=g-import-not-at-top

    kwargs["precision"] = PrecisionConfig()
  model = GraphTrainerDeepSeekV3Model.parallelize(
      model,
      training=training,
      parallelism_context=parallel_dims,
      **kwargs,
  )
  # Creates process groups, so every rank runs it here, right after sharding.
  for holder in model.modules():
    if hasattr(holder, "build_split_meshes"):
      holder.build_split_meshes()
  install_tpu_replicate_computation(model)
  return model


def model_registry(flavor: str) -> TpuGraphTrainerDeepSeekV3Model.Config:
  """Upstream's GraphTrainer DeepSeek-V3 config with TPU EP and parallelizer."""
  base = graph_trainer_build_model_config(
      flavor, parallelism=ParallelismConfig(enable_sequence_parallel=True)
  )
  return TpuGraphTrainerDeepSeekV3Model.Config(
      **{
          field.name: getattr(base, field.name)
          for field in dataclasses.fields(base)
          if field.init
      }
  )

