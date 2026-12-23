"""DeepSeek-V3 on the TPU GraphTrainer path.

Wraps upstream ``torchtitan.experiments.graph_trainer.deepseek_v3`` with the TPU
SimpleFSDP policy, as ``graph_trainer/qwen3.py`` does for Qwen3:

* Before upstream's SimpleFSDP setup, uneven weights move to an axis that
  divides the FSDP degree (``configure_deepseek_v3_simple_fsdp_shard_dims``).
* After it, the split meshes are built and the TPU collectives for non-leading
  shards are installed.
* A router ``MoELoadBalanceAuxLoss`` gets its reduction meshes, which
  upstream DeepSeek-V3 does not set (its batch size is set in
  ``TpuGraphTrainerDeepSeekV3Model.Config.update_from_config``).
"""

import dataclasses
from dataclasses import dataclass

from torch import nn
from torchtitan.config import TrainingConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.experiments.graph_trainer.deepseek_v3 import (
    build_model_config as graph_trainer_model_registry,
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
from torchtitan.models.common import config_utils
from torchtitan.models.common.moe import (
    configure_moe_aux_loss_reduction,
    MoELoadBalanceAuxLoss,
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
      # Upstream gap: DeepSeek-V3's `update_from_config` does not set the aux
      # loss's batch size. The fix belongs in models/deepseek_v3; until then
      # this copies Qwen3's `update_from_config` (models/qwen3/model.py).
      if config_utils.moe_load_balance_aux_loss_configs(self.layers):
        missing = [
            name
            for name in ("local_global_batch_size", "global_batch_size")
            if kwargs.get(name) is None
        ]
        if missing:
          raise ValueError(
              "MoELoadBalanceAuxLoss is configured, so update_from_config"
              f" needs {' and '.join(missing)} (in samples, as Trainer passes"
              " them)."
          )
        config_utils.update_moe_aux_loss_configs(
            self.layers,
            pp_enabled=config.parallelism.pipeline_parallel_degree > 1,
            local_global_batch_size=kwargs["local_global_batch_size"],
            global_batch_size=kwargs["global_batch_size"],
            seq_len=config.training.max_context_length,
        )

  def parallelize(
      self,
      *,
      training: TrainingConfig,
      parallelism_context: ParallelismContext,
      **kwargs,
  ) -> nn.Module:
    assert parallelism_context is not None
    return parallelize_deepseekv3(
        self,
        training=training,
        parallelism_context=parallelism_context,
        **kwargs,
    )


def parallelize_deepseekv3(
    model: GraphTrainerDeepSeekV3Model,
    *,
    training: TrainingConfig,
    parallelism_context: ParallelismContext,
    **kwargs,
) -> nn.Module:
  """Applies the TPU uneven-FSDP policy around upstream's setup."""
  assert parallelism_context is not None
  if parallelism_context.tp_enabled or parallelism_context.pp_enabled:
    # Upstream's GraphTrainer TP goes through Module.parallelize (spmd_types),
    # which this fork does not use (see graph_trainer/muse_glimmer.py).
    raise NotImplementedError(
        "TPU GraphTrainer DeepSeek-V3 supports SimpleFSDP/HSDP only; TP and"
        " PP are not supported."
    )
  if parallelism_context.ep_enabled:
    # Imported here: `graph_trainer.qwen3_5` imports the Qwen3.5 package and
    # its recipes, which only EP (token chunking / chunked overflow) needs.
    from torchtitan.experiments.tpu.graph_trainer.qwen3_5 import (  # pylint: disable=g-import-not-at-top
        annotate_expert_unshard_fqns,
    )

    annotate_expert_unshard_fqns(model)
  # Only with an aux loss: it reads the meshes even when it has none to wire.
  if any(isinstance(m, MoELoadBalanceAuxLoss) for m in model.modules()):
    configure_moe_aux_loss_reduction(model, parallelism_context)
  configure_deepseek_v3_simple_fsdp_shard_dims(model, parallelism_context)
  model = GraphTrainerDeepSeekV3Model.parallelize(
      model,
      training=training,
      parallelism_context=parallelism_context,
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
  base = graph_trainer_model_registry(flavor)
  return TpuGraphTrainerDeepSeekV3Model.Config(
      **{
          field.name: getattr(base, field.name)
          for field in dataclasses.fields(base)
          if field.init
      }
  )

