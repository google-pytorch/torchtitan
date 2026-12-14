"""DeepSeek-V3 on the TPU GraphTrainer path.

Wraps upstream ``torchtitan.experiments.graph_trainer.deepseek_v3`` with the TPU
SimpleFSDP policy, as ``graph_trainer/qwen3.py`` does for Qwen3:

* Before upstream's SimpleFSDP setup, uneven weights move to an axis that
  divides the FSDP degree (``configure_deepseek_v3_simple_fsdp_shard_dims``).
* After it, the split meshes are built and the TPU collectives for non-leading
  shards are installed.
* A router ``MoELoadBalanceAuxLoss`` gets its reduction meshes, which
  upstream DeepSeek-V3 does not set (its batch size is set in
  ``TpuGraphTrainerDeepSeekV3Config.update_from_config``).
"""

import dataclasses
from dataclasses import dataclass

from torch import nn
from torchtitan.config import TrainingConfig
from torchtitan.distributed import ParallelDims
from torchtitan.experiments.graph_trainer.deepseek_v3 import (
    model_registry as graph_trainer_model_registry,
)
from torchtitan.experiments.graph_trainer.deepseek_v3.model import (
    GraphTrainerDeepSeekV3Model,
)
from torchtitan.experiments.graph_trainer.deepseek_v3.parallelize import (
    parallelize_deepseekv3 as graph_trainer_parallelize_deepseekv3,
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
from torchtitan.protocols.model_spec import ModelSpec


@dataclass(kw_only=True, slots=True)
class TpuGraphTrainerDeepSeekV3Config(GraphTrainerDeepSeekV3Model.Config):
  """GraphTrainer counterpart of `deepseek_v3.model.TpuDeepSeekV3Config`.

  Still builds `GraphTrainerDeepSeekV3Model`.
  """

  def update_from_config(self, *, config, **kwargs) -> None:
    GraphTrainerDeepSeekV3Model.Config.update_from_config(
        self, config=config, **kwargs
    )
    use_expert_parallel_from_config(self, config)
    # Upstream gap: DeepSeek-V3's `update_from_config` does not set the aux
    # loss's batch size, and its optimizer hook (`register_aux_loss_zero_hook`)
    # raises on this loss. The fix belongs in models/deepseek_v3; until then
    # this copies Qwen3's `update_from_config` (models/qwen3/model.py).
    if config_utils.moe_load_balance_aux_loss_configs(self.layers):
      missing = [
          name
          for name in ("local_global_batch_size", "global_batch_size")
          if kwargs.get(name) is None
      ]
      if missing:
        raise ValueError(
            "MoELoadBalanceAuxLoss is configured, so update_from_config needs"
            f" {' and '.join(missing)} (in samples, as Trainer passes them)."
        )
      config_utils.update_moe_aux_loss_configs(
          self.layers,
          pp_enabled=config.parallelism.pipeline_parallel_degree > 1,
          local_global_batch_size=kwargs["local_global_batch_size"],
          global_batch_size=kwargs["global_batch_size"],
          seq_len=config.training.max_context_length,
      )


def parallelize_deepseekv3(
    model: GraphTrainerDeepSeekV3Model,
    *,
    training: TrainingConfig,
    parallel_dims: ParallelDims,
    **kwargs,
) -> nn.Module:
  """Applies the TPU uneven-FSDP policy around upstream's setup."""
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
  # Only with an aux loss: it reads the meshes even when it has none to wire.
  if any(isinstance(m, MoELoadBalanceAuxLoss) for m in model.modules()):
    configure_moe_aux_loss_reduction(model, parallel_dims)
  configure_deepseek_v3_simple_fsdp_shard_dims(model, parallel_dims)
  model = graph_trainer_parallelize_deepseekv3(
      model,
      training=training,
      parallel_dims=parallel_dims,
      **kwargs,
  )
  # Creates process groups, so every rank runs it here, right after sharding.
  for holder in model.modules():
    if hasattr(holder, "build_split_meshes"):
      holder.build_split_meshes()
  install_tpu_replicate_computation(model)
  return model


def model_registry(flavor: str) -> ModelSpec:
  """Upstream's GraphTrainer DeepSeek-V3 spec with TPU EP and parallelizer.

  ``TpuGraphTrainer.Config.from_tpu_trainer_config`` takes only the model
  class, ``parallelize_fn`` and ``pipelining_fn`` from this spec; the field
  values (TPU converters, ``sdpa`` attention, recipe edits) come from the
  recipe's own model config.
  """
  spec = graph_trainer_model_registry(flavor)
  return dataclasses.replace(
      spec,
      model=TpuGraphTrainerDeepSeekV3Config(
          **{
              field.name: getattr(spec.model, field.name)
              for field in dataclasses.fields(spec.model)
              if field.init
          }
      ),
      parallelize_fn=parallelize_deepseekv3,
  )

