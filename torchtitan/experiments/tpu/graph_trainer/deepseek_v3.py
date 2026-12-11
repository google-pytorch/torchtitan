"""DeepSeek-V3 on the TPU GraphTrainer path.

Wraps upstream ``torchtitan.experiments.graph_trainer.deepseek_v3`` with the TPU
SimpleFSDP policy, as ``graph_trainer/qwen3.py`` does for Qwen3:

* Before upstream's SimpleFSDP setup, uneven weights move to an axis that
  divides the FSDP degree (``configure_deepseek_v3_simple_fsdp_shard_dims``).
* After it, the split meshes are built and the TPU collectives for non-leading
  shards are installed.
* A router ``MoELoadBalanceAuxLoss`` gets its batch size and reduction meshes,
  which upstream DeepSeek-V3 does not set.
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


def set_moe_aux_loss_batch_size(
    model: nn.Module,
    *,
    training: TrainingConfig,
    parallel_dims: ParallelDims,
) -> None:
  """Sets the batch size each ``MoELoadBalanceAuxLoss`` weights its loss by.

  The loss raises without ``global_batch_size`` and ``seq_len``. Qwen3's
  ``update_from_config`` sets them (``models/qwen3/model.py``); DeepSeek-V3's
  does not. Same formula as ``Trainer.__init__`` (``trainer.py``), whose
  data-parallel degree is the batch mesh's, ``dp_replicate * dp_shard``.
  """
  seq_len = training.max_context_length
  local_global_batch_size = (
      training.num_tokens_per_microbatch_per_dp_rank // seq_len
  ) * (parallel_dims.dp_replicate * parallel_dims.dp_shard)
  global_batch_size = training.num_tokens_per_train_step
  if global_batch_size < 0:  # One gradient accumulation step.
    global_batch_size = local_global_batch_size
  else:
    global_batch_size //= seq_len
  for module in model.modules():
    if isinstance(module, MoELoadBalanceAuxLoss):
      module.global_batch_size = global_batch_size
      module.seq_len = seq_len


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
  set_moe_aux_loss_batch_size(
      model, training=training, parallel_dims=parallel_dims
  )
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

