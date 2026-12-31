# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
from dataclasses import dataclass

import torch.nn as nn

from torchtitan.config import PrecisionConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.experiments.graph_trainer.qwen3 import (
    build_model_config as graph_trainer_model_registry,
)
from torchtitan.experiments.graph_trainer.qwen3.model import GraphTrainerQwen3Model
from torchtitan.experiments.tpu.components.expert_parallel import (
    use_expert_parallel_from_config,
)
from torchtitan.experiments.tpu.graph_trainer.simple_fsdp import (
    install_tpu_replicate_computation,
)
from torchtitan.experiments.tpu.profiling.mfu_flops import (
    get_maxtext_decoder_nparams_and_flops,
)
from torchtitan.experiments.tpu.qwen3_sharding import (
    configure_qwen_simple_fsdp_shard_dims,
)
from torchtitan.models.base.model import BaseModel


graph_trainer_parallelize_qwen3 = GraphTrainerQwen3Model.parallelize


class TpuGraphTrainerQwen3Model(GraphTrainerQwen3Model):
    """GraphTrainer Qwen3 with TPU uneven-FSDP policy and replicate_computation."""

    @dataclass(kw_only=True, slots=True)
    class Config(GraphTrainerQwen3Model.Config):
        """GraphTrainer counterpart of `qwen3.model.TpuQwen3Config` (TPU EP)."""

        def update_from_config(self, *, config, **kwargs) -> None:
            del kwargs
            # Upstream #4908 removed ``GraphTrainerQwen3Model.Config.update_from_config``.
            use_expert_parallel_from_config(self, config)

    def parallelize(
        self,
        *,
        precision: PrecisionConfig,
        parallelism_context: ParallelismContext,
        **kwargs,
    ) -> nn.Module:
        assert parallelism_context is not None
        return parallelize_qwen3(
            self,
            precision=precision,
            parallelism_context=parallelism_context,
            **kwargs,
        )


class MaxTextTpuGraphTrainerQwen3Model(TpuGraphTrainerQwen3Model):
    """GraphTrainer Qwen3 that reports MaxText FLOPs.

    The GraphTrainer counterpart of ``MaxTextQwen3Config``. The TPU GraphTrainer
    config conversion switches to it when the recipe's model config is a
    ``MaxTextQwen3Config``; see ``with_maxtext_flops``. Keeps the TPU EP wiring.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(TpuGraphTrainerQwen3Model.Config):
        def build_flops_estimator(self, model: nn.Module, *, seq_len: int):
            _, flops_per_token = get_maxtext_decoder_nparams_and_flops(
                self, model, seq_len
            )
            return lambda _inputs: flops_per_token

        def get_nparams_and_flops(
            self, model: nn.Module, seq_len: int
        ) -> tuple[int, int]:
            return get_maxtext_decoder_nparams_and_flops(self, model, seq_len)


def with_maxtext_flops(
    config: GraphTrainerQwen3Model.Config,
) -> MaxTextTpuGraphTrainerQwen3Model.Config:
    """Return ``config`` unchanged except that it reports MaxText FLOPs."""
    return MaxTextTpuGraphTrainerQwen3Model.Config(
        **{
            field.name: getattr(config, field.name)
            for field in dataclasses.fields(config)
            if field.init
        }
    )


def parallelize_qwen3(
    model: GraphTrainerQwen3Model,
    *,
    precision: PrecisionConfig,
    parallelism_context: ParallelismContext,
    **kwargs,
) -> nn.Module:
    """Apply the TPU uneven-FSDP policy before setup.

    With EP token chunking, also tags ``unshard_weights`` with module FQNs
    (as Qwen3.5 does), since SimpleFSDP buckets its all-gathers by FQN.
    """
    assert parallelism_context is not None
    if parallelism_context.ep_enabled and any(
        getattr(module, "num_token_chunks", 1) > 1 for module in model.modules()
    ):
        # Imported here: `graph_trainer.qwen3_5` imports the Qwen3.5 package
        # and its recipes, which only EP needs.
        from torchtitan.experiments.tpu.graph_trainer.qwen3_5 import (  # pylint: disable=g-import-not-at-top
            annotate_expert_unshard_fqns,
        )

        annotate_expert_unshard_fqns(model)
    configure_qwen_simple_fsdp_shard_dims(model, parallelism_context)
    model = graph_trainer_parallelize_qwen3(
        model,
        precision=precision,
        parallelism_context=parallelism_context,
        **kwargs,
    )
    # Creates process groups, so every rank runs it here, right after sharding.
    for holder in model.modules():
        if hasattr(holder, "build_split_meshes"):
            holder.build_split_meshes()
    install_tpu_replicate_computation(model)
    return model


def model_registry(
    flavor: str,
    *,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    parallelism=None,
) -> TpuGraphTrainerQwen3Model.Config:
    from torchtitan.config.parallelism import ParallelismConfig  # pylint: disable=g-import-not-at-top

    base = graph_trainer_model_registry(
        flavor,
        seq_len=seq_len,
        attn_backend=attn_backend,
        parallelism=parallelism or ParallelismConfig(),
    )
    return TpuGraphTrainerQwen3Model.Config(
        **{
            field.name: getattr(base, field.name)
            for field in dataclasses.fields(base)
            if field.init
        }
    )


model_registry._model_config_cls = TpuGraphTrainerQwen3Model.Config  # type: ignore[attr-defined]


def to_graph_trainer_model_config(
    model_config: BaseModel.Config,
) -> TpuGraphTrainerQwen3Model.Config:
    """Convert an already-specialized Qwen model config to its TPU graph counterpart.

    Recipes use this after applying TPU converters to the regular model config.
    It mirrors upstream ``to_graph_trainer_config``: preserve that configured
    model and the recipe-owned hooks, but replace its model config type with the
    TPU GraphTrainer version.
    """
    from torchtitan.distributed.local_compile import LocalCompileConfig  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.graph_trainer.common_utils import (  # pylint: disable=g-import-not-at-top
        disable_inplace_wgrad_accum,
    )

    graph_model = TpuGraphTrainerQwen3Model.Config(
        **{
            field.name: getattr(model_config, field.name)
            for field in dataclasses.fields(model_config)
        }
    )
    # Match upstream ``to_graph_trainer_config``: GraphTrainer traces the whole
    # step, so drop local compile regions and disable in-place WGRAD accum.
    graph_model.local_compile = LocalCompileConfig()
    disable_inplace_wgrad_accum(graph_model)
    return graph_model


