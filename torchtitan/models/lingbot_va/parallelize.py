# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from typing import Any

import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper as ptd_checkpoint_wrapper,
)
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard, MixedPrecisionPolicy
from torch.distributed.tensor import Shard

from torchtitan.config import (
    CompileConfig,
    ParallelismConfig,
    TORCH_DTYPE_MAP,
    TrainingConfig,
)
from torchtitan.distributed import ParallelDims
from torchtitan.distributed.activation_checkpoint import (
    ActivationCheckpointingConfig,
    FullAC,
)
from torchtitan.distributed.fsdp import (
    disable_fsdp_gradient_division,
    enable_fsdp_symm_mem,
    resolve_fsdp_mesh,
)
from torchtitan.distributed.spmd_types import annotate_replicated_parameters
from torchtitan.experiments.graph_trainer.simple_fsdp import (
    data_parallel as simple_fsdp_data_parallel,
)
from torchtitan.experiments.graph_trainer.simple_fsdp import (
    MixedPrecisionPolicy as SimpleFSDPMixedPrecisionPolicy,
)
from torchtitan.models.lingbot_va.model import LingBotVAModel

logger = logging.getLogger(__name__)


def parallelize_lingbot_va(
    model: LingBotVAModel,
    *,
    parallel_dims: ParallelDims,
    training: TrainingConfig,
    parallelism: ParallelismConfig,
    compile_config: CompileConfig,
    ac_config: ActivationCheckpointingConfig,
    dump_folder: str,
):
    """Applies activation checkpointing, compilation and data parallelism.

    The reference trains with full activation checkpointing on every block and
    FSDP2 with bfloat16 parameters and float32 gradient reduction. Gradients
    are summed across ranks rather than averaged; the trainer scales the loss.
    """
    del dump_folder
    if isinstance(ac_config, FullAC.Config):
        for layer_id, block in model.blocks.named_children():
            model.blocks.register_module(
                layer_id,
                # preserve_rng_state=False as in the reference; blocks draw no
                # random numbers.
                ptd_checkpoint_wrapper(block, preserve_rng_state=False),
            )
        logger.info("Applied full activation checkpointing to the model")
    else:
        logger.info(
            "Activation checkpointing is off: LingBot-VA supports FullAC only, got "
            f"{type(ac_config).__qualname__}"
        )

    model.parallelize(parallel_dims)
    annotate_replicated_parameters(model, parallel_dims)

    if compile_config.enable and "model" in compile_config.components:
        for block in model.blocks:
            block.compile(backend=compile_config.backend, fullgraph=True)
        logger.info("Compiling each transformer block with torch.compile")

    # Applied on a single device too: FSDP's mixed-precision policy is what
    # runs the forward pass in bfloat16 over float32 master weights.
    dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallel_dims)
    param_dtype = TORCH_DTYPE_MAP[training.mixed_precision_param]
    reduce_dtype = TORCH_DTYPE_MAP[training.mixed_precision_reduce]
    if getattr(parallelism, "use_simple_fsdp", False):
        dp_mode = "hybrid_shard" if parallel_dims.dp_replicate_enabled else "fully_shard"
        model = simple_fsdp_data_parallel(
            model,
            dp_mesh,
            mode=dp_mode,
            mp_policy=SimpleFSDPMixedPrecisionPolicy(
                param_dtype=param_dtype, reduce_dtype=reduce_dtype
            ),
        )
        logger.info(f"Applied SimpleFSDP ({dp_mode}) to the model")
        return model

    fsdp_config: dict[str, Any] = {
        "mesh": dp_mesh,
        "mp_policy": MixedPrecisionPolicy(
            param_dtype=param_dtype, reduce_dtype=reduce_dtype
        ),
    }
    if dp_mesh_dims is not None:
        fsdp_config["dp_mesh_dims"] = dp_mesh_dims
    # FSDP shards along dim 0 by default. The [1, n, dim] scale_shift_table
    # parameters would leave all ranks but one with an empty shard, which the
    # fused optimizer step on TPU rejects ("Donation requested for invalid
    # buffer"), so shard those along their last dimension instead.
    num_ranks = dp_mesh.size()
    fsdp_config["shard_placement_fn"] = (
        lambda param: Shard(param.ndim - 1) if param.shape[0] < num_ranks else None
    )
    if training.enable_cpu_offload:
        fsdp_config["offload_policy"] = CPUOffloadPolicy()
    for block in model.blocks:
        fully_shard(block, **fsdp_config)
    fully_shard(model, **fsdp_config)
    enable_fsdp_symm_mem(model, parallelism.fsdp_symm_mem_scope)
    disable_fsdp_gradient_division(model)
    logger.info("Applied fully_shard to the model")
    return model
