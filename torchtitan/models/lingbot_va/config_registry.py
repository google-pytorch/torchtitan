# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.loss import MSELoss
from torchtitan.components.optimizer import default_adamw, LRSchedulersContainer
from torchtitan.config import ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.experiments.tpu.tpu_job_config import TPUConfig
from torchtitan.models.lingbot_va.datasets import (
    LatentDataLoader,
    RandomLatentDataLoader,
)
from torchtitan.models.lingbot_va.trainer import LingBotVAConfig, LingBotVATrainer
from torchtitan.observability.metrics import MetricsProcessor

from . import model_registry

# Nominal tokens per sample, used for FLOP accounting and to size the trainer's
# token budget at one sample per pass. A 139-frame RoboTwin episode is 2448
# tokens: 9 latent frames x (120 video + 16 action tokens), noisy and clean.
_NOMINAL_SEQ_LEN = 2448


def lingbot_va_debugmodel() -> LingBotVATrainer.Config:
    """Tiny model on random data; runs anywhere with no assets."""
    return LingBotVATrainer.Config(
        loss=MSELoss.Config(),
        tpu_config=TPUConfig(eager_mode="DEFER_AND_FUSE"),
        metrics=MetricsProcessor.Config(log_freq=1),
        model_spec=model_registry("debug", seq_len=_NOMINAL_SEQ_LEN),
        optimizer=default_adamw(lr=1e-4),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=2, decay_ratio=0.0),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=_NOMINAL_SEQ_LEN,
            max_context_length=_NOMINAL_SEQ_LEN,
            max_norm=2.0,
            steps=10,
            disable_cuda_graphs=True,
        ),
        dataloader=RandomLatentDataLoader.Config(),
        # SimpleFSDP is the data-parallel path the TPU recipes use.
        parallelism=ParallelismConfig(use_simple_fsdp=True),
        activation_checkpoint=FullAC.Config(),
        checkpoint=CheckpointManager.Config(enable=False),
    )


def lingbot_va_robotwin() -> LingBotVATrainer.Config:
    """Post-training on RoboTwin: the reference's ``robotwin_train`` recipe.

    Expects ``robbyant/lingbot-va-base`` under ``assets/hf/lingbot-va-base`` and
    ``robbyant/robotwin-clean-and-aug-lerobot`` under
    ``assets/hf/robotwin-clean-and-aug-lerobot``; override
    ``--checkpoint.initial_load_path`` and ``--dataloader.dataset_path``
    otherwise.

    The reference runs one sample per GPU per pass and recommends a global
    batch of 32 to 64, reached with
    ``--lingbot_va.gradient_accumulation_steps``.
    """
    # The checkpointer requires an absolute path (or a remote URI).
    transformer_path = os.path.abspath("assets/hf/lingbot-va-base/transformer")
    return LingBotVATrainer.Config(
        hf_assets_path=transformer_path,
        loss=MSELoss.Config(),
        tpu_config=TPUConfig(eager_mode="DEFER_AND_FUSE"),
        metrics=MetricsProcessor.Config(log_freq=10),
        model_spec=model_registry("base", seq_len=_NOMINAL_SEQ_LEN),
        optimizer=default_adamw(lr=1e-5),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=10, decay_ratio=0.0),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=_NOMINAL_SEQ_LEN,
            max_context_length=_NOMINAL_SEQ_LEN,
            max_norm=2.0,
            steps=50000,
            disable_cuda_graphs=True,
        ),
        dataloader=LatentDataLoader.Config(
            dataset_path="assets/hf/robotwin-clean-and-aug-lerobot",
        ),
        lingbot_va=LingBotVAConfig(),
        # SimpleFSDP is the data-parallel path the TPU recipes use.
        parallelism=ParallelismConfig(use_simple_fsdp=True),
        activation_checkpoint=FullAC.Config(),
        checkpoint=CheckpointManager.Config(
            enable=True,
            initial_load_path=transformer_path,
            initial_load_in_hf=True,
            initial_load_model_only=True,
            interval=1000,
        ),
    )
