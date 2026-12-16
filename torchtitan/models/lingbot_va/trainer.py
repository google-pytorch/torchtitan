# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Full-parameter supervised fine-tuning of LingBot-VA.

Ports the training step of ``wan_va/train.py`` from
https://github.com/Robbyant/lingbot-va: joint flow matching on video latents
and actions, with the VAE and text-encoder outputs read from a cache.
"""

import logging
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import spmd_types as spmd
import torch

from torchtitan.components.data.loader import DataloaderExhaustedError
from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.distributed import utils as dist_utils
from torchtitan.experiments.tpu.tpu_job_config import TPUTrainerConfig
from torchtitan.models.lingbot_va.flow_matching import (
    add_noise,
    FlowMatchSchedule,
    frame_weighted_mse,
    unpatchify,
)
from torchtitan.models.lingbot_va.mask import build_attention_masks
from torchtitan.models.lingbot_va.model import LingBotVAModel, TEXT_TOKENS_PER_SAMPLE
from torchtitan.trainer import Trainer

logger = logging.getLogger(__name__)


@dataclass(kw_only=True, slots=True)
class LingBotVAConfig:
    """Flow-matching hyperparameters; defaults are the reference's RoboTwin recipe."""

    snr_shift: float = 5.0
    """Sigma-schedule shift for video latents."""
    action_snr_shift: float = 1.0
    """Sigma-schedule shift for actions."""
    noisy_cond_prob: float = 0.5
    """Probability of lightly noising the clean video context of a step."""
    min_chunk_size: int = 1
    max_chunk_size: int = 4
    """Range (inclusive) of the latent frames per causal block, drawn per step."""
    min_window_size: int = 4
    max_window_size: int = 64
    """Range (inclusive) of the attention window in blocks, drawn per step."""
    gradient_accumulation_steps: int = 1
    """Samples each rank processes per optimizer step (one sample per pass)."""
    noise_seed: int = 0
    """Seed of the host generator that draws timesteps, noise and mask sizes."""


def sequence_length(batch: dict[str, torch.Tensor], patch_size: tuple[int, int, int]) -> int:
    """Tokens the model processes for a batch: noisy and clean video and actions."""
    B, _, num_frames, height, width = batch["latents"].shape
    video = (num_frames // patch_size[0]) * (height // patch_size[1]) * (width // patch_size[2])
    actions = batch["actions"].shape[2] * batch["actions"].shape[3] * batch["actions"].shape[4]
    return 2 * B * (video + actions)


class NoTokenizer(BaseTokenizer):
    """Placeholder: text is read as cached text-encoder embeddings, never tokenized."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseTokenizer.Config):
        pass

    def __init__(self, config: Config, *, tokenizer_path: str = "", **kwargs):
        del config, tokenizer_path, kwargs
        super().__init__()

    def encode(self, *args, **kwargs) -> list[int]:
        raise NotImplementedError("LingBot-VA trains on cached text embeddings.")

    def decode(self, *args, **kwargs) -> str:
        raise NotImplementedError("LingBot-VA trains on cached text embeddings.")

    def get_vocab_size(self) -> int:
        return 0


class LingBotVATrainer(Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(TPUTrainerConfig):
        # hf_assets_path holds the transformer checkpoint, not tokenizer files.
        tokenizer: NoTokenizer.Config = (  # pyrefly: ignore [bad-override]
            field(default_factory=NoTokenizer.Config)
        )
        lingbot_va: LingBotVAConfig = field(default_factory=LingBotVAConfig)

    def __init__(self, config: Config):
        assert config.model_spec is not None
        model_config = config.model_spec.model
        assert isinstance(model_config, LingBotVAModel.Config)
        super().__init__(config)

        # Each data-parallel rank denoises different samples, so it needs its
        # own random stream.
        dist_utils.set_determinism(
            self.parallel_dims,
            self.device,
            config.debug,
            distinct_seed_mesh_dims=["dp_shard", "dp_replicate"],
        )
        if self.parallel_dims.dp_enabled:
            batch_mesh = self.parallel_dims.get_mesh("batch")
            self.dp_degree, dp_rank = batch_mesh.size(), batch_mesh.get_local_rank()
        else:
            self.dp_degree, dp_rank = 1, 0
        # Timesteps, noise and mask sizes are drawn on the host so that a run
        # is reproducible across accelerators.
        self.noise_generator = torch.Generator().manual_seed(
            config.lingbot_va.noise_seed + 1_000_003 * dp_rank
        )
        self.patch_size = tuple(model_config.patch_size)
        self.latent_schedule = FlowMatchSchedule(config.lingbot_va.snr_shift)
        self.action_schedule = FlowMatchSchedule(config.lingbot_va.action_snr_shift)
        self.latent_schedule.to(self.device)
        self.action_schedule.to(self.device)

    def batch_generator(
        self, data_iterable: Iterable[dict[str, Any]]
    ) -> Iterator[dict[str, Any]]:
        """Counts transformer tokens, which vary with the clip length."""
        data_iterator = iter(data_iterable)
        while True:
            data_load_start = time.perf_counter()
            try:
                batch = next(data_iterator)
            except StopIteration as ex:
                raise DataloaderExhaustedError() from ex
            ntokens = sequence_length(batch, self.patch_size)
            self.ntokens_seen += ntokens
            self.metrics_processor.ntokens_since_last_log += ntokens
            self.metrics_processor.data_loading_times.append(
                time.perf_counter() - data_load_start
            )
            yield batch

    def _randint(self, low: int, high: int) -> torch.Tensor:
        """0-dim device tensor drawn uniformly from ``[low, high]``."""
        return torch.randint(low, high + 1, (), generator=self.noise_generator).to(
            self.device
        )

    def compute_losses(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Noises one batch, runs the model and returns (video, action) losses."""
        cfg = self.config.lingbot_va
        latents = batch["latents"].to(self.device)
        actions = batch["actions"].to(self.device)
        actions_mask = batch["actions_mask"].to(self.device)
        text_emb = batch["text_emb"].to(self.device)

        with torch.no_grad():
            video = add_noise(
                latents,
                self.latent_schedule,
                noisy_cond_prob=cfg.noisy_cond_prob,
                mask=None,
                generator=self.noise_generator,
            )
            action = add_noise(
                actions,
                self.action_schedule,
                noisy_cond_prob=0.0,
                mask=actions_mask,
                generator=self.noise_generator,
            )
            self_attn_mask, cross_attn_mask = build_attention_masks(
                latents.shape,
                actions.shape,
                self.patch_size,
                chunk_size=self._randint(cfg.min_chunk_size, cfg.max_chunk_size),
                window_size=self._randint(cfg.min_window_size, cfg.max_window_size),
                text_tokens_per_sample=TEXT_TOKENS_PER_SAMPLE,
                device=self.device,
            )

        model = self.model_parts[0]
        with self.train_context():
            latent_pred, action_pred = model(
                video.noisy,
                video.cond,
                action.noisy,
                action.cond,
                text_emb,
                video.timesteps,
                video.cond_timesteps,
                action.timesteps,
                action.cond_timesteps,
                self_attn_mask,
                cross_attn_mask,
            )
            latent_loss = frame_weighted_mse(
                unpatchify(latent_pred, latents.shape, self.patch_size),
                video.target,
                video.weights,
                mask=None,
            )
            # [B, tokens, action_dim] -> [B, action_dim, F, N, 1]
            action_pred = action_pred.unflatten(
                1, (actions.shape[2], actions.shape[3], actions.shape[4])
            ).permute(0, 4, 1, 2, 3)
            action_loss = frame_weighted_mse(
                action_pred, action.target, action.weights, mask=actions_mask
            )
        return latent_loss, action_loss

    def train_step(self, data_iterator: Iterator[dict[str, Any]]):
        self.optimizers.zero_grad()
        lr = self.lr_schedulers.schedulers[0].get_last_lr()[0]
        parallel_dims = self.parallel_dims
        accumulation = self.config.lingbot_va.gradient_accumulation_steps

        latent_losses, action_losses = [], []
        for _ in range(accumulation):
            batch = next(data_iterator)
            latent, action = self.compute_losses(batch)
            # Ranks sum their gradients (FSDP's division is disabled), so the
            # loss carries the 1 / (ranks * accumulation) of the global mean.
            loss = (latent + action) / (accumulation * self.dp_degree)
            with spmd.no_typecheck():
                loss.backward()
            latent_losses.append(latent.detach())
            action_losses.append(action.detach())
        latent_loss = torch.stack(latent_losses).mean()
        action_loss = torch.stack(action_losses).mean()

        grad_norm = dist_utils.clip_grad_norm_(
            [p for m in self.model_parts for p in m.parameters()],
            self.config.training.max_norm,
            foreach=True,
            pp_mesh=parallel_dims.get_optional_mesh("pp"),
            ep_enabled=parallel_dims.ep_enabled,
        )
        self.checkpointer.maybe_wait_for_staging()
        self.optimizers.step()
        self.lr_schedulers.step()

        if not self.metrics_processor.should_log(self.step):
            return

        total_loss = latent_loss + action_loss
        if parallel_dims.dp_cp_enabled:
            loss_mesh = parallel_dims.get_optional_mesh("loss")
            global_avg_loss = dist_utils.dist_mean(total_loss, loss_mesh)
            global_max_loss = dist_utils.dist_max(total_loss, loss_mesh)
            global_latent_loss = dist_utils.dist_mean(latent_loss, loss_mesh)
            global_action_loss = dist_utils.dist_mean(action_loss, loss_mesh)
            global_ntokens_seen = dist_utils.dist_sum(
                torch.tensor(self.ntokens_seen, dtype=torch.int64, device=self.device),
                loss_mesh,
            )
        else:
            global_avg_loss = global_max_loss = float(total_loss.item())
            global_latent_loss = float(latent_loss.item())
            global_action_loss = float(action_loss.item())
            global_ntokens_seen = self.ntokens_seen

        self.metrics_processor.log(
            self.step,
            global_avg_loss,
            global_max_loss,
            float(grad_norm.item()),
            extra_metrics={
                "video_loss": global_latent_loss,
                "action_loss": global_action_loss,
                "n_tokens_seen": global_ntokens_seen,
                "lr": lr,
            },
        )
