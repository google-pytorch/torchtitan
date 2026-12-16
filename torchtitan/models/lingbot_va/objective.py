# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The LingBot-VA denoising objective, shared by training and evaluation."""

from dataclasses import dataclass

import torch
from torch import nn, Tensor

from torchtitan.models.lingbot_va.flow_matching import (
    add_noise,
    FlowMatchSchedule,
    frame_weighted_mse,
    unpatchify,
)
from torchtitan.models.lingbot_va.mask import build_attention_masks
from torchtitan.models.lingbot_va.model import TEXT_TOKENS_PER_SAMPLE


@dataclass
class NoisedBatch:
    """Model inputs and loss targets of one batch, all on the model's device."""

    model_inputs: tuple[Tensor | None, ...]
    latent_shape: tuple[int, ...]
    action_shape: tuple[int, ...]
    latent_target: Tensor
    latent_weights: Tensor
    action_target: Tensor
    action_weights: Tensor
    actions_mask: Tensor
    frame_valid: Tensor  # [B, F] bool, False for padded frames


def prepare_batch(
    batch: dict[str, Tensor],
    *,
    patch_size: tuple[int, int, int],
    latent_schedule: FlowMatchSchedule,
    action_schedule: FlowMatchSchedule,
    noisy_cond_prob: float,
    chunk_size: Tensor | int,
    window_size: Tensor | int,
    generator: torch.Generator | None,
    device: torch.device,
) -> NoisedBatch:
    """Noises a batch and builds its attention masks.

    ``batch["num_frames"]`` holds each sample's number of real latent frames;
    frames past it are padding, which no real token attends and which carries
    no loss.
    """
    latents = batch["latents"].to(device)
    actions = batch["actions"].to(device)
    actions_mask = batch["actions_mask"].to(device)
    text_emb = batch["text_emb"].to(device)
    num_real_frames = int(batch["num_frames"].max())
    num_frames = batch["num_frames"].to(device)

    with torch.no_grad():
        video = add_noise(
            latents,
            latent_schedule,
            noisy_cond_prob=noisy_cond_prob,
            mask=None,
            generator=generator,
            num_real_frames=num_real_frames,
        )
        action = add_noise(
            actions,
            action_schedule,
            noisy_cond_prob=0.0,
            mask=actions_mask,
            generator=generator,
            num_real_frames=num_real_frames,
        )
        self_attn_mask, cross_attn_mask = build_attention_masks(
            latents.shape,
            actions.shape,
            patch_size,
            chunk_size=chunk_size,
            window_size=window_size,
            text_tokens_per_sample=TEXT_TOKENS_PER_SAMPLE,
            num_valid_frames=num_frames,
            device=device,
        )
        frame_valid = (
            torch.arange(latents.shape[2], device=device)[None, :] < num_frames[:, None]
        )
    return NoisedBatch(
        model_inputs=(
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
        ),
        latent_shape=tuple(latents.shape),
        action_shape=tuple(actions.shape),
        latent_target=video.target,
        latent_weights=video.weights,
        action_target=action.target,
        action_weights=action.weights,
        actions_mask=actions_mask,
        frame_valid=frame_valid,
    )


def denoising_losses(
    model: nn.Module, noised: NoisedBatch, patch_size: tuple[int, int, int]
) -> tuple[Tensor, Tensor]:
    """Runs the model on a prepared batch and returns (video, action) losses."""
    latent_pred, action_pred = model(*noised.model_inputs)
    latent_loss = frame_weighted_mse(
        unpatchify(latent_pred, noised.latent_shape, patch_size),
        noised.latent_target,
        noised.latent_weights,
        mask=None,
        frame_valid=noised.frame_valid,
    )
    # [B, tokens, action_dim] -> [B, action_dim, F, N, 1]
    _, _, num_frames, per_frame, last = noised.action_shape
    action_pred = action_pred.unflatten(1, (num_frames, per_frame, last)).permute(
        0, 4, 1, 2, 3
    )
    action_loss = frame_weighted_mse(
        action_pred,
        noised.action_target,
        noised.action_weights,
        mask=noised.actions_mask,
        frame_valid=noised.frame_valid,
    )
    return latent_loss, action_loss
