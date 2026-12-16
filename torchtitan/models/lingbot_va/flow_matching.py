# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Flow-matching noise schedule, input preparation and loss for LingBot-VA.

Ports the training-time parts of ``wan_va/utils/scheduler.py`` and of
``Trainer._add_noise`` / ``Trainer.compute_loss`` in ``wan_va/train.py``.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

NUM_TRAIN_TIMESTEPS = 1000


class FlowMatchSchedule:
    """Shifted sigma table and per-timestep loss weights used for training."""

    def __init__(self, shift: float, num_timesteps: int = NUM_TRAIN_TIMESTEPS):
        sigmas = torch.linspace(1.0, 0.0, num_timesteps + 1)[:-1]
        self.sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        self.timesteps = self.sigmas * num_timesteps
        weights = torch.exp(
            -2 * ((self.timesteps - num_timesteps / 2) / num_timesteps) ** 2
        )
        weights = weights - weights.min()
        self.weights = weights * (num_timesteps / weights.sum())
        self.num_timesteps = num_timesteps

    def to(self, device: torch.device) -> "FlowMatchSchedule":
        self.sigmas = self.sigmas.to(device)
        self.timesteps = self.timesteps.to(device)
        self.weights = self.weights.to(device)
        return self


def sample_timestep_ids(
    num: int,
    num_timesteps: int,
    generator: torch.Generator | None,
    low: float = 0.0,
    high: float = 1.0,
) -> Tensor:
    """Uniform indices into the sigma table from its ``[low, high)`` fraction."""
    u = torch.rand(num, generator=generator) * (high - low) + low
    return (u * num_timesteps).clamp(min=0, max=num_timesteps - 1).to(torch.int64)


@dataclass
class NoisedGroup:
    """One token group (video or actions) prepared for a training step."""

    noisy: Tensor  # [B, C, F, H, W] input to denoise
    cond: Tensor  # [B, C, F, H, W] clean (or lightly noised) context copy
    target: Tensor  # [B, C, F, H, W] velocity target, noise - data
    timesteps: Tensor  # [B, F] timesteps of ``noisy``
    cond_timesteps: Tensor  # [B, F] timesteps of ``cond``
    weights: Tensor  # [B, F] loss weight of each frame


def add_noise(
    data: Tensor,
    schedule: FlowMatchSchedule,
    *,
    noisy_cond_prob: float,
    mask: Tensor | None,
    generator: torch.Generator | None,
    num_real_frames: int | None = None,
) -> NoisedGroup:
    """Noises ``data`` with an independent timestep per latent frame.

    Timesteps are shared across the batch, as in the reference. With
    probability ``noisy_cond_prob`` the context copy is itself noised with a
    timestep drawn from the low-noise half of the schedule.

    Random numbers are drawn on the host from ``generator`` so that a run is
    reproducible independently of the accelerator.

    Frames at or past ``num_real_frames`` are padding: nothing is drawn for
    them and every output is zero there, so the random numbers a sample gets
    do not depend on how far it was padded.
    """
    padded_frames = data.shape[2]
    if num_real_frames is not None and num_real_frames < padded_frames:
        data = data[:, :, :num_real_frames]
        mask = mask[:, :, :num_real_frames] if mask is not None else None
    B, _, num_frames, _, _ = data.shape
    device = data.device

    def frame_view(values: Tensor) -> Tensor:
        return values.to(device=device, dtype=data.dtype).view(1, 1, num_frames, 1, 1)

    def randn() -> Tensor:
        return torch.randn(data.shape, generator=generator, dtype=data.dtype).to(device)

    ids = sample_timestep_ids(num_frames, schedule.num_timesteps, generator).to(device)
    noise = randn()
    sigma = frame_view(schedule.sigmas[ids])
    noisy = (1 - sigma) * data + sigma * noise
    target = noise - data
    timesteps = schedule.timesteps[ids]

    cond = data
    cond_timesteps = torch.zeros_like(timesteps)
    if torch.rand(1, generator=generator).item() < noisy_cond_prob:
        cond_ids = sample_timestep_ids(
            num_frames, schedule.num_timesteps, generator, low=0.5, high=1.0
        ).to(device)
        cond_sigma = frame_view(schedule.sigmas[cond_ids])
        cond = (1 - cond_sigma) * data + cond_sigma * randn()
        cond_timesteps = schedule.timesteps[cond_ids]

    if mask is not None:
        mask = mask.to(data.dtype)
        noisy, target, cond = noisy * mask, target * mask, cond * mask

    def pad_frames(x: Tensor, dim: int) -> Tensor:
        if padded_frames == num_frames:
            return x
        shape = list(x.shape)
        shape[dim] = padded_frames - num_frames
        return torch.cat([x, x.new_zeros(shape)], dim=dim)

    return NoisedGroup(
        noisy=pad_frames(noisy, 2),
        cond=pad_frames(cond, 2),
        target=pad_frames(target, 2),
        timesteps=pad_frames(timesteps[None].repeat(B, 1), 1),
        cond_timesteps=pad_frames(cond_timesteps[None].repeat(B, 1), 1),
        weights=pad_frames(schedule.weights[ids][None].repeat(B, 1), 1),
    )


def unpatchify(
    tokens_BNP: Tensor, latent_shape: tuple[int, ...], patch_size: tuple[int, int, int]
) -> Tensor:
    """``[B, tokens, prod(patch) * C]`` back to ``[B, C, F, H, W]``."""
    p_f, p_h, p_w = patch_size
    B, _, num_frames, height, width = latent_shape
    x = tokens_BNP.reshape(
        B, num_frames // p_f, height // p_h, width // p_w, p_f, p_h, p_w, -1
    )
    x = x.permute(0, 7, 1, 4, 2, 5, 3, 6)
    return x.reshape(B, -1, num_frames, height, width)


def frame_weighted_mse(
    pred: Tensor,
    target: Tensor,
    weights_BF: Tensor,
    mask: Tensor | None,
    frame_valid: Tensor | None = None,
) -> Tensor:
    """Mean over frames of the per-frame (optionally masked) mean squared error.

    Args:
        pred, target: ``[B, C, F, H, W]``.
        weights_BF: ``[B, F]`` loss weight of each frame.
        mask: ``[B, C, F, H, W]`` validity mask, or None for all valid.
        frame_valid: ``[B, F]`` bool; False frames (padding) are left out of
            the mean. None means every frame counts.
    """
    loss = F.mse_loss(pred.float(), target.float(), reduction="none")
    loss = loss * weights_BF[:, None, :, None, None]
    if mask is None:
        count = torch.ones_like(loss)
    else:
        count = mask.float()
        loss = loss * count
    per_frame = loss.sum(dim=(1, 3, 4)) / (count.sum(dim=(1, 3, 4)) + 1e-6)
    if frame_valid is None:
        return per_frame.mean()
    frame_valid = frame_valid.to(per_frame.dtype)
    return (per_frame * frame_valid).sum() / frame_valid.sum()
