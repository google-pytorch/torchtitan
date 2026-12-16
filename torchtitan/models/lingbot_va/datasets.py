# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dataloaders for LingBot-VA post-training.

``LatentDataLoader`` reads the format of the public
``robbyant/robotwin-clean-and-aug-lerobot`` dataset: LeRobot v2.1 episodes
whose video latents and text embeddings were precomputed with the frozen
Wan2.2 VAE and text encoder. It ports
``wan_va/dataset/lerobot_latent_dataset.py`` without the ``lerobot``
dependency, reading the metadata, latent and parquet files directly.

Every batch holds one sample, because samples differ in length:

- ``latents``: ``[1, C, F, H, W]`` video latents (bfloat16 on disk).
- ``text_emb``: ``[1, T, text_dim]`` text-encoder output.
- ``actions``: ``[1, action_dim, F, actions_per_frame, 1]`` float32.
- ``actions_mask``: same shape as ``actions``, True for valid channels.
- ``num_frames``: ``[1]`` int64, the number of real latent frames. With
  ``frame_buckets`` set, a sample is zero-padded along ``F`` to the smallest
  bucket that holds it (or cut to the largest), so that only a few distinct
  shapes reach the accelerator.
"""

import json
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from torchtitan.components.data.loader import BaseDataLoader

# Latent frames are 4x temporally compressed and each carries this many
# actions per source-frame stride.
_TEMPORAL_COMPRESSION = 4


@dataclass(kw_only=True, slots=True)
class RobotDataConfig:
    """Embodiment-specific layout of the cached dataset."""

    env_type: str = "robotwin_tshape"
    obs_cam_keys: list[str] = field(
        default_factory=lambda: [
            "observation.images.cam_high",
            "observation.images.cam_left_wrist",
            "observation.images.cam_right_wrist",
        ]
    )
    action_dim: int = 30
    used_action_channel_ids: list[int] = field(
        default_factory=lambda: [*range(0, 7), 28, *range(7, 14), 29]
    )
    """Model action channel that each dataset action channel is written to."""
    q01: list[float] = field(default_factory=list)
    q99: list[float] = field(default_factory=list)
    """Per model channel 1st / 99th percentiles used to normalize actions."""
    cfg_prob: float = 0.1
    """Probability of replacing the text embedding with the empty prompt's."""


def robotwin_data_config() -> RobotDataConfig:
    """Values of ``va_robotwin_cfg`` / ``va_robotwin_train_cfg`` in the reference."""
    return RobotDataConfig(
        q01=[
            -0.06172713458538055, -3.6716461181640625e-05, -0.08783501386642456,
            -1, -1, -1, -1, -0.3547105032205582, -1.3113021850585938e-06,
            -0.11975435614585876, -1, -1, -1, -1,
        ] + [0.0] * 16,
        q99=[
            0.3462600058317184, 0.39966784834861746, 0.14745532035827624, 1, 1, 1,
            1, 0.034201726913452024, 0.39142737388610793, 0.1792279863357542, 1, 1,
            1, 1,
        ] + [0.0] * 14 + [1.0, 1.0],
    )  # fmt: skip


def relative_pose(pose: np.ndarray) -> np.ndarray:
    """Expresses ``[N, 7]`` (xyz, xyzw quaternion) poses relative to the first."""
    from scipy.spatial.transform import Rotation  # pylint: disable=g-import-not-at-top

    rot = Rotation.from_quat(pose[:, 3:7])
    first_rot = Rotation.from_quat(np.tile(pose[:1, 3:7], (pose.shape[0], 1)))
    relative_trans = pose[:, :3] - pose[0:1, :3]
    relative_quat = (first_rot.inv() * rot).as_quat()
    return np.concatenate([relative_trans, relative_quat], axis=1)


def process_actions(
    action: np.ndarray, latent_frame_ids: list[int], start_frame: int, cfg: RobotDataConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aligns raw per-frame actions to latent frames and normalizes them.

    Args:
        action: ``[frames, dataset_action_dim]`` actions of the segment.
        latent_frame_ids: source-frame index of each encoded video frame.
        start_frame: first source frame of the segment.
        cfg: embodiment layout.

    Returns:
        ``[action_dim, F, actions_per_frame, 1]`` float32 actions and the bool
        validity mask of the same shape.
    """
    act_shift = int(latent_frame_ids[0] - start_frame)
    frame_stride = int(latent_frame_ids[1] - latent_frame_ids[0])
    # float32 in, as stored: the reference subtracts translations in float32.
    action = np.asarray(action, dtype=np.float32)[act_shift:]
    if cfg.env_type == "robotwin_tshape":
        left = relative_pose(action[:, :7])
        right = relative_pose(action[:, 8:15])
        action = np.concatenate([left, action[:, 7:8], right, action[:, 15:16]], axis=1)
    actions_per_frame = frame_stride * _TEMPORAL_COMPRESSION
    # The first latent frame encodes a single video frame; it gets zero actions.
    action = np.pad(action, ((actions_per_frame, 0), (0, 0)))

    num_latent_frames = (len(latent_frame_ids) - 1) // _TEMPORAL_COMPRESSION + 1
    required = num_latent_frames * actions_per_frame
    action = action[:required]
    if action.shape[0] != required:
        raise ValueError(
            f"Segment has {action.shape[0]} action rows, needs {required}."
        )
    mask = np.ones_like(action, dtype=bool)

    # Scatter dataset channels into the model's channels; unused model
    # channels read the appended zero column.
    inverse = [len(cfg.used_action_channel_ids)] * cfg.action_dim
    for src, dst in enumerate(cfg.used_action_channel_ids):
        inverse[dst] = src
    action = np.pad(action, ((0, 0), (0, 1)))[:, inverse]
    mask = np.pad(mask, ((0, 0), (0, 1)))[:, inverse]

    q01 = np.asarray(cfg.q01, dtype=np.float64)[None]
    q99 = np.asarray(cfg.q99, dtype=np.float64)[None]
    action = (action - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
    action = np.clip(action, -1.5, 1.5) * mask

    def to_cfn1(x: np.ndarray) -> np.ndarray:
        x = x.reshape(num_latent_frames, actions_per_frame, cfg.action_dim)
        return np.ascontiguousarray(x.transpose(2, 0, 1))[..., None]

    return (
        torch.from_numpy(to_cfn1(action)).float(),
        torch.from_numpy(to_cfn1(mask)).bool(),
    )


def assemble_latents(per_camera: list[dict[str, Any]], env_type: str) -> torch.Tensor:
    """Tiles the per-camera latents into one ``[C, F, H, W]`` canvas."""
    grids = [
        cam["latent"].reshape(
            cam["latent_num_frames"], cam["latent_height"], cam["latent_width"], -1
        )
        for cam in per_camera
    ]
    if env_type == "robotwin_tshape":
        # Wrist cameras side by side on top, the head camera below.
        wrists = torch.cat(grids[1:], dim=2)
        canvas = torch.cat([wrists, grids[0]], dim=1)
    else:
        canvas = torch.cat(grids, dim=2)
    return canvas.permute(3, 0, 1, 2)


def pad_to_bucket(
    sample: dict[str, torch.Tensor], frame_buckets: list[int]
) -> dict[str, torch.Tensor]:
    """Pads (or cuts) a sample along latent frames and records its real length.

    The sample is zero-padded to the smallest bucket that holds it. One longer
    than the largest bucket is cut to it, dropping its last frames.
    """
    num_frames = sample["latents"].shape[1]
    target = num_frames
    if frame_buckets:
        fitting = [b for b in sorted(frame_buckets) if b >= num_frames]
        target = fitting[0] if fitting else max(frame_buckets)
    out = dict(sample)
    for key in ("latents", "actions", "actions_mask"):
        value = sample[key][:, :target]
        if target > num_frames:
            pad = value.new_zeros((value.shape[0], target - num_frames, *value.shape[2:]))
            value = torch.cat([value, pad], dim=1)
        out[key] = value
    out["num_frames"] = torch.tensor(min(num_frames, target), dtype=torch.int64)
    return out


class LatentEpisodeDataset:
    """All (episode, action segment) pairs with cached latents under one root."""

    def __init__(
        self,
        dataset_path: str,
        cfg: RobotDataConfig,
        empty_emb: torch.Tensor,
        *,
        holdout_every: int = 0,
        split: str = "train",
    ):
        """Args:
        holdout_every: if positive, every ``holdout_every``-th segment (in
            sorted order) is held out: ``split="eval"`` keeps only those and
            ``split="train"`` drops them. 0 keeps everything.
        """
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        self.cfg = cfg
        self.empty_emb = empty_emb
        # (repo root, chunk size, episode index, start frame, end frame)
        self.segments: list[tuple[str, int, int, int, int]] = []
        for repo, dirs, _ in os.walk(dataset_path):
            dirs.sort()
            meta = os.path.join(repo, "meta")
            if not os.path.exists(os.path.join(meta, "info.json")):
                continue
            dirs[:] = []  # A repo's own subdirectories hold no further repos.
            with open(os.path.join(meta, "info.json")) as f:
                chunk_size = json.load(f)["chunks_size"]
            with open(os.path.join(meta, "episodes.jsonl")) as f:
                episodes = [json.loads(line) for line in f if line.strip()]
            for episode in episodes:
                for segment in episode["action_config"]:
                    item = (
                        repo,
                        chunk_size,
                        episode["episode_index"],
                        segment["start_frame"],
                        segment["end_frame"],
                    )
                    if all(os.path.exists(p) for p in self._latent_paths(item)):
                        self.segments.append(item)
        if holdout_every > 0:
            self.segments = [
                item
                for position, item in enumerate(self.segments)
                if (position % holdout_every == 0) == (split == "eval")
            ]
        if not self.segments:
            raise ValueError(f"No segments with cached latents under {dataset_path}")

    def _latent_paths(self, item: tuple[str, int, int, int, int]) -> list[str]:
        repo, chunk_size, episode, start, end = item
        chunk = f"chunk-{episode // chunk_size:03d}"
        return [
            os.path.join(
                repo, "latents", chunk, key, f"episode_{episode:06d}_{start}_{end}.pth"
            )
            for key in self.cfg.obs_cam_keys
        ]

    def __len__(self) -> int:
        return len(self.segments)

    def load(
        self, index: int, rng: np.random.Generator | None
    ) -> dict[str, torch.Tensor]:
        """Loads one segment. ``rng`` drives prompt dropout; None disables it."""
        import pyarrow.parquet as pq  # pylint: disable=g-import-not-at-top

        item = self.segments[index]
        repo, chunk_size, episode, start, end = item
        cameras = [
            torch.load(path, map_location="cpu", weights_only=False)
            for path in self._latent_paths(item)
        ]
        text_emb = cameras[0]["text_emb"]
        if rng is not None and rng.random() < self.cfg.cfg_prob:
            text_emb = self.empty_emb

        parquet = os.path.join(
            repo, "data", f"chunk-{episode // chunk_size:03d}", f"episode_{episode:06d}.parquet"
        )
        action = np.stack(
            pq.read_table(parquet, columns=["action"]).column("action").to_numpy(
                zero_copy_only=False
            )
        )[start:end]
        actions, actions_mask = process_actions(
            action, cameras[0]["frame_ids"], start, self.cfg
        )
        return {
            "latents": assemble_latents(cameras, self.cfg.env_type),
            "text_emb": text_emb,
            "actions": actions,
            "actions_mask": actions_mask,
        }


class LatentDataLoader(BaseDataLoader):
    """Shuffled, rank-sharded, endlessly repeating loader of single samples."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        dataset_path: str = ""
        """Directory holding one or more LeRobot repos with cached latents."""
        empty_emb_path: str = ""
        """Empty-prompt embedding; defaults to ``<dataset_path>/empty_emb.pt``."""
        robot: RobotDataConfig = field(default_factory=robotwin_data_config)
        seed: int = 42
        shuffle: bool = True
        num_workers: int = 8
        prefetch: int = 16
        frame_buckets: list[int] = field(default_factory=list)
        """Latent-frame counts to pad samples to; empty keeps native lengths."""
        holdout_every: int = 0
        """If positive, every n-th segment is held out of training for evaluation."""

    def __init__(self, config: Config, *, dp_world_size: int = 1, dp_rank: int = 0, **kwargs):
        del kwargs
        self.config = config
        self.dp_world_size = dp_world_size
        self.dp_rank = dp_rank
        empty_emb_path = config.empty_emb_path or os.path.join(
            config.dataset_path, "empty_emb.pt"
        )
        empty_emb = torch.load(empty_emb_path, map_location="cpu", weights_only=False)
        self.dataset = LatentEpisodeDataset(
            config.dataset_path,
            config.robot,
            empty_emb,
            holdout_every=config.holdout_every,
            split="train",
        )
        self._epoch = 0
        self._position = 0
        self._pool = ThreadPoolExecutor(max_workers=config.num_workers)

    def _rank_indices(self, epoch: int) -> np.ndarray:
        n = len(self.dataset)
        order = np.arange(n)
        if self.config.shuffle:
            order = np.random.default_rng([self.config.seed, epoch]).permutation(n)
        # Pad so that every rank sees the same number of samples per epoch.
        total = -(-n // self.dp_world_size) * self.dp_world_size
        order = np.concatenate([order, order[: total - n]])
        return order[self.dp_rank :: self.dp_world_size]

    def _load(self, epoch: int, index: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng([self.config.seed, epoch, index])
        sample = pad_to_bucket(self.dataset.load(index, rng), self.config.frame_buckets)
        return {key: value[None] for key, value in sample.items()}

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        while True:
            indices = self._rank_indices(self._epoch)
            pending = []
            cursor = self._position
            while cursor < len(indices) or pending:
                while cursor < len(indices) and len(pending) < self.config.prefetch:
                    pending.append(
                        self._pool.submit(self._load, self._epoch, int(indices[cursor]))
                    )
                    cursor += 1
                batch = pending.pop(0).result()
                self._position += 1
                yield batch
            self._epoch += 1
            self._position = 0

    def state_dict(self) -> dict[str, Any]:
        return {"epoch": self._epoch, "position": self._position}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._epoch = state_dict["epoch"]
        self._position = state_dict["position"]

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class RandomLatentDataLoader(BaseDataLoader):
    """Fixed-shape random samples, for smoke tests and step-time benchmarks."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        num_frames: int = 9
        latent_height: int = 24
        latent_width: int = 20
        latent_channels: int = 48
        actions_per_frame: int = 16
        action_dim: int = 30
        text_tokens: int = 512
        text_dim: int = 4096
        seed: int = 0
        num_cached_batches: int = 4

    def __init__(self, config: Config, *, dp_rank: int = 0, **kwargs):
        del kwargs
        generator = torch.Generator().manual_seed(config.seed + dp_rank)
        action_shape = (
            1, config.action_dim, config.num_frames, config.actions_per_frame, 1,
        )  # fmt: skip
        self.batches = []
        for _ in range(config.num_cached_batches):
            latents = torch.randn(
                1, config.latent_channels, config.num_frames,
                config.latent_height, config.latent_width, generator=generator,
            )  # fmt: skip
            text_emb = torch.randn(
                1, config.text_tokens, config.text_dim, generator=generator
            )
            actions_mask = torch.zeros(action_shape, dtype=torch.bool)
            actions_mask[:, : config.action_dim // 2] = True
            actions = torch.randn(action_shape, generator=generator).clamp(-1.5, 1.5)
            self.batches.append(
                {
                    "latents": latents.to(torch.bfloat16),
                    "text_emb": text_emb.to(torch.bfloat16),
                    "actions": actions * actions_mask,
                    "actions_mask": actions_mask,
                    "num_frames": torch.tensor([config.num_frames], dtype=torch.int64),
                }
            )

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        step = 0
        while True:
            # A shallow copy, so device transfers never replace the cached tensors.
            yield dict(self.batches[step % len(self.batches)])
            step += 1

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        del state_dict
