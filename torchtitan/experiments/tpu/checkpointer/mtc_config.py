# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configuration for Multi-Tier Checkpointing in TorchTitan."""

from __future__ import annotations

import dataclasses
from typing import Any

from torchtitan.components.checkpointer import dcp as ckpt_dcp


@dataclasses.dataclass(kw_only=True, slots=True)
class MTCConfig:
  """Multi-Tier Checkpointing options exposed under `--mtc.*`.

  Attributes:
    enable: Whether to enable Multi-Tier Checkpointing.
    ramdisk_dir: Local node RAMDisk directory shared with the Multi-Tier
      Checkpointing daemon.
    job_name: Job name recorded in Multi-Tier Checkpointing configuration and
      GCS backup path. Defaults to WORKLOAD_NAME or JOBSET_NAME when empty.
    backup_interval_minutes: Periodic backup interval in minutes. Exactly one of
      `backup_interval_minutes` or `backup_interval_steps` must be set.
    backup_interval_steps: Periodic backup interval in training steps. Must be
      >= `checkpoint.interval` when specified.
    restore_timeout_seconds: Maximum time to wait for a `.restore` marker.
    handshake_timeout_seconds: Maximum time to wait for `replicator.yaml`
      consumption during initialization.
  """

  enable: bool = False
  ramdisk_dir: str = "/local"
  job_name: str = ""
  backup_interval_minutes: int | None = None
  backup_interval_steps: int | None = None
  restore_timeout_seconds: int = 600
  handshake_timeout_seconds: int = 300

  def validate(
      self,
      checkpoint_config: Any,
      *,
      parallelism_config: Any = None,
  ) -> None:
    """Validates Multi-Tier Checkpointing options against trainer policy."""
    if not self.enable:
      return

    owner = getattr(checkpoint_config, "_owner", None)
    if (
        not isinstance(checkpoint_config, ckpt_dcp.CheckpointManager.Config)
        or owner is not ckpt_dcp.CheckpointManager
    ):
      owner_name = (
          owner.__name__
          if owner is not None
          else type(checkpoint_config).__qualname__
      )
      raise ValueError(
          "Multi-Tier Checkpointing is only supported with"
          f" CheckpointManager, not {owner_name}."
      )

    if (
        parallelism_config is not None
        and not parallelism_config.enable_tpu_topo_mesh
    ):
      raise ValueError(
          "Multi-Tier Checkpointing requires"
          " --parallelism.enable_tpu_topo_mesh=True so data-parallel replicas"
          " maintain identical shard layouts and reduction order across slices."
      )

    if not checkpoint_config.enable:
      raise ValueError(
          "Multi-Tier Checkpointing requires checkpoint.enable=True."
      )

    ramdisk_dir = self.ramdisk_dir.strip()
    if not ramdisk_dir:
      raise ValueError(
          "mtc.ramdisk_dir must not be empty when Multi-Tier Checkpointing is"
          " enabled."
      )
    if "://" in ramdisk_dir:
      raise ValueError(
          "mtc.ramdisk_dir must be a local filesystem path, got"
          f" {ramdisk_dir!r}."
      )
    self.ramdisk_dir = ramdisk_dir

    if (self.backup_interval_minutes is None) == (
        self.backup_interval_steps is None
    ):
      raise ValueError(
          "Exactly one of mtc.backup_interval_minutes or"
          " mtc.backup_interval_steps must be specified for Multi-Tier"
          " Checkpointing."
      )
    if (
        self.backup_interval_minutes is not None
        and self.backup_interval_minutes <= 0
    ):
      raise ValueError(
          "mtc.backup_interval_minutes must be > 0, got"
          f" {self.backup_interval_minutes}."
      )
    if self.backup_interval_steps is not None:
      if self.backup_interval_steps <= 0:
        raise ValueError(
            "mtc.backup_interval_steps must be > 0, got"
            f" {self.backup_interval_steps}."
        )
      if self.backup_interval_steps < checkpoint_config.interval:
        raise ValueError(
            "mtc.backup_interval_steps"
            f" ({self.backup_interval_steps}) must be >= checkpoint.interval"
            f" ({checkpoint_config.interval})."
        )

    if self.restore_timeout_seconds <= 0:
      raise ValueError(
          "mtc.restore_timeout_seconds must be > 0, got"
          f" {self.restore_timeout_seconds}."
      )
    if self.handshake_timeout_seconds <= 0:
      raise ValueError(
          "mtc.handshake_timeout_seconds must be > 0, got"
          f" {self.handshake_timeout_seconds}."
      )

    if checkpoint_config.load_step != -1:
      raise ValueError(
          "Multi-Tier Checkpointing does not support explicit"
          f" checkpoint.load_step={checkpoint_config.load_step}; leave"
          " checkpoint.load_step=-1 so Multi-Tier Checkpointing selects the"
          " checkpoint to restore."
      )
    if checkpoint_config.create_seed_checkpoint:
      raise ValueError(
          "Multi-Tier Checkpointing does not support"
          " checkpoint.create_seed_checkpoint=True."
      )
    if checkpoint_config.last_save_in_hf:
      raise ValueError(
          "Multi-Tier Checkpointing does not support"
          " checkpoint.last_save_in_hf=True."
      )
