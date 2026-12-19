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

"""CPU unit and multi-process tests for TorchTitan Multi-Tier Checkpointing."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import os
import pathlib
import pickle
import shutil
import socket
import tempfile
import threading
import time
import types
from typing import Any, Iterator
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import device_mesh as dist_device_mesh
from torch.distributed import tensor as dist_tensor
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import api as dcp_api
import torch.multiprocessing as mp
from torch.utils import data as torch_data
from torchtitan.components import checkpointer
from torchtitan.components import tokenizer as base_tokenizer
from torchtitan.components.data import collators as data_collators
from torchtitan.components.data import dataset as data_dataset
from torchtitan.components.data import loader as data_loader
from torchtitan.config import configs as titan_configs
from torchtitan.config import parallelism as titan_parallelism
from torchtitan.experiments.tpu import config_manager
from torchtitan.experiments.tpu import tpu_job_config
from torchtitan.experiments.tpu.checkpointer import mtc_config
from torchtitan.experiments.tpu.checkpointer import mtc_dcp
from torchtitan.experiments.tpu.checkpointer import mtc_init


def _free_port() -> int:
  with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    return sock.getsockname()[1]


def _sha256(path: pathlib.Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


class _FakeMesh:
  """Minimal DeviceMesh stand-in carrying `.mesh` and `.mesh_dim_names`."""

  def __init__(self, coords_tensor: torch.Tensor) -> None:
    self.mesh = coords_tensor
    self.mesh_dim_names = ("pp", "dp_replicate", "dp_shard", "cp", "tp")


class _FakeParallelDims:
  """Minimal ParallelismContext stand-in for `derive_mtc_topology`."""

  def __init__(
      self,
      coords_tensor: torch.Tensor | None,
      *,
      enable_tpu_topo_mesh: bool = True,
  ) -> None:
    self._mesh = None if coords_tensor is None else _FakeMesh(coords_tensor)
    self.enable_tpu_topo_mesh = enable_tpu_topo_mesh

  def get_optional_mesh(
      self, dims: list[str], *, include_singleton_axes: bool = False
  ) -> _FakeMesh | None:
    del dims, include_singleton_axes
    return self._mesh


class _FakeOptimizers:

  def __init__(self, value: float = 1.0) -> None:
    self.opt_tensor = torch.tensor([value, value + 1.0], dtype=torch.float32)

  def state_dict(self) -> dict[str, torch.Tensor]:
    return {"opt_tensor": self.opt_tensor}

  def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
    self.opt_tensor.copy_(state_dict["opt_tensor"])


class _FakeSchedulers:

  def __init__(self, last_epoch: int = 0) -> None:
    self.last_epoch = last_epoch

  def state_dict(self) -> dict[str, int]:
    return {"last_epoch": self.last_epoch}

  def load_state_dict(self, state_dict: dict[str, int]) -> None:
    self.last_epoch = state_dict["last_epoch"]


class _FakeTrainState:
  """Minimal train_state stand-in for MTC checkpointer tests."""

  def __init__(self, step: int = 0, max_steps: int = 100) -> None:
    self.step = step
    self.ntokens_seen = step * 16
    self.config = types.SimpleNamespace(
        training=types.SimpleNamespace(steps=max_steps)
    )

  def state_dict(self) -> dict[str, int]:
    return {"step": self.step, "ntokens_seen": self.ntokens_seen}

  def load_state_dict(self, state_dict: dict[str, int]) -> None:
    self.step = state_dict["step"]
    self.ntokens_seen = state_dict["ntokens_seen"]


class _FakeDataLoader(torch_data.DataLoader):
  """DataLoader stand-in recording reseed invocations."""

  def __init__(self, dp_rank: int) -> None:
    super().__init__(dataset=[], batch_size=1)
    self.dp_rank = dp_rank
    self.reseeded_steps: list[int] = []

  def state_dict(self) -> dict[str, int]:
    return {"dp_rank": self.dp_rank}

  def load_state_dict(self, state_dict: dict[str, int]) -> None:
    self.dp_rank = state_dict["dp_rank"]

  def reseed(self, step: int) -> None:
    self.reseeded_steps.append(step)


class _TinyModel(torch.nn.Module):

  def __init__(self, value: float = 2.0) -> None:
    super().__init__()
    self.weight = torch.nn.Parameter(
        torch.full((4, 4), value, dtype=torch.float32)
    )


class _DTensorTinyModel(torch.nn.Module):

  def __init__(self, dtensor_weight: dist_tensor.DTensor) -> None:
    super().__init__()
    self.weight = torch.nn.Parameter(dtensor_weight)


def _valid_mtc(**overrides) -> mtc_config.MTCConfig:
  kwargs = {
      "enable": True,
      "ramdisk_dir": "/local",
      "job_name": "test-job",
      "backup_interval_steps": 5,
      "restore_timeout_seconds": 5,
      "handshake_timeout_seconds": 5,
  }
  kwargs.update(overrides)
  return mtc_config.MTCConfig(**kwargs)


@contextlib.contextmanager
def _gloo_process_group(
    rank: int, world_size: int, port: int, **extra_env: str
) -> Iterator[None]:
  """Initializes and tears down a temporary Gloo process group."""
  os.environ.update(
      MASTER_ADDR="127.0.0.1",
      MASTER_PORT=str(port),
      RANK=str(rank),
      WORLD_SIZE=str(world_size),
      **extra_env,
  )
  dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
  try:
    yield
  finally:
    dist.destroy_process_group()


def _make_fake_daemon_wait(create_restore_fn):
  """Returns a fake `wait_for_replicator_file_to_disappear` callback."""

  def _fake_wait(
      ramdisk_dir: pathlib.Path,
      *,
      timeout_seconds: float,
      check_for_errors: bool,
      poll_interval_seconds: float = 1.0,
  ) -> None:
    del timeout_seconds, poll_interval_seconds
    if not check_for_errors:
      return
    replicator_file = ramdisk_dir / mtc_init.REPLICATOR_FILE
    assert replicator_file.is_file(), f"Missing {replicator_file}"
    replicator_file.unlink()
    create_restore_fn(ramdisk_dir)

  return _fake_wait


@contextlib.contextmanager
def _fake_daemon(create_restore_fn) -> Iterator[Any]:
  with mock.patch.object(
      mtc_init,
      "wait_for_replicator_file_to_disappear",
      side_effect=_make_fake_daemon_wait(create_restore_fn),
  ) as mocked:
    yield mocked


def _build_mtc_manager(
    ramdisk: pathlib.Path,
    *,
    world_size: int = 1,
    rank: int = 0,
    local_world_size: int | None = None,
    async_mode: str = "disabled",
    interval: int = 1,
    last_save_model_only: bool = False,
    initial_load_path: str = "",
    initial_load_model_only: bool = False,
    exclude_from_loading: list[str] | tuple[str, ...] = (),
    parallelism_context: Any = None,
    model: torch.nn.Module | None = None,
    optimizers: Any = None,
    lr_schedulers: Any = None,
    train_state: Any = None,
    dataloader: Any = None,
    job_name: str = "job",
) -> mtc_dcp.MTCCheckpointManager:
  """Builds an `MTCCheckpointManager` with compact test defaults."""
  lws = world_size if local_world_size is None else local_world_size
  ckpt_cfg = checkpointer.CheckpointManager.Config(
      async_mode=async_mode,
      interval=interval,
      last_save_model_only=last_save_model_only,
      initial_load_path=initial_load_path,
      initial_load_model_only=initial_load_model_only,
      exclude_from_loading=list(exclude_from_loading),
  )
  mtc_cfg = _valid_mtc(ramdisk_dir=str(ramdisk), job_name=job_name)
  return mtc_dcp.MTCCheckpointManager(
      config=ckpt_cfg,
      mtc_config=mtc_cfg,
      dataloader=_FakeDataLoader(rank) if dataloader is None else dataloader,
      model_parts=[_TinyModel() if model is None else model],
      optimizers=_FakeOptimizers() if optimizers is None else optimizers,
      lr_schedulers=(
          _FakeSchedulers() if lr_schedulers is None else lr_schedulers
      ),
      states={
          "train_state": (
              _FakeTrainState() if train_state is None else train_state
          )
      },
      sd_adapter=None,
      parallelism_context=parallelism_context,
      world_size=world_size,
      global_rank=rank,
      local_world_size=lws,
      local_rank=rank % lws,
      poll_interval_seconds=0.01,
  )


class MTCConfigValidationTest(parameterized.TestCase):
  """Tests for MTCConfig CLI parsing and validation rules."""

  def test_tyro_cli_parses_mtc_flags(self) -> None:
    """Verifies `--mtc.*` flags parse cleanly via tyro on TPUTrainerConfig."""
    cfg = config_manager.apply_cli_overrides(
        tpu_job_config.TPUTrainerConfig(
            model=None,
            checkpointer=checkpointer.CheckpointManager.Config(),
        ),
        [
            "--checkpointer.no-last-save-model-only",
            "--parallelism.enable-tpu-topo-mesh",
            "--mtc.enable",
            "--mtc.ramdisk-dir=/dev/shm/mtc",
            "--mtc.job-name=llama3-mtc",
            "--mtc.backup-interval-steps=1000",
            "--mtc.restore-timeout-seconds=120",
            "--mtc.handshake-timeout-seconds=90",
        ],
    )
    self.assertTrue(cfg.mtc.enable)
    self.assertEqual(cfg.mtc.ramdisk_dir, "/dev/shm/mtc")
    self.assertEqual(cfg.mtc.job_name, "llama3-mtc")
    self.assertEqual(cfg.mtc.backup_interval_steps, 1000)
    self.assertIsNone(cfg.mtc.backup_interval_minutes)
    self.assertEqual(cfg.mtc.restore_timeout_seconds, 120)
    self.assertEqual(cfg.mtc.handshake_timeout_seconds, 90)

  def test_default_last_save_model_only_is_allowed(self) -> None:
    ckpt_cfg = checkpointer.CheckpointManager.Config(interval=5)
    mtc_cfg = _valid_mtc(backup_interval_minutes=30, backup_interval_steps=None)
    mtc_cfg.validate(ckpt_cfg)
    self.assertTrue(ckpt_cfg.last_save_model_only)
    self.assertTrue(mtc_cfg.enable)

  @parameterized.named_parameters(
      dict(
          testcase_name="checkpoint_disabled",
          ckpt_kwargs=None,
          mtc_kwargs={"backup_interval_steps": 5},
          regex="checkpointer is None",
      ),
      dict(
          testcase_name="empty_ramdisk",
          ckpt_kwargs={"interval": 5},
          mtc_kwargs={"ramdisk_dir": "  ", "backup_interval_steps": 5},
          regex="ramdisk_dir must not be empty",
      ),
      dict(
          testcase_name="remote_ramdisk",
          ckpt_kwargs={"interval": 5},
          mtc_kwargs={
              "ramdisk_dir": "gs://bucket/local",
              "backup_interval_steps": 5,
          },
          regex="local filesystem path",
      ),
      dict(
          testcase_name="neither_backup_interval_set",
          ckpt_kwargs={"interval": 5},
          mtc_kwargs={
              "backup_interval_steps": None,
              "backup_interval_minutes": None,
          },
          regex="Exactly one of",
      ),
      dict(
          testcase_name="both_backup_intervals_set",
          ckpt_kwargs={"interval": 5},
          mtc_kwargs={
              "backup_interval_steps": 5,
              "backup_interval_minutes": 10,
          },
          regex="Exactly one of",
      ),
      dict(
          testcase_name="backup_steps_less_than_interval",
          ckpt_kwargs={"interval": 10},
          mtc_kwargs={"backup_interval_steps": 5},
          regex="must be >= checkpoint.interval",
      ),
      dict(
          testcase_name="explicit_load_step_rejected",
          ckpt_kwargs={"interval": 5, "load_step": 10},
          mtc_kwargs={"backup_interval_steps": 5},
          regex="checkpoint.load_step=10",
      ),
      dict(
          testcase_name="last_save_in_hf_rejected",
          ckpt_kwargs={"interval": 5, "last_save_in_hf": True},
          mtc_kwargs={"backup_interval_steps": 5},
          regex="last_save_in_hf=True",
      ),
      dict(
          testcase_name="nonpositive_restore_timeout",
          ckpt_kwargs={"interval": 5},
          mtc_kwargs={"backup_interval_steps": 5, "restore_timeout_seconds": 0},
          regex="restore_timeout_seconds must be > 0",
      ),
      dict(
          testcase_name="nonpositive_handshake_timeout",
          ckpt_kwargs={"interval": 5},
          mtc_kwargs={
              "backup_interval_steps": 5,
              "handshake_timeout_seconds": -1,
          },
          regex="handshake_timeout_seconds must be > 0",
      ),
  )
  def test_invalid_configs_raise(
      self, ckpt_kwargs: dict[str, Any], mtc_kwargs: dict[str, Any], regex: str
  ) -> None:
    """Verifies invalid MTC or CheckpointManager combinations raise."""
    ckpt_cfg = (
        None
        if ckpt_kwargs is None
        else checkpointer.CheckpointManager.Config(**ckpt_kwargs)
    )
    with self.assertRaisesRegex(ValueError, regex):
      _valid_mtc(**mtc_kwargs).validate(ckpt_cfg)

  def test_trainer_config_mtc_requires_enable_tpu_topo_mesh(self) -> None:
    """Verifies TPUTrainerConfig rejects MTC when enable_tpu_topo_mesh=False."""
    with self.assertRaisesRegex(ValueError, "enable_tpu_topo_mesh=True"):
      tpu_job_config.TPUTrainerConfig(
          model=None,
          parallelism=titan_parallelism.ParallelismConfig(
              data_parallel_replicate_degree=1,
              enable_tpu_topo_mesh=False,
          ),
          checkpointer=checkpointer.CheckpointManager.Config(
              interval=5,
          ),
          mtc=_valid_mtc(),
      )

    cfg = tpu_job_config.TPUTrainerConfig(
        model=None,
        parallelism=titan_parallelism.ParallelismConfig(
            data_parallel_replicate_degree=1,
            enable_tpu_topo_mesh=True,
        ),
        checkpointer=checkpointer.CheckpointManager.Config(
            interval=5,
        ),
        mtc=_valid_mtc(),
    )
    self.assertTrue(cfg.parallelism.enable_tpu_topo_mesh)

  def test_mtc_rejects_checkpoint_manager_subclasses(self) -> None:
    """Verifies MTC rejects CheckpointManager subclasses at validate and init."""

    class _CustomCheckpointManager(checkpointer.CheckpointManager):
      """Dummy CheckpointManager subclass."""

      @dataclasses.dataclass(kw_only=True, slots=True)
      class Config(checkpointer.CheckpointManager.Config):
        pass

    custom_cfg = _CustomCheckpointManager.Config(interval=5)
    with self.assertRaisesRegex(
        ValueError, "only supported with CheckpointManager"
    ):
      _valid_mtc().validate(custom_cfg)

    with self.assertRaisesRegex(
        ValueError, "only supported with CheckpointManager"
    ):
      mtc_dcp.MTCCheckpointManager(
          config=custom_cfg,
          mtc_config=_valid_mtc(),
          dataloader=None,
          model_parts=[_TinyModel()],
          optimizers=_FakeOptimizers(),
          lr_schedulers=_FakeSchedulers(),
          states={},
          sd_adapter=None,
      )

  def test_mtc_manager_rejects_disabled_mtc_when_checkpoint_enabled(
      self,
  ) -> None:
    """Verifies direct MTCCheckpointManager init rejects mtc_config.enable=False."""
    with self.assertRaisesRegex(ValueError, "requires mtc.enable=True"):
      mtc_dcp.MTCCheckpointManager(
          config=checkpointer.CheckpointManager.Config(interval=5),
          mtc_config=mtc_config.MTCConfig(enable=False),
          dataloader=None,
          model_parts=[_TinyModel()],
          optimizers=_FakeOptimizers(),
          lr_schedulers=_FakeSchedulers(),
          states={},
          sd_adapter=None,
      )

  def test_defer_checkpointer_if_mtc_and_build_trainer_checkpointer(
      self,
  ) -> None:
    """Tests deferring base checkpointer build and installing MTC on trainer."""
    ramdisk = pathlib.Path(self.create_tempdir().full_path)
    mesh = torch.arange(2).reshape(1, 1, 2, 1, 1)
    pdims = _FakeParallelDims(mesh)
    pdims.dp_enabled = False

    cfg = tpu_job_config.TPUTrainerConfig(
        model=None,
        parallelism=titan_parallelism.ParallelismConfig(
            data_parallel_replicate_degree=1,
            enable_tpu_topo_mesh=True,
        ),
        checkpointer=checkpointer.CheckpointManager.Config(
            interval=5,
            last_save_model_only=False,
        ),
        mtc=_valid_mtc(ramdisk_dir=str(ramdisk)),
    )
    with mtc_dcp.defer_checkpointer_if_mtc(cfg) as mtc_enabled:
      self.assertTrue(mtc_enabled)
      self.assertIsNotNone(cfg.checkpointer)
      cfg.__post_init__()
      self.assertIsNone(
          cfg.checkpointer.build(
              dataloader=None,
              model_parts=[_TinyModel()],
              optimizers=_FakeOptimizers(),
              lr_schedulers=_FakeSchedulers(),
              states={},
              sd_adapter=None,
          )
      )
      other_mgr = checkpointer.CheckpointManager.Config().build(
          dataloader=None,
          model_parts=[_TinyModel()],
          optimizers=_FakeOptimizers(),
          lr_schedulers=_FakeSchedulers(),
          ema=None,
          states={},
          sd_adapter=None,
      )
      self.assertIsInstance(other_mgr, checkpointer.CheckpointManager)
    self.assertIsNotNone(cfg.checkpointer)

    fake_engine = types.SimpleNamespace(
        model_config=None,
        parallelism_context=pdims,
        model_parts=[_TinyModel()],
        optim=types.SimpleNamespace(
            optimizers=_FakeOptimizers(),
            lr_schedulers=_FakeSchedulers(),
            ema=None,
        ),
        output_dir=cfg.dump_folder,
        checkpointer=None,
    )
    fake_trainer = types.SimpleNamespace(
        config=cfg,
        engine=fake_engine,
        dataloader=_FakeDataLoader(0),
        tokenizer=None,
    )
    with mock.patch.dict(
        os.environ,
        {
            "WORLD_SIZE": "2",
            "RANK": "1",
            "LOCAL_WORLD_SIZE": "2",
            "LOCAL_RANK": "1",
        },
        clear=False,
    ):
      mtc_mgr = mtc_dcp.build_trainer_mtc_checkpointer(fake_trainer)
    try:
      self.assertIs(fake_engine.checkpointer, mtc_mgr)
      self.assertIsInstance(mtc_mgr, mtc_dcp.MTCCheckpointManager)
      self.assertEqual(mtc_mgr._topology.shard_slot, 1)  # pylint: disable=protected-access
    finally:
      mtc_mgr.close()

    disabled_cfg = tpu_job_config.TPUTrainerConfig(
        model=None,
        checkpointer=checkpointer.CheckpointManager.Config(),
    )
    with mtc_dcp.defer_checkpointer_if_mtc(disabled_cfg) as mtc_enabled:
      self.assertFalse(mtc_enabled)
      self.assertIsNotNone(disabled_cfg.checkpointer)

  def test_mtc_init_accepts_ema_kwarg(self):
    """MTCCheckpointManager.__init__ accepts ema=None and forwards to CheckpointManager."""
    with tempfile.TemporaryDirectory() as tmpdir:
      mgr = _build_mtc_manager(
          pathlib.Path(tmpdir), world_size=1, rank=0, local_world_size=1
      )
      try:
        self.assertIsInstance(mgr, mtc_dcp.MTCCheckpointManager)
      finally:
        mgr.close()


class MTCTopologyTest(parameterized.TestCase):
  """Tests for Multi-Tier Checkpointing HSDP topology derivation."""

  def test_single_host_dp_replicate_split_raises(self) -> None:
    """Tests that multi-replica-per-host layouts raise ValueError."""
    # 2x2x1 layout (8 ranks on 1 host) split across dp_replicate=2, dp_shard=4.
    mesh = torch.arange(8).reshape(1, 2, 4, 1, 1)
    with self.assertRaisesRegex(ValueError, "divisible by dp_replicate"):
      mtc_init.derive_mtc_topology(
          _FakeParallelDims(mesh),
          world_size=8,
          global_rank=3,
          local_world_size=8,
      )

    # 2 hosts (4 ranks/host), each host spanning both dp_replicate replicas.
    mixed_mesh = torch.tensor(
        [[[0, 1, 4, 5]], [[2, 3, 6, 7]]], dtype=torch.int64
    ).reshape(1, 2, 4, 1, 1)
    with self.assertRaisesRegex(ValueError, "single dp_replicate replica"):
      mtc_init.derive_mtc_topology(
          _FakeParallelDims(mixed_mesh),
          world_size=8,
          global_rank=0,
          local_world_size=4,
      )

  def test_2x2x2_hsdp_enables_assume_dp_with_permuted_tray_order(self) -> None:
    """Tests 2x2x2 HSDP tray permutation slot alignment."""
    # 2 hosts, 8 ranks/host, enable_tpu_topo_mesh tray permutation on dp_shard.
    perm = torch.tensor([0, 1, 6, 7, 4, 5, 2, 3], dtype=torch.int64)
    host0 = perm
    host1 = perm + 8
    mesh = torch.stack([host0, host1], dim=0).reshape(1, 2, 8, 1, 1)

    topo_h0 = mtc_init.derive_mtc_topology(
        _FakeParallelDims(mesh),
        world_size=16,
        global_rank=0,
        local_world_size=8,
    )
    topo_h1 = mtc_init.derive_mtc_topology(
        _FakeParallelDims(mesh),
        world_size=16,
        global_rank=9,
        local_world_size=8,
    )
    topo_h0_r2 = mtc_init.derive_mtc_topology(
        _FakeParallelDims(mesh),
        world_size=16,
        global_rank=2,
        local_world_size=8,
    )
    topo_h1_r10 = mtc_init.derive_mtc_topology(
        _FakeParallelDims(mesh),
        world_size=16,
        global_rank=10,
        local_world_size=8,
    )
    self.assertEqual(topo_h0.assume_data_parallelism, 2)
    self.assertEqual(topo_h0.node_rank, 0)
    self.assertEqual(topo_h0.peer_ranks, (1,))
    self.assertEqual(topo_h0.shard_slot, 0)

    self.assertEqual(topo_h1.assume_data_parallelism, 2)
    self.assertEqual(topo_h1.node_rank, 1)
    self.assertEqual(topo_h1.peer_ranks, (0,))
    self.assertEqual(topo_h1.shard_slot, 1)

    # dp_shard=6 lives at rank 2 on host 0 and rank 10 on host 1 -> slot 6.
    self.assertEqual(topo_h0_r2.shard_slot, 6)
    self.assertEqual(topo_h1_r10.shard_slot, 6)

  def test_within_host_local_rank_permutation_enables_assume_dp_and_aligns_slots(
      self,
  ) -> None:
    """Tests cyclic within-host local_rank permutations map to aligned slots."""
    # 2 hosts (1 per replica), 4 local ranks/host. Host 1 has a cyclic
    # within-host local_rank permutation relative to Host 0:
    # Host 0 local_rank 0..3 -> dp_shard (0, 1, 2, 3)
    # Host 1 local_rank 0..3 -> dp_shard (1, 2, 3, 0)
    mesh = torch.zeros((1, 2, 4, 1, 1), dtype=torch.int64)
    mesh[0, 0, :, 0, 0] = torch.tensor([0, 1, 2, 3])
    mesh[0, 1, :, 0, 0] = torch.tensor([7, 4, 5, 6])

    topos = {
        r: mtc_init.derive_mtc_topology(
            _FakeParallelDims(mesh),
            world_size=8,
            global_rank=r,
            local_world_size=4,
        )
        for r in range(8)
    }
    for r in range(8):
      self.assertEqual(topos[r].assume_data_parallelism, 2)
    for r in range(4):
      self.assertEqual(topos[r].node_rank, 0)
      self.assertEqual(topos[r].peer_ranks, (1,))
    for r in range(4, 8):
      self.assertEqual(topos[r].node_rank, 1)
      self.assertEqual(topos[r].peer_ranks, (0,))

    # Matching dp_shard coordinates share the same canonical shard_slot.
    self.assertEqual(topos[0].shard_slot, 0)
    self.assertEqual(topos[7].shard_slot, 0)
    self.assertEqual(topos[1].shard_slot, 1)
    self.assertEqual(topos[4].shard_slot, 1)
    self.assertEqual(topos[2].shard_slot, 2)
    self.assertEqual(topos[5].shard_slot, 2)
    self.assertEqual(topos[3].shard_slot, 3)
    self.assertEqual(topos[6].shard_slot, 3)

  def test_multislice_and_sorted_column_stability_under_host_permutation(
      self,
  ) -> None:
    """Tests host/slice permutation stability for sorted columns."""
    # 4 hosts total (4 local ranks/host): 2 replicas x 2 cols.
    # Host 0 -> (rep=1, col=B), Host 1 -> (rep=0, col=B),
    # Host 2 -> (rep=1, col=A), Host 3 -> (rep=0, col=A).
    mesh = torch.zeros((1, 2, 4, 1, 2), dtype=torch.int64)
    # rep=0, col=A (hosts 3: ranks 12..15 -> dp_shard 0..1, tp 0..1)
    mesh[0, 0, 0:2, 0, :] = torch.tensor([[12, 13], [14, 15]])
    # rep=0, col=B (host 1: ranks 4..7 -> dp_shard 2..3, tp 0..1)
    mesh[0, 0, 2:4, 0, :] = torch.tensor([[4, 5], [6, 7]])
    # rep=1, col=A (host 2: ranks 8..11 -> dp_shard 0..1, tp 0..1)
    mesh[0, 1, 0:2, 0, :] = torch.tensor([[8, 9], [10, 11]])
    # rep=1, col=B (host 0: ranks 0..3 -> dp_shard 2..3, tp 0..1)
    mesh[0, 1, 2:4, 0, :] = torch.tensor([[0, 1], [2, 3]])

    topos = {
        h: mtc_init.derive_mtc_topology(
            _FakeParallelDims(mesh),
            world_size=16,
            global_rank=h * 4,
            local_world_size=4,
        )
        for h in range(4)
    }
    # col=A < col=B lexicographically: (rep, col) -> rep*2 + col.
    self.assertEqual(topos[3].node_rank, 0)  # rep 0, col A -> 0
    self.assertEqual(topos[1].node_rank, 1)  # rep 0, col B -> 1
    self.assertEqual(topos[2].node_rank, 2)  # rep 1, col A -> 2
    self.assertEqual(topos[0].node_rank, 3)  # rep 1, col B -> 3
    self.assertEqual(topos[3].peer_ranks, (2,))
    self.assertEqual(topos[0].peer_ranks, (1,))

  def test_four_replica_full_column_peer_ranks(self) -> None:
    """Tests 4-replica full-column `peer_ranks` derivation."""
    # 4 slices x 2 hosts/slice, 4 local ranks/host -> 8 hosts total.
    mesh = torch.arange(32).reshape(1, 4, 8, 1, 1)
    topo = mtc_init.derive_mtc_topology(
        _FakeParallelDims(mesh),
        world_size=32,
        global_rank=8,  # rep 1, col 0 -> rank 2
        local_world_size=4,
    )
    self.assertEqual(topo.num_nodes, 8)
    self.assertEqual(topo.assume_data_parallelism, 4)
    self.assertEqual(topo.node_rank, 2)
    self.assertEqual(topo.peer_ranks, (0, 4, 6))

  def test_dp_replicate_one_uses_dp_one_and_empty_peer_ranks(self) -> None:
    """Tests dp_replicate=1 and parallelism_context=None topology derivation."""
    mesh = torch.arange(16).reshape(1, 1, 16, 1, 1)
    topo = mtc_init.derive_mtc_topology(
        _FakeParallelDims(mesh),
        world_size=16,
        global_rank=9,
        local_world_size=8,
    )
    self.assertEqual(topo.assume_data_parallelism, 1)
    self.assertEqual(topo.node_rank, 1)
    self.assertEqual(topo.peer_ranks, ())
    self.assertEqual(topo.shard_slot, 1)

    # Canonical node_rank ordering holds even when hosts are permuted.
    permuted = torch.tensor(
        [4, 5, 6, 7, 0, 1, 2, 3], dtype=torch.int64
    ).reshape(1, 1, 8, 1, 1)
    topo_h0 = mtc_init.derive_mtc_topology(
        _FakeParallelDims(permuted),
        world_size=8,
        global_rank=0,
        local_world_size=4,
    )
    topo_h1 = mtc_init.derive_mtc_topology(
        _FakeParallelDims(permuted),
        world_size=8,
        global_rank=4,
        local_world_size=4,
    )
    self.assertEqual(topo_h1.node_rank, 0)
    self.assertEqual(topo_h0.node_rank, 1)

    # parallelism_context=None also uses assume-data-parallelism: 1, peer-ranks: [].
    topo_none = mtc_init.derive_mtc_topology(
        None, world_size=8, global_rank=5, local_world_size=4
    )
    self.assertEqual(topo_none.assume_data_parallelism, 1)
    self.assertEqual(topo_none.node_rank, 1)
    self.assertEqual(topo_none.peer_ranks, ())
    self.assertEqual(topo_none.shard_slot, 1)

  @parameterized.parameters(1, 2)
  def test_disable_tpu_topo_mesh_raises_regardless_of_dp_replicate(
      self, dp_replicate: int
  ) -> None:
    dp_shard = 16 // dp_replicate
    mesh = torch.arange(16).reshape(1, dp_replicate, dp_shard, 1, 1)
    with self.assertRaisesRegex(ValueError, "enable_tpu_topo_mesh=True"):
      mtc_init.derive_mtc_topology(
          _FakeParallelDims(mesh, enable_tpu_topo_mesh=False),
          world_size=16,
          global_rank=0,
          local_world_size=8,
      )


class MTCHandshakeAndRestoreTest(absltest.TestCase):
  """Tests for `replicator.yaml` handshake, error files, and restore markers."""

  def setUp(self) -> None:
    super().setUp()
    self.temp_dir = pathlib.Path(self.create_tempdir().full_path)

  def test_render_replicator_yaml(self) -> None:
    """Verifies YAML config rendering with explicit `peer-ranks`."""
    topo = mtc_init.MTCTopology(
        num_nodes=4,
        node_rank=2,
        local_world_size=8,
        assume_data_parallelism=2,
        peer_ranks=(0,),
    )
    rendered = mtc_init.render_replicator_yaml(
        job_name="job-x",
        topology=topo,
        backup_interval_minutes=None,
        backup_interval_steps=50,
        generation="gen-1",
    )
    expected = (
        "\n".join([
            "job-name: job-x",
            "framework: pytorch.distributed",
            "workers-per-node: 1",
            "nodes: 4",
            "node-rank: 2",
            "generation: gen-1",
            "assume-data-parallelism: 2",
            "peer-ranks: [0]",
            "backup-interval-steps: 50",
        ])
        + "\n"
    )
    self.assertEqual(rendered, expected)

  def test_render_replicator_yaml_backup_interval_minutes(self) -> None:
    """Verifies `backup-interval-minutes` rendering and steps omission."""
    topo = mtc_init.MTCTopology(
        num_nodes=2,
        node_rank=1,
        local_world_size=4,
        assume_data_parallelism=1,
        peer_ranks=(),
    )
    rendered = mtc_init.render_replicator_yaml(
        job_name="job-mins",
        topology=topo,
        backup_interval_minutes=5,
        backup_interval_steps=None,
    )
    self.assertIn("assume-data-parallelism: 1\n", rendered)
    self.assertIn("peer-ranks: []\n", rendered)
    self.assertNotIn("peers-per-node:", rendered)
    self.assertIn("backup-interval-minutes: 5\n", rendered)
    self.assertNotIn("backup-interval-steps:", rendered)

  def test_resolve_job_name_env_fallbacks(self) -> None:
    """Tests explicit, WORKLOAD_NAME, JOBSET_NAME, and missing job names."""
    with mock.patch.dict(
        os.environ,
        {"WORKLOAD_NAME": "wl-job", "JOBSET_NAME": "js-job"},
        clear=True,
    ):
      self.assertEqual(
          mtc_init.resolve_job_name("explicit-job"), "explicit-job"
      )
      self.assertEqual(mtc_init.resolve_job_name(""), "wl-job")

    with mock.patch.dict(
        os.environ,
        {"WORKLOAD_NAME": "   ", "JOBSET_NAME": "js-job"},
        clear=True,
    ):
      self.assertEqual(mtc_init.resolve_job_name(""), "js-job")

    with mock.patch.dict(
        os.environ, {"WORKLOAD_NAME": "", "JOBSET_NAME": ""}, clear=True
    ):
      with self.assertRaisesRegex(ValueError, "job name is unset"):
        mtc_init.resolve_job_name("")

  def test_cleanup_stale_local_artifacts_removes_only_stale_entries(
      self,
  ) -> None:
    """Verifies stale temp/restore entries are removed while durable files remain."""
    (self.temp_dir / ".tmp_4_dir").mkdir()
    ((self.temp_dir / ".tmp_4_dir") / "partial").write_text("x")
    (self.temp_dir / ".tmp_5_link").symlink_to(self.temp_dir / "nonexistent")
    (self.temp_dir / ".tmp_6_file").write_text("stale")
    (self.temp_dir / ".restore_3").mkdir()
    (self.temp_dir / "job-s3-n0-w0.restore").touch()
    (self.temp_dir / mtc_init.REPLICATOR_ERRORS_FILE).write_text("stale err")
    (self.temp_dir / mtc_init.REPLICATOR_FAILED_FILE).write_text("stale fail")
    (self.temp_dir / mtc_init.TEMP_REPLICATOR_FILE).write_text("partial yaml")

    numeric_step = self.temp_dir / "10"
    numeric_step.mkdir()
    (numeric_step / "data.bin").write_text("keep")
    (self.temp_dir / "replicator.yaml").write_text("job-name: keep\n")
    (self.temp_dir / "jax-init-info.txt").write_text("coord")

    mtc_init.cleanup_stale_local_artifacts(self.temp_dir)

    self.assertFalse((self.temp_dir / ".tmp_4_dir").exists())
    self.assertFalse((self.temp_dir / ".tmp_5_link").is_symlink())
    self.assertFalse((self.temp_dir / ".tmp_6_file").exists())
    self.assertFalse((self.temp_dir / ".restore_3").exists())
    self.assertFalse((self.temp_dir / "job-s3-n0-w0.restore").exists())
    self.assertFalse((self.temp_dir / mtc_init.REPLICATOR_ERRORS_FILE).exists())
    self.assertFalse((self.temp_dir / mtc_init.REPLICATOR_FAILED_FILE).exists())
    self.assertFalse((self.temp_dir / mtc_init.TEMP_REPLICATOR_FILE).exists())
    self.assertTrue((numeric_step / "data.bin").is_file())
    self.assertTrue((self.temp_dir / "replicator.yaml").is_file())
    self.assertTrue((self.temp_dir / "jax-init-info.txt").is_file())

  def test_rejects_unsafe_job_name_and_generation_identifiers(self) -> None:
    """Rejects YAML metacharacters, newlines, and path traversal in IDs."""
    topo = mtc_init.MTCTopology(
        num_nodes=2,
        node_rank=0,
        local_world_size=4,
        assume_data_parallelism=1,
        peer_ranks=(),
    )
    bad_values = [
        "job\nextra: 1",
        "job:injected",
        "job#comment",
        "job/sub",
        "job..traversal",
        "-leading-dash",
    ]
    for bad in bad_values:
      with self.assertRaisesRegex(
          ValueError, "Invalid Multi-Tier Checkpointing"
      ):
        mtc_init.resolve_job_name(bad)
      with self.assertRaisesRegex(
          ValueError, "Invalid Multi-Tier Checkpointing"
      ):
        mtc_init.render_replicator_yaml(
            job_name=bad,
            topology=topo,
            backup_interval_minutes=None,
            backup_interval_steps=10,
        )
      with self.assertRaisesRegex(
          ValueError, "Invalid Multi-Tier Checkpointing"
      ):
        mtc_init.render_replicator_yaml(
            job_name="valid-job",
            topology=topo,
            backup_interval_minutes=None,
            backup_interval_steps=10,
            generation=bad,
        )

  def test_mint_and_broadcast_generation_uses_subgroup_src_rank(self) -> None:
    """Verifies broadcast populates payload when global rank == src_rank."""
    fake_pg = object()
    captured: list[str] = []

    def _fake_broadcast(payload: list[str], *, src: int, group: object) -> None:
      del src, group
      captured.append(payload[0])

    with (
        mock.patch.object(dist, "get_world_size", return_value=2),
        mock.patch.object(dist, "get_process_group_ranks", return_value=[2, 3]),
        mock.patch.object(dist, "get_rank", return_value=2),
        mock.patch.object(
            dist, "broadcast_object_list", side_effect=_fake_broadcast
        ),
    ):
      generation = mtc_init.mint_and_broadcast_generation(fake_pg)  # type: ignore[arg-type]

    self.assertLen(captured, 1)
    self.assertTrue(captured[0])
    self.assertEqual(generation, captured[0])

  def test_wait_for_replicator_file_ignores_errors_until_consumed(self) -> None:
    """Tests error/failure files are ignored until `replicator.yaml` goes."""
    (self.temp_dir / mtc_init.REPLICATOR_FILE).write_text("stale: true\n")
    (self.temp_dir / mtc_init.REPLICATOR_FAILED_FILE).write_text("stale fail")

    def _consume_later() -> None:
      time.sleep(0.05)
      (self.temp_dir / mtc_init.REPLICATOR_FILE).unlink()

    t = threading.Thread(target=_consume_later, daemon=True)
    t.start()
    mtc_init.wait_for_replicator_file_to_disappear(
        self.temp_dir,
        timeout_seconds=2.0,
        check_for_errors=False,
        poll_interval_seconds=0.01,
    )
    t.join(timeout=2.0)
    self.assertTrue((self.temp_dir / mtc_init.REPLICATOR_FAILED_FILE).exists())

    # After our own replicator.yaml disappears, replicator.failed must raise.
    (self.temp_dir / mtc_init.REPLICATOR_FILE).write_text("new: true\n")
    (self.temp_dir / mtc_init.REPLICATOR_FILE).unlink()
    with self.assertRaisesRegex(RuntimeError, "stale fail"):
      mtc_init.wait_for_replicator_file_to_disappear(
          self.temp_dir,
          timeout_seconds=1.0,
          check_for_errors=True,
          poll_interval_seconds=0.01,
      )
    self.assertFalse((self.temp_dir / mtc_init.REPLICATOR_FAILED_FILE).exists())

  def test_wait_and_process_restore_marker_step_zero_symlink(self) -> None:
    """Tests step-0 symlink restore marker normalization."""
    target = self.temp_dir / "ckpt_0_dir"
    target.mkdir()
    marker = self.temp_dir / "job-s0-n0-w0.restore"
    marker.symlink_to(target)

    res = mtc_init.wait_and_process_restore_marker(
        self.temp_dir, timeout_seconds=1.0, poll_interval_seconds=0.01
    )
    self.assertIsNotNone(res)
    step, normalized = res
    self.assertEqual(step, 0)
    self.assertEqual(normalized, self.temp_dir / ".restore_0")
    self.assertTrue(os.path.islink(normalized))
    self.assertFalse(marker.exists())

  def test_wait_and_process_restore_marker_empty_file(self) -> None:
    marker = self.temp_dir / "job-s0-n0-w0.restore"
    marker.touch()
    res = mtc_init.wait_and_process_restore_marker(
        self.temp_dir, timeout_seconds=1.0, poll_interval_seconds=0.01
    )
    self.assertIsNone(res)
    self.assertFalse(marker.exists())

  def test_wait_and_process_restore_marker_picks_highest_and_cleans_stale(
      self,
  ) -> None:
    """Tests selecting highest restore marker step and removing stale ones."""
    d5 = self.temp_dir / "d5"
    d12 = self.temp_dir / "d12"
    d5.mkdir()
    d12.mkdir()
    m5 = self.temp_dir / "job-s5-n0-w0.restore"
    m12 = self.temp_dir / "job-s12-n0-w0.restore"
    m0 = self.temp_dir / "job-s0-n0-w0.restore"
    m5.symlink_to(d5)
    m12.symlink_to(d12)
    m0.touch()

    res = mtc_init.wait_and_process_restore_marker(
        self.temp_dir, timeout_seconds=1.0, poll_interval_seconds=0.01
    )
    self.assertEqual(res, (12, self.temp_dir / ".restore_12"))
    self.assertFalse(m5.exists())
    self.assertFalse(m0.exists())

  def test_wait_and_process_restore_marker_rejects_malformed(self) -> None:
    (self.temp_dir / "job-s5-n0-w0.restore").write_text("non-empty")
    with self.assertRaisesRegex(ValueError, "expected a symlink"):
      mtc_init.wait_and_process_restore_marker(
          self.temp_dir, timeout_seconds=0.2, poll_interval_seconds=0.01
      )

  def test_error_file_cleanup_tolerates_oserror(self) -> None:
    err_file = self.temp_dir / mtc_init.REPLICATOR_ERRORS_FILE
    err_file.write_text("transient warning")
    with mock.patch.object(pathlib.Path, "unlink", side_effect=OSError("busy")):
      self.assertIsNone(mtc_init.check_replicator_errors(self.temp_dir))


class GrainDataLoaderReseedTest(absltest.TestCase):
  """Tests deterministic GrainDataLoader reseeding after restore."""

  def test_reseed_rebuilds_iterator_with_step_offset_and_changes_batches(
      self,
  ) -> None:
    """Verifies `reseed(step)` yields deterministic step-dependent batches."""

    class _DummyTokenizer(base_tokenizer.BaseTokenizer):

      def encode(self, text: str, add_bos: bool = True, add_eos: bool = True):
        del text, add_bos, add_eos
        return [1, 2, 3, 4]

      def decode(self, token_ids):
        del token_ids
        return "x"

      def get_vocab_size(self) -> int:
        return 1024

    class _InMemoryTextSource:
      """In-memory deterministic text sequence dataset for reseed testing."""

      def __init__(self, num_items: int = 32) -> None:
        self._items = [
            data_dataset.TextSequence(
                input_ids=np.arange(i * 4, (i + 1) * 4, dtype=np.int64),
                labels=np.arange(i * 4, (i + 1) * 4, dtype=np.int64),
            )
            for i in range(num_items)
        ]

      def __len__(self) -> int:
        return len(self._items)

      def __getitem__(self, index: int) -> data_dataset.TextSequence:
        return self._items[index]

    class _InMemoryTextSourceConfig:

      def build(self, *, dataset_iteration_policy):
        del dataset_iteration_policy
        return _InMemoryTextSource()

    dl_cfg = data_loader.GrainDataLoader.Config(
        dataset=data_dataset.SingleDatasetConfig(
            source=_InMemoryTextSourceConfig()
        ),
        collator=data_collators.TextCollator.Config(),
        seed=42,
        shuffle=True,
        repeat=True,
    )
    tokenizer = _DummyTokenizer()
    initial_loader = dl_cfg.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=tokenizer,
        max_context_length=8,
        num_tokens_per_microbatch=16,
    )
    ramdisk = pathlib.Path(self.create_tempdir().full_path)
    pdims = _FakeParallelDims(torch.arange(1).reshape(1, 1, 1, 1, 1))
    pdims.dp_enabled = False
    trainer_cfg = tpu_job_config.TPUTrainerConfig(
        model=types.SimpleNamespace(max_context_length=8),
        training=titan_configs.TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=16,
        ),
        parallelism=titan_parallelism.ParallelismConfig(
            data_parallel_replicate_degree=1,
            enable_tpu_topo_mesh=True,
        ),
        dataloader=dl_cfg,
        checkpointer=checkpointer.CheckpointManager.Config(
            interval=5,
            last_save_model_only=False,
        ),
        mtc=_valid_mtc(ramdisk_dir=str(ramdisk)),
    )
    fake_engine = types.SimpleNamespace(
        model_config=None,
        parallelism_context=pdims,
        model_parts=[_TinyModel()],
        optim=types.SimpleNamespace(
            optimizers=_FakeOptimizers(),
            lr_schedulers=_FakeSchedulers(),
            ema=None,
        ),
        output_dir=trainer_cfg.dump_folder,
        checkpointer=None,
    )
    fake_trainer = types.SimpleNamespace(
        config=trainer_cfg,
        engine=fake_engine,
        dataloader=initial_loader,
        tokenizer=tokenizer,
    )
    mgr = mtc_dcp.build_trainer_mtc_checkpointer(fake_trainer)
    try:
      mgr._reseed_dataloader(25)  # pylint: disable=protected-access
      batches_a = [
          next(iter(fake_trainer.dataloader)).input.tolist()
          for _ in range(4)
      ]
      mgr._reseed_dataloader(25)  # pylint: disable=protected-access
      batches_b = [
          next(iter(fake_trainer.dataloader)).input.tolist()
          for _ in range(4)
      ]
      self.assertEqual(batches_a, batches_b)

      mgr._reseed_dataloader(99)  # pylint: disable=protected-access
      batches_c = [
          next(iter(fake_trainer.dataloader)).input.tolist()
          for _ in range(4)
      ]
      self.assertNotEqual(batches_a, batches_c)
    finally:
      mgr.close()
      fake_trainer.dataloader.close()


# Multi-process Gloo test workers (run via torch.multiprocessing.spawn).


def _worker_save_and_restore(
    rank: int, world_size: int, port: int, base_dir: str
) -> None:
  """Tests permuted-rank async/sync save, peer byte identity, and restore."""
  with _gloo_process_group(rank, world_size, port):
    local_world_size = 2
    host_idx = rank // local_world_size
    local_rank = rank % local_world_size
    ramdisk = pathlib.Path(base_dir) / f"host_{host_idx}" / "local"
    ramdisk.mkdir(parents=True, exist_ok=True)

    # Host 0: local_rank (0, 1) -> dp_shard (0, 1)
    # Host 1: local_rank (0, 1) -> dp_shard (1, 0)
    mesh = torch.tensor([0, 1, 3, 2], dtype=torch.int64).reshape(1, 2, 2, 1, 1)
    dp_shard = 0 if rank in (0, 3) else 1
    model = _TinyModel(value=11.0 if dp_shard == 0 else 33.0)
    optimizers = _FakeOptimizers(value=21.0 if dp_shard == 0 else 44.0)
    schedulers = _FakeSchedulers(last_epoch=7)
    train_state = _FakeTrainState(step=7, max_steps=100)
    dataloader = _FakeDataLoader(dp_rank=rank)
    pdims = _FakeParallelDims(mesh)

    with _fake_daemon(lambda d: (d / "job-s0-n0-w0.restore").touch()):
      mgr = _build_mtc_manager(
          ramdisk,
          world_size=world_size,
          rank=rank,
          local_world_size=local_world_size,
          async_mode="async",
          last_save_model_only=True,
          parallelism_context=pdims,
          model=model,
          optimizers=optimizers,
          lr_schedulers=schedulers,
          train_state=train_state,
          dataloader=dataloader,
      )
      assert mgr._topology.assume_data_parallelism == 2  # pylint: disable=protected-access
      assert mgr._topology.shard_slot == dp_shard  # pylint: disable=protected-access
      assert not mgr.load()

      # 1. Async save on step 1 with backup=True -> identical peer files.
      assert mgr.save(1, backup=True)
      mgr.maybe_wait_for_saving()

      step1_h0 = pathlib.Path(base_dir) / "host_0" / "local" / "1"
      step1_h1 = pathlib.Path(base_dir) / "host_1" / "local" / "1"
      dist.barrier()
      assert (step1_h0 / mtc_init.BACKUP_REQUESTED_FILE).is_file()
      assert (step1_h1 / mtc_init.BACKUP_REQUESTED_FILE).is_file()
      for k in range(local_world_size):
        assert not (step1_h0 / f".done_{k}").exists()
        assert _sha256(step1_h0 / f"__local_{k}.metadata") == _sha256(
            step1_h1 / f"__local_{k}.metadata"
        )
        assert _sha256(step1_h0 / f"__local_{k}_0.distcp") == _sha256(
            step1_h1 / f"__local_{k}_0.distcp"
        )
      assert _sha256(step1_h0 / "__local_0_0.distcp") != _sha256(
          step1_h0 / "__local_1_0.distcp"
      )

      # Verify pickle roundtrip of MTCFileSystemWriter for PROCESS async saves.
      writer = mtc_dcp.MTCFileSystemWriter(
          str(ramdisk / ".tmp_pickled"), shard_slot=local_rank
      )
      writer.reset(str(ramdisk / ".tmp_pickled_2"))
      unpickled = pickle.loads(pickle.dumps(writer))
      assert unpickled.storage_meta().save_id == "mtc"
      assert unpickled.shard_slot == local_rank

      # 2. Duplicate step 1 save must be rejected.
      try:
        mgr.save(1)
        raise AssertionError("Expected duplicate step 1 save to raise")
      except RuntimeError as exc:
        assert "already been saved" in str(exc)

      # 3. Last step with default last_save_model_only=True succeeds.
      assert mgr.save(2, last_step=True)
      dist.barrier()
      assert (ramdisk / "2").is_dir()

      # 4. Async save then immediate close() commits step 3 cleanly.
      assert mgr.save(3)
      mgr.close()
      dist.barrier()
      assert (ramdisk / "3").is_dir()
      assert not (ramdisk / ".tmp_3").exists()

    # 5. Restore host_0's step-1 dir onto both hosts (incl. reversed host_1).
    restore_ramdisk = (
        pathlib.Path(base_dir) / f"restore_host_{host_idx}" / "local"
    )
    restore_ramdisk.mkdir(parents=True, exist_ok=True)
    fresh_model = _TinyModel(value=-1.0)
    fresh_opts = _FakeOptimizers(value=-1.0)
    fresh_sched = _FakeSchedulers(last_epoch=-1)
    fresh_state = _FakeTrainState(step=0, max_steps=100)
    fresh_dl = _FakeDataLoader(dp_rank=rank)

    with _fake_daemon(
        lambda d: (d / f"job-s1-n{host_idx}-w0.restore").symlink_to(step1_h0)
    ):
      mgr2 = _build_mtc_manager(
          restore_ramdisk,
          world_size=world_size,
          rank=rank,
          local_world_size=local_world_size,
          parallelism_context=pdims,
          model=fresh_model,
          optimizers=fresh_opts,
          lr_schedulers=fresh_sched,
          train_state=fresh_state,
          dataloader=fresh_dl,
      )
      assert mgr2.load()
      assert torch.allclose(fresh_model.weight, model.weight)
      assert torch.allclose(fresh_opts.opt_tensor, optimizers.opt_tensor)
      assert fresh_sched.last_epoch == 7
      assert fresh_state.step == 7
      assert fresh_dl.reseeded_steps == [1]
      mgr2.close()


def _worker_error_propagation(
    rank: int, world_size: int, port: int, base_dir: str
) -> None:
  """Tests `replicator.failed` propagation in both `load()` and `save()`."""
  with _gloo_process_group(rank, world_size, port):
    local_world_size = 2
    host_idx = rank // local_world_size
    ramdisk = pathlib.Path(base_dir) / f"err_host_{host_idx}" / "local"
    ramdisk.mkdir(parents=True, exist_ok=True)
    pdims = _FakeParallelDims(torch.arange(world_size).reshape(1, 2, 2, 1, 1))

    def _daemon_wait_respecting_error_file(
        ramdisk_dir: pathlib.Path,
        *,
        timeout_seconds: float,
        check_for_errors: bool,
        poll_interval_seconds: float = 1.0,
    ) -> None:
      del timeout_seconds, poll_interval_seconds
      if not check_for_errors:
        return
      replicator_file = ramdisk_dir / mtc_init.REPLICATOR_FILE
      assert replicator_file.is_file(), f"Missing {replicator_file}"
      replicator_file.unlink()
      if fail_on_init and host_idx == 1:
        (ramdisk_dir / mtc_init.REPLICATOR_FAILED_FILE).write_text(
            "init io error"
        )
      failed_file = ramdisk_dir / mtc_init.REPLICATOR_FAILED_FILE
      if failed_file.is_file():
        msg = failed_file.read_text(encoding="utf-8")
        failed_file.unlink(missing_ok=True)
        raise RuntimeError(f"Multi-Tier Checkpointing failed: {msg}")
      (ramdisk_dir / "job-s0-n0-w0.restore").touch()

    # Phase 1: `_ensure_initialized()` failure on host 1 propagates to host 0.
    fail_on_init = True
    dist.barrier()

    with mock.patch.object(
        mtc_init,
        "wait_for_replicator_file_to_disappear",
        side_effect=_daemon_wait_respecting_error_file,
    ):
      mgr_init_fail = _build_mtc_manager(
          ramdisk,
          world_size=world_size,
          rank=rank,
          local_world_size=local_world_size,
          parallelism_context=pdims,
      )
      try:
        try:
          mgr_init_fail.load()
          raise AssertionError(f"rank {rank} unexpectedly succeeded on load()")
        except RuntimeError as exc:
          assert "Multi-Tier Checkpointing" in str(exc)
      finally:
        mgr_init_fail.close()

    dist.barrier()

    # Phase 2: `save()` failure when `replicator.failed` appears ONLY on host 1.
    with _fake_daemon(lambda d: (d / "job-s0-n0-w0.restore").touch()):
      mgr = _build_mtc_manager(
          ramdisk,
          world_size=world_size,
          rank=rank,
          local_world_size=local_world_size,
          parallelism_context=pdims,
      )
      assert not mgr.load()
      if rank == 2:
        (ramdisk / mtc_init.REPLICATOR_FAILED_FILE).write_text("disk io error")
      dist.barrier()
      try:
        mgr.save(1)
        raise AssertionError(f"rank {rank} unexpectedly succeeded on save()")
      except RuntimeError as exc:
        assert "Multi-Tier Checkpointing" in str(exc)

      # Phase 3: divergent RAMDisk step dir on host 1 propagates to host 0.
      if rank == 2:
        (ramdisk / "2").mkdir(exist_ok=True)
      dist.barrier()
      try:
        mgr.save(2)
        raise AssertionError(
            f"rank {rank} unexpectedly succeeded on divergent step 2"
        )
      except RuntimeError as exc:
        assert "already been saved" in str(exc)
      finally:
        mgr.close()


def _worker_multislice_stager_and_cold_start(
    rank: int, world_size: int, port: int, base_dir: str
) -> None:
  """Tests non-pinned stager, cold-start fallback, and process async save."""
  with _gloo_process_group(rank, world_size, port, MEGASCALE_NUM_SLICES="2"):
    ramdisk = pathlib.Path(base_dir) / "cold_ramdisk"
    ramdisk.mkdir(parents=True, exist_ok=True)
    init_dir = pathlib.Path(base_dir) / "initial_seed"
    model = _TinyModel(value=9.0)
    if rank == 0:
      init_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    dcp.save(
        checkpointer.ModelWrapper([model]).state_dict(),
        checkpoint_id=str(init_dir),
    )

    fresh_model = _TinyModel(value=0.0)
    dl = _FakeDataLoader(rank)
    with _fake_daemon(lambda d: (d / "job-s0-n0-w0.restore").touch()):
      mgr = _build_mtc_manager(
          ramdisk,
          world_size=world_size,
          rank=rank,
          async_mode="async_with_pinned_mem",
          initial_load_path=str(init_dir),
          initial_load_model_only=True,
          model=fresh_model,
          dataloader=dl,
      )
      stager = mgr._build_stager()  # pylint: disable=protected-access
      try:
        self_opts = stager._config  # pylint: disable=protected-access
        assert not self_opts.use_pinned_memory
        assert self_opts.use_shared_memory
        assert not self_opts.use_non_blocking_copy
      finally:
        stager.close()
      assert mgr.load()
      assert torch.allclose(fresh_model.weight, model.weight)
      assert not dl.reseeded_steps

      assert mgr.save(1)
      mgr.maybe_wait_for_staging()
      mgr.maybe_wait_for_saving()
      assert (ramdisk / "1" / "__local_0.metadata").is_file()
      assert (ramdisk / "1" / "__local_1.metadata").is_file()
      mgr.close()

    reloaded_model = _TinyModel(value=-1.0)
    restore_ramdisk = pathlib.Path(base_dir) / "cold_reload_ramdisk"
    restore_ramdisk.mkdir(parents=True, exist_ok=True)
    with _fake_daemon(
        lambda d: (d / "job-s1-n0-w0.restore").symlink_to(ramdisk / "1")
    ):
      mgr2 = _build_mtc_manager(
          restore_ramdisk,
          world_size=world_size,
          rank=rank,
          model=reloaded_model,
      )
      assert mgr2.load()
      assert torch.allclose(reloaded_model.weight, model.weight)
      mgr2.close()


def _worker_rank0_commit_error_propagates(
    rank: int, world_size: int, port: int, base_dir: str
) -> None:
  """Verifies multi-host `write_data` and rank-0 commit failures propagate."""
  with _gloo_process_group(rank, world_size, port):
    local_world_size = 2
    host_idx = rank // local_world_size
    ramdisk = pathlib.Path(base_dir) / f"err_commit_host_{host_idx}" / "local"
    ramdisk.mkdir(parents=True, exist_ok=True)
    pdims = _FakeParallelDims(torch.arange(world_size).reshape(1, 2, 2, 1, 1))

    real_replace = os.replace
    real_write_data = mtc_dcp.MTCFileSystemWriter.write_data

    def _failing_write_data(self: Any, plan: Any, planner: Any) -> Any:
      if rank == 3 and pathlib.Path(self.path).name in (".tmp_1", ".tmp_2"):
        raise OSError("simulated write_data error on rank 3")
      return real_write_data(self, plan, planner)

    def _failing_step_replace(src: Any, dst: Any) -> None:
      dst_name = pathlib.Path(dst).name
      if host_idx == 1 and dst_name in ("3", "4"):
        raise OSError(f"simulated commit error for {dst_name}")
      real_replace(src, dst)

    for step, async_mode, expected_host1_substr in (
        (1, "disabled", "simulated write_data error"),
        (2, "async", "simulated write_data error"),
        (3, "disabled", "simulated commit error"),
        (4, "async", "simulated commit error"),
    ):
      with (
          _fake_daemon(lambda d: (d / "job-s0-n0-w0.restore").touch()),
          mock.patch.object(
              mtc_dcp.MTCFileSystemWriter, "write_data", _failing_write_data
          ),
          mock.patch.object(os, "replace", side_effect=_failing_step_replace),
      ):
        mgr = _build_mtc_manager(
            ramdisk,
            world_size=world_size,
            rank=rank,
            local_world_size=local_world_size,
            async_mode=async_mode,
            parallelism_context=pdims,
        )
        assert not mgr.load()
        try:
          if host_idx == 1:
            try:
              mgr.save(step)
              mgr.maybe_wait_for_saving()
              raise AssertionError(
                  f"host 1 rank {rank} unexpectedly succeeded on step {step}"
              )
            except (OSError, RuntimeError) as exc:
              assert expected_host1_substr in str(exc)
          else:
            assert mgr.save(step)
            mgr.maybe_wait_for_saving()
            assert (ramdisk / str(step)).is_dir()
        finally:
          mgr.close()


def _worker_hsdp_dtensor_save_restore_and_mismatch(
    rank: int, world_size: int, port: int, base_dir: str
) -> None:
  """Tests 2D HSDP DTensor save/restore and shard-coverage rejection."""
  with _gloo_process_group(rank, world_size, port):
    local_world_size = 2
    host_idx = rank // local_world_size
    save_ramdisk = pathlib.Path(base_dir) / f"dt_save_host_{host_idx}" / "local"
    save_ramdisk.mkdir(parents=True, exist_ok=True)

    full_weight = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    save_mesh_2d = dist_device_mesh.DeviceMesh(
        "cpu",
        torch.tensor([[0, 1], [2, 3]], dtype=torch.int64),
        mesh_dim_names=("dp_replicate", "dp_shard"),
    )
    save_pdims = _FakeParallelDims(save_mesh_2d.mesh.reshape(1, 2, 2, 1, 1))
    save_dt = dist_tensor.distribute_tensor(
        full_weight.clone(),
        save_mesh_2d,
        [dist_tensor.Replicate(), dist_tensor.Shard(0)],
    )

    with _fake_daemon(lambda d: (d / "job-s0-n0-w0.restore").touch()):
      mgr = _build_mtc_manager(
          save_ramdisk,
          world_size=world_size,
          rank=rank,
          local_world_size=local_world_size,
          parallelism_context=save_pdims,
          model=_DTensorTinyModel(save_dt),
          optimizers=_FakeOptimizers(value=5.0),
          lr_schedulers=_FakeSchedulers(last_epoch=3),
          train_state=_FakeTrainState(step=3, max_steps=100),
      )
      assert not mgr.load()
      assert mgr.save(1)
      mgr.close()

    step1_dirs = {
        0: pathlib.Path(base_dir) / "dt_save_host_0" / "local" / "1",
        1: pathlib.Path(base_dir) / "dt_save_host_1" / "local" / "1",
    }
    dist.barrier()
    for slot in range(local_world_size):
      assert _sha256(step1_dirs[0] / f"__local_{slot}_0.distcp") == _sha256(
          step1_dirs[1] / f"__local_{slot}_0.distcp"
      )

    # Restore on swapped hosts and reversed local ranks on host 0.
    restore_mesh_2d = dist_device_mesh.DeviceMesh(
        "cpu",
        torch.tensor([[2, 3], [1, 0]], dtype=torch.int64),
        mesh_dim_names=("dp_replicate", "dp_shard"),
    )
    restore_pdims = _FakeParallelDims(
        restore_mesh_2d.mesh.reshape(1, 2, 2, 1, 1)
    )
    fresh_dt = dist_tensor.distribute_tensor(
        torch.zeros_like(full_weight),
        restore_mesh_2d,
        [dist_tensor.Replicate(), dist_tensor.Shard(0)],
    )
    fresh_model = _DTensorTinyModel(fresh_dt)
    restore_ramdisk = (
        pathlib.Path(base_dir) / f"dt_restore_host_{host_idx}" / "local"
    )
    restore_ramdisk.mkdir(parents=True, exist_ok=True)
    expected_canonical_node_rank = 1 - host_idx

    with _fake_daemon(
        lambda d: (
            d / f"job-s1-n{expected_canonical_node_rank}-w0.restore"
        ).symlink_to(step1_dirs[expected_canonical_node_rank])
    ):
      mgr2 = _build_mtc_manager(
          restore_ramdisk,
          world_size=world_size,
          rank=rank,
          local_world_size=local_world_size,
          parallelism_context=restore_pdims,
          model=fresh_model,
      )
      assert mgr2.load()
      expected_slice = full_weight[0:4] if rank in (1, 2) else full_weight[4:8]
      assert torch.allclose(fresh_model.weight.to_local(), expected_slice)
      mgr2.close()

    corrupt_dir = pathlib.Path(base_dir) / "dt_corrupt_host1"
    if rank == 0:
      shutil.copytree(step1_dirs[1], corrupt_dir)
      (corrupt_dir / "__local_1.metadata").unlink()
    dist.barrier()

    # Negative restore checks:
    # 1) `[Replicate(), Shard(1)]` mismatch on all ranks.
    # 2) 1D 4-way `[Shard(0)]` (`parallelism_context=None`) where ranks 1 & 2 lack
    #    exact saved chunk equality -> all ranks fail without deadlocking.
    # 3) Missing metadata on host 1 only -> host 0 also fails & preserves link.
    mesh_1d = dist_device_mesh.DeviceMesh(
        "cpu", torch.arange(world_size), mesh_dim_names=("dp_shard",)
    )
    negative_cases = (
        (
            "bad_a",
            dist_tensor.distribute_tensor(
                torch.zeros_like(full_weight),
                save_mesh_2d,
                [dist_tensor.Replicate(), dist_tensor.Shard(1)],
            ),
            save_pdims,
            lambda h: step1_dirs[h],
            "shard coverage mismatch",
        ),
        (
            "bad_b",
            dist_tensor.distribute_tensor(
                torch.zeros_like(full_weight),
                mesh_1d,
                [dist_tensor.Shard(0)],
            ),
            None,
            lambda h: step1_dirs[h],
            "shard coverage mismatch",
        ),
        (
            "bad_c",
            dist_tensor.distribute_tensor(
                torch.zeros_like(full_weight),
                save_mesh_2d,
                [dist_tensor.Replicate(), dist_tensor.Shard(0)],
            ),
            save_pdims,
            lambda h: step1_dirs[0] if h == 0 else corrupt_dir,
            "metadata is None" if rank == 3 else "Multi-Tier Checkpointing",
        ),
    )
    for tag, dt_tensor, pdims, dir_for_host, expected_substr in negative_cases:
      bad_ramdisk = pathlib.Path(base_dir) / f"dt_{tag}_host_{host_idx}"
      bad_ramdisk.mkdir(parents=True, exist_ok=True)
      with _fake_daemon(
          lambda d, target=dir_for_host(host_idx): (
              d / f"job-s1-n{host_idx}-w0.restore"
          ).symlink_to(target)
      ):
        mgr_bad = _build_mtc_manager(
            bad_ramdisk,
            world_size=world_size,
            rank=rank,
            local_world_size=local_world_size,
            parallelism_context=pdims,
            model=_DTensorTinyModel(dt_tensor),
        )
        try:
          try:
            mgr_bad.load()
            raise AssertionError(
                f"rank {rank} unexpectedly succeeded for negative case {tag}"
            )
          except (
              OSError,
              ValueError,
              RuntimeError,
              dcp_api.CheckpointException,
          ) as exc:
            assert expected_substr in str(exc), f"{tag}: {exc}"
          assert (bad_ramdisk / ".restore_1").is_symlink()
        finally:
          mgr_bad.close()


class MTCDistributedCPUCheckpointerTest(parameterized.TestCase):
  """Multi-process CPU tests for `MTCCheckpointManager`."""

  def test_allows_dataloader_in_exclude_from_loading(self) -> None:
    """Verifies exclude_from_loading=['dataloader'] works with MTC."""
    ramdisk = pathlib.Path(self.create_tempdir().full_path)
    with _fake_daemon(lambda d: (d / "job-s0-n0-w0.restore").touch()):
      mgr = _build_mtc_manager(
          ramdisk, interval=5, exclude_from_loading=["dataloader"]
      )
      try:
        self.assertFalse(mgr.load())
        loaded_states = mgr._states_to_load(model_only=False)  # pylint: disable=protected-access
        self.assertNotIn("dataloader", loaded_states)
      finally:
        mgr.close()

    mgr_bad = _build_mtc_manager(
        ramdisk,
        interval=5,
        exclude_from_loading=["dataloader", "unknown_key"],
    )
    try:
      with self.assertRaisesRegex(ValueError, "unknown_key not found"):
        mgr_bad._states_to_load(model_only=False)  # pylint: disable=protected-access
    finally:
      mgr_bad.close()

  def test_cold_start_full_initial_load_reseeds_dataloader(self) -> None:
    """Verifies cold-start full initial_load_path reseeds dataloader once."""
    root = pathlib.Path(self.create_tempdir().full_path)
    init_dir = root / "init_full"
    model = _TinyModel(value=6.0)
    dcp.save(
        {
            **checkpointer.ModelWrapper([model]).state_dict(),
            checkpointer.OPTIMIZER: _FakeOptimizers(value=5.5),
            checkpointer.LR_SCHEDULER: _FakeSchedulers(last_epoch=7),
            "train_state": _FakeTrainState(step=7, max_steps=100),
        },
        checkpoint_id=str(init_dir),
        no_dist=True,
    )

    ramdisk_full = root / "ramdisk_full"
    ramdisk_full.mkdir()
    fresh_state = _FakeTrainState(step=0, max_steps=100)
    fresh_dl = _FakeDataLoader(dp_rank=0)
    with _fake_daemon(lambda d: (d / "job-s0-n0-w0.restore").touch()):
      mgr = _build_mtc_manager(
          ramdisk_full,
          initial_load_path=str(init_dir),
          initial_load_model_only=False,
          train_state=fresh_state,
          dataloader=fresh_dl,
      )
      try:
        self.assertTrue(mgr.load())
        self.assertEqual(fresh_state.step, 7)
        self.assertEqual(fresh_dl.reseeded_steps, [7])
      finally:
        mgr.close()

    ramdisk_model_only = root / "ramdisk_model_only"
    ramdisk_model_only.mkdir()
    model_only_state = _FakeTrainState(step=0, max_steps=100)
    model_only_dl = _FakeDataLoader(dp_rank=0)
    with _fake_daemon(lambda d: (d / "job-s0-n0-w0.restore").touch()):
      mgr_mo = _build_mtc_manager(
          ramdisk_model_only,
          initial_load_path=str(init_dir),
          initial_load_model_only=True,
          train_state=model_only_state,
          dataloader=model_only_dl,
      )
      try:
        self.assertTrue(mgr_mo.load())
        self.assertEqual(model_only_state.step, 0)
        self.assertEqual(model_only_dl.reseeded_steps, [])
      finally:
        mgr_mo.close()

  def test_rank0_commit_error_propagates_without_deadlock(self) -> None:
    """Verifies multi-host write_data and commit errors wake sibling ranks."""
    with tempfile.TemporaryDirectory() as tmp:
      mp.spawn(
          _worker_rank0_commit_error_propagates,
          args=(4, _free_port(), tmp),
          nprocs=4,
          join=True,
      )

  def test_validate_restored_step_runs_before_dcp_load_and_preserves_restore_dir(
      self,
  ) -> None:
    """Verifies `_validate_restored_step` fires before `dcp.load` or cleanup."""
    ramdisk = pathlib.Path(self.create_tempdir().full_path)
    step10_dir = ramdisk / "10"
    step10_dir.mkdir()
    with (
        _fake_daemon(
            lambda d: (d / "job-s10-n0-w0.restore").symlink_to(step10_dir)
        ),
        mock.patch.object(
            dcp, "load", side_effect=AssertionError("dcp.load should not run")
        ) as mock_dcp_load,
    ):
      mgr = _build_mtc_manager(
          ramdisk,
          interval=5,
          last_save_model_only=True,
          train_state=_FakeTrainState(step=0, max_steps=10),
      )
      try:
        mgr._validate_restored_step(9)  # pylint: disable=protected-access
        with self.assertRaisesRegex(ValueError, "Increase --training.steps"):
          mgr._validate_restored_step(10)  # pylint: disable=protected-access
        with self.assertRaisesRegex(ValueError, "Increase --training.steps"):
          mgr.load()
        mock_dcp_load.assert_not_called()
        self.assertTrue((ramdisk / ".restore_10").is_symlink())
      finally:
        mgr.close()

  def test_save_replaces_stale_tmp_symlink_and_regular_file(self) -> None:
    """Verifies save clears dangling/dir symlinks and files at .tmp_<step>."""
    ramdisk = pathlib.Path(self.create_tempdir().full_path)
    target_dir = pathlib.Path(self.create_tempdir().full_path)
    sentinel = target_dir / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with _fake_daemon(lambda d: (d / "job-s0-n0-w0.restore").touch()):
      mgr = _build_mtc_manager(ramdisk)
      try:
        self.assertFalse(mgr.load())

        (ramdisk / ".tmp_1").symlink_to(ramdisk / "nonexistent_target")
        mgr.save(1)
        self.assertTrue((ramdisk / "1").is_dir())
        self.assertFalse((ramdisk / ".tmp_1").is_symlink())
        self.assertFalse((ramdisk / ".tmp_1").exists())

        (ramdisk / ".tmp_2").symlink_to(target_dir)
        mgr.save(2)
        self.assertTrue((ramdisk / "2").is_dir())
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

        (ramdisk / ".tmp_3").write_text("stale file", encoding="utf-8")
        mgr.save(3)
        self.assertTrue((ramdisk / "3").is_dir())
      finally:
        mgr.close()

  @parameterized.named_parameters(
      ("save_and_restore", _worker_save_and_restore, 4),
      ("replicator_failed_propagation", _worker_error_propagation, 4),
      (
          "multislice_stager_and_cold_start",
          _worker_multislice_stager_and_cold_start,
          2,
      ),
      (
          "hsdp_dtensor_save_restore_and_mismatch",
          _worker_hsdp_dtensor_save_restore_and_mismatch,
          4,
      ),
  )
  def test_distributed_worker(self, worker_fn: Any, world_size: int) -> None:
    """Spawns a multi-process Gloo test worker."""
    with tempfile.TemporaryDirectory() as tmp:
      mp.spawn(
          worker_fn,
          args=(world_size, _free_port(), tmp),
          nprocs=world_size,
          join=True,
      )


if __name__ == "__main__":
  mp.set_start_method("spawn", force=True)  # pyrefly: ignore[missing-attribute]
  absltest.main()
