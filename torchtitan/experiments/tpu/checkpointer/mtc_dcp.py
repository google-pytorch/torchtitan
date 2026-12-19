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

"""Multi-Tier Checkpointing storage backend and manager for TorchTitan."""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import logging
import math
import os
import pathlib
import threading
import time
from typing import Any, Callable, Iterator, cast
import warnings

import torch
from torch import nn
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import default_planner
from torch.distributed.checkpoint import filesystem
from torch.distributed.checkpoint import metadata
from torch.distributed.checkpoint import planner
from torch.distributed.checkpoint import staging
from torch.distributed.checkpoint import state_dict_saver
from torch.distributed.tensor import DTensor
from torchtitan import distributed
from torchtitan.components import optim as optimizer
from torchtitan.components.checkpointer import base as ckpt_base
from torchtitan.components.checkpointer import dcp as ckpt_dcp
from torchtitan.components.data import loader
from torchtitan.experiments.tpu.checkpointer import mtc_config as mtc_config_lib
from torchtitan.experiments.tpu.checkpointer import mtc_init
from torchtitan.experiments.tpu.checkpointer.time_block import TimeBlock
from torchtitan.experiments.tpu.distributed import cloud_distributed_utils
from torchtitan.observability import structured_logger as sl
from torchtitan.models.base import state_dict_adapter
from torchtitan.tools.garbage_collector import GarbageCollector as GarbageCollection

logger = logging.getLogger(__name__)


class MTCFileSystemWriter(filesystem.FileSystemWriter):
  """FileSystemWriter writing host-local, byte-identical DCP artifacts.

  Every host writes `__local_<shard_slot>_0.distcp` and
  `__local_<shard_slot>.metadata` with a fixed `save_id` and empty
  `checkpoint_id` so peer `dp_replicate` hosts produce identical hashes.
  """

  def __init__(
      self,
      path: str | os.PathLike[str],
      *,
      shard_slot: int,
      save_id: str = "mtc",
      **kwargs: Any,
  ) -> None:
    """Initializes the Multi-Tier Checkpointing storage writer."""
    kwargs.setdefault("single_file_per_rank", True)
    kwargs.setdefault("sync_files", False)
    kwargs.pop("_extensions", None)
    super().__init__(path=path, _extensions=None, **kwargs)
    self.shard_slot = shard_slot
    self._fixed_save_id = save_id
    self.save_id = save_id

  def reset(self, checkpoint_id: str | os.PathLike[str] | None = None) -> None:
    super().reset(checkpoint_id)
    # DCP invokes reset() in async spawn workers; re-pin save_id each time.
    self.save_id = self._fixed_save_id

  def set_up_storage_writer(
      self, is_coordinator: bool, *args: Any, **kwargs: Any
  ) -> None:
    super().set_up_storage_writer(is_coordinator, *args, **kwargs)
    if not self.use_collectives:
      # Under `no_dist=True` PyTorch passes rank=0 on all ranks, so pin
      # `self.rank` to `shard_slot` to avoid `__0.metadata.tmp` races.
      self.rank = self.shard_slot

  def prepare_local_plan(self, plan: Any) -> Any:
    plan = super().prepare_local_plan(plan)
    if not self.use_collectives:
      plan = dataclasses.replace(
          plan,
          storage_data=filesystem._StoragePrefix(f"__local_{self.shard_slot}_"),  # pylint: disable=protected-access
      )
    return plan

  def _get_metadata_path(
      self, rank: int | None = None
  ) -> str | os.PathLike[str]:
    if not self.use_collectives and rank is not None:
      return self.fs.concat_path(
          self.path, f"__local_{self.shard_slot}.metadata"
      )
    return super()._get_metadata_path(rank)

  def storage_meta(self) -> metadata.StorageMeta:
    return metadata.StorageMeta(checkpoint_id="", save_id=self._fixed_save_id)


class MTCFileSystemReader(filesystem.FileSystemReader):
  """FileSystemReader matching `MTCFileSystemWriter` local filenames."""

  def __init__(
      self,
      path: str | os.PathLike[str],
      *,
      shard_slot: int,
      **kwargs: Any,
  ) -> None:
    """Initializes the Multi-Tier Checkpointing storage reader."""
    super().__init__(path=path, **kwargs)
    self.shard_slot = shard_slot

  def _get_metadata_path(
      self, rank: int | None = None
  ) -> str | os.PathLike[str]:
    if rank is not None:
      return self.fs.concat_path(
          self.path, f"__local_{self.shard_slot}.metadata"
      )
    return super()._get_metadata_path(rank)


class _MTCLoadPlanner(default_planner.DefaultLoadPlanner):
  """`DefaultLoadPlanner` that verifies exact saved-chunk equality per shard."""

  def create_local_plan(self) -> planner.LoadPlan:
    plan = super().create_local_plan()
    if self.metadata is None:
      return plan

    for fqn, obj in self.state_dict.items():
      md = self.metadata.state_dict_metadata.get(fqn)
      if not isinstance(md, metadata.TensorStorageMetadata):
        continue
      if isinstance(obj, DTensor) and obj.device_mesh.get_coordinate() is None:
        continue
      if hasattr(obj, "__create_chunk_list__"):
        local_chunks = list(obj.__create_chunk_list__())
      elif hasattr(obj, "local_shards"):
        local_chunks = [
            metadata.ChunkStorageMetadata(
                offsets=torch.Size(shard.metadata.shard_offsets),
                sizes=torch.Size(shard.metadata.shard_sizes),
            )
            for shard in obj.local_shards()
        ]
      elif isinstance(obj, torch.Tensor):
        local_chunks = [
            metadata.ChunkStorageMetadata(
                offsets=torch.Size([0] * obj.ndim), sizes=obj.size()
            )
        ]
      else:
        continue

      saved = {(c.offsets, c.sizes) for c in md.chunks}
      for chunk in local_chunks:
        if (
            math.prod(chunk.sizes) > 0
            and (chunk.offsets, chunk.sizes) not in saved
        ):
          raise ValueError(
              f"Multi-Tier Checkpointing shard coverage mismatch for {fqn}:"
              f" expected chunk offsets={tuple(chunk.offsets)}"
              f" sizes={tuple(chunk.sizes)}, saved chunks={md.chunks}. Check"
              " parallelism, mesh topology, or host mapping."
          )
    return plan


@dataclasses.dataclass(slots=True)
class _PendingCommit:
  """Tracks local-host async completion and atomic commit state."""

  step: int
  tmp_dir: pathlib.Path
  final_dir: pathlib.Path
  backup: bool
  local_done_event: threading.Event = dataclasses.field(
      default_factory=threading.Event
  )
  stop_event: threading.Event = dataclasses.field(
      default_factory=threading.Event
  )
  commit_lock: threading.Lock = dataclasses.field(
      default_factory=threading.Lock
  )
  committed: bool = False
  error: BaseException | None = None
  commit_thread: threading.Thread | None = None


def _read_int_env(name: str, default: int) -> int:
  raw = os.environ.get(name)
  if raw is None or not raw.strip():
    return default
  return int(raw)


def _commit_tmp_directory_once(
    pending: _PendingCommit,
    *,
    local_world_size: int,
) -> None:
  """Cleans `.done_*` sentinels, marks backup if requested, and renames dir."""
  with pending.commit_lock:
    if pending.committed:
      return
    for rank in range(local_world_size):
      done_file = pending.tmp_dir / f".done_{rank}"
      done_file.unlink(missing_ok=True)
    if pending.backup:
      (pending.tmp_dir / mtc_init.BACKUP_REQUESTED_FILE).touch()
    os.replace(pending.tmp_dir, pending.final_dir)
    pending.committed = True
    logger.info(
        "Committed Multi-Tier Checkpointing step %s at %s (backup=%s).",
        pending.step,
        pending.final_dir,
        pending.backup,
    )


def _watch_and_commit_step(
    pending: _PendingCommit,
    *,
    local_world_size: int,
    poll_interval_seconds: float = 0.05,
) -> None:
  """Polls for all local ranks' `.done_*` files and commits the step dir."""
  done_files = [
      pending.tmp_dir / f".done_{rank}" for rank in range(local_world_size)
  ]
  while not pending.stop_event.is_set() and pending.error is None:
    if all(path.exists() for path in done_files):
      try:
        _commit_tmp_directory_once(pending, local_world_size=local_world_size)
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        logger.exception(
            "Failed committing Multi-Tier Checkpointing step %s.",
            pending.step,
        )
        pending.error = exc
        pending.local_done_event.set()
      return
    pending.stop_event.wait(poll_interval_seconds)


@contextlib.contextmanager
def _suppress_no_dist_warning() -> Iterator[None]:
  """Suppresses DCP's expected single-rank notice when `no_dist=True`."""
  with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=(
            r"torch\.distributed is disabled, unavailable or uninitialized.*"
        ),
    )
    yield


def _export_value(val: Any, export_dtype: torch.dtype) -> Any:
  if (
      isinstance(val, torch.Tensor)
      and val.is_floating_point()
      and val.dtype != export_dtype
  ):
    return val.to(export_dtype)
  return val


class MTCCheckpointManager(ckpt_dcp.CheckpointManager):
  """Checkpoint manager integrating TorchTitan with Multi-Tier Checkpointing.

  Coordinates local RAMDisk staging, atomic per-host commits, explicit backup
  markers, restore handshake, and cross-rank error propagation.
  """

  def __init__(
      self,
      config: ckpt_dcp.CheckpointManager.Config,
      *,
      mtc_config: mtc_config_lib.MTCConfig,
      dataloader: loader.BaseDataLoader | None,
      model_parts: list[nn.Module],
      optimizers: optimizer.OptimizersContainer,
      lr_schedulers: optimizer.LRSchedulersContainer,
      ema: Any = None,
      states: dict[str, Any],
      sd_adapter: state_dict_adapter.BaseStateDictAdapter | None,
      base_folder: str = "",
      parallelism_context: distributed.ParallelismContext | None = None,
      reseed_dataloader: (
          Callable[[int], loader.BaseDataLoader | None] | None
      ) = None,
      local_pg: dist.ProcessGroup | None = None,
      global_pg: dist.ProcessGroup | None = None,
      world_size: int | None = None,
      global_rank: int | None = None,
      local_world_size: int | None = None,
      local_rank: int | None = None,
      poll_interval_seconds: float = 1.0,
  ) -> None:
    """Initializes `MTCCheckpointManager` without blocking on the handshake."""
    del base_folder
    if not mtc_config.enable:
      raise ValueError(
          "MTCCheckpointManager requires mtc.enable=True."
      )
    self._mtc_config = mtc_config
    self._mtc_config.validate(config)

    if config.keep_latest_k > 0 or config.purge_exempt is not None:
      logger.warning(
          "Multi-Tier Checkpointing manages RAMDisk garbage collection;"
          " checkpoint.keep_latest_k and checkpoint.purge_exempt are ignored."
      )
    if config.last_save_model_only:
      logger.warning(
          "Multi-Tier Checkpointing is running with"
          " checkpoint.last_save_model_only=True: once the final model-only"
          " checkpoint replicates, Multi-Tier Checkpointing garbage-collects"
          " the preceding full-state step (making the latest checkpoint"
          " non-resumable if training.steps increases); export_dtype=%s affects"
          " RAMDisk footprint; and GCS backups store content-addressed shards"
          " rather than a standard export.",
          config.export_dtype,
      )

    exclude_from_loading = [
        key
        for key in config.exclude_from_loading
        if key != ckpt_base.DATALOADER
    ]
    sanitized_config = dataclasses.replace(
        config,
        keep_latest_k=0,
        purge_exempt=None,
        exclude_from_loading=exclude_from_loading,
    )
    super().__init__(
        config=sanitized_config,
        model_parts=model_parts,
        optimizers=optimizers,
        lr_schedulers=lr_schedulers,
        ema=ema,
        extra_states=states,
        sd_adapter=sd_adapter,
        base_folder="",
    )

    self.folder = self._mtc_config.ramdisk_dir
    self._ramdisk_dir = pathlib.Path(self.folder)
    self._poll_interval_seconds = poll_interval_seconds
    self._commit_poll_interval_seconds = min(0.05, poll_interval_seconds)
    self._dataloader = dataloader
    self._reseed_dataloader_fn = reseed_dataloader
    self.states.pop(ckpt_base.DATALOADER, None)

    dist_initialized = dist.is_available() and dist.is_initialized()
    if world_size is None:
      world_size = (
          dist.get_world_size()
          if dist_initialized
          else _read_int_env("WORLD_SIZE", 1)
      )
    if global_rank is None:
      global_rank = (
          dist.get_rank() if dist_initialized else _read_int_env("RANK", 0)
      )
    if local_world_size is None:
      local_world_size = _read_int_env("LOCAL_WORLD_SIZE", world_size)
    if local_rank is None:
      local_rank = _read_int_env("LOCAL_RANK", global_rank % local_world_size)

    self._world_size = world_size
    self._global_rank = global_rank
    self._local_world_size = local_world_size
    self._local_rank = local_rank
    self._is_local_rank_0 = self._local_rank == 0
    self._is_multi_slice = cloud_distributed_utils.is_multi_slice()

    if global_pg is not None:
      self.pg = global_pg
    elif self.pg is None and dist_initialized:
      self.pg = cast(dist.ProcessGroup, dist.new_group(backend="gloo"))

    self._local_pg = local_pg
    if self._local_pg is None and dist_initialized:
      num_hosts = self._world_size // self._local_world_size
      torchrun_node_rank = self._global_rank // self._local_world_size
      for host_idx in range(num_hosts):
        host_ranks = list(
            range(
                host_idx * self._local_world_size,
                (host_idx + 1) * self._local_world_size,
            )
        )
        pg = cast(
            dist.ProcessGroup, dist.new_group(ranks=host_ranks, backend="gloo")
        )
        if host_idx == torchrun_node_rank:
          self._local_pg = pg

    self._topology = mtc_init.derive_mtc_topology(
        parallelism_context,
        world_size=self._world_size,
        global_rank=self._global_rank,
        local_world_size=self._local_world_size,
    )
    self._job_name = mtc_init.resolve_job_name(self._mtc_config.job_name)
    self._initialized = False
    self._pending_commit: _PendingCommit | None = None
    self._saved_steps: set[int] = set()
    self._in_flight_step: int | None = None

    logger.info(
        "Multi-Tier Checkpointing configured: ramdisk=%s, job=%s,"
        " node_rank=%s/%s, local_rank=%s/%s, shard_slot=%s, assume_dp=%s.",
        self._ramdisk_dir,
        self._job_name,
        self._topology.node_rank,
        self._topology.num_nodes,
        self._local_rank,
        self._local_world_size,
        self._topology.shard_slot,
        self._topology.assume_data_parallelism,
    )

  def _barrier_local(self) -> None:
    if self._local_pg is not None and dist.get_world_size(self._local_pg) > 1:
      dist.barrier(group=self._local_pg)

  def _broadcast_local(self, values: list[Any]) -> list[Any]:
    if self._local_pg is not None and dist.get_world_size(self._local_pg) > 1:
      src_rank = dist.get_process_group_ranks(self._local_pg)[0]
      dist.broadcast_object_list(values, src=src_rank, group=self._local_pg)
    return values

  def _run_on_local_rank_0(self, fn: Callable[[], None]) -> None:
    """Runs `fn` on local rank 0 and broadcasts any failure to local peers."""
    local_error: BaseException | None = None
    if self._is_local_rank_0:
      try:
        fn()
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        local_error = exc
    mtc_init.propagate_error(
        local_error,
        local_pg=self._local_pg,
        peer_error_prefix="Multi-Tier Checkpointing failed on local rank 0",
    )

  def _ensure_initialized(self) -> tuple[int, pathlib.Path] | None:
    """Runs the `replicator.yaml` handshake once and processes `.restore`."""
    if self._initialized:
      return None

    generation = mtc_init.mint_and_broadcast_generation(self.pg)
    yaml_content = mtc_init.render_replicator_yaml(
        job_name=self._job_name,
        topology=self._topology,
        backup_interval_minutes=self._mtc_config.backup_interval_minutes,
        backup_interval_steps=self._mtc_config.backup_interval_steps,
        generation=generation,
    )

    restore_info: tuple[int, pathlib.Path] | None = None
    handshake_error: BaseException | None = None
    if self._is_local_rank_0:
      try:
        # First wait: ensure any leftover `replicator.yaml` from a previous run
        # on the shared RAMDisk has been consumed before we clean up stale
        # artifacts and write our own. Ignore `replicator.errors`/`.failed` here
        # because they may belong to the prior job and are cleared next.
        mtc_init.wait_for_replicator_file_to_disappear(
            self._ramdisk_dir,
            timeout_seconds=self._mtc_config.handshake_timeout_seconds,
            check_for_errors=False,
            poll_interval_seconds=self._poll_interval_seconds,
        )
        mtc_init.cleanup_stale_local_artifacts(self._ramdisk_dir)
        mtc_init.write_replicator_yaml(self._ramdisk_dir, yaml_content)
        # Second wait: wait for the Multi-Tier Checkpointing service to consume
        # our newly written `replicator.yaml`, checking for errors so any
        # startup or config failure for this run surfaces immediately.
        mtc_init.wait_for_replicator_file_to_disappear(
            self._ramdisk_dir,
            timeout_seconds=self._mtc_config.handshake_timeout_seconds,
            check_for_errors=True,
            poll_interval_seconds=self._poll_interval_seconds,
        )
        restore_info = mtc_init.wait_and_process_restore_marker(
            self._ramdisk_dir,
            timeout_seconds=self._mtc_config.restore_timeout_seconds,
            poll_interval_seconds=self._poll_interval_seconds,
        )
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        handshake_error = exc

    mtc_init.propagate_error(
        handshake_error,
        local_pg=self._local_pg,
        global_pg=self.pg,
        peer_error_prefix="Multi-Tier Checkpointing initialization failed",
    )

    step_payload: int | None = None if restore_info is None else restore_info[0]
    path_payload: str | None = (
        None if restore_info is None else str(restore_info[1])
    )
    step_payload, path_payload = self._broadcast_local(
        [step_payload, path_payload]
    )
    self._initialized = True
    if step_payload is None or path_payload is None:
      return None
    return int(step_payload), pathlib.Path(path_payload)

  def _find_load_step(self, folder: str = "") -> int:
    del folder
    return -1

  def _validate_restored_step(self, restore_step: int) -> None:
    train_state = self.states.get(ckpt_base.TRAIN_STATE)
    trainer_cfg = getattr(train_state, "config", None)
    training_cfg = getattr(trainer_cfg, "training", None)
    max_steps = getattr(training_cfg, "steps", None)
    if max_steps is not None and restore_step >= max_steps:
      raise ValueError(
          f"Restored Multi-Tier Checkpointing step ({restore_step}) has already"
          f" reached training.steps ({max_steps}). Increase --training.steps"
          " to continue training."
      )

  def _reseed_dataloader(self, step: int) -> None:
    if step <= 0:
      return
    if self._reseed_dataloader_fn is not None:
      new_dataloader = self._reseed_dataloader_fn(step)
      if new_dataloader is not None:
        self._dataloader = new_dataloader
    elif self._dataloader is not None and hasattr(self._dataloader, "reseed"):
      self._dataloader.reseed(step)

  @torch.no_grad()
  def load(self, step: int = -1) -> bool:
    """Initializes Multi-Tier Checkpointing and restores if a checkpoint exists."""
    if step != -1:
      raise ValueError(
          "Multi-Tier Checkpointing does not support explicit"
          f" checkpoint.load_step={step}."
      )

    restore_info = self._ensure_initialized()
    if restore_info is None:
      loaded = super().load(step=-1)
      if loaded and not self.initial_load_model_only:
        train_state = self.states.get(ckpt_base.TRAIN_STATE)
        restored_step = getattr(
            train_state, "num_completed_steps", getattr(train_state, "step", 0)
        )
        if isinstance(restored_step, int):
          self._reseed_dataloader(restored_step)
      return loaded

    with sl.log_trace_span("checkpoint_load"):
      restore_step, restore_dir = restore_info
      self._validate_restored_step(restore_step)
      load_states = self._states_to_load(model_only=False)
      state_dict = self._flattened_model_states_sd(load_states)
      reader = MTCFileSystemReader(
          str(restore_dir), shard_slot=self._topology.shard_slot
      )

      load_error: BaseException | None = None
      with TimeBlock(
          f"Load Multi-Tier Checkpointing step {restore_step} from"
          f" {restore_dir}"
      ):
        try:
          # Execute each rank's local read independently (`no_dist=True`) and
          # synchronize any load/coverage failures explicitly below.
          with _suppress_no_dist_warning():
            dcp.load(
                state_dict,
                storage_reader=reader,
                planner=_MTCLoadPlanner(),
                no_dist=True,
            )
          if ckpt_base.MODEL in load_states:
            load_states[ckpt_base.MODEL].load_state_dict(state_dict)
          if (
              ckpt_base.MODEL in load_states
              and ckpt_base.EMA in self.states
              and ckpt_base.EMA not in load_states
          ):
            self.states[ckpt_base.EMA].load_state_dict({})
          GarbageCollection.collect("GC collection for checkpoint loading.")
        except BaseException as exc:  # pylint: disable=broad-exception-caught
          load_error = exc

      mtc_init.propagate_error(
          load_error,
          local_pg=self._local_pg,
          global_pg=self.pg,
          peer_error_prefix="Multi-Tier Checkpointing load failed on peer rank",
      )

      self._barrier_local()
      self._run_on_local_rank_0(lambda: mtc_init.remove_path(restore_dir))

      self._saved_steps.add(restore_step)
      self._reseed_dataloader(restore_step)

      return True

  def _should_save(
      self,
      curr_step: int,
      last_step: bool = False,
      backup: bool = False,
  ) -> bool:
    if self.load_only:
      return False
    if backup:
      return True
    return super()._should_save(curr_step, last_step)

  def _purge_stale_checkpoints(
      self,
      *,
      saving_step: int,
      staging_dir_prefix: str | None = None,
  ) -> None:
    del saving_step, staging_dir_prefix
    # Multi-Tier Checkpointing owns RAMDisk retention and garbage collection.

  def _state_dict_for_save(self, *, last_step: bool) -> dict[str, Any]:
    if last_step and self.last_save_model_only:
      model_sd = self.states[ckpt_base.MODEL].state_dict()
      return {
          key: _export_value(val, self.export_dtype)
          for key, val in model_sd.items()
      }
    return self._flattened_model_states_sd()

  def _build_stager(self) -> staging.DefaultStager:
    if self._is_multi_slice:
      # Multi-slice MegaScale PJRT does not support pinned host memory.
      options = staging.StagingOptions(
          use_pinned_memory=False,
          use_shared_memory=True,
          use_async_staging=True,
          use_non_blocking_copy=False,
      )
    else:
      options = staging.StagingOptions(
          use_pinned_memory=True,
          use_shared_memory=True,
          use_async_staging=True,
          use_non_blocking_copy=True,
      )
    return staging.DefaultStager(options)

  @torch.no_grad()
  def save(
      self,
      curr_step: int,
      last_step: bool = False,
      *,
      backup: bool = False,
  ) -> bool:
    """Persists state for `curr_step`, optionally requesting an off-interval backup."""
    with sl.log_trace_span("checkpoint_save"):
      return self._save(curr_step, last_step=last_step, backup=backup)

  def _save(
      self,
      curr_step: int,
      last_step: bool = False,
      backup: bool = False,
  ) -> bool:
    if not self._should_save(curr_step, last_step, backup=backup):
      return False

    sl.add_step_tag("checkpoint_save")
    self._ensure_initialized()

    already_saved_error: RuntimeError | None = None
    if (
        curr_step in self._saved_steps
        or curr_step == self._in_flight_step
        or (self._ramdisk_dir / str(curr_step)).exists()
    ):
      already_saved_error = RuntimeError(
          f"Multi-Tier Checkpointing step {curr_step} has already been saved."
      )
    mtc_init.propagate_error(
        already_saved_error,
        local_pg=self._local_pg,
        global_pg=self.pg,
        peer_error_prefix=(
            f"Multi-Tier Checkpointing step {curr_step} has already been saved"
        ),
    )

    self.maybe_wait_for_saving()

    err_text = (
        mtc_init.check_replicator_errors(self._ramdisk_dir)
        if self._is_local_rank_0
        else None
    )
    mtc_init.propagate_error(
        RuntimeError(f"Multi-Tier Checkpointing fatal error: {err_text}")
        if err_text is not None
        else None,
        local_pg=self._local_pg,
        global_pg=self.pg,
        peer_error_prefix="Multi-Tier Checkpointing fatal error",
    )

    tmp_dir = self._ramdisk_dir / f".tmp_{curr_step}"
    final_dir = self._ramdisk_dir / str(curr_step)

    def _prepare_tmp_dir() -> None:
      mtc_init.remove_path(tmp_dir)
      tmp_dir.mkdir(parents=True, exist_ok=True)

    self._run_on_local_rank_0(_prepare_tmp_dir)

    states = self._state_dict_for_save(last_step=last_step)
    writer = MTCFileSystemWriter(
        str(tmp_dir), shard_slot=self._topology.shard_slot
    )

    if last_step or self.async_mode == ckpt_dcp.AsyncMode.DISABLED:
      with TimeBlock(
          f"Save Multi-Tier Checkpointing step {curr_step} (sync,"
          f" backup={backup})"
      ):
        save_error: BaseException | None = None
        with _suppress_no_dist_warning():
          try:
            dcp.save(
                states,
                storage_writer=writer,
                no_dist=True,
                use_collectives=False,
            )
            GarbageCollection.collect("GC collection invoked by checkpointer.")
          except BaseException as exc:  # pylint: disable=broad-exception-caught
            save_error = exc
        mtc_init.propagate_error(
            save_error,
            local_pg=self._local_pg,
            peer_error_prefix=(
                "Multi-Tier Checkpointing sync save failed on local peer"
            ),
        )

        def _commit_sync_dir() -> None:
          if backup:
            (tmp_dir / mtc_init.BACKUP_REQUESTED_FILE).touch()
          os.replace(tmp_dir, final_dir)

        self._run_on_local_rank_0(_commit_sync_dir)
      self._saved_steps.add(curr_step)
      return True

    async_save_started_at = time.monotonic()
    with TimeBlock(
        f"Stage Multi-Tier Checkpointing step {curr_step}"
        f" (mode={self.async_mode.value}, backup={backup})"
    ):
      restore_autoload: Callable[[], None] | None = None
      if self.async_mode == ckpt_dcp.AsyncMode.ASYNC_WITH_PINNED_MEM:
        GarbageCollection.collect("GC collection invoked by checkpointer.")
        if self.stager is None:
          self.stager = self._build_stager()
        # Keep the VFIO device-autoload guard active until the child
        # process finishes its Gloo init and barrier.
        restore_autoload = ckpt_dcp._disable_device_autoload_for_dcp_daemon()  # pylint: disable=protected-access
        try:
          with _suppress_no_dist_warning():
            result = dcp.async_save(
                states,
                storage_writer=writer,
                process_group=self.pg,
                async_checkpointer_type=state_dict_saver.AsyncCheckpointerType.PROCESS,
                async_stager=self.stager,
                no_dist=True,
                use_collectives=False,
            )
        except BaseException:
          if restore_autoload is not None:
            restore_autoload()
          raise
        assert isinstance(result, state_dict_saver.AsyncSaveResponse)
        self.staging_future = result.staging_completion
        self.save_future = result.upload_completion
      else:
        GarbageCollection.collect("GC collection invoked by checkpointer.")
        with _suppress_no_dist_warning():
          result = dcp.async_save(
              states,
              storage_writer=writer,
              process_group=self.pg,
              no_dist=True,
              use_collectives=False,
          )
        GarbageCollection.collect("GC collection invoked by checkpointer.")
        assert isinstance(result, concurrent.futures.Future)
        self.save_future = result

    assert self.save_future is not None
    pending = _PendingCommit(
        step=curr_step,
        tmp_dir=tmp_dir,
        final_dir=final_dir,
        backup=backup,
    )
    self._pending_commit = pending
    self._in_flight_step = curr_step

    if self._is_local_rank_0:
      commit_thread = threading.Thread(
          target=_watch_and_commit_step,
          args=(pending,),
          kwargs={
              "local_world_size": self._local_world_size,
              "poll_interval_seconds": self._commit_poll_interval_seconds,
          },
          daemon=True,
      )
      pending.commit_thread = commit_thread
      commit_thread.start()

    local_rank = self._local_rank

    def _on_save_done(fut: concurrent.futures.Future[Any]) -> None:
      if restore_autoload is not None:
        try:
          restore_autoload()
        except Exception:  # pylint: disable=broad-exception-caught
          logger.exception("Failed restoring device autoload env var.")
      elapsed_ms = (time.monotonic() - async_save_started_at) * 1000
      sl.log_trace_scalar({
          "train.checkpoint_write.mtc_dcp.execute.async_total.latency_ms": (
              elapsed_ms
          ),
      })
      try:
        exc = fut.exception()
        if exc is not None:
          pending.error = exc
        else:
          # Signal via tmpfs rather than a `self._local_pg` barrier: this runs
          # in a background thread (Gloo PGs aren't thread-safe) and must not
          # block if a peer fails.
          (pending.tmp_dir / f".done_{local_rank}").touch()
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        pending.error = exc
      finally:
        pending.local_done_event.set()

    self.save_future.add_done_callback(_on_save_done)
    return True

  def maybe_wait_for_saving(self) -> None:
    """Blocks until any in-flight async save and per-host commit finish."""
    if (
        getattr(self, "save_future", None) is None
        and getattr(self, "_pending_commit", None) is None
    ):
      return
    self._wait_for_saving()

  def _wait_for_saving(self) -> None:
    if (
        self.async_mode == ckpt_dcp.AsyncMode.DISABLED
        and self.save_future is not None
    ):
      raise RuntimeError(
          "self.save_future is not None, but self.async_mode is DISABLED."
      )

    save_future = self.save_future
    self.save_future = None
    pending = getattr(self, "_pending_commit", None)
    self._pending_commit = None
    self._in_flight_step = None

    try:
      if save_future is not None and pending is None:
        save_future.result()
      if pending is not None:
        pending.local_done_event.wait()
        mtc_init.propagate_error(
            pending.error,
            local_pg=self._local_pg,
            peer_error_prefix=(
                "Multi-Tier Checkpointing async save failed on local peer"
            ),
        )

        def _finish_commit() -> None:
          if pending.commit_thread is not None:
            pending.stop_event.set()
            pending.commit_thread.join()
          if pending.error is not None:
            raise pending.error
          _commit_tmp_directory_once(
              pending, local_world_size=self._local_world_size
          )

        self._run_on_local_rank_0(_finish_commit)
        self._saved_steps.add(pending.step)
    except BaseException:
      if pending is not None:
        pending.stop_event.set()
        if pending.commit_thread is not None:
          pending.commit_thread.join(timeout=5.0)
      raise


@contextlib.contextmanager
def defer_checkpointer_if_mtc(config: Any) -> Iterator[bool]:
  """Defers `config.checkpoint.build()` during `Trainer.__init__` when MTC is enabled.

  Avoids constructing a standard `CheckpointManager` (with its gloo process
  group and purge thread) before the TPU trainer installs
  `MTCCheckpointManager` with `self.parallelism_context`, while keeping
  `config.checkpoint.enable` intact for `Trainer.__init__` config logging and
  re-validation (`config.__post_init__()`).

  Args:
    config: Trainer config (typically `TPUTrainerConfig` or subclass).

  Yields:
    True if Multi-Tier Checkpointing is enabled and `config.checkpoint.build()`
    is deferred, False otherwise.
  """
  mtc_cfg = getattr(config, "mtc", None)
  checkpointer_cfg = getattr(config, "checkpointer", None)
  if mtc_cfg is None or not mtc_cfg.enable or checkpointer_cfg is None:
    yield False
    return
  cfg_cls = ckpt_dcp.CheckpointManager.Config
  has_own_build = "build" in cfg_cls.__dict__
  orig_build = cfg_cls.build

  def _deferred_build(self: Any, **kwargs: Any) -> Any:
    if self is config.checkpointer:
      return None
    return orig_build(self, **kwargs)

  cfg_cls.build = _deferred_build
  try:
    yield True
  finally:
    if has_own_build:
      cfg_cls.build = orig_build
    else:
      delattr(cfg_cls, "build")


def build_trainer_mtc_checkpointer(trainer: Any) -> MTCCheckpointManager:
  """Builds and installs `MTCCheckpointManager` on an initialized TPU trainer."""
  config = trainer.config
  engine = trainer.engine
  sd_adapter = getattr(engine, "state_dict_adapter", None)
  parallelism_context = engine.parallelism_context
  if parallelism_context.dp_enabled:
    dp_mesh = parallelism_context.get_mesh("dp")
    dp_degree, dp_rank = dp_mesh.size(), dp_mesh.get_local_rank()
  else:
    dp_degree, dp_rank = 1, 0

  def _reseed_dataloader(step: int) -> loader.BaseDataLoader | None:
    dl_cfg = config.dataloader
    if not hasattr(dl_cfg, "seed"):
      return None
    new_seed = (dl_cfg.seed + step) & 0x7FFFFFFF
    if trainer.dataloader is not None:
      trainer.dataloader.close()
    new_dl = dataclasses.replace(dl_cfg, seed=new_seed).build(
        dp_world_size=dp_degree,
        dp_rank=dp_rank,
        tokenizer=trainer.tokenizer,
        max_context_length=config.model.max_context_length,
        num_tokens_per_microbatch=config.training.num_tokens_per_microbatch_per_dp_rank,
    )
    trainer.dataloader = new_dl
    return new_dl

  checkpointer = MTCCheckpointManager(
      config=config.checkpointer,
      mtc_config=config.mtc,
      dataloader=trainer.dataloader,
      model_parts=engine.model_parts,
      optimizers=engine.optim.optimizers,
      lr_schedulers=engine.optim.lr_schedulers,
      ema=getattr(engine.optim, "ema", None),
      states={"train_state": engine},
      sd_adapter=sd_adapter,
      base_folder=engine.output_dir,
      parallelism_context=parallelism_context,
      reseed_dataloader=_reseed_dataloader,
  )
  engine.checkpointer = checkpointer
  return checkpointer
