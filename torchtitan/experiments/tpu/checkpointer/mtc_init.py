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

"""Topology derivation, handshake, and restore markers for Multi-Tier Checkpointing."""

from __future__ import annotations

import collections
from collections.abc import Mapping
import dataclasses
import datetime
import itertools
import logging
import os
import pathlib
import re
import shutil
import time
from typing import Any
import uuid

import torch
import torch.distributed as dist
from torchtitan.experiments.tpu.checkpointer.time_block import TimeBlock

logger = logging.getLogger(__name__)

REPLICATOR_FILE = "replicator.yaml"
TEMP_REPLICATOR_FILE = "replicator.yaml.tmp"
REPLICATOR_ERRORS_FILE = "replicator.errors"
REPLICATOR_FAILED_FILE = "replicator.failed"
BACKUP_REQUESTED_FILE = "_BACKUP_REQUESTED"

_RESTORE_ARTIFACT_RE = re.compile(r"^.+-s(?P<step>\d+)-n\d+-w\d+\.restore$")
_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_DENSE_MESH_AXES: tuple[str, ...] = (
    "pp",
    "dp_replicate",
    "dp_shard",
    "cp",
    "tp",
)


@dataclasses.dataclass(frozen=True, slots=True)
class MTCTopology:
  """Derived Multi-Tier Checkpointing node topology for this host.

  Attributes:
    num_nodes: Total number of hosts in the job.
    node_rank: Canonical Multi-Tier Checkpointing node rank for this host.
    local_world_size: Number of local training processes per host.
    assume_data_parallelism: Number of identical data-parallel partitions (`1`
      for single-replica jobs with `peer_ranks=()`).
    peer_ranks: Explicit column peer node ranks across data-parallel replicas
      (`()` when `assume_data_parallelism == 1`).
    shard_slot: Canonical within-host shard slot (`0 .. local_world_size - 1`)
      ordered by mesh coordinate so peer replicas with permuted within-host
      `local_rank` orderings write identical `__local_<shard_slot>` filenames.
  """

  num_nodes: int
  node_rank: int
  local_world_size: int
  assume_data_parallelism: int
  peer_ranks: tuple[int, ...]
  shard_slot: int = 0


def _validate_identifier(value: str, *, field_name: str) -> str:
  """Validates single-line path-safe identifiers interpolated into YAML."""
  if ".." in value or not _SAFE_IDENTIFIER_RE.fullmatch(value):
    raise ValueError(
        f"Invalid Multi-Tier Checkpointing {field_name} {value!r}: must match"
        " ^[A-Za-z0-9][A-Za-z0-9._-]*$ and must not contain '..'."
    )
  return value


def resolve_job_name(
    config_job_name: str,
    environ: Mapping[str, str] | None = None,
) -> str:
  """Resolves the Multi-Tier Checkpointing job name from config or environment."""
  env = os.environ if environ is None else environ
  candidate = config_job_name.strip()
  if not candidate:
    candidate = env.get("WORKLOAD_NAME", "").strip()
  if not candidate:
    candidate = env.get("JOBSET_NAME", "").strip()
  if not candidate:
    raise ValueError(
        "Multi-Tier Checkpointing job name is unset: specify"
        " --mtc.job-name or set WORKLOAD_NAME / JOBSET_NAME."
    )
  return _validate_identifier(candidate, field_name="job_name")


def derive_mtc_topology(
    parallelism_context: Any,
    *,
    world_size: int,
    global_rank: int,
    local_world_size: int,
) -> MTCTopology:
  """Derives Multi-Tier Checkpointing topology from TorchTitan `ParallelismContext`."""
  if local_world_size <= 0:
    raise ValueError(
        f"local_world_size must be positive, got {local_world_size}."
    )
  if world_size <= 0 or world_size % local_world_size != 0:
    raise ValueError(
        f"world_size ({world_size}) must be positive and divisible by"
        f" local_world_size ({local_world_size})."
    )
  if not 0 <= global_rank < world_size:
    raise ValueError(
        f"global_rank ({global_rank}) out of range for world_size={world_size}."
    )

  num_nodes = world_size // local_world_size
  torchrun_node_rank = global_rank // local_world_size
  local_rank = global_rank % local_world_size

  if parallelism_context is None:
    return MTCTopology(
        num_nodes=num_nodes,
        node_rank=torchrun_node_rank,
        local_world_size=local_world_size,
        assume_data_parallelism=1,
        peer_ranks=(),
        shard_slot=local_rank,
    )

  if not getattr(parallelism_context, "enable_tpu_topo_mesh", False):
    raise ValueError(
        "Multi-Tier Checkpointing requires"
        " parallelism_context.enable_tpu_topo_mesh=True"
        " (--parallelism.enable_tpu_topo_mesh) so data-parallel"
        " replicas maintain identical shard layouts and reduction"
        " order across slices."
    )

  dense_mesh = parallelism_context.get_optional_mesh(
      list(_DENSE_MESH_AXES), include_singleton_axes=True
  )
  if dense_mesh is None:
    return MTCTopology(
        num_nodes=num_nodes,
        node_rank=torchrun_node_rank,
        local_world_size=local_world_size,
        assume_data_parallelism=1,
        peer_ranks=(),
        shard_slot=local_rank,
    )

  mesh_tensor = dense_mesh.mesh
  if tuple(dense_mesh.mesh_dim_names or ()) != _DENSE_MESH_AXES:
    raise ValueError(
        f"Expected dense mesh axes {_DENSE_MESH_AXES}, got"
        f" {dense_mesh.mesh_dim_names}."
    )
  if mesh_tensor.numel() != world_size:
    raise ValueError(
        f"Dense mesh size ({mesh_tensor.numel()}) does not match world_size"
        f" ({world_size})."
    )

  rank_to_coord: dict[int, tuple[int, int, int, int, int]] = {}
  for coord in itertools.product(*(range(dim) for dim in mesh_tensor.shape)):
    rank_id = int(mesh_tensor[coord].item())
    rank_to_coord[rank_id] = coord  # pyre-ignore[6]

  my_host_start = torchrun_node_rank * local_world_size
  my_host_coords = [
      rank_to_coord[r]
      for r in range(my_host_start, my_host_start + local_world_size)
  ]
  shard_slot = sorted(my_host_coords).index(rank_to_coord[global_rank])

  # Canonical mesh-ordered node rank keeps host assignments stable under
  # host/slice restarts and within-host local_rank permutations.
  host_sort_keys: list[tuple[tuple[int, int, int, int, int], ...]] = []
  for host_idx in range(num_nodes):
    start = host_idx * local_world_size
    coords = [rank_to_coord[r] for r in range(start, start + local_world_size)]
    host_sort_keys.append(
        tuple(sorted((c[1], c[0], c[2], c[3], c[4]) for c in coords))
    )
  canonical_node_rank = sorted(host_sort_keys).index(
      host_sort_keys[torchrun_node_rank]
  )

  dp_replicate = int(mesh_tensor.shape[1])
  if dp_replicate <= 1:
    return MTCTopology(
        num_nodes=num_nodes,
        node_rank=canonical_node_rank,
        local_world_size=local_world_size,
        assume_data_parallelism=1,
        peer_ranks=(),
        shard_slot=shard_slot,
    )

  if num_nodes % dp_replicate != 0:
    raise ValueError(
        "Multi-Tier Checkpointing requires num_nodes"
        f" ({num_nodes}) to be divisible by dp_replicate ({dp_replicate})."
    )

  host_dp_reps: list[int] = []
  host_signatures: list[tuple[tuple[int, int, int, int], ...]] = []
  rep_to_signatures: dict[int, list[tuple[tuple[int, int, int, int], ...]]] = (
      collections.defaultdict(list)
  )

  for host_idx in range(num_nodes):
    start = host_idx * local_world_size
    coords = [rank_to_coord[r] for r in range(start, start + local_world_size)]
    dp_reps = {c[1] for c in coords}
    if len(dp_reps) != 1:
      raise ValueError(
          "Multi-Tier Checkpointing requires each host to belong to a single"
          f" dp_replicate replica, but host {host_idx} spans dp_replicate"
          f" values {sorted(dp_reps)}."
      )
    dp_rep = next(iter(dp_reps))
    signature = tuple(sorted((c[0], c[2], c[3], c[4]) for c in coords))
    host_dp_reps.append(dp_rep)
    host_signatures.append(signature)
    rep_to_signatures[dp_rep].append(signature)

  dp_partition_size = num_nodes // dp_replicate
  if set(rep_to_signatures.keys()) != set(range(dp_replicate)):
    raise ValueError(
        "Multi-Tier Checkpointing requires all dp_replicate replicas"
        f" (0..{dp_replicate - 1}) to own hosts; got"
        f" {sorted(rep_to_signatures.keys())}."
    )

  reference_set = set(rep_to_signatures[0])
  if len(reference_set) != dp_partition_size:
    raise ValueError(
        "Multi-Tier Checkpointing requires unique per-host shard signatures"
        " within a replica."
    )
  for rep in range(dp_replicate):
    sigs = rep_to_signatures[rep]
    if len(sigs) != dp_partition_size or set(sigs) != reference_set:
      raise ValueError(
          "Multi-Tier Checkpointing requires identical shard layouts across"
          f" dp_replicate replicas (replica {rep} differs from replica 0)."
      )

  sorted_sigs = sorted(reference_set)
  sig_to_col = {sig: col for col, sig in enumerate(sorted_sigs)}

  my_rep = host_dp_reps[torchrun_node_rank]
  my_col = sig_to_col[host_signatures[torchrun_node_rank]]
  mtc_node_rank = my_rep * dp_partition_size + my_col
  peer_ranks = tuple(
      rep * dp_partition_size + my_col
      for rep in range(dp_replicate)
      if rep != my_rep
  )

  return MTCTopology(
      num_nodes=num_nodes,
      node_rank=mtc_node_rank,
      local_world_size=local_world_size,
      assume_data_parallelism=dp_replicate,
      peer_ranks=peer_ranks,
      shard_slot=shard_slot,
  )


def render_replicator_yaml(
    *,
    job_name: str,
    topology: MTCTopology,
    backup_interval_minutes: int | None,
    backup_interval_steps: int | None,
    generation: str | None = None,
) -> str:
  """Renders the `replicator.yaml` configuration using plain string formatting."""
  if (backup_interval_minutes is None) == (backup_interval_steps is None):
    raise ValueError(
        "Exactly one of backup_interval_minutes or backup_interval_steps"
        " must be specified."
    )
  if backup_interval_minutes is not None and backup_interval_minutes <= 0:
    raise ValueError("backup_interval_minutes must be > 0.")
  if backup_interval_steps is not None and backup_interval_steps <= 0:
    raise ValueError("backup_interval_steps must be > 0.")
  if not 0 <= topology.node_rank < topology.num_nodes:
    raise ValueError(
        f"Invalid node_rank={topology.node_rank} for"
        f" num_nodes={topology.num_nodes}."
    )

  _validate_identifier(job_name, field_name="job_name")
  if generation:
    _validate_identifier(generation, field_name="generation")

  if (
      not 1 <= topology.assume_data_parallelism <= topology.num_nodes
      or topology.num_nodes % topology.assume_data_parallelism != 0
  ):
    raise ValueError(
        "Invalid"
        f" assume_data_parallelism={topology.assume_data_parallelism}"
        f" for num_nodes={topology.num_nodes}."
    )

  lines = [
      f"job-name: {job_name}",
      "framework: pytorch.distributed",
      "workers-per-node: 1",
      f"nodes: {topology.num_nodes}",
      f"node-rank: {topology.node_rank}",
  ]
  if generation:
    lines.append(f"generation: {generation}")

  lines.append(f"assume-data-parallelism: {topology.assume_data_parallelism}")

  peers = list(topology.peer_ranks)
  for rank in peers:
    if not 0 <= rank < topology.num_nodes or rank == topology.node_rank:
      raise ValueError(
          f"Invalid peer_rank={rank} for node_rank={topology.node_rank},"
          f" num_nodes={topology.num_nodes}."
      )
  if len(peers) != len(set(peers)):
    raise ValueError(f"peer_ranks must be unique, got {peers}.")
  lines.append(f"peer-ranks: {peers}")

  if backup_interval_minutes is not None:
    lines.append(f"backup-interval-minutes: {backup_interval_minutes}")
  else:
    lines.append(f"backup-interval-steps: {backup_interval_steps}")

  return "\n".join(lines) + "\n"


def write_replicator_yaml(ramdisk_dir: pathlib.Path, yaml_content: str) -> None:
  """Writes `replicator.yaml` atomically via `replicator.yaml.tmp`."""
  ramdisk_dir.mkdir(parents=True, exist_ok=True)
  tmp_file = ramdisk_dir / TEMP_REPLICATOR_FILE
  target_file = ramdisk_dir / REPLICATOR_FILE
  tmp_file.write_text(yaml_content, encoding="utf-8")
  os.replace(tmp_file, target_file)


def remove_path(path: pathlib.Path) -> None:
  """Removes a file, symlink, or directory tree if it exists."""
  try:
    if path.is_symlink() or not path.is_dir():
      path.unlink(missing_ok=True)
    else:
      shutil.rmtree(path, ignore_errors=True)
  except OSError as exc:
    logger.warning("Failed to clean up stale path %s: %s", path, exc)


def cleanup_stale_local_artifacts(ramdisk_dir: pathlib.Path) -> None:
  """Cleans stale temporary staging, restore, and status paths on startup."""
  if not ramdisk_dir.exists():
    return
  stale_exact_names = frozenset((
      REPLICATOR_ERRORS_FILE,
      REPLICATOR_FAILED_FILE,
      TEMP_REPLICATOR_FILE,
  ))
  for entry in sorted(ramdisk_dir.iterdir(), key=lambda p: p.name):
    name = entry.name
    if (
        name in stale_exact_names
        or name.startswith(".tmp_")
        or name.startswith(".restore_")
        or name.endswith(".restore")
    ):
      logger.info("Cleaning stale Multi-Tier Checkpointing path %s.", entry)
      remove_path(entry)


def _consume_error_file(error_file: pathlib.Path) -> str | None:
  """Reads and deletes a Multi-Tier Checkpointing status file if present."""
  if not error_file.exists():
    return None
  logger.info("Found Multi-Tier Checkpointing status file %s.", error_file)
  text: str | None = None
  try:
    text = error_file.read_text(encoding="utf-8")
  except (OSError, ValueError) as exc:
    logger.warning("Failed to read %s: %s", error_file, exc)
    text = f"(unreadable {error_file.name}: {exc})"
  try:
    error_file.unlink()
  except (OSError, ValueError) as exc:
    logger.warning("Failed to remove %s: %s", error_file, exc)
  return text


def check_replicator_errors(ramdisk_dir: pathlib.Path) -> str | None:
  """Logs `replicator.errors` and returns fatal error text if failed."""
  errors_text = _consume_error_file(ramdisk_dir / REPLICATOR_ERRORS_FILE)
  if errors_text:
    logger.error("Multi-Tier Checkpointing errors:\n%s", errors_text)

  failed_text = _consume_error_file(ramdisk_dir / REPLICATOR_FAILED_FILE)
  if failed_text is not None:
    logger.critical(
        "Multi-Tier Checkpointing fatal error:\n%s", failed_text or "(empty)"
    )
    return (
        failed_text or "Multi-Tier Checkpointing daemon wrote replicator.failed"
    )
  return None


def propagate_error(
    local_error: BaseException | None,
    *,
    local_pg: dist.ProcessGroup | None,
    global_pg: dist.ProcessGroup | None = None,
    peer_error_prefix: str = "Multi-Tier Checkpointing failed on peer rank",
) -> None:
  """Propagates any rank's error across `local_pg` and optionally `global_pg`."""
  err_msg = (
      f"{type(local_error).__name__}: {local_error}"
      if local_error is not None
      else None
  )
  if local_pg is not None and dist.get_world_size(local_pg) > 1:
    gathered: list[str | None] = [None] * dist.get_world_size(local_pg)
    dist.all_gather_object(gathered, err_msg, group=local_pg)
    first_local_err = next((msg for msg in gathered if msg is not None), None)
  else:
    first_local_err = err_msg

  has_global_error = 1 if first_local_err is not None else 0
  if global_pg is not None and dist.get_world_size(global_pg) > 1:
    flag = torch.tensor([has_global_error], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=global_pg)
    has_global_error = int(flag.item())

  if has_global_error != 0:
    if local_error is not None:
      raise local_error
    if first_local_err is not None:
      raise RuntimeError(f"{peer_error_prefix}: {first_local_err}")
    raise RuntimeError(f"{peer_error_prefix} on another host.")


def wait_for_replicator_file_to_disappear(
    ramdisk_dir: pathlib.Path,
    *,
    timeout_seconds: float,
    check_for_errors: bool,
    poll_interval_seconds: float = 1.0,
) -> None:
  """Waits until `replicator.yaml` is consumed by Multi-Tier Checkpointing."""
  replicator_file = ramdisk_dir / REPLICATOR_FILE
  with TimeBlock(
      f"Wait for {replicator_file} to disappear (timeout={timeout_seconds}s)"
  ):
    deadline = time.monotonic() + timeout_seconds
    while True:
      if not replicator_file.exists():
        if check_for_errors:
          fatal = check_replicator_errors(ramdisk_dir)
          if fatal is not None:
            raise RuntimeError(f"Multi-Tier Checkpointing fatal error: {fatal}")
        return
      if time.monotonic() >= deadline:
        raise TimeoutError(
            f"Timeout reached ({timeout_seconds}s) waiting for"
            f" {REPLICATOR_FILE} in {ramdisk_dir} to disappear."
        )
      remaining = max(0.0, deadline - time.monotonic())
      time.sleep(min(poll_interval_seconds, remaining))


def _extract_restore_step(filename: str) -> int:
  match = _RESTORE_ARTIFACT_RE.fullmatch(filename)
  if match is None:
    raise ValueError(
        "Unexpected Multi-Tier Checkpointing restore artifact name. Expected"
        " {job}-s{step}-n{node}-w{worker}.restore, got"
        f" {filename!r}."
    )
  return int(match.group("step"))


def wait_and_process_restore_marker(
    ramdisk_dir: pathlib.Path,
    *,
    timeout_seconds: float,
    poll_interval_seconds: float = 1.0,
) -> tuple[int, pathlib.Path] | None:
  """Waits for `*.restore`, normalizes symlink to `.restore_<step>`, or None."""
  with TimeBlock(
      f"Wait for Multi-Tier Checkpointing restore marker in {ramdisk_dir}"
  ):
    deadline = time.monotonic() + timeout_seconds
    last_log_time = -float("inf")
    while True:
      fatal = check_replicator_errors(ramdisk_dir)
      if fatal is not None:
        raise RuntimeError(f"Multi-Tier Checkpointing fatal error: {fatal}")

      marker_paths = (
          sorted(ramdisk_dir.glob("*.restore"), key=lambda p: p.name)
          if ramdisk_dir.exists()
          else []
      )
      now = time.monotonic()
      if marker_paths:
        logger.info(
            "Found Multi-Tier Checkpointing restore markers: %s",
            [p.name for p in marker_paths],
        )
      elif now - last_log_time >= 60.0:
        logger.info(
            "Waiting for Multi-Tier Checkpointing restore marker in %s.",
            ramdisk_dir,
        )
        last_log_time = now

      restore_symlinks: list[tuple[int, pathlib.Path]] = []
      empty_markers: list[pathlib.Path] = []
      for marker_path in marker_paths:
        step = _extract_restore_step(marker_path.name)
        if os.path.islink(marker_path):
          if not marker_path.is_dir():
            raise ValueError(
                "Unexpected Multi-Tier Checkpointing restore marker"
                f" {marker_path}: symlink does not point to a checkpoint"
                " directory."
            )
          restore_symlinks.append((step, marker_path))
        elif marker_path.is_file() and marker_path.stat().st_size == 0:
          empty_markers.append(marker_path)
        else:
          raise ValueError(
              "Unexpected Multi-Tier Checkpointing restore marker"
              f" {marker_path}: expected a symlink to a checkpoint directory"
              " or an empty file."
          )

      if restore_symlinks:
        step, winner = max(restore_symlinks, key=lambda item: item[0])
        normalized_path = ramdisk_dir / f".restore_{step}"
        if normalized_path.exists() or os.path.islink(normalized_path):
          remove_path(normalized_path)
        os.replace(winner, normalized_path)
        logger.info(
            "Selected Multi-Tier Checkpointing restore step %s at %s.",
            step,
            normalized_path,
        )
        stale_paths = [
            p for _, p in restore_symlinks if p != winner
        ] + empty_markers
        for stale in stale_paths:
          remove_path(stale)
        return step, normalized_path

      if empty_markers:
        for marker_path in empty_markers:
          remove_path(marker_path)
        logger.info(
            "Multi-Tier Checkpointing reported no checkpoint to restore."
        )
        return None

      if now >= deadline:
        raise TimeoutError(
            f"Timeout reached ({timeout_seconds}s) waiting for a .restore"
            f" marker in {ramdisk_dir}."
        )
      remaining = max(0.0, deadline - time.monotonic())
      time.sleep(min(poll_interval_seconds, remaining))


def mint_and_broadcast_generation(
    global_pg: dist.ProcessGroup | None,
) -> str:
  """Mints a shared job generation ID on source rank and broadcasts it."""
  timestamp = datetime.datetime.now(datetime.timezone.utc).strftime(
      "%Y%m%dT%H%M%SZ"
  )
  generation = f"{timestamp}-{uuid.uuid4().hex[:8]}"
  if global_pg is not None and dist.get_world_size(global_pg) > 1:
    src_rank = dist.get_process_group_ranks(global_pg)[0]
    payload: list[str] = [generation if dist.get_rank() == src_rank else ""]
    dist.broadcast_object_list(payload, src=src_rank, group=global_pg)
    generation = payload[0]
  return generation
