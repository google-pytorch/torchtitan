"""StableHLO MLIR pass for explicit Dual-SparseCore collective pinning.

When ``TT_DUAL_SC_COLLECTIVES=1`` is set, outlines qualifying
``stablehlo.all_gather`` and ``stablehlo.reduce_scatter`` ops into private
``func.func`` callees invoked with::

    mhlo.frontend_attributes = {
        _xla_compute_type = "sparseoffload",
        backend_config = '{"sparse_core_config": {"core_ids": [C], "core_id_mutability": false}}'
    }

so XLA's ``SparseCoreManualOffload`` + ``ConfigureCollectivesInManualRegion``
compile them as ``OFFLOAD_MANUAL`` programs pinned strictly to SC0 (EP) or SC1
(FSDP), eliminating cross-mesh SparseCore contention on TPU v7x.

Environment variables:
  TT_DUAL_SC_COLLECTIVES: "1" to enable.
  TT_DUAL_SC_EP_GROUP_SIZE: EP collective replica-group size pinned to SC0
      (default: "16").
  TT_DUAL_SC_FSDP_GROUP_SIZES: Comma-separated FSDP collective replica-group
      sizes pinned to SC1 (default: "8,32,64,128"). Any size equal to
      ``TT_DUAL_SC_EP_GROUP_SIZE`` is pinned to SC0.
  TT_DUAL_SC_MIN_BYTES: Minimum tensor byte size (max of input/output) to pin
      (default: "262144", i.e. 256 KiB).
  TT_DUAL_SC_ONLY_BF16: "1" (default) to only pin ``bf16`` collectives, leaving
      small/unaligned ``f32``/``s32`` router-score collectives untouched.
  TT_DUAL_SC_PIN_OPS: Comma-separated subset of ``ag,rs`` to pin
      (default: "ag,rs").
  TT_DUAL_SC_GROUP_MATCH: How a collective is classified as EP (SC0) or FSDP
      (SC1). ``size`` (default) compares its replica-group size with
      ``TT_DUAL_SC_EP_GROUP_SIZE`` / ``TT_DUAL_SC_FSDP_GROUP_SIZES``. ``mesh``
      compares its replica groups with the groups of the registered TorchTitan
      mesh axes, which is needed when the EP and expert-FSDP groups have the
      same size (e.g. 256 ranks with EP 16, so ``efsdp`` is 16 too).
  TT_DUAL_SC_EP_AXES: Mesh axes pinned to SC0 under ``mesh`` matching
      (default: "ep").
  TT_DUAL_SC_FSDP_AXES: Mesh axes pinned to SC1 under ``mesh`` matching
      (default: "efsdp,dp_shard"). An axis whose groups equal an SC0 axis's
      groups stays on SC0.
  TT_DUAL_SC_SMALL_EP_RS_MAX_BYTES: Under ``TT_DUAL_SC_OFFLOAD_SMALL_EP_RS=1``,
      an EP f32 reduce-scatter below this many bytes takes the async
      mutable-core offload (default: ``TT_DUAL_SC_MIN_BYTES``).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import struct
from dataclasses import dataclass

from torchtitan.tools.logging import logger

_DTYPE_BYTES: dict[str, int] = {
    "bf16": 2,
    "f16": 2,
    "f32": 4,
    "f64": 8,
    "i8": 1,
    "si8": 1,
    "ui8": 1,
    "i16": 2,
    "i32": 4,
    "si32": 4,
    "i64": 8,
    "f8E4M3FN": 1,
    "f8E5M2": 1,
}

# Match start of a single-result, single-operand StableHLO collective op:
#   %res = "stablehlo.all_gather"(%arg) ...
#   %res = "stablehlo.reduce_scatter"(%arg#0) ...
_COLL_HEAD_RE = re.compile(
    r'^(?P<indent>[ \t]*)(?P<res>%[A-Za-z0-9_.$]+)\s*=\s*'
    r'"stablehlo\.(?P<op>all_gather|reduce_scatter)"'
    r'\((?P<operand>%[A-Za-z0-9_.$#]+)\)(?P<rest>.*)$'
)

# Match trailing signature `: (tensor<...>) -> tensor<...>` (optionally followed
# by `loc(...)` when debug info is enabled, including nested `loc(callsite(...))`).
_SIG_RE = re.compile(
    r':\s*\((?P<in_ty>tensor<[^>]+>)\)\s*->\s*(?P<out_ty>tensor<[^>]+>)'
    r'(?P<loc>\s+loc\(.+\))?\s*$'
)

# Match replica_groups shape `: tensor<GxSxi64>` (works for both `dense<...>`
# and `dense_resource<...>`).
_REPLICA_GROUPS_RE = re.compile(
    r'replica_groups\s*=\s*(?:dense<.*?>|dense_resource<[^>]+>)\s*:\s*'
    r'tensor<(?P<ng>\d+)x(?P<gs>\d+)xi64>',
    re.DOTALL,
)

_TENSOR_TY_RE = re.compile(r'^tensor<(?P<body>[^>]+)>$')

# Match any `replica_groups = dense<[[...]]> : tensor<GxSxi64>` OR MLIR's
# large-tensor hex format `replica_groups = dense<"0x..."> : tensor<GxSxi64>`.
_DENSE_RG_RE = re.compile(
    r'(?P<prefix>replica_groups\s*=\s*dense<)'
    r'(?P<body>(?:\[.*?\]|"0x[0-9A-Fa-f]+"))'
    r'(?P<suffix>>\s*:\s*tensor<(?P<ng>\d+)x(?P<gs>\d+)xi64>)',
    re.DOTALL,
)

# Match any `source_target_pairs = dense<[[...]]> : tensor<Nx2xi64>` (or hex).
_DENSE_STP_RE = re.compile(
    r'(?P<prefix>source_target_pairs\s*=\s*dense<)'
    r'(?P<body>(?:\[.*?\]|"0x[0-9A-Fa-f]+"))'
    r'(?P<suffix>>\s*:\s*tensor<(?P<n>\d+)x2xi64>)',
    re.DOTALL,
)

_ROW_RE = re.compile(r'\[([^\[\]]+)\]')

_REGISTERED_MESHES: dict[str, object] = {}


def register_parallel_meshes(world_mesh, global_meshes, single_axis_meshes) -> None:
  """Records TorchTitan's DeviceMesh hierarchy for device_assignment verification."""
  _REGISTERED_MESHES["world_mesh"] = world_mesh
  _REGISTERED_MESHES["global_meshes"] = dict(global_meshes)
  _REGISTERED_MESHES["single_axis_meshes"] = dict(single_axis_meshes)


def _parse_dense_int_matrix(
    body: str, ng: int, gs: int
) -> tuple[list[list[int]], bool] | None:
  """Parses a 2D int64 MLIR dense literal (bracketed or little-endian `"0x..."`).

  Returns ``(rows, was_hex)`` or ``None``.
  """
  s = body.strip()
  if s.startswith('"0x') and s.endswith('"'):
    hex_str = s[3:-1]
    expected_bytes = ng * gs * 8
    if len(hex_str) != expected_bytes * 2:
      return None
    raw = bytes.fromhex(hex_str)
    vals = struct.unpack(f"<{ng * gs}q", raw)
    rows = [list(vals[r * gs : (r + 1) * gs]) for r in range(ng)]
    return rows, True
  rows: list[list[int]] = []
  for m in _ROW_RE.finditer(s):
    parts = [p.strip() for p in m.group(1).split(",") if p.strip()]
    if not parts:
      continue
    try:
      rows.append([int(p) for p in parts])
    except ValueError:
      return None
  if len(rows) != ng or any(len(r) != gs for r in rows):
    return None
  return rows, False


def _format_dense_int_matrix(rows: list[list[int]], as_hex: bool = False) -> str:
  if as_hex:
    flat = [x for r in rows for x in r]
    return '"0x' + struct.pack(f"<{len(flat)}q", *flat).hex().upper() + '"'
  return "[" + ", ".join("[" + ", ".join(str(x) for x in r) + "]" for r in rows) + "]"


def _extract_distinct_replica_groups(
    mlir_text: str, world_size: int
) -> list[tuple[int, int, tuple[tuple[int, ...], ...]]]:
  seen: set[tuple[int, int, tuple[tuple[int, ...], ...]]] = set()
  ordered: list[tuple[int, int, tuple[tuple[int, ...], ...]]] = []
  for m in _DENSE_RG_RE.finditer(mlir_text):
    ng = int(m.group("ng"))
    gs = int(m.group("gs"))
    if ng * gs != world_size:
      continue
    parsed = _parse_dense_int_matrix(m.group("body"), ng, gs)
    if parsed is None:
      continue
    rows, _was_hex = parsed
    key = (ng, gs, tuple(tuple(r) for r in rows))
    if key not in seen:
      seen.add(key)
      ordered.append(key)
  return ordered


def remap_mlir_partition_ids(
    mlir_text: str, p_to_q: list[int]
) -> tuple[str, dict[str, int]]:
  """Rewrites all `replica_groups` and `source_target_pairs` via `p -> p_to_q[p]`."""
  w = len(p_to_q)
  if p_to_q == list(range(w)):
    return mlir_text, {"remapped_rg": 0, "remapped_stp": 0}

  counts = {"remapped_rg": 0, "remapped_stp": 0}

  def _sub_rg(m: re.Match[str]) -> str:
    ng = int(m.group("ng"))
    gs = int(m.group("gs"))
    if ng * gs != w:
      return m.group(0)
    parsed = _parse_dense_int_matrix(m.group("body"), ng, gs)
    if parsed is None:
      return m.group(0)
    rows, was_hex = parsed
    new_rows = [[p_to_q[p] for p in r] for r in rows]
    # Match device_assignment_pipeline.cc: sort rows by first element while
    # strictly preserving intra-row order.
    new_rows.sort(key=lambda r: r[0])
    counts["remapped_rg"] += 1
    return (
        m.group("prefix")
        + _format_dense_int_matrix(new_rows, as_hex=was_hex)
        + m.group("suffix")
    )

  def _sub_stp(m: re.Match[str]) -> str:
    n = int(m.group("n"))
    parsed = _parse_dense_int_matrix(m.group("body"), n, 2)
    if parsed is None:
      return m.group(0)
    rows, was_hex = parsed
    if any(p < 0 or p >= w for r in rows for p in r):
      return m.group(0)
    new_rows = [[p_to_q[r[0]], p_to_q[r[1]]] for r in rows]
    counts["remapped_stp"] += 1
    return (
        m.group("prefix")
        + _format_dense_int_matrix(new_rows, as_hex=was_hex)
        + m.group("suffix")
    )

  out = _DENSE_RG_RE.sub(_sub_rg, mlir_text)
  out = _DENSE_STP_RE.sub(_sub_stp, out)
  return out, counts


def resolve_and_remap_device_assignment(
    mlir_text: str,
    default_da: list[int],
    candidates: list[tuple[str, list[int]]],
    expected_subgroups_by_gs: dict[int, list[frozenset[tuple[int, ...]]]],
    my_pg_groups_by_gs: dict[int, set[tuple[int, ...]]],
) -> tuple[str, dict[str, object]]:
  """Verifies which `resolved_da` PyBuildMlir used and remaps to `default_da`.

  `PyBuildMlir` rewrites collective `replica_groups` into partition indices of
  the traversal's `resolved_da`, whereas `PyCompileMlir` compiles with PJRT's
  `default_da`. Remapping `p -> default_da.index(resolved_da[p])` restores the
  exact physical device groups and 3D torus topology.
  """
  w = len(default_da)
  distinct_rgs = _extract_distinct_replica_groups(mlir_text, w)
  if not distinct_rgs:
    if _REPLICA_GROUPS_RE.search(mlir_text):
      return mlir_text, {
          "verified": False,
          "reason": "unparsed_or_dense_resource_replica_groups",
      }
    return mlir_text, {"verified": True, "candidate": "no_collectives", "identity": True}

  default_set = set(default_da)
  dev_to_default_q = {dev: q for q, dev in enumerate(default_da)}

  matched_name: str | None = None
  matched_da: list[int] | None = None

  for name, cand_da in candidates:
    if len(cand_da) != w or set(cand_da) != default_set:
      continue
    ok = True
    matched_full_world = False
    has_full_world = False
    for ng, gs, rows in distinct_rgs:
      phys_rows = [tuple(cand_da[p] for p in row) for row in rows]
      phys_set = frozenset(phys_rows)
      if ng == 1 and gs == w:
        # Full-world (1, W) collectives may include both ordered `world_mesh`
        # FSDP ops and commutative `all_reduce` ops (loss/grad_norm) whose
        # intra-row order differs (e.g. default_da / WORLD / sorted). Require
        # that every (1, W) row is a full permutation of all W devices, and
        # that at least one matches a known ordered full-world PG.
        has_full_world = True
        if set(phys_rows[0]) != default_set:
          ok = False
          break
        valid_sets = expected_subgroups_by_gs.get(gs)
        my_groups = my_pg_groups_by_gs.get(gs)
        if (valid_sets and phys_set in valid_sets) or (
            my_groups and phys_rows[0] in my_groups
        ):
          matched_full_world = True
        continue
      valid_sets = expected_subgroups_by_gs.get(gs)
      if valid_sets and phys_set not in valid_sets:
        ok = False
        break
      my_groups = my_pg_groups_by_gs.get(gs)
      if my_groups and not any(r in my_groups for r in phys_rows):
        ok = False
        break
    if ok and (not has_full_world or matched_full_world):
      matched_name = name
      matched_da = cand_da
      break

  if matched_da is None:
    return mlir_text, {
        "verified": False,
        "num_distinct_rgs": len(distinct_rgs),
        "rg_shapes": [(ng, gs) for ng, gs, _ in distinct_rgs],
        "first_rg_head": distinct_rgs[0][2][:2],
        "num_candidates": len(candidates),
    }

  p_to_q = [dev_to_default_q[dev] for dev in matched_da]
  is_identity = p_to_q == list(range(w))
  remapped_text, remap_counts = remap_mlir_partition_ids(mlir_text, p_to_q)
  return remapped_text, {
      "verified": True,
      "candidate": matched_name,
      "identity": is_identity,
      "num_distinct_rgs": len(distinct_rgs),
      **remap_counts,
  }


def infer_and_remap_device_assignment_in_mlir(
    mlir_text: str,
) -> tuple[str, dict[str, object]]:
  """Runtime helper that queries torch_tpu / DeviceMesh and remaps MLIR."""
  import torch.distributed as dist
  from torch_tpu._internal.distributed import device_mesh as tpu_device_mesh  # pytype: disable=import-error
  from torch_tpu._internal.distributed import tpu_distributed  # pytype: disable=import-error

  default_da = [int(d) for d in tpu_distributed.all_global_device_ids()]
  w = len(default_da)
  if w <= 1 or not dist.is_initialized():
    return mlir_text, {"verified": True, "candidate": "single_device", "identity": True}

  rank_to_dev = [int(d) for d in tpu_device_mesh.get_device_assignment(dist.group.WORLD)]
  if len(rank_to_dev) != w:
    rank_to_dev = list(default_da)

  # Match ProcessGroupTpu::ComputeRankToTopologyOrder exactly:
  # key = (slice_index, x, y, z, core_on_chip, id).
  attrs_by_id = {int(a.id): a for a in tpu_distributed.global_device_attributes()}

  def _topo_key(world_rank: int) -> tuple[int, int, int, int, int, int]:
    dev_id = rank_to_dev[world_rank]
    a = attrs_by_id.get(dev_id)
    if a is None:
      return (-1, 0, 0, 0, 0, dev_id)
    coords = list(a.coords) if a.coords is not None else []
    return (
        int(a.slice_index) if a.slice_index is not None else -1,
        int(coords[0]) if len(coords) > 0 else 0,
        int(coords[1]) if len(coords) > 1 else 0,
        int(coords[2]) if len(coords) > 2 else 0,
        int(a.core_on_chip) if a.core_on_chip is not None else 0,
        int(a.id),
    )

  ranks_in_topo_order = sorted(range(w), key=_topo_key)
  rank_to_topo_order = [0] * w
  for pos, r in enumerate(ranks_in_topo_order):
    rank_to_topo_order[r] = pos

  candidates: list[tuple[str, list[int]]] = []
  seen_cands: set[tuple[int, ...]] = set()

  def _add_cand(name: str, da: list[int]) -> None:
    t = tuple(da)
    if len(da) == w and t not in seen_cands:
      seen_cands.add(t)
      candidates.append((name, da))

  expected_subgroups_by_gs: dict[int, list[frozenset[tuple[int, ...]]]] = {}
  my_pg_groups_by_gs: dict[int, set[tuple[int, ...]]] = {}

  def _add_expected(gs: int, groups: list[tuple[int, ...]]) -> None:
    fs = frozenset(groups)
    lst = expected_subgroups_by_gs.setdefault(gs, [])
    if fs not in lst:
      lst.append(fs)

  def _add_my_pg(pg) -> None:
    if pg is None:
      return
    da = [int(d) for d in tpu_device_mesh.get_device_assignment(pg)]
    if not da:
      return
    my_pg_groups_by_gs.setdefault(len(da), set()).add(tuple(da))
    if len(da) == w:
      _add_cand(f"pg_{len(da)}_{len(candidates)}", da)
      _add_expected(w, [tuple(da)])

  _add_my_pg(dist.group.WORLD)
  _add_cand("WORLD", rank_to_dev)
  _add_expected(w, [tuple(rank_to_dev)])

  world_mesh = _REGISTERED_MESHES.get("world_mesh")
  if world_mesh is not None:
    wm_ranks = [int(r) for r in world_mesh.mesh.reshape(-1).tolist()]
    wm_devs = [rank_to_dev[r] for r in wm_ranks]
    _add_cand("world_mesh", wm_devs)
    _add_expected(w, [tuple(wm_devs)])

  single_axis_meshes = _REGISTERED_MESHES.get("single_axis_meshes") or {}
  for _name, sm in single_axis_meshes.items():
    try:
      _add_my_pg(sm.get_group())
    except Exception:
      pass

  global_meshes = _REGISTERED_MESHES.get("global_meshes") or {}
  for mname, gm in global_meshes.items():
    try:
      mt = gm.mesh
    except Exception:
      continue
    for ax in range(mt.ndim):
      gs = int(mt.shape[ax])
      if gs <= 1 or w % gs != 0:
        continue
      subgroups_ranks = mt.movedim(ax, -1).reshape(-1, gs).tolist()
      subgroups_ranks = [[int(r) for r in g] for g in subgroups_ranks]
      phys_groups = [tuple(rank_to_dev[r] for r in g) for g in subgroups_ranks]
      _add_expected(gs, phys_groups)
      sorted_by_topo = sorted(
          subgroups_ranks, key=lambda g: rank_to_topo_order[g[0]]
      )
      _add_cand(
          f"{mname}_ax{ax}_gs{gs}_topo",
          [rank_to_dev[r] for g in sorted_by_topo for r in g],
      )
      _add_cand(
          f"{mname}_ax{ax}_gs{gs}_nat",
          [rank_to_dev[r] for g in subgroups_ranks for r in g],
      )

  # Also inspect all active ProcessGroups in c10d so no custom PG is missed.
  try:
    from torch.distributed import distributed_c10d
    for pg in list(distributed_c10d._world.pg_map.keys()):
      _add_my_pg(pg)
  except Exception:
    pass

  _add_cand("default_da", default_da)

  return resolve_and_remap_device_assignment(
      mlir_text,
      default_da=default_da,
      candidates=candidates,
      expected_subgroups_by_gs=expected_subgroups_by_gs,
      my_pg_groups_by_gs=my_pg_groups_by_gs,
  )


@dataclass(frozen=True)
class DualScPinConfig:
  ep_group_size: int = 16
  fsdp_group_sizes: frozenset[int] = frozenset({8, 32, 64, 128})
  min_bytes: int = 262144
  only_bf16: bool = True
  pin_ag: bool = True
  pin_rs: bool = True
  pin_ep_rs: bool = False
  offload_small_ep_rs: bool = False
  # "size" or "mesh" (see TT_DUAL_SC_GROUP_MATCH).
  group_match: str = "size"
  ep_axes: tuple[str, ...] = ("ep",)
  fsdp_axes: tuple[str, ...] = ("efsdp", "dp_shard")
  # None: use `min_bytes`.
  small_ep_rs_max_bytes: int | None = None

  @property
  def small_ep_rs_limit(self) -> int:
    if self.small_ep_rs_max_bytes is None:
      return self.min_bytes
    return self.small_ep_rs_max_bytes

  @classmethod
  def from_env(cls) -> DualScPinConfig:
    ep = int(os.environ.get("TT_DUAL_SC_EP_GROUP_SIZE", "16"))
    fsdp_raw = os.environ.get("TT_DUAL_SC_FSDP_GROUP_SIZES", "8,32,64,128")
    fsdp = frozenset(int(x.strip()) for x in fsdp_raw.split(",") if x.strip())
    min_b = int(os.environ.get("TT_DUAL_SC_MIN_BYTES", "262144"))
    only_bf16 = os.environ.get("TT_DUAL_SC_ONLY_BF16", "1") == "1"
    ops_raw = os.environ.get("TT_DUAL_SC_PIN_OPS", "ag,rs")
    ops = {x.strip().lower() for x in ops_raw.split(",") if x.strip()}
    offload_small_ep_rs = (
        os.environ.get("TT_DUAL_SC_OFFLOAD_SMALL_EP_RS", "0") == "1"
    )
    group_match = os.environ.get("TT_DUAL_SC_GROUP_MATCH", "size").lower()
    if group_match not in ("size", "mesh"):
      raise ValueError(
          "TT_DUAL_SC_GROUP_MATCH must be 'size' or 'mesh', got"
          f" {group_match!r}"
      )
    ep_axes = _parse_axes(os.environ.get("TT_DUAL_SC_EP_AXES", "ep"))
    fsdp_axes = _parse_axes(
        os.environ.get("TT_DUAL_SC_FSDP_AXES", "efsdp,dp_shard")
    )
    small_raw = os.environ.get("TT_DUAL_SC_SMALL_EP_RS_MAX_BYTES", "").strip()
    small_ep_rs_max_bytes = int(small_raw) if small_raw else None
    return cls(
        ep_group_size=ep,
        fsdp_group_sizes=fsdp,
        min_bytes=min_b,
        only_bf16=only_bf16,
        pin_ag="ag" in ops,
        pin_rs="rs" in ops,
        pin_ep_rs="ep_rs" in ops,
        offload_small_ep_rs=offload_small_ep_rs,
        group_match=group_match,
        ep_axes=ep_axes,
        fsdp_axes=fsdp_axes,
        small_ep_rs_max_bytes=small_ep_rs_max_bytes,
    )


def _parse_axes(raw: str) -> tuple[str, ...]:
  return tuple(x.strip() for x in raw.split(",") if x.strip())


# Exact replica-group partition (order-insensitive) -> SparseCore id.
GroupCoreMap = dict[frozenset[frozenset[int]], int]


def _nested_shape(nested) -> list[int]:
  shape: list[int] = []
  cur = nested
  while isinstance(cur, (list, tuple)):
    shape.append(len(cur))
    if not cur:
      break
    cur = cur[0]
  return shape


def mesh_axis_groups(
    mesh_ranks, dim_names: tuple[str, ...] | list[str], axis: str
) -> list[tuple[int, ...]]:
  """Returns the rank groups along ``axis`` of a mesh given as nested lists.

  ``mesh_ranks`` is ``DeviceMesh.mesh.tolist()``; each returned group holds
  the ranks that differ only in their ``axis`` coordinate.
  """
  shape = _nested_shape(mesh_ranks)
  if len(shape) != len(dim_names):
    raise ValueError(
        f"mesh rank {len(shape)} does not match dim names {list(dim_names)}"
    )
  ax = list(dim_names).index(axis)

  def _at(idx: tuple[int, ...]) -> int:
    cur = mesh_ranks
    for i in idx:
      cur = cur[i]
    return int(cur)

  other = [range(n) for d, n in enumerate(shape) if d != ax]
  groups: list[tuple[int, ...]] = []
  for rest in itertools.product(*other):
    group = []
    for a in range(shape[ax]):
      idx = list(rest)
      idx.insert(ax, a)
      group.append(_at(tuple(idx)))
    groups.append(tuple(group))
  return groups


def build_group_core_map(
    sc0_partitions: list[list[tuple[int, ...]]],
    sc1_partitions: list[list[tuple[int, ...]]],
    rank_to_partition: list[int] | tuple[int, ...],
) -> GroupCoreMap:
  """Maps each axis's rank groups, in MLIR partition ids, to a SparseCore.

  ``rank_to_partition[r]`` is the replica id rank ``r`` has in the rewritten
  MLIR (after ``infer_and_remap_device_assignment_in_mlir``). SC0 partitions
  win when an SC1 axis has the same groups (e.g. ``efsdp`` of size 1 apart).
  """
  out: GroupCoreMap = {}
  for core_id, partitions in ((0, sc0_partitions), (1, sc1_partitions)):
    for groups in partitions:
      if not groups or len(groups[0]) <= 1:
        continue
      key = frozenset(
          frozenset(int(rank_to_partition[r]) for r in g) for g in groups
      )
      out.setdefault(key, core_id)
  return out


def _op_replica_partition(op_block: str) -> frozenset[frozenset[int]] | None:
  m = _DENSE_RG_RE.search(op_block)
  if m is None:
    return None
  parsed = _parse_dense_int_matrix(
      m.group("body"), int(m.group("ng")), int(m.group("gs"))
  )
  if parsed is None:
    return None
  rows, _ = parsed
  return frozenset(frozenset(r) for r in rows)


def _classify_core_id(
    op_block: str,
    group_size: int,
    config: DualScPinConfig,
    group_core_map: GroupCoreMap | None,
) -> int | None:
  """Returns 0 (EP), 1 (FSDP) or None (leave the collective alone)."""
  if config.group_match == "mesh":
    if not group_core_map:
      return None
    partition = _op_replica_partition(op_block)
    if partition is None:
      return None
    return group_core_map.get(partition)
  if group_size == config.ep_group_size:
    return 0
  if group_size in config.fsdp_group_sizes:
    return 1
  return None


def infer_mesh_axis_group_core_map(
    config: DualScPinConfig,
) -> GroupCoreMap | None:
  """Runtime helper: builds the ``mesh`` matching table from registered meshes.

  Uses the same physical-device mapping as
  ``infer_and_remap_device_assignment_in_mlir`` (whose remap rewrites replica
  ids into indices of PJRT's default device assignment). Returns None when no
  mesh is registered or ``torch.distributed`` is not initialized.
  """
  import torch.distributed as dist
  from torch_tpu._internal.distributed import device_mesh as tpu_device_mesh  # pytype: disable=import-error
  from torch_tpu._internal.distributed import tpu_distributed  # pytype: disable=import-error

  global_meshes = _REGISTERED_MESHES.get("global_meshes") or {}
  if not global_meshes or not dist.is_initialized():
    return None
  default_da = [int(d) for d in tpu_distributed.all_global_device_ids()]
  w = len(default_da)
  rank_to_dev = [
      int(d) for d in tpu_device_mesh.get_device_assignment(dist.group.WORLD)
  ]
  if len(rank_to_dev) != w:
    rank_to_dev = list(default_da)
  dev_to_q = {dev: q for q, dev in enumerate(default_da)}
  rank_to_q = [dev_to_q[dev] for dev in rank_to_dev]

  def _partitions(axes: tuple[str, ...]) -> list[list[tuple[int, ...]]]:
    out = []
    for axis in axes:
      for gm in global_meshes.values():
        names = tuple(getattr(gm, "mesh_dim_names", None) or ())
        if axis not in names:
          continue
        out.append(mesh_axis_groups(gm.mesh.tolist(), names, axis))
        break
    return out

  return build_group_core_map(
      _partitions(config.ep_axes), _partitions(config.fsdp_axes), rank_to_q
  )


def _parse_tensor_type(ty: str) -> tuple[list[int], str] | None:
  """Parses ``tensor<d0xd1x...xdtype>`` into ``(dims, dtype)``."""
  m = _TENSOR_TY_RE.match(ty.strip())
  if not m:
    return None
  parts = m.group("body").split("x")
  dtype = parts[-1]
  if dtype not in _DTYPE_BYTES:
    return None
  dims: list[int] = []
  for p in parts[:-1]:
    if not p.isdigit():
      return None
    dims.append(int(p))
  return dims, dtype


def _tensor_nbytes(ty: str) -> tuple[int, str] | None:
  parsed = _parse_tensor_type(ty)
  if parsed is None:
    return None
  dims, dtype = parsed
  return math.prod(dims) * _DTYPE_BYTES[dtype], dtype


def _escape_mlir_string(s: str) -> str:
  return s.replace("\\", "\\\\").replace('"', '\\"')


def _find_op_end_line(lines: list[str], start: int) -> int:
  """Finds the inclusive end line index of a possibly multi-line MLIR op."""
  line = lines[start]
  if _SIG_RE.search(line):
    return start
  # Multi-line op (e.g. stablehlo.reduce_scatter with region `({ ... })` or
  # wrapped attributes). Scan forward until we match the trailing signature on a
  # balanced line.
  paren_depth = 0
  brace_depth = 0
  for idx in range(start, len(lines)):
    ln = lines[idx]
    in_str = False
    esc = False
    for ch in ln:
      if esc:
        esc = False
        continue
      if ch == "\\":
        esc = True
        continue
      if ch == '"':
        in_str = not in_str
        continue
      if in_str:
        continue
      if ch == "(":
        paren_depth += 1
      elif ch == ")":
        paren_depth -= 1
      elif ch == "{":
        brace_depth += 1
      elif ch == "}":
        brace_depth -= 1
    if paren_depth <= 0 and brace_depth <= 0 and _SIG_RE.search(ln):
      return idx
  return -1


def annotate_donated_inputs_in_mlir(
    mlir_text: str, donated_inputs: list[int] | tuple[int, ...]
) -> str:
  """Adds ``jax.buffer_donor = true`` to ``func.func @main`` args if needed."""
  if not donated_inputs:
    return mlir_text
  donated_set = set(donated_inputs)
  # Locate `func.func @main(` header.
  m = re.search(r'(func\.func\s+(?:public\s+)?@main\s*\()', mlir_text)
  if not m:
    return mlir_text
  start = m.end()
  # Find matching closing `)` of the argument list.
  depth = 1
  pos = start
  while pos < len(mlir_text) and depth > 0:
    ch = mlir_text[pos]
    if ch == "(":
      depth += 1
    elif ch == ")":
      depth -= 1
    pos += 1
  if depth != 0:
    return mlir_text
  arg_list_str = mlir_text[start : pos - 1]
  # Split top-level comma-separated arguments.
  args: list[str] = []
  cur: list[str] = []
  b_depth = 0
  p_depth = 0
  a_depth = 0
  for ch in arg_list_str:
    if ch == "{":
      b_depth += 1
    elif ch == "}":
      b_depth -= 1
    elif ch == "(":
      p_depth += 1
    elif ch == ")":
      p_depth -= 1
    elif ch == "<":
      a_depth += 1
    elif ch == ">":
      a_depth -= 1
    if ch == "," and b_depth == 0 and p_depth == 0 and a_depth == 0:
      args.append("".join(cur))
      cur = []
    else:
      cur.append(ch)
  if cur:
    args.append("".join(cur))

  def _split_trailing_loc(arg_str: str) -> tuple[str, str]:
    """Splits any trailing ``loc(...)`` (including nested parens) off an arg."""
    s = arg_str.rstrip()
    if not s.endswith(")"):
      return s, ""
    depth = 0
    for j in range(len(s) - 1, -1, -1):
      c = s[j]
      if c == ")":
        depth += 1
      elif c == "(":
        depth -= 1
        if depth == 0:
          prefix = s[:j]
          if prefix.endswith("loc") and (
              len(prefix) == 3 or prefix[-4].isspace()
          ):
            head = prefix[:-3].rstrip()
            return head, s[len(head) :]
          break
    return s, ""

  modified = False
  for idx in donated_set:
    if 0 <= idx < len(args) and "jax.buffer_donor" not in args[idx]:
      a_head, a_loc = _split_trailing_loc(args[idx])
      if a_head.endswith("}"):
        args[idx] = a_head[:-1] + ", jax.buffer_donor = true}" + a_loc
      else:
        args[idx] = a_head + " {jax.buffer_donor = true}" + a_loc
      modified = True
  if not modified:
    return mlir_text
  return mlir_text[:start] + ",".join(args) + mlir_text[pos - 1 :]


def rewrite_mlir_dual_sc_collectives(
    mlir_text: str,
    config: DualScPinConfig | None = None,
    group_core_map: GroupCoreMap | None = None,
) -> tuple[str, dict[str, int]]:
  """Outlines EP (SC0) and FSDP (SC1) collectives into manual-offload calls.

  With ``config.group_match == "mesh"``, ``group_core_map`` (see
  ``build_group_core_map``) decides each collective's SparseCore from its
  exact replica groups; without it nothing is pinned.

  Returns:
    ``(rewritten_mlir_text, stats_dict)``
  """
  if config is None:
    config = DualScPinConfig.from_env()

  lines = mlir_text.splitlines()
  out_lines: list[str] = []
  helper_funcs: list[str] = []
  stats = {
      "sc0_ag": 0,
      "sc0_rs": 0,
      "sc1_ag": 0,
      "sc1_rs": 0,
      "sc_small_ep_rs": 0,
      "skipped_small_or_dtype": 0,
      "skipped_unmatched_group": 0,
      "skipped_unparsed": 0,
  }

  fn_counter = 0
  i = 0
  while i < len(lines):
    line = lines[i]
    head = _COLL_HEAD_RE.match(line)
    if not head:
      out_lines.append(line)
      i += 1
      continue

    op_kind = head.group("op")
    can_small_ep_rs = op_kind == "reduce_scatter" and config.offload_small_ep_rs
    if (op_kind == "all_gather" and not config.pin_ag) or (
        op_kind == "reduce_scatter"
        and not config.pin_rs
        and not config.pin_ep_rs
        and not can_small_ep_rs
    ):
      out_lines.append(line)
      i += 1
      continue

    end_idx = _find_op_end_line(lines, i)
    if end_idx < 0:
      stats["skipped_unparsed"] += 1
      out_lines.append(line)
      i += 1
      continue

    op_lines = lines[i : end_idx + 1]
    op_block = "\n".join(op_lines)
    sig = _SIG_RE.search(op_lines[-1])
    rg = _REPLICA_GROUPS_RE.search(op_block)
    if sig is None or rg is None:
      stats["skipped_unparsed"] += 1
      out_lines.extend(op_lines)
      i = end_idx + 1
      continue

    in_ty = sig.group("in_ty")
    out_ty = sig.group("out_ty")
    loc_str = sig.group("loc") or ""
    in_info = _tensor_nbytes(in_ty)
    out_info = _tensor_nbytes(out_ty)
    if in_info is None or out_info is None:
      stats["skipped_small_or_dtype"] += 1
      out_lines.extend(op_lines)
      i = end_idx + 1
      continue

    max_bytes = max(in_info[0], out_info[0])
    dtype = in_info[1]
    group_size = int(rg.group("gs"))
    group_core = _classify_core_id(op_block, group_size, config, group_core_map)
    is_ep_group = group_core == 0

    # Small EP f32 router-score reduce-scatter (e.g. f32[65536,10] -> f32[4096,10])
    # otherwise falls back to a synchronous TensorCore barrier. Outlining with
    # sparseoffload bypasses XLA's size check so it runs asynchronously on SC.
    is_small_ep_rs = (
        can_small_ep_rs
        and is_ep_group
        and dtype == "f32"
        and max_bytes < config.small_ep_rs_limit
    )

    if is_small_ep_rs:
      core_ids = [0, 1]
      core_id_mutability = True
      tag = "sm_ep_rs"
      fn_name = f"tt_sc_{tag}_{fn_counter}"
      fn_counter += 1
      stats["sc_small_ep_rs"] += 1
    else:
      if op_kind == "reduce_scatter" and not (
          config.pin_rs or (config.pin_ep_rs and is_ep_group)
      ):
        out_lines.extend(op_lines)
        i = end_idx + 1
        continue
      if max_bytes < config.min_bytes or (config.only_bf16 and dtype != "bf16"):
        stats["skipped_small_or_dtype"] += 1
        out_lines.extend(op_lines)
        i = end_idx + 1
        continue

      if group_core is None:
        stats["skipped_unmatched_group"] += 1
        out_lines.extend(op_lines)
        i = end_idx + 1
        continue
      core_id = group_core

      core_ids = [core_id]
      core_id_mutability = False
      tag = "ag" if op_kind == "all_gather" else "rs"
      fn_name = f"tt_sc{core_id}_{tag}_{fn_counter}"
      fn_counter += 1
      stats[f"sc{core_id}_{tag}"] += 1

    res_ssa = head.group("res")
    operand_ssa = head.group("operand")
    indent = head.group("indent")

    # Rewrite first line of the op inside the private helper to bind `%tt_sc_in`
    # and produce `%tt_sc_out`, avoiding any SSA name collision with `^bb0` args.
    first_rest = head.group("rest")
    helper_body_lines = [
        f'    %tt_sc_out = "stablehlo.{op_kind}"(%tt_sc_in){first_rest}'
    ]
    for extra_ln in op_lines[1:]:
      # Preserve relative indentation inside any reduce_scatter region.
      if extra_ln.startswith(indent):
        helper_body_lines.append("    " + extra_ln[len(indent) :])
      else:
        helper_body_lines.append("    " + extra_ln.lstrip())

    helper_fn = "\n".join(
        [
            f"  func.func private @{fn_name}(%tt_sc_in: {in_ty}) -> {out_ty} {{",
            *helper_body_lines,
            f"    func.return %tt_sc_out : {out_ty}",
            "  }",
        ]
    )
    helper_funcs.append(helper_fn)

    backend_cfg_json = json.dumps(
        {
            "sparse_core_config": {
                "core_ids": core_ids,
                "core_id_mutability": core_id_mutability,
            }
        }
    )
    escaped_cfg = _escape_mlir_string(backend_cfg_json)
    call_line = (
        f"{indent}{res_ssa} = func.call @{fn_name}({operand_ssa}) "
        f'{{mhlo.frontend_attributes = {{_xla_compute_type = "sparseoffload", '
        f'backend_config = "{escaped_cfg}"}}}} '
        f": ({in_ty}) -> {out_ty}{loc_str}"
    )
    out_lines.append(call_line)
    i = end_idx + 1

  if not helper_funcs:
    return mlir_text, stats

  # Insert helper functions right before the closing `}` of the top-level
  # `module { ... }` (and strictly before any trailing `{-# ... #-}` resource
  # section).
  resource_idx = len(out_lines)
  for idx, ln in enumerate(out_lines):
    if ln.lstrip().startswith("{-#"):
      resource_idx = idx
      break

  insert_idx = -1
  for idx in range(resource_idx - 1, -1, -1):
    ln = out_lines[idx]
    stripped = ln.strip()
    if ln.startswith("}") and (
        stripped == "}" or stripped.startswith("} loc(")
    ):
      insert_idx = idx
      break

  if insert_idx < 0:
    logger.warning(
        "[dual_sc_mlir_pass] Could not find closing '}' of MLIR module; "
        "skipping dual-SC rewrite."
    )
    return mlir_text, {k: 0 for k in stats}

  final_lines = (
      out_lines[:insert_idx] + helper_funcs + out_lines[insert_idx:]
  )
  return "\n".join(final_lines) + "\n", stats
