# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""StableHLO MLIR IR pass for explicit Dual-SparseCore collective pinning.

Why this pass exists
--------------------
TPU v7x chips have two SparseCores (``SC0`` and ``SC1``). With XLA's default
auto-offload, Expert Parallelism (EP) and FSDP collectives share and contend on
the same SparseCore queues (for example, large FSDP expert-weight gathers can
head-of-line block latency-sensitive EP token gathers).

What the rewrite does
---------------------
This pass intercepts the lowered StableHLO MLIR module right before XLA
compilation (via ``build_mlir`` -> ``jaxlib.mlir`` IR rewrite ->
``parse_mlir_text`` -> ``compile_mlir``). Operating directly on parsed
``jaxlib.mlir`` IR (verified via ``module.operation.verify()``), it performs
three steps in a single parse/serialize round trip:

1. **Buffer donation:** attaches ``jax.buffer_donor = true`` to ``@main``'s
   ``arg_attrs`` for any donated input positions.
2. **Device-assignment remapping:** verifies the partition-ID permutation
   between TorchTitan's registered ``DeviceMesh`` hierarchy and PJRT's default
   device assignment, and remaps ``replica_groups`` / ``source_target_pairs``
   attributes in-place as typed ``DenseIntElementsAttr`` matrices.
3. **Dual-SC collective outlining:** walks all operations (including nested
   ``stablehlo.while`` scan bodies). For each qualifying
   ``stablehlo.all_gather`` or ``stablehlo.reduce_scatter`` op:

   - Reads ``replica_groups`` shape ``tensor<GxSxi64>`` to classify group size
     ``S`` against ``ep_group_size`` (``SC0``) or ``fsdp_group_sizes``
     (``SC1``), subject to ``min_bytes``, ``only_bf16``, and ``pin_ops`` from
     ``DualSparseCoreConfig``.
   - Outlines the single collective op into a private ``func.func`` callee at
     the end of the module using ``op.clone()`` (automatically preserving
     attributes, reduction regions, bounded shapes, and debug ``loc(...)``).
   - Replaces the original op with a ``func.call`` carrying::

         mhlo.frontend_attributes = {
             _xla_compute_type = "sparseoffload",
             backend_config = '{"sparse_core_config": {"core_ids": [C], "core_id_mutability": false}}'
         }

XLA's ``SparseCoreManualOffload`` and ``ConfigureCollectivesInManualRegion``
passes recognize those frontend attributes and compile each callee as an
``OFFLOAD_MANUAL`` program pinned strictly to ``SC0`` (EP) or ``SC1`` (FSDP),
separating cross-mesh traffic onto independent SparseCores.

Example (before -> after)::

    // Before:
    %1 = "stablehlo.all_gather"(%0) <{
        all_gather_dim = 0 : i64,
        replica_groups = dense<[[0, 1, ..., 15], ...]> : tensor<32x16xi64>
    }> : (tensor<1024x4096xbf16>) -> tensor<16384x4096xbf16>

    // After:
    %1 = func.call @tt_sc0_ag_0(%0) {mhlo.frontend_attributes = {
        _xla_compute_type = "sparseoffload",
        backend_config = "{\"sparse_core_config\": {\"core_ids\": [0], \"core_id_mutability\": false}}"
    }} : (tensor<1024x4096xbf16>) -> tensor<16384x4096xbf16>

    func.func private @tt_sc0_ag_0(%arg0: tensor<1024x4096xbf16>)
        -> tensor<16384x4096xbf16> {
      %0 = "stablehlo.all_gather"(%arg0) <{...}>
          : (tensor<1024x4096xbf16>) -> tensor<16384x4096xbf16>
      func.return %0 : tensor<16384x4096xbf16>
    }

Why device-assignment remapping is needed
-----------------------------------------
``parse_mlir_text`` constructs a fresh MLIR module without TorchTPU's C++
``ContextedModule::device_assignment_``, so ``compile_mlir`` compiles against
PJRT's default device assignment. Remapping ``replica_groups`` and
``source_target_pairs`` to PJRT's default device assignment restores exact
physical device groups and 3D torus topology. Inner ``build_mlir_module=True``
scan-body extractions are skipped because their collectives are inlined into
the outer executable where the full rewrite runs.

Configured via ``TpuGraphTrainerCompileConfig.dual_sc_collectives``
(``DualSparseCoreConfig`` in ``graph_trainer/config.py``).

TODO: Once ``torch_tpu`` exposes a pre-compile hook passing the live MLIR
module directly to Python, drop the text round-trip, device-assignment remap,
and ``traverse_and_compile`` hook.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import json
import logging
import math
import re
from typing import TYPE_CHECKING

import numpy as np

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
  from torchtitan.experiments.tpu.graph_trainer.config import (
      DualSparseCoreConfig,
  )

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

_BOUNDS_RE = re.compile(r"#stablehlo\.bounds<([^>]+)>")
_EXPLICIT_SHARDING_RE = re.compile(r"devices=\[|maximal\s+device=")
_CUSTOM_CALL_DEVICE_ATTR_RE = re.compile(
    r"\b(?:replica_groups|source_target_pairs|replicaGroups|sourceTargetPairs)\b"
)
_DEVICE_ID_OPS = frozenset({
    "stablehlo.partition_id",
    "stablehlo.replica_id",
    "mhlo.partition_id",
    "mhlo.replica_id",
})
_CUSTOM_CALL_OPS = frozenset({
    "stablehlo.custom_call",
    "mhlo.custom_call",
})

_REGISTERED_MESHES: dict[str, object] = {}


def _import_mlir():
  """Lazy import of JAX's MLIR bindings so host-only code stays import-safe."""
  from jax._src.interpreters import mlir as jm  # pylint: disable=g-import-not-at-top
  try:
    from jaxlib.mlir import ir  # pylint: disable=g-import-not-at-top
    from jaxlib.mlir.dialects import func  # pylint: disable=g-import-not-at-top
  except ModuleNotFoundError:
    from jax._src.lib.mlir import ir  # pylint: disable=g-import-not-at-top
    from jax._src.lib.mlir.dialects import func  # pylint: disable=g-import-not-at-top

  return ir, func, jm


def register_parallel_meshes(world_mesh, global_meshes, single_axis_meshes) -> None:
  """Records TorchTitan's DeviceMesh hierarchy for device_assignment verification."""
  _REGISTERED_MESHES["world_mesh"] = world_mesh
  _REGISTERED_MESHES["global_meshes"] = dict(global_meshes)
  _REGISTERED_MESHES["single_axis_meshes"] = dict(single_axis_meshes)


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

  @classmethod
  def from_config(cls, config: "DualSparseCoreConfig") -> DualScPinConfig:
    ops = {op.lower() for op in config.pin_ops}
    return cls(
        ep_group_size=config.ep_group_size,
        fsdp_group_sizes=frozenset(config.fsdp_group_sizes),
        min_bytes=config.min_bytes,
        only_bf16=config.only_bf16,
        pin_ag="ag" in ops,
        pin_rs="rs" in ops,
        pin_ep_rs="ep_rs" in ops,
        offload_small_ep_rs=config.offload_small_ep_rs,
    )


def _walk_ops(op) -> Iterator:
  """Yields ``op`` and all nested ``ir.Operation``s in snapshot-safe pre-order."""
  operation = op.operation
  yield operation
  for region in operation.regions:
    for block in region.blocks:
      for child in list(block.operations):
        yield from _walk_ops(child)


def _read_dense_int_matrix(ir, attr) -> np.ndarray | None:
  """Reads a 2D int64 ``DenseIntElementsAttr`` into a NumPy array, or ``None``."""
  try:
    dense = ir.DenseIntElementsAttr(attr)
  except (TypeError, ValueError):
    return None
  if dense.is_splat:
    shape = tuple(int(d) for d in ir.ShapedType(dense.type).shape)
    if len(shape) != 2:
      return None
    return np.full(shape, int(dense[0]), dtype=np.int64)
  arr = np.asarray(dense, dtype=np.int64)
  if arr.ndim != 2:
    return None
  return arr


def _iter_op_attributes(op) -> Iterator[tuple[str, object]]:
  """Yields ``(name, attr)`` pairs across ``jaxlib.mlir`` binding versions."""
  attrs = op.attributes
  if hasattr(attrs, "items"):
    yield from attrs.items()
    return
  for entry in attrs:
    if isinstance(entry, str):
      yield entry, attrs[entry]
    else:
      yield entry.name, entry.attr


def _iter_dict_attr(dict_attr) -> Iterator[tuple[str, object]]:
  """Yields ``(name, attr)`` pairs from an MLIR ``DictAttr``."""
  for entry in dict_attr:
    if isinstance(entry, str):
      yield entry, dict_attr[entry]
    else:
      yield entry.name, entry.attr


def _attr_to_str(ir, attr) -> str:
  try:
    return ir.StringAttr(attr).value
  except (TypeError, ValueError):
    return str(attr)


_SHARDING_ATTR_NAMES = (
    "mhlo.sharding",
    "sdy.sharding",
    "sdy.sharding_per_value",
)


def _attr_has_explicit_sharding(ir, attr_name: str, attr) -> bool:
  """Returns True if a sharding attribute encodes explicit device assignments."""
  if attr_name == "mhlo.sharding":
    return bool(_EXPLICIT_SHARDING_RE.search(_attr_to_str(ir, attr)))
  if attr_name in ("sdy.sharding", "sdy.sharding_per_value"):
    return True
  return False


def _find_unremapped_device_id_dependency_ir(
    ir, module, w: int
) -> str | None:
  """Detects device-ID-dependent IR not rewritten by ``_remap_partition_ids_ir``."""
  for op in _walk_ops(module.operation):
    op_name = op.operation.name
    if op_name in _DEVICE_ID_OPS:
      return f"op:{op_name}"

    if op_name in _CUSTOM_CALL_OPS:
      for attr_name, attr in _iter_op_attributes(op):
        if _CUSTOM_CALL_DEVICE_ATTR_RE.search(
            attr_name
        ) or _CUSTOM_CALL_DEVICE_ATTR_RE.search(_attr_to_str(ir, attr)):
          return f"custom_call:{attr_name}"

    # Look up the sharding attributes by name instead of iterating all of
    # them: reading every attribute casts large constants too, and the
    # bindings cannot cast complex ones (e.g. a RoPE ``freqs_cis`` buffer).
    for attr_name in _SHARDING_ATTR_NAMES:
      if attr_name in op.attributes and _attr_has_explicit_sharding(
          ir, attr_name, op.attributes[attr_name]
      ):
        return f"attr:{attr_name}"

    for array_attr_name in ("arg_attrs", "res_attrs"):
      if array_attr_name not in op.attributes:
        continue
      try:
        arr_attr = ir.ArrayAttr(op.attributes[array_attr_name])
      except (TypeError, ValueError):
        continue
      for elem in arr_attr:
        try:
          d = ir.DictAttr(elem)
        except (TypeError, ValueError):
          continue
        for attr_name, attr in _iter_dict_attr(d):
          if _attr_has_explicit_sharding(ir, attr_name, attr):
            return f"{array_attr_name}:{attr_name}"

    if "replica_groups" in op.attributes:
      arr = _read_dense_int_matrix(ir, op.attributes["replica_groups"])
      if arr is None or (
          arr.size > 0
          and (arr.size != w or not bool(np.all((arr >= 0) & (arr < w))))
      ):
        return f"unhandled_replica_groups:{op_name}"

    if "source_target_pairs" in op.attributes:
      arr = _read_dense_int_matrix(ir, op.attributes["source_target_pairs"])
      if arr is None or (
          arr.size > 0
          and (arr.shape[1] != 2 or not bool(np.all((arr >= 0) & (arr < w))))
      ):
        return f"unhandled_source_target_pairs:{op_name}"

  return None


def _extract_distinct_replica_groups_ir(
    ir, module
) -> tuple[list[tuple[str, int, int, tuple[tuple[int, ...], ...]]], bool]:
  """Collects distinct ``(op_name, ng, gs, rows)`` 2D ``replica_groups`` from ``module``.

  Returns ``(ordered_groups, saw_any_replica_groups_attr)``.
  """
  seen: set[tuple[str, int, int, tuple[tuple[int, ...], ...]]] = set()
  ordered: list[tuple[str, int, int, tuple[tuple[int, ...], ...]]] = []
  saw_any = False
  for op in _walk_ops(module.operation):
    if "replica_groups" not in op.attributes:
      continue
    saw_any = True
    arr = _read_dense_int_matrix(ir, op.attributes["replica_groups"])
    if arr is None:
      continue
    ng, gs = int(arr.shape[0]), int(arr.shape[1])
    key = (
        op.operation.name,
        ng,
        gs,
        tuple(tuple(int(x) for x in row) for row in arr.tolist()),
    )
    if key not in seen:
      seen.add(key)
      ordered.append(key)
  return ordered, saw_any


def _remap_partition_ids_ir(
    ir, module, p_to_q: list[int]
) -> dict[str, int]:
  """Rewrites ``replica_groups`` and ``source_target_pairs`` in-place via ``p -> p_to_q[p]``."""
  w = len(p_to_q)
  if p_to_q == list(range(w)):
    return {"remapped_rg": 0, "remapped_stp": 0}

  lut = np.asarray(p_to_q, dtype=np.int64)
  counts = {"remapped_rg": 0, "remapped_stp": 0}

  for op in _walk_ops(module.operation):
    if "replica_groups" in op.attributes:
      arr = _read_dense_int_matrix(ir, op.attributes["replica_groups"])
      if arr is not None and arr.size == w and np.all((arr >= 0) & (arr < w)):
        new_rows = lut[arr]
        # Match device_assignment_pipeline.cc: sort rows by first element while
        # strictly preserving intra-row order.
        order = np.argsort(new_rows[:, 0], kind="stable")
        new_rows = np.ascontiguousarray(new_rows[order], dtype=np.int64)
        op.attributes["replica_groups"] = ir.DenseIntElementsAttr.get(new_rows)
        counts["remapped_rg"] += 1

    if "source_target_pairs" in op.attributes:
      arr = _read_dense_int_matrix(ir, op.attributes["source_target_pairs"])
      if (
          arr is not None
          and arr.shape[1] == 2
          and np.all((arr >= 0) & (arr < w))
      ):
        new_rows = np.ascontiguousarray(lut[arr], dtype=np.int64)
        op.attributes["source_target_pairs"] = ir.DenseIntElementsAttr.get(
            new_rows
        )
        counts["remapped_stp"] += 1

  return counts


def _resolve_and_remap_device_assignment_ir(
    ir,
    module,
    default_da: list[int],
    candidates: list[tuple[str, list[int]]],
    expected_subgroups_by_gs: dict[int, list[frozenset[tuple[int, ...]]]],
    my_pg_groups_by_gs: dict[int, set[tuple[int, ...]]],
) -> dict[str, object]:
  """Verifies which ``resolved_da`` PyBuildMlir used and remaps ``module`` in-place."""
  w = len(default_da)
  all_rgs, saw_any_rg = _extract_distinct_replica_groups_ir(ir, module)
  distinct_rgs = [rg for rg in all_rgs if rg[1] * rg[2] == w]
  if not distinct_rgs:
    if saw_any_rg:
      return {
          "verified": False,
          "reason": "unparsed_or_dense_resource_replica_groups",
      }
    return {"verified": True, "candidate": "no_collectives", "identity": True}

  default_set = set(default_da)
  dev_to_default_q = {dev: q for q, dev in enumerate(default_da)}

  matched_remaps: dict[tuple[int, ...], list[str]] = {}

  for name, cand_da in candidates:
    if len(cand_da) != w or set(cand_da) != default_set:
      continue
    ok = True
    for op_name, ng, gs, rows in distinct_rgs:
      if any(p < 0 or p >= w for row in rows for p in row):
        ok = False
        break
      phys_rows = [tuple(cand_da[p] for p in row) for row in rows]
      phys_set = frozenset(phys_rows)
      if ng == 1 and gs == w and op_name == "stablehlo.all_reduce":
        # Full-world (1, W) all_reduce is commutative (e.g. loss / grad_norm),
        # so intra-row ordering does not affect semantics; only require a full
        # permutation of all W devices. Order-sensitive (1, W) collectives
        # (all_gather, reduce_scatter, etc.) require exact ordered matching.
        if set(phys_rows[0]) != default_set:
          ok = False
          break
        continue
      valid_sets = expected_subgroups_by_gs.get(gs)
      my_groups = my_pg_groups_by_gs.get(gs)
      if gs < w and not valid_sets:
        # Require a complete partition of all W devices into subgroups of size
        # gs; validating only this rank's single subgroup in my_groups leaves
        # the remaining (W // gs - 1) rows unconstrained.
        ok = False
        break
      if not valid_sets and not my_groups:
        ok = False
        break
      if valid_sets and phys_set not in valid_sets:
        ok = False
        break
      if my_groups and not any(r in my_groups for r in phys_rows):
        ok = False
        break
    if ok:
      p_to_q_key = tuple(dev_to_default_q[dev] for dev in cand_da)
      matched_remaps.setdefault(p_to_q_key, []).append(name)

  if not matched_remaps:
    return {
        "verified": False,
        "num_distinct_rgs": len(distinct_rgs),
        "rg_shapes": [(ng, gs) for _, ng, gs, _ in distinct_rgs],
        "first_rg_head": distinct_rgs[0][3][:2],
        "num_candidates": len(candidates),
    }

  if len(matched_remaps) > 1:
    return {
        "verified": False,
        "reason": "ambiguous_candidates",
        "matching_candidates": [
            names[0] for names in matched_remaps.values()
        ],
        "num_distinct_remaps": len(matched_remaps),
        "num_distinct_rgs": len(distinct_rgs),
        "rg_shapes": [(ng, gs) for _, ng, gs, _ in distinct_rgs],
        "num_candidates": len(candidates),
    }

  ((p_to_q_tuple, matched_names),) = matched_remaps.items()
  matched_name = matched_names[0]
  p_to_q = list(p_to_q_tuple)
  is_identity = p_to_q == list(range(w))
  if not is_identity:
    unsupported_dep = _find_unremapped_device_id_dependency_ir(ir, module, w)
    if unsupported_dep is not None:
      return {
          "verified": False,
          "reason": "unsupported_device_id_dependency",
          "dependency": unsupported_dep,
          "candidate": matched_name,
          "identity": False,
          "num_distinct_rgs": len(distinct_rgs),
      }
  remap_counts = _remap_partition_ids_ir(ir, module, p_to_q)
  return {
      "verified": True,
      "candidate": matched_name,
      "identity": is_identity,
      "num_distinct_rgs": len(distinct_rgs),
      **remap_counts,
  }


def _collect_runtime_da_inputs():
  """Queries ``torch_tpu`` and registered ``DeviceMesh``es for DA candidates."""
  import torch.distributed as dist  # pylint: disable=g-import-not-at-top
  from torch_tpu._internal.distributed import device_mesh as tpu_device_mesh  # pylint: disable=g-import-not-at-top  # pytype: disable=import-error
  from torch_tpu._internal.distributed import tpu_distributed  # pylint: disable=g-import-not-at-top  # pytype: disable=import-error

  default_da = [int(d) for d in tpu_distributed.all_global_device_ids()]
  w = len(default_da)
  if w <= 1 or not dist.is_initialized():
    return None

  rank_to_dev = [
      int(d) for d in tpu_device_mesh.get_device_assignment(dist.group.WORLD)
  ]
  if len(rank_to_dev) != w:
    rank_to_dev = list(default_da)

  # Match ProcessGroupTpu::ComputeRankToTopologyOrder exactly:
  # key = (slice_index, x, y, z, core_on_chip, id).
  attrs_by_id = {
      int(a.id): a for a in tpu_distributed.global_device_attributes()
  }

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
    except Exception:  # pylint: disable=broad-exception-caught
      pass

  global_meshes = _REGISTERED_MESHES.get("global_meshes") or {}
  for mname, gm in global_meshes.items():
    try:
      mt = gm.mesh
    except Exception:  # pylint: disable=broad-exception-caught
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
    from torch.distributed import distributed_c10d  # pylint: disable=g-import-not-at-top

    for pg in list(distributed_c10d._world.pg_map.keys()):  # pylint: disable=protected-access
      _add_my_pg(pg)
  except Exception:  # pylint: disable=broad-exception-caught
    pass

  _add_cand("default_da", default_da)
  return default_da, candidates, expected_subgroups_by_gs, my_pg_groups_by_gs


def _infer_and_remap_device_assignment_ir(ir, module) -> dict[str, object]:
  runtime_inputs = _collect_runtime_da_inputs()
  if runtime_inputs is None:
    return {"verified": True, "candidate": "single_device", "identity": True}
  default_da, candidates, expected_subgroups_by_gs, my_pg_groups_by_gs = (
      runtime_inputs
  )
  return _resolve_and_remap_device_assignment_ir(
      ir,
      module,
      default_da=default_da,
      candidates=candidates,
      expected_subgroups_by_gs=expected_subgroups_by_gs,
      my_pg_groups_by_gs=my_pg_groups_by_gs,
  )


def _annotate_donated_inputs_ir(
    ir, func, module, donated_inputs: list[int] | tuple[int, ...]
) -> None:
  """Adds ``jax.buffer_donor = true`` to ``@main``'s ``arg_attrs`` in-place."""
  if not donated_inputs:
    return
  donated_set = set(donated_inputs)
  main_op = None
  for op in module.body.operations:
    op_view = op.opview if isinstance(op, ir.Operation) else op
    if (
        isinstance(op_view, func.FuncOp)
        and op_view.name.value == "main"
    ):
      main_op = op_view
      break
  if main_op is None:
    return

  existing = list(main_op.arg_attrs)
  num_args = len(main_op.type.inputs)
  if len(existing) < num_args:
    existing.extend(ir.DictAttr.get({}) for _ in range(num_args - len(existing)))

  modified = False
  for idx in donated_set:
    if 0 <= idx < num_args:
      attr_map = {a.name: a.attr for a in ir.DictAttr(existing[idx])}
      if "jax.buffer_donor" not in attr_map:
        attr_map["jax.buffer_donor"] = ir.BoolAttr.get(True)
        existing[idx] = ir.DictAttr.get(attr_map)
        modified = True
  if modified:
    main_op.arg_attrs = ir.ArrayAttr.get(existing)


def _tensor_type_nbytes(ir, ty) -> tuple[int, str] | None:
  """Returns ``(nbytes, dtype_str)`` for static or bounded ``RankedTensorType``."""
  if not isinstance(ty, ir.RankedTensorType):
    return None
  rt = ir.RankedTensorType(ty)
  dtype = str(rt.element_type)
  if dtype not in _DTYPE_BYTES:
    return None

  raw_dims = list(rt.shape)
  dyn_size = ir.ShapedType.get_dynamic_size()
  bounds: list[int | None] | None = None
  if any(d == dyn_size or d < 0 for d in raw_dims):
    encoding = rt.encoding
    if encoding is None:
      return None
    if hasattr(encoding, "bounds"):
      bounds = [
          int(b) if (b != dyn_size and b >= 0) else None
          for b in encoding.bounds
      ]
    else:
      bm = _BOUNDS_RE.search(str(encoding))
      if bm is None:
        return None
      raw_bounds = [b.strip() for b in bm.group(1).split(",")]
      bounds = [int(b) if b.isdigit() else None for b in raw_bounds]
    if len(bounds) != len(raw_dims):
      return None

  dims: list[int] = []
  for idx, d in enumerate(raw_dims):
    if d != dyn_size and d >= 0:
      dims.append(int(d))
    elif bounds is not None and bounds[idx] is not None:
      dims.append(bounds[idx])
    else:
      return None
  return math.prod(dims) * _DTYPE_BYTES[dtype], dtype


def _replica_group_size(ir, op) -> int | None:
  """Reads collective group width ``S`` from ``replica_groups : tensor<GxSxi64>``."""
  if "replica_groups" not in op.attributes:
    return None
  rg_type = op.attributes["replica_groups"].type
  if not isinstance(rg_type, ir.ShapedType):
    return None
  shape = ir.ShapedType(rg_type).shape
  if len(shape) != 2 or shape[1] <= 0:
    return None
  return int(shape[1])


def _resolve_pin_config(
    config: DualScPinConfig | "DualSparseCoreConfig | None",
) -> DualScPinConfig:
  if config is None:
    return DualScPinConfig()
  if isinstance(config, DualScPinConfig):
    return config
  return DualScPinConfig.from_config(config)


def _rewrite_dual_sc_collectives_ir(
    ir,
    func,
    module,
    config: DualScPinConfig | "DualSparseCoreConfig | None" = None,
) -> dict[str, int]:
  """Outlines qualifying EP (SC0) and FSDP (SC1) collectives in ``module`` in-place."""
  pin_config = _resolve_pin_config(config)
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

  # Snapshot candidate collectives before appending helper functions to
  # `module.body`, so cloned ops inside helpers are never revisited.
  targets = [
      op
      for op in _walk_ops(module.operation)
      if op.name in ("stablehlo.all_gather", "stablehlo.reduce_scatter")
  ]

  fn_counter = 0
  for op in targets:
    op_kind = (
        "all_gather" if op.name == "stablehlo.all_gather" else "reduce_scatter"
    )
    can_small_ep_rs = (
        op_kind == "reduce_scatter" and pin_config.offload_small_ep_rs
    )
    if (op_kind == "all_gather" and not pin_config.pin_ag) or (
        op_kind == "reduce_scatter"
        and not pin_config.pin_rs
        and not pin_config.pin_ep_rs
        and not can_small_ep_rs
    ):
      continue

    group_size = _replica_group_size(ir, op)
    if len(op.operands) != 1 or len(op.results) != 1 or group_size is None:
      stats["skipped_unparsed"] += 1
      continue

    operand = op.operands[0]
    result = op.results[0]
    in_info = _tensor_type_nbytes(ir, operand.type)
    out_info = _tensor_type_nbytes(ir, result.type)
    if in_info is None or out_info is None:
      stats["skipped_small_or_dtype"] += 1
      continue

    max_bytes = max(in_info[0], out_info[0])
    dtype = in_info[1]

    # Small EP f32 router-score reduce-scatter (e.g. f32[65536,10] -> f32[4096,10])
    # otherwise falls back to a synchronous TensorCore barrier. Outlining with
    # sparseoffload bypasses XLA's size check so it runs asynchronously on SC.
    is_small_ep_rs = (
        can_small_ep_rs
        and group_size == pin_config.ep_group_size
        and dtype == "f32"
        and max_bytes < pin_config.min_bytes
    )

    if is_small_ep_rs:
      core_ids = [0, 1]
      core_id_mutability = True
      fn_name = f"tt_sc_sm_ep_rs_{fn_counter}"
      fn_counter += 1
      stats["sc_small_ep_rs"] += 1
    else:
      if op_kind == "reduce_scatter" and not (
          pin_config.pin_rs
          or (pin_config.pin_ep_rs and group_size == pin_config.ep_group_size)
      ):
        continue
      if max_bytes < pin_config.min_bytes or (
          pin_config.only_bf16 and dtype != "bf16"
      ):
        stats["skipped_small_or_dtype"] += 1
        continue

      if group_size == pin_config.ep_group_size:
        core_id = 0
      elif group_size in pin_config.fsdp_group_sizes:
        core_id = 1
      else:
        stats["skipped_unmatched_group"] += 1
        continue

      core_ids = [core_id]
      core_id_mutability = False
      tag = "ag" if op_kind == "all_gather" else "rs"
      fn_name = f"tt_sc{core_id}_{tag}_{fn_counter}"
      fn_counter += 1
      stats[f"sc{core_id}_{tag}"] += 1

    fn_type = ir.FunctionType.get([operand.type], [result.type])
    with ir.InsertionPoint(module.body), op.location:
      helper = func.FuncOp(fn_name, fn_type, visibility="private")
      entry = helper.add_entry_block(arg_locs=[op.location])
      with ir.InsertionPoint(entry):
        cloned = op.clone()
        cloned.operation.replace_uses_of_with(operand, entry.arguments[0])
        func.ReturnOp([cloned.results[0]])

    backend_cfg_json = json.dumps(
        {
            "sparse_core_config": {
                "core_ids": core_ids,
                "core_id_mutability": core_id_mutability,
            }
        }
    )
    with ir.InsertionPoint(op), op.location:
      call = func.CallOp(helper, [operand])
      call.operation.attributes["mhlo.frontend_attributes"] = ir.DictAttr.get(
          {
              "_xla_compute_type": ir.StringAttr.get("sparseoffload"),
              "backend_config": ir.StringAttr.get(backend_cfg_json),
          }
      )
    result.replace_all_uses_with(call.results[0])
    op.erase()

  if stats["skipped_unparsed"] > 0:
    logger.warning(
        "[dual_sc_collectives] %d StableHLO collective op(s) could not be "
        "parsed and were left unpinned.",
        stats["skipped_unparsed"],
    )

  return stats


def rewrite_mlir_module(
    mlir_text: str,
    *,
    config: DualScPinConfig | "DualSparseCoreConfig | None" = None,
    donated_inputs: list[int] | tuple[int, ...] = (),
    remap_device_assignment: bool = True,
) -> tuple[str, dict[str, object], dict[str, int]]:
  """Runs donation, DA remap, and Dual-SC outlining in a single MLIR IR pass.

  Returns:
    ``(rewritten_mlir_text, da_info, pin_stats)``
  """
  ir, func, jm = _import_mlir()
  with jm.make_ir_context(), ir.Location.unknown():
    module = ir.Module.parse(mlir_text)
    if donated_inputs:
      _annotate_donated_inputs_ir(ir, func, module, donated_inputs)
    if remap_device_assignment:
      da_info = _infer_and_remap_device_assignment_ir(ir, module)
      if not da_info.get("verified", False):
        return mlir_text, da_info, {
            "sc0_ag": 0,
            "sc0_rs": 0,
            "sc1_ag": 0,
            "sc1_rs": 0,
            "sc_small_ep_rs": 0,
            "skipped_small_or_dtype": 0,
            "skipped_unmatched_group": 0,
            "skipped_unparsed": 0,
        }
    else:
      da_info = {"verified": True, "candidate": "skipped", "identity": True}

    stats = _rewrite_dual_sc_collectives_ir(ir, func, module, config=config)
    total_pinned = (
        stats["sc0_ag"]
        + stats["sc0_rs"]
        + stats["sc1_ag"]
        + stats["sc1_rs"]
        + stats["sc_small_ep_rs"]
    )
    if total_pinned == 0:
      return mlir_text, da_info, stats
    module.operation.verify()
    return (
        module.operation.get_asm(enable_debug_info=True, assume_verified=True),
        da_info,
        stats,
    )


# ---------------------------------------------------------------------------
# Standalone text wrappers (kept modular for unit tests and diagnostics)
# ---------------------------------------------------------------------------


def annotate_donated_inputs_in_mlir(
    mlir_text: str, donated_inputs: list[int] | tuple[int, ...]
) -> str:
  """Adds ``jax.buffer_donor = true`` to ``func.func @main`` args if needed."""
  if not donated_inputs:
    return mlir_text
  ir, func, jm = _import_mlir()
  with jm.make_ir_context(), ir.Location.unknown():
    module = ir.Module.parse(mlir_text)
    _annotate_donated_inputs_ir(ir, func, module, donated_inputs)
    module.operation.verify()
    return module.operation.get_asm(
        enable_debug_info=True, assume_verified=True
    )


def remap_mlir_partition_ids(
    mlir_text: str, p_to_q: list[int]
) -> tuple[str, dict[str, int]]:
  """Rewrites all ``replica_groups`` and ``source_target_pairs`` via ``p -> p_to_q[p]``."""
  if p_to_q == list(range(len(p_to_q))):
    return mlir_text, {"remapped_rg": 0, "remapped_stp": 0}
  ir, _func, jm = _import_mlir()
  with jm.make_ir_context(), ir.Location.unknown():
    module = ir.Module.parse(mlir_text)
    counts = _remap_partition_ids_ir(ir, module, p_to_q)
    module.operation.verify()
    return (
        module.operation.get_asm(enable_debug_info=True, assume_verified=True),
        counts,
    )


def resolve_and_remap_device_assignment(
    mlir_text: str,
    default_da: list[int],
    candidates: list[tuple[str, list[int]]],
    expected_subgroups_by_gs: dict[int, list[frozenset[tuple[int, ...]]]],
    my_pg_groups_by_gs: dict[int, set[tuple[int, ...]]],
) -> tuple[str, dict[str, object]]:
  """Verifies which ``resolved_da`` PyBuildMlir used and remaps to ``default_da``."""
  ir, _func, jm = _import_mlir()
  with jm.make_ir_context(), ir.Location.unknown():
    module = ir.Module.parse(mlir_text)
    da_info = _resolve_and_remap_device_assignment_ir(
        ir,
        module,
        default_da=default_da,
        candidates=candidates,
        expected_subgroups_by_gs=expected_subgroups_by_gs,
        my_pg_groups_by_gs=my_pg_groups_by_gs,
    )
    if not da_info.get("verified", False) or da_info.get("identity", False):
      return mlir_text, da_info
    module.operation.verify()
    return (
        module.operation.get_asm(enable_debug_info=True, assume_verified=True),
        da_info,
    )


def infer_and_remap_device_assignment_in_mlir(
    mlir_text: str,
) -> tuple[str, dict[str, object]]:
  """Runtime helper that queries ``torch_tpu`` / ``DeviceMesh`` and remaps MLIR."""
  ir, _func, jm = _import_mlir()
  with jm.make_ir_context(), ir.Location.unknown():
    module = ir.Module.parse(mlir_text)
    da_info = _infer_and_remap_device_assignment_ir(ir, module)
    if not da_info.get("verified", False) or da_info.get("identity", False):
      return mlir_text, da_info
    module.operation.verify()
    return (
        module.operation.get_asm(enable_debug_info=True, assume_verified=True),
        da_info,
    )


def rewrite_mlir_dual_sc_collectives(
    mlir_text: str,
    config: DualScPinConfig | "DualSparseCoreConfig | None" = None,
) -> tuple[str, dict[str, int]]:
  """Outlines EP (SC0) and FSDP (SC1) collectives into manual-offload calls."""
  ir, func, jm = _import_mlir()
  with jm.make_ir_context(), ir.Location.unknown():
    module = ir.Module.parse(mlir_text)
    stats = _rewrite_dual_sc_collectives_ir(ir, func, module, config=config)
    total_pinned = (
        stats["sc0_ag"]
        + stats["sc0_rs"]
        + stats["sc1_ag"]
        + stats["sc1_rs"]
        + stats["sc_small_ep_rs"]
    )
    if total_pinned == 0:
      return mlir_text, stats
    module.operation.verify()
    return (
        module.operation.get_asm(enable_debug_info=True, assume_verified=True),
        stats,
    )
