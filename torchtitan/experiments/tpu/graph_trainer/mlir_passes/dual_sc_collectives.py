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

   - Classifies it from ``replica_groups : tensor<GxSxi64>``: EP (``SC0``) if
     its groups are the ``ep``-axis groups of the registered ``sparse`` mesh,
     otherwise FSDP (``SC1``) if ``S`` is in ``fsdp_group_sizes``. Matching
     groups rather than sizes keeps EP and expert-FSDP collectives apart when
     both axes have the same size (e.g. 256 ranks = ``efsdp=16 x ep=16``). If
     no EP mesh is registered or the groups cannot be read, any ``S ==
     ep_group_size`` is EP. Subject to ``min_bytes``, ``only_bf16``, and
     ``pin_ops`` from ``DualSparseCoreConfig``.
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

Optional layout pinning (``layout_pin``): with ``"outer"``, the operand and
result of each qualifying ``func.call`` are wrapped in the caller with
row-major ``stablehlo.custom_call @LayoutConstraint`` ops (the form JAX's
``with_layout_constraint`` lowers to), so XLA layout assignment keeps the
default row-major layout across the manual-offload boundary instead of
inserting relayout copies around the call. ``"both"`` also pins the helper
argument and the collective result inside the callee. Only large ``bf16``
tensors of rank >= 3 with TPU-tile-aligned minor dims, whose dims before the
collective dim are all 1, are pinned; other collectives are outlined unpinned.
Reduce-scatters pinned by ``efsdp_rs`` or ``fsdp_rs`` are always wrapped
row-major at the call boundary (``"outer"``), whatever ``layout_pin`` says:
XLA computes some weight gradients column-major and would otherwise fuse the
relayout copy into the SparseCore program, which the SC compiler rejects.

Dense weight-gradient reduce-scatters (``fsdp_rs``): left to XLA, the FSDP
reduce-scatters over all ranks of sub-tile shards (e.g. 512 ranks: wq_a
``f32[12288,896] -> f32[24,896]``, the router ``f32[1835008] -> f32[3584]``)
are rewritten by XLA into all-reduce + slice and combined with the tiny norm
gradients into one tuple all-reduce. XLA keeps that tuple on the TensorCore,
synchronously (DeepSeek-V3 671B on 4x8x8: 57 x 9.4 ms per step). With
``fsdp_rs`` each such reduce-scatter of at least ``min_bytes`` stays a
reduce-scatter, outlined onto SC1 next to the other FSDP traffic; the tiny ones
stay with XLA, as do those whose shard rows are not a multiple of the 8-row
TPU tile (e.g. wkv_a ``f32[7168,576] -> f32[14,576]``): forced onto a
SparseCore, libtpu 0.0.55 aborts the compile on those (``Check failed:
collective_offload_config != std::nullopt``, ``cost_model.cc``).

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

from collections.abc import Iterator, Mapping, Sequence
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


_LAYOUT_PIN_MODES = ("off", "outer", "both")
_LAYOUT_SKIP_REASONS = (
    "layout_skip_dtype",
    "layout_skip_rank",
    "layout_skip_dynamic",
    "layout_skip_bytes",
    "layout_skip_tiling",
    "layout_skip_unparsed_dim",
    "layout_skip_leading_dims",
)


@dataclass(frozen=True)
class DualScPinConfig:
  """Resolved pinning options (see ``DualSparseCoreConfig`` for semantics)."""

  ep_group_size: int = 16
  fsdp_group_sizes: frozenset[int] = frozenset({8, 32, 64, 128})
  fsdp_group_sizes_auto: bool = False
  min_bytes: int = 262144
  only_bf16: bool = True
  pin_ag: bool = True
  pin_rs: bool = True
  pin_ep_rs: bool = False
  pin_efsdp_rs: bool = False
  pin_fsdp_rs: bool = False
  offload_small_ep_rs: bool = False
  group_small_ep_collectives: bool = False
  layout_pin: str = "off"
  layout_pin_min_bytes: int = 2 * 1024 * 1024

  def __post_init__(self):
    if self.layout_pin not in _LAYOUT_PIN_MODES:
      raise ValueError(
          f"layout_pin must be one of {_LAYOUT_PIN_MODES}, got "
          f"{self.layout_pin!r}"
      )

  @classmethod
  def from_config(cls, config: "DualSparseCoreConfig") -> DualScPinConfig:
    ops = {op.lower() for op in config.pin_ops}
    return cls(
        ep_group_size=config.ep_group_size,
        fsdp_group_sizes=frozenset(config.fsdp_group_sizes),
        fsdp_group_sizes_auto=config.fsdp_group_sizes_auto,
        min_bytes=config.min_bytes,
        only_bf16=config.only_bf16,
        pin_ag="ag" in ops,
        pin_rs="rs" in ops,
        pin_ep_rs="ep_rs" in ops,
        pin_efsdp_rs="efsdp_rs" in ops,
        pin_fsdp_rs="fsdp_rs" in ops,
        offload_small_ep_rs=config.offload_small_ep_rs,
        group_small_ep_collectives=getattr(
            config, "group_small_ep_collectives", False
        ),
        layout_pin=config.layout_pin,
        layout_pin_min_bytes=config.layout_pin_min_bytes,
    )


@dataclass(frozen=True)
class DualScMeshGroups:
  """Collective groups derived from the registered ``DeviceMesh``es.

  Attributes:
    ep_replica_groups: ``ep``-axis groups of the ``sparse`` mesh as sets of
      partition IDs in the module's (post-remap, default device assignment)
      coordinates, or ``None`` if there is no EP axis.
    fsdp_group_sizes: ``{edp_shard, dp_shard, world}`` sizes (each > 1), used when
      ``fsdp_group_sizes_auto`` is set.
    efsdp_group_size: size of the ``efsdp`` axis of the ``sparse`` mesh (the
      expert weight-gradient reduce-scatter's group), or ``None`` if there is
      no such axis or it has size 1. Used by the ``efsdp_rs`` pin.
  """

  ep_replica_groups: frozenset[frozenset[int]] | None = None
  fsdp_group_sizes: frozenset[int] = frozenset()
  efsdp_group_size: int | None = None


def _mesh_axis_groups(mesh, axis_name: str) -> list[list[int]] | None:
  """Returns the rank groups along ``axis_name`` of a ``DeviceMesh``-like."""
  names = tuple(getattr(mesh, "mesh_dim_names", None) or ())
  if axis_name not in names:
    return None
  ranks = np.asarray(mesh.mesh.tolist(), dtype=np.int64)
  ax = names.index(axis_name)
  gs = int(ranks.shape[ax])
  return np.moveaxis(ranks, ax, -1).reshape(-1, gs).tolist()


def _derive_mesh_groups(
    global_meshes: Mapping[str, object],
    rank_to_partition: Sequence[int],
) -> DualScMeshGroups:
  """Derives EP groups and automatic FSDP sizes from TorchTitan's meshes.

  Args:
    global_meshes: ``ParallelismContext._global_meshes`` (uses ``"sparse"`` with axes
      ``(..., "edp_shard", "ep")`` and ``"dense"`` with a ``"dp_shard"`` axis).
    rank_to_partition: maps each global rank to its partition ID in the
      coordinates of the module's ``replica_groups``.

  Returns:
    The derived ``DualScMeshGroups``; missing meshes/axes are skipped.
  """
  w = len(rank_to_partition)
  ep_groups = None
  efsdp_size = None
  fsdp_sizes = {w} if w > 1 else set()
  sparse_mesh = global_meshes.get("sparse")
  dense_mesh = global_meshes.get("dense")
  try:
    if sparse_mesh is not None:
      ep_rows = _mesh_axis_groups(sparse_mesh, "ep")
      if ep_rows and len(ep_rows[0]) > 1:
        ep_groups = frozenset(
            frozenset(int(rank_to_partition[r]) for r in row) for row in ep_rows
        )
      efsdp_rows = _mesh_axis_groups(sparse_mesh, "edp_shard")
      if efsdp_rows and len(efsdp_rows[0]) > 1:
        efsdp_size = len(efsdp_rows[0])
        fsdp_sizes.add(efsdp_size)
    if dense_mesh is not None:
      dp_rows = _mesh_axis_groups(dense_mesh, "dp_shard")
      if dp_rows and len(dp_rows[0]) > 1:
        fsdp_sizes.add(len(dp_rows[0]))
  except Exception:  # pylint: disable=broad-exception-caught
    logger.warning(
        "[dual_sc_collectives] Could not derive mesh groups; falling back to "
        "size-based EP/FSDP classification.",
        exc_info=True,
    )
    return DualScMeshGroups()
  return DualScMeshGroups(
      ep_replica_groups=ep_groups,
      fsdp_group_sizes=frozenset(fsdp_sizes),
      efsdp_group_size=efsdp_size,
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

  # After remapping, `replica_groups` hold indices into `default_da`, so express
  # the mesh-derived EP groups in the same coordinates.
  dev_to_default_q = {dev: q for q, dev in enumerate(default_da)}
  rank_to_q = [dev_to_default_q.get(d) for d in rank_to_dev]
  mesh_groups = (
      _derive_mesh_groups(global_meshes, rank_to_q)
      if None not in rank_to_q
      else DualScMeshGroups()
  )
  return (
      default_da,
      candidates,
      expected_subgroups_by_gs,
      my_pg_groups_by_gs,
      mesh_groups,
  )


def _infer_and_remap_device_assignment_ir(
    ir, module
) -> tuple[dict[str, object], DualScMeshGroups | None]:
  """Remaps ``module`` to the default DA; returns ``(da_info, mesh_groups)``."""
  runtime_inputs = _collect_runtime_da_inputs()
  if runtime_inputs is None:
    return {
        "verified": True,
        "candidate": "single_device",
        "identity": True,
    }, None
  (
      default_da,
      candidates,
      expected_subgroups_by_gs,
      my_pg_groups_by_gs,
      mesh_groups,
  ) = runtime_inputs
  da_info = _resolve_and_remap_device_assignment_ir(
      ir,
      module,
      default_da=default_da,
      candidates=candidates,
      expected_subgroups_by_gs=expected_subgroups_by_gs,
      my_pg_groups_by_gs=my_pg_groups_by_gs,
  )
  return da_info, mesh_groups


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


def _empty_stats(pin_config: DualScPinConfig) -> dict[str, int]:
  stats = {
      "sc0_ag": 0,
      "sc0_rs": 0,
      "sc1_ag": 0,
      "sc1_rs": 0,
      "sc_small_ep_rs": 0,
      "sc0_grouped_small_ep_ag": 0,
      "sc0_grouped_small_ep_rs": 0,
      "ep_sized_non_ep": 0,
      "skipped_small_or_dtype": 0,
      "skipped_unmatched_group": 0,
      "skipped_unparsed": 0,
  }
  if pin_config.layout_pin != "off":
    stats["layout_pinned"] = 0
    stats.update({reason: 0 for reason in _LAYOUT_SKIP_REASONS})
  if pin_config.pin_fsdp_rs:
    # Of ``sc1_rs``: the reduce-scatters pinned by ``fsdp_rs``.
    stats["fsdp_rs"] = 0
    # Left to XLA: shard rows not a multiple of 8 (see ``_rows_tile_aligned``).
    stats["fsdp_rs_skip_rows"] = 0
  return stats


def _rows_tile_aligned(ir, op) -> bool:
  """Whether operand and result rows (dim -2) are multiples of the 8-row tile.

  A rank-2+ reduce-scatter whose shard rows are not (wkv_a ``f32[7168,576] ->
  f32[14,576]`` over 512 ranks; also ``14x512``, ``14x640``) aborts the libtpu
  0.0.55 compile when forced onto a SparseCore (``Check failed:
  collective_offload_config != std::nullopt``, ``cost_model.cc:1054``) instead
  of falling back; ``16x576`` and ``112x576`` compile, so the minor dim is not
  the trigger. Rank-1 tensors have no rows (the router, ``f32[1835008] ->
  f32[3584]``, compiles).
  """
  for ty in (op.operands[0].type, op.results[0].type):
    dims = [int(d) for d in ir.RankedTensorType(ty).shape]
    if len(dims) >= 2 and (dims[-2] < 0 or dims[-2] % 8):
      return False
  return True


def _is_ep_collective(
    ir,
    op,
    group_size: int,
    pin_config: DualScPinConfig,
    ep_groups: frozenset[frozenset[int]] | None,
) -> bool:
  """Returns whether a collective belongs to the EP axis (``SC0``).

  With mesh-derived ``ep_groups``, a collective of size ``ep_group_size`` is EP
  only if every row of its ``replica_groups`` is an EP-axis group, which
  separates EP from expert-FSDP collectives of equal group size. Without
  ``ep_groups``, or if ``replica_groups`` cannot be read, any collective of
  size ``ep_group_size`` is EP.
  """
  if group_size != pin_config.ep_group_size:
    return False
  if ep_groups is None:
    return True
  rows = _read_dense_int_matrix(ir, op.attributes["replica_groups"])
  if rows is None or rows.size == 0:
    return True
  return all(frozenset(row) in ep_groups for row in rows.tolist())


def _layout_pin_skip_reason(
    ir, op, max_bytes: int, pin_config: DualScPinConfig
) -> str | None:
  """Returns ``None`` if ``op`` qualifies for layout pinning, else why not."""
  dims_list = []
  for ty in (op.operands[0].type, op.results[0].type):
    rt = ir.RankedTensorType(ty)
    if str(rt.element_type) != "bf16":
      return "layout_skip_dtype"
    dims_list.append([int(d) for d in rt.shape])
  in_dims, out_dims = dims_list
  rank = len(in_dims)
  if rank < 3 or len(out_dims) != rank:
    return "layout_skip_rank"
  dyn_size = ir.ShapedType.get_dynamic_size()
  if any(d == dyn_size or d < 0 for d in in_dims + out_dims):
    return "layout_skip_dynamic"
  if max_bytes < pin_config.layout_pin_min_bytes:
    return "layout_skip_bytes"
  # Minor dims must be multiples of the (8, 128) TPU tile.
  if any(dims[-1] % 128 or dims[-2] % 8 for dims in (in_dims, out_dims)):
    return "layout_skip_tiling"
  dim_attr = (
      "all_gather_dim"
      if op.name == "stablehlo.all_gather"
      else "scatter_dimension"
  )
  try:
    coll_dim = ir.IntegerAttr(op.attributes[dim_attr]).value
  except (KeyError, TypeError, ValueError):
    return "layout_skip_unparsed_dim"
  if not 0 <= coll_dim < rank:
    return "layout_skip_unparsed_dim"
  # Row-major then keeps each shard a contiguous slab of the full tensor.
  if any(d != 1 for dims in (in_dims, out_dims) for d in dims[:coll_dim]):
    return "layout_skip_leading_dims"
  return None


def _layout_constraint(ir, value):
  """Wraps ``value`` in a row-major ``stablehlo.custom_call @LayoutConstraint``.

  Emits the same op as JAX's ``with_layout_constraint(x,
  Layout(major_to_minor=range(rank)))``: ``result_layouts`` is minor-to-major
  ``[r-1, ..., 0]`` (row-major) and ``operand_layouts`` is ``[0, ..., r-1]``.
  Must be called under an ``ir.InsertionPoint`` and ``ir.Location``.
  """
  rank = len(ir.RankedTensorType(value.type).shape)

  def _layout(dims) -> object:
    return ir.DenseIntElementsAttr.get(
        np.asarray(list(dims), dtype=np.int64), type=ir.IndexType.get()
    )

  op = ir.Operation.create(
      "stablehlo.custom_call",
      results=[value.type],
      operands=[value],
      attributes={
          "call_target_name": ir.StringAttr.get("LayoutConstraint"),
          "backend_config": ir.StringAttr.get(""),
          "operand_layouts": ir.ArrayAttr.get([_layout(range(rank))]),
          "result_layouts": ir.ArrayAttr.get(
              [_layout(range(rank - 1, -1, -1))]
          ),
      },
  )
  return op.results[0]


def _block_ancestor(op, parent):
  """``op`` or its ancestor whose parent operation is ``parent``, else None."""
  cur = op
  while cur is not None:
    cur_parent = cur.parent
    if cur_parent is not None and cur_parent == parent:
      return cur
    cur = cur_parent
  return None


_GROUP_SMALL_MAX_BYTES = 16 * 1024 * 1024


def _group_small_ep_collectives_ir(
    ir,
    func,
    module,
    targets,
    pin_config: DualScPinConfig,
    ep_groups,
    stats: dict[str, int],
    fn_counter: int,
) -> tuple[list, int]:
  """Puts small EP collectives in the SparseCore call of a large EP one.

  MaxText's Lineage DeepSeek-V3 router issues several collectives in one
  SparseCore program (e.g. the router-score gradients with the combine-backward
  reduce-scatter of the tokens, and the routing ids/scores with the token
  all-gather) instead of separate offloads. Here each large ``bf16`` EP
  all-gather / reduce-scatter (at least ``min_bytes``) takes the small EP
  collectives of the same kind in the same block that sit between it and the
  neighbouring large ones: routing arrays that are not ``bf16`` (``f32``
  scores, ``i32`` ids) or under ``min_bytes``, up to 16 MiB. The group is
  outlined into one helper called on ``SC0`` at the last member's position.
  A member joins only if none of its results' users (nor the large one's) sit
  before that position, so no member depends on another.

  Returns the ops left for the per-op loop and the updated name counter.
  """

  def info(op):
    if len(op.operands) != 1 or len(op.results) != 1:
      return None
    group_size = _replica_group_size(ir, op)
    if group_size is None:
      return None
    i = _tensor_type_nbytes(ir, op.operands[0].type)
    o = _tensor_type_nbytes(ir, op.results[0].type)
    if i is None or o is None:
      return None
    if not _is_ep_collective(ir, op, group_size, pin_config, ep_groups):
      return None
    kind = "ag" if op.name == "stablehlo.all_gather" else "rs"
    nbytes = max(i[0], o[0])
    dtype = i[1]
    if dtype == "bf16" and nbytes >= pin_config.min_bytes:
      return kind, "large"
    if nbytes <= _GROUP_SMALL_MAX_BYTES and (
        dtype != "bf16" or nbytes < pin_config.min_bytes
    ):
      return kind, "small"
    return None

  infos = [info(op) for op in targets]
  # [parent op, kind, member indices]; ops are compared, not hashed.
  buckets = []
  for k, x in enumerate(infos):
    if x is None:
      continue
    parent = targets[k].parent
    for bucket in buckets:
      if bucket[0] == parent and bucket[1] == x[0]:
        bucket[2].append(k)
        break
    else:
      buckets.append([parent, x[0], [k]])

  removed = set()
  for parent, kind, members in buckets:
    block_ops = list(targets[members[0]].block.operations)

    def index(o):
      for idx, b in enumerate(block_ops):
        if b.operation == o:
          return idx
      return None

    def first_use(op):
      best = None
      for result in op.results:
        for use in result.uses:
          anc = _block_ancestor(use.owner, parent)
          ai = index(anc) if anc is not None else None
          if ai is None:
            return -1
          best = ai if best is None else min(best, ai)
      return best if best is not None else len(block_ops)

    pos = {k: index(targets[k]) for k in members}
    if any(v is None for v in pos.values()):
      continue
    members.sort(key=pos.__getitem__)
    larges = [k for k in members if infos[k][1] == "large"]
    used = set()
    for li, l in enumerate(larges):
      lo = pos[larges[li - 1]] if li else -1
      hi = pos[larges[li + 1]] if li + 1 < len(larges) else len(block_ops)
      cands = [
          k for k in members
          if infos[k][1] == "small" and k not in used and lo < pos[k] < hi
      ]
      l_first = first_use(targets[l])
      chosen = [k for k in cands if pos[k] < l_first]
      while True:
        p_last = max([pos[l]] + [pos[k] for k in chosen])
        keep = [k for k in chosen if first_use(targets[k]) > p_last]
        if l_first <= p_last:
          # The large op is read before the last member: keep only members
          # before that read.
          keep = [k for k in keep if pos[k] < l_first]
        if keep == chosen:
          break
        chosen = keep
      if not chosen:
        continue
      group = sorted([l] + chosen, key=pos.__getitem__)
      ops = [targets[k] for k in group]
      last = ops[-1]
      ins = [op.operands[0] for op in ops]
      outs = [op.results[0] for op in ops]
      fn_name = f"tt_sc0_{kind}_grp_{fn_counter}"
      fn_counter += 1
      fn_type = ir.FunctionType.get(
          [v.type for v in ins], [v.type for v in outs]
      )
      with ir.InsertionPoint(module.body), last.location:
        helper = func.FuncOp(fn_name, fn_type, visibility="private")
        entry = helper.add_entry_block(arg_locs=[op.location for op in ops])
        with ir.InsertionPoint(entry):
          cloned = []
          for op, v, arg in zip(ops, ins, entry.arguments):
            c = op.clone()
            c.operation.replace_uses_of_with(v, arg)
            cloned.append(c.results[0])
          func.ReturnOp(cloned)
      large = targets[l]
      l_slot = group.index(l)
      # Keep the large op's row-major layout pins, as the per-op path does:
      # without them XLA inserts relayout copies at the SparseCore call.
      pin_outer = False
      if pin_config.layout_pin != "off":
        l_bytes = max(
            _tensor_type_nbytes(ir, large.operands[0].type)[0],
            _tensor_type_nbytes(ir, large.results[0].type)[0],
        )
        skip_reason = _layout_pin_skip_reason(ir, large, l_bytes, pin_config)
        if skip_reason is None:
          pin_outer = True
          stats["layout_pinned"] += 1
        else:
          stats[skip_reason] += 1
      backend_cfg_json = json.dumps(
          {"sparse_core_config": {"core_ids": [0], "core_id_mutability": False}}
      )
      with ir.InsertionPoint(last), last.location:
        call_ins = list(ins)
        if pin_outer:
          call_ins[l_slot] = _layout_constraint(ir, call_ins[l_slot])
        call = func.CallOp(helper, call_ins)
        call.operation.attributes["mhlo.frontend_attributes"] = ir.DictAttr.get(
            {
                "_xla_compute_type": ir.StringAttr.get("sparseoffload"),
                "backend_config": ir.StringAttr.get(backend_cfg_json),
            }
        )
        call_outs = list(call.results)
        if pin_outer:
          call_outs[l_slot] = _layout_constraint(ir, call_outs[l_slot])
      for v, new_v in zip(outs, call_outs):
        v.replace_all_uses_with(new_v)
      for op in reversed(ops):
        op.erase()
      used.update(chosen)
      removed.update(group)
      stats[f"sc0_{kind}"] += 1
      stats[f"sc0_grouped_small_ep_{kind}"] += len(chosen)
  remaining = [op for k, op in enumerate(targets) if k not in removed]
  return remaining, fn_counter


def _rewrite_dual_sc_collectives_ir(
    ir,
    func,
    module,
    config: DualScPinConfig | "DualSparseCoreConfig | None" = None,
    mesh_groups: DualScMeshGroups | None = None,
) -> dict[str, int]:
  """Outlines qualifying EP (SC0) and FSDP (SC1) collectives in ``module``.

  Args:
    ir: ``jaxlib.mlir.ir`` module.
    func: ``jaxlib.mlir.dialects.func`` module.
    module: parsed ``ir.Module`` rewritten in-place.
    config: pinning options.
    mesh_groups: mesh-derived EP groups (in ``module``'s partition coordinates)
      and automatic FSDP sizes; ``None`` uses the size-based rules only.

  Returns:
    Per-category counts of outlined and skipped collectives.
  """
  pin_config = _resolve_pin_config(config)
  stats = _empty_stats(pin_config)
  ep_groups = mesh_groups.ep_replica_groups if mesh_groups else None
  fsdp_sizes = pin_config.fsdp_group_sizes
  if (
      pin_config.fsdp_group_sizes_auto
      and mesh_groups is not None
      and mesh_groups.fsdp_group_sizes
  ):
    fsdp_sizes = mesh_groups.fsdp_group_sizes

  # Snapshot candidate collectives before appending helper functions to
  # `module.body`, so cloned ops inside helpers are never revisited.
  targets = [
      op
      for op in _walk_ops(module.operation)
      if op.name in ("stablehlo.all_gather", "stablehlo.reduce_scatter")
  ]

  efsdp_size = mesh_groups.efsdp_group_size if mesh_groups else None
  if pin_config.pin_efsdp_rs and efsdp_size is None:
    logger.warning(
        "[dual_sc_collectives] pin_ops has 'efsdp_rs' but no efsdp group size "
        "is known (no efsdp mesh axis, or no mesh groups): no reduce-scatter "
        "is pinned by it."
    )
  fn_counter = 0
  if pin_config.group_small_ep_collectives:
    targets, fn_counter = _group_small_ep_collectives_ir(
        ir, func, module, targets, pin_config, ep_groups, stats, fn_counter
    )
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
        and not pin_config.pin_efsdp_rs
        and not pin_config.pin_fsdp_rs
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
    is_ep = _is_ep_collective(ir, op, group_size, pin_config, ep_groups)

    # Small EP f32 router-score reduce-scatter (e.g. f32[65536,10] -> f32[4096,10])
    # otherwise falls back to a synchronous TensorCore barrier. Outlining with
    # sparseoffload bypasses XLA's size check so it runs asynchronously on SC.
    is_small_ep_rs = (
        can_small_ep_rs
        and is_ep
        and dtype == "f32"
        and max_bytes < pin_config.min_bytes
    )

    row_major_rs = False
    if is_small_ep_rs:
      core_ids = [0, 1]
      core_id_mutability = True
      fn_name = f"tt_sc_sm_ep_rs_{fn_counter}"
      fn_counter += 1
      stats["sc_small_ep_rs"] += 1
    else:
      # Matched by group size, as the FSDP pins are: a dense weight-gradient
      # reduce-scatter whose group is as wide as efsdp matches too.
      is_efsdp_rs = (
          pin_config.pin_efsdp_rs
          and op_kind == "reduce_scatter"
          and not is_ep
          and efsdp_size is not None
          and group_size == efsdp_size
      )
      # Any non-EP reduce-scatter over an FSDP group size (e.g. the dense
      # weight gradients over all ranks), so XLA cannot turn it into an
      # all-reduce + slice and fold it into a synchronous TensorCore tuple.
      is_fsdp_rs = (
          pin_config.pin_fsdp_rs
          and op_kind == "reduce_scatter"
          and not is_ep
          and group_size in fsdp_sizes
      )
      if op_kind == "reduce_scatter" and not (
          pin_config.pin_rs
          or (pin_config.pin_ep_rs and is_ep)
          or is_efsdp_rs
          or is_fsdp_rs
      ):
        continue
      if max_bytes < pin_config.min_bytes or (
          pin_config.only_bf16 and dtype != "bf16"
      ):
        stats["skipped_small_or_dtype"] += 1
        continue
      # Pinned only by fsdp_rs, with sub-tile shard rows: left to XLA (libtpu
      # aborts the compile on those; see ``_rows_tile_aligned``).
      if (
          is_fsdp_rs
          and not (pin_config.pin_rs or is_efsdp_rs)
          and not _rows_tile_aligned(ir, op)
      ):
        stats["fsdp_rs_skip_rows"] += 1
        continue

      if not is_ep and group_size == pin_config.ep_group_size:
        stats["ep_sized_non_ep"] += 1
      if is_ep:
        core_id = 0
      elif is_efsdp_rs or group_size in fsdp_sizes:
        core_id = 1
      else:
        stats["skipped_unmatched_group"] += 1
        continue

      row_major_rs = is_efsdp_rs or is_fsdp_rs
      core_ids = [core_id]
      core_id_mutability = False
      tag = "ag" if op_kind == "all_gather" else "rs"
      fn_name = f"tt_sc{core_id}_{tag}_{fn_counter}"
      fn_counter += 1
      stats[f"sc{core_id}_{tag}"] += 1
      if is_fsdp_rs:
        stats["fsdp_rs"] += 1

    pin_outer = False
    if pin_config.layout_pin != "off":
      skip_reason = _layout_pin_skip_reason(ir, op, max_bytes, pin_config)
      if skip_reason is None:
        pin_outer = True
        stats["layout_pinned"] += 1
      else:
        stats[skip_reason] += 1
    pin_inner = pin_outer and pin_config.layout_pin == "both"
    # efsdp_rs and fsdp_rs pin dense weight-gradient reduce-scatters (efsdp_rs
    # those whose group is as wide as efsdp; see ``is_efsdp_rs``). XLA
    # computes some of those column-major (e.g. f32[7168,576]{0,1}, wkv_a) and
    # then fuses the relayout copy into the SparseCore program, which the SC
    # compiler rejects ("window being smaller than the corresponding tile
    # dimension"). Row-major at the call boundary keeps that copy on the
    # TensorCore, as XLA's own SC offload does; row-major operands (the expert
    # gradients) are unchanged.
    pin_outer = pin_outer or row_major_rs

    fn_type = ir.FunctionType.get([operand.type], [result.type])
    with ir.InsertionPoint(module.body), op.location:
      helper = func.FuncOp(fn_name, fn_type, visibility="private")
      entry = helper.add_entry_block(arg_locs=[op.location])
      with ir.InsertionPoint(entry):
        coll_in = entry.arguments[0]
        if pin_inner:
          coll_in = _layout_constraint(ir, coll_in)
        cloned = op.clone()
        cloned.operation.replace_uses_of_with(operand, coll_in)
        helper_out = cloned.results[0]
        if pin_inner:
          helper_out = _layout_constraint(ir, helper_out)
        func.ReturnOp([helper_out])

    backend_cfg_json = json.dumps(
        {
            "sparse_core_config": {
                "core_ids": core_ids,
                "core_id_mutability": core_id_mutability,
            }
        }
    )
    with ir.InsertionPoint(op), op.location:
      call_in = _layout_constraint(ir, operand) if pin_outer else operand
      call = func.CallOp(helper, [call_in])
      call.operation.attributes["mhlo.frontend_attributes"] = ir.DictAttr.get(
          {
              "_xla_compute_type": ir.StringAttr.get("sparseoffload"),
              "backend_config": ir.StringAttr.get(backend_cfg_json),
          }
      )
      call_out = call.results[0]
      if pin_outer:
        call_out = _layout_constraint(ir, call_out)
    result.replace_all_uses_with(call_out)
    op.erase()

  if stats["skipped_unparsed"] > 0:
    logger.warning(
        "[dual_sc_collectives] %d StableHLO collective op(s) could not be "
        "parsed and were left unpinned.",
        stats["skipped_unparsed"],
    )

  return stats


def _total_pinned(stats: dict[str, int]) -> int:
  return (
      stats["sc0_ag"]
      + stats["sc0_rs"]
      + stats["sc1_ag"]
      + stats["sc1_rs"]
      + stats["sc_small_ep_rs"]
  )


def rewrite_mlir_module(
    mlir_text: str,
    *,
    config: DualScPinConfig | "DualSparseCoreConfig | None" = None,
    donated_inputs: list[int] | tuple[int, ...] = (),
    remap_device_assignment: bool = True,
) -> tuple[str, dict[str, object], dict[str, int]]:
  """Runs donation, DA remap, and Dual-SC outlining in a single MLIR IR pass.

  With ``remap_device_assignment``, EP groups and automatic FSDP sizes are
  derived from the registered meshes; otherwise only size-based rules apply.

  Returns:
    ``(rewritten_mlir_text, da_info, pin_stats)``
  """
  pin_config = _resolve_pin_config(config)
  ir, func, jm = _import_mlir()
  with jm.make_ir_context(), ir.Location.unknown():
    module = ir.Module.parse(mlir_text)
    if donated_inputs:
      _annotate_donated_inputs_ir(ir, func, module, donated_inputs)
    mesh_groups = None
    if remap_device_assignment:
      da_info, mesh_groups = _infer_and_remap_device_assignment_ir(ir, module)
      if not da_info.get("verified", False):
        return mlir_text, da_info, _empty_stats(pin_config)
    else:
      da_info = {"verified": True, "candidate": "skipped", "identity": True}

    stats = _rewrite_dual_sc_collectives_ir(
        ir, func, module, config=pin_config, mesh_groups=mesh_groups
    )
    if _total_pinned(stats) == 0:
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
    da_info, _ = _infer_and_remap_device_assignment_ir(ir, module)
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
    mesh_groups: DualScMeshGroups | None = None,
) -> tuple[str, dict[str, int]]:
  """Outlines EP (SC0) and FSDP (SC1) collectives into manual-offload calls.

  ``mesh_groups`` must be in ``mlir_text``'s ``replica_groups`` coordinates.
  """
  ir, func, jm = _import_mlir()
  with jm.make_ir_context(), ir.Location.unknown():
    module = ir.Module.parse(mlir_text)
    stats = _rewrite_dual_sc_collectives_ir(
        ir, func, module, config=config, mesh_groups=mesh_groups
    )
    if _total_pinned(stats) == 0:
      return mlir_text, stats
    module.operation.verify()
    return (
        module.operation.get_asm(enable_debug_info=True, assume_verified=True),
        stats,
    )
