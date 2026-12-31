# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for dual_sc_collectives jaxlib.mlir IR pass."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np


def _load_dual_sc_module():
  try:
    from torchtitan.experiments.tpu.graph_trainer.mlir_passes import (  # pylint: disable=g-import-not-at-top
        dual_sc_collectives,
    )
    return dual_sc_collectives
  except ImportError:
    mod_path = (
        Path(__file__).resolve().parents[1]
        / "mlir_passes"
        / "dual_sc_collectives.py"
    )
    spec = importlib.util.spec_from_file_location("dual_sc_collectives", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_MOD = _load_dual_sc_module()


def _parse_and_verify(mlir_text: str):
  """Parses ``mlir_text`` via ``jaxlib.mlir`` and verifies the IR."""
  ir, func, jm = _MOD._import_mlir()
  ctx = jm.make_ir_context()
  with ctx, ir.Location.unknown():
    module = ir.Module.parse(mlir_text)
    module.operation.verify()
    return ir, func, ctx, module


def _funcs_by_name(ir, func, module) -> dict[str, object]:
  funcs = {}
  for op in module.body.operations:
    view = op.opview if isinstance(op, ir.Operation) else op
    if isinstance(view, func.FuncOp):
      funcs[view.name.value] = view
  return funcs


class DualScMlirPassTest(unittest.TestCase):

  def test_annotate_donated_inputs_preserves_arg_attrs_and_locs(self):
    mlir = (
        "module @test {\n"
        "  func.func public @main("
        "%arg0: tensor<8xbf16> loc(#loc1), "
        '%arg1: tensor<8xbf16> {mhlo.sharding = "{replicated}"} loc(#loc2), '
        '%arg2: tensor<8xbf16> loc(callsite("a"("f.py":1:2) at "b"("g.py":3:4))), '
        '%arg3: tensor<8xbf16> {mhlo.layout_mode = "default"} loc(callsite("x" at "y"))'
        ") -> tensor<8xbf16> {\n"
        "    return %arg0 : tensor<8xbf16>\n"
        "  } loc(#loc0)\n"
        "} loc(#loc)\n"
        "#loc = loc(unknown)\n"
        '#loc0 = loc("main")\n'
        '#loc1 = loc("arg0")\n'
        '#loc2 = loc("arg1")\n'
    )
    out = _MOD.annotate_donated_inputs_in_mlir(mlir, [0, 1, 2, 3])
    ir, func, ctx, module = _parse_and_verify(out)
    with ctx:
      main = _funcs_by_name(ir, func, module)["main"]
      arg_attrs = [ir.DictAttr(a) for a in main.arg_attrs]
      for idx in range(4):
        self.assertIn("jax.buffer_donor", arg_attrs[idx])
        self.assertTrue(ir.BoolAttr(arg_attrs[idx]["jax.buffer_donor"]).value)
      self.assertEqual(
          ir.StringAttr(arg_attrs[1]["mhlo.sharding"]).value,
          "{replicated}",
      )
      self.assertEqual(
          ir.StringAttr(arg_attrs[3]["mhlo.layout_mode"]).value,
          "default",
      )
      arg_locs = [str(arg.location) for arg in main.entry_block.arguments]
      self.assertIn("arg0", arg_locs[0])
      self.assertIn("arg1", arg_locs[1])
      self.assertIn("f.py", arg_locs[2])
      self.assertIn("g.py", arg_locs[2])
      self.assertIn('"x"', arg_locs[3])
      self.assertIn('"y"', arg_locs[3])

  def test_rewrite_dual_sc_with_debug_info_locs_aliases_and_resources(self):
    ep_rg = ", ".join(str(i) for i in range(16))
    fsdp_rg = ", ".join(str(i) for i in range(8))
    mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<64x1024xbf16> loc(#loc1), "
        "%arg1: tensor<128x1024xbf16> loc(#loc2)) -> "
        "(tensor<1024x1024xbf16>, tensor<1024x1024xbf16>) {\n"
        '    %0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        f"replica_groups = dense<[[{ep_rg}]]> : tensor<1x16xi64>, "
        "use_global_device_ids}> : (tensor<64x1024xbf16>) -> tensor<1024x1024xbf16> loc(#loc3)\n"
        '    %1 = "stablehlo.all_gather"(%arg1) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, "
        f"replica_groups = dense<[[{fsdp_rg}]]> : tensor<1x8xi64>, "
        "use_global_device_ids}> : (tensor<128x1024xbf16>) -> tensor<1024x1024xbf16> "
        'loc(callsite("ag" at "layer"))\n'
        "    return %0, %1 : tensor<1024x1024xbf16>, tensor<1024x1024xbf16> loc(#loc4)\n"
        "  } loc(#loc0)\n"
        "} loc(#loc)\n"
        "#loc = loc(unknown)\n"
        '#loc0 = loc("main")\n'
        '#loc1 = loc("arg0")\n'
        '#loc2 = loc("arg1")\n'
        '#loc3 = loc("ep_ag")\n'
        '#loc4 = loc("ret")\n'
        "{-#\n"
        "  dialect_resources: {\n"
        "    builtin: {}\n"
        "  }\n"
        "#-}\n"
    )
    cfg = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({8}),
        min_bytes=1024,
        pin_ag=True,
        pin_rs=False,
    )
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(mlir, config=cfg)
    self.assertEqual(stats["sc0_ag"], 1)
    self.assertEqual(stats["sc1_ag"], 1)
    self.assertEqual(stats["skipped_unparsed"], 0)

    ir, func, ctx, module = _parse_and_verify(rewritten)
    with ctx:
      funcs = _funcs_by_name(ir, func, module)
      self.assertIn("tt_sc0_ag_0", funcs)
      self.assertIn("tt_sc1_ag_1", funcs)
      self.assertEqual(ir.StringAttr(funcs["tt_sc0_ag_0"].visibility).value, "private")
      self.assertEqual(ir.StringAttr(funcs["tt_sc1_ag_1"].visibility).value, "private")

      main_ops = [op.operation for op in funcs["main"].entry_block.operations]
      calls = [op for op in main_ops if op.name == "func.call"]
      self.assertEqual(len(calls), 2)

      call_by_callee = {
          ir.FlatSymbolRefAttr(c.attributes["callee"]).value: c for c in calls
      }
      sc0_call = call_by_callee["tt_sc0_ag_0"]
      sc1_call = call_by_callee["tt_sc1_ag_1"]
      self.assertIn("ep_ag", str(sc0_call.location))
      self.assertIn('"ag"', str(sc1_call.location))
      self.assertIn('"layer"', str(sc1_call.location))

      for call_op, expected_core in ((sc0_call, [0]), (sc1_call, [1])):
        fe = ir.DictAttr(call_op.attributes["mhlo.frontend_attributes"])
        self.assertEqual(
            ir.StringAttr(fe["_xla_compute_type"]).value, "sparseoffload"
        )
        bcfg = json.loads(ir.StringAttr(fe["backend_config"]).value)
        self.assertEqual(
            bcfg,
            {
                "sparse_core_config": {
                    "core_ids": expected_core,
                    "core_id_mutability": False,
                }
            },
        )

  def test_pin_ep_rs_pins_only_ep_reduce_scatter(self):
    ep_rg = ", ".join(str(i) for i in range(16))
    fsdp_rg = ", ".join(str(i) for i in range(8))
    mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<1024x1024xbf16>, "
        "%arg1: tensor<1024x1024xbf16>) -> "
        "(tensor<64x1024xbf16>, tensor<128x1024xbf16>) {\n"
        '    %0 = "stablehlo.reduce_scatter"(%arg0) <{'
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        f"replica_groups = dense<[[{ep_rg}]]> : tensor<1x16xi64>, "
        "scatter_dimension = 0 : i64, use_global_device_ids}> ({\n"
        "    ^bb0(%a: tensor<bf16>, %b: tensor<bf16>):\n"
        "      %c = stablehlo.add %a, %b : tensor<bf16>\n"
        "      stablehlo.return %c : tensor<bf16>\n"
        "    }) : (tensor<1024x1024xbf16>) -> tensor<64x1024xbf16>\n"
        '    %1 = "stablehlo.reduce_scatter"(%arg1) <{'
        "channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, "
        f"replica_groups = dense<[[{fsdp_rg}]]> : tensor<1x8xi64>, "
        "scatter_dimension = 0 : i64, use_global_device_ids}> ({\n"
        "    ^bb0(%a: tensor<bf16>, %b: tensor<bf16>):\n"
        "      %c = stablehlo.add %a, %b : tensor<bf16>\n"
        "      stablehlo.return %c : tensor<bf16>\n"
        "    }) : (tensor<1024x1024xbf16>) -> tensor<128x1024xbf16>\n"
        "    return %0, %1 : tensor<64x1024xbf16>, tensor<128x1024xbf16>\n"
        "  }\n"
        "}\n"
    )
    cfg = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({8}),
        min_bytes=1024,
        pin_ag=True,
        pin_rs=False,
        pin_ep_rs=True,
    )
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(mlir, config=cfg)
    self.assertEqual(stats["sc0_rs"], 1)
    self.assertEqual(stats["sc1_rs"], 0)

    ir, func, ctx, module = _parse_and_verify(rewritten)
    with ctx:
      funcs = _funcs_by_name(ir, func, module)
      self.assertIn("tt_sc0_rs_0", funcs)
      self.assertFalse(any(name.startswith("tt_sc1_rs") for name in funcs))

      # Helper body preserves the cloned reduce_scatter and its reduction region.
      helper_ops = [
          op.operation for op in funcs["tt_sc0_rs_0"].entry_block.operations
      ]
      rs_ops = [op for op in helper_ops if op.name == "stablehlo.reduce_scatter"]
      self.assertEqual(len(rs_ops), 1)
      self.assertEqual(len(rs_ops[0].regions), 1)

      # FSDP reduce_scatter stays inline in @main.
      main_ops = [op.operation for op in funcs["main"].entry_block.operations]
      inline_rs = [op for op in main_ops if op.name == "stablehlo.reduce_scatter"]
      self.assertEqual(len(inline_rs), 1)

  def test_rewrite_bounded_stablehlo_shapes(self):
    ep_rg = ", ".join(str(i) for i in range(16))
    mlir = (
        "module @test {\n"
        "  func.func public @main("
        "%arg0: tensor<?x1024xbf16, #stablehlo.bounds<64, ?>>"
        ") -> tensor<?x1024xbf16, #stablehlo.bounds<1024, ?>> {\n"
        '    %0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        f"replica_groups = dense<[[{ep_rg}]]> : tensor<1x16xi64>, "
        "use_global_device_ids}> : "
        "(tensor<?x1024xbf16, #stablehlo.bounds<64, ?>>) -> "
        "tensor<?x1024xbf16, #stablehlo.bounds<1024, ?>> loc(#loc1)\n"
        "    return %0 : tensor<?x1024xbf16, #stablehlo.bounds<1024, ?>>\n"
        "  }\n"
        "}\n"
        '#loc1 = loc("bounded_ag")\n'
    )
    cfg = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({8}),
        min_bytes=1024,
        pin_ag=True,
        pin_rs=False,
    )
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(mlir, config=cfg)
    self.assertEqual(stats["sc0_ag"], 1)
    self.assertEqual(stats["skipped_unparsed"], 0)

    ir, func, ctx, module = _parse_and_verify(rewritten)
    with ctx:
      funcs = _funcs_by_name(ir, func, module)
      helper = funcs["tt_sc0_ag_0"]
      self.assertEqual(
          str(helper.type.inputs[0]),
          "tensor<?x1024xbf16, #stablehlo.bounds<64, ?>>",
      )
      self.assertEqual(
          str(helper.type.results[0]),
          "tensor<?x1024xbf16, #stablehlo.bounds<1024, ?>>",
      )
      calls = [
          op.operation
          for op in funcs["main"].entry_block.operations
          if op.operation.name == "func.call"
      ]
      self.assertEqual(len(calls), 1)
      self.assertIn("bounded_ag", str(calls[0].location))

  def test_warns_when_collective_is_unparsed(self):
    ep_rg = ", ".join(str(i) for i in range(16))
    # Variadic multi-operand stablehlo.all_gather is valid StableHLO IR, but
    # only single-operand collectives are outlined; it must warn and stay unpinned.
    mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<64x1024xbf16>, "
        "%arg1: tensor<64x1024xbf16>) -> "
        "(tensor<1024x1024xbf16>, tensor<1024x1024xbf16>) {\n"
        '    %0:2 = "stablehlo.all_gather"(%arg0, %arg1) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        f"replica_groups = dense<[[{ep_rg}]]> : tensor<1x16xi64>, "
        "use_global_device_ids}> : "
        "(tensor<64x1024xbf16>, tensor<64x1024xbf16>) -> "
        "(tensor<1024x1024xbf16>, tensor<1024x1024xbf16>)\n"
        "    return %0#0, %0#1 : tensor<1024x1024xbf16>, tensor<1024x1024xbf16>\n"
        "  }\n"
        "}\n"
    )
    cfg = _MOD.DualScPinConfig(ep_group_size=16, min_bytes=1024)
    with self.assertLogs(_MOD.logger, level="WARNING") as cm:
      rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(mlir, config=cfg)
    self.assertEqual(stats["skipped_unparsed"], 1)
    self.assertEqual(rewritten, mlir)
    self.assertTrue(any("could not be parsed" in msg for msg in cm.output))

  def test_remap_partition_ids_and_resolve_device_assignment(self):
    mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<64x128xbf16>) -> tensor<128x128xbf16> {\n"
        '    %0 = "stablehlo.collective_permute"(%arg0) <{'
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        "source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 0]]> : tensor<4x2xi64>"
        "}> : (tensor<64x128xbf16>) -> tensor<64x128xbf16>\n"
        '    %1 = "stablehlo.all_gather"(%0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, "
        "replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>, "
        "use_global_device_ids}> : (tensor<64x128xbf16>) -> tensor<128x128xbf16>\n"
        "    return %1 : tensor<128x128xbf16>\n"
        "  }\n"
        "}\n"
    )
    # Swap halves: partition [0, 1, 2, 3] -> default [2, 3, 0, 1].
    remapped, counts = _MOD.remap_mlir_partition_ids(mlir, [2, 3, 0, 1])
    self.assertEqual(counts, {"remapped_rg": 1, "remapped_stp": 1})

    ir, _func, ctx, module = _parse_and_verify(remapped)
    with ctx:
      ops = list(_MOD._walk_ops(module.operation))
      cp_op = next(op for op in ops if op.name == "stablehlo.collective_permute")
      ag_op = next(op for op in ops if op.name == "stablehlo.all_gather")
      stp = np.asarray(
          ir.DenseIntElementsAttr(cp_op.attributes["source_target_pairs"]),
          dtype=np.int64,
      )
      rg = np.asarray(
          ir.DenseIntElementsAttr(ag_op.attributes["replica_groups"]),
          dtype=np.int64,
      )
      self.assertEqual(stp.tolist(), [[2, 3], [3, 0], [0, 1], [1, 2]])
      # Rows are sorted by first element while preserving intra-row order.
      self.assertEqual(rg.tolist(), [[0, 1], [2, 3]])

    # Also verify resolve_and_remap_device_assignment picks the matching
    # non-identity candidate and remaps to default_da.
    default_da = [10, 20, 30, 40]
    cand_da = [30, 40, 10, 20]
    resolved_mlir, da_info = _MOD.resolve_and_remap_device_assignment(
        mlir,
        default_da=default_da,
        candidates=[("shifted", cand_da)],
        expected_subgroups_by_gs={2: [frozenset({(30, 40), (10, 20)})]},
        my_pg_groups_by_gs={2: {(30, 40)}},
    )
    self.assertTrue(da_info["verified"])
    self.assertEqual(da_info["candidate"], "shifted")
    self.assertFalse(da_info["identity"])
    self.assertEqual(da_info["remapped_rg"], 1)
    self.assertEqual(da_info["remapped_stp"], 1)
    _parse_and_verify(resolved_mlir)

  def test_resolve_da_rejects_ambiguous_candidates_regardless_of_order(self):
    mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<64x128xbf16>) -> tensor<256x128xbf16> {\n"
        '    %0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        "replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>, "
        "use_global_device_ids}> : (tensor<64x128xbf16>) -> tensor<256x128xbf16>\n"
        "    return %0 : tensor<256x128xbf16>\n"
        "  }\n"
        "}\n"
    )
    default_da = [10, 20, 30, 40]
    cand_a = [10, 20, 30, 40]
    cand_b = [30, 40, 10, 20]
    expected = {
        4: [
            frozenset({(10, 20, 30, 40)}),
            frozenset({(30, 40, 10, 20)}),
        ]
    }
    my_groups = {4: {(10, 20, 30, 40), (30, 40, 10, 20)}}

    for ordered_cands in (
        [("world", cand_a), ("world_mesh", cand_b)],
        [("world_mesh", cand_b), ("world", cand_a)],
    ):
      resolved_mlir, da_info = _MOD.resolve_and_remap_device_assignment(
          mlir,
          default_da=default_da,
          candidates=ordered_cands,
          expected_subgroups_by_gs=expected,
          my_pg_groups_by_gs=my_groups,
      )
      self.assertFalse(da_info["verified"])
      self.assertEqual(da_info["reason"], "ambiguous_candidates")
      self.assertEqual(da_info["num_distinct_remaps"], 2)
      self.assertEqual(resolved_mlir, mlir)

    # Multiple candidates producing the identical remap deduplicate and pass.
    resolved_mlir, da_info = _MOD.resolve_and_remap_device_assignment(
        mlir,
        default_da=default_da,
        candidates=[("shifted_a", cand_b), ("shifted_b", list(cand_b))],
        expected_subgroups_by_gs={4: [frozenset({(30, 40, 10, 20)})]},
        my_pg_groups_by_gs={4: {(30, 40, 10, 20)}},
    )
    self.assertTrue(da_info["verified"])
    self.assertFalse(da_info["identity"])
    self.assertEqual(da_info["remapped_rg"], 1)
    _parse_and_verify(resolved_mlir)

  def test_resolve_da_full_world_shortcut_only_for_all_reduce(self):
    default_da = [10, 20, 30, 40]
    cand_da = [30, 40, 10, 20]
    expected = {
        2: [frozenset({(30, 40), (10, 20)})],
        4: [frozenset({(30, 40, 10, 20)})],
    }
    my_groups = {
        2: {(30, 40)},
        4: {(30, 40, 10, 20)},
    }

    # (1, W) all_gather with an arbitrary permutation [0, 2, 1, 3] does not
    # match the ordered full-world group (30, 40, 10, 20) and must be rejected.
    ag_perm_mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<64x128xbf16>) -> tensor<512x128xbf16> {\n"
        '    %0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        "replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>, "
        "use_global_device_ids}> : (tensor<64x128xbf16>) -> tensor<128x128xbf16>\n"
        '    %1 = "stablehlo.all_gather"(%0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, "
        "replica_groups = dense<[[0, 2, 1, 3]]> : tensor<1x4xi64>, "
        "use_global_device_ids}> : (tensor<128x128xbf16>) -> tensor<512x128xbf16>\n"
        "    return %1 : tensor<512x128xbf16>\n"
        "  }\n"
        "}\n"
    )
    resolved_ag, da_info_ag = _MOD.resolve_and_remap_device_assignment(
        ag_perm_mlir,
        default_da=default_da,
        candidates=[("shifted", cand_da)],
        expected_subgroups_by_gs=expected,
        my_pg_groups_by_gs=my_groups,
    )
    self.assertFalse(da_info_ag["verified"])
    self.assertEqual(resolved_ag, ag_perm_mlir)

    # (1, W) all_reduce is commutative and still accepts the full permutation.
    ar_perm_mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<64x128xbf16>) -> tensor<128x128xbf16> {\n"
        '    %0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        "replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>, "
        "use_global_device_ids}> : (tensor<64x128xbf16>) -> tensor<128x128xbf16>\n"
        '    %1 = "stablehlo.all_reduce"(%0) <{'
        "channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, "
        "replica_groups = dense<[[0, 2, 1, 3]]> : tensor<1x4xi64>, "
        "use_global_device_ids}> ({\n"
        "    ^bb0(%a: tensor<bf16>, %b: tensor<bf16>):\n"
        "      %c = stablehlo.add %a, %b : tensor<bf16>\n"
        "      stablehlo.return %c : tensor<bf16>\n"
        "    }) : (tensor<128x128xbf16>) -> tensor<128x128xbf16>\n"
        "    return %1 : tensor<128x128xbf16>\n"
        "  }\n"
        "}\n"
    )
    resolved_ar, da_info_ar = _MOD.resolve_and_remap_device_assignment(
        ar_perm_mlir,
        default_da=default_da,
        candidates=[("shifted", cand_da)],
        expected_subgroups_by_gs=expected,
        my_pg_groups_by_gs=my_groups,
    )
    self.assertTrue(da_info_ar["verified"])
    self.assertEqual(da_info_ar["candidate"], "shifted")
    self.assertFalse(da_info_ar["identity"])
    self.assertEqual(da_info_ar["remapped_rg"], 2)
    _parse_and_verify(resolved_ar)

  def test_resolve_da_non_identity_guards_device_id_dependencies(self):
    default_da = [10, 20, 30, 40]
    shifted_da = [30, 40, 10, 20]
    shifted_expected = {2: [frozenset({(30, 40), (10, 20)})]}
    shifted_my = {2: {(30, 40)}}
    ident_expected = {2: [frozenset({(10, 20), (30, 40)})]}
    ident_my = {2: {(10, 20)}}

    partition_id_mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<64x128xbf16>) -> "
        "(tensor<128x128xbf16>, tensor<ui32>) {\n"
        '    %pid = "stablehlo.partition_id"() : () -> tensor<ui32>\n'
        '    %0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        "replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>, "
        "use_global_device_ids}> : (tensor<64x128xbf16>) -> tensor<128x128xbf16>\n"
        "    return %0, %pid : tensor<128x128xbf16>, tensor<ui32>\n"
        "  }\n"
        "}\n"
    )
    sharding_arg_mlir = (
        "module @test {\n"
        "  func.func public @main("
        '%arg0: tensor<64x128xbf16> {mhlo.sharding = "{devices=[2,2]0,1,2,3}"}'
        ") -> tensor<128x128xbf16> {\n"
        '    %0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        "replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>, "
        "use_global_device_ids}> : (tensor<64x128xbf16>) -> tensor<128x128xbf16>\n"
        "    return %0 : tensor<128x128xbf16>\n"
        "  }\n"
        "}\n"
    )
    sharding_op_mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<64x128xbf16>) -> tensor<128x128xbf16> {\n"
        '    %0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        "replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>, "
        'use_global_device_ids}> {mhlo.sharding = "{maximal device=0}"} : '
        "(tensor<64x128xbf16>) -> tensor<128x128xbf16>\n"
        "    return %0 : tensor<128x128xbf16>\n"
        "  }\n"
        "}\n"
    )
    custom_call_rg_mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<64x128xbf16>) -> tensor<128x128xbf16> {\n"
        '    %0 = "stablehlo.custom_call"(%arg0) {'
        'backend_config = "{\\"replica_groups\\": [[0, 1], [2, 3]]}", '
        'call_target_name = "custom_collective"} : '
        "(tensor<64x128xbf16>) -> tensor<64x128xbf16>\n"
        '    %1 = "stablehlo.all_gather"(%0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        "replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>, "
        "use_global_device_ids}> : (tensor<64x128xbf16>) -> tensor<128x128xbf16>\n"
        "    return %1 : tensor<128x128xbf16>\n"
        "  }\n"
        "}\n"
    )

    for label, mlir in (
        ("partition_id", partition_id_mlir),
        ("sharding_arg", sharding_arg_mlir),
        ("sharding_op", sharding_op_mlir),
        ("custom_call_rg", custom_call_rg_mlir),
    ):
      with self.subTest(case=label):
        # Non-identity remap must fall back cleanly without modifying IR.
        out_shifted, info_shifted = _MOD.resolve_and_remap_device_assignment(
            mlir,
            default_da=default_da,
            candidates=[("shifted", shifted_da)],
            expected_subgroups_by_gs=shifted_expected,
            my_pg_groups_by_gs=shifted_my,
        )
        self.assertFalse(info_shifted["verified"])
        self.assertEqual(
            info_shifted["reason"], "unsupported_device_id_dependency"
        )
        self.assertEqual(out_shifted, mlir)

        # Identity remap needs no partition-ID rewrite and still succeeds.
        out_ident, info_ident = _MOD.resolve_and_remap_device_assignment(
            mlir,
            default_da=default_da,
            candidates=[("identity", default_da)],
            expected_subgroups_by_gs=ident_expected,
            my_pg_groups_by_gs=ident_my,
        )
        self.assertTrue(info_ident["verified"])
        self.assertTrue(info_ident["identity"])
        self.assertEqual(out_ident, mlir)

    # Replicated and empty mhlo.sharding are device-ID-independent and allowed
    # under non-identity remaps.
    replicated_sharding_mlir = (
        "module @test {\n"
        "  func.func public @main("
        '%arg0: tensor<64x128xbf16> {mhlo.sharding = "{replicated}"}, '
        '%arg1: tensor<64x128xbf16> {mhlo.sharding = ""}'
        ") -> tensor<128x128xbf16> {\n"
        '    %0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        "replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>, "
        "use_global_device_ids}> : (tensor<64x128xbf16>) -> tensor<128x128xbf16>\n"
        "    return %0 : tensor<128x128xbf16>\n"
        "  }\n"
        "}\n"
    )
    out_rep, info_rep = _MOD.resolve_and_remap_device_assignment(
        replicated_sharding_mlir,
        default_da=default_da,
        candidates=[("shifted", shifted_da)],
        expected_subgroups_by_gs=shifted_expected,
        my_pg_groups_by_gs=shifted_my,
    )
    self.assertTrue(info_rep["verified"])
    self.assertFalse(info_rep["identity"])
    self.assertEqual(info_rep["remapped_rg"], 1)
    _parse_and_verify(out_rep)

  def test_resolve_da_skips_complex_constants(self):
    # A complex constant (e.g. DeepSeek-V3's RoPE freqs_cis buffer) carries no
    # device IDs; the bindings cannot cast it to a Python attribute type.
    complex_constant_mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<64x128xbf16>) -> "
        "(tensor<128x128xbf16>, tensor<2x2xcomplex<f32>>) {\n"
        "    %c = stablehlo.constant dense<(1.0,2.0)> : "
        "tensor<2x2xcomplex<f32>>\n"
        '    %0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        "replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>, "
        "use_global_device_ids}> : (tensor<64x128xbf16>) -> tensor<128x128xbf16>\n"
        "    return %0, %c : tensor<128x128xbf16>, tensor<2x2xcomplex<f32>>\n"
        "  }\n"
        "}\n"
    )
    out, info = _MOD.resolve_and_remap_device_assignment(
        complex_constant_mlir,
        default_da=[10, 20, 30, 40],
        candidates=[("shifted", [30, 40, 10, 20])],
        expected_subgroups_by_gs={2: [frozenset({(30, 40), (10, 20)})]},
        my_pg_groups_by_gs={2: {(30, 40)}},
    )
    self.assertTrue(info["verified"])
    self.assertFalse(info["identity"])
    self.assertEqual(info["remapped_rg"], 1)
    _parse_and_verify(out)

  def test_rewrite_mlir_module_single_pass(self):
    ep_rg = ", ".join(str(i) for i in range(16))
    mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<64x1024xbf16>) -> tensor<1024x1024xbf16> {\n"
        '    %0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        f"replica_groups = dense<[[{ep_rg}]]> : tensor<1x16xi64>, "
        "use_global_device_ids}> : (tensor<64x1024xbf16>) -> tensor<1024x1024xbf16>\n"
        "    return %0 : tensor<1024x1024xbf16>\n"
        "  }\n"
        "}\n"
    )
    cfg = _MOD.DualScPinConfig(ep_group_size=16, min_bytes=1024)
    rewritten, da_info, stats = _MOD.rewrite_mlir_module(
        mlir,
        config=cfg,
        donated_inputs=[0],
        remap_device_assignment=False,
    )
    self.assertTrue(da_info["verified"])
    self.assertEqual(stats["sc0_ag"], 1)
    ir, func, ctx, module = _parse_and_verify(rewritten)
    with ctx:
      funcs = _funcs_by_name(ir, func, module)
      self.assertIn("tt_sc0_ag_0", funcs)
      arg0_attrs = ir.DictAttr(list(funcs["main"].arg_attrs)[0])
      self.assertTrue(ir.BoolAttr(arg0_attrs["jax.buffer_donor"]).value)

  def test_from_config_accepts_dual_sparse_core_config_like(self):
    class _FakeConfig:
      enabled = True
      ep_group_size = 16
      fsdp_group_sizes = (64, 1024)
      min_bytes = 1048576
      only_bf16 = False
      pin_ops = ("ag", "ep_rs", "efsdp_rs")
      offload_small_ep_rs = True
      fsdp_group_sizes_auto = True
      layout_pin = "outer"
      layout_pin_min_bytes = 4096

    pin_cfg = _MOD.DualScPinConfig.from_config(_FakeConfig())
    self.assertEqual(pin_cfg.ep_group_size, 16)
    self.assertEqual(pin_cfg.fsdp_group_sizes, frozenset({64, 1024}))
    self.assertEqual(pin_cfg.min_bytes, 1048576)
    self.assertFalse(pin_cfg.only_bf16)
    self.assertTrue(pin_cfg.pin_ag)
    self.assertFalse(pin_cfg.pin_rs)
    self.assertTrue(pin_cfg.pin_ep_rs)
    self.assertTrue(pin_cfg.pin_efsdp_rs)
    self.assertTrue(pin_cfg.offload_small_ep_rs)
    self.assertTrue(pin_cfg.fsdp_group_sizes_auto)
    self.assertEqual(pin_cfg.layout_pin, "outer")
    self.assertEqual(pin_cfg.layout_pin_min_bytes, 4096)
    with self.assertRaisesRegex(ValueError, "layout_pin"):
      _MOD.DualScPinConfig(layout_pin="inner")

  def test_resolve_da_rejects_partial_subgroup_without_full_partition(self):
    mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<64x128xbf16>) -> tensor<128x128xbf16> {\n"
        '    %0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        "replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>, "
        "use_global_device_ids}> : (tensor<64x128xbf16>) -> tensor<128x128xbf16>\n"
        "    return %0 : tensor<128x128xbf16>\n"
        "  }\n"
        "}\n"
    )
    resolved_mlir, da_info = _MOD.resolve_and_remap_device_assignment(
        mlir,
        default_da=[10, 20, 30, 40],
        candidates=[("shifted", [30, 40, 10, 20])],
        expected_subgroups_by_gs={},
        my_pg_groups_by_gs={2: {(30, 40)}},
    )
    self.assertFalse(da_info["verified"])
    self.assertEqual(resolved_mlir, mlir)


def _rg_attr(rows) -> str:
  body = ", ".join("[" + ", ".join(str(x) for x in r) + "]" for r in rows)
  return f"dense<[{body}]> : tensor<{len(rows)}x{len(rows[0])}xi64>"


def _collective_lines(kind, res, arg, in_ty, out_ty, dim, rows, handle) -> str:
  if kind == "ag":
    return (
        f'    {res} = "stablehlo.all_gather"({arg}) <{{all_gather_dim = {dim} '
        ": i64, channel_handle = #stablehlo.channel_handle<handle = "
        f"{handle}, type = 1>, replica_groups = {_rg_attr(rows)}, "
        f"use_global_device_ids}}> : ({in_ty}) -> {out_ty}\n"
    )
  elem = in_ty.rsplit("x", 1)[1].rstrip(">")
  return (
      f'    {res} = "stablehlo.reduce_scatter"({arg}) <{{'
      f"channel_handle = #stablehlo.channel_handle<handle = {handle}, "
      f"type = 1>, replica_groups = {_rg_attr(rows)}, "
      f"scatter_dimension = {dim} : i64, use_global_device_ids}}> ({{\n"
      f"    ^bb0(%x: tensor<{elem}>, %y: tensor<{elem}>):\n"
      f"      %z = stablehlo.add %x, %y : tensor<{elem}>\n"
      f"      stablehlo.return %z : tensor<{elem}>\n"
      f"    }}) : ({in_ty}) -> {out_ty}\n"
  )


def _module(ops) -> str:
  """Builds ``@main`` from ``(kind, in_ty, out_ty, dim, rows)``; arg i -> %i."""
  args = ", ".join(f"%a{i}: {op[1]}" for i, op in enumerate(ops))
  outs = ", ".join(op[2] for op in ops)
  body = "".join(
      _collective_lines(kind, f"%{i}", f"%a{i}", in_ty, out_ty, dim, rg, i + 1)
      for i, (kind, in_ty, out_ty, dim, rg) in enumerate(ops)
  )
  rets = ", ".join(f"%{i}" for i in range(len(ops)))
  return (
      "module @test {\n"
      f"  func.func public @main({args}) -> ({outs}) {{\n"
      f"{body}"
      f"    return {rets} : {outs}\n"
      "  }\n"
      "}\n"
  )


def _is_layout_constraint(ir, op) -> bool:
  return (
      op.name == "stablehlo.custom_call"
      and ir.StringAttr(op.attributes["call_target_name"]).value
      == "LayoutConstraint"
  )


def _summarize_calls(rewritten: str) -> dict[int, tuple[str, bool, list[str]]]:
  """Maps ``@main`` arg index -> (callee, caller-side pinned, helper op names).

  Helper op names list ``LayoutConstraint`` for pinning custom_calls.
  """
  ir, func, ctx, module = _parse_and_verify(rewritten)
  with ctx:
    funcs = _funcs_by_name(ir, func, module)
    main = funcs["main"]
    main_args = list(main.entry_block.arguments)
    main_ops = [op.operation for op in main.entry_block.operations]
    out = {}
    for i, op in enumerate(main_ops):
      if op.name != "func.call":
        continue
      callee = ir.FlatSymbolRefAttr(op.attributes["callee"]).value
      call_in = op.operands[0]
      pinned = False
      if call_in not in main_args:
        lc_in = getattr(call_in.owner, "operation", call_in.owner)
        assert _is_layout_constraint(ir, lc_in)
        call_in = lc_in.operands[0]
        nxt = main_ops[i + 1]
        assert _is_layout_constraint(ir, nxt)
        assert nxt.operands[0] == op.results[0]
        pinned = True
      helper_ops = [
          "LayoutConstraint" if _is_layout_constraint(ir, h.operation)
          else h.operation.name
          for h in funcs[callee].entry_block.operations
      ]
      out[main_args.index(call_in)] = (callee, pinned, helper_ops)
    return out


# 256 ranks = efsdp 16 x ep 16 (e.g. 128 TPU7x chips): EP groups are rows of the
# rank grid, expert-FSDP groups are its columns.
_EP_ROWS = [[16 * r + c for c in range(16)] for r in range(16)]
_EFSDP_ROWS = [[16 * r + c for r in range(16)] for c in range(16)]
_EP_EFSDP_OPS = [
    ("ag", "tensor<64x1024xbf16>", "tensor<1024x1024xbf16>", 0, _EP_ROWS),
    ("ag", "tensor<64x1024xbf16>", "tensor<1024x1024xbf16>", 0, _EFSDP_ROWS),
    ("rs", "tensor<1024x1024xbf16>", "tensor<64x1024xbf16>", 0, _EP_ROWS),
    ("rs", "tensor<1024x1024xbf16>", "tensor<64x1024xbf16>", 0, _EFSDP_ROWS),
]


_EXPECTED_CALLEES = {
    0: "tt_sc0_ag_0",
    1: "tt_sc1_ag_1",
    2: "tt_sc0_rs_2",
    3: "tt_sc1_rs_3",
}


def _fake_meshes(ep: int = 16, efsdp: int = 16, dp_shard: int = 256):
  w = ep * efsdp
  return {
      "sparse": SimpleNamespace(
          mesh=np.arange(w).reshape(1, 1, efsdp, ep),
          mesh_dim_names=("pp", "dp_replicate", "edp_shard", "ep"),
      ),
      "dense": SimpleNamespace(
          mesh=np.arange(w).reshape(1, 1, dp_shard, 1, w // dp_shard),
          mesh_dim_names=("pp", "dp_replicate", "dp_shard", "cp", "tp"),
      ),
  }


def _routing(stats) -> tuple[int, int, int, int]:
  return (stats["sc0_ag"], stats["sc1_ag"], stats["sc0_rs"], stats["sc1_rs"])


class DualScEpEfsdpDisambiguationTest(unittest.TestCase):

  def test_derive_mesh_groups(self):
    groups = _MOD._derive_mesh_groups(_fake_meshes(), list(range(256)))
    self.assertEqual(
        groups.ep_replica_groups, frozenset(frozenset(r) for r in _EP_ROWS)
    )
    self.assertEqual(groups.fsdp_group_sizes, frozenset({16, 256}))
    self.assertEqual(groups.efsdp_group_size, 16)

    # EP groups are expressed in the given partition coordinates.
    shifted = [(r - 1) % 256 for r in range(256)]
    groups = _MOD._derive_mesh_groups(_fake_meshes(), shifted)
    self.assertIn(frozenset(range(15)) | {255}, groups.ep_replica_groups)

    # No EP axis (ep=1): no EP groups, efsdp=world is still an FSDP size.
    groups = _MOD._derive_mesh_groups(
        _fake_meshes(ep=1, efsdp=8, dp_shard=8), list(range(8))
    )
    self.assertIsNone(groups.ep_replica_groups)
    self.assertEqual(groups.fsdp_group_sizes, frozenset({8}))
    self.assertEqual(groups.efsdp_group_size, 8)

    groups = _MOD._derive_mesh_groups({}, list(range(8)))
    self.assertIsNone(groups.ep_replica_groups)
    self.assertEqual(groups.fsdp_group_sizes, frozenset({8}))

  def test_ep16_efsdp16_routes_by_replica_groups(self):
    mlir = _module(_EP_EFSDP_OPS)
    cfg = _MOD.DualScPinConfig(
        ep_group_size=16, fsdp_group_sizes=frozenset({16, 256}), min_bytes=1024
    )
    mesh_groups = _MOD.DualScMeshGroups(
        ep_replica_groups=frozenset(frozenset(r) for r in _EP_ROWS)
    )
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=cfg, mesh_groups=mesh_groups
    )
    self.assertEqual(_routing(stats), (1, 1, 1, 1))
    self.assertEqual(stats["ep_sized_non_ep"], 2)
    calls = _summarize_calls(rewritten)
    self.assertEqual(
        {i: c[0] for i, c in calls.items()},
        _EXPECTED_CALLEES,
    )

    # Expert-FSDP collectives whose size is not an FSDP size stay unpinned
    # instead of falling into SC0 with EP traffic.
    cfg_default_sizes = _MOD.DualScPinConfig(ep_group_size=16, min_bytes=1024)
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=cfg_default_sizes, mesh_groups=mesh_groups
    )
    self.assertEqual(_routing(stats), (1, 0, 1, 0))
    self.assertEqual(stats["skipped_unmatched_group"], 2)

    # pin_ep_rs only pins the EP reduce-scatter, not the same-size eFSDP one.
    cfg_ep_rs = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({16}),
        min_bytes=1024,
        pin_rs=False,
        pin_ep_rs=True,
    )
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=cfg_ep_rs, mesh_groups=mesh_groups
    )
    self.assertEqual(_routing(stats), (1, 1, 1, 0))

  def test_pin_efsdp_rs_pins_only_expert_fsdp_reduce_scatter_to_sc1(self):
    # Index 4: a world-wide (256) non-EP reduce-scatter, wider than efsdp.
    mlir = _module(
        _EP_EFSDP_OPS
        + [(
            "rs", "tensor<1024x1024xbf16>", "tensor<4x1024xbf16>", 0,
            [list(range(256))],
        )]
    )
    # No FSDP size covers the expert-FSDP groups: efsdp_rs alone sends their
    # reduce-scatter to SC1. Their all-gather and the EP reduce-scatter stay on
    # the TensorCore; the EP all-gather goes to SC0 as before.
    cfg = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({256}),
        min_bytes=1024,
        pin_rs=False,
        pin_efsdp_rs=True,
    )
    mesh_groups = _MOD.DualScMeshGroups(
        ep_replica_groups=frozenset(frozenset(r) for r in _EP_ROWS),
        efsdp_group_size=16,
    )
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=cfg, mesh_groups=mesh_groups
    )
    self.assertEqual(_routing(stats), (1, 0, 0, 1))
    self.assertEqual(
        {i: c[0] for i, c in _summarize_calls(rewritten).items()},
        {0: "tt_sc0_ag_0", 3: "tt_sc1_rs_1"},
    )

    # The world-wide reduce-scatter (index 4) is not efsdp-wide: unpinned.
    self.assertNotIn(4, _summarize_calls(rewritten))

    # Without a registered efsdp axis it pins no reduce-scatter.
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir,
        config=cfg,
        mesh_groups=_MOD.DualScMeshGroups(
            ep_replica_groups=mesh_groups.ep_replica_groups
        ),
    )
    self.assertEqual(_routing(stats), (1, 0, 0, 0))

  def test_pin_efsdp_rs_pins_row_major(self):
    # A dense weight-gradient reduce-scatter over the efsdp groups is pinned
    # by efsdp_rs too, like the expert one. Each pinned call is wrapped
    # row-major so XLA cannot fuse a relayout copy of a column-major gradient
    # into the SparseCore program (on TPU7x the SC compiler rejects that copy,
    # e.g. for f32[7168,576]).
    mlir = _module([
        # Expert w1 gradient, flattened (local experts * dim, moe_inter_dim).
        ("rs", "tensor<1024x256xf32>", "tensor<64x256xf32>", 0, _EFSDP_ROWS),
        # Dense wkv_a gradient (dim, kv_lora_rank + rope_head_dim).
        ("rs", "tensor<1024x576xf32>", "tensor<64x576xf32>", 0, _EFSDP_ROWS),
        ("ag", "tensor<64x1024xbf16>", "tensor<1024x1024xbf16>", 0, _EFSDP_ROWS),
    ])
    cfg = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({16}),
        min_bytes=1024,
        only_bf16=False,
        pin_rs=False,
        pin_efsdp_rs=True,
    )
    mesh_groups = _MOD.DualScMeshGroups(
        ep_replica_groups=frozenset(frozenset(r) for r in _EP_ROWS),
        efsdp_group_size=16,
    )
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=cfg, mesh_groups=mesh_groups
    )
    self.assertEqual(_routing(stats), (0, 1, 0, 2))
    self.assertEqual(
        {i: c[:2] for i, c in _summarize_calls(rewritten).items()},
        {
            0: ("tt_sc1_rs_0", True),
            1: ("tt_sc1_rs_1", True),
            # All-gathers keep the layout_pin rule (off here).
            2: ("tt_sc1_ag_2", False),
        },
    )
    self.assertIn(
        "operand_layouts = [dense<[0, 1]> : tensor<2xindex>], "
        "result_layouts = [dense<[1, 0]> : tensor<2xindex>]} : "
        "(tensor<1024x576xf32>) -> tensor<1024x576xf32>",
        rewritten,
    )

  def test_ep16_efsdp16_without_ep_groups_falls_back_to_size_rule(self):
    mlir = _module(_EP_EFSDP_OPS)
    cfg = _MOD.DualScPinConfig(
        ep_group_size=16, fsdp_group_sizes=frozenset({16}), min_bytes=1024
    )
    for mesh_groups in (None, _MOD.DualScMeshGroups()):
      _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
          mlir, config=cfg, mesh_groups=mesh_groups
      )
      self.assertEqual(_routing(stats), (2, 0, 2, 0))
      self.assertEqual(stats["ep_sized_non_ep"], 0)

  def test_fsdp_group_sizes_auto(self):
    mlir = _module(_EP_EFSDP_OPS)
    mesh_groups = _MOD._derive_mesh_groups(_fake_meshes(), list(range(256)))
    auto_cfg = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({8}),
        fsdp_group_sizes_auto=True,
        min_bytes=1024,
    )
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=auto_cfg, mesh_groups=mesh_groups
    )
    self.assertEqual(_routing(stats), (1, 1, 1, 1))

    # Without automatic sizes, the configured sizes (no 16) apply.
    fixed_cfg = _MOD.DualScPinConfig(
        ep_group_size=16, fsdp_group_sizes=frozenset({8}), min_bytes=1024
    )
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=fixed_cfg, mesh_groups=mesh_groups
    )
    self.assertEqual(_routing(stats), (1, 0, 1, 0))

    # Automatic sizes fall back to fsdp_group_sizes when none were derived.
    fallback_cfg = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({16}),
        fsdp_group_sizes_auto=True,
        min_bytes=1024,
    )
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir,
        config=fallback_cfg,
        mesh_groups=_MOD.DualScMeshGroups(
            ep_replica_groups=mesh_groups.ep_replica_groups
        ),
    )
    self.assertEqual(_routing(stats), (1, 1, 1, 1))

  def test_rewrite_mlir_module_classifies_in_remapped_coordinates(self):
    # Partition p is rank p (candidate DA = rank_to_dev); the default DA is
    # shifted by one device, so remapping moves every replica group and the EP
    # groups must be compared in the remapped coordinates.
    w = 256
    rank_to_dev = [1000 + r for r in range(w)]
    default_da = [1000 + (q + 1) % w for q in range(w)]
    dev_to_q = {d: q for q, d in enumerate(default_da)}

    def _phys(rows):
      return frozenset(tuple(rank_to_dev[r] for r in row) for row in rows)

    runtime_inputs = (
        default_da,
        [("WORLD", rank_to_dev)],
        {16: [_phys(_EP_ROWS), _phys(_EFSDP_ROWS)]},
        {16: {next(iter(_phys(_EP_ROWS))), next(iter(_phys(_EFSDP_ROWS)))}},
        _MOD._derive_mesh_groups(
            _fake_meshes(), [dev_to_q[d] for d in rank_to_dev]
        ),
    )
    cfg = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({8}),
        fsdp_group_sizes_auto=True,
        min_bytes=1024,
    )
    with mock.patch.object(
        _MOD, "_collect_runtime_da_inputs", return_value=runtime_inputs
    ):
      rewritten, da_info, stats = _MOD.rewrite_mlir_module(
          _module(_EP_EFSDP_OPS), config=cfg
      )
    self.assertTrue(da_info["verified"])
    self.assertFalse(da_info["identity"])
    self.assertEqual(da_info["remapped_rg"], 4)
    self.assertEqual(_routing(stats), (1, 1, 1, 1))
    calls = _summarize_calls(rewritten)
    self.assertEqual(
        {i: c[0] for i, c in calls.items()},
        _EXPECTED_CALLEES,
    )

  def test_pin_ag_skips_1d_and_degenerate_2d_keeps_true_2d(self):
    # XLA's SparseCore PartitionAllGather rejects 1-D and degenerate [1, N]
    # all-gathers (effective rank < 2) when unaligned (`3500 % 128 != 0`) or
    # non-FSDP/sub-1MiB, while reshaping >= 1 MiB 128-minor-aligned FSDP BF16
    # 1-D / `[1, N]` weight gathers (e.g. 3.5 MiB `router.gate` `bf16[3584] ->
    # bf16[1835008]`) to 2-D `[28, 128] -> [14336, 128]` on `SC1`, and keeping
    # true 2-D all-gathers (2.0 MiB s32 EP router AGs and unaligned 2-D `wkv_a`
    # `[14, 576]`) directly pinned.
    rg512 = [list(range(512))]
    rg16 = [list(range(16))]
    mlir = _module([
        # 0: unaligned 1-D BF16 AG (3500 % 128 != 0) -> skipped.
        ("ag", "tensor<3500xbf16>", "tensor<1792000xbf16>", 0, rg512),
        # 1: unaligned degenerate [1, N] BF16 AG (3500 % 128 != 0) -> skipped.
        ("ag", "tensor<1x3500xbf16>", "tensor<1x1792000xbf16>", 1, rg512),
        # 2: true 2-D s32 EP router AG (2.0 MiB) -> pinned to SC0.
        ("ag", "tensor<4096x8xi32>", "tensor<65536x8xi32>", 0, rg16),
        # 3: true 2-D unaligned wkv_a AG (7.88 MiB) -> pinned to SC1.
        ("ag", "tensor<14x576xbf16>", "tensor<7168x576xbf16>", 0, rg512),
    ])
    cfg = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({512}),
        min_bytes=2 * 1024 * 1024,
        only_bf16=False,
        pin_ag=True,
        pin_rs=False,
    )
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(mlir, config=cfg)
    self.assertEqual(_routing(stats), (1, 1, 0, 0))
    self.assertEqual(stats["skipped_unaligned_ag"], 2)
    self.assertEqual(
        {i: c[0] for i, c in _summarize_calls(rewritten).items()},
        {
            2: "tt_sc0_ag_0",
            3: "tt_sc1_ag_1",
        },
    )

    # Under default 4 MiB `min_bytes` + `layout_pin="outer"`, 3.5 MiB
    # 128-aligned 1-D (`tensor<3584xbf16>`) and `[1, 3584]` FSDP BF16
    # `router.gate` gathers are reshaped to `tensor<28x128xbf16> ->
    # tensor<14336x128xbf16>` and pinned to `SC1` (`core_ids: [1]`), while
    # `< 1 MiB` 1-D (`512 -> 262144`, R=4 < 8) and 1-D EP gathers stay skipped.
    mlir_gate = _module([
        ("ag", "tensor<3584xbf16>", "tensor<1835008xbf16>", 0, rg512),
        ("ag", "tensor<1x3584xbf16>", "tensor<1x1835008xbf16>", 1, rg512),
        ("ag", "tensor<512xbf16>", "tensor<262144xbf16>", 0, rg512),
        ("ag", "tensor<65536xbf16>", "tensor<1048576xbf16>", 0, rg16),
    ])
    cfg_4m = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({512}),
        min_bytes=4 * 1024 * 1024,
        only_bf16=False,
        pin_ag=True,
        pin_rs=False,
        layout_pin="outer",
    )
    rewritten_gate, stats_gate = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir_gate, config=cfg_4m
    )
    self.assertEqual(_routing(stats_gate), (0, 2, 0, 0))
    self.assertEqual(stats_gate["skipped_small_or_dtype"], 2)
    self.assertEqual(stats_gate["layout_skip_rank"], 2)
    self.assertIn(
        "(tensor<28x128xbf16>) -> tensor<14336x128xbf16>", rewritten_gate
    )
    self.assertEqual(rewritten_gate.count(r"\22core_ids\22: [1]"), 2)
    _parse_and_verify(rewritten_gate)

    # At >= 4 MiB (default min_bytes=4 MiB), the sub-4 MiB guard stays dormant
    # so >= 4 MiB `[1, 4096]` behavior remains unchanged.
    mlir_ge4m = _module([
        ("ag", "tensor<1x4096xbf16>", "tensor<1x2097152xbf16>", 1, rg512),
    ])
    cfg_ge4m = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({512}),
        min_bytes=4 * 1024 * 1024,
        only_bf16=False,
        pin_ag=True,
        pin_rs=False,
    )
    _, stats_ge4m = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir_ge4m, config=cfg_ge4m
    )
    self.assertEqual(_routing(stats_ge4m), (0, 1, 0, 0))
    self.assertEqual(stats_ge4m["skipped_unaligned_ag"], 0)

  def test_pin_ep_rs_exempts_2mib_rank2_ep_rs_from_4mib_min_bytes(self):
    # Regression check: 2.0 MiB rank-2 EP router-score gradient RS
    # (`f32[65536, 8] -> f32[4096, 8]`) must pin deterministically to immutable
    # `core_ids: [0]` (`SC0`) under `min_bytes = 4 MiB` + `pin_ep_rs=True`,
    # while rank-1 / degenerate [1, N] / sub-16 KiB EP RS and sub-4 MiB FSDP RS
    # stay skipped.
    rg16 = [list(range(16))]
    rg32 = [list(range(32))]
    mlir = _module([
        # 0: 2.0 MiB rank-2 EP router-score grad RS -> pinned to immutable SC0.
        ("rs", "tensor<65536x8xf32>", "tensor<4096x8xf32>", 0, rg16),
        # 1: 2.0 MiB rank-1 EP RS -> skipped by effective-rank>=2 guard.
        ("rs", "tensor<524288xf32>", "tensor<32768xf32>", 0, rg16),
        # 2: 2.0 MiB degenerate [1, N] EP RS -> skipped by effective-rank>=2 guard.
        ("rs", "tensor<1x524288xf32>", "tensor<1x32768xf32>", 1, rg16),
        # 3: 8 KiB (< 16 KiB) rank-2 EP RS -> skipped by 16 KiB SC RS floor.
        ("rs", "tensor<256x8xf32>", "tensor<16x8xf32>", 0, rg16),
        # 4: 2.0 MiB rank-2 eFSDP RS (< 4 MiB min_bytes) -> still skipped.
        ("rs", "tensor<65536x8xf32>", "tensor<2048x8xf32>", 0, rg32),
    ])
    cfg = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({32, 512}),
        min_bytes=4 * 1024 * 1024,
        only_bf16=False,
        pin_ag=True,
        pin_rs=False,
        pin_ep_rs=True,
        pin_efsdp_rs=True,
    )
    mesh_groups = _MOD.DualScMeshGroups(
        ep_replica_groups=frozenset({frozenset(range(16))}),
        efsdp_group_size=32,
    )
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=cfg, mesh_groups=mesh_groups
    )
    self.assertEqual(_routing(stats), (0, 0, 1, 0))
    self.assertEqual(stats["sc0_rs"], 1)
    self.assertEqual(stats["sc1_rs"], 0)
    self.assertEqual(stats["skipped_small_or_dtype"], 4)
    calls = _summarize_calls(rewritten)
    self.assertEqual({i: c[0] for i, c in calls.items()}, {0: "tt_sc0_rs_0"})
    self.assertIn(r"\22core_ids\22: [0]", rewritten)
    self.assertIn(r"\22core_id_mutability\22: false", rewritten)

  def test_pin_fsdp_rs_pins_aligned_large_512_rs_to_sc1_with_row_major_pin(self):
    # `pin_fsdp_rs` pins (8, 128)-aligned 512-way FP32 reduce-scatters
    # >= `fsdp_rs_min_bytes` (e.g. 56 MiB shared.w2 `f32[28672,512]->[56,512]`,
    # 448 MiB dWo `f32[16384,7168]->[32,7168]`) to immutable SC1 with row-major
    # `@LayoutConstraint`, while leaving <= 42 MiB `wq_a` (`f32[12288,896]`),
    # unaligned `wkv_a` (`f32[7168,576]->[14,576]`), and 1-D `router.gate`
    # unpinned so XLA coalesces them into `all-reduce`.
    rg512 = [list(range(512))]
    mlir = _module([
        # 0: 56 MiB shared.w2 RS (56 % 8 == 0, 512 % 128 == 0) -> SC1 + row-major.
        ("rs", "tensor<28672x512xf32>", "tensor<56x512xf32>", 0, rg512),
        # 1: 42 MiB wq_a RS (< 48 MiB fsdp_rs_min_bytes) -> skipped.
        ("rs", "tensor<12288x896xf32>", "tensor<24x896xf32>", 0, rg512),
        # 2: 63 MiB unaligned RS (out dim0 = 14, 14 % 8 != 0) -> skipped.
        ("rs", "tensor<7168x2304xf32>", "tensor<14x2304xf32>", 0, rg512),
        # 3: 64 MiB 1-D RS -> skipped.
        ("rs", "tensor<16777216xf32>", "tensor<32768xf32>", 0, rg512),
        # 4: 3.45 GiB (> 1.5 GiB SC single-op ceiling) vocab RS -> skipped.
        ("rs", "tensor<131072x7168xf32>", "tensor<256x7168xf32>", 0, rg512),
    ])
    cfg = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({32, 512}),
        min_bytes=4 * 1024 * 1024,
        fsdp_rs_min_bytes=48 * 1024 * 1024,
        only_bf16=False,
        pin_ag=True,
        pin_rs=False,
        pin_ep_rs=True,
        pin_efsdp_rs=True,
        pin_fsdp_rs=True,
        layout_pin="outer",
    )
    mesh_groups = _MOD.DualScMeshGroups(
        ep_replica_groups=frozenset({frozenset(range(16))}),
        efsdp_group_size=32,
    )
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=cfg, mesh_groups=mesh_groups
    )
    self.assertEqual(_routing(stats), (0, 0, 0, 1))
    self.assertEqual(stats["sc1_rs"], 1)
    calls = _summarize_calls(rewritten)
    self.assertEqual(
        {i: (c[0], c[1]) for i, c in calls.items()},
        {0: ("tt_sc1_rs_0", True)},
    )
    self.assertIn(r"\22core_ids\22: [1]", rewritten)

  def test_pin_fsdp_rs_sc0_max_bytes_splits_medium_to_sc0_and_large_to_sc1(self):
    # `fsdp_rs_sc0_max_bytes = 128 MiB` pins `[48 MiB, 128 MiB)` 512-way
    # FP32 reduce-scatters (`shared.w2` 56 MiB, `wkv_b` 64 MiB, `shared.w13`
    # 112 MiB) to immutable SC0 (`core_ids: [0]`) and `[128 MiB, 1.5 GiB]`
    # (`wq_b` 144 MiB, `dWo` 448 MiB) to immutable SC1 (`core_ids: [1]`), all
    # with outer row-major `@LayoutConstraint`, while skipping <= 42 MiB `wq_a`
    # and > 1.5 GiB vocab RS.
    rg512 = [list(range(512))]
    mlir = _module([
        # 0: 56 MiB shared.w2 -> SC0 + row-major.
        ("rs", "tensor<28672x512xf32>", "tensor<56x512xf32>", 0, rg512),
        # 1: 64 MiB wkv_b -> SC0 + row-major.
        ("rs", "tensor<32768x512xf32>", "tensor<64x512xf32>", 0, rg512),
        # 2: 112 MiB shared.w13 -> SC0 + row-major.
        ("rs", "tensor<4096x7168xf32>", "tensor<8x7168xf32>", 0, rg512),
        # 3: 144 MiB wq_b -> SC1 + row-major.
        ("rs", "tensor<24576x1536xf32>", "tensor<48x1536xf32>", 0, rg512),
        # 4: 448 MiB dWo -> SC1 + row-major.
        ("rs", "tensor<16384x7168xf32>", "tensor<32x7168xf32>", 0, rg512),
        # 5: 42 MiB wq_a (< 48 MiB) -> skipped.
        ("rs", "tensor<12288x896xf32>", "tensor<24x896xf32>", 0, rg512),
        # 6: 3.45 GiB vocab (> 1.5 GiB) -> skipped.
        ("rs", "tensor<131072x7168xf32>", "tensor<256x7168xf32>", 0, rg512),
    ])
    cfg = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({32, 512}),
        min_bytes=4 * 1024 * 1024,
        fsdp_rs_min_bytes=48 * 1024 * 1024,
        fsdp_rs_sc0_max_bytes=128 * 1024 * 1024,
        only_bf16=False,
        pin_ag=True,
        pin_rs=False,
        pin_ep_rs=True,
        pin_efsdp_rs=True,
        pin_fsdp_rs=True,
        layout_pin="outer",
    )
    mesh_groups = _MOD.DualScMeshGroups(
        ep_replica_groups=frozenset({frozenset(range(16))}),
        efsdp_group_size=32,
    )
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=cfg, mesh_groups=mesh_groups
    )
    self.assertEqual(_routing(stats), (0, 0, 3, 2))
    self.assertEqual(stats["sc0_rs"], 3)
    self.assertEqual(stats["sc1_rs"], 2)
    calls = _summarize_calls(rewritten)
    self.assertEqual(
        {i: (c[0], c[1]) for i, c in calls.items()},
        {
            0: ("tt_sc0_rs_0", True),
            1: ("tt_sc0_rs_1", True),
            2: ("tt_sc0_rs_2", True),
            3: ("tt_sc1_rs_3", True),
            4: ("tt_sc1_rs_4", True),
        },
    )
    self.assertEqual(rewritten.count(r"\22core_ids\22: [0]"), 3)
    self.assertEqual(rewritten.count(r"\22core_ids\22: [1]"), 2)
    self.assertEqual(rewritten.count(r"\22core_id_mutability\22: false"), 5)


_EP16 = [list(range(16))]
# (kind, in_ty, out_ty, collective dim, replica groups).
_LAYOUT_OPS = [
    # 0: pinned (gather dim 0, 16 MiB out).
    ("ag", "tensor<64x8x1024xbf16>", "tensor<1024x8x1024xbf16>", 0, _EP16),
    # 1: pinned (gather dim 1, leading dim 1, exactly 2 MiB out).
    ("ag", "tensor<1x64x1024xbf16>", "tensor<1x1024x1024xbf16>", 1, _EP16),
    # 2: skip leading dims (dim 0 = 2 before gather dim 1).
    ("ag", "tensor<2x64x1024xbf16>", "tensor<2x1024x1024xbf16>", 1, _EP16),
    # 3: skip rank (rank 2).
    ("ag", "tensor<64x1024xbf16>", "tensor<1024x1024xbf16>", 0, _EP16),
    # 4: skip tiling (minor dim 1000 % 128 != 0).
    ("ag", "tensor<64x8x1000xbf16>", "tensor<1024x8x1000xbf16>", 0, _EP16),
    # 5: skip bytes (1 MiB < 2 MiB).
    ("ag", "tensor<4x8x1024xbf16>", "tensor<64x8x1024xbf16>", 0, _EP16),
    # 6: pinned reduce_scatter (scatter dim 0).
    ("rs", "tensor<1024x8x1024xbf16>", "tensor<64x8x1024xbf16>", 0, _EP16),
    # 7: pinned rank-4 gather (dim 1, leading dim 1).
    ("ag", "tensor<1x16x16x1024xbf16>", "tensor<1x256x16x1024xbf16>", 1, _EP16),
    # 8: skip tiling (second-minor dim 4 % 8 != 0).
    ("ag", "tensor<256x4x1024xbf16>", "tensor<4096x4x1024xbf16>", 0, _EP16),
]
_PINNED = (0, 1, 6, 7)


def _layout_cfg(**kw):
  return _MOD.DualScPinConfig(
      ep_group_size=16, fsdp_group_sizes=frozenset({8}), min_bytes=1024, **kw
  )


class DualScLayoutPinTest(unittest.TestCase):

  def _assert_layout_stats(self, stats):
    self.assertEqual((stats["sc0_ag"], stats["sc0_rs"]), (8, 1))
    self.assertEqual(stats["layout_pinned"], 4)
    self.assertEqual(stats["layout_skip_leading_dims"], 1)
    self.assertEqual(stats["layout_skip_rank"], 1)
    self.assertEqual(stats["layout_skip_tiling"], 2)
    self.assertEqual(stats["layout_skip_bytes"], 1)
    self.assertEqual(stats["layout_skip_dtype"], 0)
    self.assertEqual(stats["layout_skip_dynamic"], 0)
    self.assertEqual(stats["layout_skip_unparsed_dim"], 0)

  def test_layout_pin_both(self):
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        _module(_LAYOUT_OPS), config=_layout_cfg(layout_pin="both")
    )
    self._assert_layout_stats(stats)
    self.assertEqual(rewritten.count("@LayoutConstraint("), 16)
    calls = _summarize_calls(rewritten)
    self.assertEqual(len(calls), len(_LAYOUT_OPS))
    for idx, (_, pinned, helper_ops) in calls.items():
      coll = "stablehlo." + (
          "all_gather" if _LAYOUT_OPS[idx][0] == "ag" else "reduce_scatter"
      )
      with self.subTest(op=idx):
        self.assertEqual(pinned, idx in _PINNED)
        if idx in _PINNED:
          self.assertEqual(
              helper_ops,
              ["LayoutConstraint", coll, "LayoutConstraint", "func.return"],
          )
        else:
          self.assertEqual(helper_ops, [coll, "func.return"])
    self.assertIn(
        "operand_layouts = [dense<[0, 1, 2, 3]> : tensor<4xindex>], "
        "result_layouts = [dense<[3, 2, 1, 0]> : tensor<4xindex>]} : "
        "(tensor<1x256x16x1024xbf16>) -> tensor<1x256x16x1024xbf16>",
        rewritten,
    )

  def test_layout_pin_outer(self):
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        _module(_LAYOUT_OPS), config=_layout_cfg(layout_pin="outer")
    )
    self._assert_layout_stats(stats)
    self.assertEqual(rewritten.count("@LayoutConstraint("), 8)
    for idx, (_, pinned, helper_ops) in _summarize_calls(rewritten).items():
      with self.subTest(op=idx):
        self.assertEqual(pinned, idx in _PINNED)
        self.assertNotIn("LayoutConstraint", helper_ops)

  def test_layout_pin_min_bytes(self):
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        _module(_LAYOUT_OPS),
        config=_layout_cfg(layout_pin="outer", layout_pin_min_bytes=1024),
    )
    self.assertEqual(stats["layout_pinned"], 5)
    self.assertEqual(stats["layout_skip_bytes"], 0)

  def test_layout_pin_off_is_unchanged(self):
    mlir = _module(_LAYOUT_OPS)
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=_layout_cfg()
    )
    self.assertNotIn("LayoutConstraint", rewritten)
    self.assertFalse(any(k.startswith("layout_") for k in stats))
    self.assertEqual((stats["sc0_ag"], stats["sc0_rs"]), (8, 1))
    for _, pinned, helper_ops in _summarize_calls(rewritten).values():
      self.assertFalse(pinned)
      self.assertNotIn("LayoutConstraint", helper_ops)
    self.assertEqual(
        rewritten,
        _MOD.rewrite_mlir_dual_sc_collectives(
            mlir, config=_layout_cfg(layout_pin="off")
        )[0],
    )

  def test_layout_constraint_matches_jax_lowering(self):
    try:
      import jax  # pylint: disable=g-import-not-at-top
      import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
      from jax.experimental.layout import Layout, with_layout_constraint  # pylint: disable=g-import-not-at-top
    except ImportError:
      self.skipTest("jax with_layout_constraint unavailable")

    ir, _func, jm = _MOD._import_mlir()
    for shape in ((4, 8, 128), (1, 2, 8, 128)):
      rank = len(shape)
      ty = "tensor<" + "x".join(str(d) for d in shape) + "xbf16>"

      def _constrain(x, rank=rank):
        return with_layout_constraint(
            x, Layout(major_to_minor=tuple(range(rank)))
        )

      jax_text = (
          jax.jit(_constrain)
          .lower(jax.ShapeDtypeStruct(shape, jnp.bfloat16))
          .as_text()
      )
      jax_line = next(
          ln.strip()
          for ln in jax_text.splitlines()
          if "@LayoutConstraint" in ln
      )

      with jm.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(
            f"func.func @main(%arg0: {ty}) -> {ty} {{\n"
            f"  return %arg0 : {ty}\n"
            "}\n"
        )
        main = module.body.operations[0]
        ret = list(main.regions[0].blocks[0].operations)[-1]
        arg0 = main.regions[0].blocks[0].arguments[0]
        with ir.InsertionPoint(ret):
          constrained = _MOD._layout_constraint(ir, arg0)
        ret.operation.replace_uses_of_with(arg0, constrained)
        module.operation.verify()
        ours = next(
            ln.strip()
            for ln in str(module).splitlines()
            if "@LayoutConstraint" in ln
        )
      self.assertEqual(ours, jax_line)


if __name__ == "__main__":
  try:
    from absl.testing import absltest  # pylint: disable=g-import-not-at-top
  except ImportError:
    unittest.main()
  else:
    absltest.main()
