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
    self.assertFalse(pin_cfg.pin_fsdp_rs)
    self.assertTrue(pin_cfg.offload_small_ep_rs)
    self.assertTrue(pin_cfg.fsdp_group_sizes_auto)
    self.assertEqual(pin_cfg.layout_pin, "outer")
    self.assertEqual(pin_cfg.layout_pin_min_bytes, 4096)
    with self.assertRaisesRegex(ValueError, "layout_pin"):
      _MOD.DualScPinConfig(layout_pin="inner")

    _FakeConfig.pin_ops = ("ag", "ep_rs", "efsdp_rs", "fsdp_rs")
    pin_cfg = _MOD.DualScPinConfig.from_config(_FakeConfig())
    self.assertTrue(pin_cfg.pin_fsdp_rs)
    self.assertFalse(pin_cfg.pin_rs)

  def _grouping_mlir(self, small_user_before_large: bool) -> str:
    ep_rg = ", ".join(str(i) for i in range(16))

    def rs(name, arg, handle, dtype, in_shape, out_shape):
      return (
          f'    {name} = "stablehlo.reduce_scatter"({arg}) <{{'
          f"channel_handle = #stablehlo.channel_handle<handle = {handle}, type = 1>, "
          f"replica_groups = dense<[[{ep_rg}]]> : tensor<1x16xi64>, "
          "scatter_dimension = 0 : i64, use_global_device_ids}> ({\n"
          f"    ^bb0(%a: tensor<{dtype}>, %b: tensor<{dtype}>):\n"
          f"      %c = stablehlo.add %a, %b : tensor<{dtype}>\n"
          f"      stablehlo.return %c : tensor<{dtype}>\n"
          f"    }}) : (tensor<{in_shape}x{dtype}>) -> tensor<{out_shape}x{dtype}>\n"
      )

    small = rs("%0", "%arg1", 1, "f32", "1024x10", "64x10")
    large = rs("%2", "%1", 2, "bf16", "1024x1024", "64x1024")
    if small_user_before_large:
      # The large op's input depends on the small result.
      mid = (
          "    %s = stablehlo.convert %0 : (tensor<64x10xf32>) -> tensor<64x10xbf16>\n"
          "    %1 = stablehlo.pad %arg0, %cst, low = [0, 0], high = [0, 0], "
          "interior = [0, 0] : (tensor<1024x1024xbf16>, tensor<bf16>) -> "
          "tensor<1024x1024xbf16>\n"
      )
      ret_small = "%s"
      small_ty = "tensor<64x10xbf16>"
    else:
      mid = (
          "    %1 = stablehlo.pad %arg0, %cst, low = [0, 0], high = [0, 0], "
          "interior = [0, 0] : (tensor<1024x1024xbf16>, tensor<bf16>) -> "
          "tensor<1024x1024xbf16>\n"
      )
      ret_small = "%0"
      small_ty = "tensor<64x10xf32>"
    return (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<1024x1024xbf16>, "
        "%arg1: tensor<1024x10xf32>) -> "
        f"(tensor<64x1024xbf16>, {small_ty}) {{\n"
        "    %cst = stablehlo.constant dense<0.0> : tensor<bf16>\n"
        + small + mid + large +
        f"    return %2, {ret_small} : tensor<64x1024xbf16>, {small_ty}\n"
        "  }\n"
        "}\n"
    )

  def _grouping_cfg(self, group: bool):
    return _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({8}),
        min_bytes=64 * 1024,
        pin_ag=True,
        pin_rs=True,
        group_small_ep_collectives=group,
    )

  def test_group_small_ep_rs_folds_into_large_ep_rs_call(self):
    mlir = self._grouping_mlir(small_user_before_large=False)
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=self._grouping_cfg(True)
    )
    self.assertEqual(stats["sc0_grouped_small_ep_rs"], 1)
    self.assertEqual(stats["sc0_rs"], 1)
    ir, func, ctx, module = _parse_and_verify(rewritten)
    with ctx:
      funcs = _funcs_by_name(ir, func, module)
      grouped = [n for n in funcs if n.startswith("tt_sc0_rs_grp_")]
      self.assertEqual(len(grouped), 1)
      helper_ops = [op.operation for op in funcs[grouped[0]].entry_block.operations]
      rs_ops = [op for op in helper_ops if op.name == "stablehlo.reduce_scatter"]
      self.assertEqual(len(rs_ops), 2)
      main_ops = [op.operation for op in funcs["main"].entry_block.operations]
      self.assertFalse(any(op.name == "stablehlo.reduce_scatter" for op in main_ops))
      calls = [op for op in main_ops if op.name == "func.call"]
      self.assertEqual(len(calls), 1)
      self.assertEqual(len(calls[0].results), 2)
      attrs = ir.DictAttr(calls[0].attributes["mhlo.frontend_attributes"])
      self.assertEqual(ir.StringAttr(attrs["_xla_compute_type"]).value, "sparseoffload")
      cfg = json.loads(ir.StringAttr(attrs["backend_config"]).value)
      self.assertEqual(cfg["sparse_core_config"]["core_ids"], [0])

  def test_group_small_ep_rs_keeps_layout_pins(self):
    # Rank-3 [1, 1024, 1024] operand so the large op qualifies for layout_pin.
    ep_rg = ", ".join(str(i) for i in range(16))

    def rs(name, arg, handle, dtype, in_shape, out_shape):
      return (
          f'    {name} = "stablehlo.reduce_scatter"({arg}) <{{'
          f"channel_handle = #stablehlo.channel_handle<handle = {handle}, type = 1>, "
          f"replica_groups = dense<[[{ep_rg}]]> : tensor<1x16xi64>, "
          "scatter_dimension = 1 : i64, use_global_device_ids}> ({\n"
          f"    ^bb0(%a: tensor<{dtype}>, %b: tensor<{dtype}>):\n"
          f"      %c = stablehlo.add %a, %b : tensor<{dtype}>\n"
          f"      stablehlo.return %c : tensor<{dtype}>\n"
          f"    }}) : (tensor<{in_shape}x{dtype}>) -> tensor<{out_shape}x{dtype}>\n"
      )

    mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<1x2048x1024xbf16>, "
        "%arg1: tensor<1x1024x10xf32>) -> "
        "(tensor<1x128x1024xbf16>, tensor<1x64x10xf32>) {\n"
        + rs("%0", "%arg1", 1, "f32", "1x1024x10", "1x64x10")
        + rs("%1", "%arg0", 2, "bf16", "1x2048x1024", "1x128x1024")
        + "    return %1, %0 : tensor<1x128x1024xbf16>, tensor<1x64x10xf32>\n"
        "  }\n"
        "}\n"
    )
    cfg = _MOD.DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({8}),
        min_bytes=64 * 1024,
        group_small_ep_collectives=True,
        layout_pin="outer",
        layout_pin_min_bytes=1024,
    )
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(mlir, config=cfg)
    self.assertEqual(stats["sc0_grouped_small_ep_rs"], 1)
    self.assertEqual(stats["layout_pinned"], 1)
    self.assertEqual(rewritten.count("@LayoutConstraint"), 2)
    _parse_and_verify(rewritten)

  def test_group_small_ep_ag_joins_token_all_gather(self):
    # Token all-gather (bf16, large) followed by the routing scores (f32) and
    # ids (i32) all-gathers, all read after the last one: one SC0 call.
    ep_rg = ", ".join(str(i) for i in range(16))

    def ag(name, arg, handle, dtype, in_shape, out_shape):
      return (
          f'    {name} = "stablehlo.all_gather"({arg}) <{{all_gather_dim = 0 : i64, '
          f"channel_handle = #stablehlo.channel_handle<handle = {handle}, type = 1>, "
          f"replica_groups = dense<[[{ep_rg}]]> : tensor<1x16xi64>, "
          "use_global_device_ids}> : "
          f"(tensor<{in_shape}x{dtype}>) -> tensor<{out_shape}x{dtype}>\n"
      )

    mlir = (
        "module @test {\n"
        "  func.func public @main(%arg0: tensor<64x1024xbf16>, "
        "%arg1: tensor<64x10xf32>, %arg2: tensor<64x10xi32>) -> "
        "(tensor<1024x1024xbf16>, tensor<1024x10xf32>, tensor<1024x10xi32>) {\n"
        + ag("%0", "%arg0", 1, "bf16", "64x1024", "1024x1024")
        + ag("%1", "%arg1", 2, "f32", "64x10", "1024x10")
        + ag("%2", "%arg2", 3, "i32", "64x10", "1024x10")
        + "    return %0, %1, %2 : tensor<1024x1024xbf16>, tensor<1024x10xf32>, "
        "tensor<1024x10xi32>\n"
        "  }\n"
        "}\n"
    )
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=self._grouping_cfg(True)
    )
    self.assertEqual(stats["sc0_grouped_small_ep_ag"], 2)
    self.assertEqual(stats["sc0_ag"], 1)
    ir, func, ctx, module = _parse_and_verify(rewritten)
    with ctx:
      funcs = _funcs_by_name(ir, func, module)
      grouped = [n for n in funcs if n.startswith("tt_sc0_ag_grp_")]
      self.assertEqual(len(grouped), 1)
      helper_ops = [op.operation for op in funcs[grouped[0]].entry_block.operations]
      self.assertEqual(
          len([op for op in helper_ops if op.name == "stablehlo.all_gather"]), 3
      )
      main_ops = [op.operation for op in funcs["main"].entry_block.operations]
      self.assertFalse(any(op.name == "stablehlo.all_gather" for op in main_ops))
      calls = [op for op in main_ops if op.name == "func.call"]
      self.assertEqual(len(calls), 1)
      self.assertEqual(len(calls[0].results), 3)

  def test_group_small_ep_rs_skips_when_large_depends_on_small(self):
    mlir = self._grouping_mlir(small_user_before_large=True)
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=self._grouping_cfg(True)
    )
    self.assertEqual(stats["sc0_grouped_small_ep_rs"], 0)
    # The large EP reduce-scatter is still pinned on its own; the small one
    # stays inline (f32, under min_bytes).
    self.assertEqual(stats["sc0_rs"], 1)
    _parse_and_verify(rewritten)

  def test_group_small_ep_rs_off_by_default(self):
    mlir = self._grouping_mlir(small_user_before_large=False)
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, config=self._grouping_cfg(False)
    )
    self.assertEqual(stats["sc0_grouped_small_ep_rs"], 0)
    self.assertEqual(stats["sc0_rs"], 1)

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
    mlir = _module(_EP_EFSDP_OPS)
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


# All 256 ranks in one group: the dense weights' FSDP axis (dp_shard = world).
_WORLD = [list(range(256))]
# One MoE layer's gradient reduce-scatters plus the EP token all-gather, at the
# 256-rank scale of the helpers above (DeepSeek-V3 671B on 512 ranks has the
# same kinds: wq_a f32[12288,896] -> f32[24,896], router f32[1835008] ->
# f32[3584], norms f32[7168] -> f32[14], wkv_a f32[7168,576] -> f32[14,576]).
_FSDP_RS_OPS = [
    # 0: a dense gradient over all ranks with 8-row shards (as wq_a's 24).
    ("rs", "tensor<2048x896xf32>", "tensor<8x896xf32>", 0, _WORLD),
    # 1: router gradient, flattened; exactly min_bytes (256 KiB) below.
    ("rs", "tensor<65536xf32>", "tensor<256xf32>", 0, _WORLD),
    # 2: a norm gradient: under min_bytes, left to XLA.
    ("rs", "tensor<1024xf32>", "tensor<4xf32>", 0, _WORLD),
    # 3: EP token-gradient reduce-scatter.
    ("rs", "tensor<1024x1024xbf16>", "tensor<64x1024xbf16>", 0, _EP_ROWS),
    # 4: expert weight gradient over expert-FSDP.
    ("rs", "tensor<1024x256xf32>", "tensor<64x256xf32>", 0, _EFSDP_ROWS),
    # 5: EP token all-gather.
    ("ag", "tensor<64x1024xbf16>", "tensor<1024x1024xbf16>", 0, _EP_ROWS),
    # 6: dense wkv_a gradient (dim x (kv_lora_rank + rope)) with 14-row shards,
    # as at 512 ranks: libtpu aborts the compile on it once pinned.
    ("rs", "tensor<3584x576xf32>", "tensor<14x576xf32>", 0, _WORLD),
]
_FSDP_RS_MESH_GROUPS = _MOD.DualScMeshGroups(
    ep_replica_groups=frozenset(frozenset(r) for r in _EP_ROWS),
    efsdp_group_size=16,
)


def _fsdp_rs_cfg(**overrides):
  """The DeepSeek-V3 bf16 recipe's pinning (+ ``fsdp_rs``) at test scale."""
  kwargs = dict(
      ep_group_size=16,
      fsdp_group_sizes=frozenset({256}),
      min_bytes=256 * 1024,
      only_bf16=False,
      pin_ag=True,
      pin_rs=False,
      pin_ep_rs=True,
      pin_efsdp_rs=True,
      pin_fsdp_rs=True,
      layout_pin="outer",
  )
  kwargs.update(overrides)
  return _MOD.DualScPinConfig(**kwargs)


def _inline_reduce_scatters(rewritten: str) -> list[str]:
  """Result types of the reduce-scatters left in ``@main``."""
  ir, func, ctx, module = _parse_and_verify(rewritten)
  with ctx:
    main = _funcs_by_name(ir, func, module)["main"]
    return [
        str(op.operation.results[0].type)
        for op in main.entry_block.operations
        if op.operation.name == "stablehlo.reduce_scatter"
    ]


class DualScFsdpRsTest(unittest.TestCase):
  """``fsdp_rs``: dense weight-gradient reduce-scatters onto SC1."""

  def test_recipe_pins_with_fsdp_rs(self):
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        _module(_FSDP_RS_OPS),
        config=_fsdp_rs_cfg(),
        mesh_groups=_FSDP_RS_MESH_GROUPS,
    )
    self.assertEqual(_routing(stats), (1, 0, 1, 3))
    self.assertEqual(stats["fsdp_rs"], 2)
    self.assertEqual(stats["fsdp_rs_skip_rows"], 1)
    self.assertEqual(stats["skipped_small_or_dtype"], 1)
    self.assertEqual(
        {i: c[:2] for i, c in _summarize_calls(rewritten).items()},
        {
            # The dense gradients: SC1, row-major at the call boundary.
            0: ("tt_sc1_rs_0", True),
            1: ("tt_sc1_rs_1", True),
            # EP stays on SC0 under the layout_pin rule (rank 2: unpinned).
            3: ("tt_sc0_rs_2", False),
            # efsdp_rs as before.
            4: ("tt_sc1_rs_3", True),
            5: ("tt_sc0_ag_4", False),
        },
    )
    # The norm gradient (under min_bytes) and the 14-row wkv_a shard are
    # still plain reduce-scatters.
    self.assertEqual(
        _inline_reduce_scatters(rewritten),
        ["tensor<4xf32>", "tensor<14x576xf32>"],
    )
    # A dense gradient XLA computes column-major cannot carry its relayout
    # into the SparseCore program: operand and result are constrained
    # row-major.
    self.assertIn(
        "operand_layouts = [dense<[0, 1]> : tensor<2xindex>], "
        "result_layouts = [dense<[1, 0]> : tensor<2xindex>]} : "
        "(tensor<2048x896xf32>) -> tensor<2048x896xf32>",
        rewritten,
    )
    self.assertIn(
        "operand_layouts = [dense<[0, 1]> : tensor<2xindex>], "
        "result_layouts = [dense<[1, 0]> : tensor<2xindex>]} : "
        "(tensor<8x896xf32>) -> tensor<8x896xf32>",
        rewritten,
    )
    # The helper holds the original op, reduction region included.
    ir, func, ctx, module = _parse_and_verify(rewritten)
    with ctx:
      helper = _funcs_by_name(ir, func, module)["tt_sc1_rs_0"]
      ops = [op.operation for op in helper.entry_block.operations]
      rs = [op for op in ops if op.name == "stablehlo.reduce_scatter"]
      self.assertEqual(len(rs), 1)
      self.assertEqual(len(rs[0].regions), 1)
      self.assertEqual(str(rs[0].results[0].type), "tensor<8x896xf32>")
      call = next(
          op.operation
          for op in _funcs_by_name(ir, func, module)["main"]
          .entry_block.operations
          if op.operation.name == "func.call"
          and ir.FlatSymbolRefAttr(op.operation.attributes["callee"]).value
          == "tt_sc1_rs_0"
      )
      attrs = ir.DictAttr(call.attributes["mhlo.frontend_attributes"])
      self.assertEqual(
          ir.StringAttr(attrs["_xla_compute_type"]).value, "sparseoffload"
      )
      self.assertEqual(
          json.loads(ir.StringAttr(attrs["backend_config"]).value),
          {"sparse_core_config": {"core_ids": [1], "core_id_mutability": False}},
      )

  def test_without_fsdp_rs_dense_gradients_stay_with_xla(self):
    # The recipe as shipped (#505): the dense gradients are not pinned, and
    # the output and stats keys are those of a config without the option.
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        _module(_FSDP_RS_OPS),
        config=_fsdp_rs_cfg(pin_fsdp_rs=False),
        mesh_groups=_FSDP_RS_MESH_GROUPS,
    )
    self.assertEqual(_routing(stats), (1, 0, 1, 1))
    self.assertNotIn("fsdp_rs", stats)
    self.assertNotIn("fsdp_rs_skip_rows", stats)
    self.assertEqual(
        _inline_reduce_scatters(rewritten),
        [
            "tensor<8x896xf32>",
            "tensor<256xf32>",
            "tensor<4xf32>",
            "tensor<14x576xf32>",
        ],
    )

  def test_fsdp_rs_alone(self):
    # Only the non-EP reduce-scatters over an FSDP group size: EP traffic, the
    # all-gather and groups of other sizes (efsdp 16 here) stay inline. The
    # row-major boundary does not depend on layout_pin.
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        _module(_FSDP_RS_OPS),
        config=_fsdp_rs_cfg(
            pin_ag=False,
            pin_ep_rs=False,
            pin_efsdp_rs=False,
            layout_pin="off",
        ),
        mesh_groups=_FSDP_RS_MESH_GROUPS,
    )
    self.assertEqual(_routing(stats), (0, 0, 0, 2))
    self.assertEqual(stats["fsdp_rs"], 2)
    self.assertEqual(
        {i: c[:2] for i, c in _summarize_calls(rewritten).items()},
        {0: ("tt_sc1_rs_0", True), 1: ("tt_sc1_rs_1", True)},
    )
    self.assertEqual(
        _inline_reduce_scatters(rewritten),
        [
            "tensor<4xf32>",
            "tensor<64x1024xbf16>",
            "tensor<64x256xf32>",
            "tensor<14x576xf32>",
        ],
    )

  def test_fsdp_rs_thresholds(self):
    # min_bytes is inclusive (the router gradient sits exactly on it), and f32
    # gradients need only_bf16=False.
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        _module(_FSDP_RS_OPS),
        config=_fsdp_rs_cfg(min_bytes=256 * 1024 + 1),
        mesh_groups=_FSDP_RS_MESH_GROUPS,
    )
    self.assertEqual(stats["fsdp_rs"], 1)
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        _module(_FSDP_RS_OPS),
        config=_fsdp_rs_cfg(only_bf16=True),
        mesh_groups=_FSDP_RS_MESH_GROUPS,
    )
    self.assertEqual(stats["fsdp_rs"], 0)
    # Size and dtype are checked first: the f32 wkv_a shard counts there.
    self.assertEqual(stats["fsdp_rs_skip_rows"], 0)
    self.assertEqual(stats["skipped_small_or_dtype"], 5)
    self.assertEqual(_routing(stats), (1, 0, 1, 0))

  def test_fsdp_rs_shard_rows_rule(self):
    # Sub-tile shard rows (not a multiple of 8) abort the libtpu compile once
    # pinned, whatever the minor dim; 8k rows pin with any minor dim, and
    # rank-1 tensors have no rows. The rule gates fsdp_rs only: efsdp_rs and
    # the generic rs pin keep their behaviour.
    ops = [
        ("rs", "tensor<3584x576xf32>", "tensor<14x576xf32>", 0, _WORLD),
        ("rs", "tensor<3584x640xf32>", "tensor<14x640xf32>", 0, _WORLD),
        ("rs", "tensor<4096x576xf32>", "tensor<16x576xf32>", 0, _WORLD),
        ("rs", "tensor<81920xf32>", "tensor<320xf32>", 0, _WORLD),
    ]
    rewritten, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        _module(ops),
        config=_fsdp_rs_cfg(),
        mesh_groups=_FSDP_RS_MESH_GROUPS,
    )
    self.assertEqual(stats["fsdp_rs"], 2)
    self.assertEqual(stats["fsdp_rs_skip_rows"], 2)
    self.assertEqual(
        {i: c[:2] for i, c in _summarize_calls(rewritten).items()},
        {2: ("tt_sc1_rs_0", True), 3: ("tt_sc1_rs_1", True)},
    )
    self.assertEqual(
        _inline_reduce_scatters(rewritten),
        ["tensor<14x576xf32>", "tensor<14x640xf32>"],
    )
    # The generic rs pin still pins everything over an FSDP group.
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        _module(ops),
        config=_fsdp_rs_cfg(pin_rs=True),
        mesh_groups=_FSDP_RS_MESH_GROUPS,
    )
    self.assertEqual(stats["sc1_rs"], 4)
    self.assertEqual(stats["fsdp_rs_skip_rows"], 0)
    # efsdp_rs pins its own group whatever the rows (efsdp = world here).
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        _module(ops),
        config=_fsdp_rs_cfg(),
        mesh_groups=_MOD.DualScMeshGroups(
            ep_replica_groups=frozenset(frozenset(r) for r in _EP_ROWS),
            efsdp_group_size=256,
        ),
    )
    self.assertEqual(stats["sc1_rs"], 4)
    self.assertEqual(stats["fsdp_rs_skip_rows"], 0)

  def test_fsdp_rs_with_size_rule_only(self):
    # No mesh groups: a group of ep_group_size is EP by size and is never
    # pinned by fsdp_rs, even if that size is also an FSDP size.
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        _module(_FSDP_RS_OPS),
        config=_fsdp_rs_cfg(
            fsdp_group_sizes=frozenset({16, 256}),
            pin_ep_rs=False,
            pin_efsdp_rs=False,
        ),
        mesh_groups=None,
    )
    self.assertEqual(stats["fsdp_rs"], 2)
    self.assertEqual(stats["sc1_rs"], 2)
    self.assertEqual(stats["sc0_rs"], 0)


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
