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
import unittest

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
      pin_ops = ("ag", "ep_rs")
      offload_small_ep_rs = True

    pin_cfg = _MOD.DualScPinConfig.from_config(_FakeConfig())
    self.assertEqual(pin_cfg.ep_group_size, 16)
    self.assertEqual(pin_cfg.fsdp_group_sizes, frozenset({64, 1024}))
    self.assertEqual(pin_cfg.min_bytes, 1048576)
    self.assertFalse(pin_cfg.only_bf16)
    self.assertTrue(pin_cfg.pin_ag)
    self.assertFalse(pin_cfg.pin_rs)
    self.assertTrue(pin_cfg.pin_ep_rs)
    self.assertTrue(pin_cfg.offload_small_ep_rs)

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


if __name__ == "__main__":
  unittest.main()
