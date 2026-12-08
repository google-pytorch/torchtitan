# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for dual_sc_mlir_pass MLIR text rewriting (including debug info)."""

import importlib.util
import os
from pathlib import Path
import sys
import unittest
import unittest.mock


def _load_dual_sc_module():
  mod_path = (
      Path(__file__).resolve().parents[1] / "passes" / "dual_sc_mlir_pass.py"
  )
  spec = importlib.util.spec_from_file_location("dual_sc_mlir_pass", mod_path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = mod
  spec.loader.exec_module(mod)
  return mod


_MOD = _load_dual_sc_module()


class DualScMlirPassDebugInfoTest(unittest.TestCase):

  def test_annotate_donated_inputs_preserves_trailing_loc(self):
    mlir = (
        "module @test {\n"
        "  func.func public @main("
        "%arg0: tensor<8xbf16> loc(#loc1), "
        "%arg1: tensor<8xbf16> {mhlo.sharding = \"{replicated}\"} loc(#loc2), "
        "%arg2: tensor<8xbf16> loc(callsite(\"a\"(\"f.py\":1:2) at \"b\"(\"g.py\":3:4))), "
        "%arg3: tensor<8xbf16> {mhlo.layout_mode = \"default\"} loc(callsite(\"x\" at \"y\"))"
        ") -> tensor<8xbf16> {\n"
        "    return %arg0 : tensor<8xbf16>\n"
        "  } loc(#loc0)\n"
        "} loc(#loc)\n"
    )
    out = _MOD.annotate_donated_inputs_in_mlir(mlir, [0, 1, 2, 3])
    self.assertIn("%arg0: tensor<8xbf16> {jax.buffer_donor = true} loc(#loc1)", out)
    self.assertIn(
        '%arg1: tensor<8xbf16> {mhlo.sharding = "{replicated}", jax.buffer_donor = true} loc(#loc2)',
        out,
    )
    self.assertIn(
        '%arg2: tensor<8xbf16> {jax.buffer_donor = true} loc(callsite("a"("f.py":1:2) at "b"("g.py":3:4)))',
        out,
    )
    self.assertIn(
        '%arg3: tensor<8xbf16> {mhlo.layout_mode = "default", jax.buffer_donor = true} loc(callsite("x" at "y"))',
        out,
    )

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
        '#loc3 = loc("ep_ag")\n'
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
    # Call sites preserve both simple `#locN` and nested `loc(callsite(...))`.
    self.assertIn(
        "func.call @tt_sc0_ag_0(%arg0)",
        rewritten,
    )
    self.assertIn(") -> tensor<1024x1024xbf16> loc(#loc3)", rewritten)
    self.assertIn(
        ') -> tensor<1024x1024xbf16> loc(callsite("ag" at "layer"))',
        rewritten,
    )
    # Helper functions must be inserted strictly BEFORE `} loc(#loc)` and `#loc` aliases.
    helper_pos = rewritten.index("func.func private @tt_sc0_ag_0")
    main_close_pos = rewritten.index("  } loc(#loc0)")
    mod_close_pos = rewritten.index("} loc(#loc)")
    loc_alias_pos = rewritten.index("#loc = loc(unknown)")
    res_pos = rewritten.index("{-#")
    self.assertGreater(helper_pos, main_close_pos)
    self.assertLess(helper_pos, mod_close_pos)
    self.assertLess(mod_close_pos, loc_alias_pos)
    self.assertLess(loc_alias_pos, res_pos)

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
    self.assertIn("func.call @tt_sc0_rs_0(%arg0)", rewritten)
    self.assertNotIn("tt_sc1_rs", rewritten)
    # FSDP reduce_scatter stays inline and unpinned.
    self.assertIn('%1 = "stablehlo.reduce_scatter"(%arg1)', rewritten)


def _rg(groups):
  return (
      "["
      + ", ".join("[" + ", ".join(str(x) for x in g) + "]" for g in groups)
      + "]"
  )


def _sparse_mesh(world, ep):
  """`DeviceMesh.mesh.tolist()` of ("pp", "dp_replicate", "efsdp", "ep")."""
  efsdp = world // ep
  return [[[[e * ep + i for i in range(ep)] for e in range(efsdp)]]]


_SPARSE_DIMS = ("pp", "dp_replicate", "efsdp", "ep")


def _ag(name, operand, groups, in_rows, out_rows, dtype="bf16", cols=1024):
  ng, gs = len(groups), len(groups[0])
  return (
      f'    {name} = "stablehlo.all_gather"({operand}) <{{all_gather_dim = 0'
      " : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type ="
      f" 1>, replica_groups = dense<{_rg(groups)}> : tensor<{ng}x{gs}xi64>,"
      f" use_global_device_ids}}> : (tensor<{in_rows}x{cols}x{dtype}>) ->"
      f" tensor<{out_rows}x{cols}x{dtype}>\n"
  )


def _rs(name, operand, groups, in_rows, out_rows, dtype="f32", cols=10):
  ng, gs = len(groups), len(groups[0])
  return (
      f'    {name} = "stablehlo.reduce_scatter"({operand}) <{{channel_handle'
      " = #stablehlo.channel_handle<handle = 3, type = 1>, replica_groups ="
      f" dense<{_rg(groups)}> : tensor<{ng}x{gs}xi64>, scatter_dimension = 0"
      " : i64, use_global_device_ids}> ({\n"
      f"    ^bb0(%a: tensor<{dtype}>, %b: tensor<{dtype}>):\n"
      f"      %c = stablehlo.add %a, %b : tensor<{dtype}>\n"
      f"      stablehlo.return %c : tensor<{dtype}>\n"
      f"    }}) : (tensor<{in_rows}x{cols}x{dtype}>) ->"
      f" tensor<{out_rows}x{cols}x{dtype}>\n"
  )


def _module(body):
  return (
      "module @test {\n"
      "  func.func public @main(%arg0: tensor<64x1024xbf16>,"
      " %arg1: tensor<64x1024xbf16>, %arg2: tensor<65536x10xf32>) {\n"
      + body
      + "    return\n  }\n}\n"
  )


class DualScMeshGroupMatchTest(unittest.TestCase):
  """EP 16 on 256 ranks: the EP and expert-FSDP groups both have 16 ranks."""

  def setUp(self):
    self.world, self.ep = 256, 16
    mesh = _sparse_mesh(self.world, self.ep)
    self.ep_groups = _MOD.mesh_axis_groups(mesh, _SPARSE_DIMS, "ep")
    self.efsdp_groups = _MOD.mesh_axis_groups(mesh, _SPARSE_DIMS, "efsdp")
    self.mlir = _module(
        _ag("%0", "%arg0", self.ep_groups, 64, 1024)
        + _ag("%1", "%arg1", self.efsdp_groups, 64, 1024)
    )

  def test_mesh_axis_groups(self):
    self.assertEqual(len(self.ep_groups), 16)
    self.assertEqual(self.ep_groups[0], tuple(range(16)))
    self.assertEqual(self.ep_groups[1], tuple(range(16, 32)))
    self.assertEqual(self.efsdp_groups[0], tuple(range(0, 256, 16)))
    self.assertEqual(self.efsdp_groups[3], tuple(range(3, 256, 16)))
    with self.assertRaises(ValueError):
      _MOD.mesh_axis_groups(self.ep_groups, _SPARSE_DIMS, "ep")

  def test_size_match_pins_both_axes_to_sc0(self):
    # The default size rule cannot tell EP from efsdp here.
    cfg = _MOD.DualScPinConfig(min_bytes=1024, pin_rs=False)
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(self.mlir, cfg)
    self.assertEqual(stats["sc0_ag"], 2)
    self.assertEqual(stats["sc1_ag"], 0)

  def test_mesh_match_separates_ep_and_efsdp(self):
    cfg = _MOD.DualScPinConfig(min_bytes=1024, pin_rs=False, group_match="mesh")
    table = _MOD.build_group_core_map(
        [self.ep_groups], [self.efsdp_groups], list(range(self.world))
    )
    out, stats = _MOD.rewrite_mlir_dual_sc_collectives(self.mlir, cfg, table)
    self.assertEqual(stats["sc0_ag"], 1)
    self.assertEqual(stats["sc1_ag"], 1)
    self.assertIn("func.call @tt_sc0_ag_0(%arg0)", out)
    self.assertIn("func.call @tt_sc1_ag_1(%arg1)", out)

  def test_mesh_match_uses_partition_ids_and_ignores_row_order(self):
    # Ranks sit at permuted MLIR partition ids; groups are written in those
    # ids with rows / members in arbitrary order.
    perm = [(r * 37) % self.world for r in range(self.world)]  # bijection
    ep_q = [tuple(reversed([perm[r] for r in g])) for g in self.ep_groups]
    efsdp_q = [tuple(perm[r] for r in g) for g in self.efsdp_groups]
    mlir = _module(
        _ag("%0", "%arg0", list(reversed(ep_q)), 64, 1024)
        + _ag("%1", "%arg1", efsdp_q, 64, 1024)
    )
    cfg = _MOD.DualScPinConfig(min_bytes=1024, pin_rs=False, group_match="mesh")
    table = _MOD.build_group_core_map(
        [self.ep_groups], [self.efsdp_groups], perm
    )
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(mlir, cfg, table)
    self.assertEqual((stats["sc0_ag"], stats["sc1_ag"]), (1, 1))

  def test_mesh_match_without_table_pins_nothing(self):
    cfg = _MOD.DualScPinConfig(min_bytes=1024, pin_rs=False, group_match="mesh")
    out, stats = _MOD.rewrite_mlir_dual_sc_collectives(self.mlir, cfg, None)
    self.assertEqual(stats["sc0_ag"] + stats["sc1_ag"], 0)
    self.assertEqual(stats["skipped_unmatched_group"], 2)
    self.assertEqual(out, self.mlir)

  def test_sc0_wins_when_axes_have_identical_groups(self):
    table = _MOD.build_group_core_map(
        [self.ep_groups], [self.ep_groups, self.efsdp_groups], range(256)
    )
    self.assertEqual(sorted(table.values()), [0, 1])

  def test_small_ep_rs_limit_covers_routing_score_rs(self):
    # Router-score gradient RS at 128 chips: f32[65536,10] -> f32[4096,10]
    # (2.6 MB, above the 256 KiB default limit).
    mlir = _module(_rs("%0", "%arg2", self.ep_groups, 65536, 4096))
    table = _MOD.build_group_core_map(
        [self.ep_groups], [self.efsdp_groups], list(range(self.world))
    )
    base = dict(pin_rs=False, offload_small_ep_rs=True, group_match="mesh")
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir, _MOD.DualScPinConfig(**base), table
    )
    self.assertEqual(stats["sc_small_ep_rs"], 0)
    out, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir,
        _MOD.DualScPinConfig(**base, small_ep_rs_max_bytes=8 << 20),
        table,
    )
    self.assertEqual(stats["sc_small_ep_rs"], 1)
    self.assertIn("func.call @tt_sc_sm_ep_rs_0(%arg2)", out)
    self.assertIn('\\"core_id_mutability\\": true', out)
    # The same RS over the efsdp groups is not an EP RS.
    mlir_efsdp = _module(_rs("%0", "%arg2", self.efsdp_groups, 65536, 4096))
    _, stats = _MOD.rewrite_mlir_dual_sc_collectives(
        mlir_efsdp,
        _MOD.DualScPinConfig(**base, small_ep_rs_max_bytes=8 << 20),
        table,
    )
    self.assertEqual(stats["sc_small_ep_rs"], 0)


class DualScConfigFromEnvTest(unittest.TestCase):

  def _from_env(self, env):
    with unittest.mock.patch.dict(os.environ, env, clear=False):
      return _MOD.DualScPinConfig.from_env()

  def test_defaults_unchanged(self):
    keys = (
        "TT_DUAL_SC_GROUP_MATCH",
        "TT_DUAL_SC_EP_AXES",
        "TT_DUAL_SC_FSDP_AXES",
        "TT_DUAL_SC_SMALL_EP_RS_MAX_BYTES",
        "TT_DUAL_SC_MIN_BYTES",
    )
    with unittest.mock.patch.dict(os.environ, {}, clear=False):
      for k in keys:
        os.environ.pop(k, None)
      cfg = _MOD.DualScPinConfig.from_env()
    self.assertEqual(cfg.group_match, "size")
    self.assertEqual(cfg.ep_axes, ("ep",))
    self.assertEqual(cfg.fsdp_axes, ("efsdp", "dp_shard"))
    self.assertIsNone(cfg.small_ep_rs_max_bytes)
    self.assertEqual(cfg.small_ep_rs_limit, cfg.min_bytes)

  def test_new_knobs(self):
    cfg = self._from_env({
        "TT_DUAL_SC_GROUP_MATCH": "MESH",
        "TT_DUAL_SC_FSDP_AXES": "efsdp",
        "TT_DUAL_SC_SMALL_EP_RS_MAX_BYTES": "8388608",
    })
    self.assertEqual(cfg.group_match, "mesh")
    self.assertEqual(cfg.fsdp_axes, ("efsdp",))
    self.assertEqual(cfg.small_ep_rs_limit, 8388608)
    with self.assertRaises(ValueError):
      self._from_env({"TT_DUAL_SC_GROUP_MATCH": "axis"})


if __name__ == "__main__":
  unittest.main()
