# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for dual_sc_mlir_pass MLIR text rewriting (including debug info)."""

import importlib.util
from pathlib import Path
import sys
import unittest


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


if __name__ == "__main__":
  unittest.main()
