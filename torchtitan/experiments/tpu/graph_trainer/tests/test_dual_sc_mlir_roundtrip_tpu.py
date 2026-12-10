# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TPU round-trip test verifying torch_tpu parses MLIR printed by jaxlib.mlir."""

from absl.testing import absltest
from torch_tpu._internal.compile import tpu_torch_compile  # pytype: disable=import-error

from torchtitan.experiments.tpu.graph_trainer.mlir_passes.dual_sc_collectives import (
    DualScPinConfig,
    annotate_donated_inputs_in_mlir,
    rewrite_mlir_module,
)
from torchtitan.experiments.tpu.testing.base_device_test import (
    BaseAcceleratorDeviceTest,
)


class DualScMlirTorchTpuRoundTripTest(BaseAcceleratorDeviceTest):

  def test_torch_tpu_parses_jaxlib_rewritten_mlir(self):
    """Verifies torch_tpu.parse_mlir_text accepts jaxlib.mlir's printed IR."""
    ep_rg = ", ".join(str(i) for i in range(16))
    fsdp_rg = ", ".join(str(i) for i in range(8))
    mlir = (
        "module @roundtrip {\n"
        "  func.func public @main("
        "%arg0: tensor<64x1024xbf16> loc(#loc1), "
        "%arg1: tensor<128x1024xbf16> loc(#loc2), "
        "%arg2: tensor<1024x1024xbf16> loc(#loc3), "
        "%arg3: tensor<?x1024xbf16, #stablehlo.bounds<64, ?>> loc(#loc4)"
        ") -> ("
        "tensor<1024x1024xbf16>, "
        "tensor<1024x1024xbf16>, "
        "tensor<64x1024xbf16>, "
        "tensor<?x1024xbf16, #stablehlo.bounds<1024, ?>>"
        ") {\n"
        '    %0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
        f"replica_groups = dense<[[{ep_rg}]]> : tensor<1x16xi64>, "
        "use_global_device_ids}> : (tensor<64x1024xbf16>) -> tensor<1024x1024xbf16> loc(#loc5)\n"
        '    %1 = "stablehlo.all_gather"(%arg1) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, "
        f"replica_groups = dense<[[{fsdp_rg}]]> : tensor<1x8xi64>, "
        "use_global_device_ids}> : (tensor<128x1024xbf16>) -> tensor<1024x1024xbf16> "
        'loc(callsite("fsdp_ag" at "layer"))\n'
        '    %2 = "stablehlo.reduce_scatter"(%arg2) <{'
        "channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, "
        f"replica_groups = dense<[[{ep_rg}]]> : tensor<1x16xi64>, "
        "scatter_dimension = 0 : i64, use_global_device_ids}> ({\n"
        "    ^bb0(%a: tensor<bf16>, %b: tensor<bf16>):\n"
        "      %c = stablehlo.add %a, %b : tensor<bf16>\n"
        "      stablehlo.return %c : tensor<bf16>\n"
        "    }) : (tensor<1024x1024xbf16>) -> tensor<64x1024xbf16> loc(#loc6)\n"
        '    %3 = "stablehlo.all_gather"(%arg3) <{all_gather_dim = 0 : i64, '
        "channel_handle = #stablehlo.channel_handle<handle = 4, type = 1>, "
        f"replica_groups = dense<[[{ep_rg}]]> : tensor<1x16xi64>, "
        "use_global_device_ids}> : "
        "(tensor<?x1024xbf16, #stablehlo.bounds<64, ?>>) -> "
        "tensor<?x1024xbf16, #stablehlo.bounds<1024, ?>> loc(#loc7)\n"
        "    return %0, %1, %2, %3 : "
        "tensor<1024x1024xbf16>, tensor<1024x1024xbf16>, "
        "tensor<64x1024xbf16>, tensor<?x1024xbf16, #stablehlo.bounds<1024, ?>>\n"
        "  } loc(#loc0)\n"
        "} loc(#loc)\n"
        "#loc = loc(unknown)\n"
        '#loc0 = loc("main")\n'
        '#loc1 = loc("arg0")\n'
        '#loc2 = loc("arg1")\n'
        '#loc3 = loc("arg2")\n'
        '#loc4 = loc("arg3")\n'
        '#loc5 = loc("ep_ag")\n'
        '#loc6 = loc("ep_rs")\n'
        '#loc7 = loc("bounded_ag")\n'
    )
    cfg = DualScPinConfig(
        ep_group_size=16,
        fsdp_group_sizes=frozenset({8}),
        min_bytes=1024,
        pin_ag=True,
        pin_rs=False,
        pin_ep_rs=True,
    )
    rewritten, _da_info, stats = rewrite_mlir_module(
        mlir,
        config=cfg,
        donated_inputs=[0],
        remap_device_assignment=False,
    )
    self.assertEqual(stats["sc0_ag"], 2)
    self.assertEqual(stats["sc1_ag"], 1)
    self.assertEqual(stats["sc0_rs"], 1)
    self.assertEqual(stats["skipped_unparsed"], 0)

    # Handoff to torch_tpu's separate MLIR build must parse and serialize cleanly.
    parsed = tpu_torch_compile.parse_mlir_text(rewritten)
    reserialized = tpu_torch_compile.serialize_mlir_text(
        parsed, enable_debug_info=True
    )
    self.assertIn("tt_sc0_ag_0", reserialized)
    self.assertIn("tt_sc1_ag_1", reserialized)
    self.assertIn("tt_sc0_rs_2", reserialized)
    self.assertIn("tt_sc0_ag_3", reserialized)
    self.assertIn("jax.buffer_donor", reserialized)
    self.assertIn("sparseoffload", reserialized)
    self.assertIn("#stablehlo.bounds", reserialized)

  def test_torch_tpu_compiles_jaxlib_annotated_module(self):
    """Verifies a module rewritten by jaxlib.mlir compiles on TPU."""
    mlir = (
        "module @compile_roundtrip {\n"
        "  func.func public @main("
        "%arg0: tensor<8x8xbf16> loc(#loc1), "
        "%arg1: tensor<8x8xbf16> loc(#loc2)"
        ") -> tensor<8x8xbf16> {\n"
        "    %0 = stablehlo.add %arg0, %arg1 : tensor<8x8xbf16> loc(#loc3)\n"
        "    return %0 : tensor<8x8xbf16>\n"
        "  } loc(#loc0)\n"
        "} loc(#loc)\n"
        "#loc = loc(unknown)\n"
        '#loc0 = loc("main")\n'
        '#loc1 = loc("lhs")\n'
        '#loc2 = loc("rhs")\n'
        '#loc3 = loc("add")\n'
    )
    annotated = annotate_donated_inputs_in_mlir(mlir, [0])
    parsed = tpu_torch_compile.parse_mlir_text(annotated)
    exe = tpu_torch_compile.compile_mlir(
        parsed, fast_compile=True, argument_layouts=[]
    )
    self.assertIsNotNone(exe)


if __name__ == "__main__":
  absltest.main()
