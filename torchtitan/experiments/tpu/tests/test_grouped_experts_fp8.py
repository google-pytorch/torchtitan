"""CPU tests for the configuration checks of FP8 grouped experts."""

from unittest import mock

from absl.testing import absltest
import torch
import spmd_types as spmd
from torchtitan.experiments.tpu.components.grouped_experts import TpuGroupedExperts
from torchtitan.models.common.decoder_sharding import dense_param_placement
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.models.common.moe.sharding import expert_param_placement_sparse
from torchtitan.models.base.sharding import ShardingConfig


def _fp8_experts_config(**overrides) -> TpuGroupedExperts.Config:
  return TpuGroupedExperts.Config(
      dim=256,
      hidden_dim=256,
      num_experts=4,
      use_pallas_grouped_mm=True,
      use_fp8_grouped_mm=True,
      **overrides,
  )


class TpuGroupedExpertsFp8ConfigTest(absltest.TestCase):

  def test_fp8_path_passes_row_scale_to_the_swiglu_op(self):
    # scale_before_down_proj: the routing weights reach the fused SwiGLU + W2
    # op, padded with zeros like the rows.
    experts = TpuGroupedExperts(_fp8_experts_config())
    seen = {}

    def fake_fp8_forward(x, w1, w2, w3, sizes, row_scale_R=None):
      del w1, w2, w3, sizes
      seen["row_scale"] = row_scale_R
      return torch.zeros(x.shape[0], 256, dtype=torch.bfloat16)

    x = torch.randn(300, 256, dtype=torch.bfloat16)
    sizes = torch.tensor([100, 0, 150, 50], dtype=torch.int32)
    scale = torch.rand(300)
    with mock.patch.object(
        experts, "_fp8_experts_forward", side_effect=fake_fp8_forward
    ):
      out = experts(x, sizes, row_scale_R=scale)
    self.assertEqual(out.shape, (300, 256))
    self.assertEqual(seen["row_scale"].shape, (1024,))
    torch.testing.assert_close(seen["row_scale"][:300], scale, rtol=0, atol=0)
    self.assertEqual(seen["row_scale"][300:].abs().max().item(), 0.0)

  def test_fp8_requires_silu(self):
    # The fused SwiGLU + W2 op always computes silu(gate) * up.
    with self.assertRaisesRegex(ValueError, "silu"):
      TpuGroupedExperts(_fp8_experts_config(activation="gelu_tanh"))

  def test_fp8_path_accepts_ep(self):
    # The FP8 kernels skip rows past the routed count, and its backward
    # computes no scale over them, so EP's stale receive-buffer tail is safe.
    experts = TpuGroupedExperts(_fp8_experts_config())

    class ParallelDimsWithEp:

      @staticmethod
      def get_optional_mesh(name):
        return object() if name == "ep" else None

    with mock.patch.object(GroupedExperts, "_parallelize") as parent:
      experts._parallelize(ParallelDimsWithEp())
    parent.assert_called_once()

  def test_prequantized_gathers_accept_ep(self):
    # The scan gathers EP-local experts over expert-FSDP only.
    experts = TpuGroupedExperts(
        _fp8_experts_config(
            use_kernel_native_weight_layout=True,
            fp8_gather_quantized_weights=True,
        )
    )

    class ParallelDimsWithEp:

      @staticmethod
      def get_optional_mesh(name):
        return object() if name == "ep" else None

    with mock.patch.object(GroupedExperts, "_parallelize") as parent:
      experts._parallelize(ParallelDimsWithEp())
    parent.assert_called_once()

  def test_prequantized_placeholders_follow_the_weights_mesh_family(self):
    # EP-sharded (sparse-family) weights give the placeholders a replicated
    # sparse-family placement, so they distribute on the same mesh.
    experts = TpuGroupedExperts(
        _fp8_experts_config(
            use_kernel_native_weight_layout=True,
            fp8_gather_quantized_weights=True,
        )
    )
    weight = expert_param_placement_sparse()
    config = experts._with_prequantized_placements(
        ShardingConfig(
            state_shardings={n: weight for n in ("w1_EDF", "w2_EFD", "w3_EDF")}
        )
    )
    for name in ("fp8_w13_q", "fp8_w13_scale", "fp8_w2_q", "fp8_w2_scale"):
      placement = config.state_shardings[name]
      self.assertEqual(list(placement.local_type), list(weight.local_type))
      self.assertTrue(
          all(t == spmd.R for t in placement.local_type.values()), name
      )

  def test_fp8_rows_are_padded_to_the_fp8_m_tiles(self):
    # The BF16 tiles of qwen3_moe_235b_scan align rows to 512, but the FP8
    # W1/W3 dWeight GEMM's default M tile is 1024: 512 rows must reach the
    # FP8 kernels as 1024. The 512 zero rows stay outside every group (the
    # kernels skip rows past the routed count), so the counts are unchanged.
    experts = TpuGroupedExperts(
        _fp8_experts_config(
            pallas_grouped_mm_tile_m=256,
            pallas_grouped_mm_tgmm_tiling=(512, 2048, 0),
        )
    )
    self.assertEqual(experts.fp8_w13_tilings[2][0], 1024)
    seen = {}

    def fake_fp8_forward(x, w1, w2, w3, sizes, row_scale_R=None):
      del w1, w2, w3, row_scale_R
      seen["rows"], seen["sizes"] = x.shape[0], sizes.tolist()
      seen["tail"] = x[512:].float().abs().max().item()
      return torch.zeros(x.shape[0], 256, dtype=torch.bfloat16)

    x = torch.randn(512, 256, dtype=torch.bfloat16)
    sizes = torch.full((4,), 128, dtype=torch.int32)
    with mock.patch.object(
        experts, "_fp8_experts_forward", side_effect=fake_fp8_forward
    ):
      out = experts(x, sizes)
    self.assertEqual(out.shape, (512, 256))
    self.assertEqual(seen["rows"], 1024)
    self.assertEqual(seen["sizes"], [128, 128, 128, 128])
    self.assertEqual(seen["tail"], 0.0)

  def test_prequantized_placeholders_get_a_placement(self):
    # `Module._distribute_states` raises for any buffer without a placement,
    # so the empty FP8 placeholders must get one next to the weights'.
    experts = TpuGroupedExperts(
        _fp8_experts_config(
            use_kernel_native_weight_layout=True,
            fp8_gather_quantized_weights=True,
        )
    )
    weight = dense_param_placement(tp=spmd.R)
    experts._sharding_config = ShardingConfig(
        state_shardings={n: weight for n in ("w1_EFD", "w2_EDF", "w3_EFD")}
    )
    seen = {}

    def fake_distribute(module, parallelism_context):
      del parallelism_context
      seen["states"] = dict(module._sharding_config.state_shardings)

    with mock.patch.object(
        GroupedExperts, "_distribute_states", fake_distribute
    ):
      experts._distribute_states(None)
    buffers = [name for name, _ in experts.named_buffers(recurse=False)]
    self.assertCountEqual(
        buffers, ["fp8_w13_q", "fp8_w13_scale", "fp8_w2_q", "fp8_w2_scale"]
    )
    for name in buffers + [n for n, _ in experts.named_parameters()]:
      self.assertIn(name, seen["states"])
    self.assertEqual(seen["states"]["fp8_w13_q"], weight)

  def test_in_kernel_lhs_quant_is_opt_in(self):
    # GMM v2 in-kernel quantization needs an FP8 x FP8 MXU (v7x), so turning
    # on FP8 experts alone must work on earlier TPUs too.
    self.assertFalse(_fp8_experts_config().fp8_w13_fused_lhs_quant)
    self.assertFalse(_fp8_experts_config().fp8_use_gmm_v2)

  def test_fp8_use_gmm_v2_config_and_keeps_bf16_guard(self):
    # `fp8_use_gmm_v2` enables Tokamax gmm_v2/tgmm_v2 for FP8 experts with
    # (0, 0, 0) auto-tilings (only 32-row sublane floor, no 1024-row padding),
    # while BF16 `use_gmm_v2` remains mutually exclusive with FP8 experts.
    auto = ((0, 0, 0), (0, 0, 0), (0, 0, 0))
    experts = TpuGroupedExperts(
        _fp8_experts_config(
            fp8_use_gmm_v2=True,
            fp8_w13_tilings=auto,
            fp8_w2_tilings=auto,
        )
    )
    self.assertTrue(experts.fp8_use_gmm_v2)
    seen = {}

    def fake_fp8_forward(x, w1, w2, w3, sizes, row_scale_R=None):
      del w1, w2, w3, sizes, row_scale_R
      seen["rows"] = x.shape[0]
      return torch.zeros(x.shape[0], 256, dtype=torch.bfloat16)

    with mock.patch.object(
        experts, "_fp8_experts_forward", side_effect=fake_fp8_forward
    ):
      experts(
          torch.randn(512, 256, dtype=torch.bfloat16),
          torch.full((4,), 128, dtype=torch.int32),
      )
    self.assertEqual(seen["rows"], 512)
    with self.assertRaisesRegex(ValueError, "use_gmm_v2"):
      TpuGroupedExperts(_fp8_experts_config(use_gmm_v2=True))
    with self.assertRaisesRegex(ValueError, "fp8_use_gmm_v2"):
      TpuGroupedExperts(
          TpuGroupedExperts.Config(
              dim=256,
              hidden_dim=128,
              num_experts=4,
              use_pallas_grouped_mm=True,
              use_fp8_grouped_mm=False,
              fp8_use_gmm_v2=True,
          )
      )

  def test_quantize_token_all_gather_config_and_pre_lhs_padding(self):
    from dataclasses import dataclass
    from torchtitan.experiments.tpu.components.expert_parallel import (
        use_expert_parallel,
    )
    from torchtitan.experiments.tpu.components.token_dispatcher import (
        TpuAllToAllTokenDispatcher,
        TpuRoutedExperts,
    )
    from torchtitan.models.base.module import Module

    @dataclass(kw_only=True)
    class _ToyModelCfg(Module.Config):
      routed: TpuRoutedExperts.Config

    # FP8 experts + quantize_token_all_gather=True succeeds.
    fp8_model = _ToyModelCfg(
        routed=TpuRoutedExperts.Config(
            inner_experts=_fp8_experts_config(),
            token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                num_experts=4, top_k=2
            ),
        )
    )
    use_expert_parallel(
        fp8_model, ep_degree=2, quantize_token_all_gather=True
    )
    self.assertTrue(
        fp8_model.routed.token_dispatcher.ep_quantize_token_all_gather
    )

    # BF16 experts + quantize_token_all_gather=True raises ValueError.
    bf16_model = _ToyModelCfg(
        routed=TpuRoutedExperts.Config(
            inner_experts=TpuGroupedExperts.Config(
                dim=256,
                hidden_dim=128,
                num_experts=4,
                use_pallas_grouped_mm=True,
                use_fp8_grouped_mm=False,
            ),
            token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                num_experts=4, top_k=2
            ),
        )
    )
    with self.assertRaisesRegex(ValueError, "use_fp8_grouped_mm"):
      use_expert_parallel(
          bf16_model, ep_degree=2, quantize_token_all_gather=True
      )

    # Pre-quantized LHS pads lhs_q_RD and lhs_scale_R alongside x_RD, and
    # the rows stay float8_e4m3fn (zero pad rows) on their way to the GEMM.
    experts = TpuGroupedExperts(_fp8_experts_config())
    seen = {}

    def fake_fp8_forward(
        x, w1, w2, w3, sizes, row_scale_R=None, lhs_q_RD=None, lhs_scale_R=None
    ):
      del w1, w2, w3, sizes, row_scale_R
      seen["x_rows"] = x.shape[0]
      seen["lhs_q"] = lhs_q_RD
      seen["lhs_q_shape"] = tuple(lhs_q_RD.shape)
      seen["lhs_scale_shape"] = tuple(lhs_scale_R.shape)
      return torch.zeros(x.shape[0], 256, dtype=torch.bfloat16)

    x = torch.randn(512, 256, dtype=torch.bfloat16)
    lhs_q = torch.randn(512, 256).to(torch.float8_e4m3fn)
    lhs_scale = torch.ones(512, 1, dtype=torch.float32)
    sizes = torch.full((4,), 128, dtype=torch.int32)
    with mock.patch.object(
        experts, "_fp8_experts_forward", side_effect=fake_fp8_forward
    ):
      out = experts(x, sizes, lhs_q_RD=lhs_q, lhs_scale_R=lhs_scale)
    self.assertEqual(out.shape, (512, 256))
    self.assertEqual(seen["x_rows"], 1024)
    self.assertEqual(seen["lhs_q_shape"], (1024, 256))
    self.assertEqual(seen["lhs_scale_shape"], (1024, 1))
    self.assertEqual(seen["lhs_q"].dtype, torch.float8_e4m3fn)
    self.assertTrue(
        torch.equal(
            seen["lhs_q"][:512].view(torch.uint8), lhs_q.view(torch.uint8)
        )
    )
    self.assertTrue(bool((seen["lhs_q"][512:].view(torch.uint8) == 0).all()))

  def test_quantize_token_all_gather_warns_about_fused_lhs_quant(self):
    from dataclasses import dataclass
    from torchtitan.experiments.tpu.components import expert_parallel
    from torchtitan.experiments.tpu.components.token_dispatcher import (
        TpuAllToAllTokenDispatcher,
        TpuRoutedExperts,
    )
    from torchtitan.models.base.module import Module

    @dataclass(kw_only=True)
    class _ToyModelCfg(Module.Config):
      layers: list

    def model(fused_lhs_quant):
      return _ToyModelCfg(
          layers=[
              TpuRoutedExperts.Config(
                  inner_experts=_fp8_experts_config(
                      fp8_w13_fused_lhs_quant=fused_lhs_quant
                  ),
                  token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                      num_experts=4, top_k=2
                  ),
              )
              for _ in range(3)
          ]
      )

    # With fp8_w13_fused_lhs_quant the pre-quantized rows replace the
    # in-kernel quantization: one warning for the whole model, no error.
    with mock.patch.object(expert_parallel.logger, "warning") as warning:
      cfg = model(fused_lhs_quant=True)
      expert_parallel.use_expert_parallel(
          cfg, ep_degree=2, quantize_token_all_gather=True
      )
    self.assertEqual(warning.call_count, 1)
    self.assertIn("fp8_w13_fused_lhs_quant", warning.call_args[0][0])
    self.assertIn("512", warning.call_args[0][0])
    for routed in cfg.layers:
      self.assertTrue(routed.token_dispatcher.ep_quantize_token_all_gather)
      self.assertTrue(routed.inner_experts.fp8_w13_fused_lhs_quant)

    # Neither the flag alone nor fused_lhs_quant alone warns.
    for fused_lhs_quant, quantize in ((False, True), (True, False)):
      with mock.patch.object(expert_parallel.logger, "warning") as warning:
        expert_parallel.use_expert_parallel(
            model(fused_lhs_quant=fused_lhs_quant),
            ep_degree=2,
            quantize_token_all_gather=quantize,
        )
      warning.assert_not_called()

  def test_quantize_token_all_gather_with_non_roe_transport_raises_at_build(self):
    from dataclasses import dataclass
    from torchtitan.experiments.tpu.components.expert_parallel import (
        use_expert_parallel,
    )
    from torchtitan.experiments.tpu.components.token_dispatcher import (
        TpuAllToAllTokenDispatcher,
        TpuRoutedExperts,
    )
    from torchtitan.models.base.module import Module

    @dataclass(kw_only=True)
    class _ToyModelCfg(Module.Config):
      routed: TpuRoutedExperts.Config

    for transport in ("all_to_all", "ragged_all_to_all"):
      cfg = _ToyModelCfg(
          routed=TpuRoutedExperts.Config(
              inner_experts=_fp8_experts_config(),
              token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                  num_experts=4, top_k=2
              ),
          )
      )
      use_expert_parallel(
          cfg,
          ep_degree=2,
          ep_transport=transport,
          quantize_token_all_gather=True,
      )
      with self.assertRaisesRegex(ValueError, "Ring-of-Experts token"):
        cfg.routed.token_dispatcher.build()

  def test_v2_tile_info_warns_on_invalid_explicit_tile_and_accepts_valid(self):
    from torchtitan.experiments.tpu.kernels import fp8_expert_segment_matmul as fp8

    # Auto-tiling (tm <= 0) returns None silently without warning.
    with mock.patch.object(fp8.logger, "warning") as warning:
      self.assertIsNone(fp8._v2_tile_info((0, 0, 0), 512, 1024, 1024))
    warning.assert_not_called()

    # Valid explicit tile returns double-buffered TileSizes without warning.
    with mock.patch.object(fp8.logger, "warning") as warning:
      info = fp8._v2_tile_info((256, 512, 512), 512, 1024, 1024)
    warning.assert_not_called()
    self.assertIsNotNone(info)
    self.assertEqual((info.tile_m, info.tile_k, info.tile_n), (256, 512, 512))
    self.assertEqual(info.bucket_base, 128)
    self.assertEqual(info.lhs_buffer_count, 2)
    self.assertEqual(info.rhs_buffer_count, 2)

    # Valid sub-128 multiple of 32 (size_lhs_sublane=32) is accepted too.
    with mock.patch.object(fp8.logger, "warning") as warning:
      info_64 = fp8._v2_tile_info((64, 512, 512), 512, 1024, 1024)
    warning.assert_not_called()
    self.assertIsNotNone(info_64)
    self.assertEqual(info_64.bucket_base, 64)

    # Bad explicit tile (tm > m_rows, non-32-multiple tm <= 128, or
    # non-128-multiple tk) warns with shape.
    for bad_tiling in (
        (512, 512, 512),
        (16, 256, 256),
        (48, 256, 256),
        (128, 100, 256),
    ):
      with mock.patch.object(fp8.logger, "warning") as warning:
        self.assertIsNone(fp8._v2_tile_info(bad_tiling, 256, 1024, 1024))
      self.assertEqual(warning.call_count, 1)
      rendered = warning.call_args[0][0] % warning.call_args[0][1:]
      self.assertIn(str(bad_tiling), rendered)
      self.assertIn("M=256", rendered)
      self.assertIn("K=1024", rendered)
      self.assertIn("N=1024", rendered)

  def test_pre_lhs_routes_use_gmm_v2_flag_and_traces_v2_with_per_row_scale(self):
    import jax
    import jax.numpy as jnp
    from torchtitan.experiments.tpu.kernels import fp8_expert_segment_matmul as fp8

    m, g, k, n = 256, 4, 256, 256
    x = torch.zeros(m, k, dtype=torch.bfloat16)
    x_q = torch.zeros(m, k, dtype=torch.float8_e4m3fn)
    x_scale = torch.ones(m, dtype=torch.float32)
    w1 = torch.zeros(g, k, n, dtype=torch.bfloat16)
    w3 = torch.zeros(g, k, n, dtype=torch.bfloat16)
    w13_q = torch.zeros(g, k, 2 * n, dtype=torch.float8_e4m3fn)
    w13_scale = torch.ones(1, 2 * n, dtype=torch.float32)
    sizes = torch.tensor([64, 64, 64, 64], dtype=torch.int32)
    dummy = torch.zeros(m, 2 * n, dtype=torch.bfloat16)

    seen_pre = {}
    with mock.patch.object(
        fp8,
        "_fp8_paired_lhs_pre_fwd",
        side_effect=lambda *args: (seen_pre.setdefault("args", args), dummy)[1],
    ):
      fp8.fp8_paired_segment_matmul_pallas_2d(
          x,
          w1,
          w3,
          sizes,
          split=False,
          rhs_q=w13_q,
          rhs_scale=w13_scale,
          lhs_q=x_q,
          lhs_scale=x_scale,
          use_gmm_v2=True,
      )
    self.assertEqual(seen_pre["args"][-1], 1)

    seen_raw = {}
    with mock.patch.object(
        fp8,
        "_fp8_paired_lhs_fwd",
        side_effect=lambda *args: (
            seen_raw.setdefault("args", args),
            (dummy, None, None),
        )[1],
    ):
      fp8.fp8_paired_segment_matmul_pallas_2d(
          x,
          w1,
          w3,
          sizes,
          split=False,
          lhs_q=x_q,
          lhs_scale=x_scale,
          use_gmm_v2=True,
      )
    self.assertEqual(seen_raw["args"][-1], 1)

    # Trace gmm_v2 / tgmm_v2 under an abstract TPU7x mesh with per-row
    # lhs_scale [M, 1] and double-buffered explicit tiles (requires tokamax
    # dev20261209+).
    device = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    )
    with jax.sharding.use_abstract_mesh(
        jax.sharding.AbstractMesh((), (), abstract_device=device)
    ):
      out_s, _, _ = jax.eval_shape(
          lambda lq, ls, a, b, gs: fp8.paired_gmm_fwd_pre_lhs(
              lq, ls, a, b, gs, (128, 256, 256), jnp.bfloat16, use_gmm_v2=True
          ),
          jax.ShapeDtypeStruct((m, k), fp8.FWD_DTYPE),
          jax.ShapeDtypeStruct((m,), jnp.float32),
          jax.ShapeDtypeStruct((g, k, n), jnp.bfloat16),
          jax.ShapeDtypeStruct((g, k, n), jnp.bfloat16),
          jax.ShapeDtypeStruct((g,), jnp.int32),
      )
      self.assertEqual(out_s.shape, (m, 2 * n))
      dlhs_s, drhs_s = jax.eval_shape(
          lambda dy, lq, ls, rq, rs, gs: fp8.fp8_gmm_bwd_quantized(
              dy,
              lq,
              ls,
              rq,
              rs,
              gs,
              (128, 256, 256),
              (128, 256, 256),
              jnp.bfloat16,
              use_gmm_v2=True,
          ),
          jax.ShapeDtypeStruct((m, 2 * n), jnp.bfloat16),
          jax.ShapeDtypeStruct((m, k), fp8.FWD_DTYPE),
          jax.ShapeDtypeStruct((m, 1), jnp.float32),
          jax.ShapeDtypeStruct((g, k, 2 * n), fp8.FWD_DTYPE),
          jax.ShapeDtypeStruct((1, 2 * n), jnp.float32),
          jax.ShapeDtypeStruct((g,), jnp.int32),
      )
      self.assertEqual(dlhs_s.shape, (m, k))
      self.assertEqual(drhs_s.shape, (g, k, 2 * n))


if __name__ == "__main__":
  absltest.main()
