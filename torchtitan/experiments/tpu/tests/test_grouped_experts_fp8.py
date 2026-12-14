"""CPU tests for the configuration checks of FP8 grouped experts."""

from unittest import mock

from absl.testing import absltest
import torch
import spmd_types as spmd
from torchtitan.experiments.tpu.components.grouped_experts import TpuGroupedExperts
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.models.common.moe_sharding import DP_REPLICATE
from torchtitan.models.common.moe_sharding import EFSDP
from torchtitan.models.common.moe_sharding import EP
from torchtitan.models.common.moe_sharding import expert_param_placement_dense
from torchtitan.models.common.moe_sharding import expert_param_placement_sparse
from torchtitan.protocols.sharding import ShardingConfig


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

    with mock.patch.object(GroupedExperts, "parallelize") as parent:
      experts.parallelize(ParallelDimsWithEp())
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

    with mock.patch.object(GroupedExperts, "parallelize") as parent:
      experts.parallelize(ParallelDimsWithEp())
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
    weight = expert_param_placement_dense(tp_placement=spmd.R)
    experts._sharding_config = ShardingConfig(
        state_shardings={n: weight for n in ("w1_EFD", "w2_EDF", "w3_EFD")}
    )
    seen = {}

    def fake_distribute(module, parallel_dims):
      del parallel_dims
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

  def test_fp8_fused_w13_config_prequant_and_state_dict_roundtrip(self):
    # `use_fused_w13=True` is allowed with `use_fp8_grouped_mm=True`, exposes
    # single-param `fp8_w13: ("w13_ED2F",)` prequantization, and round-trips
    # canonical `w1_EFD`/`w3_EFD`/`w2_EDF` state dicts cleanly.
    cfg = _fp8_experts_config(
        use_kernel_native_weight_layout=True,
        use_fused_w13=True,
        fp8_gather_quantized_weights=True,
        fp8_use_gmm_v2=True,
    )
    experts = TpuGroupedExperts(cfg)
    self.assertTrue(experts.use_fused_w13)
    self.assertTrue(hasattr(experts, "w13_ED2F"))
    self.assertFalse(hasattr(experts, "w1_EDF"))
    self.assertEqual(
        experts.scan_prequantize_groups(),
        {"fp8_w13": ("w13_ED2F",), "fp8_w2": ("w2_EFD",)},
    )
    with torch.no_grad():
      experts.w13_ED2F.copy_(torch.randn_like(experts.w13_ED2F))
      experts.w2_EFD.copy_(torch.randn_like(experts.w2_EFD))

    # Save canonical state dict and verify load back into both fused and paired.
    sd = experts.state_dict()
    self.assertEqual(set(sd.keys()), {"w1_EFD", "w2_EDF", "w3_EFD"})

    reloaded = TpuGroupedExperts(cfg)
    reloaded.load_state_dict(sd)
    torch.testing.assert_close(reloaded.w13_ED2F, experts.w13_ED2F)
    torch.testing.assert_close(reloaded.w2_EFD, experts.w2_EFD)

    paired = TpuGroupedExperts(
        _fp8_experts_config(
            use_kernel_native_weight_layout=True,
            use_fused_w13=False,
            fp8_gather_quantized_weights=True,
            fp8_use_gmm_v2=True,
        )
    )
    paired.load_state_dict(sd)
    torch.testing.assert_close(
        torch.cat([paired.w1_EDF, paired.w3_EDF], dim=-1), experts.w13_ED2F
    )
    torch.testing.assert_close(paired.w2_EFD, experts.w2_EFD)

    # Optimizer state keyed on live fused parameters round-trips cleanly.
    opt = torch.optim.AdamW(experts.parameters(), lr=1e-3)
    (experts.w13_ED2F.sum() + experts.w2_EFD.sum()).backward()
    opt.step()
    opt_sd = opt.state_dict()
    opt2 = torch.optim.AdamW(reloaded.parameters(), lr=1e-3)
    opt2.load_state_dict(opt_sd)
    self.assertEqual(len(opt2.state), 2)

    # Sharding config maps w1_EFD/w3_EFD -> w13_ED2F + replicated FP8 buffers.
    sparse_weight = expert_param_placement_sparse()
    experts._sharding_config = ShardingConfig(
        state_shardings={
            n: sparse_weight for n in ("w1_EFD", "w2_EDF", "w3_EFD")
        }
    )
    seen = {}

    def fake_distribute(module, parallel_dims):
      del parallel_dims
      seen["states"] = dict(module._sharding_config.state_shardings)

    with mock.patch.object(
        GroupedExperts, "_distribute_states", fake_distribute
    ):
      experts._distribute_states(None)
    self.assertIn("w13_ED2F", seen["states"])
    self.assertIn("w2_EFD", seen["states"])
    self.assertNotIn("w1_EDF", seen["states"])
    self.assertNotIn("w3_EDF", seen["states"])
    expected_buf = spmd.SpmdType(
        {DP_REPLICATE: spmd.R, EFSDP: spmd.R, EP: spmd.R}
    )
    for key in ("fp8_w13_q", "fp8_w13_scale", "fp8_w2_q", "fp8_w2_scale"):
      self.assertEqual(seen["states"][key], expected_buf)

  def test_quantize_token_all_gather_config_and_pre_lhs_padding(self):
    from dataclasses import dataclass
    from torchtitan.experiments.tpu.components.expert_parallel import (
        use_expert_parallel,
    )
    from torchtitan.experiments.tpu.components.token_dispatcher import (
        TpuAllToAllTokenDispatcher,
        TpuRoutedExperts,
    )
    from torchtitan.protocols.module import Module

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

    # Pre-quantized LHS pads lhs_q_RD and lhs_scale_R alongside x_RD.
    experts = TpuGroupedExperts(_fp8_experts_config())
    seen = {}

    def fake_fp8_forward(
        x, w1, w2, w3, sizes, row_scale_R=None, lhs_q_RD=None, lhs_scale_R=None
    ):
      del w1, w2, w3, sizes, row_scale_R
      seen["x_rows"] = x.shape[0]
      seen["lhs_q_shape"] = tuple(lhs_q_RD.shape)
      seen["lhs_scale_shape"] = tuple(lhs_scale_R.shape)
      return torch.zeros(x.shape[0], 256, dtype=torch.bfloat16)

    x = torch.randn(512, 256, dtype=torch.bfloat16)
    lhs_q = torch.zeros(512, 256, dtype=torch.int8)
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

  def test_fused_w13_moe_mlp_forwards_prequantized_lhs(self):
    # Gluing #363 (quantized RoE token AG) with #368 (fused W13 + gmm_v2):
    # TpuGroupedExperts passes lhs_q_RD and lhs_scale_R into
    # fp8_moe_mlp_pallas_2d when w13_EKN, row_scale_R, and pre-quantized
    # weights are present.
    from torchtitan.experiments.tpu.kernels import fp8_expert_segment_matmul as fp8m

    cfg = _fp8_experts_config()
    cfg.use_kernel_native_weight_layout = True
    cfg.use_fused_w13 = True
    cfg.fp8_use_gmm_v2 = True
    cfg.fp8_fused_w13_fwd = True
    cfg.fp8_gather_quantized_weights = True
    experts = TpuGroupedExperts(cfg)
    m, d, f, e = 1024, cfg.dim, cfg.hidden_dim, cfg.num_experts
    x = torch.randn(m, d, dtype=torch.bfloat16)
    lhs_q = torch.zeros(m, d, dtype=torch.int8)
    lhs_scale = torch.ones(m, dtype=torch.float32)
    row_scale = torch.ones(m, dtype=torch.float32)
    sizes = torch.full((e,), m // e, dtype=torch.int32)
    experts.fp8_w13_q = torch.zeros(e, d, 2 * f, dtype=torch.int8)
    experts.fp8_w13_scale = torch.ones(1, 2 * f, dtype=torch.float32)
    experts.fp8_w2_q = torch.zeros(e, f, d, dtype=torch.int8)
    experts.fp8_w2_scale = torch.ones(1, d, dtype=torch.float32)

    captured = {}

    def fake_moe_mlp(*args, **kwargs):
      captured["args"] = args
      captured["kwargs"] = kwargs
      return torch.zeros(m, d, dtype=torch.bfloat16)

    with mock.patch.object(fp8m, "fp8_moe_mlp_pallas_2d", side_effect=fake_moe_mlp):
      out = experts(
          x,
          sizes,
          row_scale_R=row_scale,
          lhs_q_RD=lhs_q,
          lhs_scale_R=lhs_scale,
      )
    self.assertEqual(out.shape, (m, d))
    self.assertIs(captured["kwargs"]["lhs_q"], lhs_q)
    self.assertIs(captured["kwargs"]["lhs_scale"], lhs_scale)
    self.assertTrue(captured["kwargs"]["fused_w13_fwd"])


if __name__ == "__main__":
  absltest.main()
