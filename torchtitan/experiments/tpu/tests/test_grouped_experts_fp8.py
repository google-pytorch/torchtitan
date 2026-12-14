"""CPU tests for the configuration checks of FP8 grouped experts."""

from unittest import mock

from absl.testing import absltest
import torch
import spmd_types as spmd
from torchtitan.experiments.tpu.components.grouped_experts import RoeFusedCombine
from torchtitan.experiments.tpu.components.grouped_experts import TpuGroupedExperts
from torchtitan.models.common.moe import GroupedExperts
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

    def fake_fp8_forward(
        x, w1, w2, w3, sizes, row_scale_R=None, fp8_lhs_rows=None,
        fp8_combine=None,
    ):
      assert fp8_lhs_rows is None and fp8_combine is None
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

  def test_fused_combine_returns_partial_or_grad_carrier_tuple(self):
    # fp8_combine: the experts return the combined partial sum (cast to the
    # input dtype); with fp8_grad_tokens, the partial plus its two gradient
    # carriers, passed through unchanged (the combine RS unpacks them).
    experts = TpuGroupedExperts(_fp8_experts_config())
    x = torch.randn(300, 256, dtype=torch.bfloat16)
    sizes = torch.tensor([100, 0, 150, 50], dtype=torch.int32)
    scale = torch.rand(300)
    partial = torch.zeros(64, 2, 128)  # FP32, to see the cast
    carriers = (torch.zeros(64, 32, 128), torch.zeros(64, 1, 1))

    for grad_tokens in (False, True):
      combine = RoeFusedCombine(
          torch.zeros(300, dtype=torch.int32),
          torch.zeros(2, dtype=torch.int32),
          torch.zeros(64, dtype=torch.int32),
          64,
          8,
          fused_bwd_gather=grad_tokens,
          fp8_grad_tokens=grad_tokens,
      )
      result = (partial, *carriers) if grad_tokens else partial
      with mock.patch.object(
          experts, "_fp8_experts_forward", return_value=result
      ):
        out = experts(x, sizes, row_scale_R=scale, fp8_combine=combine)
      if grad_tokens:
        self.assertIsInstance(out, tuple)
        self.assertLen(out, 3)
        for got, want in zip(out, result):
          self.assertIs(got, want)
      else:
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(out.shape, partial.shape)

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

    def fake_fp8_forward(
        x, w1, w2, w3, sizes, row_scale_R=None, fp8_lhs_rows=None,
        fp8_combine=None,
    ):
      assert fp8_lhs_rows is None and fp8_combine is None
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

    def fake_fp8_forward(
        x, w1, w2, w3, sizes, row_scale_R=None, fp8_lhs_rows=None,
        fp8_combine=None,
    ):
      assert fp8_lhs_rows is None and fp8_combine is None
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


if __name__ == "__main__":
  absltest.main()
