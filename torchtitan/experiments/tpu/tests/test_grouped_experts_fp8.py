"""CPU tests for the configuration checks of FP8 grouped experts."""

from unittest import mock

from absl.testing import absltest
import torch
import spmd_types as spmd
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
    from torchtitan.protocols.module import Module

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
    self.assertEqual(warning.call_args[0][1], "ep_quantize_token_all_gather")
    for routed in cfg.layers:
      self.assertTrue(routed.token_dispatcher.ep_quantize_token_all_gather)
      self.assertTrue(routed.inner_experts.fp8_w13_fused_lhs_quant)

    # The quantized ragged all-to-all dispatch takes the same rows.
    with mock.patch.object(expert_parallel.logger, "warning") as warning:
      expert_parallel.use_expert_parallel(
          model(fused_lhs_quant=True),
          ep_degree=2,
          ep_transport="ragged_all_to_all",
          quantize_ragged_all_to_all=True,
      )
    self.assertEqual(warning.call_count, 1)
    self.assertEqual(warning.call_args[0][1], "ep_quantize_ragged_all_to_all")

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
    from torchtitan.protocols.module import Module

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

  def test_quantize_ragged_all_to_all_config_and_parity(self):
    import dataclasses
    import torchtitan.config
    from torchtitan.experiments.tpu.components.expert_parallel import (
        use_expert_parallel,
    )
    from torchtitan.experiments.tpu.components.token_dispatcher import (
        _RaggedAllToAll,
        _RaggedQuantizedDispatch,
        TpuAllToAllTokenDispatcher,
        TpuRoutedExperts,
        local_reorder,
    )
    from torchtitan.experiments.tpu.kernels.fp8_expert_segment_matmul import (
        quantize_tokens_rowwise,
    )

    @dataclasses.dataclass
    class _FakeModelConfig(torchtitan.config.Configurable.Config):
      routed: TpuRoutedExperts.Config

    fp8_model = _FakeModelConfig(
        routed=TpuRoutedExperts.Config(
            inner_experts=_fp8_experts_config(),
            token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                num_experts=4, top_k=2
            ),
        )
    )
    use_expert_parallel(
        fp8_model,
        ep_degree=2,
        ep_transport="ragged_all_to_all",
        quantize_ragged_all_to_all=True,
    )
    self.assertTrue(fp8_model.routed.token_dispatcher.ep_quantize_ragged_all_to_all)

    bf16_model = _FakeModelConfig(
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
          bf16_model,
          ep_degree=2,
          ep_transport="ragged_all_to_all",
          quantize_ragged_all_to_all=True,
      )

    # Eager CPU single-rank parity: forward quantized rows/scales and backward
    # token & score gradients match BF16 local_reorder + _RaggedAllToAll bit-for-bit.
    class _FakeMesh:
      def size(self):
        return 1

    mesh = _FakeMesh()
    torch.manual_seed(7)
    # top_k=3 so BF16 accumulation and FP32-then-round actually differ.
    num_tokens, top_k, hidden_dim, num_experts = 12, 3, 128, 4
    num_routed = num_tokens * top_k
    output_rows = num_routed + 8  # includes unrouted tail rows
    expert_ids = torch.randint(0, num_experts, (num_tokens, top_k))
    counts = torch.bincount(expert_ids.reshape(-1), minlength=num_experts).to(
        torch.int32
    )
    offsets = torch.cumsum(counts, dim=0) - counts

    x_base = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16)
    scores_base = torch.randn(num_tokens, top_k, dtype=torch.bfloat16)
    grad_out_RD = torch.randn(output_rows, hidden_dim, dtype=torch.bfloat16)
    grad_scores_N = torch.randn(num_routed, dtype=torch.bfloat16)
    for bf16_combine in (False, True):
      x_ref = x_base.clone().requires_grad_(True)
      scores_ref = scores_base.clone().requires_grad_(True)
      x_q_in = x_base.clone().requires_grad_(True)
      scores_q_in = scores_base.clone().requires_grad_(True)

      routed_ref_ND, tok_idx_ref, scores_sorted_ref = local_reorder(
          x_ref, scores_ref, expert_ids, top_k, bf16_combine=bf16_combine
      )
      dispatched_ref_RD = _RaggedAllToAll.apply(
          routed_ref_ND,
          output_rows,
          offsets,
          counts,
          offsets,
          counts,
          offsets,
          counts,
          offsets,
          counts,
          mesh,
          None,
      )

      perm_N = torch.argsort(expert_ids.reshape(-1), stable=True)
      x_q_TD, x_scale_T = quantize_tokens_rowwise(x_q_in)
      (
          carrier_RD,
          lhs_q_RD,
          lhs_scale_R,
          tok_idx_q,
          scores_sorted_q,
      ) = _RaggedQuantizedDispatch.apply(
          x_q_in,
          scores_q_in,
          x_q_TD,
          x_scale_T,
          perm_N,
          output_rows,
          offsets,
          counts,
          offsets,
          counts,
          offsets,
          counts,
          offsets,
          counts,
          mesh,
          None,
          top_k,
          bf16_combine,
      )

      ref_q_valid, ref_scale_valid = quantize_tokens_rowwise(
          dispatched_ref_RD[:num_routed]
      )
      # The rows stay float8_e4m3fn through the all-to-all (compare bytes:
      # CPU torch.equal has no FP8 kernel); the routed carrier has no storage.
      self.assertEqual(lhs_q_RD.dtype, torch.float8_e4m3fn)
      self.assertEqual(lhs_scale_R.dtype, torch.float32)
      self.assertEqual(carrier_RD.shape, (output_rows, hidden_dim))
      self.assertEqual(carrier_RD.stride(), (0, 0))
      q_bytes = lhs_q_RD.view(torch.uint8)
      self.assertTrue(
          torch.equal(q_bytes[:num_routed], ref_q_valid.view(torch.uint8))
      )
      self.assertTrue(
          torch.equal(lhs_scale_R[:num_routed], ref_scale_valid.unsqueeze(-1))
      )
      self.assertTrue(bool((q_bytes[num_routed:] == 0).all()))
      self.assertTrue(
          torch.equal(lhs_scale_R[num_routed:], torch.zeros_like(lhs_scale_R[num_routed:]))
      )
      self.assertTrue(torch.equal(tok_idx_q, tok_idx_ref))
      self.assertTrue(torch.equal(scores_sorted_q, scores_sorted_ref))
      self.assertFalse(lhs_q_RD.requires_grad)
      self.assertFalse(lhs_scale_R.requires_grad)

      torch.autograd.backward(
          [dispatched_ref_RD, scores_sorted_ref], [grad_out_RD, grad_scores_N]
      )
      torch.autograd.backward(
          [carrier_RD, scores_sorted_q], [grad_out_RD, grad_scores_N]
      )
      self.assertTrue(torch.equal(x_q_in.grad, x_ref.grad))
      self.assertTrue(torch.equal(scores_q_in.grad, scores_ref.grad))


if __name__ == "__main__":
  absltest.main()
