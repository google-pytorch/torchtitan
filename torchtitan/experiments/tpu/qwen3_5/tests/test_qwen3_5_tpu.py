"""Tests for Qwen3.5 (text-only Dense and MoE) on CPU and TPU devices.

Covers:
1. HuggingFace reference parity (``Qwen3_5ForCausalLM`` and
   ``Qwen3_5MoeForCausalLM``) through ``Qwen35StateDictAdapter`` for forward
   logits, cross-entropy loss, and every parameter gradient (with negative
   controls), for dense, MoE, and MoE with ``TpuGroupedExpertsConverter``;
   plus the adapter round trip.
2. ``chunked_gated_delta`` against the exact per-token recurrence, also with
   packed documents, and the slice-based causal convolution's backward against
   autograd of ``conv1d``, also with packed documents, and in bf16 against the
   accuracy of the autograd it replaces.
3. Row isolation in the GatedDeltaNet and packed-document isolation in the
   causal convolution, the GatedDeltaNet, the attention and the whole model
   (with negative controls), plus Splash parity on TPU.
4. Flavor, registry, recipe and MFU-accounting checks.
"""

import copy
import dataclasses
import functools
import re
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch.fx.experimental.proxy_tensor import make_fx
import torch.nn.functional as F
from torchtitan.experiments.tpu.config_manager import ConfigManager
from torchtitan.config.override import apply_overrides
from torchtitan.config.override import OverrideConfig
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.experiments.tpu.testing import base_device_test
from torchtitan.experiments.tpu.testing import test_utils
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu import workarounds
from torchtitan.experiments.tpu.graph_trainer import qwen3_5 as gt_qwen3_5
from torchtitan.experiments.tpu.graph_trainer.config import apply_tpu_graph_trainer_model_transforms
from torchtitan.experiments.tpu.graph_trainer.graph_split import GraphSplitter
from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import TpuGraphTrainer
from torchtitan.experiments.tpu.components import expert_parallel
from torchtitan.experiments.tpu.components.grouped_experts import (
    TpuGroupedExperts,
    TpuGroupedExpertsConverter,
)
from torchtitan.experiments.tpu.components.loss import PallasCrossEntropyLoss
from torchtitan.experiments.tpu.muse_glimmer.attention import SlidingWindowScaledDotProductInnerAttention
import torchtitan.experiments.tpu.qwen3_5 as qwen3_5_tpu
from torchtitan.experiments.tpu.qwen3_5 import config_registry
from torchtitan.experiments.tpu.qwen3_5 import gated_delta
from torchtitan.experiments.tpu.qwen3_5 import model as tpu_model
from torchtitan.experiments.tpu.qwen3_5 import tokamax_gated_delta
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
)
from torchtitan.experiments.tpu.tpu_job_config import SplashAttentionKernelConfig
from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len
from torchtitan.experiments.tpu.workarounds import use_cpu_safe_histc_patch
from torchtitan.models.common.attention import segment_ids_from_positions
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.token_dispatcher import AllToAllTokenDispatcher
from torchtitan.models.qwen3_5 import model as qwen3_5_model
from torchtitan.models.qwen3_5.model import Qwen35Model
from torchtitan.models.qwen3_5.state_dict_adapter import Qwen35StateDictAdapter
from transformers import (
    Qwen3_5ForCausalLM,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
)


def _recurrent_gated_delta_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    segment_ids: torch.Tensor | None = None,
) -> torch.Tensor:
  """Per-token reference for the gated delta rule recurrence in fp32.

  With ``(bs, seq_len)`` ``segment_ids``, the state restarts from zero at the
  first token of every document.
  """
  q = gated_delta._l2norm(q.float()) * (q.shape[-1] ** -0.5)  # pylint: disable=protected-access
  k = gated_delta._l2norm(k.float())  # pylint: disable=protected-access
  v, g, beta = v.float(), g.float(), beta.float()
  bs, seq_len, n_heads, d_k = k.shape
  state = torch.zeros(
      bs, n_heads, d_k, v.shape[-1], dtype=torch.float32, device=q.device
  )
  outs = []
  for t in range(seq_len):
    if segment_ids is not None and t > 0:
      new_document = segment_ids[:, t] != segment_ids[:, t - 1]
      state = torch.where(
          new_document.to(q.device)[:, None, None, None],
          torch.zeros_like(state),
          state,
      )
    state = state * g[:, t].exp()[..., None, None]
    kv_mem = (state * k[:, t, :, :, None]).sum(-2)
    delta = (v[:, t] - kv_mem) * beta[:, t, :, None]
    state = state + k[:, t, :, :, None] * delta[:, :, None, :]
    outs.append((state * q[:, t, :, :, None]).sum(-2))
  return torch.stack(outs, dim=1)


def _chunk_loop_inputs(num_chunks: int) -> tuple[torch.Tensor, ...]:
  """CPU inputs of ``gated_delta._chunk_recurrence``: chunks of 8 tokens."""
  bs, n_heads, chunk, d_k, d_v = 1, 2, 8, 16, 16
  shape = (bs, n_heads, num_chunks)
  return (
      torch.randn(*shape, 2 * chunk, d_k) * 0.3,
      torch.randn(*shape, chunk, d_v),
      torch.randn(*shape, chunk, chunk).tril() * 0.3,
      torch.randn(*shape, d_k, chunk) * 0.3,
      torch.rand(*shape, 1, 1),
  )


def _packed_positions(doc_lens: tuple[int, ...]) -> torch.Tensor:
  """Positions of documents of ``doc_lens`` tokens packed into one row."""
  return torch.cat([torch.arange(n) for n in doc_lens])


def _relative_l2_error(test: torch.Tensor, reference: torch.Tensor) -> float:
  test_f = test.detach().float().cpu()
  ref_f = reference.detach().float().cpu()
  denom = torch.linalg.vector_norm(ref_f).clamp_min(1e-6)
  return (torch.linalg.vector_norm(test_f - ref_f) / denom).item()


class Qwen35Test(base_device_test.BaseAcceleratorDeviceTest):
  """Tests for Qwen3.5 hybrid GatedDeltaNet + Attention + MoE on CPU and TPU."""

  def setUp(self):
    super().setUp()
    use_cpu_safe_histc_patch()
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    self.addCleanup(torch.set_float32_matmul_precision, previous_precision)

  def _is_tpu(self) -> bool:
    return self.accelerator_device_type == device_type.AcceleratorDeviceType.TPU

  def _build_hf_reference(self, is_moe: bool) -> torch.nn.Module:
    # The geometry of upstream `debugmodel` (first 4 layers) / `debugmodel_moe`
    # with vocab_size=2048 for fast CPU execution.
    common_kwargs = dict(
        vocab_size=2048,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [3, 3, 2],
        },
        attn_implementation="sdpa",
    )
    torch.manual_seed(42)
    if is_moe:
      hf_cfg = Qwen3_5MoeTextConfig(
          **common_kwargs,
          moe_intermediate_size=256,
          shared_expert_intermediate_size=256,
          num_experts=8,
          num_experts_per_tok=2,
          tie_word_embeddings=False,
      )
      hf_model = Qwen3_5MoeForCausalLM(hf_cfg).float().eval()
    else:
      hf_cfg = Qwen3_5TextConfig(
          **common_kwargs,
          intermediate_size=512,
          tie_word_embeddings=True,
      )
      hf_model = Qwen3_5ForCausalLM(hf_cfg).float().eval()

    # Perturb unit/zero-initialized parameters so dropped scales cannot hide.
    gen = torch.Generator().manual_seed(1234)
    with torch.no_grad():
      for name, param in hf_model.named_parameters():
        if "norm" in name or "A_log" in name or "dt_bias" in name:
          param.copy_(0.2 * torch.randn(param.shape, generator=gen))
    return hf_model

  @parameterized.named_parameters(
      dict(
          testcase_name="_dense",
          flavor="debugmodel",
          use_tpu_grouped_experts=False,
      ),
      dict(
          testcase_name="_moe",
          flavor="debugmodel_moe",
          use_tpu_grouped_experts=False,
      ),
      dict(
          testcase_name="_moe_tpu_grouped_experts",
          flavor="debugmodel_moe",
          use_tpu_grouped_experts=True,
      ),
      dict(
          testcase_name="_moe_pallas_paired_grouped_mm",
          flavor="debugmodel_moe",
          use_tpu_grouped_experts=True,
          use_pallas_paired_grouped_mm=True,
          tile_m=256,
      ),
      dict(
          testcase_name="_moe_pallas_paired_grouped_mm_tile512",
          flavor="debugmodel_moe",
          use_tpu_grouped_experts=True,
          use_pallas_paired_grouped_mm=True,
          tile_m=512,
      ),
  )
  def test_qwen3_5_hf_reference_parity(
      self,
      flavor: str,
      use_tpu_grouped_experts: bool,
      use_pallas_paired_grouped_mm: bool = False,
      tile_m: int = 256,
  ):
    """Tests forward logits, loss, and all gradients against HF Qwen3.5."""
    if use_pallas_paired_grouped_mm and not self._is_tpu():
      self.skipTest("Pallas grouped matmuls are TPU-only.")
    is_moe = flavor == "debugmodel_moe"
    hf_model = self._build_hf_reference(is_moe=is_moe)
    converters = (
        [TpuGroupedExpertsConverter.Config()] if use_tpu_grouped_experts else []
    )
    tt_config = qwen3_5_tpu.model_registry(
        flavor, seq_len=128, converters=converters
    )
    if use_pallas_paired_grouped_mm:
      # The expert kernels of `_use_tpu_moe_kernels`, on canonical weights so
      # that the gradients compare by name.
      for _, experts, _, _ in tt_config.traverse(TpuGroupedExperts.Config):
        experts.use_pallas_grouped_mm = True
        experts.use_pallas_paired_grouped_mm = True
        experts.pallas_grouped_mm_tile_m = tile_m
        experts.pallas_grouped_mm_tgmm_tiling = (tile_m, 0, 0)
    tt_config.vocab_size = 2048
    tt_config.tok_embeddings.num_embeddings = 2048
    tt_config.lm_head.out_features = 2048
    tt_config.enable_weight_tying = not is_moe
    tt_config.layers = tt_config.layers[:4]
    adapter = Qwen35StateDictAdapter(tt_config, None)

    tt_model = tt_config.build()
    tt_model.init_states(buffer_device=torch.device("cpu"))

    # Check state_dict mapping both ways.
    tt_sd = adapter.from_hf(copy.deepcopy(hf_model.state_dict()))
    missing, unexpected = tt_model.load_state_dict(tt_sd, strict=False)
    self.assertEmpty(missing)
    self.assertEmpty(unexpected)

    if not use_tpu_grouped_experts:
      round_trip = adapter.from_hf(adapter.to_hf(tt_model.state_dict()))
      self.assertEqual(
          set(round_trip.keys()), set(tt_model.state_dict().keys())
      )
      for k, v in tt_model.state_dict().items():
        torch.testing.assert_close(round_trip[k], v, msg=f"Round-trip key {k}")

    tt_model = tt_model.to(self.accelerator_device)
    if tt_config.enable_weight_tying:
      tt_model.tok_embeddings.weight = tt_model.lm_head.weight
      self.assertIs(tt_model.tok_embeddings.weight, tt_model.lm_head.weight)

    batch, seq_len = 2, 16
    gen = torch.Generator().manual_seed(99)
    tokens_2d = torch.randint(
        0, tt_config.vocab_size, (batch, seq_len), generator=gen
    )
    labels_2d = torch.randint(
        0, tt_config.vocab_size, (batch, seq_len), generator=gen
    )
    positions_1d = torch.arange(seq_len, dtype=torch.long).repeat(batch)

    # Reference forward + backward on CPU in fp32.
    hf_model.zero_grad()
    hf_logits = hf_model(tokens_2d).logits
    hf_loss = F.cross_entropy(
        hf_logits.view(-1, tt_config.vocab_size), labels_2d.view(-1)
    )
    hf_loss.backward()

    # TorchTitan forward + backward on accelerator_device in packed [T] layout.
    tt_model.zero_grad()
    tokens_dev = tokens_2d.view(-1).to(self.accelerator_device)
    labels_dev = labels_2d.view(-1).to(self.accelerator_device)
    positions_dev = positions_1d.to(self.accelerator_device)

    # libtpu 0.0.48 rejects HIGHEST matmul precision for bf16/fp32 ragged dot
    # inside torch._grouped_mm on TPU; use "high" precision when running MoE on
    # TPU.
    precision = "high" if (self._is_tpu() and is_moe) else "highest"
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
      with set_unflatten_seq_len(seq_len):
        tt_logits = tt_model(tokens_dev, positions=positions_dev)
        tt_loss = F.cross_entropy(
            tt_logits.float().view(-1, tt_config.vocab_size), labels_dev
        )
        tt_loss.backward()
    finally:
      torch.set_float32_matmul_precision(prev_prec)

    # GroupedExperts runs expert matmuls in bfloat16 even when the surrounding
    # model is float32 on CPU, so MoE uses bfloat16 tolerances on both CPU and
    # TPU.
    logit_atol = 5e-2 if (self._is_tpu() or is_moe) else 5e-3
    logit_rtol = 1e-2 if (self._is_tpu() or is_moe) else 5e-3
    loss_atol = 5e-3 if (self._is_tpu() or is_moe) else 1e-5
    loss_rtol = 1e-3 if (self._is_tpu() or is_moe) else 1e-5
    grad_rel_bound = 6e-2 if (self._is_tpu() or is_moe) else 5e-4

    test_utils.check_equivalence(
        tt_logits.cpu().view(batch, seq_len, -1),
        hf_logits.detach(),
        atol=logit_atol,
        rtol=logit_rtol,
        check_name="HF Parity Logits",
    )
    test_utils.check_equivalence(
        tt_loss.cpu(),
        hf_loss.detach(),
        atol=loss_atol,
        rtol=loss_rtol,
        check_name="HF Parity Loss",
    )

    hf_grads = {
        name: param.grad.detach().clone()
        for name, param in hf_model.named_parameters()
        if param.grad is not None
    }
    # from_hf packs HF's separate gate/up grads into the native stacked w13
    # layout, exactly as it does for weights (upstream 63c4e9fe).
    expected_tt_grads = adapter.from_hf(hf_grads)
    if tt_config.enable_weight_tying:
      expected_tt_grads.pop("lm_head.weight", None)

    actual_tt_grads = {
        name: param.grad.detach().float().cpu()
        for name, param in tt_model.named_parameters()
        if param.grad is not None
    }

    self.assertEqual(set(actual_tt_grads.keys()), set(expected_tt_grads.keys()))
    for name, ref_grad in expected_tt_grads.items():
      rel_err = _relative_l2_error(actual_tt_grads[name], ref_grad)
      self.assertLessEqual(
          rel_err,
          grad_rel_bound,
          msg=f"Gradient relative L2 error too high for {name}: {rel_err:.3e}",
      )
      # Negative controls: zeroed and sign-flipped gradients must exceed bound.
      if torch.linalg.vector_norm(ref_grad).item() > 1e-4:
        self.assertGreater(
            _relative_l2_error(torch.zeros_like(ref_grad), ref_grad),
            grad_rel_bound,
        )
        self.assertGreater(
            _relative_l2_error(-ref_grad, ref_grad),
            grad_rel_bound,
        )

  @parameterized.named_parameters(
      # Several chunks, the last one padded.
      dict(testcase_name="_random", correlated_keys=False, chunk_size=16),
      # Nearly parallel keys with beta near 1 and little decay push the UT
      # transform's triangular system toward its worst conditioning.
      dict(
          testcase_name="_correlated_chunk64",
          correlated_keys=True,
          chunk_size=64,
      ),
      dict(
          testcase_name="_correlated_chunk128",
          correlated_keys=True,
          chunk_size=128,
      ),
  )
  def test_chunked_gated_delta_matches_recurrent(
      self, correlated_keys: bool, chunk_size: int
  ):
    """Tests chunked_gated_delta against the per-token recurrent reference."""
    torch.manual_seed(0)
    if correlated_keys:
      bs, seq_len, n_heads, d_k, d_v = 1, 160, 2, 32, 32
      base = torch.randn(bs, 1, n_heads, d_k)
      k = base + 0.05 * torch.randn(bs, seq_len, n_heads, d_k)
      g_raw = torch.full((bs, seq_len, n_heads), -4.0)
      beta_raw = torch.full((bs, seq_len, n_heads), 4.0)
    else:
      bs, seq_len, n_heads, d_k, d_v = 2, 50, 4, 16, 16
      k = torch.randn(bs, seq_len, n_heads, d_k)
      g_raw = torch.randn(bs, seq_len, n_heads)
      beta_raw = torch.randn(bs, seq_len, n_heads)
    q = torch.randn(bs, seq_len, n_heads, d_k)
    v = torch.randn(bs, seq_len, n_heads, d_v)
    leaves_cpu = tuple(x.requires_grad_() for x in (q, k, v, g_raw, beta_raw))
    leaves_dev = tuple(
        x.detach().to(self.accelerator_device).requires_grad_()
        for x in leaves_cpu
    )

    def run(fn, q, k, v, g_raw, beta_raw, **kwargs):
      return fn(q, k, v, -F.softplus(g_raw), torch.sigmoid(beta_raw), **kwargs)

    expected = run(_recurrent_gated_delta_reference, *leaves_cpu)
    out_dev = run(
        gated_delta.chunked_gated_delta, *leaves_dev, chunk_size=chunk_size
    )
    tol = 5e-3 if self._is_tpu() else 1e-4
    test_utils.check_equivalence(
        out_dev.cpu(),
        expected,
        atol=tol,
        rtol=tol,
        check_name="Chunked vs Recurrent GDN Forward",
    )
    grad_out = torch.randn_like(expected)
    expected.backward(grad_out)
    out_dev.backward(grad_out.to(self.accelerator_device))
    grad_tol = 2e-2 if self._is_tpu() else 5e-4
    for name, x_cpu, x_dev in zip(
        ("q", "k", "v", "g", "beta"), leaves_cpu, leaves_dev, strict=True
    ):
      self.assertLessEqual(
          _relative_l2_error(x_dev.grad, x_cpu.grad),
          grad_tol,
          msg=f"GDN {name} grad mismatch",
      )

  def test_causal_conv_silu_matches_autograd(self):
    """Tests the slice-based causal conv backward against autograd/conv1d."""
    torch.manual_seed(0)
    channels, kernel_size = 8, 4
    x = torch.randn(3, 37, channels, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(
        channels, 1, kernel_size, dtype=torch.float64, requires_grad=True
    )
    grad = torch.randn(3, 37, channels, dtype=torch.float64)
    # pylint: disable=protected-access
    conv = gated_delta._causal_conv(x, weight)
    expected_conv = F.conv1d(
        F.pad(x.transpose(1, 2), (kernel_size - 1, 0)),
        weight,
        groups=channels,
    ).transpose(1, 2)
    # pylint: enable=protected-access
    torch.testing.assert_close(conv, expected_conv)
    out = gated_delta.causal_conv_silu(x, weight)
    expected = F.silu(expected_conv)
    torch.testing.assert_close(out, expected)
    grads = torch.autograd.grad(out, (x, weight), grad)
    expected_grads = torch.autograd.grad(expected, (x, weight), grad)
    for actual_grad, expected_grad in zip(grads, expected_grads, strict=True):
      torch.testing.assert_close(actual_grad, expected_grad)

    # On the accelerator in bf16, as the model runs it.
    dev = self.accelerator_device
    x_bf16 = x.detach().to(dev, torch.bfloat16).requires_grad_()
    w_bf16 = weight.detach().to(dev, torch.bfloat16).requires_grad_()
    out_bf16 = gated_delta.causal_conv_silu(x_bf16, w_bf16)
    grads_bf16 = torch.autograd.grad(
        out_bf16, (x_bf16, w_bf16), grad.to(dev, torch.bfloat16)
    )
    self.assertLess(_relative_l2_error(out_bf16.double().cpu(), expected), 1e-2)
    for actual_grad, expected_grad in zip(
        grads_bf16, expected_grads, strict=True
    ):
      self.assertEqual(actual_grad.dtype, torch.bfloat16)
      self.assertLess(
          _relative_l2_error(actual_grad.double().cpu(), expected_grad), 2e-2
      )

  @parameterized.named_parameters(
      dict(testcase_name="_seq1", seq_len=1),
      dict(testcase_name="_seq2", seq_len=2),
      dict(testcase_name="_seq3", seq_len=3),
  )
  def test_causal_conv_silu_sequences_shorter_than_kernel(self, seq_len: int):
    """Tests the conv backward when taps reach before the sequence start."""
    torch.manual_seed(0)
    channels, kernel_size = 8, 4
    x = torch.randn(
        2, seq_len, channels, dtype=torch.float64, requires_grad=True
    )
    weight = torch.randn(
        channels, 1, kernel_size, dtype=torch.float64, requires_grad=True
    )
    grad = torch.randn(2, seq_len, channels, dtype=torch.float64)
    expected = F.silu(
        F.conv1d(
            F.pad(x.transpose(1, 2), (kernel_size - 1, 0)),
            weight,
            groups=channels,
        ).transpose(1, 2)
    )
    out = gated_delta.causal_conv_silu(x, weight)
    torch.testing.assert_close(out, expected)
    grads = torch.autograd.grad(out, (x, weight), grad)
    expected_grads = torch.autograd.grad(expected, (x, weight), grad)
    for actual_grad, expected_grad in zip(grads, expected_grads, strict=True):
      torch.testing.assert_close(actual_grad, expected_grad)

  def test_causal_conv_silu_partial_input_grads(self):
    """Tests the conv backward when only the input or the weight needs grad."""
    torch.manual_seed(0)
    channels, kernel_size = 8, 4
    x = torch.randn(2, 11, channels, dtype=torch.float64)
    weight = torch.randn(channels, 1, kernel_size, dtype=torch.float64)
    grad = torch.randn(2, 11, channels, dtype=torch.float64)
    for name, x_grad in (("x", True), ("weight", False)):
      with self.subTest(grad_of=name):
        x_in = x.clone().requires_grad_(x_grad)
        w_in = weight.clone().requires_grad_(not x_grad)
        leaf = x_in if x_grad else w_in
        expected = F.silu(
            F.conv1d(
                F.pad(x_in.transpose(1, 2), (kernel_size - 1, 0)),
                w_in,
                groups=channels,
            ).transpose(1, 2)
        )
        (actual_grad,) = torch.autograd.grad(
            gated_delta.causal_conv_silu(x_in, w_in), leaf, grad
        )
        (expected_grad,) = torch.autograd.grad(expected, leaf, grad)
        torch.testing.assert_close(actual_grad, expected_grad)

  @parameterized.named_parameters(
      dict(testcase_name="_rows", packed=False),
      dict(testcase_name="_packed_documents", packed=True),
  )
  def test_causal_conv_silu_bf16_backward_accuracy(self, packed: bool):
    """Tests the bf16 conv backward against fp64 over 16K-token dw sums.

    The slice-based backward must be as accurate as the autograd it replaces,
    which multiplies in fp32 and sums dw in fp32. Adding the dw products in
    bf16 is not: torch_tpu disallows XLA excess precision, so a bf16 sum rounds
    every add.
    """
    torch.manual_seed(0)
    bs, seq_len, channels, kernel_size = 8, 2048, 128, 4
    # Biased activations and gradients (correlated, as in the model) make the
    # dw sums grow with the number of tokens.
    x = (torch.randn(bs, seq_len, channels) + 0.5).bfloat16()
    weight = (0.5 * torch.randn(channels, 1, kernel_size)).bfloat16()
    grad = (torch.randn(bs, seq_len, channels) + 0.25).bfloat16()
    segment_ids = None
    if packed:
      doc_lens = (700, 1, 3, 500, 844)
      segment_ids = segment_ids_from_positions(_packed_positions(doc_lens))
      segment_ids = segment_ids.expand(bs, -1)

    def conv_grads(fn, device, dtype):
      x_in = x.to(device, dtype).requires_grad_()
      w_in = weight.to(device, dtype).requires_grad_()
      seg = None if segment_ids is None else segment_ids.to(device)
      return torch.autograd.grad(
          fn(x_in, w_in, seg), (x_in, w_in), grad.to(device, dtype)
      )

    def autograd_conv_silu(x_in, w_in, seg):
      return F.silu(gated_delta._causal_conv(x_in, w_in, seg))  # pylint: disable=protected-access

    # fp64 on the bf16 values: only the backward's own rounding counts.
    # Call `_CausalConvSilu.apply` directly so whole-row slice backward is not
    # bypassed on TPU when `causal_conv1d` is installed.
    expected_grads = conv_grads(autograd_conv_silu, "cpu", torch.float64)
    dev = self.accelerator_device
    grads = conv_grads(
        gated_delta._CausalConvSilu.apply, dev, torch.bfloat16  # pylint: disable=protected-access
    )
    autograd_grads = conv_grads(autograd_conv_silu, dev, torch.bfloat16)
    for name, grad_bf16, autograd_bf16, expected_grad in zip(
        ("x", "weight"), grads, autograd_grads, expected_grads, strict=True
    ):
      self.assertEqual(grad_bf16.dtype, torch.bfloat16)
      err = _relative_l2_error(grad_bf16, expected_grad)
      autograd_err = _relative_l2_error(autograd_bf16, expected_grad)
      self.assertLessEqual(
          err,
          1.25 * autograd_err,
          msg=f"d{name}: {err:.2e} vs autograd {autograd_err:.2e}",
      )
      self.assertLess(err, 1e-2, msg=f"d{name}: {err:.2e}")

  def test_causal_conv_silu_dispatches_to_pallas_when_supported(self):
    """Tests TPU dispatch to Pallas causal_conv1d and its fallbacks."""
    dev = self.accelerator_device
    x = torch.randn(2, 64, 128, device=dev, dtype=torch.bfloat16)
    weight = torch.randn(128, 1, 4, device=dev, dtype=torch.bfloat16) * 0.5
    seg = segment_ids_from_positions(_packed_positions((24, 40))).expand(2, -1)
    seg = seg.to(dev)

    if self._is_tpu() and gated_delta.causal_conv1d is not None:
      gated_delta._logged_conv_fallback_reasons.clear()  # pylint: disable=protected-access
      with (
          mock.patch.object(
              gated_delta.causal_conv1d,
              "causal_conv_silu",
              wraps=gated_delta.causal_conv1d.causal_conv_silu,
          ) as pallas_spy,
          mock.patch.object(gated_delta.logger, "info") as log_info_spy,
      ):
        out_pallas = gated_delta.causal_conv_silu(x, weight, None)
        self.assertEqual(pallas_spy.call_count, 1)
        # Packed documents run the segmented Pallas kernel too.
        out_seg = gated_delta.causal_conv_silu(x, weight, seg)
        self.assertEqual(pallas_spy.call_count, 2)
        self.assertEqual(log_info_spy.call_count, 0)
        out_seg_slice = gated_delta._CausalConvSilu.apply(x, weight, seg)  # pylint: disable=protected-access
        self.assertLess(_relative_l2_error(out_seg, out_seg_slice), 5e-3)
        _ = gated_delta.causal_conv_silu(x[:, :7, :], weight, None)
        _ = gated_delta.causal_conv_silu(x[:, :7, :], weight, None)
        self.assertEqual(pallas_spy.call_count, 2)
        self.assertEqual(log_info_spy.call_count, 1)
        self.assertIn("seq_len=7", log_info_spy.call_args.args[1])
      out_slice = gated_delta._CausalConvSilu.apply(x, weight, None)  # pylint: disable=protected-access
      self.assertLess(_relative_l2_error(out_pallas, out_slice), 5e-3)
    else:
      out_fallback = gated_delta.causal_conv_silu(x, weight, None)
      out_slice = gated_delta._CausalConvSilu.apply(x, weight, None)  # pylint: disable=protected-access
      torch.testing.assert_close(out_fallback, out_slice)

  def test_pallas_causal_conv1d_config_reaches_dispatch(self):
    """``PallasCausalConv1d.Config`` reaches the Pallas ``causal_conv1d``."""
    conv_override = (
        "torchtitan.experiments.tpu.qwen3_5.gated_delta.pallas_causal_conv1d"
    )

    def conv_configs(cfg):
      return [
          (c.tiled, c.segmented)
          for _, c, _, _ in cfg.model.traverse(
              gated_delta.PallasCausalConv1d.Config
          )
      ]

    cfg = config_registry.qwen35_moe_35b()
    self.assertEqual(conv_configs(cfg), [(True, True)] * 30)
    apply_overrides(
        OverrideConfig(imports=[(conv_override, {"segmented": False})]), cfg
    )
    self.assertEqual(conv_configs(cfg), [(True, False)] * 30)

    model_cfg = qwen3_5_tpu.model_registry("debugmodel", seq_len=64)
    gdn_cfg = model_cfg.layers[0].delta_net
    gdn_cfg.inner_gated_delta_net = dataclasses.replace(
        gdn_cfg.inner_gated_delta_net,
        causal_conv1d=gated_delta.PallasCausalConv1d.Config(
            tiled=False, segmented=False
        ),
    )
    gdn = gdn_cfg.build()
    gdn.init_states(buffer_device=torch.device("cpu"))
    x = torch.randn(64, model_cfg.dim)
    positions = _packed_positions((24, 40))
    with (
        mock.patch.object(
            gated_delta, "causal_conv_silu", wraps=gated_delta.causal_conv_silu
        ) as conv_spy,
        torch.no_grad(),
        set_unflatten_seq_len(64),
    ):
      gdn(x, positions=positions)
    self.assertEqual(conv_spy.call_count, 3)
    for call in conv_spy.call_args_list:
      self.assertEqual(
          call.kwargs, {"allow_tiled": False, "allow_segmented": False}
      )

    fake_kernel = mock.Mock()
    fake_kernel.unsupported_reason.return_value = "unsupported"
    x_BSC = torch.randn(1, 8, 128)
    w_C1W = torch.randn(128, 1, 4)
    with mock.patch.object(gated_delta, "causal_conv1d", fake_kernel):
      gated_delta.causal_conv_silu(x_BSC, w_C1W, allow_tiled=False)
    fake_kernel.unsupported_reason.assert_called_once_with(
        x_BSC, w_C1W, None, allow_tiled=False, allow_segmented=True
    )
    fake_kernel.causal_conv_silu.assert_not_called()

  def test_tpu_rms_norm_gated_dispatches_to_pallas_when_supported(self):
    """Tests TpuRMSNormGated Pallas dispatch at >=2048 rows and fallbacks."""
    dev = self.accelerator_device
    torch.manual_seed(17)
    x_cpu = torch.randn(512, 4, 128, dtype=torch.bfloat16)
    gate_cpu = torch.randn(512, 4, 128, dtype=torch.bfloat16)
    w_cpu = (1.0 + 0.1 * torch.randn(128)).to(torch.bfloat16)
    dy_cpu = torch.randn(512, 4, 128, dtype=torch.bfloat16)

    ref_norm = gated_delta.RMSNormGated(
        gated_delta.RMSNormGated.Config(dim=128)
    )
    with torch.no_grad():
      ref_norm.weight.copy_(w_cpu)
    ref_norm = ref_norm.to(dev)
    x_ref = x_cpu.to(dev).requires_grad_(True)
    gate_ref = gate_cpu.to(dev).requires_grad_(True)
    out_ref = ref_norm(x_ref, gate_ref)
    grads_ref = torch.autograd.grad(
        out_ref, (x_ref, gate_ref, ref_norm.weight), dy_cpu.to(dev)
    )

    tpu_norm = gated_delta.TpuRMSNormGated(
        gated_delta.TpuRMSNormGated.Config(dim=128)
    )
    with torch.no_grad():
      tpu_norm.weight.copy_(w_cpu)
    tpu_norm = tpu_norm.to(dev)
    x_dev = x_cpu.to(dev).requires_grad_(True)
    gate_dev = gate_cpu.to(dev).requires_grad_(True)

    # Verify nn.Module forward hooks run (not bypassed by free helper).
    hook_calls = 0

    def _post_hook(_mod, _inp, _out):
      nonlocal hook_calls
      hook_calls += 1

    handle = tpu_norm.register_forward_hook(_post_hook)
    self.addCleanup(handle.remove)

    if self._is_tpu() and gated_delta.rms_norm_gated is not None:
      with mock.patch.object(
          gated_delta.rms_norm_gated,
          "rms_norm_gated",
          wraps=gated_delta.rms_norm_gated.rms_norm_gated,
      ) as pallas_spy:
        out_dev = tpu_norm(x_dev, gate_dev)
        self.assertEqual(pallas_spy.call_count, 1)
        # Rows = 256 * 4 = 1024 (< 2048 block size) falls back cleanly.
        _ = tpu_norm(x_dev[:256], gate_dev[:256])
        self.assertEqual(pallas_spy.call_count, 1)
    else:
      out_dev = tpu_norm(x_dev, gate_dev)
      _ = tpu_norm(x_dev[:256], gate_dev[:256])
    self.assertEqual(hook_calls, 2)

    grads_dev = torch.autograd.grad(
        out_dev, (x_dev, gate_dev, tpu_norm.weight), dy_cpu.to(dev)
    )
    self.assertLess(_relative_l2_error(out_dev, out_ref), 1e-2)
    for g_actual, g_expected in zip(grads_dev, grads_ref, strict=True):
      self.assertLess(_relative_l2_error(g_actual, g_expected), 1e-2)

  def test_causal_conv_silu_backward_avoids_scatter_adds(self):
    """Tests that the conv backward does not add slices into zero buffers.

    Autograd of the slice-based forward adds every tap's input gradient into
    a zero buffer of the padded input (``slice_backward``), which XLA emits as
    slow ``dynamic-update-slice`` adds. The traced backward of
    ``causal_conv_silu`` must have no such op, with or without documents.
    """
    scatter_ops = {
        torch.ops.aten.slice_backward.default,
        torch.ops.aten.slice_scatter.default,
        torch.ops.aten.index_put.default,
        torch.ops.aten.scatter_add.default,
    }
    x = torch.randn(2, 16, 8, requires_grad=True)
    weight = torch.randn(8, 1, 4, requires_grad=True)
    grad = torch.randn(2, 16, 8)
    segment_ids = segment_ids_from_positions(_packed_positions((5, 11)))

    def autograd_conv_silu(x_in, w_in, seg):
      return F.silu(gated_delta._causal_conv(x_in, w_in, seg))  # pylint: disable=protected-access

    def backward_ops(conv_silu, seg):
      def grads(x_in, w_in, grad_in):
        return torch.autograd.grad(
            conv_silu(x_in, w_in, seg), (x_in, w_in), grad_in
        )

      graph = make_fx(grads)(x, weight, grad).graph
      return {node.target for node in graph.nodes if node.op == "call_function"}

    for seg in (None, segment_ids.expand(2, -1)):
      with self.subTest(packed=seg is not None):
        self.assertEmpty(
            backward_ops(gated_delta.causal_conv_silu, seg) & scatter_ops
        )
        # Negative control: autograd of the forward does use them.
        self.assertNotEmpty(backward_ops(autograd_conv_silu, seg) & scatter_ops)

  @parameterized.named_parameters(
      # Slow decays: every token's gradient matters.
      dict(testcase_name="_slow_decays", max_decay_rate=0.2),
      # Qwen3.5's initialization: A_log = log(U(0.01, 16)).
      dict(testcase_name="_init_decays", max_decay_rate=16.0),
  )
  def test_chunked_gated_delta_compiled_grads_match_eager(
      self, max_decay_rate: float
  ):
    """Tests chunked_gated_delta's gradients under torch.compile vs eager.

    TpuGraphTrainer compiles the joint graph. On TPU, the gradient through a
    slice of the decays' cumsum (`cumsum(-1)[..., -1:]`, the chunk totals)
    that is also used elementwise came out wrong when compiled (dg relative
    error 3.8, and NaN losses at step 1 on the debug model), while eager was
    right.
    """
    torch.manual_seed(0)
    self.addCleanup(torch._dynamo.reset)  # pylint: disable=protected-access
    dev = self.accelerator_device
    shape = (2, 128, 4)
    q, k, v = (torch.randn(*shape, 128, device=dev) for _ in range(3))
    rate = torch.empty(shape[-1], device=dev).uniform_(0.01, max_decay_rate)
    g = -rate * F.softplus(torch.randn(*shape, device=dev) + 1.0)
    beta = torch.sigmoid(torch.randn(*shape, device=dev))
    grad_out = torch.randn(*shape, 128, device=dev)

    def run(fn):
      inputs = [x.detach().clone().requires_grad_() for x in (q, k, v, g, beta)]
      out = fn(*inputs)
      return [out, *torch.autograd.grad(out, inputs, grad_out)]

    backend = "tpu" if self._is_tpu() else "aot_eager"
    expected = run(gated_delta.chunked_gated_delta)
    actual = run(
        torch.compile(
            gated_delta.chunked_gated_delta, backend=backend, fullgraph=True
        )
    )
    for name, a_t, e_t in zip(
        ("out", "dq", "dk", "dv", "dg", "dbeta"), actual, expected, strict=True
    ):
      self.assertTrue(torch.isfinite(a_t).all().item(), msg=name)
      # TPU7x / v5e: <= 5e-7 with the fix.
      self.assertLessEqual(
          _relative_l2_error(a_t, e_t), 1e-4, msg=f"compiled {name}"
      )

  def test_chunked_gated_delta_checkpoint_changes_no_value(self):
    """Tests that checkpointing the chunk loop changes no bit (CPU).

    The checkpoint is only taken under torch.compile; here it is forced on in
    eager mode and compared with the plain loop.
    """
    torch.manual_seed(0)
    shape = (2, 160, 4)  # 3 chunks of 64, the last one padded.
    q, k, v = (torch.randn(*shape, 32) for _ in range(3))
    g = -F.softplus(torch.randn(*shape))
    beta = torch.sigmoid(torch.randn(*shape))
    grad = torch.randn(*shape, 32)

    def run(checkpoint_loop):
      leaves = [x.clone().requires_grad_() for x in (q, k, v, g, beta)]
      with mock.patch.object(
          gated_delta, "_checkpoint_chunk_loop", return_value=checkpoint_loop
      ) as gate:
        out = gated_delta.chunked_gated_delta(*leaves)
      gate.assert_called_once_with()
      return [out, *torch.autograd.grad(out, leaves, grad)]

    checkpointed = run(True)
    plain = run(False)
    names = ("out", "dq", "dk", "dv", "dg", "dbeta")
    for name, a_t, e_t in zip(names, checkpointed, plain, strict=True):
      self.assertTrue(torch.equal(a_t, e_t), msg=name)

  def test_chunked_gated_delta_eager_runs_the_loop_once_per_forward(self):
    """Tests that eager mode adds no run of the chunk loop.

    Eager, the loop is not checkpointed: selective AC would still cache its
    matmul outputs, and full AC already re-runs the block, so a checkpoint
    would only add a run in backward. Each policy runs the loop once in the
    forward and once more for each recompute it does itself.
    """
    # pylint: disable=g-import-not-at-top
    from torchtitan.distributed.activation_checkpoint import FullAC, SelectiveAC
    from torchtitan.experiments.tpu.components.activation_checkpoint import (
        TPUSelectiveAC,
    )
    # pylint: enable=g-import-not-at-top

    class Block(torch.nn.Module):

      def forward(self, *inputs):
        return F.silu(gated_delta.chunked_gated_delta(*inputs))

    torch.manual_seed(0)
    shape = (1, 192, 2)  # 3 chunks of 64.
    q, k, v = (torch.randn(*shape, 16) for _ in range(3))
    g = -F.softplus(torch.randn(*shape))
    beta = torch.sigmoid(torch.randn(*shape))
    loop = gated_delta._chunk_recurrence  # pylint: disable=protected-access
    policies = {
        "no AC": (None, 1),
        "FullAC": (FullAC.Config(), 2),
        "SelectiveAC": (SelectiveAC.Config(), 2),
        "TPUSelectiveAC": (TPUSelectiveAC.Config(), 2),
    }
    for name, (ac_config, want_runs) in policies.items():
      with self.subTest(policy=name):
        block = Block()
        if ac_config is not None:
          block = ac_config.build()._wrap_block(block)  # pylint: disable=protected-access
        leaves = [x.clone().requires_grad_() for x in (q, k, v, g, beta)]
        with mock.patch.object(
            gated_delta, "_chunk_recurrence", side_effect=loop
        ) as runs:
          block(*leaves).sum().backward()
        self.assertEqual(runs.call_count, want_runs)
        self.assertTrue(all(x.grad is not None for x in leaves))

  def test_chunked_gated_delta_saved_tensors_do_not_grow_with_seq_len(self):
    """Tests what a compiled selective-AC block hands its backward.

    Selective AC saves matmul outputs and recomputes the rest. The chunk
    loop's output feeds an op whose backward reads it (the gated RMSNorm;
    silu here), so without the checkpoint a compiled block hands its backward
    a few more matmul outputs with every 64-token chunk. Under torch.compile
    the loop is checkpointed, and the count is the same at every length,
    under core ``SelectiveAC`` and ``TPUSelectiveAC``. Compiled with
    aot_autograd and the min-cut partitioner, as test_cp_attention.py models
    torch-tpu's split compile.
    """
    # pylint: disable=g-import-not-at-top
    from functorch.compile import min_cut_rematerialization_partition
    from torch._dynamo.backends.common import aot_autograd
    from torchtitan.distributed.activation_checkpoint import SelectiveAC
    from torchtitan.experiments.tpu.components.activation_checkpoint import (
        TPUSelectiveAC,
    )
    # pylint: enable=g-import-not-at-top

    self.addCleanup(torch._dynamo.reset)  # pylint: disable=protected-access

    class Block(torch.nn.Module):

      def __init__(self, fn):
        super().__init__()
        self.fn = fn

      def forward(self, *inputs):
        return F.silu(self.fn(*inputs))

    def saved_tensors(fn, ac_config, inputs):
      torch._dynamo.reset()  # pylint: disable=protected-access
      graphs = []

      def capture(gm, _):
        graphs.append(gm)
        return gm

      backend = aot_autograd(
          fw_compiler=capture,
          bw_compiler=capture,
          partition_fn=min_cut_rematerialization_partition,
      )
      block = ac_config.build()._wrap_block(Block(fn))  # pylint: disable=protected-access
      leaves = [x.requires_grad_() for x in inputs]
      compiled = torch.compile(block, backend=backend, fullgraph=True)
      compiled(*leaves).sum().backward()
      return sum(
          1
          for node in graphs[-1].graph.nodes
          if node.op == "placeholder" and not node.name.startswith("tangents")
      )

    def gdn_inputs(seq_len):
      shape = (1, seq_len, 2)
      q, k, v = (torch.randn(*shape, 16) for _ in range(3))
      g = -F.softplus(torch.randn(*shape))
      return q, k, v, g, torch.sigmoid(torch.randn(*shape))

    torch.manual_seed(0)
    for ac_config in (SelectiveAC.Config(), TPUSelectiveAC.Config()):
      with self.subTest(policy=type(ac_config).__qualname__):
        counts = [
            saved_tensors(
                gated_delta.chunked_gated_delta, ac_config, gdn_inputs(n)
            )
            for n in (128, 512)  # 2 and 8 chunks.
        ]
        self.assertEqual(counts[0], counts[1])
        # Negative control: the loop without the checkpoint, 2 and 8 chunks.
        loop_counts = [
            saved_tensors(
                gated_delta._chunk_recurrence, ac_config, _chunk_loop_inputs(n)  # pylint: disable=protected-access
            )
            for n in (2, 8)
        ]
        self.assertGreater(loop_counts[1], loop_counts[0])

  def test_causal_conv_silu_compiles_fullgraph(self):
    """Tests causal_conv_silu under torch.compile(fullgraph=True).

    The per-layer compile mode compiles each transformer block with
    ``fullgraph=True``, so the custom autograd.Function must trace without
    graph breaks.
    """
    torch.manual_seed(0)
    self.addCleanup(torch._dynamo.reset)  # pylint: disable=protected-access
    x = torch.randn(2, 16, 8, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(8, 1, 4, dtype=torch.float64, requires_grad=True)
    grad = torch.randn(2, 16, 8, dtype=torch.float64)
    segment_ids = segment_ids_from_positions(_packed_positions((5, 11)))
    compiled = torch.compile(
        gated_delta.causal_conv_silu, backend="aot_eager", fullgraph=True
    )
    for seg in (None, segment_ids.expand(2, -1)):
      with self.subTest(packed=seg is not None):
        out = compiled(x, weight, seg)
        expected = gated_delta.causal_conv_silu(x, weight, seg)
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(
            torch.autograd.grad(out, (x, weight), grad),
            torch.autograd.grad(expected, (x, weight), grad),
        )

  @parameterized.named_parameters(
      # Documents start mid-chunk and at chunk starts (16 and 48 with 16-token
      # chunks), one has a single token, some span several chunks, and the
      # last chunk is padded.
      dict(testcase_name="_chunk16", chunk_size=16),
      dict(testcase_name="_chunk64", chunk_size=64),
  )
  def test_chunked_gated_delta_resets_at_documents(self, chunk_size: int):
    """Tests chunked_gated_delta on packed documents against the recurrence."""
    torch.manual_seed(0)
    doc_lens = ((5, 11, 1, 31, 22), (70,))
    bs, seq_len, n_heads, d_k, d_v = len(doc_lens), 70, 2, 16, 16
    segment_ids = segment_ids_from_positions(
        torch.stack([_packed_positions(lens) for lens in doc_lens])
    )
    q = torch.randn(bs, seq_len, n_heads, d_k)
    k = torch.randn(bs, seq_len, n_heads, d_k)
    v = torch.randn(bs, seq_len, n_heads, d_v)
    g_raw = torch.randn(bs, seq_len, n_heads)
    beta_raw = torch.randn(bs, seq_len, n_heads)
    leaves_cpu = tuple(x.requires_grad_() for x in (q, k, v, g_raw, beta_raw))
    leaves_dev = tuple(
        x.detach().to(self.accelerator_device).requires_grad_()
        for x in leaves_cpu
    )

    def run(fn, q, k, v, g_raw, beta_raw, **kwargs):
      return fn(q, k, v, -F.softplus(g_raw), torch.sigmoid(beta_raw), **kwargs)

    expected = run(
        _recurrent_gated_delta_reference, *leaves_cpu, segment_ids=segment_ids
    )
    out_dev = run(
        gated_delta.chunked_gated_delta,
        *leaves_dev,
        chunk_size=chunk_size,
        segment_ids=segment_ids.to(self.accelerator_device),
    )
    tol = 5e-3 if self._is_tpu() else 1e-4
    test_utils.check_equivalence(
        out_dev.cpu(),
        expected,
        atol=tol,
        rtol=tol,
        check_name="Packed Chunked vs Recurrent GDN Forward",
    )
    grad_out = torch.randn_like(expected)
    expected.backward(grad_out)
    out_dev.backward(grad_out.to(self.accelerator_device))
    grad_tol = 2e-2 if self._is_tpu() else 5e-4
    for name, x_cpu, x_dev in zip(
        ("q", "k", "v", "g", "beta"), leaves_cpu, leaves_dev, strict=True
    ):
      self.assertLessEqual(
          _relative_l2_error(x_dev.grad, x_cpu.grad),
          grad_tol,
          msg=f"Packed GDN {name} grad mismatch",
      )

    # Negative control: without segment_ids, the state of each document leaks
    # into the first tokens of the next one.
    with torch.no_grad():
      leaky = run(
          gated_delta.chunked_gated_delta, *leaves_dev, chunk_size=chunk_size
      )
    starts = [5, 16, 17, 48]
    self.assertGreater(
        _relative_l2_error(leaky[0, starts], expected[0, starts]),
        0.1,
        msg="Negative control failed: no state leak without segment_ids",
    )

  def test_causal_conv_resets_at_documents(self):
    """Tests that causal conv1d taps into an earlier document read zeros."""
    torch.manual_seed(0)
    # Documents shorter than the 4-tap kernel, including a 1-token document.
    doc_lens = (3, 1, 6, 2, 8)
    seq_len, channels = sum(doc_lens), 8
    segment_ids = segment_ids_from_positions(_packed_positions(doc_lens))
    segment_ids = segment_ids.expand(2, -1).to(self.accelerator_device)
    x = torch.randn(
        2, seq_len, channels, device=self.accelerator_device
    ).requires_grad_()
    weight = torch.randn(
        channels, 1, 4, device=self.accelerator_device
    ).requires_grad_()

    out = gated_delta._causal_conv(x, weight, segment_ids)  # pylint: disable=protected-access
    starts = [sum(doc_lens[:i]) for i in range(len(doc_lens))]
    expected = torch.cat(
        [
            gated_delta._causal_conv(x[:, s : s + n], weight)  # pylint: disable=protected-access
            for s, n in zip(starts, doc_lens)
        ],
        dim=1,
    )
    tol = 5e-3 if self._is_tpu() else 1e-6
    test_utils.check_equivalence(
        out.detach().cpu(),
        expected.detach().cpu(),
        atol=tol,
        rtol=tol,
        check_name="Packed Causal Conv Forward",
    )
    grad_out = torch.randn_like(out)
    grads = torch.autograd.grad(out, (x, weight), grad_out)
    expected_grads = torch.autograd.grad(
        expected, (x, weight), grad_out, retain_graph=True
    )
    for name, grad, expected_grad in zip(
        ("x", "weight"), grads, expected_grads, strict=True
    ):
      test_utils.check_equivalence(
          grad.cpu(),
          expected_grad.cpu(),
          atol=tol,
          rtol=tol,
          check_name=f"Packed Causal Conv {name} Grad",
      )
    # The slice-based backward of causal_conv_silu restarts at documents too.
    out_silu = gated_delta.causal_conv_silu(x, weight, segment_ids)
    expected_silu = F.silu(expected)
    test_utils.check_equivalence(
        out_silu.detach().cpu(),
        expected_silu.detach().cpu(),
        atol=tol,
        rtol=tol,
        check_name="Packed Causal Conv SiLU Forward",
    )
    grads_silu = torch.autograd.grad(out_silu, (x, weight), grad_out)
    expected_silu_grads = torch.autograd.grad(
        expected_silu, (x, weight), grad_out
    )
    for name, grad, expected_grad in zip(
        ("x", "weight"), grads_silu, expected_silu_grads, strict=True
    ):
      test_utils.check_equivalence(
          grad.cpu(),
          expected_grad.cpu(),
          atol=tol,
          rtol=tol,
          check_name=f"Packed Causal Conv SiLU {name} Grad",
      )
    # Negative control: without segment_ids, the taps cross documents.
    with torch.no_grad():
      leaky = gated_delta._causal_conv(x, weight)  # pylint: disable=protected-access
    self.assertGreater(
        _relative_l2_error(leaky, expected),
        0.1,
        msg="Negative control failed: conv taps did not cross documents",
    )

  def test_causal_conv_adds_bf16_taps_in_fp32(self):
    """Tests that bf16 causal conv1d rounds an fp32 tap sum once, as F.conv1d."""
    torch.manual_seed(0)
    seq_len, channels, kernel_size = 64, 32, 4
    x = torch.randn(2, seq_len, channels).bfloat16()
    weight = torch.randn(channels, 1, kernel_size).bfloat16()
    # The products of bf16 values are exact in fp32; F.conv1d adds them in fp32.
    expected = F.conv1d(
        F.pad(x.float().transpose(1, 2), (kernel_size - 1, 0)),
        weight.float(),
        groups=channels,
    ).transpose(1, 2)
    out = gated_delta._causal_conv(  # pylint: disable=protected-access
        x.to(self.accelerator_device), weight.to(self.accelerator_device)
    ).cpu()
    self.assertEqual(out.dtype, torch.bfloat16)
    # Rounding once to bf16 is off by at most half an ulp, 2**-8 of the value.
    bound = expected.abs() * 2**-8 + 1e-5
    self.assertTrue(
        bool(((out.float() - expected).abs() <= bound).all()),
        msg="bf16 causal conv1d taps did not add in fp32",
    )
    # Negative control: adding the bf16 products in bf16 exceeds the bound.
    x_pad = F.pad(x, (0, 0, kernel_size - 1, 0))
    bf16_sum = sum(
        x_pad[:, k : k + seq_len] * weight[:, 0, k] for k in range(kernel_size)
    )
    self.assertFalse(
        bool(((bf16_sum.float() - expected).abs() <= bound).all()),
        msg="Negative control failed: the bf16 sum is within the bound",
    )

  def test_gated_delta_net_isolates_batch_sequences(self):
    """Tests that B=2 packed sequences in GatedDeltaNet equal two B=1 runs."""
    config = qwen3_5_tpu.model_registry("debugmodel", seq_len=128)
    gdn = config.layers[0].delta_net.build()
    gdn.init_states(buffer_device=torch.device("cpu"))
    gdn = gdn.to(self.accelerator_device)

    seq_len = 16
    x0 = torch.randn(seq_len, config.dim, device=self.accelerator_device)
    x1 = torch.randn(seq_len, config.dim, device=self.accelerator_device)
    x_b2 = torch.cat([x0, x1], dim=0)

    with torch.no_grad():
      with set_unflatten_seq_len(seq_len):
        out0 = gdn(x0)
        out1 = gdn(x1)
        out_b2 = gdn(x_b2)
      # Negative control: if treated as 1 sequence of length 2*seq_len, the
      # second half changes significantly because conv1d and state bleed across.
      with set_unflatten_seq_len(2 * seq_len):
        out_bleed = gdn(x_b2)

    tol = 5e-3 if self._is_tpu() else 1e-5
    test_utils.check_equivalence(
        out_b2[:seq_len].cpu(),
        out0.cpu(),
        atol=tol,
        rtol=tol,
        check_name="GDN Batch Slice 0",
    )
    test_utils.check_equivalence(
        out_b2[seq_len:].cpu(),
        out1.cpu(),
        atol=tol,
        rtol=tol,
        check_name="GDN Batch Slice 1",
    )
    self.assertGreater(
        _relative_l2_error(out_bleed[seq_len:], out1),
        0.05,
        msg="Negative control failed: GDN bleed did not change slice 1",
    )

  def test_gated_delta_net_isolates_packed_documents(self):
    """Tests that documents packed into GatedDeltaNet rows equal single runs."""
    config = qwen3_5_tpu.model_registry("debugmodel", seq_len=128)
    gdn = config.layers[0].delta_net.build()
    gdn.init_states(buffer_device=torch.device("cpu"))
    gdn = gdn.to(self.accelerator_device)

    # Two rows of 80 tokens. With 64-token chunks, documents start mid-chunk
    # and at a chunk start (64), and some span two chunks.
    rows = ((30, 34, 16), (50, 30))
    seq_len = 80
    doc_lens = [n for lens in rows for n in lens]
    starts = [sum(doc_lens[:i]) for i in range(len(doc_lens))]
    x = torch.randn(
        len(rows) * seq_len, config.dim, device=self.accelerator_device
    )
    positions = torch.cat([_packed_positions(lens) for lens in rows]).to(
        self.accelerator_device
    )

    with torch.no_grad():
      with set_unflatten_seq_len(seq_len):
        out_packed = gdn(x, positions=positions)
        out_leaky = gdn(x)
      # Without set_unflatten_seq_len, the [T] token stream is one row.
      out_stream = gdn(x, positions=positions)
      expected = []
      for s, n in zip(starts, doc_lens):
        with set_unflatten_seq_len(n):
          expected.append(gdn(x[s : s + n]))
      expected = torch.cat(expected)

    tol = 5e-3 if self._is_tpu() else 1e-5
    test_utils.check_equivalence(
        out_packed.cpu(),
        expected.cpu(),
        atol=tol,
        rtol=tol,
        check_name="GDN Packed Rows",
    )
    test_utils.check_equivalence(
        out_stream.cpu(),
        expected.cpu(),
        atol=tol,
        rtol=tol,
        check_name="GDN Packed Stream",
    )
    # Negative control: without positions, the convolution and the state leak
    # into the first tokens of each document that does not start a row.
    inner_starts = [30, 64, 130]
    self.assertGreater(
        _relative_l2_error(out_leaky[inner_starts], expected[inner_starts]),
        0.1,
        msg="Negative control failed: no GDN leak without positions",
    )
    # Config.reset_at_documents=False (pretraining) ignores positions in both
    # forward and backward: whole rows match gdn(x, positions=None).
    gdn_no_reset_cfg = dataclasses.replace(
        config.layers[0].delta_net,
        document_resets=gated_delta.GatedDeltaDocumentResets.Config(
            enabled=False
        ),
    )
    self.assertFalse(gdn_no_reset_cfg.reset_at_documents)
    gdn_no_reset = gdn_no_reset_cfg.build()
    gdn_no_reset.init_states(buffer_device=torch.device("cpu"))
    gdn_no_reset.load_state_dict(gdn.state_dict())
    gdn_no_reset = gdn_no_reset.to(self.accelerator_device)
    self.assertFalse(gdn_no_reset.reset_at_documents)

    grad_out = torch.randn_like(out_leaky)
    x_ref = x.detach().clone().requires_grad_(True)
    x_no_reset = x.detach().clone().requires_grad_(True)
    gdn.zero_grad()
    gdn_no_reset.zero_grad()
    with set_unflatten_seq_len(seq_len):
      out_ref_bwd = gdn(x_ref)
      out_no_reset = gdn_no_reset(x_no_reset, positions=positions)
    out_ref_bwd.backward(grad_out)
    out_no_reset.backward(grad_out)

    test_utils.check_equivalence(
        out_no_reset.detach().cpu(),
        out_ref_bwd.detach().cpu(),
        atol=tol,
        rtol=tol,
        check_name="GDN Without Document Resets",
    )
    grad_tol = 2e-2 if self._is_tpu() else 5e-4
    self.assertLessEqual(
        _relative_l2_error(x_no_reset.grad, x_ref.grad),
        grad_tol,
        msg="GDN reset_at_documents=False input grad mismatch",
    )
    ref_grads = dict(gdn.named_parameters())
    for name, param in gdn_no_reset.named_parameters():
      self.assertLessEqual(
          _relative_l2_error(param.grad, ref_grads[name].grad),
          grad_tol,
          msg=f"GDN reset_at_documents=False param grad mismatch for {name}",
      )

  def test_per_row_segment_ids(self):
    """Tests per-row 1-based document ids capped at max_num_segments."""
    positions = torch.cat([
        _packed_positions((2, 1, 3, 2)),  # row 0: 4 documents
        _packed_positions((5, 3)),  # row 1: 2 documents
    ])
    stream_ids = segment_ids_from_positions(positions).reshape(2, 8)
    torch.testing.assert_close(
        gated_delta.per_row_segment_ids(stream_ids, 3),
        torch.tensor(
            [[1, 1, 2, 3, 3, 3, 3, 3], [1, 1, 1, 1, 1, 2, 2, 2]],
            dtype=torch.int32,
        ),
    )
    torch.testing.assert_close(
        gated_delta.per_row_segment_ids(stream_ids, 8)[0],
        torch.tensor([1, 1, 2, 3, 3, 3, 4, 4], dtype=torch.int32),
    )
    # Non-unit document-id steps (e.g. caller-supplied sorted ids with gaps)
    # still assign 1-based contiguous segment indices instead of collapsing into
    # max_num_segments prematurely.
    gapped_ids = torch.tensor(
        [[0, 0, 5, 5, 10, 10], [7, 7, 7, 20, 20, 20]], dtype=torch.int64
    )
    torch.testing.assert_close(
        gated_delta.per_row_segment_ids(gapped_ids, 4),
        torch.tensor(
            [[1, 1, 2, 2, 3, 3], [1, 1, 1, 2, 2, 2]], dtype=torch.int32
        ),
    )
    torch.testing.assert_close(
        gated_delta.per_row_segment_ids(torch.tensor([[5], [9]]), 4),
        torch.tensor([[1], [1]], dtype=torch.int32),
    )

  def test_gated_delta_net_document_ids_reach_conv_and_recurrence(self):
    """Tests that the kernel's document ids drive the conv and recurrence."""
    config = qwen3_5_tpu.model_registry("debugmodel", seq_len=128)
    gdn = config.layers[0].delta_net.build()
    gdn.init_states(buffer_device=torch.device("cpu"))
    gdn = gdn.to(self.accelerator_device)
    dev = self.accelerator_device
    # One 80-token row of 4 documents; a kernel that keeps 2 apart must merge
    # documents 2-4 in both the convolution and the recurrence, exactly as if
    # they were one document.
    seq_len, cap = 80, 2
    x = torch.randn(seq_len, config.dim, device=dev)
    positions = _packed_positions((20, 15, 25, 20)).to(dev)
    merged = _packed_positions((20, 60)).to(dev)
    with torch.no_grad(), set_unflatten_seq_len(seq_len):
      expected = gdn(x, positions=merged)
      uncapped = gdn(x, positions=positions)
      with mock.patch.object(
          gdn.inner_gated_delta_net.kernel,
          "document_ids",
          autospec=True,
          side_effect=functools.partial(
              gated_delta.per_row_segment_ids, max_num_segments=cap
          ),
      ):
        capped = gdn(x, positions=positions)

    tol = 5e-3 if self._is_tpu() else 1e-5
    test_utils.check_equivalence(
        capped.cpu(),
        expected.cpu(),
        atol=tol,
        rtol=tol,
        check_name="GDN Capped Document Ids",
    )
    # Negative control: keeping every document apart differs at the merges.
    self.assertGreater(
        _relative_l2_error(uncapped[35:39], expected[35:39]),
        0.1,
        msg="Negative control failed: capping the documents changed nothing",
    )

  def test_use_tokamax_gated_delta(self):
    """Tests the recipe helper and override resolution for Tokamax GDN."""
    cfg = config_registry.qwen35_moe_35b()
    self.assertNotIn(
        config_registry.TOKAMAX_GATED_DELTA_OVERRIDE, cfg.override.imports
    )
    config_registry._use_tokamax_gated_delta(cfg)  # pylint: disable=protected-access
    config_registry._use_tokamax_gated_delta(cfg)  # pylint: disable=protected-access
    self.assertEqual(
        cfg.override.imports.count(
            config_registry.TOKAMAX_GATED_DELTA_OVERRIDE
        ),
        1,
    )
    # Explicit kwargs replace a bare entry, and a bare call preserves existing
    # kwargs rather than appending a second entry that resets them.
    config_registry._use_tokamax_gated_delta(  # pylint: disable=protected-access
        cfg, min_log_decay=-4.0, max_num_segments=24
    )
    config_registry._use_tokamax_gated_delta(cfg)  # pylint: disable=protected-access
    self.assertEqual(
        cfg.override.imports,
        [
            config_registry.FUSED_LOSS_OVERRIDE,
            (
                config_registry.TOKAMAX_GATED_DELTA_OVERRIDE,
                {"min_log_decay": -4.0, "max_num_segments": 24},
            ),
        ],
    )
    apply_overrides(
        OverrideConfig(imports=[cfg.override.imports[-1]]),
        cfg,
    )
    kernels = [
        layer.delta_net.inner_gated_delta_net.kernel
        for layer in cfg.model.layers
        if layer.delta_net is not None
    ]
    self.assertLen(kernels, 30)
    for kernel_cfg in kernels:
      self.assertEqual(
          type(kernel_cfg).__qualname__, "TokamaxGatedDeltaKernel.Config"
      )
      self.assertEqual(kernel_cfg.min_log_decay, -4.0)
      self.assertEqual(kernel_cfg.max_num_segments, 24)
    # On a TPU that runs the Mosaic kernels, building the recipe's model fails
    # at once (before initialization or checkpoint loading) without the KDA op.
    with (
        mock.patch.object(
            tokamax_gated_delta, "supports_current_tpu", return_value=True
        ),
        mock.patch.object(
            tokamax_gated_delta,
            "_import_kda",
            return_value=(None, ImportError("no KDA")),
        ),
    ):
      with self.assertRaisesRegex(ImportError, r"tokamax>=0\.0\.17"):
        kernels[0].build()

  def test_model_isolates_packed_documents(self):
    """Tests that documents packed into rows equal the documents run alone.

    Covers ``positions`` reaching every layer: the attention masks other
    documents, and the GatedDeltaNet restarts its convolution and state, in the
    forward pass and in every parameter gradient.
    """
    config = qwen3_5_tpu.model_registry("debugmodel", seq_len=128)
    vocab_size = 512
    config.vocab_size = vocab_size
    config.tok_embeddings.num_embeddings = vocab_size
    config.lm_head.out_features = vocab_size
    config.layers = config.layers[:4]  # 3 GatedDeltaNet + 1 attention layers.
    torch.manual_seed(0)
    model = config.build()
    model.init_states(buffer_device=torch.device("cpu"))
    # Moderate decays, as in the HF parity test: A_log's init reaches log(16),
    # with which a GatedDeltaNet forgets within a token or two (hiding state
    # leaks) and the fp32 chunk-cumulative decays grow to O(1000).
    gen = torch.Generator().manual_seed(1234)
    with torch.no_grad():
      for name, param in model.named_parameters():
        if "A_log" in name or "dt_bias" in name:
          param.copy_(0.2 * torch.randn(param.shape, generator=gen))
    model = model.to(self.accelerator_device)
    if config.enable_weight_tying:
      model.tok_embeddings.weight = model.lm_head.weight

    rows = ((30, 34, 16), (50, 30))
    seq_len = 80
    doc_lens = [n for lens in rows for n in lens]
    starts = [sum(doc_lens[:i]) for i in range(len(doc_lens))]
    gen = torch.Generator().manual_seed(7)
    tokens = torch.randint(0, vocab_size, (len(rows) * seq_len,), generator=gen)
    loss_weights = torch.randn(len(rows) * seq_len, vocab_size, generator=gen)
    positions = torch.cat([_packed_positions(lens) for lens in rows])

    def forward_backward(tokens, positions, loss_weights, row_len):
      model.zero_grad()
      with set_unflatten_seq_len(row_len):
        logits = model(
            tokens.to(self.accelerator_device),
            positions=positions.to(self.accelerator_device),
        )
      (
          logits.float() * loss_weights.to(self.accelerator_device)
      ).sum().backward()
      grads = {
          name: param.grad.detach().float().cpu()
          for name, param in model.named_parameters()
          if param.grad is not None
      }
      return logits.detach().float().cpu(), grads

    logits_packed, grads_packed = forward_backward(
        tokens, positions, loss_weights, seq_len
    )
    logits_docs, grads_docs = [], {}
    for s, n in zip(starts, doc_lens):
      logits, grads = forward_backward(
          tokens[s : s + n], torch.arange(n), loss_weights[s : s + n], n
      )
      logits_docs.append(logits)
      for name, grad in grads.items():
        grads_docs[name] = grads_docs.get(name, 0) + grad
    logits_docs = torch.cat(logits_docs)

    tol = 5e-2 if self._is_tpu() else 1e-4
    test_utils.check_equivalence(
        logits_packed,
        logits_docs,
        atol=tol,
        rtol=tol,
        check_name="Packed Documents Logits",
    )
    grad_rel_bound = 2e-2 if self._is_tpu() else 5e-4
    self.assertEqual(set(grads_packed), set(grads_docs))
    for name, grad in grads_docs.items():
      self.assertLessEqual(
          _relative_l2_error(grads_packed[name], grad),
          grad_rel_bound,
          msg=f"Packed documents gradient mismatch for {name}",
      )

    # Negative control: positions that run on across documents leak attention
    # and GatedDeltaNet state into every document that does not start a row.
    later = torch.cat([
        torch.arange(s, s + n)
        for s, n in zip(starts, doc_lens)
        if s % seq_len != 0
    ])
    with torch.no_grad(), set_unflatten_seq_len(seq_len):
      logits_unpacked = model(
          tokens.to(self.accelerator_device),
          positions=torch.arange(seq_len)
          .repeat(len(rows))
          .to(self.accelerator_device),
      )
    leak = _relative_l2_error(logits_unpacked.cpu()[later], logits_docs[later])
    self.assertGreater(
        leak,
        0.01,
        msg="Negative control failed: unpacked positions did not leak",
    )

  def test_model_computes_segment_ids_once(self):
    """Tests that the model derives the document ids once for all layers.

    ``Qwen35Model.forward`` computes ``segment_ids_from_positions(positions)``
    for a 1-D token stream and passes the ids to every TPU layer, so the
    GatedDeltaNet layers no longer derive their own. The logits and every
    parameter gradient keep their bit patterns compared with the per-layer
    path.
    """
    num_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    self.addCleanup(torch.set_num_threads, num_threads)
    config = qwen3_5_tpu.model_registry("debugmodel", seq_len=128)
    vocab_size = 512
    config.vocab_size = vocab_size
    config.tok_embeddings.num_embeddings = vocab_size
    config.lm_head.out_features = vocab_size
    config.layers = config.layers[:4]  # 3 GatedDeltaNet + 1 attention layers.
    torch.manual_seed(0)
    model = config.build()
    model.init_states(buffer_device=torch.device("cpu"))
    if config.enable_weight_tying:
      model.tok_embeddings.weight = model.lm_head.weight

    rows = ((30, 34, 16), (50, 30))
    seq_len = 80
    gen = torch.Generator().manual_seed(7)
    tokens = torch.randint(0, vocab_size, (len(rows) * seq_len,), generator=gen)
    positions = torch.cat([_packed_positions(lens) for lens in rows])

    def forward_backward():
      model.zero_grad()
      with set_unflatten_seq_len(seq_len):
        logits = model(tokens, positions=positions)
      logits.float().square().sum().backward()
      grads = [
          param.grad.detach().clone()
          for param in model.parameters()
          if param.grad is not None
      ]
      return [logits.detach(), *grads]

    with mock.patch.object(
        qwen3_5_model,
        "segment_ids_from_positions",
        wraps=segment_ids_from_positions,
    ) as in_model, mock.patch.object(
        gated_delta,
        "segment_ids_from_positions",
        wraps=segment_ids_from_positions,
    ) as in_gdn:
      once = forward_backward()
    in_model.assert_called_once()
    in_gdn.assert_not_called()

    with mock.patch.object(
        tpu_model.TpuQwen35TransformerBlock, "accepts_segment_ids", False
    ), mock.patch.object(
        gated_delta,
        "segment_ids_from_positions",
        wraps=segment_ids_from_positions,
    ) as in_gdn_per_layer:
      per_layer = forward_backward()
    # Negative control: without the model's ids, every GatedDeltaNet layer
    # derives them from `positions` itself.
    self.assertEqual(in_gdn_per_layer.call_count, 3)
    self.assertEqual(len(once), len(per_layer))
    for i, (actual, expected) in enumerate(zip(once, per_layer, strict=True)):
      self.assertTrue(
          torch.equal(
              actual.contiguous().view(torch.uint8),
              expected.contiguous().view(torch.uint8),
          ),
          msg=f"output {i} differs from the per-layer path",
      )

  def test_gated_delta_net_uses_given_segment_ids(self):
    """Tests ``TpuInnerGatedDeltaNet`` with ``segment_ids`` from the model.

    Given ``segment_ids``, the layer uses them instead of deriving them from
    ``positions`` (same output), and it rejects ids that do not cover every
    token.
    """
    config = qwen3_5_tpu.model_registry("debugmodel", seq_len=128)
    gdn = config.layers[0].delta_net.build()
    gdn.init_states(buffer_device=torch.device("cpu"))
    seq_len = 32
    torch.manual_seed(0)
    x = torch.randn(seq_len, config.dim)
    positions = _packed_positions((10, 22))
    with torch.no_grad(), set_unflatten_seq_len(seq_len):
      from_positions = gdn(x, positions=positions)
      with mock.patch.object(
          gated_delta,
          "segment_ids_from_positions",
          wraps=segment_ids_from_positions,
      ) as derive:
        given = gdn(
            x,
            positions=positions,
            segment_ids=segment_ids_from_positions(positions),
        )
      derive.assert_not_called()
      self.assertTrue(torch.equal(given, from_positions))
      with self.assertRaisesRegex(ValueError, "one segment id per token"):
        gdn(
            x,
            positions=positions,
            segment_ids=segment_ids_from_positions(positions)[:-1],
        )

  def test_gated_delta_net_drops_given_segment_ids_without_document_resets(
      self,
  ):
    """Tests given ``segment_ids`` with ``document_resets.enabled=False``.

    Like ``positions``, they are dropped, so the row runs as one stream.
    """
    config = qwen3_5_tpu.model_registry("debugmodel", seq_len=128)
    gdn_cfg = dataclasses.replace(
        config.layers[0].delta_net,
        document_resets=gated_delta.GatedDeltaDocumentResets.Config(
            enabled=False
        ),
    )
    gdn = gdn_cfg.build()
    gdn.init_states(buffer_device=torch.device("cpu"))
    seq_len = 32
    torch.manual_seed(0)
    x = torch.randn(seq_len, config.dim)
    positions = _packed_positions((10, 22))
    with torch.no_grad(), set_unflatten_seq_len(seq_len):
      stream = gdn(x)
      given = gdn(
          x,
          positions=positions,
          segment_ids=segment_ids_from_positions(positions),
      )
    self.assertTrue(torch.equal(given, stream))

  def test_gated_delta_net_given_segment_ids_go_through_document_ids(self):
    """Tests given ``segment_ids`` with a kernel that merges documents.

    ``TokamaxGatedDeltaKernel.document_ids`` keeps only the first
    ``max_num_segments`` documents of a row apart (here on its XLA path on
    CPU). Ids from the model must be merged in the convolution and the
    recurrence like the ids the layer derives from ``positions``.
    """
    config = qwen3_5_tpu.model_registry("debugmodel", seq_len=128)
    gdn_cfg = copy.deepcopy(config.layers[0].delta_net)
    gdn_cfg.inner_gated_delta_net.kernel = (
        tokamax_gated_delta.TokamaxGatedDeltaKernel.Config(max_num_segments=2)
    )
    gdn = gdn_cfg.build()
    gdn.init_states(buffer_device=torch.device("cpu"))
    seq_len = 32
    torch.manual_seed(0)
    x = torch.randn(seq_len, config.dim)
    positions = _packed_positions((6, 5, 7, 6, 8))  # 5 documents, 2 kept apart.
    with torch.no_grad(), set_unflatten_seq_len(seq_len):
      from_positions = gdn(x, positions=positions)
      given = gdn(
          x,
          positions=positions,
          segment_ids=segment_ids_from_positions(positions),
      )
    self.assertTrue(torch.equal(given, from_positions))

  def test_attention_isolates_packed_documents(self):
    """Tests that TpuQwen35Attention isolates packed documents via positions."""
    config = qwen3_5_tpu.model_registry("debugmodel", seq_len=128)
    attn = config.layers[3].attention.build()
    attn.init_states(buffer_device=torch.device("cpu"))
    attn = attn.to(self.accelerator_device)

    len_a, len_b = 7, 9
    seq_len = len_a + len_b
    x = torch.randn(seq_len, config.dim, device=self.accelerator_device)
    positions_packed = torch.cat([
        torch.arange(len_a, device=self.accelerator_device),
        torch.arange(len_b, device=self.accelerator_device),
    ])
    positions_unpacked = torch.arange(seq_len, device=self.accelerator_device)

    with torch.no_grad():
      with set_unflatten_seq_len(seq_len):
        out_packed = attn(x, None, positions_packed)
        out_unpacked = attn(x, None, positions_unpacked)
      with set_unflatten_seq_len(len_a):
        out_a = attn(
            x[:len_a],
            None,
            torch.arange(len_a, device=self.accelerator_device),
        )
      with set_unflatten_seq_len(len_b):
        out_b = attn(
            x[len_a:],
            None,
            torch.arange(len_b, device=self.accelerator_device),
        )

    tol = 5e-3 if self._is_tpu() else 1e-5
    test_utils.check_equivalence(
        out_packed[:len_a].cpu(),
        out_a.cpu(),
        atol=tol,
        rtol=tol,
        check_name="Packed Doc A",
    )
    test_utils.check_equivalence(
        out_packed[len_a:].cpu(),
        out_b.cpu(),
        atol=tol,
        rtol=tol,
        check_name="Packed Doc B",
    )
    self.assertGreater(
        _relative_l2_error(out_unpacked[len_a:], out_b),
        0.1,
        msg="Negative control failed: unpacked positions did not change Doc B",
    )

  def test_splash_attention_matches_sdpa_on_packed_documents(self):
    """Tests Splash Attention patch on TpuQwen35Attention vs CPU SDPA."""
    if not self._is_tpu():
      self.skipTest("Splash Attention is a TPU-only Pallas kernel.")
    config = qwen3_5_tpu.model_registry("debugmodel")
    batch, seq_len = 2, 256
    attn_cpu = config.layers[3].attention.build()
    attn_cpu.init_states(buffer_device=torch.device("cpu"))
    attn_cpu = attn_cpu.cpu()
    attn_tpu = copy.deepcopy(attn_cpu).to(self.accelerator_device)

    sa_config = SplashAttentionKernelConfig(
        use_splash_attention_kernel=True,
        sa_block_q=128,
        sa_block_kv=128,
        sa_block_kv_compute=128,
        sa_block_q_dkv=128,
        sa_block_kv_dkv=128,
        sa_block_kv_dkv_compute=128,
        sa_block_q_dq=128,
        sa_block_kv_dq=128,
    )
    workarounds.use_splash_attention_patch(attn_tpu, sa_config)

    x_cpu, x_tpu = self._create_input_tensor_cpu_device(
        (batch * seq_len, config.dim), requires_grad=True
    )
    positions_cpu = torch.cat([
        torch.arange(100),
        torch.arange(seq_len - 100),
        torch.arange(seq_len),
    ])
    positions_tpu = positions_cpu.to(self.accelerator_device)

    with set_unflatten_seq_len(seq_len):
      out_cpu = attn_cpu(x_cpu, None, positions_cpu)
      out_tpu = attn_tpu(x_tpu, None, positions_tpu)
      with torch.no_grad():
        out_cpu_unpacked = attn_cpu(
            x_cpu, None, torch.arange(seq_len).repeat(batch)
        )

    self.assertGreater(_relative_l2_error(out_cpu_unpacked, out_cpu), 0.1)
    self.assertLessEqual(_relative_l2_error(out_tpu, out_cpu), 1e-2)

    grad_out = torch.randn_like(out_cpu)
    out_cpu.backward(grad_out)
    out_tpu.backward(grad_out.to(self.accelerator_device))
    self.assertLessEqual(_relative_l2_error(x_tpu.grad, x_cpu.grad), 2.5e-2)

  def test_flavors_and_registry(self):
    """Tests the 35B-A3B geometry and the TPU modules of every flavor."""
    moe_35b = qwen3_5_tpu.model_registry("35B-A3B")
    self.assertLen(moe_35b.layers, 40)
    self.assertEqual(moe_35b.dim, 2048)
    self.assertEqual(moe_35b.vocab_size, 248320)
    attn_layers = [l for l in moe_35b.layers if l.attention is not None]
    self.assertLen(attn_layers, 10)
    self.assertEqual(attn_layers[0].attention.head_dim, 256)
    self.assertEqual(attn_layers[0].attention.n_heads, 16)
    self.assertEqual(attn_layers[0].attention.n_kv_heads, 2)
    self.assertEqual(moe_35b.layers[0].moe.num_experts, 256)
    self.assertEqual(moe_35b.layers[0].moe.router.top_k, 8)

    for flavor in ("debugmodel", "debugmodel_moe", "35B-A3B"):
      with self.subTest(flavor=flavor):
        model_cfg = qwen3_5_tpu.model_registry(flavor)
        self.assertIsNone(model_cfg.vision_encoder)
        for layer in model_cfg.layers:
          self.assertIsInstance(
              layer, tpu_model.TpuQwen35TransformerBlock.Config
          )
          if layer.attention is not None:
            self.assertIsInstance(
                layer.attention, tpu_model.TpuQwen35Attention.Config
            )
            self.assertIsInstance(
                layer.attention.inner_attention,
                SlidingWindowScaledDotProductInnerAttention.Config,
            )
          else:
            self.assertIsInstance(
                layer.delta_net, gated_delta.TpuGatedDeltaNet.Config
            )
            self.assertIsInstance(
                layer.delta_net.inner_gated_delta_net,
                gated_delta.TpuInnerGatedDeltaNet.Config,
            )
            self.assertIsInstance(
                layer.delta_net.norm, gated_delta.TpuRMSNormGated.Config
            )
            for conv in (
                layer.delta_net.conv_q,
                layer.delta_net.conv_k,
                layer.delta_net.conv_v,
            ):
              self.assertIn("weight", conv.param_init or {})
          if layer.moe is not None:
            self.assertIsNone(layer.moe.load_balance_coeff)

    with self.assertRaisesRegex(ValueError, "attn_backend='sdpa'"):
      qwen3_5_tpu.model_registry("debugmodel", attn_backend="flex")
    with self.assertRaisesRegex(ValueError, "exceeds max context length"):
      qwen3_5_tpu.model_registry("debugmodel", seq_len=262145)

  def _assert_uses_tpu_moe_kernels(
      self, model_config, *, tile_m: int = 256
  ) -> None:
    """Asserts that `_use_tpu_moe_kernels` reached every MoE layer.

    Args:
      model_config: The model config to check.
      tile_m: The expected grouped-matmul and dWeight row tile.
    """
    num_moe = sum(layer.moe is not None for layer in model_config.layers)
    experts = [
        c for _, c, _, _ in model_config.traverse(TpuGroupedExperts.Config)
    ]
    dispatchers = [
        c
        for _, c, _, _ in model_config.traverse(
            TpuAllToAllTokenDispatcher.Config
        )
    ]
    # A traversal that stops matching would silently drop the kernels.
    self.assertGreater(num_moe, 0)
    self.assertLen(experts, num_moe)
    self.assertLen(dispatchers, num_moe)
    for experts_config in experts:
      self.assertTrue(experts_config.use_pallas_grouped_mm)
      self.assertTrue(experts_config.use_pallas_paired_grouped_mm)
      self.assertTrue(experts_config.use_kernel_native_weight_layout)
      self.assertEqual(experts_config.pallas_grouped_mm_tile_m, tile_m)
      self.assertEqual(
          experts_config.pallas_grouped_mm_tgmm_tiling, (tile_m, 0, 0)
      )
    for dispatcher in dispatchers:
      self.assertTrue(dispatcher.fuse_route_score_backward)

  def test_tpu_moe_kernels_debug_recipe(self):
    """Tests that the debug recipe selects the 35B recipe's expert kernels."""
    cfg = config_registry.qwen35_moe_debugmodel_tpu_moe_kernels()
    self._assert_uses_tpu_moe_kernels(cfg.model)

  def test_35b_recipe(self):
    """Tests the 35B-A3B recipe, also as parsed from the command line."""
    cfg = config_registry.qwen35_moe_35b()
    self.assertLen(cfg.model.layers, 40)
    self.assertEqual(cfg.training.dtype, "float32")
    self.assertEqual(cfg.training.mixed_precision_param, "bfloat16")
    self.assertEqual(cfg.training.mixed_precision_reduce, "float32")
    self.assertTrue(cfg.parallelism.use_simple_fsdp)
    self.assertEqual(cfg.parallelism.fsdp_reshard_after_forward, "always")
    self.assertTrue(cfg.compile.compile_grad_norm)
    self.assertEqual(cfg.tpu_config.eager_mode, "DEFER_AND_FUSE")
    self._assert_uses_tpu_moe_kernels(cfg.model)
    splash = cfg.splash_attention_kernel
    self.assertTrue(splash.use_splash_attention_kernel)
    self.assertEqual(
        (
            splash.sa_block_q,
            splash.sa_block_kv,
            splash.sa_block_q_dkv,
            splash.sa_block_kv_dkv,
            splash.sa_block_q_dq,
            splash.sa_block_kv_dq,
        ),
        (1024,) * 6,
    )
    self.assertIsInstance(cfg.loss, PallasCrossEntropyLoss.Config)
    self.assertEqual(
        (cfg.loss.b_block_size, cfg.loss.h_block_size, cfg.loss.v_block_size),
        (1024, 512, 2048),
    )
    self.assertIn(config_registry.FUSED_LOSS_OVERRIDE, cfg.override.imports)
    self.assertEqual(
        cfg.libtpu_init_flags, {"xla_tpu_scoped_vmem_limit_kib": "65472"}
    )
    with torch.device("meta"):
      model = cfg.model.build()
    self.assertLen(model.layers, 40)
    self.assertIsInstance(
        model.layers["0"].moe.routed_experts.inner_experts, TpuGroupedExperts
    )

    parsed = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3_5",
        "--config=qwen35_moe_35b",
        "--training.num_tokens_per_microbatch_per_dp_rank=8192",
    ])
    self.assertLen(parsed.model.layers, 40)
    self.assertEqual(
        parsed.training.num_tokens_per_microbatch_per_dp_rank, 8192
    )
    self.assertIsInstance(parsed.loss, PallasCrossEntropyLoss.Config)
    self.assertEqual(
        parsed.libtpu_init_flags, {"xla_tpu_scoped_vmem_limit_kib": "65472"}
    )

  def test_35b_benchmark_graph_trainer_config(self):
    """Tests the benchmark recipe as train.py hands it to TpuGraphTrainer."""
    gt_cfg = config_registry.qwen35_moe_35b_split_tokamax_benchmark()
    self.assertIsInstance(gt_cfg, TpuGraphTrainer.Config)
    self.assertIs(type(gt_cfg)._owner, TpuGraphTrainer)
    apply_tpu_graph_trainer_model_transforms(gt_cfg)
    self.assertIsInstance(gt_cfg.model, gt_qwen3_5.TpuGraphTrainerQwen35Model.Config)
    self.assertEqual(gt_cfg.compile.memory_policy, "tpu_selective")
    self.assertIsInstance(gt_cfg.loss, PallasCrossEntropyLoss.Config)
    self.assertEqual(
        (
            gt_cfg.loss.b_block_size,
            gt_cfg.loss.h_block_size,
            gt_cfg.loss.v_block_size,
        ),
        (1024, 2048, 640),
    )
    # The conversion re-wraps the model config: the kernels and GDN reset
    # setting must survive it.
    self._assert_uses_tpu_moe_kernels(gt_cfg.model, tile_m=512)
    self.assertEqual(
        [
            d.reset_at_documents
            for _, d, _, _ in gt_cfg.model.traverse(
                gated_delta.TpuGatedDeltaNet.Config
            )
        ],
        [False] * 30,
    )
    splitter = GraphSplitter.from_trainer_config(
        gt_cfg,
        optimizer_in_graph=(gt_cfg.compile.optimizer_compile == "in_graph"),
    )
    self.assertTrue(splitter.enabled)
    self.assertEqual(splitter.n_layers, 40)

  def test_graph_trainer_debug_recipe(self):
    """Tests the GraphTrainer debug recipe's split and selective remat."""
    gt_cfg = config_registry.graph_trainer_qwen35_moe_debugmodel()
    self.assertIsInstance(gt_cfg, TpuGraphTrainer.Config)
    apply_tpu_graph_trainer_model_transforms(gt_cfg)
    self.assertIsInstance(gt_cfg.model, gt_qwen3_5.TpuGraphTrainerQwen35Model.Config)
    self.assertLen(gt_cfg.model.layers, 4)
    self.assertNotIn(
        config_registry.TOKAMAX_GATED_DELTA_OVERRIDE, gt_cfg.override.imports
    )
    compile_cfg = gt_cfg.compile
    self.assertEqual(compile_cfg.mode, "aot_fx_trace")
    self.assertEqual(compile_cfg.memory_policy, "tpu_selective")
    self.assertEqual(compile_cfg.save_regions, ("moe.routing",))
    self.assertEqual(compile_cfg.graph_split.forward_layers_per_executable, 1)
    self.assertEqual(compile_cfg.graph_split.backward_layers_per_executable, 1)
    splitter = GraphSplitter.from_trainer_config(
        gt_cfg,
        optimizer_in_graph=(compile_cfg.optimizer_compile == "in_graph"),
    )
    self.assertTrue(splitter.enabled)
    self.assertEqual(splitter.n_layers, 4)
    parsed = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3_5",
        "--config=graph_trainer_qwen35_moe_debugmodel",
    ])
    self.assertIsInstance(parsed, TpuGraphTrainer.Config)

  def test_graph_trainer_parallelize_rejects_tp_pp(self):
    """Tests that TP and PP fail before the model is touched (CP and EP run)."""
    for name in ("tp", "pp"):
      enabled = dict(
          tp_enabled=False,
          cp_enabled=False,
          pp_enabled=False,
          ep_enabled=False,
      )
      enabled[f"{name}_enabled"] = True
      with (
          self.subTest(name),
          self.assertRaisesRegex(NotImplementedError, "TP or PP"),
      ):
        gt_qwen3_5.parallelize_qwen3_5(
            None,
            parallelism_context=SimpleNamespace(**enabled),
            training=None,
            parallelism=None,
            compile_config=None,
            ac_config=None,
            dump_folder="",
        )

  def test_graph_trainer_parallelize_ep_requires_simplefsdp(self):
    """Tests that GraphTrainer EP without SimpleFSDP fails before the model is touched."""
    parallelism_context = SimpleNamespace(
        tp_enabled=False, cp_enabled=False, pp_enabled=False, ep_enabled=True
    )
    with self.assertRaisesRegex(NotImplementedError, "EP requires SimpleFSDP"):
      gt_qwen3_5.parallelize_qwen3_5(
          None,
          parallelism_context=parallelism_context,
          training=None,
          parallelism=SimpleNamespace(use_simple_fsdp=False),
          compile_config=None,
          ac_config=None,
          dump_folder="",
      )

  def _moe_debug_trainer_config(self, *args, config="qwen35_moe_debugmodel"):
    """Parses ``config`` (``qwen35_moe_debugmodel``) with extra CLI ``args``."""
    return ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3_5",
        f"--config={config}",
        *args,
    ])

  def test_ep1_update_from_config_matches_upstream(self):
    """At EP=1 the TPU model config updates exactly like upstream Qwen3.5."""
    tpu_cfg = self._moe_debug_trainer_config()
    upstream_cfg = self._moe_debug_trainer_config()
    batch_sizes = dict(global_batch_size=1, local_global_batch_size=1)
    tpu_cfg.model.update_from_config(config=tpu_cfg, **batch_sizes)
    upstream_cfg.model.set_sharding_(upstream_cfg.parallelism)

    def without_addresses(config):
      return re.sub(r" at 0x[0-9a-f]+", "", repr(config))

    self.assertEqual(
        without_addresses(tpu_cfg.model),
        without_addresses(upstream_cfg.model),
    )
    self.assertIsInstance(
        tpu_cfg.model.build(), tpu_model.TpuQwen35Model
    )

  def test_ep2_update_from_config_uses_auto_transport_and_cli_overrides(self):
    """At EP=2 the routed experts default to `ep_transport='auto'` and honor CLI overrides."""
    cfg = self._moe_debug_trainer_config("--parallelism.expert_parallel_degree=2")
    model_config = cfg.model
    model_config.update_from_config(
        config=cfg, global_batch_size=1, local_global_batch_size=1
    )
    routed = [c for _, c, _, _ in model_config.traverse(RoutedExperts.Config)]
    dispatchers = [
        c for _, c, _, _ in model_config.traverse(AllToAllTokenDispatcher.Config)
    ]
    grouped = [c for _, c, _, _ in model_config.traverse(TpuGroupedExperts.Config)]
    self.assertTrue(routed)
    self.assertTrue(dispatchers)
    for experts in routed:
      self.assertIsInstance(experts, TpuRoutedExperts.Config)
      self.assertFalse(experts.scale_before_down_proj)
    for dispatcher in dispatchers:
      self.assertIsInstance(dispatcher, TpuAllToAllTokenDispatcher.Config)
      self.assertEqual(dispatcher.ep_transport, "auto")
      self.assertIsNone(dispatcher.ep_capacity_factor)
    for experts in grouped:
      self.assertFalse(experts.use_pallas_paired_grouped_mm)
      self.assertFalse(experts.use_pallas_grouped_mm)
    self.assertIsInstance(model_config.build(), tpu_model.TpuQwen35Model)

    # Routing weights before W2 need the Pallas grouped matmuls, and the EP
    # config update says so instead of switching kernels.
    native_cfg = self._moe_debug_trainer_config(
        "--parallelism.expert_parallel_degree=2",
        "--tpu_config.ep_scale_before_down_proj=True",
    )
    with self.assertRaisesRegex(ValueError, "use_pallas_grouped_mm"):
      native_cfg.model.update_from_config(
          config=native_cfg, global_batch_size=1, local_global_batch_size=1
      )

    roe_cfg = self._moe_debug_trainer_config(
        "--parallelism.expert_parallel_degree=2",
        "--tpu_config.ep_transport=ring_of_experts",
        "--tpu_config.ep_scale_before_down_proj=True",
        "--tpu_config.ep_capacity_factor=1.5",
        "--tpu_config.ep_token_chunks=4",
        "--tpu_config.ep_max_inflight_chunks=3",
        config="qwen35_moe_debugmodel_pallas_gmm",
    )
    roe_cfg.model.update_from_config(
        config=roe_cfg, global_batch_size=1, local_global_batch_size=1
    )
    for _, experts, _, _ in roe_cfg.model.traverse(
        TpuRoutedExperts.Config
    ):
      self.assertTrue(experts.scale_before_down_proj)
      self.assertEqual(experts.num_token_chunks, 4)
      self.assertEqual(experts.max_inflight_chunks, 3)
    for _, experts, _, _ in roe_cfg.model.traverse(
        TpuGroupedExperts.Config
    ):
      self.assertTrue(experts.use_pallas_grouped_mm)
      self.assertFalse(experts.use_pallas_paired_grouped_mm)
      self.assertEqual(experts.pallas_grouped_mm_tile_m, 256)
    for _, dispatcher, _, _ in roe_cfg.model.traverse(
        TpuAllToAllTokenDispatcher.Config
    ):
      self.assertEqual(dispatcher.ep_transport, "ring_of_experts")
      self.assertEqual(dispatcher.ep_capacity_factor, 1.5)
      self.assertFalse(dispatcher.fuse_route_score_backward)

  def test_ring_of_experts_tpu_fx_trace_and_regions(self):
    """Ring-of-Experts traces without host syncs on TPU and tags remat regions."""
    if not self._is_tpu():
      self.skipTest("Traces Pallas TensorCore Ring-of-Experts custom ops on TPU.")
    from torchtitan.experiments.graph_trainer.make_fx_tracer import (  # pylint: disable=g-import-not-at-top
        minimal_fx_tracer,
    )
    from torchtitan.experiments.tpu.graph_trainer.tpu_memory_policy import (  # pylint: disable=g-import-not-at-top
        select_ep_dispatch,
        select_route_permutations,
    )

    dev = self.accelerator_device
    num_experts, ep_size, top_k, tokens_per_rank, dim = 8, 2, 2, 1024, 128
    mock_pg = SimpleNamespace(group_name="ep_roe_pg", size=lambda: ep_size)
    holder = torch.nn.Module()
    holder.register_buffer(
        "_ep_local_rank",
        torch.zeros((1,), dtype=torch.long, device=dev),
        persistent=False,
    )

    for scale_before_w2, cap_factor, expected_cap in (
        (False, None, ep_size * tokens_per_rank * top_k),
        (True, None, ep_size * tokens_per_rank * top_k),
        # int(2048 * 1.25) = 2560 rounds up to 3072, a multiple of the
        # Pallas combine backward's 1024-row block (< worst case 4096).
        (True, 1.25, 3072),
    ):
      disp = TpuAllToAllTokenDispatcher.Config(
          num_experts=num_experts,
          top_k=top_k,
          fuse_route_score_backward=not scale_before_w2,
          ep_transport="ring_of_experts",
          ep_capacity_factor=cap_factor,
      ).build()
      if scale_before_w2:
        disp.enable_row_scale_dispatch()
      disp.ep_mesh = SimpleNamespace(  # pyrefly: ignore[bad-assignment]
          size=lambda: ep_size,
          get_local_rank=lambda: 0,
          get_group=lambda: mock_pg,
          device_type="tpu",
      )
      disp.init_buffer()
      disp.bind_ep_rank_holder(holder)

      x_in = torch.randn(
          tokens_per_rank, dim, device=dev, dtype=torch.bfloat16, requires_grad=True
      )
      scores_in = (
          0.1 + torch.rand(tokens_per_rank, top_k, device=dev, dtype=torch.float32)
      ).requires_grad_(True)
      ids_in = torch.randint(0, num_experts, (tokens_per_rank, top_k), device=dev)
      counts_in = torch.zeros(num_experts, dtype=torch.int32, device=dev)

      def step(x, scores, ids, counts):
        h, gs, meta = disp.dispatch(x, scores, ids, counts)
        assert h.shape == (expected_cap, dim)
        assert meta.dropped_count is not None
        if scale_before_w2:
          h = (h.float() * meta.row_scale_R.unsqueeze(-1)).to(h.dtype)
          meta = dataclasses.replace(meta, row_scale_applied=True)
        out = disp.combine(h * 2.0, meta, x)
        dx, dscores = torch.autograd.grad(out.float().sum(), (x, scores))
        return gs, meta.dropped_count, out, dx, dscores

      # Trace as TpuGraphTrainer does: module buffers, here the EP rank, are
      # graph inputs. Under EP > 1, dispatch refuses a rank baked in as a constant.
      gm = minimal_fx_tracer(step, module=holder)(
          x_in, scores_in, ids_in, counts_in
      ).gm
      self.assertIsNone(disp.last_dropped_count)
      op_names = [
          str(n.target) for n in gm.graph.nodes if n.op == "call_function"
      ]
      self.assertFalse(any("local_scalar_dense" in name for name in op_names))
      self.assertTrue(any("_all_gather_dim" in name for name in op_names))
      self.assertTrue(any("_reduce_scatter_dim" in name for name in op_names))
      ep_disp_saved = select_ep_dispatch(gm)
      self.assertGreaterEqual(len(ep_disp_saved), 2)
      route_saved = select_route_permutations(gm)
      self.assertGreaterEqual(len(route_saved), 1)
      self.assertFalse(
          any("roe_routing_metadata" in str(n.target) for n in route_saved)
      )

  def test_ring_of_experts_pallas_tc_capacity_overflow_matches_reference(self):
    """Pallas TC Ring-of-Experts with ep_capacity_factor matches the PyTorch reference under overflow."""
    if not self._is_tpu():
      self.skipTest("Runs Pallas TensorCore Ring-of-Experts custom ops on TPU.")
    from torchtitan.experiments.tpu.components import (  # pylint: disable=g-import-not-at-top
        token_dispatcher as td_mod,
    )
    from torchtitan.experiments.tpu.testing.roe_reference import (  # pylint: disable=g-import-not-at-top
        ReferenceRoETokenDispatcher,
    )

    dev = self.accelerator_device
    num_experts, ep_size, top_k, tokens_per_rank, dim = 4, 2, 2, 1024, 128
    # Balanced rows = 2048; factor 1.0 -> cap = 2048 (< worst case 4096). It
    # is already a multiple of the kernel's 1024-row block, so the production
    # dispatcher (which rounds) and the reference (which does not) agree.
    cap_factor = 1.0
    expected_cap = 2048

    torch.manual_seed(2026)
    global_x = torch.randn(
        ep_size * tokens_per_rank, dim, device=dev, dtype=torch.bfloat16
    )
    global_scores = 0.1 + torch.rand(
        ep_size * tokens_per_rank, top_k, device=dev, dtype=torch.float32
    )
    # Skew routing so rank 0 (experts 0, 1) receives > 2048 routes.
    global_ids = torch.zeros(
        (ep_size * tokens_per_rank, top_k), dtype=torch.int32, device=dev
    )
    global_ids[:640, 0] = 0
    global_ids[640:1760, 0] = 1
    global_ids[1760:, 0] = 2
    global_ids[:1120, 1] = 1
    global_ids[1120:1680, 1] = 2
    global_ids[1680:, 1] = 3
    # Rank 0: expert 0 has 640 routes, expert 1 has 1120 + 1120 = 2240; 2048
    # kept (640 + 1408), 832 dropped. Rank 1: 848 + 368 = 1216, none dropped.
    grad_upstream = torch.randn(
        tokens_per_rank, dim, device=dev, dtype=torch.bfloat16
    )

    mock_pg = SimpleNamespace(group_name="ep_roe_cap_pg", size=lambda: ep_size)
    fake_mesh = SimpleNamespace(
        size=lambda: ep_size,
        get_local_rank=lambda: 0,
        get_group=lambda: mock_pg,
        device_type="tpu",
    )

    for rank in (0, 1):
      holder = torch.nn.Module()
      holder.register_buffer(
          "_ep_local_rank",
          torch.tensor([rank], dtype=torch.long, device=dev),
          persistent=False,
      )
      s_self = slice(rank * tokens_per_rank, (rank + 1) * tokens_per_rank)
      s_peer = slice(
          (1 - rank) * tokens_per_rank, (2 - rank) * tokens_per_rank
      )

      for scale_before_w2 in (False, True):
        outs = {}
        for name, config_cls in (
            ("pallas", TpuAllToAllTokenDispatcher.Config),
            ("reference", ReferenceRoETokenDispatcher.Config),
        ):
          x_local = global_x[s_self].clone().requires_grad_(True)
          x_peer = global_x[s_peer].clone().requires_grad_(True)
          sc_local = global_scores[s_self].clone().requires_grad_(True)
          sc_peer = global_scores[s_peer].clone().requires_grad_(True)

          def _fake_ag_apply(t, _mesh, _pg):
            peer = x_peer if t.shape[1] == dim else sc_peer
            return (
                torch.cat([t, peer], dim=0)
                if rank == 0
                else torch.cat([peer, t], dim=0)
            )

          def _fake_rs_apply(g, _mesh, _pg):
            return g[s_self]

          disp = config_cls(
              num_experts=num_experts,
              top_k=top_k,
              ep_transport="ring_of_experts",
              ep_capacity_factor=cap_factor,
              fuse_route_score_backward=not scale_before_w2,
          ).build()
          if scale_before_w2:
            disp.enable_row_scale_dispatch()
          disp.ep_mesh = fake_mesh  # pyrefly: ignore[bad-assignment]
          disp.init_buffer()
          disp.bind_ep_rank_holder(holder)

          with (
              mock.patch.object(
                  td_mod, "_ep_all_gather_impl", lambda _op, _m, _pg: global_ids
              ),
              mock.patch.object(td_mod._EpAllGather, "apply", _fake_ag_apply),
              mock.patch.object(
                  td_mod._EpReduceScatter, "apply", _fake_rs_apply
              ),
          ):
            routed_in, counts_e, meta = disp.dispatch(
                x_local,
                sc_local,
                global_ids[s_self],
                torch.zeros(num_experts, dtype=torch.int32, device=dev),
            )
            self.assertEqual(routed_in.shape, (expected_cap, dim))
            if name == "pallas":
              self.assertIsInstance(meta, td_mod.TpuRoEDispatchMetadata)
            else:
              self.assertNotIsInstance(meta, td_mod.TpuRoEDispatchMetadata)
            if scale_before_w2:
              routed_mid = (
                  routed_in.float() * meta.row_scale_R.unsqueeze(-1)
              ).to(routed_in.dtype)
              meta = dataclasses.replace(meta, row_scale_applied=True)
            else:
              routed_mid = routed_in
            combined = disp.combine(routed_mid * 1.75, meta, x_local)
            combined.backward(grad_upstream)

          outs[name] = (
              counts_e.cpu(),
              int(meta.valid_count.item()),
              int(meta.dropped_count.item()),
              combined.detach().float().cpu(),
              x_local.grad.detach().float().cpu(),
              x_peer.grad.detach().float().cpu(),
              sc_local.grad.detach().float().cpu(),
              sc_peer.grad.detach().float().cpu(),
          )

        tc_res = outs["pallas"]
        py_res = outs["reference"]
        self.assertTrue(torch.equal(tc_res[0], py_res[0]))
        self.assertEqual(tc_res[1], py_res[1])
        self.assertEqual(tc_res[2], py_res[2])
        if rank == 0:
          self.assertEqual(tc_res[0].tolist(), [640, 1408])
          self.assertEqual(tc_res[1], 2048)
          self.assertEqual(tc_res[2], 832)
        else:
          self.assertEqual(tc_res[0].tolist(), [848, 368])
          self.assertEqual(tc_res[1], 1216)
          self.assertEqual(tc_res[2], 0)
        for tc_t, py_t in zip(tc_res[3:], py_res[3:], strict=True):
          torch.testing.assert_close(tc_t, py_t, rtol=2e-2, atol=2e-2)


  def test_35b_recipes(self):
    """Tests the 35B-A3B recipes, their TPU kernels and MFU accounting."""
    gt_cfg_model = gt_qwen3_5.model_registry("35B-A3B")
    self.assertIsInstance(gt_cfg_model, gt_qwen3_5.TpuGraphTrainerQwen35Model.Config)

    self.assertNotIn(
        config_registry.TOKAMAX_GATED_DELTA_OVERRIDE,
        config_registry.qwen35_moe_35b().override.imports,
    )

    # The benchmark recipe: ZeRO-3, graph split (2 layers per executable),
    # fused AdamW outside the graph, Tokamax GatedDeltaNet, Pallas MoE / CE
    # kernels, and Splash attention.
    bench_cfg = config_registry.qwen35_moe_35b_split_tokamax_benchmark()
    self.assertIsInstance(bench_cfg, TpuGraphTrainer.Config)
    self.assertLen(bench_cfg.model.layers, 40)

    # Pretraining: no GatedDeltaNet packed-document resets (RL keeps them).
    def resets(cfg):
      return [
          d.reset_at_documents
          for _, d, _, _ in cfg.model.traverse(
              gated_delta.TpuGatedDeltaNet.Config
          )
      ]

    self.assertEqual(resets(bench_cfg), [False] * 30)
    self.assertEqual(resets(config_registry.qwen35_moe_35b()), [True] * 30)
    re_enabled_cfg = config_registry.qwen35_moe_35b_split_tokamax_benchmark()
    doc_resets_override = (
        "torchtitan.experiments.tpu.qwen3_5.gated_delta."
        "gated_delta_document_resets"
    )
    # Combining with the recipe's own overrides (including Tokamax KDA) keeps
    # both FusedLossLinearWrapper and TokamaxGatedDeltaKernel active without
    # nested-override conflicts.
    apply_overrides(
        OverrideConfig(
            imports=[*re_enabled_cfg.override.imports, doc_resets_override]
        ),
        re_enabled_cfg,
    )
    self.assertEqual(resets(re_enabled_cfg), [True] * 30)
    for layer in re_enabled_cfg.model.layers:
      if layer.delta_net is not None:
        self.assertEqual(
            type(layer.delta_net.inner_gated_delta_net.kernel).__qualname__,
            "TokamaxGatedDeltaKernel.Config",
        )
    self.assertEqual(
        type(re_enabled_cfg.model.lm_head).__qualname__,
        "FusedLossLinearWrapper.Config",
    )
    self.assertEqual(
        bench_cfg.override.imports,
        [
            config_registry.FUSED_LOSS_OVERRIDE,
            config_registry.TOKAMAX_GATED_DELTA_OVERRIDE,
        ],
    )
    self._assert_uses_tpu_moe_kernels(bench_cfg.model, tile_m=512)
    self.assertEqual(bench_cfg.parallelism.fsdp_reshard_after_forward, "always")
    self.assertEqual(bench_cfg.parallelism.expert_parallel_degree, 1)
    self.assertTrue(bench_cfg.parallelism.enable_tpu_topo_mesh)
    self.assertEqual(
        bench_cfg.training.num_tokens_per_microbatch_per_dp_rank, 16 * 2048
    )
    self.assertEqual(bench_cfg.training.dtype, "float32")
    self.assertEqual(bench_cfg.training.mixed_precision_param, "bfloat16")
    self.assertEqual(bench_cfg.training.mixed_precision_reduce, "float32")
    self.assertEqual(bench_cfg.metrics.log_freq, 5)
    self.assertEqual(
        bench_cfg.xla_flags, {"xla_enable_hlo_sharding_v3": "false"}
    )
    self.assertEqual(
        bench_cfg.libtpu_init_flags["xla_tpu_scoped_vmem_limit_kib"], "65472"
    )
    self.assertEqual(bench_cfg.libtpu_init_flags["xla_tpu_dvfs_p_state"], "7")
    compile_cfg = bench_cfg.compile
    self.assertTrue(compile_cfg.enable)
    self.assertEqual(compile_cfg.mode, "aot_fx_trace")
    self.assertEqual(compile_cfg.memory_policy, "tpu_selective")
    self.assertEqual(
        compile_cfg.save_regions,
        ("moe.routing", "attention.inner_attention"),
    )
    self.assertFalse(compile_cfg.enable_remat_barriers)
    self.assertEqual(compile_cfg.fsdp_barrier_policy, "none")
    self.assertTrue(compile_cfg.graph_split.enabled)
    self.assertTrue(compile_cfg.graph_split.forward_isolate_prefix)
    self.assertEqual(compile_cfg.graph_split.forward_layers_per_executable, 2)
    self.assertEqual(compile_cfg.graph_split.backward_layers_per_executable, 2)
    self.assertEqual(
        compile_cfg.graph_split.backward_partition_mode, "fsdp_pipeline"
    )
    self.assertEqual(compile_cfg.optimizer_compile, "eager")
    self.assertTrue(compile_cfg.compile_grad_norm)
    self.assertFalse(bench_cfg.tpu_config.enable_amp)
    self.assertFalse(bench_cfg.tpu_config.enable_mfu_benchmark)
    self.assertEqual(bench_cfg.optim.optimizer.implementation, "fused")
    self.assertTrue(
        bench_cfg.splash_attention_kernel.use_splash_attention_kernel
    )
    self.assertIsInstance(bench_cfg.loss, PallasCrossEntropyLoss.Config)
    self.assertEqual(
        (
            bench_cfg.loss.b_block_size,
            bench_cfg.loss.h_block_size,
            bench_cfg.loss.v_block_size,
        ),
        (1024, 2048, 640),
    )

    # Apply both recipe overrides (`tokamax_gated_delta` imports KDA lazily).
    apply_overrides(bench_cfg.override, bench_cfg)
    gdn_kernels = [
        layer.delta_net.inner_gated_delta_net.kernel
        for layer in bench_cfg.model.layers
        if layer.delta_net is not None
    ]
    self.assertLen(gdn_kernels, 30)
    for kernel_cfg in gdn_kernels:
      self.assertEqual(
          type(kernel_cfg).__qualname__, "TokamaxGatedDeltaKernel.Config"
      )
    with torch.device("meta"):
      meta_model = bench_cfg.model.build()
    workarounds._check_fused_loss_logit_transform(meta_model, bench_cfg)  # pylint: disable=protected-access
    inner_experts = meta_model.layers["0"].moe.routed_experts.inner_experts
    self.assertIsInstance(inner_experts, TpuGroupedExperts)

    # 35B-A3B parameter and MFU accounting. Active params exclude the input
    # embedding and count the top-8 of 256 routed experts. FLOPs per token are
    # 6 * active params, plus 10 quadratic attention layers
    # (6 * 16 heads * (256 + 256) * seq_len each), plus 30 delta-rule layers
    # (6 * 3 * 32 value heads * 128 * 128 each).
    seq_len = bench_cfg.training.max_context_length
    self.assertEqual(seq_len, 2048)
    total_params, flops_per_token = (
        bench_cfg.model.get_nparams_and_flops(meta_model, seq_len)
    )
    self.assertEqual(total_params, 34_660_610_688)
    self.assertEqual(
        flops_per_token,
        6 * 2_946_429_568
        + 10 * 6 * 16 * (256 + 256) * seq_len
        + 30 * 6 * 3 * 32 * 128 * 128,
    )

    # The recipes parse from the command line.
    parsed = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3_5",
        "--config=qwen35_moe_35b_split_tokamax_benchmark",
        "--training.steps=20",
        "--training.max_context_length=8192",
        "--training.num_tokens_per_microbatch_per_dp_rank=65536",
    ])
    self.assertIsInstance(parsed, TpuGraphTrainer.Config)
    self.assertEqual(parsed.training.steps, 20)
    self.assertEqual(parsed.training.max_context_length, 8192)
    self.assertEqual(
        parsed.training.num_tokens_per_microbatch_per_dp_rank, 65536
    )
    self.assertLen(parsed.model.layers, 40)
    # Upstream #4908 requires model.max_context_length to equal the training
    # length; the TPU config aligns it to the command line's 8192 (see
    # ``tpu_job_config.align_model_context_length``).
    self.assertEqual(parsed.model.max_context_length, 8192)
    self.assertEqual(resets(parsed), [False] * 30)
    self.assertEqual(
        (
            parsed.loss.b_block_size,
            parsed.loss.h_block_size,
            parsed.loss.v_block_size,
        ),
        (1024, 2048, 640),
    )
    self._assert_uses_tpu_moe_kernels(parsed.model, tile_m=512)

    # CLI `--override.imports` can re-enable document resets alongside the
    # recipe's fused-loss and Tokamax KDA overrides (with custom segments).
    parsed_rl = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3_5",
        "--config=qwen35_moe_35b_split_tokamax_benchmark",
        "--override.imports",
        config_registry.FUSED_LOSS_OVERRIDE,
        (
            f'{config_registry.TOKAMAX_GATED_DELTA_OVERRIDE}={{"max_num_segments":'
            " 32}"
        ),
        doc_resets_override,
    ])
    apply_overrides(parsed_rl.override, parsed_rl)
    self.assertEqual(resets(parsed_rl), [True] * 30)
    first_gdn_kernel = parsed_rl.model.layers[
        0
    ].delta_net.inner_gated_delta_net.kernel
    self.assertEqual(
        type(first_gdn_kernel).__qualname__, "TokamaxGatedDeltaKernel.Config"
    )
    self.assertEqual(first_gdn_kernel.max_num_segments, 32)

    # 1-layer split + selective save_last_n_layers CLI flags (used at 96K
    # tokens/rank) also parse.
    parsed_96k = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3_5",
        "--config=qwen35_moe_35b_split_tokamax_benchmark",
        "--compile.graph_split.forward_layers_per_executable=1",
        "--compile.graph_split.backward_layers_per_executable=1",
        "--compile.save_regions",
        "moe.routing",
        "--compile.save_last_n_layers",
        "attention.inner_attention",
        "2",
    ])
    apply_tpu_graph_trainer_model_transforms(parsed_96k)
    self.assertEqual(
        parsed_96k.compile.graph_split.forward_layers_per_executable, 1
    )
    self.assertEqual(
        parsed_96k.compile.graph_split.backward_layers_per_executable, 1
    )
    self.assertEqual(parsed_96k.compile.save_regions, ("moe.routing",))
    self.assertEqual(
        parsed_96k.compile.save_last_n_layers,
        {"attention.inner_attention": 2},
    )

  def _assert_ep_recipe(self, cfg, *, ep_degree: int, num_token_chunks: int):
    """Checks a `tune_expert_parallel` recipe and its model config update."""
    self.assertIsInstance(cfg, TpuGraphTrainer.Config)
    self.assertEqual(cfg.parallelism.expert_parallel_degree, ep_degree)
    self.assertTrue(cfg.parallelism.use_simple_fsdp)
    self.assertTrue(cfg.parallelism.enable_tpu_topo_mesh)
    self.assertFalse(cfg.compile.compile_grad_norm)
    self.assertEqual(cfg.tpu_config.eager_mode, "DEFER_AND_FUSE")
    self.assertEqual(cfg.tpu_config.ep_transport, "auto")
    self.assertTrue(cfg.tpu_config.ep_scale_before_down_proj)
    self.assertEqual(cfg.tpu_config.ep_token_chunks, num_token_chunks)
    graph_split = cfg.compile.graph_split
    self.assertTrue(graph_split.enabled)
    self.assertEqual(graph_split.forward_layers_per_executable, 1)
    self.assertEqual(graph_split.backward_layers_per_executable, 1)
    self.assertEqual(graph_split.backward_partition_mode, "by_layer")
    self.assertEqual(cfg.compile.memory_policy, "tpu_selective")
    self.assertEqual(
        cfg.compile.save_regions, ("moe.routing", "attention.inner_attention")
    )
    ep_flags = tpu_flags.merge_flags(
        tpu_flags.SPARSECORE_COLLECTIVE_OFFLOAD,
        tpu_flags.SPARSECORE_REDUCE_SCATTER_V2,
        tpu_flags.LAYER_SCHEDULER_FOR_DEPENDENT_COLLECTIVES,
        tpu_flags.EP_GATHER_COPY_ON_TENSORCORE,
    )
    for name, value in ep_flags.items():
      self.assertEqual(cfg.libtpu_init_flags.get(name), value, msg=name)
    # The split benchmark's own flags survive the merge.
    self.assertEqual(cfg.libtpu_init_flags["xla_tpu_dvfs_p_state"], "7")
    self.assertEqual(
        cfg.libtpu_init_flags["xla_tpu_scoped_vmem_limit_kib"], "65472"
    )
    # The graph-split checks accept the recipe (fsdp_pipeline would raise).
    apply_tpu_graph_trainer_model_transforms(cfg)

    model_config = cfg.model
    model_config.update_from_config(
        config=cfg, global_batch_size=1, local_global_batch_size=1
    )
    num_moe = sum(layer.moe is not None for layer in model_config.layers)
    routed = [
        c for _, c, _, _ in model_config.traverse(TpuRoutedExperts.Config)
    ]
    dispatchers = [
        c
        for _, c, _, _ in model_config.traverse(
            TpuAllToAllTokenDispatcher.Config
        )
    ]
    grouped = [
        c for _, c, _, _ in model_config.traverse(TpuGroupedExperts.Config)
    ]
    self.assertLen(routed, num_moe)
    self.assertLen(dispatchers, num_moe)
    self.assertLen(grouped, num_moe)
    for experts in routed:
      self.assertTrue(experts.scale_before_down_proj)
      self.assertEqual(experts.num_token_chunks, num_token_chunks)
      self.assertEqual(experts.max_inflight_chunks, 2)
      self.assertTrue(experts.accumulate_chunk_weight_grads_fp32)
    for dispatcher in dispatchers:
      self.assertEqual(dispatcher.ep_transport, "auto")
      self.assertFalse(dispatcher.fuse_route_score_backward)
    for experts in grouped:
      self.assertTrue(experts.use_pallas_grouped_mm)
      self.assertTrue(experts.use_pallas_paired_grouped_mm)
    return model_config

  # Recipes that train with expert parallelism; each must be dropless.
  _DROPLESS_EP_RECIPES = (
      "qwen35_moe_35b_split_tokamax_ep_benchmark",
      "qwen35_moe_397b_split_tokamax_ep_benchmark",
      "qwen35_moe_397b_64k_ulysses_cp2",
      "qwen35_moe_397b_64k_allgather_cp2",
      "qwen35_moe_397b_4k_ep16_benchmark",
  )

  def test_ep_recipes_are_dropless(self):
    """The EP recipes leave the capacity unset, so no route is dropped.

    ``ep_capacity_factor`` caps each EP rank's expert buffer and drops the
    routes past it. Checks the recipe and every MoE dispatcher after the
    model config update, which is where the factor reaches the dispatcher.
    """
    for recipe in self._DROPLESS_EP_RECIPES:
      with self.subTest(recipe=recipe):
        cfg = getattr(config_registry, recipe)()
        self.assertIsNone(cfg.tpu_config.ep_capacity_factor)
        apply_tpu_graph_trainer_model_transforms(cfg)
        model_config = cfg.model
        model_config.update_from_config(
            config=cfg, global_batch_size=1, local_global_batch_size=1
        )
        dispatchers = [
            c
            for _, c, _, _ in model_config.traverse(
                TpuAllToAllTokenDispatcher.Config
            )
        ]
        self.assertNotEmpty(dispatchers)
        for dispatcher in dispatchers:
          self.assertIsNone(dispatcher.ep_capacity_factor)

  def test_397b_4k_maxtext_sc_flags_recipe_only_adds_flags(self):
    base = config_registry.qwen35_moe_397b_4k_ep16_benchmark()
    cfg = config_registry.qwen35_moe_397b_4k_ep16_maxtext_sc_flags_benchmark()
    self.assertEqual(
        cfg.libtpu_init_flags,
        tpu_flags.merge_flags(
            base.libtpu_init_flags, tpu_flags.MAXTEXT_SPARSECORE_COLLECTIVES
        ),
    )
    self.assertNoCommonElements(
        base.libtpu_init_flags, tpu_flags.MAXTEXT_SPARSECORE_COLLECTIVES
    )
    cfg.libtpu_init_flags = base.libtpu_init_flags
    self.assertEqual(repr(cfg), repr(base))

  def test_ep_recipes(self):
    """Tests the 35B-A3B and 397B-A17B expert-parallel recipes."""
    cfg_35b = config_registry.qwen35_moe_35b_split_tokamax_ep_benchmark()
    reference = qwen3_5_tpu.model_registry("35B-A3B")
    self.assertEqual(cfg_35b.model.dim, reference.dim)
    self.assertEqual(
        cfg_35b.training.num_tokens_per_microbatch_per_dp_rank, 16 * 2048
    )
    self.assertEqual(cfg_35b.training.dtype, "float32")
    model_35b = self._assert_ep_recipe(
        cfg_35b,
        ep_degree=4,
        num_token_chunks=expert_parallel.default_num_token_chunks(4),
    )
    self.assertIs(cfg_35b.tpu_config.ep_roe_3d_tokens, False)
    for _, dispatcher, _, _ in model_35b.traverse(
        TpuAllToAllTokenDispatcher.Config
    ):
      self.assertIs(dispatcher.roe_3d_tokens, False)

    cfg_397b = config_registry.qwen35_moe_397b_split_tokamax_ep_benchmark()
    reference = qwen3_5_tpu.model_registry("397B-A17B")
    self.assertEqual(cfg_397b.model.dim, reference.dim)
    self.assertEqual(cfg_397b.training.dtype, "bfloat16")
    self.assertEqual(cfg_397b.training.mixed_precision_param, "bfloat16")
    self.assertEqual(cfg_397b.training.mixed_precision_reduce, "bfloat16")
    self.assertEqual(cfg_397b.training.max_context_length, 8192)
    self.assertEqual(
        cfg_397b.training.num_tokens_per_microbatch_per_dp_rank, 3 * 8192
    )
    self.assertEqual(
        (
            cfg_397b.loss.b_block_size,
            cfg_397b.loss.h_block_size,
            cfg_397b.loss.v_block_size,
        ),
        (1024, 512, 2048),
    )
    for _, experts, _, _ in cfg_397b.model.traverse(
        TpuGroupedExperts.Config
    ):
      self.assertEqual(experts.pallas_grouped_mm_tile_m, 512)
      self.assertEqual(experts.pallas_grouped_mm_tgmm_tiling, (512, 1024, 0))
      self.assertEqual(experts.pallas_grouped_mm_w2_tgmm_tiling, (512, 0, 0))
      self.assertEqual(
          experts.pallas_grouped_mm_w2_transposed_tgmm_tiling, (512, 0, 2048)
      )
    model_397b = self._assert_ep_recipe(
        cfg_397b, ep_degree=8, num_token_chunks=12
    )
    self.assertLen(model_397b.layers, 60)
    self.assertTrue(cfg_397b.tpu_config.ep_roe_3d_tokens)
    for _, dispatcher, _, _ in model_397b.traverse(
        TpuAllToAllTokenDispatcher.Config
    ):
      self.assertEqual((dispatcher.num_experts, dispatcher.top_k), (512, 10))
      self.assertTrue(dispatcher.roe_3d_tokens)

    # ep_roe_reduce_block_size plumbs through to TpuAllToAllTokenDispatcher.
    cfg_4k = config_registry.qwen35_moe_397b_4k_ep16_benchmark()
    self.assertEqual(cfg_4k.tpu_config.ep_roe_reduce_block_size, 1792)
    apply_tpu_graph_trainer_model_transforms(cfg_4k)
    cfg_4k.model.update_from_config(
        config=cfg_4k, global_batch_size=1, local_global_batch_size=1
    )
    for _, dispatcher, _, _ in cfg_4k.model.traverse(
        TpuAllToAllTokenDispatcher.Config
    ):
      self.assertEqual(dispatcher.roe_reduce_block_size, 1792)

    # EP = 16 from the command line (the ragged all-to-all, above top-k = 10).
    parsed = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3_5",
        "--config=qwen35_moe_397b_split_tokamax_ep_benchmark",
        "--parallelism.expert_parallel_degree=16",
        "--tpu_config.ep_token_chunks=16",
    ])
    self._assert_ep_recipe(parsed, ep_degree=16, num_token_chunks=16)

    # The EP opt-outs: no topology-aware mesh, unpaired expert GMMs, and BF16
    # cross-chunk dWeight sums.
    parsed_off = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3_5",
        "--config=qwen35_moe_397b_split_tokamax_ep_benchmark",
        "--parallelism.no-enable_tpu_topo_mesh",
        "--tpu_config.ep_paired_grouped_mm=False",
        "--tpu_config.ep_chunk_dw_fp32=False",
    ])
    self.assertFalse(parsed_off.parallelism.enable_tpu_topo_mesh)
    apply_tpu_graph_trainer_model_transforms(parsed_off)
    parsed_off.model.update_from_config(
        config=parsed_off, global_batch_size=1, local_global_batch_size=1
    )
    routed_off = [
        c
        for _, c, _, _ in parsed_off.model.traverse(
            TpuRoutedExperts.Config
        )
    ]
    grouped_off = [
        c
        for _, c, _, _ in parsed_off.model.traverse(
            TpuGroupedExperts.Config
        )
    ]
    num_moe_off = sum(
        layer.moe is not None for layer in parsed_off.model.layers
    )
    self.assertGreater(num_moe_off, 0)
    self.assertLen(routed_off, num_moe_off)
    self.assertLen(grouped_off, num_moe_off)
    for experts in routed_off:
      self.assertFalse(experts.accumulate_chunk_weight_grads_fp32)
    for experts in grouped_off:
      self.assertFalse(experts.use_pallas_paired_grouped_mm)

    # EP = 1 keeps the split and leaves the routed experts alone.
    parsed_ep1 = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3_5",
        "--config=qwen35_moe_35b_split_tokamax_ep_benchmark",
        "--parallelism.expert_parallel_degree=1",
        "--parallelism.enable_tpu_topo_mesh",
        "--compile.compile_grad_norm",
    ])
    apply_tpu_graph_trainer_model_transforms(parsed_ep1)
    parsed_ep1.model.update_from_config(
        config=parsed_ep1, global_batch_size=1, local_global_batch_size=1
    )
    self.assertTrue(parsed_ep1.parallelism.enable_tpu_topo_mesh)
    self.assertFalse(
        list(parsed_ep1.model.traverse(TpuRoutedExperts.Config))
    )
    self._assert_uses_tpu_moe_kernels(
        parsed_ep1.model, tile_m=512
    )

  def test_tpu_rms_norm_gated_wiring_and_fallback(self):
    """Tests ``use_tpu_modules`` wiring and ``TpuRMSNormGated`` dispatch/fallback."""
    cfg = config_registry.qwen35_moe_35b_split_tokamax_benchmark()
    norms = [
        layer.delta_net.norm
        for layer in cfg.model.layers
        if layer.delta_net is not None
    ]
    self.assertLen(norms, 30)
    for norm_cfg in norms:
      self.assertIsInstance(norm_cfg, gated_delta.TpuRMSNormGated.Config)

    dev = self.accelerator_device
    mod = gated_delta.TpuRMSNormGated.Config(dim=128, eps=1e-6).build().to(dev)
    ref_mod = gated_delta.RMSNormGated.Config(dim=128, eps=1e-6).build().to(dev)
    with torch.no_grad():
      mod.weight.uniform_(0.8, 1.2)
      ref_mod.weight.copy_(mod.weight)

    # Small debug shapes (`rows < 2048`) fall back cleanly to `RMSNormGated`.
    x_small = torch.randn(
        16, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True
    )
    g_small = torch.randn(
        16, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True
    )
    out_small = mod(x_small, g_small)
    out_small_ref = ref_mod(x_small.detach(), g_small.detach())
    torch.testing.assert_close(out_small.cpu(), out_small_ref.cpu())

    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      return

    self.assertIsNotNone(gated_delta.rms_norm_gated)
    x_tpu = torch.randn(
        1024, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True
    )
    g_tpu = torch.randn(
        1024, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True
    )
    with mock.patch.object(
        gated_delta.rms_norm_gated,
        "rms_norm_gated",
        wraps=gated_delta.rms_norm_gated.rms_norm_gated,
    ) as spy:
      out_tpu = mod(x_tpu, g_tpu)
      self.assertEqual(spy.call_count, 1)
    out_tpu_ref = ref_mod(x_tpu, g_tpu)
    torch.testing.assert_close(
        out_tpu.cpu(), out_tpu_ref.cpu(), rtol=1e-2, atol=1e-2
    )

  def test_tokamax_gated_delta_compile_matches_eager(self):
    """Tokamax KDA residual-list custom ops: torch.compile matches eager."""
    if (
        self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU
        or not tokamax_gated_delta.supports_current_tpu()
        or not tokamax_gated_delta.has_tokamax_kda()
    ):
      self.skipTest("Requires TPU >= v6 with Tokamax KDA installed.")
    self.addCleanup(torch._dynamo.reset)  # pylint: disable=protected-access
    dev = self.accelerator_device
    torch.manual_seed(17)
    kernel = tokamax_gated_delta.TokamaxGatedDeltaKernel.Config(
        max_num_segments=4
    ).build()

    def step(q, k, v, g, beta, seg):
      y = kernel(q, k, v, g, beta, segment_ids_BS=seg)
      return y.float().square().mean()

    q = torch.randn(
        1, 128, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True
    )
    k = torch.randn(
        1, 128, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True
    )
    v = torch.randn(
        1, 128, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True
    )
    g = -torch.rand(
        1, 128, 2, device=dev, dtype=torch.float32, requires_grad=True
    )
    beta = torch.rand(
        1, 128, 2, device=dev, dtype=torch.bfloat16, requires_grad=True
    )
    seg = torch.cat(
        [
            torch.zeros(1, 64, device=dev, dtype=torch.int32),
            torch.ones(1, 64, device=dev, dtype=torch.int32),
        ],
        dim=1,
    )

    eager_loss = step(q, k, v, g, beta, seg)
    eager_grads = torch.autograd.grad(eager_loss, (q, k, v, g, beta))

    compiled_step = torch.compile(step, backend="tpu")
    comp_loss = compiled_step(q, k, v, g, beta, seg)
    comp_grads = torch.autograd.grad(comp_loss, (q, k, v, g, beta))

    torch.testing.assert_close(
        comp_loss.cpu(), eager_loss.cpu(), rtol=2e-2, atol=2e-2
    )
    for g_comp, g_eager in zip(comp_grads, eager_grads, strict=True):
      torch.testing.assert_close(
          g_comp.cpu(), g_eager.cpu(), rtol=3e-2, atol=3e-2
      )

  def test_distinct_row_gather_and_moe_padding_mask(self):
    from torchtitan.experiments.tpu.components.router import (
        TpuTokenChoiceTopKRouter,
        _DistinctRowGather,
    )
    from torchtitan.models.common.moe import (
        GroupedExperts,
        MoE,
        RoutedExperts,
        TokenChoiceTopKRouter,
    )
    from torchtitan.models.common.activation import Sigmoid
    from torchtitan.models.common.linear import RouterGateLinear
    from torchtitan.models.common.token_dispatcher import LocalTokenDispatcher

    torch.manual_seed(42)
    scores1 = torch.randn(16, 8, dtype=torch.float32, requires_grad=True)
    scores2 = scores1.detach().clone().requires_grad_(True)
    idx = torch.topk(scores1.detach(), k=3, dim=-1).indices
    grad_out = torch.randn(16, 3, dtype=torch.float32)

    y1 = _DistinctRowGather.apply(scores1, idx, False)
    y2 = scores2.gather(dim=-1, index=idx)
    torch.testing.assert_close(y1, y2)
    y1.backward(grad_out)
    y2.backward(grad_out)
    torch.testing.assert_close(scores1.grad, scores2.grad)

    # `vpu_gather_bwd` is a TPU router config field (default off) that selects
    # `_DistinctRowGather` on TPU.
    router_cfg = TpuTokenChoiceTopKRouter.Config(
        num_experts=4,
        top_k=2,
        gate=RouterGateLinear.Config(in_features=16, out_features=4),
        score_func=Sigmoid.Config(),
    )
    self.assertFalse(router_cfg.build().vpu_gather_bwd)
    router_cfg.vpu_gather_bwd = True
    router = router_cfg.build()
    self.assertTrue(router.vpu_gather_bwd)
    with torch.no_grad():
      router.gate.weight.normal_()
    router = router.to(self.accelerator_device)
    with mock.patch.object(
        _DistinctRowGather, "apply", wraps=_DistinctRowGather.apply
    ) as gather:
      router(torch.randn(6, 16, device=self.accelerator_device), None)
    # Ignored off TPU.
    self.assertEqual(
        gather.call_count, int(self.accelerator_device.type == "tpu")
    )

    moe_cfg = MoE.Config(
        num_experts=4,
        load_balance_coeff=1e-3,
        # The padding skip (sentinel expert id, zeroed rows) is opt-in.
        skip_padding_tokens=True,
        router=TokenChoiceTopKRouter.Config(
            num_experts=4,
            top_k=2,
            gate=RouterGateLinear.Config(in_features=16, out_features=4),
            score_func=Sigmoid.Config(),
        ),
        routed_experts=RoutedExperts.Config(
            inner_experts=GroupedExperts.Config(
                dim=16, hidden_dim=32, num_experts=4
            ),
            token_dispatcher=LocalTokenDispatcher.Config(
                num_experts=4, top_k=2
            ),
        ),
    )
    moe = moe_cfg.build().train()
    # build() leaves the expert weights as torch.empty; initialize them so
    # uninitialized memory (possibly NaN) cannot leak into the comparison.
    with torch.no_grad():
      for p in moe.parameters():
        p.normal_(0.0, 0.1)
    moe.router.tokens_per_expert_E.zero_()
    x = torch.randn(6, 16, requires_grad=True)
    padding_mask = torch.tensor([False, False, False, False, True, True])
    with self.assertRaisesRegex(ValueError, "dtype bool"):
      moe(x, padding_mask_T=padding_mask.int())
    out = moe(x, padding_mask_T=padding_mask)
    self.assertEqual(float(out[4:].abs().max().item()), 0.0)
    # 4 valid tokens * top_k=2 = 8 routed assignments (2 padded tokens skipped).
    self.assertEqual(float(moe.router.tokens_per_expert_E.sum().item()), 8.0)
    out.sum().backward()
    self.assertEqual(float(x.grad[4:].abs().max().item()), 0.0)
    # Padding must not perturb the real tokens (upstream LocalTokenDispatcher
    # on CPU; the TPU dispatcher and _ScaleRouteWeights are not exercised).
    moe.router.tokens_per_expert_E.zero_()
    ref = moe(x.detach()[:4])
    torch.testing.assert_close(out[:4].detach(), ref.detach())
    self.assertEqual(float(moe.router.tokens_per_expert_E.sum().item()), 8.0)

    # Without the opt-in the mask only drops padding from the counts: padded
    # rows are still dispatched and computed, as upstream does.
    moe_cfg.skip_padding_tokens = False
    counting = moe_cfg.build().train()
    counting.load_state_dict(moe.state_dict())
    counting.router.tokens_per_expert_E.zero_()
    counted = counting(x.detach(), padding_mask_T=padding_mask)
    self.assertEqual(
        float(counting.router.tokens_per_expert_E.sum().item()), 8.0
    )
    self.assertGreater(float(counted[4:].abs().max().item()), 0.0)
    torch.testing.assert_close(counted[:4], ref.detach())
    # A mask with one entry per token but another shape is reshaped to the
    # token axis, with or without the opt-in.
    counting.router.tokens_per_expert_E.zero_()
    reshaped = counting(x.detach(), padding_mask_T=padding_mask.view(2, 3))
    torch.testing.assert_close(reshaped, counted, rtol=0, atol=0)
    self.assertEqual(
        float(counting.router.tokens_per_expert_E.sum().item()), 8.0
    )
    with self.assertRaisesRegex(ValueError, "one entry per token"):
      counting(x.detach(), padding_mask_T=padding_mask[:5])
    with self.assertRaisesRegex(ValueError, "dtype bool"):
      counting(x.detach(), padding_mask_T=padding_mask.int())

  def test_moe_recipe_uses_tpu_router(self):
    """The TPU MoE converters select the TPU router, with the VPU gather off."""
    from torchtitan.experiments.tpu.components.router import (
        TpuTokenChoiceTopKRouter,
    )
    from torchtitan.models.common.moe import TokenChoiceTopKRouter

    cfg = self._moe_debug_trainer_config()
    routers = [
        c
        for _, c, _, _ in cfg.model.traverse(
            TokenChoiceTopKRouter.Config
        )
    ]
    self.assertTrue(routers)
    for router in routers:
      self.assertIsInstance(router, TpuTokenChoiceTopKRouter.Config)
      self.assertFalse(router.vpu_gather_bwd)

  @parameterized.named_parameters(
      (
          "split_tokamax_ep",
          config_registry.qwen35_moe_397b_split_tokamax_ep_benchmark,
          8192,
      ),
      (
          "4k_ep16",
          config_registry.qwen35_moe_397b_4k_ep16_benchmark,
          4096,
      ),
      (
          "4k_ep16_maxtext_sc_flags",
          config_registry.qwen35_moe_397b_4k_ep16_maxtext_sc_flags_benchmark,
          4096,
      ),
  )
  def test_397b_derived_recipes_align_model_context_length(
      self, recipe, expected_ctx: int
  ):
    """Derived 397B recipes keep model.max_context_length synced with training."""
    cfg = recipe()
    self.assertEqual(cfg.training.max_context_length, expected_ctx)
    self.assertEqual(cfg.model.max_context_length, expected_ctx)


if __name__ == "__main__":
  absltest.main()
