"""DeepSeek-V3.2 ``sparse_attention="mla"`` vs ``"reference"`` on TPU.

The MLA Splash kernel runs compiled only (the torch op does not take Pallas
interpret mode), so this is a device test, run as the other kernel device
tests are: ``python -m <this module>`` on a TPU host.
"""

import copy
import dataclasses

from absl.testing import absltest
import torch
import torchtitan.experiments.tpu.deepseek_v3 as deepseek_v3_tpu
import torchtitan.experiments.tpu.deepseek_v32 as deepseek_v32_tpu
from torchtitan.experiments.tpu.deepseek_v32.model import IndexerLoss
from torchtitan.experiments.tpu.testing import base_device_test
from torchtitan.models.common.aux_loss import AuxLoss

# The MLA Splash kernel vs the reference attention, both f32 on TPU. Measured on
# v6e: worst 5.5e-3 (wkv_a grad) at the default (bf16-pass) matmul precision,
# 4.9e-3 at "highest", so the kernel's own bf16 math dominates; 2e-2 leaves
# 3.6x headroom.
_TOLERANCE = 2e-2


def _build(config):
  module = config.build()
  module.init_states(buffer_device=torch.device("cpu"))
  return module


def _run(module, device, x, grad_out, positions, segment_ids, *, dtype=None):
  """Forward + backward on ``device``: ``(out, dx, grads, module)``."""
  module = copy.deepcopy(module).to(device)
  if dtype is not None:
    # Match mixed-precision training: cast parameters and activations while
    # keeping RoPE sin/cos buffers in FP32.
    for p in module.parameters():
      p.data = p.data.to(dtype)
    x = x.to(dtype)
    grad_out = grad_out.to(dtype)
  inputs = x.to(device).requires_grad_()
  out = module(
      inputs, None, positions=positions.to(device),
      segment_ids=segment_ids.to(device),
  )
  out.backward(grad_out.to(device))
  grads = {n: p.grad.cpu().float() for n, p in module.named_parameters()}
  return out.detach().cpu().float(), inputs.grad.cpu().float(), grads, module


def _relative_error(actual, expected):
  return ((actual - expected).abs().max() / expected.abs().max()).item()


class DeepSeekV32MlaKernelTest(base_device_test.BaseAcceleratorDeviceTest):
  """``sparse_attention="mla"`` gives the ``"reference"`` path's output and grads."""

  def setUp(self):
    super().setUp()
    if self.accelerator_device.type != "tpu":
      self.skipTest("the MLA Splash kernel runs compiled on TPU only")
    torch.manual_seed(0)
    # The 671B model's attention (128 heads, Dr 64): the kernel needs Dn = Dv =
    # 128 and Dr in {32, 64, 96, 128}, so testmodel_v32 (Dr 16) does not fit.
    # Top-16 keeps the sequence short and still past topk.
    v3_config = deepseek_v3_tpu.deepseekv3_configs["671B"].layers[0].attention
    self.reference_config = deepseek_v32_tpu.indexer_attention(v3_config, topk=16)
    self.reference = _build(self.reference_config)
    # Two documents, both longer than topk, so both run the top-k mask.
    # 128 tokens: the kernel tiles the sequence in multiples of 128.
    doc_lens = (96, 32)
    self.positions = torch.cat([torch.arange(n) for n in doc_lens])
    self.segment_ids = torch.cat(
        [torch.full((n,), i) for i, n in enumerate(doc_lens)]
    )
    self.x = torch.randn(sum(doc_lens), self.reference.dim)
    self.grad_out = torch.randn(sum(doc_lens), self.reference.dim)

  def _variant(self, **changes):
    """This test's layer with config ``changes`` and the reference's weights."""
    module = _build(dataclasses.replace(self.reference_config, **changes))
    module.load_state_dict(self.reference.state_dict())
    return module

  def _run(self, module, *, dtype=None):
    return _run(
        module, self.accelerator_device, self.x, self.grad_out, self.positions,
        self.segment_ids, dtype=dtype,
    )

  def test_mla_matches_reference(self):
    got_out, got_dx, got_grads, _ = self._run(self._variant(sparse_attention="mla"))
    want_out, want_dx, want_grads, _ = self._run(self.reference)
    named = [("out", got_out, want_out), ("dx", got_dx, want_dx)] + [
        (n, got_grads[n], want_grads[n])
        for n in want_grads
        if not n.startswith("indexer.")
    ]
    for name, actual, expected in named:
      self.assertLess(_relative_error(actual, expected), _TOLERANCE, name)
    for name, grad in got_grads.items():
      if name.startswith("indexer."):
        torch.testing.assert_close(grad, torch.zeros_like(grad))

  def test_indexer_loss_on_mla_matches_reference(self):
    """The kernel path's KL (teacher from the kernel's lse) = the reference path's.

    Also: with the loss on, every non-indexer gradient equals the kernel path's
    without it, so the loss trains only the indexer.
    """
    AuxLoss.set_step_denominator(torch.tensor(float(self.x.shape[0])))
    self.addCleanup(AuxLoss.set_step_denominator, None)
    _, _, plain_grads, _ = self._run(self._variant(sparse_attention="mla"))
    for sparse in (False, True):
      loss = IndexerLoss.Config(coeff=1.0, sparse=sparse)
      _, _, got_grads, got = self._run(
          self._variant(sparse_attention="mla", indexer_loss=loss)
      )
      _, _, want_grads, want = self._run(self._variant(indexer_loss=loss))
      got_kl = got.indexer_loss.instance_acc.item()
      want_kl = want.indexer_loss.instance_acc.item()
      kl_error = abs(got_kl - want_kl) / abs(want_kl)
      # Printed for the PR: the measured gap behind _TOLERANCE.
      print(f"KL {sparse=}: mla {got_kl:.6f} reference {want_kl:.6f} "
            f"rel {kl_error:.2e}")
      self.assertLess(kl_error, _TOLERANCE, f"KL {sparse=}")
      for name, grad in want_grads.items():
        if name.startswith("indexer."):
          error = _relative_error(got_grads[name], grad)
          print(f"  {name} grad rel {error:.2e}")
          self.assertLess(error, _TOLERANCE, f"{sparse=} {name}")
        else:
          torch.testing.assert_close(
              got_grads[name], plain_grads[name], msg=f"{sparse=} {name}"
          )

  def test_indexer_loss_on_mla_bf16_matches_reference(self):
    """Under BF16, sparse IndexerLoss with the MLA kernel's lse matches reference."""
    AuxLoss.set_step_denominator(torch.tensor(float(self.x.shape[0])))
    self.addCleanup(AuxLoss.set_step_denominator, None)
    loss = IndexerLoss.Config(coeff=1.0, sparse=True)
    _, _, got_grads, got = self._run(
        self._variant(sparse_attention="mla", indexer_loss=loss),
        dtype=torch.bfloat16,
    )
    _, _, want_grads, want = self._run(
        self._variant(indexer_loss=loss),
        dtype=torch.bfloat16,
    )
    got_kl = got.indexer_loss.instance_acc.item()
    want_kl = want.indexer_loss.instance_acc.item()
    kl_error = abs(got_kl - want_kl) / abs(want_kl)
    print(
        f"KL bf16 sparse=True: mla {got_kl:.6f} reference {want_kl:.6f} "
        f"rel {kl_error:.2e}"
    )
    self.assertLess(kl_error, _TOLERANCE, "KL bf16 sparse=True")
    for name, grad in want_grads.items():
      if name.startswith("indexer."):
        error = _relative_error(got_grads[name], grad)
        print(f"  bf16 {name} grad rel {error:.2e}")
        self.assertLess(error, _TOLERANCE, f"bf16 {name}")


  def test_pallas_kl_bwd_matches_reference(self):
    """Bit-search top-k + 2D Pallas Indexer KL backward (torchtitan#432) matches reference."""
    # Pallas f32 2D KL kernel uses lax.Precision.HIGHEST; match that on the
    # TPU reference so bf16-pass f32 matmuls do not flip top-k ties.
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    self.addCleanup(torch.set_float32_matmul_precision, prev_prec)

    doc_lens = (384, 128)
    s_len = sum(doc_lens)
    positions = torch.cat([torch.arange(n) for n in doc_lens])
    segment_ids = torch.cat([torch.full((n,), i) for i, n in enumerate(doc_lens)])
    x = torch.randn(s_len, self.reference.dim)
    grad_out = torch.randn(s_len, self.reference.dim)

    v3_config = deepseek_v3_tpu.deepseekv3_configs["671B"].layers[0].attention
    loss_cfg = IndexerLoss.Config(coeff=1.0, sparse=True, log_metric=False)
    ref_cfg = deepseek_v32_tpu.indexer_attention(
        v3_config,
        topk=128,
        threshold_search="bits",
        sparse_attention="reference",
        indexer_loss=loss_cfg,
    )
    ref_mod = _build(ref_cfg)
    pallas_cfg = dataclasses.replace(
        ref_cfg,
        sparse_attention="mla",
        use_pallas_kl_bwd=True,
    )
    pallas_mod = _build(pallas_cfg)
    pallas_mod.load_state_dict(ref_mod.state_dict())

    AuxLoss.set_step_denominator(torch.tensor(float(s_len)))
    self.addCleanup(AuxLoss.set_step_denominator, None)

    want_out, want_dx, want_grads, _ = _run(
        ref_mod, self.accelerator_device, x, grad_out, positions, segment_ids
    )
    got_out, got_dx, got_grads, _ = _run(
        pallas_mod, self.accelerator_device, x, grad_out, positions, segment_ids
    )
    self.assertLess(_relative_error(got_out, want_out), _TOLERANCE, "out")
    self.assertLess(_relative_error(got_dx, want_dx), _TOLERANCE, "dx")
    for name, expected in want_grads.items():
      self.assertLess(
          _relative_error(got_grads[name], expected), _TOLERANCE, name
      )

  def test_pallas_kl_bwd_fp8_saved_grad_parity(self):
    """Module-level grad parity for save_output_fp8 + fused_output_quant."""
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    self.addCleanup(torch.set_float32_matmul_precision, prev_prec)

    doc_lens = (384, 128)
    s_len = sum(doc_lens)
    positions = torch.cat([torch.arange(n) for n in doc_lens])
    segment_ids = torch.cat([torch.full((n,), i) for i, n in enumerate(doc_lens)])
    x = torch.randn(s_len, self.reference.dim)
    grad_out = torch.randn(s_len, self.reference.dim)

    v3_config = deepseek_v3_tpu.deepseekv3_configs["671B"].layers[0].attention
    loss_cfg = IndexerLoss.Config(coeff=1.0, sparse=True, log_metric=False)
    base_cfg = deepseek_v32_tpu.indexer_attention(
        v3_config,
        topk=128,
        threshold_search="bits",
        sparse_attention="mla",
        indexer_loss=loss_cfg,
        use_pallas_kl_bwd=True,
        use_pallas_mask_bits_indexer=True,
    )
    base_mod = _build(base_cfg)
    AuxLoss.set_step_denominator(torch.tensor(float(s_len)))
    self.addCleanup(AuxLoss.set_step_denominator, None)

    want_out, want_dx, want_grads, _ = _run(
        base_mod, self.accelerator_device, x, grad_out, positions, segment_ids
    )
    for fused_q in (False, True):
      with self.subTest(fused_output_quant=fused_q):
        cfg = dataclasses.replace(
            base_cfg,
            save_output_fp8=True,
            fused_output_quant=fused_q,
        )
        mod = _build(cfg)
        mod.load_state_dict(base_mod.state_dict())
        got_out, got_dx, got_grads, _ = _run(
            mod, self.accelerator_device, x, grad_out, positions, segment_ids
        )
        # e4m3 saved output introduces ~3.6% RMS error on o and downstream MLA grads;
        # indexer grads use exact fp32 teacher and stay bit-identical (0.0).
        self.assertLess(_relative_error(got_out, want_out), 0.05, "out")
        self.assertLess(_relative_error(got_dx, want_dx), 0.05, "dx")
        for name, expected in want_grads.items():
          rel = _relative_error(got_grads[name], expected)
          cos = torch.nn.functional.cosine_similarity(
              got_grads[name].float().flatten(),
              expected.float().flatten(),
              dim=0,
          ).item()
          print(f"fp8_saved fused={fused_q} {name}: rel={rel:.4e} cos={cos:.6f}")
          self.assertLess(rel, 0.05, f"{name} rel={rel:.4e}")
          self.assertGreater(cos, 0.998, f"{name} cos={cos:.6f}")

  def test_scan_remat_saves_fp8_output_and_mask_without_bwd_replay(self):
    """save_regions=(ATTENTION_INDEXER_MASK, ATTENTION_INNER_ATTENTION) skips fwd replay in bwd."""
    from unittest import mock  # pylint: disable=g-import-not-at-top
    from torch._functorch import partitioners  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.components.remat_regions import (  # pylint: disable=g-import-not-at-top
        ATTENTION_INDEXER_MASK,
        ATTENTION_INNER_ATTENTION,
    )
    from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (  # pylint: disable=g-import-not-at-top
        scan_with_remat_policy,
    )
    from torchtitan.experiments.tpu.overrides.real_rope import (  # pylint: disable=g-import-not-at-top
        tpu_real_arithmetic_complex_rope,
    )

    s_len = 512
    positions = torch.arange(s_len, device=self.accelerator_device)
    segment_ids = torch.zeros(s_len, dtype=torch.int32, device=self.accelerator_device)
    v3_config = deepseek_v3_tpu.deepseekv3_configs["671B"].layers[0].attention
    cfg = deepseek_v32_tpu.indexer_attention(
        v3_config,
        topk=128,
        threshold_search="bits",
        sparse_attention="mla",
        indexer_loss=IndexerLoss.Config(coeff=1.0, sparse=True, log_metric=False),
        use_pallas_kl_bwd=True,
        use_pallas_mask_bits_indexer=True,
        save_output_fp8=True,
        fused_output_quant=True,
    )
    cfg.rope = tpu_real_arithmetic_complex_rope(cfg.rope)
    mod = _build(cfg).to(self.accelerator_device)
    AuxLoss.set_step_denominator(
        torch.tensor(float(s_len), device=self.accelerator_device)
    )
    self.addCleanup(AuxLoss.set_step_denominator, None)

    orig_partition = partitioners.min_cut_rematerialization_partition
    captured: list[tuple[torch.fx.GraphModule, torch.fx.GraphModule]] = []

    def capture(joint, inputs, **kwargs):
      fw, bw = orig_partition(joint, inputs, **kwargs)
      captured.append((fw, bw))
      return fw, bw

    def _op_names(gm):
      ops = []
      for sub in gm.modules():
        if isinstance(sub, torch.fx.GraphModule):
          for n in sub.graph.nodes:
            if n.op == "call_function" and isinstance(
                n.target, torch._ops.OpOverload
            ):
              ops.append(n.target.name())
      return ops

    param_keys = [n for n, _ in mod.named_parameters()]
    buf_keys = [n for n, _ in mod.named_buffers()]
    xs_params = tuple(
        p.detach().unsqueeze(0).requires_grad_() for _, p in mod.named_parameters()
    )
    xs_bufs = tuple(b.detach().unsqueeze(0) for _, b in mod.named_buffers())
    n_params = len(param_keys)

    def body(carry, layer_state):
      state_dict = {
          **dict(zip(param_keys, layer_state[:n_params])),
          **dict(zip(buf_keys, layer_state[n_params:])),
      }
      out = torch.func.functional_call(
          mod,
          state_dict,
          (carry, None),
          {"positions": positions, "segment_ids": segment_ids},
      )
      return out, out.new_zeros(())

    torch._dynamo.reset()
    x = torch.randn(
        s_len, self.reference.dim, device=self.accelerator_device, requires_grad=True
    )
    with mock.patch.object(
        partitioners, "min_cut_rematerialization_partition", capture
    ):
      carry, _ = scan_with_remat_policy(
          body,
          x,
          xs_params + xs_bufs,
          frozenset({ATTENTION_INDEXER_MASK, ATTENTION_INNER_ATTENTION}),
      )
    carry.sum().backward()

    self.assertNotEmpty(captured)
    fw_ops = _op_names(captured[0][0])
    bw_ops = _op_names(captured[0][1])
    self.assertIn("pallas::lightning_indexer_mask_bits_detached", fw_ops)
    self.assertIn("pallas::mla_splash_attn_fwd_fp8_output", fw_ops)
    self.assertNotIn("pallas::lightning_indexer_mask_bits_detached", bw_ops)
    self.assertNotIn("pallas::mla_splash_attn_fwd_fp8_output", bw_ops)
    self.assertNotIn("pallas::mla_sparse_expanded_joint_fwd", bw_ops)
    self.assertIn("pallas::mla_sparse_expanded_joint_kl_bwd_fp8_output", bw_ops)


  def test_absorbed_sparse_mla_exact_and_block_shared_match_reference(self):
    """Real TPU7x parity: sparse_attention='absorbed' (exact + qb=4) vs CPU reference."""
    from torchtitan.experiments.tpu.kernels.indexer_pallas import (  # pylint: disable=g-import-not-at-top
        tpu_indexer_block_shared_topk_detached,
        tpu_indexer_topk_detached,
    )
    from torchtitan.experiments.tpu.kernels.sparse_mla_pallas import (  # pylint: disable=g-import-not-at-top
        sparse_mla_absorbed_joint,
        sparse_mla_block_shared_joint,
    )

    torch.manual_seed(3)
    v3_config = deepseek_v3_tpu.deepseekv3_configs["671B"].layers[0].attention
    s_len = 512
    x = torch.randn(s_len, v3_config.dim, dtype=torch.bfloat16)
    grad_out = torch.randn_like(x)
    positions = torch.cat([torch.arange(256), torch.arange(256)])
    segment_ids = torch.cat([
        torch.zeros(256, dtype=torch.int32),
        torch.ones(256, dtype=torch.int32),
    ])
    loss_cfg = IndexerLoss.Config(coeff=1.0, sparse=True, log_metric=False)
    abs_cfg = deepseek_v32_tpu.indexer_attention(
        v3_config, topk=128, sparse_attention="absorbed", indexer_loss=loss_cfg
    )
    mod_cpu = _build(abs_cfg).to(torch.bfloat16)
    mod_tpu = copy.deepcopy(mod_cpu).to(self.accelerator_device)

    AuxLoss.set_step_denominator(torch.tensor(float(s_len)))
    self.addCleanup(AuxLoss.set_step_denominator, None)

    # Project once on TPU so both TPU Pallas kernels and CPU reference receive
    # identical bf16 inputs (avoiding CPU-vs-TPU Linear rounding flipping top-k).
    dev = self.accelerator_device
    with torch.no_grad():
      x_d, pos_d = x.to(dev), positions.to(dev)
      q_lat = mod_tpu.q_norm(mod_tpu.wq_a(x_d))
      q_thd = mod_tpu.wq_b(q_lat).view(s_len, mod_tpu.n_heads, mod_tpu.qk_head_dim)
      q_nope, q_pe = torch.split(
          q_thd, [mod_tpu.qk_nope_head_dim, mod_tpu.qk_rope_head_dim], dim=-1
      )
      kv_a = mod_tpu.wkv_a(x_d)
      c_kv, k_pe = torch.split(
          kv_a, [mod_tpu.kv_lora_rank, mod_tpu.qk_rope_head_dim], dim=-1
      )
      q_pe, k_pe1 = mod_tpu.rope(q_pe, k_pe.unsqueeze(1), pos_d)
      c_kv = mod_tpu.kv_norm(c_kv).view(1, s_len, mod_tpu.kv_lora_rank)
      k_pe = k_pe1.squeeze(1).view(1, s_len, mod_tpu.qk_rope_head_dim)
      w_uk = mod_tpu.wkv_b.weight.view(
          mod_tpu.n_heads, mod_tpu.qk_nope_head_dim + mod_tpu.v_head_dim, mod_tpu.kv_lora_rank
      )[:, :mod_tpu.qk_nope_head_dim, :]
      q_abs_0 = torch.einsum(
          "bshd,hdc->bshc", q_nope.view(1, s_len, mod_tpu.n_heads, mod_tpu.qk_nope_head_dim), w_uk
      ).cpu()
      q_pe_0 = q_pe.view(1, s_len, mod_tpu.n_heads, mod_tpu.qk_rope_head_dim).cpu()
      c_kv_0, k_pe_0 = c_kv.cpu(), k_pe.cpu()
      q_idx_0, k_idx_0, w_idx_0 = (
          t.cpu() for t in mod_tpu.indexer(x_d, q_lat, pos_d, seq_len=s_len)
      )
      do_lat = torch.randn_like(q_abs_0)

    seg_b = segment_ids.unsqueeze(0)
    pos_b = torch.arange(s_len, dtype=torch.int32).unsqueeze(0)
    for block_size in (1, 4):
      qa_c, qp_c, ck_c, kp_c, qi_c, ki_c, wi_c = [
          t.clone().requires_grad_()
          for t in (q_abs_0, q_pe_0, c_kv_0, k_pe_0, q_idx_0, k_idx_0, w_idx_0)
      ]
      o_c = mod_cpu._absorbed_sparse_mla_reference(
          qa_c, qp_c, ck_c, kp_c, qi_c, ki_c, wi_c,
          seg_b, seg_b, pos_b, pos_b, block_size=block_size, with_loss=True,
      )
      o_c.backward(do_lat)

      qa_t, qp_t, ck_t, kp_t, qi_t, ki_t, wi_t = [
          t.to(dev).detach().requires_grad_()
          for t in (q_abs_0, q_pe_0, c_kv_0, k_pe_0, q_idx_0, k_idx_0, w_idx_0)
      ]
      if block_size == 1:
        tk, lq = tpu_indexer_topk_detached(qi_t, ki_t, wi_t, seg_b.to(dev), topk=128)
        o_t = sparse_mla_absorbed_joint(
            qa_t, qp_t, ck_t, kp_t, qi_t, ki_t, wi_t, tk, lq,
            scale=mod_cpu.softmax_scale, kl_scale=1.0 / s_len,
        )
      else:
        tk = tpu_indexer_block_shared_topk_detached(
            qi_t, ki_t, wi_t, seg_b.to(dev), topk=128, block_size=block_size
        )
        o_t = sparse_mla_block_shared_joint(
            qa_t, qp_t, ck_t, kp_t, qi_t, ki_t, wi_t, tk,
            pos_b.to(dev), seg_b.to(dev), seg_b.to(dev),
            scale=mod_cpu.softmax_scale, block_size=block_size, kl_scale=1.0 / s_len,
        )
      o_t.backward(do_lat.to(dev))
      tag = f"bs{block_size}"
      for name, got, want in (
          ("out", o_t.detach().cpu(), o_c.detach()),
          ("dq_abs", qa_t.grad.cpu(), qa_c.grad),
          ("dq_pe", qp_t.grad.cpu(), qp_c.grad),
          ("dc_kv", ck_t.grad.cpu(), ck_c.grad),
          ("dk_pe", kp_t.grad.cpu(), kp_c.grad),
          ("dq_idx", qi_t.grad.cpu(), qi_c.grad),
          ("dk_idx", ki_t.grad.cpu(), ki_c.grad),
          ("dw_idx", wi_t.grad.cpu(), wi_c.grad),
      ):
        self.assertLess(_relative_error(got, want), _TOLERANCE, f"{tag} {name}")

    # Full-module forward + backward smoke for both exact and block-shared on TPU.
    for block_size in (1, 4):
      cfg_i = dataclasses.replace(abs_cfg, index_share_block_size=block_size)
      m_i = _build(cfg_i).to(torch.bfloat16)
      out_i, dx_i, grads_i, _ = _run(m_i, dev, x, grad_out, positions, segment_ids)
      self.assertTrue(torch.isfinite(out_i).all(), f"bs{block_size} out finite")
      self.assertTrue(torch.isfinite(dx_i).all(), f"bs{block_size} dx finite")
      for name, g in grads_i.items():
        self.assertTrue(torch.isfinite(g).all(), f"bs{block_size} {name} finite")
        if name.startswith("indexer."):
          self.assertGreater(g.abs().max().item(), 0.0, f"bs{block_size} {name} nonzero")

  def test_absorbed_wuv_fp8_parity_and_scan_zero_replay(self):
    """Real TPU7x: fused w_uv FP8 zero-remat parity + scan saved-set & 0-replay."""
    from unittest import mock  # pylint: disable=g-import-not-at-top
    from torch._functorch import partitioners  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.components.remat_regions import (  # pylint: disable=g-import-not-at-top
        ATTENTION_INDEXER_MASK,
        ATTENTION_INNER_ATTENTION,
        REMAT_REGION,
    )
    from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (  # pylint: disable=g-import-not-at-top
        scan_with_remat_policy,
    )
    from torchtitan.experiments.tpu.overrides.real_rope import (  # pylint: disable=g-import-not-at-top
        tpu_real_arithmetic_complex_rope,
    )

    torch.manual_seed(19)
    dev = self.accelerator_device
    v3_config = deepseek_v3_tpu.deepseekv3_configs["671B"].layers[0].attention
    s_len = 512
    x = torch.randn(s_len, v3_config.dim, dtype=torch.bfloat16)
    grad_out = torch.randn_like(x)
    positions = torch.cat([torch.arange(256), torch.arange(256)])
    segment_ids = torch.cat([
        torch.zeros(256, dtype=torch.int32),
        torch.ones(256, dtype=torch.int32),
    ])
    AuxLoss.set_step_denominator(torch.tensor(float(s_len), device=dev))
    self.addCleanup(AuxLoss.set_step_denominator, None)

    for block_size in (1, 4):
      for with_kl in (True, False):
        with self.subTest(block_size=block_size, with_kl=with_kl):
          loss_cfg = (
              IndexerLoss.Config(coeff=1.0, sparse=True, log_metric=False)
              if with_kl
              else None
          )
          base_cfg = deepseek_v32_tpu.indexer_attention(
              v3_config,
              topk=128,
              sparse_attention="absorbed",
              indexer_loss=loss_cfg,
              index_share_block_size=block_size,
              save_output_fp8=False,
          )
          base_cfg.rope = tpu_real_arithmetic_complex_rope(base_cfg.rope)
          fp8_cfg = dataclasses.replace(base_cfg, save_output_fp8=True)
          mod_base = _build(base_cfg)
          for p in mod_base.parameters():
            p.data = p.data.to(torch.bfloat16)
          mod_fp8 = _build(fp8_cfg)
          for p in mod_fp8.parameters():
            p.data = p.data.to(torch.bfloat16)
          mod_fp8.load_state_dict(mod_base.state_dict())

          want_out, want_dx, want_grads, _ = _run(
              mod_base, dev, x, grad_out, positions, segment_ids
          )
          got_out, got_dx, got_grads, _ = _run(
              mod_fp8, dev, x, grad_out, positions, segment_ids
          )
          self.assertLess(
              _relative_error(got_out, want_out), 0.06, f"bs{block_size} kl={with_kl} out"
          )
          self.assertLess(
              _relative_error(got_dx, want_dx), 0.06, f"bs{block_size} kl={with_kl} dx"
          )
          for name, expected in want_grads.items():
            got_g = got_grads[name]
            self.assertTrue(torch.isfinite(got_g).all(), f"{name} finite")
            if expected.abs().max().item() == 0.0:
              self.assertEqual(got_g.abs().max().item(), 0.0, f"{name} zero")
              continue
            rel = _relative_error(got_g, expected)
            cos = torch.nn.functional.cosine_similarity(
                got_g.float().flatten(), expected.float().flatten(), dim=0
            ).item()
            self.assertLess(rel, 0.06, f"bs{block_size} kl={with_kl} {name} rel={rel:.4e}")
            self.assertGreater(cos, 0.997, f"bs{block_size} kl={with_kl} {name} cos={cos:.6f}")

          # Verify production scan_with_remat_policy FX saved set & 0 forward replay.
          mod_scan = _build(fp8_cfg)
          for p in mod_scan.parameters():
            p.data = p.data.to(torch.bfloat16)
          mod_scan = mod_scan.to(dev)
          orig_partition = partitioners.min_cut_rematerialization_partition
          captured: list[tuple[torch.fx.GraphModule, torch.fx.GraphModule]] = []

          def capture(joint, inputs, **kwargs):
            fw, bw = orig_partition(joint, inputs, **kwargs)
            captured.append((fw, bw))
            return fw, bw

          def _op_names(gm):
            ops = []
            for sub in gm.modules():
              if isinstance(sub, torch.fx.GraphModule):
                for n in sub.graph.nodes:
                  if n.op == "call_function" and isinstance(
                      n.target, torch._ops.OpOverload
                  ):
                    ops.append(n.target.name())
            return ops

          param_keys = [n for n, _ in mod_scan.named_parameters()]
          buf_keys = [n for n, _ in mod_scan.named_buffers()]
          xs_params = tuple(
              p.detach().unsqueeze(0).requires_grad_()
              for _, p in mod_scan.named_parameters()
          )
          xs_bufs = tuple(
              b.detach().unsqueeze(0) for _, b in mod_scan.named_buffers()
          )
          n_params = len(param_keys)
          pos_d = positions.to(dev)
          seg_d = segment_ids.to(dev)

          def body(carry, layer_state):
            state_dict = {
                **dict(zip(param_keys, layer_state[:n_params])),
                **dict(zip(buf_keys, layer_state[n_params:])),
            }
            out = torch.func.functional_call(
                mod_scan,
                state_dict,
                (carry, None),
                {"positions": pos_d, "segment_ids": seg_d},
            )
            return out, out.new_zeros(())

          torch._dynamo.reset()
          x_s = x.to(dev).detach().requires_grad_(True)
          with mock.patch.object(
              partitioners, "min_cut_rematerialization_partition", capture
          ):
            carry, _ = scan_with_remat_policy(
                body,
                x_s,
                xs_params + xs_bufs,
                frozenset({ATTENTION_INDEXER_MASK, ATTENTION_INNER_ATTENTION}),
            )
          carry.sum().backward()

          self.assertNotEmpty(captured)
          fw_gm, bw_gm = captured[0]
          fw_ops = _op_names(fw_gm)
          bw_ops = _op_names(bw_gm)
          fwd_op = (
              "pallas::sparse_mla_block_shared_wuv_fwd_fp8"
              if block_size > 1
              else "pallas::sparse_mla_absorbed_wuv_fwd_fp8"
          )
          idx_op = (
              "pallas::lightning_indexer_block_shared_topk"
              if block_size > 1
              else "pallas::lightning_indexer_topk_detached"
          )
          bwd_op = (
              (
                  "pallas::sparse_mla_block_shared_wuv_joint_kl_bwd_fp8"
                  if with_kl
                  else "pallas::sparse_mla_block_shared_wuv_bwd_only_fp8"
              )
              if block_size > 1
              else (
                  "pallas::sparse_mla_absorbed_wuv_joint_kl_bwd_fp8"
                  if with_kl
                  else "pallas::sparse_mla_absorbed_wuv_bwd_only_fp8"
              )
          )
          self.assertIn(idx_op, fw_ops)
          self.assertIn(fwd_op, fw_ops)
          self.assertNotIn(idx_op, bw_ops)
          self.assertNotIn(fwd_op, bw_ops)
          self.assertIn(bwd_op, bw_ops)

          # Assert exact saved tensors for both regions (no bf16/f32 o or q/k/w copies).
          out_node = next(iter(fw_gm.graph.find_nodes(op="output")))
          saved_vals = []
          for arg in out_node.args[0]:
            if isinstance(arg, torch.fx.Node):
              reg = (arg.meta.get("custom") or {}).get(REMAT_REGION)
              if reg in (ATTENTION_INDEXER_MASK, ATTENTION_INNER_ATTENTION):
                v = arg.meta.get("val")
                if isinstance(v, torch.Tensor):
                  saved_vals.append((reg, tuple(v.shape), v.dtype))
          inner_saved = [
              (sh, dt)
              for r, sh, dt in saved_vals
              if r == ATTENTION_INNER_ATTENTION
          ]
          mask_saved = [
              (sh, dt)
              for r, sh, dt in saved_vals
              if r == ATTENTION_INDEXER_MASK
          ]
          self.assertCountEqual(
              inner_saved,
              [
                  ((1, s_len, v3_config.n_heads * v3_config.v_head_dim), torch.int8),
                  ((1, s_len, v3_config.n_heads, 1), torch.float32),
                  ((1, s_len, v3_config.n_heads), torch.float32),
              ],
          )
          expected_mask = (
              [((1, s_len // block_size, 128), torch.int32)]
              if block_size > 1
              else (
                  [((1, s_len, 128), torch.int32), ((1, s_len), torch.float32)]
                  if with_kl
                  else [((1, s_len, 128), torch.int32)]
              )
          )
          self.assertCountEqual(mask_saved, expected_mask)


if __name__ == "__main__":
  absltest.main()
