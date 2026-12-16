"""DeepSeek-V3.2 indexer and sparse MLA on CPU (``testmodel_v32`` sizes).

Numerical parity with MaxText's own JAX ``Indexer`` and ``MLA`` is checked
outside the repo, since MaxText needs a JAX-only environment; these tests pin
the behaviour that parity relies on: the top-k mask, the V3 fallback for short
sequences, the masked attention math, and the gradient barrier.
"""

import dataclasses

from absl.testing import absltest
import torch
import torch.nn.functional as F
import torchtitan.experiments.tpu.deepseek_v3 as deepseek_v3_tpu
from torchtitan.experiments.tpu.deepseek_v3 import config_registry
from torchtitan.experiments.tpu.deepseek_v3.indexer import (
    DeepSeekV32Attention,
    IndexerLoss,
    allowed_keys,
    index_scores,
    masked_attention,
)
from torchtitan.experiments.tpu.distributed.cp_attention import (
    validate_tpu_context_parallel,
)
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.deepseek_v3.model import Attention


def _build(config):
  module = config.build()
  module.init_states(buffer_device=torch.device("cpu"))
  return module


def _unchunked_kl(score, q, k, scale, keys):
  """``IndexerLoss.per_query_sum`` over all queries at once, as first written."""
  logits = torch.einsum("bthd,bshd->bhts", q, k).float() * scale
  target = logits.masked_fill(~keys[:, None], float("-inf")).softmax(-1).sum(1)
  target = target / (target.sum(-1, keepdim=True) + 1e-8)
  prediction = score.float().masked_fill(~keys, float("-inf")).softmax(-1)
  return (target * ((target + 1e-8).log() - (prediction + 1e-8).log())).sum()


class DeepSeekV32IndexerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    torch.manual_seed(0)
    model_config = deepseek_v3_tpu.deepseekv3_configs["testmodel_v32"]
    self.attention_config = model_config.layers[0].attention
    self.attention = _build(self.attention_config)
    self.topk = self.attention.indexer.topk

  def _v3_twin(self) -> Attention:
    """V3 MLA with this layer's weights, without the indexer."""
    v3_fields = {
        f.name: getattr(self.attention_config, f.name)
        for f in dataclasses.fields(Attention.Config)
        if f.init
    }
    v3 = _build(Attention.Config(**v3_fields))
    v3.load_state_dict(
        {k: v for k, v in self.attention.state_dict().items() if "indexer" not in k}
    )
    return v3

  def test_topk_mask_keeps_best_allowed_keys(self):
    seq_len = 3 * self.topk
    score = torch.randn(1, seq_len, seq_len)
    allowed = allowed_keys(seq_len, None, score.device)
    mask = self.attention.indexer.topk_mask(score, allowed)

    self.assertFalse((mask & ~allowed).any(), "a query kept a future key")
    kept = mask.sum(-1)[0]
    expected = torch.clamp(torch.arange(1, seq_len + 1), max=self.topk)
    torch.testing.assert_close(kept, expected)
    # Every kept key scores at least as high as every dropped allowed key.
    for t in range(seq_len):
      row, keep, ok = score[0, t], mask[0, t], allowed[0, t]
      dropped = ok & ~keep
      if dropped.any():
        self.assertGreaterEqual(row[keep].min().item(), row[dropped].max().item())

  def test_topk_mask_breaks_ties_by_key_order(self):
    # Many equal scores: exactly topk keys, the earliest of the tied ones.
    seq_len = 3 * self.topk
    score = torch.zeros(1, seq_len, seq_len)
    score[..., ::2] = 1.0
    allowed = allowed_keys(seq_len, None, score.device)
    mask = self.attention.indexer.topk_mask(score, allowed)
    last = mask[0, -1]
    self.assertEqual(last.sum().item(), self.topk)
    n_high = (seq_len + 1) // 2  # keys 0, 2, 4, ... score 1
    expected = torch.zeros(seq_len, dtype=torch.bool)
    if n_high >= self.topk:
      expected[torch.arange(0, seq_len, 2)[: self.topk]] = True
    else:
      expected[::2] = True
      expected[torch.arange(1, seq_len, 2)[: self.topk - n_high]] = True
    torch.testing.assert_close(last, expected)

  def test_topk_mask_stays_in_document(self):
    seq_len = 3 * self.topk
    segment_ids = torch.zeros(1, seq_len, dtype=torch.int32)
    segment_ids[:, seq_len // 2 :] = 1
    allowed = allowed_keys(seq_len, segment_ids, torch.device("cpu"))
    mask = self.attention.indexer.topk_mask(torch.randn(1, seq_len, seq_len), allowed)
    cross_document = segment_ids[:, :, None] != segment_ids[:, None, :]
    self.assertFalse((mask & cross_document).any())

  def test_bit_search_threshold_matches_sort(self):
    seq_len = 3 * self.topk
    segment_ids = torch.zeros(1, seq_len, dtype=torch.int32)
    segment_ids[:, seq_len // 3 :] = 1
    allowed = allowed_keys(seq_len, segment_ids, torch.device("cpu"))
    indexer = self.attention.indexer
    bits = dataclasses.replace(
        self.attention_config.indexer, threshold_search="bits"
    ).build()
    for dtype in (torch.float32, torch.bfloat16):
      # Rounded scores tie often, and both zeros appear, as after relu and a
      # signed weighted sum.
      score = (torch.randn(2, seq_len, seq_len) * 4).round().to(dtype)
      score[0, :, ::5] = -0.0
      with self.subTest(dtype=dtype):
        torch.testing.assert_close(
            bits.topk_mask(score, allowed), indexer.topk_mask(score, allowed)
        )
    with self.assertRaisesRegex(ValueError, "16- or 32-bit"):
      bits.topk_mask(torch.zeros(1, seq_len, seq_len, dtype=torch.float64), allowed)

  def test_masked_attention_matches_causal_sdpa(self):
    batch, seq_len, heads, head_dim = 2, 24, 4, 16
    q, k, v = (torch.randn(batch, seq_len, heads, head_dim) for _ in range(3))
    scale = 0.3
    causal = allowed_keys(seq_len, None, q.device).expand(batch, -1, -1)
    got = masked_attention(q, k, v, causal, scale)
    want = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        is_causal=True, scale=scale,
    ).transpose(1, 2)
    # f32 on CPU, same math: only the summation order differs.
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)

  def test_index_scores_match_per_head_sum(self):
    batch, seq_len, heads, head_dim = 2, 6, 3, 8
    q = torch.randn(batch, seq_len, heads, head_dim)
    k = torch.randn(batch, seq_len, head_dim)
    weights = torch.randn(batch, seq_len, heads)
    want = torch.zeros(batch, seq_len, seq_len)
    for h in range(heads):
      want += weights[:, :, h, None] * (q[:, :, h] @ k.transpose(1, 2)).relu()
    torch.testing.assert_close(index_scores(q, k, weights), want)

  def test_refuses_context_parallel(self):
    config = config_registry.deepseek_v3_671b_proxy_scan()
    deepseek_v3_tpu.with_indexer(config.model_spec.model)
    config.parallelism.context_parallel_degree = 2
    with self.assertRaisesRegex(
        NotImplementedError, "DeepSeekV32Attention.*context_parallel_degree=1"
    ):
      validate_tpu_context_parallel(config.model_spec.model, config.parallelism)

  def test_short_sequence_runs_as_v3(self):
    # At seq_len <= topk every query keeps all its keys: V3's attention.
    v3 = self._v3_twin()
    x = torch.randn(self.topk, self.attention.dim)
    torch.testing.assert_close(self.attention(x, None), v3(x, None))

  def test_long_sequence_uses_the_mask(self):
    # Same weights, a sequence past topk: the output differs from full causal
    # attention for queries that drop keys, and matches it for those that keep all.
    seq_len = 3 * self.topk
    x = torch.randn(seq_len, self.attention.dim)
    v3 = self._v3_twin()
    sparse, dense = self.attention(x, None), v3(x, None)
    torch.testing.assert_close(sparse[: self.topk], dense[: self.topk])
    self.assertFalse(torch.allclose(sparse[self.topk :], dense[self.topk :]))

  def test_lm_loss_gives_the_indexer_zero_gradients(self):
    # Short (V3 path) and long (sparse path) sequences.
    for seq_len in (self.topk, 3 * self.topk):
      self.attention.zero_grad(set_to_none=True)
      x = torch.randn(seq_len, self.attention.dim, requires_grad=True)
      self.attention(x, None).square().mean().backward()
      for name, param in self.attention.named_parameters():
        if name.startswith("indexer."):
          # Zero, as MaxText: trainable, so AdamW weight decay still applies.
          torch.testing.assert_close(param.grad, torch.zeros_like(param))
        else:
          self.assertIsNotNone(param.grad, name)

  def _with_loss(self, sparse: bool) -> DeepSeekV32Attention:
    config = dataclasses.replace(
        self.attention_config,
        indexer_loss=IndexerLoss.Config(coeff=1.0, sparse=sparse),
    )
    attention = _build(config)
    attention.load_state_dict(self.attention.state_dict())
    return attention

  def test_kl_is_zero_when_the_indexer_matches_attention(self):
    batch, seq_len, heads, head_dim, scale = 1, 24, 4, 16, 0.25
    q = torch.randn(batch, seq_len, heads, head_dim)
    k = torch.randn(batch, seq_len, heads, head_dim)
    allowed = allowed_keys(seq_len, None, q.device)
    logits = torch.einsum("bthd,bshd->bhts", q, k) * scale
    target = logits.masked_fill(~allowed[:, None], float("-inf")).softmax(-1).sum(1)
    loss = IndexerLoss(IndexerLoss.Config(coeff=1.0))
    matched = loss.per_query_sum(target.log(), q, k, scale, allowed, allowed)
    unmatched = loss.per_query_sum(
        torch.randn(batch, seq_len, seq_len), q, k, scale, allowed, allowed
    )
    self.assertLess(matched.abs().item(), 1e-4)
    self.assertGreater(unmatched.item(), 0.1)

  def test_kl_matches_the_unchunked_formula(self):
    # Past two query chunks (the last one partial) and two documents, so the
    # chunking, the document mask, and both stages' key sets all count.
    batch, seq_len, heads, head_dim, scale = 1, 296, 2, 8, 0.3
    segment_ids = torch.zeros(batch, seq_len, dtype=torch.int32)
    segment_ids[:, 100:] = 1
    allowed = allowed_keys(seq_len, segment_ids, torch.device("cpu"))
    score = torch.randn(batch, seq_len, seq_len)
    topk_mask = self.attention.indexer.topk_mask(score, allowed)
    q = torch.randn(batch, seq_len, heads, head_dim)
    k = torch.randn(batch, seq_len, heads, head_dim)
    for sparse, keys in ((False, allowed), (True, topk_mask)):
      loss = IndexerLoss(IndexerLoss.Config(coeff=1.0, sparse=sparse))
      with self.subTest(sparse=sparse):
        torch.testing.assert_close(
            loss.per_query_sum(score, q, k, scale, allowed, topk_mask),
            _unchunked_kl(score, q, k, scale, keys),
        )

  def test_kl_takes_the_kernels_topk_lse(self):
    # The MLA kernel's lse (over each query's top-k keys) replaces the sparse
    # stage's softmax normalization; the dense stage ignores it.
    batch, seq_len, heads, head_dim, scale = 1, 3 * self.topk, 2, 8, 0.3
    allowed = allowed_keys(seq_len, None, torch.device("cpu"))
    score = torch.randn(batch, seq_len, seq_len)
    topk_mask = self.attention.indexer.topk_mask(score, allowed)
    q = torch.randn(batch, seq_len, heads, head_dim)
    k = torch.randn(batch, seq_len, heads, head_dim)
    logits = torch.einsum("bthd,bshd->bhts", q, k) * scale
    topk_lse = logits.masked_fill(~topk_mask[:, None], float("-inf")).logsumexp(-1)
    for sparse in (False, True):
      loss = IndexerLoss(IndexerLoss.Config(coeff=1.0, sparse=sparse))
      with self.subTest(sparse=sparse):
        torch.testing.assert_close(
            loss.per_query_sum(
                score, q, k, scale, allowed, topk_mask, topk_lse[:, :, None]
            ),
            loss.per_query_sum(score, q, k, scale, allowed, topk_mask),
        )

  def test_indexer_loss_trains_only_the_indexer(self):
    seq_len = 3 * self.topk
    AuxLoss.set_step_denominator(torch.tensor(float(seq_len)))
    # Class state: later tests must not inherit this step's denominator.
    self.addCleanup(AuxLoss.set_step_denominator, None)
    x = torch.randn(seq_len, self.attention.dim)
    for sparse in (False, True):
      with_loss = self._with_loss(sparse)
      x_with = x.clone().requires_grad_()
      with_loss(x_with, None).square().mean().backward()
      x_without = x.clone().requires_grad_()
      self.attention.zero_grad()
      self.attention(x_without, None).square().mean().backward()
      # Same gradient into the layer input and MLA weights; the indexer gets one.
      torch.testing.assert_close(x_with.grad, x_without.grad)
      torch.testing.assert_close(
          with_loss.wkv_b.weight.grad, self.attention.wkv_b.weight.grad
      )
      for name, param in with_loss.indexer.named_parameters():
        self.assertGreater(param.grad.abs().sum().item(), 0.0, f"{sparse=} {name}")

  def test_indexer_loss_metric_name_survives_a_renamed_subclass(self):
    loss = IndexerLoss(IndexerLoss.Config(coeff=1.0))
    # What SimpleFSDP does to every wrapped module (simple_fsdp.py:238).
    loss.__class__ = type("SimpleFSDPIndexerLoss_0", (IndexerLoss,), {})
    self.assertEqual(loss.metric_name, "indexer_loss")

  def test_requires_query_latent(self):
    v3_config = deepseek_v3_tpu.deepseekv3_configs["testmodel_moe"].layers[0].attention
    with self.assertRaisesRegex(ValueError, "q_lora_rank"):
      deepseek_v3_tpu.indexer_attention(v3_config).build()

  def test_model_builds_v32_attention_in_every_layer(self):
    model_config = deepseek_v3_tpu.deepseekv3_configs["testmodel_v32"]
    self.assertTrue(
        all(
            isinstance(layer.attention, DeepSeekV32Attention.Config)
            for layer in model_config.layers
        )
    )

  def test_pallas_flag_validation(self):
    with self.assertRaisesRegex(ValueError, "sparse_attention='mla'"):
      dataclasses.replace(
          self.attention_config, sparse_attention="reference", use_pallas_kl_bwd=True
      ).build()
    with self.assertRaisesRegex(ValueError, "indexer_loss.sparse=True"):
      dataclasses.replace(
          self.attention_config,
          sparse_attention="mla",
          indexer_loss=IndexerLoss.Config(coeff=1e-4, sparse=False, log_metric=False),
          use_pallas_kl_bwd=True,
      ).build()
    with self.assertRaisesRegex(ValueError, "log_metric=False"):
      dataclasses.replace(
          self.attention_config,
          sparse_attention="mla",
          indexer_loss=IndexerLoss.Config(coeff=1e-4, sparse=True, log_metric=True),
          use_pallas_kl_bwd=True,
      ).build()
    with self.assertRaisesRegex(ValueError, "sparse_attention='mla'"):
      dataclasses.replace(
          self.attention_config,
          sparse_attention="reference",
          use_pallas_mask_bits_indexer=True,
      ).build()
    with self.assertRaisesRegex(ValueError, "use_pallas_kl_bwd=True"):
      dataclasses.replace(
          self.attention_config,
          sparse_attention="mla",
          indexer_loss=IndexerLoss.Config(coeff=1e-4, sparse=True, log_metric=False),
          use_pallas_kl_bwd=False,
          use_pallas_mask_bits_indexer=True,
      ).build()
    # No-KL mode with use_pallas_mask_bits_indexer=True is valid.
    attn_no_kl = dataclasses.replace(
        self.attention_config,
        sparse_attention="mla",
        indexer_loss=None,
        use_pallas_kl_bwd=False,
        use_pallas_mask_bits_indexer=True,
    ).build()
    self.assertTrue(attn_no_kl.use_pallas_mask_bits_indexer)

  def test_mask_bits_indexer_unsupported_shape_logs_warning_and_falls_back(self):
    from unittest import mock  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.deepseek_v3 import indexer as idx_mod  # pylint: disable=g-import-not-at-top

    attn = dataclasses.replace(
        self.attention_config,
        sparse_attention="mla",
        indexer_loss=None,
        use_pallas_mask_bits_indexer=True,
    ).build()
    b, s = 1, 32  # S=32 > topk=16 (sparse) but not a multiple of 128 -> fallback
    x = torch.randn(b * s, self.attention_config.dim)
    q_latent = torch.randn(b * s, self.attention_config.q_lora_rank)
    fake_q = torch.randn(b, s, self.attention_config.n_heads * (128 + 64))
    fake_kv = torch.randn(b, s, self.attention_config.n_heads * (128 + 128))
    fake_k_pe = torch.randn(b, s, 64)
    fake_cos = torch.ones(b, s, 64)
    fake_sin = torch.zeros(b, s, 64)
    fake_seg = torch.zeros(b, s, dtype=torch.int32)
    fake_out = torch.zeros(b, s, self.attention_config.n_heads * 128)
    with (
        mock.patch.object(
            idx_mod,
            "mla_kernel_inputs",
            return_value=(fake_q, fake_kv, fake_k_pe, fake_cos, fake_sin, fake_seg),
        ),
        mock.patch(
            "torchtitan.experiments.tpu.kernels.mla_attention.pack_mask_bits",
            return_value=torch.zeros(b, s, 128, dtype=torch.int32),
        ) as mock_pack,
        mock.patch(
            "torchtitan.experiments.tpu.kernels.mla_attention.mla_attention",
            return_value=fake_out,
        ),
        self.assertLogs(idx_mod.logger, level="WARNING") as cm,
    ):
      out = attn._mla_attention(x, q_latent, None, None, None, sparse=True)
    self.assertEqual(out.shape, fake_out.shape)
    mock_pack.assert_called_once()
    self.assertTrue(any("falling back to XLA bit-search" in m for m in cm.output))

  def test_indexer_loss_log_metric_false_is_scan_safe(self):
    from torchtitan.experiments.tpu.deepseek_v3.indexer import _ScaleGradByDenom  # pylint: disable=g-import-not-at-top
    from torchtitan.models.common.aux_loss import AuxLoss, _zero_aux_losses  # pylint: disable=g-import-not-at-top

    before_counts = dict(AuxLoss._group_counts)
    loss = IndexerLoss(IndexerLoss.Config(coeff=1e-4, sparse=True, log_metric=False))
    self.assertNotIn("instance_acc", loss._buffers)
    self.assertEqual(dict(AuxLoss._group_counts), before_counts)
    loss._init_self_buffers()
    self.assertNotIn("instance_acc", loss._buffers)
    # Optimizer step pre-hook must skip AuxLoss instances without instance_acc.
    _zero_aux_losses([loss])
    self.assertEqual(AuxLoss.group_acc, {})

    # Verify _ScaleGradByDenom divides backward gradient by denom accurately.
    x = torch.randn(4, 8, requires_grad=True)
    denom = torch.tensor(256.0)
    y = _ScaleGradByDenom.apply(x, denom)
    torch.testing.assert_close(y, x)
    g = torch.randn_like(x)
    (y * g).sum().backward()
    torch.testing.assert_close(x.grad, g / 256.0)

  def _absorbed_attention_config(
      self,
      *,
      topk: int = 16,
      indexer_loss: IndexerLoss.Config | None = None,
      index_share_block_size: int = 1,
  ) -> DeepSeekV32Attention.Config:
    """Builds a small valid sparse_attention='absorbed' config (qk_rope_head_dim=64)."""
    import torchtitan.models.common as common_models  # pylint: disable=g-import-not-at-top
    import torchtitan.models.deepseek_v3 as deepseek_v3_models  # pylint: disable=g-import-not-at-top

    rope = common_models.ComplexRoPE.Config(
        dim=64, max_context_length=128, theta=10000.0,
        scaling="yarn", rope_factor=40.0, beta_fast=32.0, beta_slow=1.0,
        original_seq_len=128,
    )
    layers = deepseek_v3_models._build_dsv3_layers(
        n_layers=1, n_dense_layers=1, dim=128, n_heads=4, q_lora_rank=64,
        kv_lora_rank=256, qk_nope_head_dim=128, qk_rope_head_dim=64,
        v_head_dim=128, mscale=0.70, dense_hidden_dim=256, moe_hidden_dim=128,
        num_experts=4, num_shared_experts=1, router_top_k=2,
        router_score_func=common_models.Softmax.Config(), attn_backend="sdpa",
        moe_comm_backend="standard", non_blocking_capacity_factor=None,
        rope=rope,
    )
    return deepseek_v3_tpu.indexer_attention(
        layers[0].attention,
        num_index_heads=4,
        index_head_dim=64,
        topk=topk,
        sparse_attention="absorbed",
        indexer_loss=indexer_loss,
        index_share_block_size=index_share_block_size,
    )

  def test_absorbed_sparse_mla_matches_reference_forward_and_backward(self):
    torch.manual_seed(7)
    loss_cfg = IndexerLoss.Config(coeff=1e-2, sparse=True, log_metric=False)
    abs_cfg = self._absorbed_attention_config(topk=16, indexer_loss=loss_cfg)
    ref_cfg = dataclasses.replace(abs_cfg, sparse_attention="reference")
    abs_mod = _build(abs_cfg)
    ref_mod = _build(ref_cfg)
    ref_mod.load_state_dict(abs_mod.state_dict())

    seq_len = 48
    x = torch.randn(seq_len, abs_mod.dim)
    positions = torch.cat([torch.arange(24), torch.arange(24)])
    grad_out = torch.randn(seq_len, abs_mod.dim)
    AuxLoss.set_step_denominator(torch.tensor(float(seq_len)))
    self.addCleanup(AuxLoss.set_step_denominator, None)

    x_ref = x.clone().requires_grad_(True)
    y_ref = ref_mod(x_ref, None, positions=positions)
    y_ref.backward(grad_out)

    x_abs = x.clone().requires_grad_(True)
    y_abs = abs_mod(x_abs, None, positions=positions)
    y_abs.backward(grad_out)

    torch.testing.assert_close(y_abs, y_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x_abs.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    for name, p_ref in ref_mod.named_parameters():
      p_abs = dict(abs_mod.named_parameters())[name]
      self.assertIsNotNone(p_abs.grad, name)
      torch.testing.assert_close(p_abs.grad, p_ref.grad, atol=1e-4, rtol=1e-4)

  def test_absorbed_block_shared_runs_forward_and_backward(self):
    torch.manual_seed(11)
    loss_cfg = IndexerLoss.Config(coeff=1e-2, sparse=True, log_metric=False)
    mod = _build(
        self._absorbed_attention_config(
            topk=16, indexer_loss=loss_cfg, index_share_block_size=4
        )
    )
    seq_len = 48
    x = torch.randn(seq_len, mod.dim, requires_grad=True)
    positions = torch.cat([torch.arange(24), torch.arange(24)])
    AuxLoss.set_step_denominator(torch.tensor(float(seq_len)))
    self.addCleanup(AuxLoss.set_step_denominator, None)
    y = mod(x, None, positions=positions)
    y.sum().backward()
    self.assertTrue(torch.isfinite(y).all())
    self.assertTrue(torch.isfinite(x.grad).all())
    self.assertGreater(mod.indexer.wq_b.weight.grad.abs().max().item(), 0.0)

  def test_absorbed_validation_and_cp_validator(self):
    base = self._absorbed_attention_config(topk=16)
    with self.assertRaisesRegex(ValueError, "index_share_block_size > 1"):
      dataclasses.replace(
          base, sparse_attention="reference", index_share_block_size=4
      ).build()
    with self.assertRaisesRegex(ValueError, "indexer_loss.sparse=True"):
      dataclasses.replace(
          base,
          indexer_loss=IndexerLoss.Config(coeff=1e-4, sparse=False, log_metric=False),
      ).build()
    with self.assertRaisesRegex(ValueError, "log_metric=False"):
      dataclasses.replace(
          base,
          indexer_loss=IndexerLoss.Config(coeff=1e-4, sparse=True, log_metric=True),
      ).build()
    # CP validator allows sparse_attention='absorbed' recipes.
    cp_cfg = config_registry.deepseek_v32_671b_proxy_32k_cp8_absorbed()
    validate_tpu_context_parallel(cp_cfg.model_spec.model, cp_cfg.parallelism)
    # Still rejects sparse_attention='mla' with CP > 1.
    mla_cfg = config_registry.deepseek_v32_671b_proxy_scan_mla()
    mla_cfg.parallelism.context_parallel_degree = 2
    with self.assertRaisesRegex(NotImplementedError, "sparse_attention='absorbed'"):
      validate_tpu_context_parallel(mla_cfg.model_spec.model, mla_cfg.parallelism)

  def test_resolve_cp_group_prefers_saved_mesh_over_spmd_context(self):
    """_resolve_cp_group uses inner_attention._cp_rank_mesh even outside a CP SPMD mesh."""
    from types import SimpleNamespace
    from torchtitan.experiments.tpu.deepseek_v3.indexer import _resolve_cp_group  # pylint: disable=g-import-not-at-top

    fake_group = SimpleNamespace(size=lambda: 4)
    fake_mesh = SimpleNamespace(get_group=lambda: fake_group)
    inner = SimpleNamespace(_cp_rank_mesh=fake_mesh)
    self.assertIs(_resolve_cp_group(inner), fake_group)
    # Size-1 saved mesh returns None (no active CP).
    size1_group = SimpleNamespace(size=lambda: 1)
    inner1 = SimpleNamespace(_cp_rank_mesh=SimpleNamespace(get_group=lambda: size1_group))
    self.assertIsNone(_resolve_cp_group(inner1))

  def test_absorbed_sparse_mla_under_layer_stack_scan_grads(self):
    """Under LayerStack scan, no-KL yields non-None zero indexer grads and KL matches loop."""
    from torch import nn
    from torchtitan.experiments.tpu.graph_trainer.layer_stack import (  # pylint: disable=g-import-not-at-top
        LayerStack,
        LayerStackHolder,
    )

    class _AttnOnlyLayer(nn.Module):
      def __init__(self, attn_cfg):
        super().__init__()
        self.attention = _build(attn_cfg)

      def forward(self, h, attention_masks=None, positions=None, segment_ids=None):
        return h + self.attention(h, attention_masks, positions=positions, segment_ids=segment_ids)

    torch.manual_seed(17)
    seq_len = 48
    positions = torch.cat([torch.arange(24), torch.arange(24)])
    AuxLoss.set_step_denominator(torch.tensor(float(seq_len)))
    self.addCleanup(AuxLoss.set_step_denominator, None)

    for with_kl in (False, True):
      with self.subTest(with_kl=with_kl):
        loss_cfg = (
            IndexerLoss.Config(coeff=1e-2, sparse=True, log_metric=False)
            if with_kl
            else None
        )
        attn_cfg = self._absorbed_attention_config(topk=16, indexer_loss=loss_cfg)
        # ComplexRoPE uses view_as_complex which scan rejects; production scan
        # recipes install _REAL_ROPE_OVERRIDE (CosSinRoPE).
        import torchtitan.models.common as common_models  # pylint: disable=g-import-not-at-top
        attn_cfg = dataclasses.replace(
            attn_cfg,
            rope=common_models.CosSinRoPE.Config(
                dim=64, max_context_length=128, theta=10000.0,
            ),
        )
        layers_scan = nn.ModuleDict(
            {str(i): _AttnOnlyLayer(attn_cfg) for i in range(2)}
        )
        layers_loop = nn.ModuleDict(
            {str(i): _AttnOnlyLayer(attn_cfg) for i in range(2)}
        )
        layers_loop.load_state_dict(layers_scan.state_dict())

        holder_scan = LayerStackHolder()
        stack_scan = LayerStack(layers_scan, holder_scan)
        stack_scan.unregister_and_allocate()
        with torch.no_grad():
          for name, p in holder_scan.named_parameters():
            p.normal_(0.0, 0.02)
        # Sync exact stacked weights into loop model.
        for i in range(2):
          for name, p in layers_loop[str(i)].named_parameters():
            key = name.replace(".", "__")
            with torch.no_grad():
              p.copy_(holder_scan._parameters[key][i])

        x_base = torch.randn(seq_len, attn_cfg.dim)
        g_out = torch.randn_like(x_base)
        x_loop = x_base.clone().requires_grad_(True)
        h_loop = x_loop
        for i in range(2):
          h_loop = layers_loop[str(i)](h_loop, None, positions)
        (h_loop * g_out).sum().backward()

        x_scan = x_base.clone().requires_grad_(True)
        h_scan = stack_scan.run(x_scan, None, positions, use_scan=True)
        (h_scan * g_out).sum().backward()

        torch.testing.assert_close(h_scan, h_loop, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x_scan.grad, x_loop.grad, atol=1e-4, rtol=1e-4)
        for key, param in holder_scan.named_parameters():
          self.assertIsNotNone(param.grad, f"missing grad for {key}")
          if "indexer" in key and not with_kl:
            self.assertEqual(param.grad.abs().max().item(), 0.0, key)
          elif "indexer" in key and with_kl:
            self.assertGreater(param.grad.abs().max().item(), 0.0, key)
          want = torch.stack(
              [dict(layers_loop[str(i)].named_parameters())[key.replace("__", ".")].grad for i in range(2)],
              dim=0,
          )
          torch.testing.assert_close(param.grad, want, atol=1e-4, rtol=1e-4, msg=key)

  def test_absorbed_cp_missing_or_misaligned_unflatten_seq_len_raises(self):
    """CP absorbed forward rejects unset or misaligned unflatten_seq_len."""
    from types import SimpleNamespace
    from torchtitan.experiments.tpu.components.unflatten_shim import (  # pylint: disable=g-import-not-at-top
        set_unflatten_seq_len,
    )
    from torchtitan.experiments.tpu.distributed.cp_attention import (  # pylint: disable=g-import-not-at-top
        KVAllGatherCPScaledDotProductInnerAttention,
    )

    mod = _build(self._absorbed_attention_config(topk=16))
    fake_cp_inner = KVAllGatherCPScaledDotProductInnerAttention.Config().build()
    fake_cp_inner._cp_rank_mesh = SimpleNamespace(
        get_group=lambda: SimpleNamespace(size=lambda: 2)
    )
    mod.inner_attention = fake_cp_inner

    x = torch.randn(192, mod.dim)
    positions = torch.arange(192)

    with self.assertRaisesRegex(ValueError, "unflatten_seq_len"):
      mod(x, None, positions=positions)

    with set_unflatten_seq_len(255):
      with self.assertRaisesRegex(ValueError, "divisible by cp"):
        mod(x, None, positions=positions)

    with set_unflatten_seq_len(256):
      with self.assertRaisesRegex(ValueError, "divisible by full_seq // cp"):
        mod(x, None, positions=positions)


if __name__ == "__main__":
  absltest.main()
