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
import torchtitan.experiments.tpu.deepseek_v32 as deepseek_v32_tpu
from torchtitan.experiments.tpu.deepseek_v32.model import (
    DeepSeekV32Attention,
    _kth_largest,
    _order_key,
    allowed_keys,
    index_scores,
    masked_attention,
)
from torchtitan.experiments.tpu.distributed.cp_attention import (
    validate_tpu_context_parallel,
)
from torchtitan.models.deepseek_v3.attention import DeepSeekMLAAttention as Attention


def _build(config):
  module = config.build()
  module.init_states(buffer_device=torch.device("cpu"))
  return module


class DeepSeekV32IndexerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    torch.manual_seed(0)
    model_config = deepseek_v32_tpu.deepseekv32_configs["testmodel_v32"]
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
    # Every key above the k-th score, then the earliest keys tied at it, up to
    # exactly topk keys.
    seq_len = 3 * self.topk
    n_above = self.topk // 4
    score = torch.zeros(1, seq_len, seq_len)
    score[..., ::2] = 1.0  # tied at the k-th score
    score[..., -n_above:] = 2.0  # above it
    allowed = allowed_keys(seq_len, None, score.device)
    mask = self.attention.indexer.topk_mask(score, allowed)
    last = mask[0, -1]
    self.assertEqual(last.sum().item(), self.topk)
    expected = torch.zeros(seq_len, dtype=torch.bool)
    expected[-n_above:] = True
    expected[torch.arange(0, seq_len, 2)[: self.topk - n_above]] = True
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

  def test_int32_bit_search_matches_int64_search(self):
    # The search before the sign bit was split out: int64 keys, so adding
    # 2**31 to the lowest 32-bit key does not overflow.
    def int64_kth_largest(score, k):
      key = score.view(torch.int32).to(torch.int64)
      key = key ^ ((key >> 31) & ((1 << 31) - 1))
      key = key.masked_fill(score == 0, 0)
      threshold = torch.full_like(key[..., :1], -(1 << 31))
      for bit in reversed(range(32)):
        candidate = threshold + (1 << bit)
        keep = (key >= candidate).sum(dim=-1, keepdim=True) >= k
        threshold = torch.where(keep, candidate, threshold)
      return threshold

    # Rows whose k-th score is negative, zero (either sign), positive, -inf,
    # or a float32 extreme.
    k = 4
    score = torch.randn(64, 16) * 1e3
    score[1] = -torch.rand(16)
    score[2, :k] = -0.0
    score[2, k:] = -1.0
    score[3] = float("-inf")
    score[4, :k] = torch.finfo(torch.float32).max
    score[5, :k] = -torch.finfo(torch.float32).max
    score[5, k:] = float("-inf")
    score[6, :k] = torch.finfo(torch.float32).tiny
    got = _kth_largest(_order_key(score), k, bits=32)
    self.assertEqual(got.dtype, torch.int32)
    torch.testing.assert_close(got.long(), int64_kth_largest(score, k))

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

  def test_bf16_indexer_ranks_float32_scores(self):
    # MaxText's head weights and head sum are FP32 (attention_mla.py:171-184).
    # Here head 0 gives every key 256 and head 1 adds 0.25 * key: in BF16,
    # whose values near 256 are 2 apart, keys 5-7 would tie and top-1 keep 5.
    num_keys = 8
    q = torch.eye(2).view(1, 1, 2, 2)
    k = torch.stack(
        [torch.full((num_keys,), 256.0), 0.25 * torch.arange(num_keys)], dim=-1
    ).unsqueeze(0)
    weights = torch.ones(1, 1, 2)
    score = index_scores(
        q.bfloat16(), k.bfloat16(), weights.bfloat16()
    )
    torch.testing.assert_close(
        score, (256 + 0.25 * torch.arange(num_keys)).view(1, 1, -1),
        rtol=0, atol=0,
    )
    top1 = dataclasses.replace(self.attention_config.indexer, topk=1).build()
    allowed = torch.ones(1, 1, num_keys, dtype=torch.bool)
    self.assertEqual(top1.topk_mask(score, allowed)[0, 0].nonzero().item(), 7)

    # The head weights come out of the BF16 model in FP32.
    indexer = self.attention.indexer.to(torch.bfloat16)
    seq_len = 4
    x = torch.randn(seq_len, self.attention_config.dim, dtype=torch.bfloat16)
    q_latent = torch.randn(
        seq_len, self.attention_config.q_lora_rank, dtype=torch.bfloat16
    )
    _, _, weights = indexer(x, q_latent)
    self.assertEqual(weights.dtype, torch.float32)

  def test_refuses_context_parallel(self):
    config = config_registry.deepseek_v3_671b_proxy_scan()
    deepseek_v32_tpu.with_indexer(config.model)
    config.parallelism.context_parallel_degree = 2
    with self.assertRaisesRegex(
        NotImplementedError, "DeepSeekV32Attention.*context_parallel_degree=1"
    ):
      validate_tpu_context_parallel(config.model, config.parallelism)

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

  def test_requires_query_latent(self):
    v3_config = deepseek_v3_tpu.deepseekv3_configs["testmodel_moe"].layers[0].attention
    with self.assertRaisesRegex(ValueError, "q_lora_rank"):
      deepseek_v32_tpu.indexer_attention(v3_config).build()

  def test_model_builds_v32_attention_in_every_layer(self):
    model_config = deepseek_v32_tpu.deepseekv32_configs["testmodel_v32"]
    self.assertTrue(
        all(
            isinstance(layer.attention, DeepSeekV32Attention.Config)
            for layer in model_config.layers
        )
    )


if __name__ == "__main__":
  absltest.main()
