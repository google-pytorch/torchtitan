"""DeepSeek-V3.2 indexer and sparse MLA on CPU (``testmodel_v32`` sizes).

Numerical parity with MaxText's own JAX ``Indexer`` and ``MLA`` is checked
outside the repo, since MaxText needs a JAX-only environment; these tests pin
the behaviour that parity relies on: the top-k mask, the V3 fallback for short
sequences, the masked attention math, and the gradient barrier.
"""

import dataclasses
import types
from types import SimpleNamespace

from absl.testing import absltest
import torch
import torch.nn.functional as F
import torchtitan.experiments.tpu.deepseek_v3 as deepseek_v3_tpu
from torchtitan.experiments.tpu.deepseek_v3 import config_registry
import torchtitan.experiments.tpu.deepseek_v32 as deepseek_v32_tpu
from torchtitan.experiments.graph_trainer.common_utils import (
    annotate_module_fqns,
)
from torchtitan.experiments.tpu.components.unflatten_shim import (
    set_unflatten_seq_len,
)
from torchtitan.experiments.tpu.deepseek_v3.infra.parallelize import (
    parallelize_deepseekv3,
)
from torchtitan.experiments.tpu.deepseek_v32.model import (
    DeepSeekV32Attention,
    IndexerLoss,
    _kth_largest,
    _order_key,
    allowed_keys,
    index_scores,
    masked_attention,
)
from torchtitan.experiments.tpu.distributed.cp_attention import (
    validate_tpu_context_parallel,
)
from torchtitan.models.common.aux_loss import AuxLoss, _zero_aux_losses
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

  def test_short_sequence_packed_documents_do_not_leak(self):
    # When seq_len <= topk on the reference path, packed sequences passing
    # segment_ids or resetting positions must still isolate documents (matching
    # the sparse S > topk path).
    seq_len = self.topk
    half = seq_len // 2
    x = torch.randn(seq_len, self.attention.dim)
    x_perturbed = x.clone()
    x_perturbed[:half] += 5.0
    segment_ids = torch.zeros(seq_len, dtype=torch.int32)
    segment_ids[half:] = 1
    positions = torch.cat(
        [torch.arange(half, dtype=torch.int32), torch.arange(half, dtype=torch.int32)]
    )
    for label, kwargs in (
        ("segment_ids", {"segment_ids": segment_ids}),
        ("positions", {"positions": positions}),
    ):
      with self.subTest(mode=label):
        out = self.attention(x, None, **kwargs)
        out_perturbed = self.attention(x_perturbed, None, **kwargs)
        torch.testing.assert_close(
            out[half:], out_perturbed[half:], rtol=0, atol=0
        )
        self.assertFalse(torch.allclose(out[:half], out_perturbed[:half]))
        if label == "positions":
          torch.testing.assert_close(out[half:], self.attention(x[half:], None))

  def test_short_sequence_simple_fsdp_subclass_isolates_packed_documents(self):
    # SimpleFSDP rewrites module.__class__ without overriding forward
    # (simple_fsdp.py:238); packed-document masking must still hold.
    inner_cls = type(self.attention.inner_attention)
    self.attention.inner_attention.__class__ = type(
        f"SimpleFSDP{inner_cls.__name__}_0",
        (inner_cls,),
        {},
    )
    seq_len = self.topk
    half = seq_len // 2
    x = torch.randn(seq_len, self.attention.dim)
    x_perturbed = x.clone()
    x_perturbed[:half] += 5.0
    positions = torch.cat(
        [torch.arange(half, dtype=torch.int32), torch.arange(half, dtype=torch.int32)]
    )
    out = self.attention(x, None, positions=positions)
    out_perturbed = self.attention(x_perturbed, None, positions=positions)
    torch.testing.assert_close(out[half:], out_perturbed[half:], rtol=0, atol=0)
    self.assertFalse(torch.allclose(out[:half], out_perturbed[:half]))

  def test_short_sequence_instance_patched_forward_is_not_bypassed(self):
    # Kernels like use_tokamax_splash_attention_patch bind a new forward on the
    # inner_attention instance without changing its class; do not bypass them.
    called = []
    orig_forward = self.attention.inner_attention.forward

    def patched_forward(module, q, k, v, **kwargs):
      called.append((kwargs.get("positions"), kwargs.get("segment_ids")))
      return orig_forward(q, k, v, **kwargs)

    self.attention.inner_attention.forward = types.MethodType(
        patched_forward, self.attention.inner_attention
    )
    seq_len = self.topk
    x = torch.randn(seq_len, self.attention.dim)
    positions = torch.arange(seq_len, dtype=torch.int32)
    self.attention(x, None, positions=positions)
    self.assertLen(called, 1)
    self.assertIs(called[0][0], positions)

  def test_short_sequence_batched_unflatten_isolates_packed_documents(self):
    # Two folded sequences of length topk (total tokens > topk, sparse=False):
    # _split_sequences must reshape into [2, topk, ...] and isolate documents.
    seq_len = self.topk
    half = seq_len // 2
    x = torch.randn(2 * seq_len, self.attention.dim)
    x_perturbed = x.clone()
    x_perturbed[:half] += 5.0
    one_row_pos = torch.cat(
        [torch.arange(half, dtype=torch.int32), torch.arange(half, dtype=torch.int32)]
    )
    positions = torch.cat([one_row_pos, one_row_pos])
    with set_unflatten_seq_len(seq_len):
      out = self.attention(x, None, positions=positions)
      out_perturbed = self.attention(x_perturbed, None, positions=positions)
    # Doc 1 of sequence 0 and all of sequence 1 are unaffected by doc 0 of seq 0.
    torch.testing.assert_close(out[half:], out_perturbed[half:], rtol=0, atol=0)
    self.assertFalse(torch.allclose(out[:half], out_perturbed[:half]))

  def test_short_sequence_packed_documents_fullgraph_compile(self):
    # Confirm the unpatched-SDPA guard traces cleanly under fullgraph=True and
    # takes the masked path (rather than silently falling through to plain SDPA).
    seq_len = self.topk
    half = seq_len // 2
    x = torch.randn(seq_len, self.attention.dim)
    positions = torch.cat(
        [torch.arange(half, dtype=torch.int32), torch.arange(half, dtype=torch.int32)]
    )
    compiled = torch.compile(self.attention, backend="aot_eager", fullgraph=True)
    with torch.no_grad():
      eager_out = self.attention(x, None, positions=positions)
      compiled_out = compiled(x, None, positions=positions)
    torch.testing.assert_close(compiled_out, eager_out)

  def test_short_sequence_annotate_module_fqns_isolates_packed_documents(self):
    # GraphTrainer's annotate_module_fqns wraps submodule.forward with
    # annotate_fn (preserving __wrapped__); unpatched SDPA must still isolate
    # packed documents in both eager and fullgraph=True compile, while a
    # patched kernel wrapped by annotate_module_fqns must still be called.
    seq_len = self.topk
    half = seq_len // 2
    x = torch.randn(seq_len, self.attention.dim)
    x_perturbed = x.clone()
    x_perturbed[:half] += 5.0
    positions = torch.cat(
        [torch.arange(half, dtype=torch.int32), torch.arange(half, dtype=torch.int32)]
    )
    annotate_module_fqns(self.attention)
    compiled = torch.compile(self.attention, backend="aot_eager", fullgraph=True)
    with torch.no_grad():
      out = self.attention(x, None, positions=positions)
      out_perturbed = self.attention(x_perturbed, None, positions=positions)
      compiled_out = compiled(x, None, positions=positions)
    torch.testing.assert_close(out[half:], out_perturbed[half:], rtol=0, atol=0)
    self.assertFalse(torch.allclose(out[:half], out_perturbed[:half]))
    torch.testing.assert_close(compiled_out, out)

    # Instance-patched forward wrapped by annotate_module_fqns is not bypassed.
    patched = _build(self.attention_config)
    called = []
    orig_forward = patched.inner_attention.forward

    def patched_forward(module, q, k, v, **kwargs):
      called.append(kwargs.get("positions"))
      return orig_forward(q, k, v, **kwargs)

    patched.inner_attention.forward = types.MethodType(
        patched_forward, patched.inner_attention
    )
    annotate_module_fqns(patched)
    with torch.no_grad():
      patched(x, None, positions=positions)
    self.assertLen(called, 1)
    self.assertIs(called[0], positions)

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

  def _with_loss(
      self, sparse: bool, log_metric: bool = True
  ) -> DeepSeekV32Attention:
    config = dataclasses.replace(
        self.attention_config,
        indexer_loss=IndexerLoss.Config(
            coeff=1.0, sparse=sparse, log_metric=log_metric
        ),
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

  def test_kl_bf16_with_fp32_topk_lse_computes_fp32_logits(self):
    # The MLA Splash kernel computes topk_lse from FP32-accumulated logits.
    # IndexerLoss._chunk_sum must widen BF16 q/k to FP32 before einsum so
    # (logits - lse).exp() does not drift from the FP32 partition function.
    batch, seq_len, heads, head_dim = 1, 3 * self.topk, 4, 192
    scale = head_dim ** -0.5
    allowed = allowed_keys(seq_len, None, torch.device("cpu"))
    score = torch.randn(batch, seq_len, seq_len)
    topk_mask = self.attention.indexer.topk_mask(score, allowed)
    q = (torch.randn(batch, seq_len, heads, head_dim) * 1.5).bfloat16()
    k = (torch.randn(batch, seq_len, heads, head_dim) * 1.5).bfloat16()
    fp32_logits = (
        torch.einsum("bthd,bshd->bhts", q.float(), k.float()) * scale
    )
    topk_lse = fp32_logits.masked_fill(
        ~topk_mask[:, None], float("-inf")
    ).logsumexp(-1)
    loss = IndexerLoss(IndexerLoss.Config(coeff=1.0, sparse=True))
    got = loss.per_query_sum(
        score, q, k, scale, allowed, topk_mask, topk_lse[:, :, None]
    )
    want = loss.per_query_sum(
        score, q.float(), k.float(), scale, allowed, topk_mask,
        topk_lse[:, :, None],
    )
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)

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

  def test_unlogged_indexer_loss_gives_the_same_gradients(self):
    # log_metric=False keeps no buffer (so scan accepts it) and no metric
    # group, and still trains the indexer exactly as the logged loss does.
    seq_len = 3 * self.topk
    AuxLoss.set_step_denominator(torch.tensor(float(seq_len)))
    self.addCleanup(AuxLoss.set_step_denominator, None)
    x = torch.randn(seq_len, self.attention.dim)
    groups_before = dict(AuxLoss._group_counts)
    unlogged = self._with_loss(sparse=True, log_metric=False)
    self.assertEqual(dict(AuxLoss._group_counts), groups_before)
    self.assertNotIn("instance_acc", unlogged.indexer_loss._buffers)
    logged = self._with_loss(sparse=True)
    for attention in (logged, unlogged):
      attention(x, None).square().mean().backward()
    for name, param in logged.named_parameters():
      torch.testing.assert_close(
          unlogged.get_parameter(name).grad, param.grad, rtol=0, atol=0,
          msg=name,
      )
    # The DeepSeek optimizer pre-hook reads instance_acc on every AuxLoss.
    _zero_aux_losses([unlogged])
    self.assertEqual(unlogged.indexer_loss.instance_acc.item(), 0.0)

  def test_eval_skips_the_indexer_loss(self):
    # Validation and forward-only traces run in eval mode with no step
    # denominator set; the loss must neither raise nor add to the metric.
    self.assertIsNone(AuxLoss._step_denominator)
    attention = self._with_loss(sparse=True).eval()
    attention(torch.randn(3 * self.topk, attention.dim), None)
    self.assertEqual(attention.indexer_loss.instance_acc.item(), 0.0)

  def test_short_sequence_warns_that_the_indexer_loss_is_off(self):
    # Up to topk keys the layer runs as V3, with no indexer and no KL
    # (MaxText attention_mla.py:378-381 also gives the indexer no gradient).
    attention = self._with_loss(sparse=False)
    with self.assertWarnsRegex(UserWarning, "indexer_loss"):
      attention(torch.randn(self.topk, attention.dim), None)

  def test_indexer_loss_refuses_tensor_parallel(self):
    # Under TP each rank holds n_heads / tp MLA heads, so the KL target would
    # sum a different subset of heads on each rank.
    with self.assertRaisesRegex(
        NotImplementedError, "indexer_loss.*tensor_parallel_degree"
    ):
      parallelize_deepseekv3(
          self._with_loss(sparse=True),
          parallelism_context=SimpleNamespace(tp_enabled=True),
          training=None, parallelism=None, compile_config=None,
          ac_config=None, dump_folder="",
      )

  def test_indexer_loss_metric_name_survives_a_renamed_subclass(self):
    loss = IndexerLoss(IndexerLoss.Config(coeff=1.0))
    # What SimpleFSDP does to every wrapped module (simple_fsdp.py:238).
    loss.__class__ = type("SimpleFSDPIndexerLoss_0", (IndexerLoss,), {})
    self.assertEqual(loss.metric_name, "indexer_loss")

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
    from torchtitan.experiments.tpu.deepseek_v32 import model as idx_mod  # pylint: disable=g-import-not-at-top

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
    from torchtitan.experiments.tpu.deepseek_v32.model import _ScaleGradByDenom  # pylint: disable=g-import-not-at-top
    from torchtitan.models.common.aux_loss import AuxLoss, _zero_aux_losses  # pylint: disable=g-import-not-at-top

    before_counts = dict(AuxLoss._group_counts)
    loss = IndexerLoss(IndexerLoss.Config(coeff=1e-4, sparse=True, log_metric=False))
    self.assertNotIn("instance_acc", loss._buffers)
    self.assertEqual(dict(AuxLoss._group_counts), before_counts)
    # Pre-hook must succeed on unlogged IndexerLoss without raising.
    _zero_aux_losses([loss])

    # Verify _ScaleGradByDenom divides backward gradient by denom accurately.
    x = torch.randn(4, 8, requires_grad=True)
    denom = torch.tensor(256.0)
    y = _ScaleGradByDenom.apply(x, denom)
    torch.testing.assert_close(y, x)
    g = torch.randn_like(x)
    (y * g).sum().backward()
    torch.testing.assert_close(x.grad, g / 256.0)

  def test_fp8_output_validation(self):
    with self.assertRaisesRegex(ValueError, "save_output_fp8=True"):
      dataclasses.replace(
          self.attention_config,
          sparse_attention="mla",
          save_output_fp8=False,
          fused_output_quant=True,
      ).build()
    with self.assertRaisesRegex(ValueError, "sparse_attention in"):
      dataclasses.replace(
          self.attention_config,
          sparse_attention="reference",
          save_output_fp8=True,
      ).build()
    with self.assertRaisesRegex(ValueError, "sparse_attention='mla'"):
      dataclasses.replace(
          self._absorbed_attention_config(topk=16),
          save_output_fp8=True,
          fused_output_quant=True,
      ).build()
    abs_fp8 = dataclasses.replace(
        self._absorbed_attention_config(topk=16),
        save_output_fp8=True,
    ).build()
    self.assertTrue(abs_fp8.save_output_fp8)
    self.assertFalse(abs_fp8.fused_output_quant)
    attn = dataclasses.replace(
        self.attention_config,
        sparse_attention="mla",
        save_output_fp8=True,
        fused_output_quant=True,
    ).build()
    self.assertTrue(attn.save_output_fp8)
    self.assertTrue(attn.fused_output_quant)

  def test_v32_ep16_fp8_recipe_invariants(self):
    from torchtitan.experiments.tpu.components.remat_regions import (  # pylint: disable=g-import-not-at-top
        ATTENTION_INDEXER_MASK,
        ATTENTION_INNER_ATTENTION,
    )
    from torchtitan.experiments.tpu.deepseek_v3 import config_registry  # pylint: disable=g-import-not-at-top

    base = config_registry.deepseek_v32_671b_fsdp_scan_4x8x8_mla_kl_pallas()
    base_attn = base.model.layers[0].attention
    self.assertFalse(base_attn.save_output_fp8)
    self.assertEqual(base.compile.save_regions, (ATTENTION_INDEXER_MASK,))
    self.assertEqual(base.compile.scan_moe_pipeline, 0)

    ep16 = config_registry.deepseek_v32_671b_fsdp_scan_ep16_4x8x8_fp8_experts_mla_pallas_kl()
    ep16_attn = ep16.model.layers[0].attention
    self.assertTrue(ep16_attn.save_output_fp8)
    self.assertTrue(ep16_attn.fused_output_quant)
    self.assertEqual(
        ep16.compile.save_regions,
        (ATTENTION_INDEXER_MASK, ATTENTION_INNER_ATTENTION),
    )
    self.assertEqual(
        ep16.compile.scan_offload,
        ("layer_input", ATTENTION_INNER_ATTENTION),
    )
    self.assertEqual(ep16.compile.scan_offload_min_bytes, 2 * 1024**3)
    self.assertTrue(ep16.compile.scan_expert_all_gathers_under_attn)
    self.assertTrue(ep16.compile.scan_expert_all_gathers_under_attn_bwd)
    self.assertEqual(ep16.compile.scan_moe_pipeline, 3)
    self.assertEqual(ep16.compile.scan_moe_pipeline_barriers, 2)
    self.assertTrue(ep16.compile.scan_native_all_gather_dim)
    self.assertEqual(ep16.tpu_config.ep_token_chunks, 1)
    self.assertTrue(ep16.tpu_config.ep_quantize_token_all_gather)
    self.assertTrue(ep16.tpu_config.ep_pack_routing_all_gather)
    self.assertTrue(ep16.tpu_config.ep_scale_before_down_proj)
    self.assertTrue(ep16.tpu_config.ep_roe_sorted_row_scales)
    self.assertTrue(ep16.tpu_config.ep_router_vpu_gather)
    self.assertEqual(ep16.compile.optimizer_compile, "in_graph")
    self.assertEqual(ep16.compile.scan_bucket_reduce_scatter_max_input_bytes, 16 * 1024**2)
    self.assertEqual(ep16.compile.scan_bucket_all_gather_max_output_bytes, 16 * 1024**2)
    self.assertEqual(ep16.compile.dual_sc_collectives.ep_group_size, 16)
    self.assertEqual(ep16.compile.dual_sc_collectives.fsdp_group_sizes, (32, 512))
    self.assertEqual(ep16.compile.dual_sc_collectives.pin_ops, ("ag", "ep_rs"))
    self.assertTrue(ep16.compile.dual_sc_collectives.offload_small_ep_rs)
    self.assertEqual(ep16.libtpu_init_flags["xla_tpu_enable_ici_ag_pipelining"], "true")
    from torchtitan.quantization.float8 import Float8Linear  # pylint: disable=g-import-not-at-top
    self.assertIsInstance(ep16_attn.wq_b, Float8Linear.Config)
    self.assertIsInstance(ep16_attn.wkv_b, Float8Linear.Config)
    self.assertNotIsInstance(ep16_attn.indexer.wq_b, Float8Linear.Config)
    self.assertNotIsInstance(ep16.model.lm_head, Float8Linear.Config)

    ep8 = config_registry.deepseek_v32_671b_fsdp_scan_ep8_4x8x8_fp8_experts_mla_pallas_kl()
    self.assertEqual(ep8.parallelism.expert_parallel_degree, 8)
    self.assertEqual(ep8.parallelism.tpu_topo_mesh_shape, (64, 8))
    self.assertEqual(ep8.compile.dual_sc_collectives.ep_group_size, 8)
    self.assertEqual(ep8.compile.dual_sc_collectives.fsdp_group_sizes, (64, 512))
    self.assertIsInstance(ep8.model.layers[0].attention.wkv_b, Float8Linear.Config)
    self.assertNotIsInstance(ep8.model.lm_head, Float8Linear.Config)

    proxy = config_registry.deepseek_v32_671b_proxy_scan_ep4_fp8_experts_mla_pallas_kl()
    self.assertEqual(proxy.compile.dual_sc_collectives.ep_group_size, 4)
    self.assertEqual(proxy.compile.dual_sc_collectives.fsdp_group_sizes, (2, 8))
    self.assertEqual(proxy.parallelism.expert_parallel_degree, 4)
    self.assertTrue(proxy.model.layers[0].attention.save_output_fp8)
    self.assertTrue(proxy.model.layers[0].attention.fused_output_quant)
    self.assertEqual(
        proxy.compile.scan_offload,
        ("layer_input", ATTENTION_INNER_ATTENTION),
    )
    # Long-context 32K/128K Scan EP FP8 + P4 sys + zero-remat Absorbed SparseMLA recipes.
    for (
        fn,
        exp_ep,
        exp_cp,
        exp_bs,
        exp_fsdp_groups,
        exp_offload,
        exp_ici_ag,
        exp_stripes,
        exp_mao_hostpipe,
    ) in (
        (
            config_registry.deepseek_v32_671b_proxy_scan_ep4_32k_cp4_bshare4_fp8,
            4, 4, 4, (4,), ("layer_input", ATTENTION_INNER_ATTENTION), True, 1, True,
        ),
        (
            config_registry.deepseek_v32_671b_proxy_scan_ep4_32k_cp4_absorbed_fp8,
            4, 4, 1, (4,), ("layer_input", ATTENTION_INNER_ATTENTION, ATTENTION_INDEXER_MASK), True, 4, True,
        ),
        (
            config_registry.deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_bshare4_fp8,
            16, 8, 4, (32,), ("layer_input", ATTENTION_INNER_ATTENTION), True, 1, True,
        ),
        (
            config_registry.deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_absorbed_fp8,
            16, 8, 1, (32,), ("layer_input", ATTENTION_INNER_ATTENTION, ATTENTION_INDEXER_MASK), True, 8, True,
        ),
        (
            config_registry.deepseek_v32_671b_fsdp_scan_ep16_4x8x8_128k_cp8_bshare8_fp8,
            16, 8, 8, (32,), ("layer_input", ATTENTION_INNER_ATTENTION), True, 1, True,
        ),
        (
            config_registry.deepseek_v32_671b_fsdp_scan_ep16_4x8x8_128k_cp8_absorbed_fp8,
            16, 8, 1, (32,), ("layer_input", ATTENTION_INNER_ATTENTION, ATTENTION_INDEXER_MASK), False, 8, False,
        ),
    ):
      with self.subTest(recipe=fn.__name__):
        cfg = fn()
        attn = cfg.model.layers[0].attention
        self.assertEqual(attn.sparse_attention, "absorbed")
        self.assertEqual(attn.index_share_block_size, exp_bs)
        self.assertTrue(attn.save_output_fp8)
        self.assertFalse(attn.save_output_bf16)
        self.assertTrue(attn.bwd_mxu_fp8)
        self.assertEqual(attn.aligned_split_bwd, exp_bs == 1)
        self.assertIsNone(attn.scatter_key_tile)
        self.assertFalse(attn.fused_output_quant)
        self.assertEqual(
            cfg.parallelism.tpu_topo_mesh_shape,
            (32, 16) if (exp_ep == 16 and exp_cp == 8) else None,
        )
        self.assertTrue(cfg.compile.use_scan_layers)
        self.assertEqual(cfg.compile.memory_policy, "tpu_selective_and_offload")
        self.assertEqual(
            cfg.compile.save_regions,
            (ATTENTION_INDEXER_MASK, ATTENTION_INNER_ATTENTION),
        )
        self.assertEqual(cfg.compile.scan_offload, exp_offload)
        self.assertEqual(cfg.compile.scan_offload_min_bytes, 2 * 1024**3)
        self.assertEqual(cfg.parallelism.expert_parallel_degree, exp_ep)
        self.assertEqual(cfg.parallelism.context_parallel_degree, exp_cp)
        self.assertEqual(cfg.compile.scan_moe_pipeline, 3)
        self.assertEqual(cfg.compile.scan_moe_pipeline_barriers, 2)
        self.assertTrue(cfg.compile.scan_native_all_gather_dim)
        self.assertEqual(cfg.tpu_config.ep_token_chunks, 1)
        self.assertTrue(cfg.tpu_config.ep_quantize_token_all_gather)
        self.assertTrue(cfg.tpu_config.ep_pack_routing_all_gather)
        self.assertTrue(cfg.tpu_config.ep_scale_before_down_proj)
        self.assertEqual(cfg.compile.optimizer_compile, "eager")
        self.assertEqual(cfg.compile.scan_bucket_reduce_scatter_max_input_bytes, 16 * 1024**2)
        self.assertEqual(cfg.compile.scan_bucket_all_gather_max_output_bytes, 16 * 1024**2)
        self.assertEqual(cfg.compile.dual_sc_collectives.fsdp_group_sizes, exp_fsdp_groups)
        self.assertEqual(cfg.compile.dual_sc_collectives.pin_ops, ("ag",))
        self.assertFalse(cfg.compile.dual_sc_collectives.offload_small_ep_rs)
        if exp_ici_ag:
          self.assertEqual(cfg.libtpu_init_flags["xla_tpu_enable_ici_ag_pipelining"], "true")
        else:
          self.assertNotIn("xla_tpu_enable_ici_ag_pipelining", cfg.libtpu_init_flags)
        self.assertEqual(cfg.compile.max_async_overlap, exp_mao_hostpipe)
        self.assertEqual(
            cfg.libtpu_init_flags["xla_tpu_pipeline_memory_host_transfers"],
            "true" if exp_mao_hostpipe else "false",
        )
        self.assertEqual(
            cfg.libtpu_init_flags["xla_tpu_enable_latency_hiding_layer_scheduler"],
            "false",
        )
        self.assertEqual(attn.inner_attention.headtail_stripes, exp_stripes)
        self.assertIsInstance(attn.wq_b, Float8Linear.Config)
        self.assertNotIsInstance(attn.wkv_b, Float8Linear.Config)
        self.assertNotIsInstance(attn.indexer.wq_b, Float8Linear.Config)
        self.assertNotIsInstance(cfg.model.lm_head, Float8Linear.Config)
        self.assertEqual(
            cfg.model.max_context_length, cfg.training.max_context_length
        )
        validate_tpu_context_parallel(cfg.model, cfg.parallelism)

    # Non-scan 32K/128K Absorbed CP recipes also sync model.max_context_length.
    for fn, exp_seq in (
        (config_registry.deepseek_v32_671b_proxy_32k_cp8_absorbed, 32768),
        (config_registry.deepseek_v32_671b_proxy_32k_cp8_bshare4, 32768),
        (config_registry.deepseek_v32_671b_fsdp_4x8x8_32k_cp8_absorbed, 32768),
        (config_registry.deepseek_v32_671b_fsdp_4x8x8_32k_cp8_bshare4, 32768),
        (config_registry.deepseek_v32_671b_fsdp_4x8x8_128k_cp8_absorbed, 131072),
        (config_registry.deepseek_v32_671b_fsdp_4x8x8_128k_cp8_bshare8, 131072),
    ):
      with self.subTest(recipe=fn.__name__):
        cfg_long = fn()
        self.assertEqual(cfg_long.training.max_context_length, exp_seq)
        self.assertEqual(cfg_long.model.max_context_length, exp_seq)

    for fn in (
        config_registry.deepseek_v32_671b_fsdp_scan_4x8x8_8k_mla_kl_xla,
        config_registry.deepseek_v32_671b_fsdp_scan_4x8x8_8k_mla_kl_pallas,
        config_registry.deepseek_v32_671b_proxy_8k_mla_kl_pallas,
    ):
      with self.subTest(recipe=fn.__name__):
        cfg8k = fn()
        self.assertEqual(cfg8k.training.max_context_length, 8192)
        self.assertEqual(cfg8k.model.max_context_length, 8192)

  def test_v32_bf16_fp32_short_ctx_recipe_invariants(self):
    from torchtitan.experiments.tpu.components.grouped_experts import (  # pylint: disable=g-import-not-at-top
        TpuGroupedExperts,
    )
    from torchtitan.experiments.tpu.components.remat_regions import (  # pylint: disable=g-import-not-at-top
        ATTENTION_INDEXER_MASK,
        ATTENTION_INNER_ATTENTION,
    )
    from torchtitan.experiments.tpu.deepseek_v3 import config_registry  # pylint: disable=g-import-not-at-top
    from torchtitan.quantization.float8 import Float8Linear  # pylint: disable=g-import-not-at-top

    for fn, exp_ep, exp_seqs, exp_ranks, exp_fsdp_groups in (
        (
            config_registry.deepseek_v32_671b_fsdp_scan_ep16_4x8x8_bf16_gbs1024,
            16, 2, 512, (8, 32, 64, 128, 512),
        ),
        (
            config_registry.deepseek_v32_671b_fsdp_scan_ep16_4x8x8_bf16_gbs2048,
            16, 4, 512, (8, 32, 64, 128, 512),
        ),
        (
            config_registry.deepseek_v32_671b_proxy_scan_ep2_4k_bf16,
            2, 2, 16, (8, 16),
        ),
    ):
      with self.subTest(recipe=fn.__name__):
        cfg = fn()
        attn = cfg.model.layers[0].attention
        self.assertEqual(cfg.training.dtype, "float32")
        self.assertEqual(cfg.training.mixed_precision_param, "bfloat16")
        self.assertEqual(cfg.training.mixed_precision_reduce, "float32")
        self.assertEqual(cfg.optim.optimizer.implementation, "fused")
        self.assertEqual(
            cfg.training.num_tokens_per_microbatch_per_dp_rank,
            exp_seqs * 4096,
        )
        self.assertEqual(
            cfg.training.num_tokens_per_train_step,
            exp_ranks * exp_seqs * 4096,
        )
        self.assertEqual(cfg.parallelism.expert_parallel_degree, exp_ep)
        self.assertEqual(cfg.parallelism.context_parallel_degree, 1)
        self.assertTrue(cfg.parallelism.enable_tpu_ep_topo_mesh)
        self.assertEqual(cfg.dataloader.balance_attention_window, 256)
        self.assertEqual(attn.sparse_attention, "mla")
        self.assertTrue(attn.use_pallas_kl_bwd)
        self.assertTrue(attn.use_pallas_mask_bits_indexer)
        self.assertFalse(attn.save_output_fp8)
        self.assertFalse(attn.fused_output_quant)
        self.assertNotIsInstance(attn.wq_b, Float8Linear.Config)
        self.assertNotIsInstance(attn.wkv_b, Float8Linear.Config)
        for _, experts, _, _ in cfg.model.traverse(TpuGroupedExperts.Config):
          self.assertFalse(experts.use_fp8_grouped_mm)
          self.assertFalse(experts.fp8_gather_quantized_weights)
          self.assertTrue(experts.use_gmm_v2)
          self.assertTrue(experts.use_fused_w13)
          self.assertIsNotNone(experts.gmm_v2_tilings)
        self.assertTrue(cfg.tpu_config.ep_roe_bf16_fused_bwd_gather)
        self.assertEqual(cfg.tpu_config.ep_transport, "ring_of_experts")
        self.assertEqual(cfg.compile.scan_moe_pipeline, 3)
        self.assertEqual(cfg.compile.scan_moe_pipeline_barriers, 2)
        self.assertTrue(cfg.compile.scan_native_all_gather_dim)
        self.assertTrue(cfg.compile.max_async_overlap)
        self.assertTrue(cfg.compile.scan_fuse_fp32_grad_accum)
        self.assertEqual(
            cfg.compile.scan_deferred_grad_reduce,
            (
                "moe.routed_experts.inner_experts.w13_ED2F",
                "moe.routed_experts.inner_experts.w2_EFD",
                "attention.wo.weight",
            ),
        )
        self.assertEqual(
            cfg.compile.save_regions,
            (ATTENTION_INDEXER_MASK, ATTENTION_INNER_ATTENTION),
        )
        self.assertEqual(cfg.compile.dual_sc_collectives.ep_group_size, exp_ep)
        self.assertEqual(
            cfg.compile.dual_sc_collectives.fsdp_group_sizes, exp_fsdp_groups
        )
        self.assertEqual(
            cfg.compile.dual_sc_collectives.pin_ops, ("ag", "efsdp_rs")
        )
        self.assertEqual(cfg.compile.dual_sc_collectives.layout_pin, "outer")

  def test_v32_bf16_fp32_long_ctx_recipe_invariants(self):
    from torchtitan.experiments.tpu.components.grouped_experts import (  # pylint: disable=g-import-not-at-top
        TpuGroupedExperts,
    )
    from torchtitan.experiments.tpu.components.remat_regions import (  # pylint: disable=g-import-not-at-top
        ATTENTION_INDEXER_MASK,
        ATTENTION_INNER_ATTENTION,
    )
    from torchtitan.experiments.tpu.deepseek_v3 import config_registry  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.distributed.cp_attention import (  # pylint: disable=g-import-not-at-top
        validate_tpu_context_parallel,
    )
    from torchtitan.quantization.float8 import Float8Linear  # pylint: disable=g-import-not-at-top

    for (
        fn,
        exp_ep,
        exp_cp,
        exp_seq,
        exp_seqs_dp,
        exp_bs,
        exp_stripes,
        exp_pipe,
        exp_offload,
    ) in (
        (
            config_registry.deepseek_v32_671b_proxy_scan_ep2_32k_cp4_absorbed_bf16,
            2, 4, 32768, 2, 1, 4, 3,
            ("layer_input", ATTENTION_INNER_ATTENTION, ATTENTION_INDEXER_MASK),
        ),
        (
            config_registry.deepseek_v32_671b_proxy_scan_ep2_32k_cp4_bshare4_bf16,
            2, 4, 32768, 2, 4, 1, 3,
            ("layer_input", ATTENTION_INNER_ATTENTION),
        ),
        (
            config_registry.deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_absorbed_bf16_8kt,
            16, 8, 32768, 2, 1, 8, 3,
            ("layer_input", ATTENTION_INNER_ATTENTION, ATTENTION_INDEXER_MASK),
        ),
        (
            config_registry.deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_absorbed_bf16,
            16, 8, 32768, 4, 1, 8, 3,
            ("layer_input", ATTENTION_INNER_ATTENTION, ATTENTION_INDEXER_MASK),
        ),
        (
            config_registry.deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_bshare4_bf16_8kt,
            16, 8, 32768, 2, 4, 1, 3,
            ("layer_input", ATTENTION_INNER_ATTENTION),
        ),
        (
            config_registry.deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_bshare4_bf16,
            16, 8, 32768, 4, 4, 1, 3,
            ("layer_input", ATTENTION_INNER_ATTENTION),
        ),
        (
            config_registry.deepseek_v32_671b_fsdp_scan_ep16_4x8x8_128k_cp8_absorbed_bf16,
            16, 8, 131072, 1, 1, 8, 0,
            ("layer_input", ATTENTION_INNER_ATTENTION, ATTENTION_INDEXER_MASK),
        ),
        (
            config_registry.deepseek_v32_671b_fsdp_scan_ep16_4x8x8_128k_cp8_bshare8_bf16,
            16, 8, 131072, 1, 8, 1, 0,
            ("layer_input", ATTENTION_INNER_ATTENTION),
        ),
    ):
      with self.subTest(recipe=fn.__name__):
        cfg = fn()
        attn = cfg.model.layers[0].attention
        self.assertEqual(cfg.training.dtype, "float32")
        self.assertEqual(cfg.training.mixed_precision_param, "bfloat16")
        self.assertEqual(cfg.training.mixed_precision_reduce, "float32")
        self.assertEqual(cfg.optim.optimizer.implementation, "fused")
        self.assertEqual(cfg.training.max_context_length, exp_seq)
        self.assertEqual(cfg.model.max_context_length, exp_seq)
        self.assertEqual(
            cfg.training.num_tokens_per_microbatch_per_dp_rank,
            exp_seqs_dp * exp_seq,
        )
        self.assertEqual(cfg.parallelism.expert_parallel_degree, exp_ep)
        self.assertEqual(cfg.parallelism.context_parallel_degree, exp_cp)
        self.assertEqual(cfg.dataloader.balance_attention_window, 0)
        self.assertEqual(attn.sparse_attention, "absorbed")
        self.assertEqual(attn.index_share_block_size, exp_bs)
        self.assertFalse(attn.save_output_fp8)
        self.assertTrue(attn.save_output_bf16)
        self.assertEqual(attn.aligned_split_bwd, exp_bs == 1)
        self.assertFalse(attn.fused_output_quant)
        self.assertEqual(attn.inner_attention.headtail_stripes, exp_stripes)
        self.assertNotIsInstance(attn.wq_b, Float8Linear.Config)
        self.assertNotIsInstance(attn.wkv_b, Float8Linear.Config)
        for _, experts, _, _ in cfg.model.traverse(TpuGroupedExperts.Config):
          self.assertFalse(experts.use_fp8_grouped_mm)
          self.assertFalse(experts.fp8_gather_quantized_weights)
          self.assertTrue(experts.use_gmm_v2)
          self.assertTrue(experts.use_fused_w13)
        self.assertEqual(cfg.compile.scan_moe_pipeline, exp_pipe)
        self.assertEqual(cfg.compile.scan_fuse_fp32_grad_accum, exp_pipe > 0)
        self.assertFalse(cfg.compile.scan_forward_weight_prefetch)
        self.assertFalse(cfg.compile.scan_backward_weight_prefetch)
        self.assertFalse(cfg.compile.scan_backward_drop_pipeline_ties)
        self.assertEqual(
            cfg.parallelism.tpu_topo_mesh_shape,
            (32, 16) if exp_ep == 16 and exp_cp == 8 else None,
        )
        if cfg.compile.dual_sc_collectives.enabled:
          self.assertEqual(
              cfg.compile.dual_sc_collectives.pin_ops,
              ("ag", "ep_rs", "efsdp_rs"),
          )
        self.assertEqual(
            cfg.compile.save_regions,
            (ATTENTION_INDEXER_MASK, ATTENTION_INNER_ATTENTION),
        )
        self.assertEqual(cfg.compile.scan_offload, exp_offload)
        self.assertEqual(cfg.compile.scan_offload_min_bytes, 2 * 1024**3)
        self.assertEqual(
            cfg.libtpu_init_flags["xla_tpu_pipeline_memory_host_transfers"],
            "true",
        )
        validate_tpu_context_parallel(cfg.model, cfg.parallelism)


  def test_exact_cossin_rope_gate_under_simple_fsdp_and_compile(self):
    from torchtitan.experiments.tpu.deepseek_v32.model import (  # pylint: disable=g-import-not-at-top
        _is_exact_cossin_rope,
    )
    from torchtitan.experiments.tpu.overrides.bf16_rope import (  # pylint: disable=g-import-not-at-top
        TpuActivationDtypeCosSinRoPE,
    )
    from torchtitan.experiments.tpu.overrides.real_rope import (  # pylint: disable=g-import-not-at-top
        TpuRealArithmeticComplexRoPE,
    )
    from torchtitan.models.common.rope import CosSinRoPE  # pylint: disable=g-import-not-at-top

    def _wrap_simple_fsdp(mod: torch.nn.Module) -> torch.nn.Module:
      mod.__class__ = type(f"SimpleFSDP{mod.__class__.__name__}_0", (mod.__class__,), {})
      return mod

    class _CustomCacheCosSinRoPE(CosSinRoPE):
      @dataclasses.dataclass(kw_only=True, slots=True)
      class Config(CosSinRoPE.Config):
        pass

      def _reshape_cache(self, x, positions=None):
        return super()._reshape_cache(x, positions)

    cossin = CosSinRoPE.Config(dim=64, max_context_length=128).build()
    cossin_fsdp = _wrap_simple_fsdp(CosSinRoPE.Config(dim=64, max_context_length=128).build())
    bf16_cossin = TpuActivationDtypeCosSinRoPE.Config(dim=64, max_context_length=128).build()
    bf16_cossin_fsdp = _wrap_simple_fsdp(
        TpuActivationDtypeCosSinRoPE.Config(dim=64, max_context_length=128).build()
    )
    custom_cache = _CustomCacheCosSinRoPE.Config(dim=64, max_context_length=128).build()
    real_cplx = TpuRealArithmeticComplexRoPE.Config(dim=64, max_context_length=128).build()

    self.assertTrue(_is_exact_cossin_rope(cossin))
    self.assertTrue(_is_exact_cossin_rope(cossin_fsdp))
    self.assertFalse(_is_exact_cossin_rope(bf16_cossin))
    self.assertFalse(_is_exact_cossin_rope(bf16_cossin_fsdp))
    self.assertFalse(_is_exact_cossin_rope(custom_cache))
    self.assertFalse(_is_exact_cossin_rope(real_cplx))

    class _Probe(torch.nn.Module):
      def __init__(self, r_cs, r_bf):
        super().__init__()
        self.r_cs = r_cs
        self.r_bf = r_bf

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        code = (10 if _is_exact_cossin_rope(self.r_cs) else 0) + (
            100 if _is_exact_cossin_rope(self.r_bf) else 0
        )
        return x + code

    probe = _Probe(cossin_fsdp, bf16_cossin_fsdp)
    self.assertEqual(int(torch.compile(probe, backend="eager")(torch.zeros(1)).item()), 10)


  def _absorbed_attention_config(
      self,
      *,
      topk: int = 16,
      indexer_loss: IndexerLoss.Config | None = None,
      index_share_block_size: int = 1,
  ) -> DeepSeekV32Attention.Config:
    """Builds a small valid sparse_attention='absorbed' config (qk_rope_head_dim=64)."""
    import torchtitan.models.common as common_models  # pylint: disable=g-import-not-at-top
    import torchtitan.models.deepseek_v3.flavors as deepseek_v3_flavors  # pylint: disable=g-import-not-at-top

    rope = common_models.ComplexRoPE.Config(
        dim=64, max_context_length=128, theta=10000.0,
        scaling="yarn", rope_factor=40.0, beta_fast=32.0, beta_slow=1.0,
        original_seq_len=128,
    )
    layers = deepseek_v3_flavors._build_dsv3_layers(
        n_layers=1, n_dense_layers=1, dim=128, n_heads=4, q_lora_rank=64,
        kv_lora_rank=256, qk_nope_head_dim=128, qk_rope_head_dim=64,
        v_head_dim=128, mscale=0.70, dense_hidden_dim=256, moe_hidden_dim=128,
        num_experts=4, num_shared_experts=1, router_top_k=2,
        router_score_func=common_models.Softmax.Config(), attn_backend="sdpa",
        rope=rope,
    )
    return deepseek_v32_tpu.indexer_attention(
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
    validate_tpu_context_parallel(cp_cfg.model, cp_cfg.parallelism)
    # Still rejects sparse_attention='mla' with CP > 1.
    mla_cfg = config_registry.deepseek_v32_671b_proxy_scan_mla()
    mla_cfg.parallelism.context_parallel_degree = 2
    with self.assertRaisesRegex(NotImplementedError, "sparse_attention='absorbed'"):
      validate_tpu_context_parallel(mla_cfg.model, mla_cfg.parallelism)

  def test_resolve_cp_group_prefers_saved_mesh_over_spmd_context(self):
    """_resolve_cp_group uses inner_attention._cp_rank_mesh even outside a CP SPMD mesh."""
    from types import SimpleNamespace
    from torchtitan.experiments.tpu.deepseek_v32.model import _resolve_cp_group  # pylint: disable=g-import-not-at-top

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
    from unittest import mock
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

  def test_absorbed_cp_headtail_stripes_validation_and_parity(self):
    """Multi-stripe head-tail CP fails closed on mismatch and matches CP=1 exactly."""
    from types import SimpleNamespace
    from unittest import mock
    from torchtitan.experiments.tpu.components.unflatten_shim import (  # pylint: disable=g-import-not-at-top
        set_unflatten_seq_len,
    )
    from torchtitan.experiments.tpu.deepseek_v32 import model as indexer_mod  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.distributed.cp_attention import (  # pylint: disable=g-import-not-at-top
        KVAllGatherCPScaledDotProductInnerAttention,
        reorder_sequence,
        set_cp_headtail_stripes,
    )

    torch.manual_seed(17)
    full_seq, cp, stripes = 128, 2, 2
    q_seq = full_seq // cp
    mod = _build(self._absorbed_attention_config(topk=16))

    # 1. Fail-closed on active context mismatch & non-divisible seq length.
    cp_inner = KVAllGatherCPScaledDotProductInnerAttention.Config(
        headtail_stripes=stripes
    ).build()
    cp_inner._cp_rank_mesh = SimpleNamespace(
        get_group=lambda: SimpleNamespace(size=lambda: cp)
    )
    mod_cp = _build(self._absorbed_attention_config(topk=16))
    mod_cp.load_state_dict(mod.state_dict())
    mod_cp.inner_attention = cp_inner

    x_full = torch.randn(full_seq, mod.dim, requires_grad=True)
    pos_full = torch.arange(full_seq, dtype=torch.long)

    with set_unflatten_seq_len(full_seq):
      with self.assertRaisesRegex(ValueError, "headtail_stripes mismatch"):
        mod_cp(x_full[:q_seq], None, positions=pos_full[:q_seq])

    with set_unflatten_seq_len(126), set_cp_headtail_stripes(stripes):
      with self.assertRaisesRegex(ValueError, "2 \\* cp \\* stripes"):
        mod_cp(x_full[:63], None, positions=pos_full[:63])

    # 2. Exact forward + backward parity between CP=1 and CP=2 stripes=2.
    g_full = torch.randn(full_seq, mod.dim)
    with set_unflatten_seq_len(full_seq):
      out_ref = mod(x_full, None, positions=pos_full)
    (out_ref * g_full).sum().backward()
    dx_ref = x_full.grad.detach().clone()

    x_reord = reorder_sequence(
        x_full.detach().unsqueeze(0),
        cp_size=cp,
        seq_dim=1,
        to_contiguous=False,
        stripe_factor=stripes,
    ).squeeze(0)
    pos_reord = reorder_sequence(
        pos_full.unsqueeze(0),
        cp_size=cp,
        seq_dim=1,
        to_contiguous=False,
        stripe_factor=stripes,
    ).squeeze(0)
    g_reord = reorder_sequence(
        g_full.unsqueeze(0),
        cp_size=cp,
        seq_dim=1,
        to_contiguous=False,
        stripe_factor=stripes,
    ).squeeze(0)
    full_seg = torch.zeros((1, full_seq), dtype=torch.int32)

    # Emulate all-gather by running both ranks' projection prefix first, then
    # stitching packed_local across ranks for the shared KV gather.
    x_shards = [
        x_reord[r * q_seq : (r + 1) * q_seq].clone().requires_grad_(True)
        for r in range(cp)
    ]
    pos_shards = [pos_reord[r * q_seq : (r + 1) * q_seq].clone() for r in range(cp)]
    for p in pos_shards:
      p._cp_full_segment_ids = full_seg

    # Collect each rank's packed_local via a first pass with identity mock, then
    # run differentiable CP gather across both rank shards.
    captured_packed: list[torch.Tensor] = []

    def _capture_ag(t, group, dim=0, reduce_dtype=None):
      del group, reduce_dtype
      captured_packed.append(t.detach())
      return torch.cat([t] * cp, dim=dim)

    with set_unflatten_seq_len(full_seq), set_cp_headtail_stripes(stripes):
      with mock.patch.object(indexer_mod, "cp_all_gather_with_grad", _capture_ag):
        for r in range(cp):
          with mock.patch.object(
              cp_inner,
              "_get_cp_rank_tensor",
              lambda dev, grp, _r=r: torch.tensor(_r, device=dev, dtype=torch.int32),
          ):
            with torch.no_grad():
              mod_cp(x_shards[r], None, positions=pos_shards[r])

      out_shards = []
      for r in range(cp):
        def _rank_ag(t, group, dim=0, reduce_dtype=None, _r=r):
          del group, reduce_dtype
          parts = [
              t if idx == _r else captured_packed[idx] for idx in range(cp)
          ]
          return torch.cat(parts, dim=dim)

        with mock.patch.object(
            indexer_mod, "cp_all_gather_with_grad", _rank_ag
        ), mock.patch.object(
            cp_inner,
            "_get_cp_rank_tensor",
            lambda dev, grp, _r=r: torch.tensor(_r, device=dev, dtype=torch.int32),
        ):
          out_shards.append(mod_cp(x_shards[r], None, positions=pos_shards[r]))

    out_cp = reorder_sequence(
        torch.cat(out_shards, dim=0).unsqueeze(0),
        cp_size=cp,
        seq_dim=1,
        to_contiguous=True,
        stripe_factor=stripes,
    ).squeeze(0)
    torch.testing.assert_close(out_cp, out_ref.detach(), atol=1e-4, rtol=1e-4)

    # Check query-side dx parity across both ranks (full joint backward across
    # both ranks' outputs differentiates through both query and KV paths).
    mod_cp.zero_grad(set_to_none=True)
    x_joint = [
        x_reord[r * q_seq : (r + 1) * q_seq].clone().requires_grad_(True)
        for r in range(cp)
    ]
    # Use a 2-rank autograd-consistent gather via shared local precomputation.
    local_packed: list[torch.Tensor] = []
    with set_unflatten_seq_len(full_seq), set_cp_headtail_stripes(stripes):
      for r in range(cp):
        q_lat = mod_cp.q_norm(mod_cp.wq_a(x_joint[r]))
        kv_a = mod_cp.wkv_a(x_joint[r])
        c_kv, k_pe = torch.split(
            kv_a, [mod_cp.kv_lora_rank, mod_cp.qk_rope_head_dim], dim=-1
        )
        _, k_pe_rot = mod_cp.rope(
            torch.zeros(q_seq, 1, mod_cp.qk_rope_head_dim),
            k_pe.unsqueeze(1),
            pos_shards[r],
        )
        c_kv_n = mod_cp.kv_norm(c_kv)
        _, k_idx, _ = mod_cp.indexer(x_joint[r], q_lat, pos_shards[r], seq_len=q_seq)
        local_packed.append(
            torch.cat(
                [c_kv_n, k_pe_rot.squeeze(1).type_as(c_kv_n), k_idx.reshape(q_seq, -1).type_as(c_kv_n)],
                dim=-1,
            )
        )
      gathered_all = torch.cat(local_packed, dim=0)
      total_loss = 0.0
      for r in range(cp):
        def _joint_ag(t, group, dim=0, reduce_dtype=None, _r=r):
          del group, reduce_dtype
          parts = [
              t if idx == _r else local_packed[idx] for idx in range(cp)
          ]
          return torch.cat(parts, dim=dim)

        with mock.patch.object(
            indexer_mod, "cp_all_gather_with_grad", _joint_ag
        ), mock.patch.object(
            cp_inner,
            "_get_cp_rank_tensor",
            lambda dev, grp, _r=r: torch.tensor(_r, device=dev, dtype=torch.int32),
        ):
          out_r = mod_cp(x_joint[r], None, positions=pos_shards[r])
          total_loss = total_loss + (out_r * g_reord[r * q_seq : (r + 1) * q_seq]).sum()
      del gathered_all
      total_loss.backward()
    dx_cp = reorder_sequence(
        torch.cat([t.grad for t in x_joint], dim=0).unsqueeze(0),
        cp_size=cp,
        seq_dim=1,
        to_contiguous=True,
        stripe_factor=stripes,
    ).squeeze(0)
    torch.testing.assert_close(dx_cp, dx_ref, atol=1e-4, rtol=1e-4)


  def test_exact_complex_rope_gate_under_simple_fsdp_and_compile(self):
    from torchtitan.experiments.tpu.deepseek_v32.model import (  # pylint: disable=g-import-not-at-top
        _is_exact_complex_rope,
    )
    from torchtitan.experiments.tpu.overrides.real_rope import (  # pylint: disable=g-import-not-at-top
        TpuRealArithmeticComplexRoPE,
    )
    from torchtitan.models.common.rope import ComplexRoPE, CosSinRoPE  # pylint: disable=g-import-not-at-top

    def _wrap_simple_fsdp(mod: torch.nn.Module) -> torch.nn.Module:
      mod.__class__ = type(f"SimpleFSDP{mod.__class__.__name__}_0", (mod.__class__,), {})
      return mod

    class _CustomComplexRoPE(ComplexRoPE):
      @dataclasses.dataclass(kw_only=True, slots=True)
      class Config(ComplexRoPE.Config):
        pass

      @staticmethod
      def apply_rotary_emb(query, key, rope_cache, *, inverse=False):
        return ComplexRoPE.apply_rotary_emb(query, key, rope_cache, inverse=inverse)

    cplx = ComplexRoPE.Config(dim=64, max_context_length=128).build()
    real_cplx = TpuRealArithmeticComplexRoPE.Config(dim=64, max_context_length=128).build()
    real_cplx_fsdp = _wrap_simple_fsdp(
        TpuRealArithmeticComplexRoPE.Config(dim=64, max_context_length=128).build()
    )
    custom_cplx = _CustomComplexRoPE.Config(dim=64, max_context_length=128).build()
    cossin = CosSinRoPE.Config(dim=64, max_context_length=128).build()

    self.assertTrue(_is_exact_complex_rope(cplx))
    self.assertTrue(_is_exact_complex_rope(real_cplx))
    self.assertTrue(_is_exact_complex_rope(real_cplx_fsdp))
    self.assertFalse(_is_exact_complex_rope(custom_cplx))
    self.assertFalse(_is_exact_complex_rope(cossin))

  def test_absorbed_bf16_wraps_indexer_topk_in_indexer_mask_region(self):
    """Pure-BF16 (save_output_fp8=False) Absorbed paths must tag top-k ops with ATTENTION_INDEXER_MASK."""
    from contextlib import contextmanager  # pylint: disable=g-import-not-at-top
    from unittest import mock  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.components.remat_regions import (  # pylint: disable=g-import-not-at-top
        ATTENTION_INDEXER_MASK,
        ATTENTION_INNER_ATTENTION,
    )
    from torchtitan.experiments.tpu.deepseek_v32 import model as v32_model  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels import indexer_pallas  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels import sparse_mla_pallas  # pylint: disable=g-import-not-at-top

    for block_size in (1, 4):
      with self.subTest(block_size=block_size):
        mod = _build(
            self._absorbed_attention_config(
                topk=16,
                index_share_block_size=block_size,
            )
        )
        self.assertFalse(mod.save_output_fp8)
        seq_len = 32
        x = torch.randn(seq_len, mod.dim)
        positions = torch.arange(seq_len)

        active_regions: list[str] = []
        observed_topk_regions: list[tuple[str, ...]] = []
        observed_mla_regions: list[tuple[str, ...]] = []

        @contextmanager
        def _fake_annotate_region(region: str):
          active_regions.append(region)
          try:
            yield
          finally:
            active_regions.pop()

        def _fake_exact_topk(qi, ki, wi, q_seg, topk, *_args):
          observed_topk_regions.append(tuple(active_regions))
          bsz, q_len = qi.shape[0], qi.shape[1]
          return (
              torch.zeros((bsz, q_len, topk), dtype=torch.int32),
              torch.zeros((bsz, q_len), dtype=torch.float32),
          )

        def _fake_bshare_topk(
            qi, ki, wi, q_seg, k_seg, q_pos, k_pos, topk, bsz_blk, *_args
        ):
          observed_topk_regions.append(tuple(active_regions))
          bsz, q_len = qi.shape[0], qi.shape[1]
          return torch.zeros(
              (bsz, q_len // bsz_blk, topk), dtype=torch.int32
          )

        def _fake_mla(q_abs, *_args, **_kwargs):
          observed_mla_regions.append(tuple(active_regions))
          return torch.zeros_like(q_abs)

        with (
            mock.patch.object(v32_model, "_use_tpu_pallas_ops", return_value=True),
            mock.patch.object(v32_model, "annotate_region", _fake_annotate_region),
            mock.patch.object(
                indexer_pallas, "indexer_topk_detached_op", _fake_exact_topk
            ),
            mock.patch.object(
                indexer_pallas,
                "indexer_topk_cp_detached_op",
                lambda qi, ki, wi, q_seg, k_seg, q_pos, k_pos, topk, *a: _fake_exact_topk(
                    qi, ki, wi, q_seg, topk, *a
                ),
            ),
            mock.patch.object(
                indexer_pallas,
                "indexer_block_shared_topk_op",
                _fake_bshare_topk,
            ),
            mock.patch.object(
                sparse_mla_pallas, "sparse_mla_absorbed_joint", _fake_mla
            ),
            mock.patch.object(
                sparse_mla_pallas, "sparse_mla_block_shared_joint", _fake_mla
            ),
        ):
          out = mod(x, None, positions=positions)

        self.assertEqual(out.shape, (seq_len, mod.dim))
        self.assertEqual(
            observed_topk_regions,
            [(ATTENTION_INDEXER_MASK,)],
            f"block_size={block_size}: top-k must run inside ATTENTION_INDEXER_MASK",
        )
        self.assertEqual(
            observed_mla_regions,
            [()],
            f"block_size={block_size}: SparseMLA must run outside ATTENTION_INDEXER_MASK",
        )

  def test_topk_mask_handles_seq_len_le_topk(self):
    """Indexer.topk_mask returns broadcasted allowed mask without error when S <= topk."""
    for threshold_search in ("sort", "bits"):
      indexer = dataclasses.replace(
          self.attention_config.indexer,
          topk=64,
          threshold_search=threshold_search,
      ).build()
      for seq_len in (32, 64):
        with self.subTest(threshold_search=threshold_search, seq_len=seq_len):
          score = torch.randn(2, seq_len, seq_len)
          allowed = allowed_keys(seq_len, None, score.device)  # (1, S, S)
          mask = indexer.topk_mask(score, allowed)
          self.assertEqual(mask.shape, (2, seq_len, seq_len))
          self.assertEqual(mask.dtype, torch.bool)
          torch.testing.assert_close(mask, allowed.expand_as(score))

  def test_absorbed_short_sequence_runs_as_dense_v3_without_indexer(self):
    """Absorbed SparseMLA skips indexer and matches dense V3 when full_seq <= topk."""
    import warnings  # pylint: disable=g-import-not-at-top
    from unittest import mock  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.deepseek_v32 import model as v32_model  # pylint: disable=g-import-not-at-top
    from torchtitan.models.common.attention import (  # pylint: disable=g-import-not-at-top
        segment_ids_from_positions,
    )

    torch.manual_seed(23)
    loss_cfg = IndexerLoss.Config(coeff=1e-2, sparse=True, log_metric=False)
    for block_size in (1, 4):
      for seq_len, topk in ((32, 64), (32, 32)):
        for packed in (False, True):
          with self.subTest(
              block_size=block_size, seq_len=seq_len, topk=topk, packed=packed
          ):
            abs_cfg = self._absorbed_attention_config(
                topk=topk,
                indexer_loss=loss_cfg,
                index_share_block_size=block_size,
            )
            ref_cfg = dataclasses.replace(
                abs_cfg, sparse_attention="reference", index_share_block_size=1
            )
            abs_mod = _build(abs_cfg)
            ref_mod = _build(ref_cfg)
            ref_mod.load_state_dict(abs_mod.state_dict())

            x = torch.randn(seq_len, abs_mod.dim)
            positions = (
                torch.cat([torch.arange(16), torch.arange(16)])
                if packed
                else torch.arange(seq_len)
            )
            grad_out = torch.randn(seq_len, abs_mod.dim)
            AuxLoss.set_step_denominator(torch.tensor(float(seq_len)))
            self.addCleanup(AuxLoss.set_step_denominator, None)

            x_ref = x.clone().requires_grad_(True)
            if packed:
              # Reference dense V3 MLA with exact packed-document masking
              # (plain CPU SDPA ignores positions when attention_masks=None).
              q_lat_ref = ref_mod.q_norm(ref_mod.wq_a(x_ref))
              q_ref, k_ref, v_ref = ref_mod._project_qkv(
                  x_ref, q_lat_ref, positions
              )
              seg_ref = segment_ids_from_positions(positions).reshape(1, seq_len)
              mask_ref = allowed_keys(seq_len, seg_ref, x_ref.device)
              out_ref = masked_attention(
                  q_ref.unsqueeze(0),
                  k_ref.unsqueeze(0),
                  v_ref.unsqueeze(0),
                  mask_ref,
                  ref_mod.softmax_scale,
              )
              y_ref = ref_mod.wo(out_ref.contiguous().view(seq_len, -1))
            else:
              with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                y_ref = ref_mod(x_ref, None, positions=positions)
            y_ref.backward(grad_out)

            x_abs = x.clone().requires_grad_(True)
            with (
                warnings.catch_warnings(record=True) as caught,
                mock.patch.object(
                    abs_mod.indexer,
                    "forward",
                    side_effect=AssertionError(
                        "indexer must not run when seq_len <= topk"
                    ),
                ),
            ):
              warnings.simplefilter("always")
              y_abs = abs_mod(x_abs, None, positions=positions)
            self.assertTrue(
                any("no indexer" in str(w.message) for w in caught),
                f"expected dense-V3 warning, got {[str(w.message) for w in caught]}",
            )
            y_abs.backward(grad_out)

            torch.testing.assert_close(y_abs, y_ref, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(
                x_abs.grad, x_ref.grad, atol=1e-4, rtol=1e-4
            )
            for name, p in abs_mod.indexer.named_parameters():
              self.assertIsNotNone(p.grad, f"missing zero grad for indexer.{name}")
              self.assertEqual(p.grad.abs().max().item(), 0.0, name)

            # Simulated TPU path with save_output_fp8=True also falls back to
            # dense absorbed MLA without invoking Pallas or skipping RoPE/w_uv.
            fp8_cfg = dataclasses.replace(abs_cfg, save_output_fp8=True)
            fp8_mod = _build(fp8_cfg)
            fp8_mod.load_state_dict(abs_mod.state_dict())
            with (
                warnings.catch_warnings(record=True),
                mock.patch.object(
                    v32_model, "_use_tpu_pallas_ops", return_value=True
                ),
                mock.patch.object(
                    fp8_mod.indexer,
                    "forward",
                    side_effect=AssertionError(
                        "indexer must not run when seq_len <= topk"
                    ),
                ),
            ):
              warnings.simplefilter("always")
              y_tpu_sim = fp8_mod(x.clone(), None, positions=positions)
            torch.testing.assert_close(
                y_tpu_sim, y_ref.detach(), atol=1e-4, rtol=1e-4
            )

  def test_save_output_bf16_and_aligned_split_bwd_validation_and_recipes(self):
    """Validates save_output_bf16 & aligned_split_bwd checks, forwarding, and BF16 recipes."""
    from unittest import mock  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.deepseek_v32 import model as v32_model  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels import indexer_pallas  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.kernels import sparse_mla_pallas  # pylint: disable=g-import-not-at-top

    # 1. FP8 recipes enable bwd_mxu_fp8 (and aligned_split_bwd on Exact) while keeping save_output_bf16 off.
    for fn_name, expect_aligned in (
        ("deepseek_v32_671b_proxy_scan_ep4_32k_cp4_bshare4_fp8", False),
        ("deepseek_v32_671b_proxy_scan_ep4_32k_cp4_absorbed_fp8", True),
    ):
      attn_cfg = getattr(config_registry, fn_name)().model.layers[0].attention
      self.assertFalse(attn_cfg.save_output_bf16, fn_name)
      self.assertTrue(attn_cfg.bwd_mxu_fp8, fn_name)
      self.assertEqual(attn_cfg.aligned_split_bwd, expect_aligned, fn_name)
      self.assertIsNone(attn_cfg.scatter_key_tile, fn_name)

    # 2. Upgraded Pure-BF16 32K/128K recipes wire save_output_bf16=True,
    #    aligned_split_bwd=(index_share_block_size==1), (32,16) mesh on 512 ranks,
    #    ep_rs Dual-SC pinning, hostpipe, SC AR, and zero FSDP RS bucketing.
    bf16_recipes = (
        ("deepseek_v32_671b_proxy_scan_ep2_32k_cp4_absorbed_bf16", True, False),
        ("deepseek_v32_671b_proxy_scan_ep2_32k_cp4_bshare4_bf16", False, False),
        ("deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_absorbed_bf16_8kt", True, True),
        ("deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_absorbed_bf16", True, True),
        ("deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_bshare4_bf16_8kt", False, True),
        ("deepseek_v32_671b_fsdp_scan_ep16_4x8x8_32k_cp8_bshare4_bf16", False, True),
        ("deepseek_v32_671b_fsdp_scan_ep16_4x8x8_128k_cp8_absorbed_bf16", True, True),
        ("deepseek_v32_671b_fsdp_scan_ep16_4x8x8_128k_cp8_bshare8_bf16", False, True),
    )
    for fn_name, expect_aligned, is_4x8x8 in bf16_recipes:
      with self.subTest(recipe=fn_name):
        r_cfg = getattr(config_registry, fn_name)()
        attn_cfg = r_cfg.model.layers[0].attention
        self.assertTrue(attn_cfg.save_output_bf16)
        self.assertFalse(attn_cfg.save_output_fp8)
        self.assertFalse(attn_cfg.bwd_mxu_fp8)
        self.assertIsNone(attn_cfg.scatter_key_tile)
        self.assertEqual(attn_cfg.aligned_split_bwd, expect_aligned)
        self.assertEqual(
            r_cfg.compile.dual_sc_collectives.pin_ops,
            ("ag", "ep_rs", "efsdp_rs"),
        )
        self.assertEqual(
            r_cfg.libtpu_init_flags["xla_tpu_pipeline_memory_host_transfers"],
            "true",
        )
        self.assertEqual(
            r_cfg.libtpu_init_flags[
                "xla_tpu_enable_sparse_core_collective_offload_all_reduce"
            ],
            "true",
        )
        if is_4x8x8:
          self.assertEqual(r_cfg.parallelism.tpu_topo_mesh_shape, (32, 16))
        else:
          self.assertIsNone(r_cfg.parallelism.tpu_topo_mesh_shape)

    # 3. Validation errors.
    abs_cfg = self._absorbed_attention_config(topk=16)
    with self.assertRaisesRegex(ValueError, "save_output_bf16=True requires"):
      dataclasses.replace(
          self.attention_config, sparse_attention="mla", save_output_bf16=True
      ).build()
    with self.assertRaisesRegex(ValueError, "mutually exclusive"):
      dataclasses.replace(
          abs_cfg, save_output_fp8=True, save_output_bf16=True
      ).build()
    with self.assertRaisesRegex(
        ValueError, "aligned_split_bwd=True requires sparse_attention"
    ):
      dataclasses.replace(
          self.attention_config, sparse_attention="mla", aligned_split_bwd=True
      ).build()
    with self.assertRaisesRegex(ValueError, "index_share_block_size == 1"):
      dataclasses.replace(
          abs_cfg, index_share_block_size=4, aligned_split_bwd=True
      ).build()
    with self.assertRaisesRegex(ValueError, "scatter_key_tile requires"):
      dataclasses.replace(
          self.attention_config, sparse_attention="reference", scatter_key_tile=1024
      ).build()
    for bad_tile in (0, -128, 100):
      with self.assertRaisesRegex(ValueError, "positive multiple of 128"):
        dataclasses.replace(abs_cfg, scatter_key_tile=bad_tile).build()
    with self.assertRaisesRegex(ValueError, "bwd_mxu_fp8=True requires"):
      dataclasses.replace(
          self.attention_config, sparse_attention="mla", bwd_mxu_fp8=True
      ).build()

    # 4. Forwarding through remat and zero-remat Pallas entry points.
    seq_len = 32
    positions = torch.arange(seq_len)

    def _fake_exact_topk(qi, ki, wi, q_seg, topk, *_args):
      return (
          torch.zeros((qi.shape[0], qi.shape[1], topk), dtype=torch.int32),
          torch.zeros((qi.shape[0], qi.shape[1]), dtype=torch.float32),
      )

    def _fake_bshare_topk(
        qi, ki, wi, q_seg, k_seg, q_pos, k_pos, topk, bsz_blk, *_args
    ):
      return torch.zeros(
          (qi.shape[0], qi.shape[1] // bsz_blk, topk), dtype=torch.int32
      )

    cases = [
        (1, False, False, "sparse_mla_absorbed_joint", True),
        (1, True, False, "sparse_mla_absorbed_wuv_fp8", True),
        (1, False, True, "sparse_mla_absorbed_wuv_fp8", True),
        (4, False, True, "sparse_mla_block_shared_wuv_fp8", False),
    ]
    for block_size, save_fp8, save_bf16, fn_name, has_aligned in cases:
      with self.subTest(
          block_size=block_size, save_fp8=save_fp8, save_bf16=save_bf16
      ):
        cfg = dataclasses.replace(
            self._absorbed_attention_config(
                topk=16, index_share_block_size=block_size
            ),
            save_output_fp8=save_fp8,
            save_output_bf16=save_bf16,
            scatter_key_tile=1024,
            bwd_mxu_fp8=True,
            aligned_split_bwd=has_aligned,
        )
        mod = _build(cfg)
        x = torch.randn(seq_len, mod.dim)
        captured: dict[str, object] = {}

        def _fake_call(q_abs, *_args, **kwargs):
          captured.update(kwargs)
          if save_fp8 or save_bf16:
            return torch.zeros(
                q_abs.shape[0], q_abs.shape[1], mod.n_heads, mod.v_head_dim
            )
          return torch.zeros_like(q_abs)

        with (
            mock.patch.object(
                v32_model, "_use_tpu_pallas_ops", return_value=True
            ),
            mock.patch.object(
                indexer_pallas, "indexer_topk_detached_op", _fake_exact_topk
            ),
            mock.patch.object(
                indexer_pallas,
                "indexer_block_shared_topk_op",
                _fake_bshare_topk,
            ),
            mock.patch.object(sparse_mla_pallas, fn_name, _fake_call),
        ):
          mod(x, None, positions=positions)

        if save_fp8 or save_bf16:
          self.assertIs(captured.get("save_bf16"), save_bf16)
        self.assertEqual(captured.get("scatter_key_tile"), 1024)
        self.assertIs(captured.get("bwd_mxu_fp8"), True)
        if has_aligned:
          self.assertIs(captured.get("aligned_split_bwd"), True)
        else:
          self.assertNotIn("aligned_split_bwd", captured)


if __name__ == "__main__":
  absltest.main()
