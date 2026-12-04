"""CPU tests for Gemma 4 image fusion and the image-block attention mask."""

from absl.testing import absltest
import torch
import torch.nn.functional as F
import transformers

from torchtitan.components.loss import cross_entropy_loss
from torchtitan.experiments.tpu.components.unflatten_shim import (
    set_unflatten_seq_len,
)
from torchtitan.experiments.tpu.examples.gemma4 import _build_flavor_config
from torchtitan.experiments.tpu.examples.gemma4.model import (
    SlidingWindowScaledDotProductAttention,
)
from torchtitan.experiments.tpu.examples.gemma4.state_dict_adapter import (
    Gemma4StateDictAdapter,
)
from torchtitan.experiments.tpu.examples.gemma4.vision import (
    fuse_image_tokens,
    image_block_ids_from_mask,
)

_PATCH_DIM = 3 * 4 * 4
_POOL = 3
_VOCAB = 2048
_IMAGE_TOKEN = _VOCAB - 1
_WINDOW = 8
_SEQ_LEN = 32
_BUDGET = 81  # patches per image; 9 soft tokens


def _make_images(grids: list[tuple[int, int]], budget: int, seed: int = 0):
  """Random padded patches; ``(0, 0)`` is an all-padding image."""
  generator = torch.Generator().manual_seed(seed)
  pixel_values = torch.zeros(len(grids), budget, _PATCH_DIM)
  position_ids = torch.full((len(grids), budget, 2), -1, dtype=torch.long)
  for i, (width, height) in enumerate(grids):
    num_patches = width * height
    pixel_values[i, :num_patches] = torch.rand(
        num_patches, _PATCH_DIM, generator=generator
    )
    ys, xs = torch.meshgrid(
        torch.arange(height), torch.arange(width), indexing="ij"
    )
    position_ids[i, :num_patches, 0] = xs.reshape(-1)
    position_ids[i, :num_patches, 1] = ys.reshape(-1)
  return pixel_values, position_ids


def _reference_masks(block_ids_BL: torch.Tensor, window: int):
  """The mask rule, written out per (query, key) pair.

  Global layers: causal. Sliding layers: the key is inside the window
  (``kv > q - window``) AND (causal OR query and key are in the same image).
  Returns bool ``(B, L, L)`` masks, True = attend.
  """
  batch, seq_len = block_ids_BL.shape
  full = torch.zeros(batch, seq_len, seq_len, dtype=torch.bool)
  sliding = torch.zeros_like(full)
  for b in range(batch):
    for q in range(seq_len):
      for kv in range(seq_len):
        causal = kv <= q
        same_image = bool(
            block_ids_BL[b, q] >= 0 and block_ids_BL[b, q] == block_ids_BL[b, kv]
        )
        full[b, q, kv] = causal
        sliding[b, q, kv] = (kv > q - window) and (causal or same_image)
  return full, sliding


def _mm_batch():
  """Two sequences with four images; one image is longer than the window.

  Returns tokens ``(2, L)``, the images (in token order) and the per-token
  image ids.
  """
  generator = torch.Generator().manual_seed(1)
  tokens = torch.randint(0, _VOCAB - 1, (2, _SEQ_LEN), generator=generator)
  # (sequence, start, (width, height)): soft tokens = (w // 3) * (h // 3).
  placements = [
      (0, 2, (9, 9)),  # 9 tokens > window
      (0, 20, (6, 3)),  # 2 tokens
      (1, 0, (6, 6)),  # 4 tokens, at the start of a sequence
      (1, 28, (3, 6)),  # 2 tokens
  ]
  block_ids = torch.full((2, _SEQ_LEN), -1, dtype=torch.long)
  per_sequence_count = [0, 0]
  for seq, start, (width, height) in placements:
    count = (width // _POOL) * (height // _POOL)
    tokens[seq, start : start + count] = _IMAGE_TOKEN
    block_ids[seq, start : start + count] = per_sequence_count[seq]
    per_sequence_count[seq] += 1
  pixel_values, position_ids = _make_images(
      [grid for _, _, grid in placements], _BUDGET
  )
  return tokens, pixel_values, position_ids, block_ids


def _build_tt_model():
  config = _build_flavor_config("testmodel_mm")
  config.sliding_window_size = _WINDOW
  for layer_cfg in config.layers:
    if layer_cfg.attention.is_sliding:
      layer_cfg.attention.sliding_window_size = _WINDOW
  model = config.build()
  model.init_states()
  return config, model


def _tt_forward(model, tokens, pixel_values, position_ids):
  batch, seq_len = tokens.shape
  positions = torch.arange(seq_len).repeat(batch)
  with set_unflatten_seq_len(seq_len):
    logits = model(
        tokens.reshape(-1),
        positions=positions,
        pixel_values=pixel_values,
        pixel_position_ids=position_ids,
    )
  return logits.view(batch, seq_len, -1)


class TestImageBlockIds(absltest.TestCase):

  def test_runs_are_numbered_and_text_is_minus_one(self):
    is_image = torch.tensor(
        [
            [0, 1, 1, 0, 1, 0, 0, 1],
            [1, 1, 0, 0, 0, 0, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.bool,
    )
    expected = torch.tensor(
        [
            [-1, 0, 0, -1, 1, -1, -1, 2],
            [0, 0, -1, -1, -1, -1, 1, 1],
            [-1, -1, -1, -1, -1, -1, -1, -1],
        ]
    )
    self.assertEqual(image_block_ids_from_mask(is_image).tolist(), expected.tolist())

  def test_batch_matches_reference_block_ids(self):
    tokens, _, _, block_ids = _mm_batch()
    self.assertEqual(
        image_block_ids_from_mask(tokens == _IMAGE_TOKEN).tolist(),
        block_ids.tolist(),
    )


class TestFuseImageTokens(absltest.TestCase):

  def test_valid_soft_tokens_fill_image_tokens_in_order(self):
    dim = 4
    h = torch.zeros(2, 6, dim)
    is_image = torch.tensor(
        [[0, 1, 1, 0, 0, 1], [1, 0, 0, 1, 1, 0]], dtype=torch.bool
    )
    # Three images with 3 slots each; valid tokens are numbered 1..6 and the
    # padding slots hold -1.
    valid = torch.tensor(
        [[1, 1, 0], [1, 0, 0], [1, 1, 1]], dtype=torch.bool
    )
    soft_tokens = torch.full((3, 3, dim), -1.0)
    soft_tokens[valid] = torch.arange(1.0, 7.0).unsqueeze(-1).expand(-1, dim)

    fused = fuse_image_tokens(h, is_image, soft_tokens, valid)
    self.assertEqual(
        fused[..., 0].tolist(),
        [[0.0, 1.0, 2.0, 0.0, 0.0, 3.0], [4.0, 0.0, 0.0, 5.0, 6.0, 0.0]],
    )
    # Same result on the flattened [T] layout the TPU lane uses.
    flat = fuse_image_tokens(
        h.reshape(-1, dim), is_image.reshape(-1), soft_tokens, valid
    )
    torch.testing.assert_close(flat.reshape(2, 6, dim), fused)

  def test_text_embeddings_are_kept_and_gradients_flow(self):
    h = torch.randn(1, 5, 3, requires_grad=True)
    soft_tokens = torch.randn(1, 2, 3, requires_grad=True)
    is_image = torch.tensor([[0, 1, 1, 0, 0]], dtype=torch.bool)
    valid = torch.ones(1, 2, dtype=torch.bool)
    fused = fuse_image_tokens(h, is_image, soft_tokens, valid)
    torch.testing.assert_close(fused[~is_image], h[~is_image])
    torch.testing.assert_close(fused[is_image], soft_tokens[0])
    fused.sum().backward()
    self.assertEqual(h.grad[..., 0].tolist(), [[1.0, 0.0, 0.0, 1.0, 1.0]])
    self.assertEqual(soft_tokens.grad[..., 0].tolist(), [[1.0, 1.0]])


class TestImageBlockMask(absltest.TestCase):
  """The SDPA inner attention against the mask rule written out per pair."""

  def _run(self, block_ids, segment_ids=None):
    batch, seq_len = block_ids.shape
    torch.manual_seed(0)
    q = torch.randn(batch, seq_len, 2, 8)
    k = torch.randn(batch, seq_len, 2, 8)
    v = torch.randn(batch, seq_len, 2, 8)
    attention = SlidingWindowScaledDotProductAttention.Config().build()
    # Gemma4Attention stores window - 1, the largest allowed q - kv distance.
    attention.sliding_window_size = _WINDOW - 1
    out = attention(
        q, k, v, scale=1.0, segment_ids=segment_ids, image_block_ids=block_ids
    )
    return q, k, v, out

  def test_matches_per_pair_rule(self):
    _, _, _, block_ids = _mm_batch()
    q, k, v, out = self._run(block_ids)
    _, sliding = _reference_masks(block_ids, _WINDOW)
    expected = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=sliding.unsqueeze(1),
        scale=1.0,
    ).transpose(1, 2)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)

    # The 9-token image is longer than the window: its first token sees the
    # whole image, its last token does not see the first.
    self.assertTrue(sliding[0, 2, 10])
    self.assertFalse(sliding[0, 10, 2])
    # Text never looks ahead, and an image does not see a later image.
    self.assertFalse(sliding[0, 12, 13])
    self.assertFalse(sliding[0, 10, 20])

  def test_no_blocks_is_the_plain_sliding_window(self):
    block_ids = torch.full((2, _SEQ_LEN), -1, dtype=torch.long)
    _, _, _, with_ids = self._run(block_ids)
    torch.manual_seed(0)
    q = torch.randn(2, _SEQ_LEN, 2, 8)
    k = torch.randn(2, _SEQ_LEN, 2, 8)
    v = torch.randn(2, _SEQ_LEN, 2, 8)
    attention = SlidingWindowScaledDotProductAttention.Config().build()
    attention.sliding_window_size = _WINDOW - 1
    torch.testing.assert_close(with_ids, attention(q, k, v, scale=1.0))

  def test_documents_still_separate_tokens(self):
    # One image run that straddles a packed-document boundary.
    block_ids = torch.full((1, 12), -1, dtype=torch.long)
    block_ids[0, 4:8] = 0
    segment_ids = torch.tensor([[0] * 6 + [1] * 6])
    q, k, v, out = self._run(block_ids, segment_ids=segment_ids)
    _, sliding = _reference_masks(block_ids, _WINDOW)
    same_doc = segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)
    expected = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=(sliding & same_doc).unsqueeze(1),
        scale=1.0,
    ).transpose(1, 2)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)


class TestGemma4MultimodalForward(absltest.TestCase):

  def test_without_images_is_the_text_forward(self):
    _, model = _build_tt_model()
    tokens = torch.randint(0, _VOCAB - 1, (2, _SEQ_LEN))
    positions = torch.arange(_SEQ_LEN).repeat(2)
    with set_unflatten_seq_len(_SEQ_LEN), torch.no_grad():
      text = model(tokens.reshape(-1), positions=positions)
      # No image tokens: the filler image must not change anything.
      pixel_values, position_ids = _make_images([(0, 0)], _BUDGET)
      with_filler = model(
          tokens.reshape(-1),
          positions=positions,
          pixel_values=pixel_values,
          pixel_position_ids=position_ids,
      )
    torch.testing.assert_close(with_filler, text, atol=1e-6, rtol=1e-6)

  def test_filler_image_does_not_change_logits(self):
    _, model = _build_tt_model()
    tokens, pixel_values, position_ids, _ = _mm_batch()
    filler_values, filler_ids = _make_images([(0, 0)], _BUDGET)
    with torch.no_grad():
      logits = _tt_forward(model, tokens, pixel_values, position_ids)
      padded = _tt_forward(
          model,
          tokens,
          torch.cat([pixel_values, filler_values]),
          torch.cat([position_ids, filler_ids]),
      )
    torch.testing.assert_close(padded, logits, atol=1e-6, rtol=1e-6)

  def test_non_sdpa_backend_is_rejected(self):
    _, model = _build_tt_model()
    tokens, pixel_values, position_ids, _ = _mm_batch()

    class _OtherBackend(torch.nn.Module):

      def forward(self, q, k, v, **kwargs):
        return v

    sliding_layers = [
        layer for layer in model.layers.values() if layer.attention.is_sliding
    ]
    self.assertNotEmpty(sliding_layers)
    sliding_layers[0].attention.inner_attention = _OtherBackend()
    with self.assertRaisesRegex(NotImplementedError, "SDPA backend only"):
      _tt_forward(model, tokens, pixel_values, position_ids)


class TestGemma4MultimodalHFParity(absltest.TestCase):
  """Logits and gradients against HuggingFace Gemma4ForConditionalGeneration.

  The attention masks are passed to HuggingFace explicitly (it accepts a
  per-layer-type dict). transformers 5.10.1 would otherwise also apply the
  image-block overlay on global layers; later releases and the gemma reference
  library apply it on sliding layers only, which is what TorchTitan implements.
  """

  def setUp(self):
    super().setUp()
    if not hasattr(transformers, "Gemma4ForConditionalGeneration"):
      self.skipTest("transformers has no Gemma4ForConditionalGeneration")

  @staticmethod
  def _build_hf_reference():
    text_config = transformers.Gemma4TextConfig(
        vocab_size=_VOCAB,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        num_global_key_value_heads=8,
        head_dim=16,
        global_head_dim=32,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        sliding_window=_WINDOW,
        layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=30.0,
        hidden_size_per_layer_input=0,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        tie_word_embeddings=True,
        pad_token_id=0,
        attn_implementation="sdpa",
    )
    vision_config = transformers.Gemma4VisionConfig(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        patch_size=4,
        pooling_kernel_size=_POOL,
        position_embedding_size=64,
        rms_norm_eps=1e-6,
        standardize=True,
        use_clipped_linears=False,
    )
    hf_config = transformers.Gemma4Config(
        text_config=text_config,
        vision_config=vision_config,
        audio_config=None,
        image_token_id=_IMAGE_TOKEN,
    )
    hf_model = transformers.Gemma4ForConditionalGeneration(hf_config)
    hf_model = hf_model.float().eval()
    with torch.no_grad():
      for name, param in hf_model.named_parameters():
        if "norm" in name or "scale" in name:
          param.copy_(1.0 + 0.1 * torch.randn_like(param))
      for layer in hf_model.model.language_model.layers:
        layer.layer_scalar.fill_(0.85)
      tower = hf_model.model.vision_tower
      tower.patch_embedder.position_embedding_table.normal_(std=0.02)
      tower.std_bias.normal_(std=0.1)
      tower.std_scale.normal_(mean=1.0, std=0.1)
    return hf_model

  @staticmethod
  def _hf_logits(hf_model, tokens, pixel_values, position_ids, full, sliding):
    def additive(mask_BLL):
      bias = torch.zeros(mask_BLL.shape, dtype=torch.float32)
      bias.masked_fill_(~mask_BLL, torch.finfo(torch.float32).min)
      return bias.unsqueeze(1)

    return hf_model(
        input_ids=tokens,
        pixel_values=pixel_values,
        image_position_ids=position_ids,
        attention_mask={
            "full_attention": additive(full),
            "sliding_attention": additive(sliding),
        },
    ).logits

  def _setup(self):
    torch.manual_seed(11)
    hf_model = self._build_hf_reference()
    config, model = _build_tt_model()
    adapter = Gemma4StateDictAdapter(config, hf_assets_path=None)
    converted = adapter.from_hf(
        {k: v.detach().clone() for k, v in hf_model.state_dict().items()}
    )
    missing, unexpected = model.load_state_dict(converted, strict=False)
    self.assertEmpty(missing)
    self.assertEmpty(unexpected)
    return hf_model, model, adapter

  def test_logits_and_gradients_match_hf(self):
    hf_model, model, adapter = self._setup()
    tokens, pixel_values, position_ids, block_ids = _mm_batch()
    full, sliding = _reference_masks(block_ids, _WINDOW)
    labels = torch.randint(0, _VOCAB - 1, tokens.shape)

    hf_logits = self._hf_logits(
        hf_model, tokens, pixel_values, position_ids, full, sliding
    )
    tt_logits = _tt_forward(model, tokens, pixel_values, position_ids)
    torch.testing.assert_close(tt_logits, hf_logits, atol=1e-4, rtol=1e-4)

    num_tokens = labels.numel()
    hf_loss = cross_entropy_loss(hf_logits, labels) / num_tokens
    tt_loss = cross_entropy_loss(tt_logits, labels) / num_tokens
    torch.testing.assert_close(tt_loss, hf_loss, atol=1e-5, rtol=1e-5)
    hf_loss.backward()
    tt_loss.backward()

    # The tower and projector are trained through the decoder; compare their
    # gradients, which depend on the fusion and on both masks.
    hf_grads = adapter.from_hf(
        {
            name: p.grad
            for name, p in hf_model.named_parameters()
            if p.grad is not None
            and name.startswith(("model.vision_tower.", "model.embed_vision."))
        }
    )
    compared = 0
    for name, param in model.named_parameters():
      if not name.startswith(("vision_encoder.", "embed_vision.")):
        continue
      self.assertIn(name, hf_grads)
      torch.testing.assert_close(
          param.grad, hf_grads[name], atol=1e-4, rtol=1e-3, msg=name
      )
      compared += 1
    self.assertGreater(compared, 0)

  def test_causal_only_sliding_mask_does_not_match(self):
    # Negative control: without the image-block overlay on the sliding layers,
    # the reference differs from TorchTitan well beyond the parity bound.
    hf_model, model, _ = self._setup()
    tokens, pixel_values, position_ids, block_ids = _mm_batch()
    no_blocks = torch.full_like(block_ids, -1)
    full, causal_sliding = _reference_masks(no_blocks, _WINDOW)
    with torch.no_grad():
      hf_logits = self._hf_logits(
          hf_model, tokens, pixel_values, position_ids, full, causal_sliding
      )
      tt_logits = _tt_forward(model, tokens, pixel_values, position_ids)
    self.assertGreater((tt_logits - hf_logits).abs().max().item(), 1e-2)


if __name__ == "__main__":
  absltest.main()
