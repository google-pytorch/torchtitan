"""CPU tests for the Gemma 4 vision tower, its projector and their weight mapping."""

from absl.testing import absltest
import torch
import transformers

from torchtitan.experiments.tpu.examples.gemma4 import (
    _build_flavor_config,
    gemma4_large_vision_configs,
)
from torchtitan.experiments.tpu.examples.gemma4.model import (
    Gemma4Model,
    Gemma4MultimodalModel,
)
from torchtitan.experiments.tpu.examples.gemma4.state_dict_adapter import (
    Gemma4StateDictAdapter,
)
from torchtitan.models.common.decoder import Decoder

# Tiny tower of the ``testmodel_mm`` flavor: 4 x 4 pixel patches, 3 x 3 pooling.
_PATCH_DIM = 3 * 4 * 4
_POOL = 3


def _make_images(grids: list[tuple[int, int]], budget: int, seed: int = 0):
  """Random padded patches for images of ``(width, height)`` patches.

  Returns ``pixel_values (N, budget, patch_dim)`` in [0, 1] and
  ``pixel_position_ids (N, budget, 2)`` with (-1, -1) on padding patches. A
  ``(0, 0)`` grid is an all-padding image.
  """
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


def _build_model(seed: int = 0):
  torch.manual_seed(seed)
  config = _build_flavor_config("testmodel_mm")
  model = config.build()
  model.init_states()
  with torch.no_grad():
    # Non-trivial statistics, so the standardization is exercised.
    model.vision_encoder.std_bias.normal_(std=0.1)
    model.vision_encoder.std_scale.normal_(mean=1.0, std=0.1)
  return config, model.eval()


class TestGemma4VisionEncoder(absltest.TestCase):

  def test_output_shapes_and_valid_counts(self):
    _, model = _build_model()
    grids = [(6, 3), (3, 6), (6, 6)]
    pixel_values, position_ids = _make_images(grids, budget=36)
    soft_tokens, valid = model.encode_images(pixel_values, position_ids)
    self.assertEqual(soft_tokens.shape, (3, 36 // _POOL**2, model.config.dim))
    self.assertEqual(valid.shape, (3, 36 // _POOL**2))
    self.assertEqual(
        valid.sum(dim=-1).tolist(),
        [(w // _POOL) * (h // _POOL) for w, h in grids],
    )
    # Soft tokens fill the leading slots of each image.
    for row, (w, h) in zip(valid, grids):
      count = (w // _POOL) * (h // _POOL)
      self.assertTrue(row[:count].all())
      self.assertFalse(row[count:].any())

  def test_padding_does_not_change_an_image(self):
    _, model = _build_model()
    pixel_values, position_ids = _make_images([(6, 3)], budget=18)
    tight, tight_valid = model.encode_images(pixel_values, position_ids)
    self.assertTrue(tight_valid.all())

    # The same image with twice the patch budget, next to another image.
    padded_values, padded_ids = _make_images([(6, 3), (6, 6)], budget=36)
    padded_values[0, :18] = pixel_values[0]
    padded, padded_valid = model.encode_images(padded_values, padded_ids)
    torch.testing.assert_close(
        padded[0][padded_valid[0]], tight[0], atol=1e-5, rtol=1e-5
    )

  def test_all_padding_image_is_finite_and_invalid(self):
    _, model = _build_model()
    pixel_values, position_ids = _make_images([(6, 6), (0, 0)], budget=36)
    soft_tokens, valid = model.encode_images(pixel_values, position_ids)
    self.assertTrue(torch.isfinite(soft_tokens).all())
    self.assertTrue(valid[0].all())
    self.assertFalse(valid[1].any())

    # The filler image does not disturb the real one, and gets no gradient.
    alone, _ = model.encode_images(pixel_values[:1], position_ids[:1])
    torch.testing.assert_close(soft_tokens[0], alone[0], atol=1e-5, rtol=1e-5)
    model.zero_grad()
    soft_tokens[valid].square().sum().backward()
    grads = [p.grad for p in model.vision_encoder.parameters()]
    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))

  def test_every_vision_parameter_gets_a_gradient(self):
    _, model = _build_model()
    pixel_values, position_ids = _make_images([(6, 3), (3, 6)], budget=36)
    soft_tokens, valid = model.encode_images(pixel_values, position_ids)
    soft_tokens[valid].square().sum().backward()
    for module in (model.vision_encoder, model.embed_vision):
      for name, param in module.named_parameters():
        self.assertIsNotNone(param.grad, name)
        self.assertGreater(param.grad.abs().sum().item(), 0.0, name)

  def test_text_only_model_is_unchanged(self):
    model = _build_flavor_config("testmodel").build()
    self.assertIs(type(model), Gemma4Model)
    # Layer stacking (tpu_model_class) needs the stock Decoder forward.
    self.assertIs(Gemma4Model.forward, Decoder.forward)
    self.assertFalse(hasattr(model, "vision_encoder"))
    mm_model = _build_flavor_config("testmodel_mm").build()
    self.assertIsInstance(mm_model, Gemma4MultimodalModel)

  def test_large_tower_shapes(self):
    vision_encoder, embed_vision = gemma4_large_vision_configs(text_dim=5376)
    with torch.device("meta"):
      tower = vision_encoder.build()
      projector = embed_vision.build()
    state = tower.state_dict()
    self.assertLen(tower.layers, 27)
    self.assertEqual(state["patch_embedder.input_proj.weight"].shape, (1152, 768))
    self.assertEqual(
        state["patch_embedder.position_embedding_table"].shape, (2, 10240, 1152)
    )
    self.assertEqual(state["layers.0.feed_forward.w1.weight"].shape, (4304, 1152))
    self.assertEqual(state["layers.0.attention.q_norm.weight"].shape, (72,))
    self.assertEqual(state["std_bias"].shape, (1152,))
    self.assertEqual(projector.projection.weight.shape, (5376, 1152))


class TestGemma4VisionStateDictAdapter(absltest.TestCase):

  def test_roundtrip_with_vision_tower(self):
    config = _build_flavor_config("testmodel_mm")
    with torch.device("meta"):
      model = config.build()
    tt_sd = {
        k: torch.randn(v.shape, dtype=torch.float32)
        for k, v in model.state_dict().items()
    }
    if config.enable_weight_tying:
      tt_sd["lm_head.weight"] = tt_sd["tok_embeddings.weight"]
    vision_keys = [
        k for k in tt_sd if k.startswith(("vision_encoder.", "embed_vision."))
    ]
    self.assertNotEmpty(vision_keys)

    adapter = Gemma4StateDictAdapter(config, hf_assets_path=None)
    hf_sd = adapter.to_hf(tt_sd)
    for key in (
        "model.vision_tower.patch_embedder.input_proj.weight",
        "model.vision_tower.patch_embedder.position_embedding_table",
        "model.vision_tower.std_bias",
        "model.vision_tower.std_scale",
        "model.vision_tower.encoder.layers.1.self_attn.q_proj.linear.weight",
        "model.vision_tower.encoder.layers.1.self_attn.q_norm.weight",
        "model.vision_tower.encoder.layers.1.mlp.gate_proj.linear.weight",
        "model.vision_tower.encoder.layers.1.pre_feedforward_layernorm.weight",
        "model.embed_vision.embedding_projection.weight",
    ):
      self.assertIn(key, hf_sd)
    # Every vision key is exported.
    hf_vision_keys = [
        k for k in hf_sd
        if k.startswith(("model.vision_tower.", "model.embed_vision."))
    ]
    self.assertLen(hf_vision_keys, len(vision_keys))

    roundtrip_sd = adapter.from_hf(hf_sd)
    self.assertEqual(set(roundtrip_sd.keys()), set(tt_sd.keys()))
    for k in tt_sd:
      torch.testing.assert_close(roundtrip_sd[k], tt_sd[k])

  def test_text_only_model_ignores_vision_keys(self):
    mm_config = _build_flavor_config("testmodel_mm")
    with torch.device("meta"):
      mm_model = mm_config.build()
    tt_sd = {
        k: torch.randn(v.shape, dtype=torch.float32)
        for k, v in mm_model.state_dict().items()
    }
    hf_sd = Gemma4StateDictAdapter(mm_config, hf_assets_path=None).to_hf(tt_sd)

    text_config = _build_flavor_config("testmodel")
    text_sd = Gemma4StateDictAdapter(text_config, hf_assets_path=None).from_hf(
        hf_sd
    )
    self.assertFalse(
        any(k.startswith(("vision_encoder.", "embed_vision.")) for k in text_sd)
    )
    with torch.device("meta"):
      text_keys = set(text_config.build().state_dict().keys())
    self.assertEqual(set(text_sd.keys()), text_keys)


class TestGemma4VisionHFParity(absltest.TestCase):
  """Parity of the tower and projector with HuggingFace Gemma 4."""

  def setUp(self):
    super().setUp()
    if not hasattr(transformers, "Gemma4ForConditionalGeneration"):
      self.skipTest("transformers has no Gemma4ForConditionalGeneration")

  @staticmethod
  def _build_hf_reference():
    text_config = transformers.Gemma4TextConfig(
        vocab_size=2048,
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
        sliding_window=64,
        layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=30.0,
        hidden_size_per_layer_input=0,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        tie_word_embeddings=True,
        pad_token_id=None,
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
    )
    hf_model = transformers.Gemma4ForConditionalGeneration(hf_config)
    hf_model = hf_model.float().eval()
    # Perturb unit-initialized norms and the standardization buffers (which
    # HF allocates uninitialized) so scaling bugs are caught.
    with torch.no_grad():
      for name, param in hf_model.named_parameters():
        if "norm" in name or "scale" in name:
          param.copy_(1.0 + 0.1 * torch.randn_like(param))
      tower = hf_model.model.vision_tower
      tower.patch_embedder.position_embedding_table.normal_(std=0.02)
      tower.std_bias.normal_(std=0.1)
      tower.std_scale.normal_(mean=1.0, std=0.1)
    return hf_model

  def test_soft_tokens_and_gradients_match_hf(self):
    torch.manual_seed(7)
    hf_model = self._build_hf_reference()

    config = _build_flavor_config("testmodel_mm")
    model = config.build()
    model.init_states()
    adapter = Gemma4StateDictAdapter(config, hf_assets_path=None)
    converted = adapter.from_hf(
        {k: v.detach().clone() for k, v in hf_model.state_dict().items()}
    )
    missing, unexpected = model.load_state_dict(converted, strict=False)
    self.assertEmpty(missing)
    self.assertEmpty(unexpected)

    grids = [(6, 3), (3, 6), (6, 6), (3, 3)]
    pixel_values, position_ids = _make_images(grids, budget=36)

    hf_tower_out = hf_model.model.vision_tower(
        pixel_values=pixel_values, pixel_position_ids=position_ids
    ).last_hidden_state
    hf_soft_tokens = hf_model.model.embed_vision(inputs_embeds=hf_tower_out)

    soft_tokens, valid = model.encode_images(pixel_values, position_ids)
    # HF drops the padding rows; TorchTitan keeps them and returns the mask.
    self.assertEqual(int(valid.sum()), hf_soft_tokens.shape[0])
    torch.testing.assert_close(
        soft_tokens[valid], hf_soft_tokens, atol=1e-5, rtol=1e-5
    )

    hf_soft_tokens.square().sum().backward()
    soft_tokens[valid].square().sum().backward()
    hf_grads = adapter.from_hf(
        {
            name: p.grad
            for name, p in hf_model.named_parameters()
            if p.grad is not None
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


if __name__ == "__main__":
  absltest.main()
