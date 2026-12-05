"""CPU tests for the Gemma 4 image data pipeline and the image debug recipe."""

from unittest import mock

from absl.testing import absltest
import grain.python as grain
import numpy as np
from PIL import Image
import torch
import transformers

from torchtitan.components.data.types import DatasetBuildContext
from torchtitan.components.loss import cross_entropy_loss, IGNORE_INDEX
from torchtitan.config import ParallelismConfig
from torchtitan.distributed.parallel_dims import ParallelDims
from torchtitan.experiments.tpu.components.unflatten_shim import (
    set_unflatten_seq_len,
)
from torchtitan.experiments.tpu.examples.gemma4.config_registry import (
    gemma4_debugmodel_mm,
    gemma4_debugmodel_mm_cc12m,
)
from torchtitan.experiments.tpu.examples.gemma4.data import (
    Gemma4ImageCollator,
    image_to_patches,
    resize_to_gemma4_patch_budget,
)
from torchtitan.experiments.tpu.examples.gemma4.model import Gemma4MultimodalModel
from torchtitan.experiments.tpu.examples.gemma4 import model as gemma4_model_lib
from torchtitan.models.common import decoder as decoder_lib

try:
  import torchvision  # pylint: disable=unused-import  # noqa: F401

  _HAS_TORCHVISION = True
except ImportError:
  # The TPU CI image does not install torchvision (requirements-vlm.txt), which
  # the shared image decoding and resizing needs. Those tests are skipped there.
  _HAS_TORCHVISION = False

_PATCH = 16
_POOL = 3
_MAX_PATCHES = 280 * _POOL**2
_IMAGE_ID = 7
_PAD_ID = 0


def _hf_image_module():
  try:
    from transformers.models.gemma4 import image_processing_gemma4  # pylint: disable=g-import-not-at-top
  except ImportError:
    return None
  return image_processing_gemma4


def _process(image: Image.Image) -> torch.Tensor:
  """One image through the shared processor with Gemma 4's settings."""
  from torchtitan.hf_datasets.multimodal.utils.image import process_image  # pylint: disable=g-import-not-at-top

  return process_image(
      image,
      patch_size=_PATCH,
      merge_size=_POOL,
      image_mean=(0.0, 0.0, 0.0),
      image_std=(1.0, 1.0, 1.0),
      resize_fn=resize_to_gemma4_patch_budget,
      max_patches=_MAX_PATCHES,
  )


def _random_image(height: int, width: int, seed: int = 0) -> Image.Image:
  rng = np.random.default_rng(seed)
  return Image.fromarray(
      rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
  )


class TestGemma4Resize(absltest.TestCase):

  _SIZES = [
      (672, 960),  # exactly the budget
      (480, 640),
      (1080, 1920),
      (2160, 3840),
      (224, 224),
      (100, 3000),  # very wide
      (3000, 100),  # very tall
      (33, 77),
      (1, 1),
  ]

  def test_matches_hf_target_size(self):
    hf = _hf_image_module()
    if hf is None:
      self.skipTest("transformers has no Gemma 4 image processor")
    for height, width in self._SIZES:
      expected = hf.get_aspect_ratio_preserving_size(
          height=height,
          width=width,
          patch_size=_PATCH,
          max_patches=_MAX_PATCHES,
          pooling_kernel_size=_POOL,
      )
      actual = resize_to_gemma4_patch_budget(
          height, width, patch_size=_PATCH, merge_size=_POOL, max_patches=_MAX_PATCHES
      )
      self.assertEqual(actual, (*expected, 0, 0), (height, width))

  def test_target_fits_the_budget_and_pooling_grid(self):
    for height, width in self._SIZES:
      target_h, target_w, pad_h, pad_w = resize_to_gemma4_patch_budget(
          height, width, patch_size=_PATCH, merge_size=_POOL, max_patches=_MAX_PATCHES
      )
      self.assertEqual((pad_h, pad_w), (0, 0))
      self.assertEqual(target_h % (_PATCH * _POOL), 0)
      self.assertEqual(target_w % (_PATCH * _POOL), 0)
      self.assertGreater(target_h * target_w, 0)
      self.assertLessEqual((target_h // _PATCH) * (target_w // _PATCH), _MAX_PATCHES)


class TestGemma4ImageProcessingHFParity(absltest.TestCase):
  """Pixels, patch layout and positions against HF ``Gemma4ImageProcessor``."""

  def setUp(self):
    super().setUp()
    # Checked first: without torchvision, looking the processor up can raise.
    if not _HAS_TORCHVISION:
      self.skipTest("needs torchvision")
    if not hasattr(transformers, "Gemma4ImageProcessor"):
      self.skipTest("transformers has no Gemma4ImageProcessor")

  def _compare(self, image: Image.Image, pixel_atol: float):
    hf_out = transformers.Gemma4ImageProcessor()(images=image, return_tensors="pt")
    num_soft_tokens = int(hf_out["num_soft_tokens_per_image"][0])
    patches, positions = image_to_patches(_process(image)[0], _PATCH)
    count = patches.shape[0]
    self.assertEqual(count // _POOL**2, num_soft_tokens)
    hf_positions = hf_out["image_position_ids"][0]
    self.assertEqual(positions.tolist(), hf_positions[:count].tolist())
    self.assertTrue((hf_positions[count:] == -1).all())
    torch.testing.assert_close(
        patches, hf_out["pixel_values"][0, :count], atol=pixel_atol, rtol=0
    )

  def test_image_at_the_budget_is_identical(self):
    # 42 x 60 patches = 2520: no resize on either side.
    self._compare(_random_image(672, 960), pixel_atol=0.0)

  def test_resized_images_match(self):
    for seed, (height, width) in enumerate([(480, 640), (1000, 700), (150, 900)]):
      self._compare(_random_image(height, width, seed), pixel_atol=1e-6)


class _Tokenizer:
  pad_id = _PAD_ID
  image_id = _IMAGE_ID


def _collator(max_images: int, rows: int = 2, row_len: int = 12):
  context = DatasetBuildContext(
      tokenizer=_Tokenizer(),
      max_context_length=row_len,
      num_tokens_per_batch=rows * row_len,
      read_options=grain.ReadOptions(num_threads=1, prefetch_buffer_size=1),
  )
  # 4 x 4 pixel patches, 2 x 2 pooling, at most 3 soft tokens (12 patches).
  config = Gemma4ImageCollator.Config(
      max_images_per_batch=max_images,
      patch_size=4,
      pooling_kernel_size=2,
      max_soft_tokens=3,
  )
  return Gemma4ImageCollator(config, context=context)


def _row(length: int, images: list[tuple[int, int]], start: int = 1):
  """A row of ``length`` tokens whose images are ``(grid_h, grid_w)`` patches."""
  tokens = torch.arange(100, 100 + length)
  pixel_values = []
  cursor = start
  for i, (grid_h, grid_w) in enumerate(images):
    count = grid_h * grid_w // 4
    tokens[cursor : cursor + count] = _IMAGE_ID
    cursor += count + 1
    pixel_values.append(
        torch.full((1, grid_h * 4, grid_w * 4, 3), float(i + 1) / 10)
    )
  labels = tokens.clone()
  labels[tokens == _IMAGE_ID] = IGNORE_INDEX
  return {
      "input_ids": tokens,
      "labels": labels,
      "positions": torch.arange(length),
      "pixel_values": pixel_values,
  }


class TestGemma4ImageCollator(absltest.TestCase):

  def test_batch_has_fixed_shapes_and_filler_images(self):
    collator = _collator(max_images=4)
    self.assertEqual(collator.num_rows_per_batch(), 2)
    batch = collator([_row(12, [(2, 4)]), _row(9, [(2, 2), (2, 6)])])
    self.assertEqual(batch["input"].shape, (24,))
    self.assertEqual(batch["pixel_values"].shape, (4, 12, 48))
    self.assertEqual(batch["pixel_position_ids"].shape, (4, 12, 2))
    self.assertEqual(batch["special_tokens"], {"image_id": _IMAGE_ID})

    valid = (batch["pixel_position_ids"] != -1).all(dim=-1)
    self.assertEqual(valid.sum(dim=-1).tolist(), [8, 4, 12, 0])
    # Images keep their order: row 0's image, then row 1's two images.
    self.assertEqual(
        [round(float(v), 2) for v in batch["pixel_values"][:3, 0, 0]], [0.1, 0.1, 0.2]
    )
    self.assertTrue((batch["pixel_values"][3] == 0).all())
    # Raster (x, y) positions of the 2 x 4 grid.
    self.assertEqual(
        batch["pixel_position_ids"][0, :8].tolist(),
        [[0, 0], [1, 0], [2, 0], [3, 0], [0, 1], [1, 1], [2, 1], [3, 1]],
    )

  def test_short_rows_are_padded_to_the_row_length(self):
    batch = _collator(max_images=2)([_row(12, []), _row(9, [])])
    self.assertEqual(batch["input"][21:].tolist(), [_PAD_ID] * 3)
    self.assertEqual(batch["labels"][21:].tolist(), [IGNORE_INDEX] * 3)
    self.assertEqual(batch["padding_mask"].tolist(), [False] * 21 + [True] * 3)
    self.assertEqual(batch["positions"][12:].tolist(), [*range(9), 0, 1, 2])
    self.assertEqual(batch["num_valid_tokens"], 21)

  def test_too_many_images_raises(self):
    with self.assertRaisesRegex(ValueError, "more than its 1 image slots"):
      _collator(max_images=1)([_row(12, [(2, 2)]), _row(12, [(2, 2)])])

  def test_image_token_mismatch_raises(self):
    row = _row(12, [(2, 4)])
    row["input_ids"][1] = 100  # one image token fewer than soft tokens
    with self.assertRaisesRegex(ValueError, "1 image tokens .* 2 soft tokens"):
      _collator(max_images=2)([row, _row(12, [])])

  def test_long_row_raises(self):
    with self.assertRaisesRegex(ValueError, "more than max_context_length=12"):
      _collator(max_images=2)([_row(13, []), _row(12, [])])

  def test_image_budget_per_row_scales_with_rows(self):
    context = DatasetBuildContext(
        tokenizer=_Tokenizer(),
        max_context_length=12,
        num_tokens_per_batch=36,
        read_options=grain.ReadOptions(num_threads=1, prefetch_buffer_size=1),
    )
    collator = Gemma4ImageCollator(
        Gemma4ImageCollator.Config(max_images_per_row=2), context=context
    )
    self.assertEqual(collator.max_images_per_batch, 6)
    with self.assertRaisesRegex(ValueError, "exactly one"):
      Gemma4ImageCollator(Gemma4ImageCollator.Config(), context=context)
    with self.assertRaisesRegex(ValueError, "exactly one"):
      Gemma4ImageCollator(
          Gemma4ImageCollator.Config(max_images_per_batch=1, max_images_per_row=1),
          context=context,
      )


class _RecipeTests:
  """A debug recipe's data and model, end to end."""

  config_factory = None

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.batches = None
    if not cls.available():
      return
    cls.config = cls.config_factory()
    training = cls.config.training
    cls.row_len = training.max_context_length
    cls.num_tokens = training.num_tokens_per_microbatch_per_dp_rank
    cls.tokenizer = cls.config.tokenizer.build(
        tokenizer_path=cls.config.hf_assets_path
    )
    loader = cls.config.dataloader.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=cls.tokenizer,
        max_context_length=cls.row_len,
        num_tokens_per_batch=cls.num_tokens,
    )
    iterator = iter(loader)
    cls.batches = [next(iterator) for _ in range(3)]
    cls.max_images = cls.num_tokens // cls.row_len * cls.images_per_row
    loader.close()

  @classmethod
  def available(cls) -> bool:
    return True

  def setUp(self):
    super().setUp()
    if self.batches is None:
      self.skipTest("needs torchvision")

  def test_batches_have_static_shapes_and_aligned_rows(self):
    max_images = self.max_images
    for batch in self.batches:
      self.assertEqual(batch["input"].shape, (self.num_tokens,))
      self.assertEqual(batch["pixel_values"].shape, (max_images, _MAX_PATCHES, 768))
      self.assertEqual(
          batch["pixel_position_ids"].shape, (max_images, _MAX_PATCHES, 2)
      )
      self.assertGreaterEqual(float(batch["pixel_values"].min()), 0.0)
      self.assertLessEqual(float(batch["pixel_values"].max()), 1.0)

      # Every row starts a document, so no document or image straddles a row.
      rows = batch["positions"].view(-1, self.row_len)
      self.assertTrue((rows[:, 0] == 0).all())
      is_image = (batch["input"] == self.tokenizer.image_id).view(-1, self.row_len)
      self.assertGreater(int(is_image.sum()), 0)
      # Image tokens are never predicted.
      self.assertTrue((batch["labels"][is_image.reshape(-1)] == IGNORE_INDEX).all())
      self.assertGreater(batch["num_valid_tokens"], 0)

  def test_model_trains_on_a_batch(self):
    torch.manual_seed(0)
    model_config = self.config.model_spec.model
    self.assertEqual(model_config.image_token_id, self.tokenizer.image_id)
    model = model_config.build()
    self.assertIsInstance(model, Gemma4MultimodalModel)
    model.init_states()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batch = self.batches[0]

    losses = []
    for _ in range(4):
      with set_unflatten_seq_len(self.row_len):
        logits = model(
            batch["input"],
            positions=batch["positions"],
            pixel_values=batch["pixel_values"],
            pixel_position_ids=batch["pixel_position_ids"],
            special_tokens=batch["special_tokens"],
        )
      loss = cross_entropy_loss(logits, batch["labels"]) / batch["num_valid_tokens"]
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()
      losses.append(loss.item())
    self.assertTrue(all(np.isfinite(losses)), losses)
    self.assertLess(losses[-1], losses[0])
    tower_grads = [p.grad for p in model.vision_encoder.parameters()]
    self.assertTrue(all(g is not None and g.abs().sum() > 0 for g in tower_grads))

  def test_wrong_image_token_id_is_rejected(self):
    model = self.config.model_spec.model.build()
    batch = self.batches[0]
    with self.assertRaisesRegex(ValueError, "marks images with token 5"):
      model(
          batch["input"],
          positions=batch["positions"],
          pixel_values=batch["pixel_values"],
          pixel_position_ids=batch["pixel_position_ids"],
          special_tokens={"image_id": 5},
      )

  def test_preprocess_inputs_passes_the_image_tensors(self):
    model = self.config.model_spec.model.build()
    parallel_dims = ParallelDims(
        dp_replicate=1, dp_shard=1, cp=1, tp=1, pp=1, ep=1, world_size=1
    )
    batch = {k: v for k, v in self.batches[0].items() if k != "num_valid_tokens"}
    # Building the SPMD mesh needs a process group, so the annotation itself
    # is recorded here and exercised by the TPU runs.
    annotated: dict[str, object] = {}

    def record(parallel_dims, input_dict, input_sharding):
      for name, value in input_dict.items():
        if isinstance(value, torch.Tensor):
          annotated[name] = input_sharding[name]
      return input_dict

    with mock.patch.object(
        decoder_lib, "annotate_input_spmd_types", record
    ), mock.patch.object(gemma4_model_lib, "annotate_input_spmd_types", record):
      inputs, labels, extra = model.preprocess_inputs(
          batch, parallel_dims=parallel_dims, parallelism=ParallelismConfig()
      )
    self.assertEqual(
        set(annotated),
        {"input", "labels", "positions", "pixel_values", "pixel_position_ids"},
    )
    self.assertEqual(annotated["pixel_values"], annotated["pixel_position_ids"])
    self.assertIs(inputs, batch["input"])
    self.assertIs(labels, batch["labels"])
    self.assertEqual(
        set(extra),
        {"positions", "pixel_values", "pixel_position_ids", "special_tokens"},
    )


class TestGemma4SyntheticImageRecipe(_RecipeTests, absltest.TestCase):
  """``gemma4_debugmodel_mm``: synthetic images, runs without torchvision."""

  config_factory = staticmethod(gemma4_debugmodel_mm)
  images_per_row = 1

  def test_every_row_has_one_image_and_is_full(self):
    for batch in self.batches:
      rows = batch["input"].view(-1, self.row_len)
      starts = (rows == self.tokenizer.vision_start_id).sum(dim=-1)
      ends = (rows == self.tokenizer.vision_end_id).sum(dim=-1)
      self.assertEqual(starts.tolist(), [1] * rows.shape[0])
      self.assertEqual(ends.tolist(), [1] * rows.shape[0])
      self.assertFalse(batch["padding_mask"].any())
      # No filler images: every slot holds a real image.
      valid = (batch["pixel_position_ids"] != -1).all(dim=-1)
      self.assertTrue((valid.sum(dim=-1) > 0).all())
      per_row_tokens = (rows == self.tokenizer.image_id).sum(dim=-1)
      self.assertEqual(
          per_row_tokens.tolist(), (valid.sum(dim=-1) // _POOL**2).tolist()
      )
      self.assertTrue((per_row_tokens <= 280).all())

  def test_rows_are_deterministic_and_differ_across_ranks(self):
    def first_batch(dp_rank: int):
      loader = self.config.dataloader.build(
          dp_world_size=2,
          dp_rank=dp_rank,
          tokenizer=self.tokenizer,
          max_context_length=self.row_len,
          num_tokens_per_batch=self.num_tokens,
      )
      batch = next(iter(loader))
      loader.close()
      return batch

    rank0, rank0_again, rank1 = first_batch(0), first_batch(0), first_batch(1)
    self.assertTrue(torch.equal(rank0["input"], rank0_again["input"]))
    self.assertTrue(torch.equal(rank0["pixel_values"], rank0_again["pixel_values"]))
    self.assertFalse(torch.equal(rank0["input"], rank1["input"]))


class TestGemma4CC12MImageRecipe(_RecipeTests, absltest.TestCase):
  """``gemma4_debugmodel_mm_cc12m``: the bundled CC12M test shard."""

  config_factory = staticmethod(gemma4_debugmodel_mm_cc12m)
  images_per_row = 2

  @classmethod
  def available(cls) -> bool:
    return _HAS_TORCHVISION


if __name__ == "__main__":
  absltest.main()
