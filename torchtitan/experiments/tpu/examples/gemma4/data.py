"""Image-text data pipeline for Gemma 4 on the TPU lane.

Reuses the shared multimodal sample processing (``MultiModalProcessor``) and
adds what Gemma 4 and static shapes need:

* ``resize_to_gemma4_patch_budget``: Gemma 4's aspect-preserving resize to a
  fixed patch budget.
* ``Gemma4ImageRowPackingConfig``: packs whole documents into rows of
  ``max_context_length`` tokens, so no document (or image) straddles a row.
  The TPU attention paths view the token stream as ``[rows, max_context_length]``.
* ``Gemma4ImageCollator``: emits fixed-shape ``pixel_values`` /
  ``pixel_position_ids`` (padded with all-padding filler images) and checks
  that image tokens and soft tokens match.
* ``Gemma4SyntheticImageTextConfig``: random images and tokens, for benchmarks
  and for environments without the image-decoding dependencies.

Importing this module does not need torchvision; the real-image path
(``gemma4_image_dataloader``) imports the shared multimodal datasets lazily.
"""

from collections.abc import Sequence
import dataclasses
from dataclasses import dataclass
import math
from typing import Any, cast, TYPE_CHECKING

import grain.python as grain
import numpy as np
import torch

from torchtitan.components.data.collators import Collator, TrainerBatch
from torchtitan.components.data.dataset import (
    DatasetConfig as GrainDatasetConfig,
)
from torchtitan.components.data.types import (
    DatasetBuildContext,
    DatasetIterationPolicy,
)
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.experiments.tpu.components.datasets import TPUGrainDataLoader

if TYPE_CHECKING:
    from torchtitan.hf_datasets.multimodal.mm_datasets import MultiModalProcessor

# Gemma 4 image geometry (HF ``Gemma4ImageProcessor`` defaults).
GEMMA4_PATCH_SIZE = 16
GEMMA4_POOLING_KERNEL_SIZE = 3
GEMMA4_MAX_SOFT_TOKENS = 280

# Special tokens of ``tests/assets/tokenizer`` used by the debug recipes. The
# video token is required by ``MultiModalTokenizer`` but never emitted.
GEMMA4_TEST_SPECIAL_TOKENS = {
    "image_token": "<|image|>",
    "video_token": "<|video_pad|>",
    "vision_start_token": "<|begin_of_image|>",
    "vision_end_token": "<|end_of_image|>",
    "pad_token": "<|pad|>",
}


def resize_to_gemma4_patch_budget(
    height: int,
    width: int,
    *,
    patch_size: int,
    merge_size: int,
    max_patches: int,
    **_: object,
) -> tuple[int, int, int, int]:
    """Gemma 4's resize: fill the patch budget, keeping the aspect ratio.

    A ``resize_fn`` for ``process_image``. The target is the largest size with
    at most ``max_patches`` patches whose sides are multiples of
    ``patch_size * merge_size`` (``merge_size`` is the pooling kernel), so the
    image is scaled up or down and never padded. Mirrors HF
    ``get_aspect_ratio_preserving_size``.

    Returns:
        ``(resize_h, resize_w, 0, 0)``.
    """
    target_px = max_patches * patch_size**2
    factor = math.sqrt(target_px / (height * width))
    side_mult = merge_size * patch_size
    target_height = int(math.floor(factor * height / side_mult)) * side_mult
    target_width = int(math.floor(factor * width / side_mult)) * side_mult
    max_side_length = (max_patches // merge_size**2) * side_mult
    if target_height == 0 and target_width == 0:
        raise ValueError(f"Cannot resize a {height}x{width} image to 0x0.")
    if target_height == 0:
        target_height = side_mult
        target_width = min(
            int(math.floor(width / height)) * side_mult, max_side_length
        )
    elif target_width == 0:
        target_width = side_mult
        target_height = min(
            int(math.floor(height / width)) * side_mult, max_side_length
        )
    if target_height * target_width > target_px:
        raise ValueError(
            f"Resizing {height}x{width} to {target_height}x{target_width} "
            f"exceeds {max_patches} patches."
        )
    return target_height, target_width, 0, 0


def gemma4_image_processor_config(
    base: "MultiModalProcessor.Config",
    *,
    patch_size: int = GEMMA4_PATCH_SIZE,
    pooling_kernel_size: int = GEMMA4_POOLING_KERNEL_SIZE,
    max_soft_tokens: int = GEMMA4_MAX_SOFT_TOKENS,
) -> "MultiModalProcessor.Config":
    """``base`` with Gemma 4's image geometry.

    Pixels are left in ``[0, 1]`` (identity normalization): the vision tower
    maps them to ``[-1, 1]`` itself.
    """
    return dataclasses.replace(
        base,
        patch_size=patch_size,
        temporal_patch_size=1,
        spatial_merge_size=pooling_kernel_size,
        resize_fn=resize_to_gemma4_patch_budget,
        max_patches=max_soft_tokens * pooling_kernel_size**2,
        image_mean=(0.0, 0.0, 0.0),
        image_std=(1.0, 1.0, 1.0),
    )


@dataclass(frozen=True, kw_only=True, slots=True)
class Gemma4ImageRowPackingConfig:
    """Packs whole image-text documents into rows of ``max_context_length``.

    ``MMSamplePackingConfig`` packs into one row of ``num_tokens_per_batch``
    tokens, so a document can cross a ``max_context_length`` boundary. Here
    each row is ``max_context_length`` tokens and the collator concatenates
    ``num_tokens_per_batch // max_context_length`` of them.
    """

    dataset: GrainDatasetConfig
    num_packing_bins: int = 8

    def build(
        self,
        *,
        context: DatasetBuildContext,
        dataset_iteration_policy: DatasetIterationPolicy,
    ) -> grain.IterDataset[dict[str, Any]]:
        from torchtitan.hf_datasets.multimodal.mm_datasets import (
            MMSamplePackingConfig,
        )

        row_context = dataclasses.replace(
            context, num_tokens_per_batch=context.max_context_length
        )
        return MMSamplePackingConfig(
            dataset=self.dataset, num_packing_bins=self.num_packing_bins
        ).build(
            context=row_context,
            dataset_iteration_policy=dataset_iteration_policy,
        )


def image_to_patches(
    image_HWC: torch.Tensor, patch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Patchify one image in raster order.

    Returns ``(patches, positions)``: ``(num_patches, patch_size**2 * C)``
    patches with channel-last pixels, and their ``(x, y)`` grid positions. Same
    layout as HF ``convert_image_to_patches`` and its position ids.
    """
    height, width, channels = image_HWC.shape
    rows, cols = height // patch_size, width // patch_size
    patches = image_HWC.reshape(rows, patch_size, cols, patch_size, channels)
    patches = patches.permute(0, 2, 1, 3, 4).reshape(rows * cols, -1)
    ys, xs = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
    positions = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)
    return patches, positions


class Gemma4ImageCollator(Collator):
    """Collates rows of tokens and images into a fixed-shape Gemma 4 batch.

    The batch holds ``num_tokens_per_batch`` tokens (rows of
    ``max_context_length``) and a fixed number of image slots, each of
    ``max_soft_tokens * pooling_kernel_size**2`` patches. Unused slots are
    all-padding filler images, which the model ignores but the vision tower
    still computes, so keep the image budget tight. A batch with more images
    than slots raises.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Collator.Config):
        # The image budget: set exactly one. ``max_images_per_row`` scales with
        # the number of ``max_context_length`` rows in a batch.
        max_images_per_batch: int | None = None
        max_images_per_row: int | None = None
        patch_size: int = GEMMA4_PATCH_SIZE
        pooling_kernel_size: int = GEMMA4_POOLING_KERNEL_SIZE
        max_soft_tokens: int = GEMMA4_MAX_SOFT_TOKENS

    def __init__(self, config: Config, *, context: DatasetBuildContext) -> None:
        if context.num_tokens_per_batch % context.max_context_length != 0:
            raise ValueError(
                f"num_tokens_per_batch ({context.num_tokens_per_batch}) must be a "
                f"multiple of max_context_length ({context.max_context_length})."
            )
        self._max_context_length = context.max_context_length
        self._num_rows = context.num_tokens_per_batch // context.max_context_length
        if (config.max_images_per_batch is None) == (
            config.max_images_per_row is None
        ):
            raise ValueError(
                "Set exactly one of max_images_per_batch and max_images_per_row."
            )
        self._max_images = (
            config.max_images_per_batch
            if config.max_images_per_batch is not None
            else cast(int, config.max_images_per_row) * self._num_rows
        )
        if self._max_images <= 0:
            raise ValueError("The image budget must be positive.")
        self._patch_size = config.patch_size
        self._pool_area = config.pooling_kernel_size**2
        self._max_patches = config.max_soft_tokens * self._pool_area
        self._tokenizer = cast(MultiModalTokenizer, context.tokenizer)

    @property
    def max_images_per_batch(self) -> int:
        return self._max_images

    def num_rows_per_batch(self) -> int:
        return self._num_rows

    def _pad_row(self, row: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Pad one row's token fields to ``max_context_length``."""
        input_ids = torch.as_tensor(row["input_ids"])
        length = input_ids.shape[0]
        pad_len = self._max_context_length - length
        if pad_len < 0:
            raise ValueError(
                f"A row has {length} tokens, more than max_context_length="
                f"{self._max_context_length}."
            )
        padding_mask = (
            torch.as_tensor(row["padding_mask"])
            if "padding_mask" in row
            else torch.zeros(length, dtype=torch.bool)
        )
        labels = torch.as_tensor(row["labels"])
        positions = torch.as_tensor(row["positions"])
        if pad_len:
            pad = torch.nn.functional.pad
            # pyrefly: ignore [missing-attribute]
            input_ids = pad(input_ids, (0, pad_len), value=self._tokenizer.pad_id)
            labels = pad(labels, (0, pad_len), value=IGNORE_INDEX)
            positions = torch.cat(
                [positions, torch.arange(pad_len, dtype=positions.dtype)]
            )
            padding_mask = pad(padding_mask, (0, pad_len), value=True)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "positions": positions,
            "padding_mask": padding_mask,
        }

    def __call__(self, rows: Sequence[dict[str, Any]]) -> TrainerBatch:
        rows = list(rows)
        padded = [self._pad_row(row) for row in rows]
        input_ids = torch.cat([row["input_ids"] for row in padded])
        labels = torch.cat([row["labels"] for row in padded])
        positions = torch.cat([row["positions"] for row in padded])
        padding_mask = torch.cat([row["padding_mask"] for row in padded])

        images = [image for row in rows for image in row.get("pixel_values", [])]
        if len(images) > self._max_images:
            raise ValueError(
                f"The batch has {len(images)} images, more than its "
                f"{self._max_images} image slots."
            )
        patch_dim = 3 * self._patch_size**2
        pixel_values = torch.zeros(self._max_images, self._max_patches, patch_dim)
        pixel_position_ids = torch.full(
            (self._max_images, self._max_patches, 2), -1, dtype=torch.int64
        )
        num_soft_tokens = 0
        for i, image in enumerate(images):
            # (1, H, W, C), as ``process_image`` returns it.
            patches, patch_positions = image_to_patches(
                torch.as_tensor(image)[0], self._patch_size
            )
            count = patches.shape[0]
            if count > self._max_patches or count % self._pool_area != 0:
                raise ValueError(
                    f"An image has {count} patches; expected a multiple of "
                    f"{self._pool_area} and at most {self._max_patches}."
                )
            pixel_values[i, :count] = patches
            pixel_position_ids[i, :count] = patch_positions
            num_soft_tokens += count // self._pool_area

        # The model's forward cannot check this without a host read.
        # pyrefly: ignore [missing-attribute]
        image_id = self._tokenizer.image_id
        num_image_tokens = int((input_ids == image_id).sum())
        if num_image_tokens != num_soft_tokens:
            raise ValueError(
                f"The batch has {num_image_tokens} image tokens but its images "
                f"produce {num_soft_tokens} soft tokens."
            )

        return {
            "input": input_ids,
            "labels": labels,
            "positions": positions,
            "padding_mask": padding_mask,
            "pixel_values": pixel_values,
            "pixel_position_ids": pixel_position_ids,
            "special_tokens": {"image_id": image_id},
            "num_valid_tokens": int((labels != IGNORE_INDEX).sum()),
        }


def gemma4_image_dataloader(
    dataset_name: str,
    *,
    max_images_per_batch: int | None = None,
    max_images_per_row: int | None = None,
    num_packing_bins: int = 8,
    **kwargs: Any,
) -> TPUGrainDataLoader.Config:
    """Dataloader config for a ``MM_DATASETS`` image-text dataset.

    Needs torchvision (``.ci/docker/requirements-vlm.txt``) to decode and
    resize images.

    Args:
        dataset_name: key of ``MM_DATASETS`` (e.g. ``cc12m``, ``cc12m-test``).
        max_images_per_batch: image slots per batch (per DP rank).
        max_images_per_row: image slots per ``max_context_length`` row; set
            this or ``max_images_per_batch``.
        num_packing_bins: rows kept open while packing documents.
        **kwargs: forwarded to ``TPUGrainDataLoader.Config``.
    """
    from torchtitan.hf_datasets.multimodal.mm_datasets import (
        MM_DATASETS,
        MultiModalProcessor,
    )

    base_dataset = MM_DATASETS[dataset_name]
    processor = base_dataset.processor
    if not isinstance(processor, MultiModalProcessor.Config):
        raise ValueError(
            f"Dataset {dataset_name!r} must use MultiModalProcessor.Config"
        )
    dataset = dataclasses.replace(
        base_dataset, processor=gemma4_image_processor_config(processor)
    )
    return TPUGrainDataLoader.Config(
        dataset=Gemma4ImageRowPackingConfig(
            dataset=dataset, num_packing_bins=num_packing_bins
        ),
        collator=Gemma4ImageCollator.Config(
            max_images_per_batch=max_images_per_batch,
            max_images_per_row=max_images_per_row,
        ),
        **kwargs,
    )


# The synthetic dataset is infinite in practice; Grain needs a length.
_NUM_SYNTHETIC_ROWS = 2**40


class _SyntheticImageTextSource:
    """Random-access rows of random images followed by random text tokens.

    Row ``index`` is a pure function of ``(seed, index)``.
    """

    def __init__(
        self,
        config: "Gemma4SyntheticImageTextConfig",
        *,
        seed: int,
        row_len: int,
        tokenizer: MultiModalTokenizer,
    ) -> None:
        self._config = config
        self._seed = seed
        self._row_len = row_len
        # pyrefly: ignore [missing-attribute]
        self._image_id = tokenizer.image_id
        # pyrefly: ignore [missing-attribute]
        self._start_id = tokenizer.vision_start_id
        # pyrefly: ignore [missing-attribute]
        self._end_id = tokenizer.vision_end_id
        special = sorted(
            {
                self._image_id,
                self._start_id,
                self._end_id,
                # pyrefly: ignore [missing-attribute]
                tokenizer.pad_id,
            }
        )
        vocab_size = tokenizer.get_vocab_size()
        # Text tokens are drawn from the whole vocabulary; a draw that hits a
        # special token is remapped to an ordinary one.
        self._special = np.asarray(special)
        self._vocab_size = vocab_size
        self._safe_id = next(i for i in range(vocab_size) if i not in special)
        self._pool = config.pooling_kernel_size
        self._side = config.patch_size * config.pooling_kernel_size
        self._max_patches = config.max_soft_tokens * self._pool**2

    def __len__(self) -> int:
        return _NUM_SYNTHETIC_ROWS

    def __getitem__(self, index) -> dict[str, Any]:
        config = self._config
        rng = np.random.default_rng((self._seed, int(index)))
        # One extra token: inputs are tokens[:-1] and labels tokens[1:].
        tokens = rng.integers(0, self._vocab_size, size=self._row_len + 1)
        tokens[np.isin(tokens, self._special)] = self._safe_id

        images = []
        cursor = 0
        for _ in range(config.images_per_row):
            min_h, max_h = config.image_height_range
            min_w, max_w = config.image_width_range
            height = int(rng.integers(min_h, max_h + 1))
            width = int(rng.integers(min_w, max_w + 1))
            target_h, target_w, _, _ = resize_to_gemma4_patch_budget(
                height,
                width,
                patch_size=config.patch_size,
                merge_size=self._pool,
                max_patches=self._max_patches,
            )
            num_soft_tokens = (target_h // self._side) * (target_w // self._side)
            end = cursor + num_soft_tokens + 2
            if end > self._row_len + 1:
                raise ValueError(
                    f"{config.images_per_row} images do not fit in a row of "
                    f"{self._row_len} tokens."
                )
            tokens[cursor] = self._start_id
            tokens[cursor + 1 : end - 1] = self._image_id
            tokens[end - 1] = self._end_id
            cursor = end
            # Random pixels in [0, 1), generated at the resized size: resizing
            # noise would only cost host time.
            pixels = rng.random((1, target_h, target_w, 3), dtype=np.float32)
            images.append(torch.from_numpy(pixels))

        input_ids = torch.from_numpy(tokens[:-1])
        labels = torch.from_numpy(tokens[1:].copy())
        is_special = torch.from_numpy(
            np.isin(tokens[1:], [self._image_id, self._start_id, self._end_id])
        )
        labels[is_special] = IGNORE_INDEX
        return {
            "input_ids": input_ids,
            "labels": labels,
            "positions": torch.arange(self._row_len),
            "pixel_values": images,
        }


@dataclass(frozen=True, kw_only=True, slots=True)
class Gemma4SyntheticImageTextConfig:
    """Synthetic image-text rows of exactly ``max_context_length`` tokens.

    Each row starts with ``images_per_row`` images and is filled with random
    text tokens. Image sizes are drawn uniformly from the ranges (the defaults
    are MaxText's synthetic image ranges) and resized as Gemma 4 does, so the
    number of image tokens per image varies up to ``max_soft_tokens``.
    """

    images_per_row: int = 1
    image_height_range: tuple[int, int] = (224, 2160)
    image_width_range: tuple[int, int] = (224, 3840)
    patch_size: int = GEMMA4_PATCH_SIZE
    pooling_kernel_size: int = GEMMA4_POOLING_KERNEL_SIZE
    max_soft_tokens: int = GEMMA4_MAX_SOFT_TOKENS

    def build(
        self,
        *,
        context: DatasetBuildContext,
        dataset_iteration_policy: DatasetIterationPolicy,
    ) -> grain.MapDataset:
        policy = dataset_iteration_policy
        source = _SyntheticImageTextSource(
            self,
            seed=policy.seed,
            row_len=context.max_context_length,
            tokenizer=cast(MultiModalTokenizer, context.tokenizer),
        )
        dataset = grain.MapDataset.source(source)
        # Each DP rank reads its own rows.
        dataset = dataset[policy.dp_rank :: policy.dp_world_size]
        if policy.repeat:
            dataset = dataset.repeat()
        return dataset


def gemma4_synthetic_image_dataloader(
    *, images_per_row: int = 1, **kwargs: Any
) -> TPUGrainDataLoader.Config:
    """Dataloader config for synthetic image-text rows (no image decoding)."""
    return TPUGrainDataLoader.Config(
        dataset=Gemma4SyntheticImageTextConfig(images_per_row=images_per_row),
        collator=Gemma4ImageCollator.Config(max_images_per_row=images_per_row),
        **kwargs,
    )


__all__ = [
    "GEMMA4_TEST_SPECIAL_TOKENS",
    "Gemma4ImageCollator",
    "Gemma4ImageRowPackingConfig",
    "Gemma4SyntheticImageTextConfig",
    "gemma4_image_dataloader",
    "gemma4_image_processor_config",
    "gemma4_synthetic_image_dataloader",
    "image_to_patches",
    "resize_to_gemma4_patch_budget",
]
