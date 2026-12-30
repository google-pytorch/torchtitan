"""Tests for TPU dataset selection in `experiments/tpu/components/datasets.py`."""

from collections import Counter
import json
import logging
import os
import pickle
import tempfile
import types

from absl.testing import absltest
import torch

from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.experiments.tpu.components import balanced_packing
from torchtitan.experiments.tpu.components import datasets
from torchtitan.hf_datasets.text_datasets import DATASETS

logger = logging.getLogger(__name__)


class TextDatasetTest(absltest.TestCase):

  def test_c4_test_default_uses_repo_asset(self) -> None:
    ds = datasets._text_dataset("c4_test", None)
    self.assertIs(ds, DATASETS["c4_test"])
    data_files = ds.source.load_dataset_kwargs["data_files"]
    self.assertEqual(
        data_files, "tests/assets/c4_test/data.json"
    )

  def test_c4_keeps_upstream_source(self) -> None:
    ds = datasets._text_dataset("c4", None)
    self.assertEqual(ds, DATASETS["c4"])
    self.assertNotIn("data_files", ds.source.load_dataset_kwargs)

  def test_c4_dataset_path_replaces_source_path(self) -> None:
    ds = datasets._text_dataset("c4", "/data/c4_mirror")
    upstream = DATASETS["c4"]
    self.assertEqual(ds.source.path, "/data/c4_mirror")
    self.assertEqual(ds.source.name, upstream.source.name)
    self.assertEqual(
        ds.source.load_dataset_kwargs, upstream.source.load_dataset_kwargs
    )

  def test_c4_test_dataset_path_merges_kwargs(self) -> None:
    with tempfile.TemporaryDirectory() as d:
      ds = datasets._text_dataset("c4_test", d)
      self.assertEqual(
          ds.source.load_dataset_kwargs["data_files"],
          os.path.join(d, "data.json"),
      )
    ds = datasets._text_dataset("c4_test", "/tmp/custom.json")
    self.assertEqual(
        ds.source.load_dataset_kwargs["data_files"], "/tmp/custom.json"
    )
    self.assertEqual(ds.source.path, DATASETS["c4_test"].source.path)


class FieldsToChatTest(absltest.TestCase):

  def test_builds_single_turn_chat(self) -> None:
    to_chat = datasets.FieldsToChat(prompt_field="q", response_field="a")
    self.assertEqual(
        to_chat({"q": "What is 2 + 3?", "a": "5", "other": "ignored"}),
        [
            {"role": "user", "content": "What is 2 + 3?"},
            {"role": "assistant", "content": "5"},
        ],
    )

  def test_survives_pickling(self) -> None:
    to_chat = datasets.FieldsToChat(prompt_field="q", response_field="a")
    self.assertEqual(pickle.loads(pickle.dumps(to_chat)), to_chat)


class ChatDatasetTest(absltest.TestCase):

  def _resolve(self, name, **overrides):
    kwargs = dict(
        dataset_path=None, split=None, prompt_field=None, response_field=None
    )
    kwargs.update(overrides)
    return datasets._chat_dataset(name, **kwargs)

  def test_gsm8k_defaults(self) -> None:
    ds = self._resolve("gsm8k")
    self.assertEqual(ds.source.path, "openai/gsm8k")
    self.assertEqual(ds.source.name, "main")
    self.assertEqual(ds.source.split, "train")
    self.assertEqual(
        ds.processor.messages_fn,
        datasets.FieldsToChat(prompt_field="question", response_field="answer"),
    )

  def test_overrides(self) -> None:
    ds = self._resolve(
        "gsm8k",
        dataset_path="/mirror/gsm8k",
        split="test",
        prompt_field="prompt",
        response_field="completion",
    )
    self.assertEqual(ds.source.path, "/mirror/gsm8k")
    self.assertEqual(ds.source.split, "test")
    self.assertEqual(
        ds.processor.messages_fn,
        datasets.FieldsToChat(prompt_field="prompt", response_field="completion"),
    )

  def test_chat_json_reads_the_given_file(self) -> None:
    ds = self._resolve(
        "chat_json",
        dataset_path="/data/train.jsonl",
        prompt_field="question",
        response_field="answer",
    )
    self.assertEqual(ds.source.path, "json")
    self.assertEqual(
        ds.source.load_dataset_kwargs,
        {"data_files": {"train": "/data/train.jsonl"}},
    )
    self.assertEqual(ds.source.split, "train")

  def test_chat_json_file_gets_the_requested_split(self) -> None:
    ds = self._resolve("chat_json", dataset_path="/data/eval.jsonl", split="test")
    self.assertEqual(
        ds.source.load_dataset_kwargs, {"data_files": {"test": "/data/eval.jsonl"}}
    )
    self.assertEqual(ds.source.split, "test")

  def test_chat_json_requires_a_path(self) -> None:
    with self.assertRaisesRegex(ValueError, "dataset_path"):
      self._resolve("chat_json")


class TPUGrainDataLoaderChatTest(absltest.TestCase):

  _TOKENIZER_PATH = "tests/assets/tokenizer"
  _SFT_DATA_PATH = "tests/assets/sft_test/data.json"

  def _build(self, **config):
    return datasets.TPUGrainDataLoader.Config(**config).build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=HuggingFaceTokenizer(tokenizer_path=self._TOKENIZER_PATH),
        max_context_length=128,
        num_tokens_per_microbatch=128,
    )

  def test_chat_json_trains_on_the_response_only(self) -> None:
    with open(self._SFT_DATA_PATH) as f:
      first_answer = json.load(f)[0]["answer"]
    tokenizer = HuggingFaceTokenizer(tokenizer_path=self._TOKENIZER_PATH)
    answer = tokenizer.encode(first_answer, add_bos=False, add_eos=False)
    # A local file is read the same way whichever split it is loaded as,
    # e.g. "test" for a validator, without warnings.
    for split in (None, "test"):
      with self.subTest(split=split), self.assertNoLogs(logger, "WARNING"):
        loader = self._build(
            dataset="chat_json",
            dataset_path=self._SFT_DATA_PATH,
            dataset_split=split,
            prompt_field="question",
            response_field="answer",
            shuffle=False,
        )
        labels = next(iter(loader)).labels.flatten().tolist()
        # The first document's prompt is masked, so its answer is the first
        # supervised span.
        self.assertEqual(labels[0], IGNORE_INDEX)
        trained = [t for t in labels if t != IGNORE_INDEX]
        self.assertEqual(trained[: len(answer)], answer)

  def test_chat_options_warn_for_text_datasets(self) -> None:
    with self.assertLogs(
        "torchtitan.experiments.tpu.components.datasets", level="WARNING"
    ) as logs:
      self._build(dataset="c4_test", prompt_field="question")
    self.assertIn("only apply to chat datasets", "\n".join(logs.output))

  def test_balanced_attention_packing_build_preserves_rows_and_reorders(
      self,
  ) -> None:
    seq_len = 128
    rows_per_batch = 4
    window_rows = 16
    num_batches = window_rows // rows_per_batch
    tokenizer = HuggingFaceTokenizer(tokenizer_path=self._TOKENIZER_PATH)

    def _build_loader(window: int):
      return datasets.TPUGrainDataLoader.Config(
          dataset="c4_test",
          shuffle=False,
          seed=42,
          balance_attention_window=window,
      ).build(
          dp_world_size=1,
          dp_rank=0,
          tokenizer=tokenizer,
          max_context_length=seq_len,
          num_tokens_per_microbatch=rows_per_batch * seq_len,
      )

    unbal = _build_loader(0)
    bal = _build_loader(window_rows)
    try:
      # Verify the balanced iterator is active in the built Grain pipeline.
      seen_bal_iter = False
      stack = [bal._iterator]
      while stack:
        cur = stack.pop()
        if isinstance(cur, balanced_packing._BalancedAttentionBatchIterator):
          seen_bal_iter = True
          break
        parent = getattr(cur, "_parent", None)
        if parent is not None:
          stack.append(parent)
        parents = getattr(cur, "_parents", None)
        if parents:
          stack.extend(parents)
      self.assertTrue(seen_bal_iter)

      def _collect_rows(loader) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        it = iter(loader)
        rows = []
        for _ in range(num_batches):
          mb = next(it)
          ids = mb.input.reshape(rows_per_batch, seq_len).tolist()
          lbls = mb.labels.reshape(rows_per_batch, seq_len).tolist()
          for r_ids, r_lbls in zip(ids, lbls, strict=True):
            rows.append((tuple(r_ids), tuple(r_lbls)))
        return rows

      unbal_rows = _collect_rows(unbal)
      bal_rows = _collect_rows(bal)
    finally:
      unbal.close()
      bal.close()

    self.assertLen(unbal_rows, window_rows)
    self.assertLen(bal_rows, window_rows)
    self.assertEqual(Counter(bal_rows), Counter(unbal_rows))
    self.assertNotEqual(bal_rows, unbal_rows)


class SyntheticTokensTest(absltest.TestCase):

  _TOKENIZER_PATH = "tests/assets/tokenizer"
  _VOCAB_SIZE = 248320
  _SEQ_LEN = 128
  _NUM_TOKENS = 4 * _SEQ_LEN

  def _build(self, dp_rank=0, **config):
    config.setdefault("dataset", "synthetic")
    if config["dataset"] == "synthetic":
      config.setdefault("synthetic_vocab_size", self._VOCAB_SIZE)
    loader = datasets.TPUGrainDataLoader.Config(**config).build(
        dp_world_size=2,
        dp_rank=dp_rank,
        tokenizer=HuggingFaceTokenizer(tokenizer_path=self._TOKENIZER_PATH),
        max_context_length=self._SEQ_LEN,
        num_tokens_per_microbatch=self._NUM_TOKENS,
    )
    self.addCleanup(loader.close)
    return loader

  def _take(self, loader, n):
    it = iter(loader)
    return [next(it) for _ in range(n)]

  def test_matches_real_loader_layout(self) -> None:
    (real,) = self._take(self._build(dataset="c4_test", shuffle=False), 1)
    (synth,) = self._take(self._build(), 1)
    self.assertIs(type(synth), type(real))
    for field in ("input", "labels", "positions", "padding_mask"):
      with self.subTest(field=field):
        self.assertEqual(getattr(synth, field).shape, getattr(real, field).shape)
        self.assertEqual(getattr(synth, field).dtype, getattr(real, field).dtype)
    for ids in (synth.input, synth.labels):
      self.assertGreaterEqual(int(ids.min()), 0)
      self.assertLess(int(ids.max()), self._VOCAB_SIZE)
      # Far past the test tokenizer's ~2k ids: the whole vocab is used.
      self.assertGreater(int(ids.max()), self._VOCAB_SIZE // 2)
    self.assertFalse(torch.equal(synth.input, synth.labels))
    torch.testing.assert_close(
        synth.positions, torch.arange(self._NUM_TOKENS) % self._SEQ_LEN
    )
    self.assertFalse(synth.padding_mask.any())
    self.assertEqual(synth.num_valid_tokens, self._NUM_TOKENS)

  def test_fresh_batches_are_deterministic_per_rank(self) -> None:
    first = self._take(self._build(), 3)
    again = self._take(self._build(), 3)
    other_rank = self._take(self._build(dp_rank=1), 3)
    other_seed = self._take(self._build(seed=7), 3)
    for a, b in zip(first, again, strict=True):
      torch.testing.assert_close(a.input, b.input)
      torch.testing.assert_close(a.labels, b.labels)
    self.assertFalse(torch.equal(first[0].input, first[1].input))
    self.assertFalse(torch.equal(first[0].input, other_rank[0].input))
    self.assertFalse(torch.equal(first[0].input, other_seed[0].input))

  def test_fixed_batch_repeats_one_microbatch(self) -> None:
    batches = self._take(self._build(synthetic_fixed_batch=True), 3)
    for mb in batches[1:]:
      torch.testing.assert_close(mb.input, batches[0].input)
      torch.testing.assert_close(mb.labels, batches[0].labels)

  def test_resumes_from_checkpoint(self) -> None:
    loader = self._build()
    it = iter(loader)
    next(it)
    state = loader.state_dict()
    expected = next(it)
    resumed = self._build()
    resumed.load_state_dict(state)
    torch.testing.assert_close(next(iter(resumed)).input, expected.input)

  def test_vocab_size_defaults_to_the_model(self) -> None:
    model = types.SimpleNamespace(vocab_size=self._VOCAB_SIZE)
    cfg = datasets.TPUGrainDataLoader.Config(dataset="synthetic")
    datasets.set_synthetic_vocab_size(cfg, model)
    self.assertEqual(cfg.synthetic_vocab_size, self._VOCAB_SIZE)
    explicit = datasets.TPUGrainDataLoader.Config(
        dataset="synthetic", synthetic_vocab_size=1000
    )
    datasets.set_synthetic_vocab_size(explicit, model)
    self.assertEqual(explicit.synthetic_vocab_size, 1000)
    real = datasets.TPUGrainDataLoader.Config(dataset="c4_test")
    datasets.set_synthetic_vocab_size(real, model)
    self.assertIsNone(real.synthetic_vocab_size)

  def test_requires_a_vocab_size(self) -> None:
    with self.assertRaisesRegex(ValueError, "synthetic_vocab_size"):
      self._build(synthetic_vocab_size=None)
    with self.assertRaisesRegex(ValueError, "synthetic_vocab_size"):
      datasets.TPUGrainDataLoader.Config(
          dataset="synthetic", synthetic_vocab_size=0
      )


class FluxRandomDataloaderTest(absltest.TestCase):

  _TOKENIZER_PATH = "tests/assets/tokenizer"

  def test_random_dataloader_config_builds_stateful_loader(self) -> None:
    from torchtitan.models.flux.random_loader import RandomDataloader

    cfg = RandomDataloader.Config(
        bsz=2,
        max_steps=4,
        img_size=256,
        max_t5_len=64,
        t5_dim=128,
        clip_dim=32,
    )
    loader = cfg.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        max_context_length=320,
        num_tokens_per_microbatch=640,
    )
    self.assertIsInstance(loader, RandomDataloader)
    self.assertEqual(loader.state_dict(), {})
    loader.load_state_dict({})
    # Upstream ec953b36: Trainer.train_step reads `num_valid_tokens` and the
    # engine calls `to_input_dict`, so the loader must yield a
    # TrainingMicrobatch, not a dict.
    from torchtitan.components.data.types import TrainingMicrobatch

    microbatch = next(iter(loader))
    self.assertIsInstance(microbatch, TrainingMicrobatch)
    self.assertEqual(microbatch.num_valid_tokens, 2 * 16 * 32 * 32)
    batch = microbatch.to_input_dict("cpu")
    self.assertEqual(batch["labels"].shape, (2, 16, 32, 32))
    self.assertEqual(batch["img_encodings"].shape, (2, 16, 32, 32))
    self.assertEqual(batch["t5_encodings"].shape, (2, 64, 128))
    self.assertEqual(batch["clip_encodings"].shape, (2, 32))

  def test_flux_trainer_random_dataset_avoids_hf_hub(self) -> None:
    from unittest import mock
    import datasets as hf_datasets
    from torchtitan.experiments.tpu import train as tpu_train
    from torchtitan.models.flux import trainer as flux_trainer
    from torchtitan.models.flux import build_model_config as model_registry
    from torchtitan_recipes.models.flux import flux_dev
    from torchtitan.models.flux.random_loader import RandomDataloader
    from torchtitan.models.flux.tokenizer import FluxTokenizer
    from torchtitan.models.flux.trainer import FluxTrainer
    from torchtitan.trainer import Trainer

    config = flux_dev()
    config.model = model_registry("flux-test")
    config.flux.random_dataset = True
    config.flux.img_size = 1024
    config.training.num_tokens_per_microbatch_per_dp_rank = 9216
    config.training.steps = 2
    tpu_train._apply_flux_img_size(config)

    def _fake_super_init(trainer_self, cfg):
      trainer_self.tokenizer = cfg.tokenizer.build(
          tokenizer_path=cfg.hf_assets_path
      )
      trainer_self.dataloader = cfg.dataloader.build(
          dp_world_size=1,
          dp_rank=0,
          tokenizer=trainer_self.tokenizer,
          max_context_length=cfg.training.max_context_length,
          num_tokens_per_microbatch=(
              cfg.training.num_tokens_per_microbatch_per_dp_rank
          ),
      )
      # Upstream ec953b36: the device/mesh state lives on the engine.
      trainer_self.engine = mock.MagicMock(
          parallelism_context=mock.MagicMock(dp_shard_enabled=False),
          device="cpu",
      )

    with (
        mock.patch.object(Trainer, "__init__", _fake_super_init),
        # FluxTrainer's default is relative to the repo root; use this file's
        # tokenizer path, which follows any remapping of test asset paths.
        mock.patch.object(
            flux_trainer, "_LOCAL_TOKENIZER_PATH", self._TOKENIZER_PATH
        ),
        mock.patch.object(
            hf_datasets,
            "load_dataset",
            side_effect=AssertionError("Should not call datasets.load_dataset"),
        ),
        mock.patch.object(
            FluxTokenizer,
            "__init__",
            side_effect=AssertionError("Should not call FluxTokenizer.__init__"),
        ),
        mock.patch("torchtitan.distributed.utils.set_determinism"),
    ):
      trainer = FluxTrainer(config)

    self.assertTrue(config.tokenizer.test_mode)
    self.assertEqual(config.tokenizer.t5_tokenizer_path, self._TOKENIZER_PATH)
    self.assertEqual(config.tokenizer.clip_tokenizer_path, self._TOKENIZER_PATH)
    self.assertIsInstance(trainer.dataloader, RandomDataloader)
    self.assertEqual(trainer.dataloader.bsz, 2)
    self.assertEqual(trainer.dataloader.img_size, 1024)
    self.assertEqual(trainer.dataloader.max_t5_len, 512)
    self.assertIsNone(trainer.autoencoder)
    self.assertIsNone(trainer.clip_encoder)
    self.assertIsNone(trainer.t5_encoder)


if __name__ == "__main__":
  absltest.main()

