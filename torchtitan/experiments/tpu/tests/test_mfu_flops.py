# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import inspect

from absl.testing import absltest
import torch

from torchtitan.experiments.tpu.components.layer_loop import builds_layer_loop
from torchtitan.experiments.tpu.deepseek_v3 import (
    config_registry as tpu_dsv3_config_registry,
)
from torchtitan.experiments.tpu.deepseek_v3.mla_attention import (
    TpuMLAAttentionConverter,
)
from torchtitan.experiments.tpu.examples.gemma4 import gemma4_configs
from torchtitan.experiments.tpu.graph_trainer.config import (
    apply_tpu_graph_trainer_model_transforms,
)
from torchtitan.experiments.tpu.graph_trainer.qwen3 import (
    MaxTextTpuGraphTrainerQwen3Model,
)
from torchtitan.experiments.tpu.profiling.mfu_flops import (
    get_maxtext_decoder_nparams_and_flops,
    maybe_apply_mfu_flops_mode,
    with_maxtext_flops,
)
from torchtitan.experiments.tpu.qwen3 import (
    MaxTextQwen3Config,
    config_registry as tpu_qwen3_config_registry,
    model_registry as tpu_qwen3_model_registry,
    qwen3_configs,
)
from torchtitan.experiments.tpu.qwen3_5 import (
    attn_gym_stub,  # pylint: disable=unused-import
    model_registry as tpu_qwen3_5_model_registry,
)
from torchtitan.experiments.tpu.qwen3_8 import (
    config_registry as tpu_qwen3_8_config_registry,
    model_registry as tpu_qwen3_8_model_registry,
)
from torchtitan.models.deepseek_v3 import (
    model_registry as upstream_dsv3_model_registry,
)
from torchtitan.models.qwen3_5 import (
    model_registry as upstream_qwen3_5_model_registry,
)
from torchtitan.models.qwen3_8 import (
    model_registry as upstream_qwen3_8_model_registry,
)


def _build(model_config):
  with torch.device("meta"):
    return model_config.build()


class MaxTextQwen3FlopsTest(absltest.TestCase):

  def test_qwen3_8b_matches_maxtext(self) -> None:
    model_config = qwen3_configs["8B"]
    self.assertEqual(
        get_maxtext_decoder_nparams_and_flops(
            model_config, _build(model_config), seq_len=2048
        )[1],
        47_220_523_008,
    )

  def test_qwen3_30b_a3b_matches_maxtext(self) -> None:
    model_config = qwen3_configs["30B-A3B"]
    self.assertEqual(
        get_maxtext_decoder_nparams_and_flops(
            model_config, _build(model_config), seq_len=2048
        )[1],
        20_665_860_096,
    )


class FlopsConventionTest(absltest.TestCase):

  def test_qwen3_model_config_reports_torchtitan_flops(self) -> None:
    model_config = tpu_qwen3_model_registry("30B-A3B").model
    self.assertEqual(
        model_config.get_nparams_and_flops(
            _build(model_config), seq_len=2048
        )[1],
        23_083_044_864,
    )

  def test_maxtext_qwen3_config_reports_maxtext_flops(self) -> None:
    model_config = MaxTextQwen3Config.from_qwen3(qwen3_configs["30B-A3B"])
    self.assertEqual(
        model_config.get_nparams_and_flops(
            _build(model_config), seq_len=2048
        )[1],
        20_665_860_096,
    )

  def test_only_maxtext_recipes_report_maxtext_flops(self) -> None:
    """MaxText FLOPs belong to the ``*maxtext*`` recipes and no others."""
    recipes = {
        name: fn
        for name, fn in inspect.getmembers(
            tpu_qwen3_config_registry, inspect.isfunction
        )
        if fn.__module__ == tpu_qwen3_config_registry.__name__
        and not name.startswith("_")
        and not inspect.signature(fn).parameters
    }
    self.assertTrue(any("maxtext" in name for name in recipes))
    for name, recipe in recipes.items():
      with self.subTest(recipe=name):
        self.assertEqual(
            isinstance(
                recipe().model_spec.model,
                (MaxTextQwen3Config, MaxTextTpuGraphTrainerQwen3Model.Config),
            ),
            "maxtext" in name,
        )


class MaxTextGemma4FlopsTest(absltest.TestCase):

  def test_gemma4_31b_matches_maxtext(self) -> None:
    model_config = gemma4_configs["31B"]
    nparams, flops = model_config.get_nparams_and_flops(
        _build(model_config), seq_len=2048
    )
    self.assertGreater(nparams, 30_000_000_000)
    self.assertEqual(flops, 188_705_931_264)

  def test_gemma4_26b_a4b_matches_maxtext(self) -> None:
    model_config = gemma4_configs["26B-A4B"]
    nparams, flops = model_config.get_nparams_and_flops(
        _build(model_config), seq_len=2048
    )
    self.assertGreater(nparams, 25_000_000_000)
    self.assertEqual(flops, 24_063_442_944)


class MaxTextQwen35And38FlopsTest(absltest.TestCase):

  def test_qwen3_5_9b_dense_matches_maxtext(self) -> None:
    model_config = upstream_qwen3_5_model_registry(
        "9B", seq_len=4096, attn_backend="sdpa"
    ).model
    self.assertEqual(
        get_maxtext_decoder_nparams_and_flops(
            model_config, _build(model_config), seq_len=4096
        )[1],
        47_920_447_488,
    )

  def test_qwen3_5_35b_a3b_matches_maxtext(self) -> None:
    model_config = tpu_qwen3_5_model_registry("35B-A3B", seq_len=4096).model
    self.assertEqual(
        get_maxtext_decoder_nparams_and_flops(
            model_config, _build(model_config), seq_len=4096
        )[1],
        18_557_829_120,
    )

  def test_qwen3_5_397b_a17b_4k_and_8k_match_maxtext(self) -> None:
    model_config = tpu_qwen3_5_model_registry("397B-A17B", seq_len=8192).model
    model = _build(model_config)
    self.assertEqual(
        get_maxtext_decoder_nparams_and_flops(model_config, model, seq_len=4096)[
            1
        ],
        99_119_431_680,
    )
    self.assertEqual(
        get_maxtext_decoder_nparams_and_flops(model_config, model, seq_len=8192)[
            1
        ],
        102_139_330_560,
    )

  def test_qwen3_8_2_4t_a95b_matches_maxtext(self) -> None:
    tpu_config = tpu_qwen3_8_model_registry("2.4T-A95B", seq_len=4096).model
    upstream_config = upstream_qwen3_8_model_registry(
        "2.4T-A95B", seq_len=4096, attn_backend="sdpa"
    ).model
    tpu_flops = get_maxtext_decoder_nparams_and_flops(
        tpu_config, _build(tpu_config), seq_len=4096
    )[1]
    upstream_flops = get_maxtext_decoder_nparams_and_flops(
        upstream_config, _build(upstream_config), seq_len=4096
    )[1]
    self.assertEqual(tpu_flops, 553_719_791_616)
    self.assertEqual(upstream_flops, 553_719_791_616)


class MaxTextDeepSeekV3FlopsTest(absltest.TestCase):

  def test_deepseek_v3_16b_q_lora_0_matches_maxtext(self) -> None:
    model_config = upstream_dsv3_model_registry(
        "16B", seq_len=4096, attn_backend="sdpa"
    ).model
    self.assertEqual(
        get_maxtext_decoder_nparams_and_flops(
            model_config, _build(model_config), seq_len=4096
        )[1],
        16_406_544_384,
    )

  def test_deepseek_v3_671b_matches_maxtext(self) -> None:
    model_config = upstream_dsv3_model_registry(
        "671B", seq_len=4096, attn_backend="sdpa"
    ).model
    self.assertEqual(
        get_maxtext_decoder_nparams_and_flops(
            model_config, _build(model_config), seq_len=4096
        )[1],
        250_449_887_232,
    )

  def test_deepseek_v3_671b_mtp_matches_maxtext(self) -> None:
    model_config = upstream_dsv3_model_registry(
        "671B", seq_len=4096, attn_backend="sdpa", num_mtp_layers=1
    ).model
    self.assertEqual(
        get_maxtext_decoder_nparams_and_flops(
            model_config, _build(model_config), seq_len=4096
        )[1],
        254_465_015_808,
    )

  def test_tpu_mla_attention_matches_upstream(self) -> None:
    model_config = upstream_dsv3_model_registry(
        "671B", seq_len=4096, attn_backend="sdpa"
    ).model
    tpu_mla_config = TpuMLAAttentionConverter(
        TpuMLAAttentionConverter.Config()
    ).convert(model_config)
    self.assertEqual(
        get_maxtext_decoder_nparams_and_flops(
            tpu_mla_config, _build(tpu_mla_config), seq_len=4096
        )[1],
        250_449_887_232,
    )


class MfuFlopsModeAndScanTest(absltest.TestCase):

  def test_default_mode_leaves_torchtitan_flops_unchanged(self) -> None:
    cfg = tpu_dsv3_config_registry.deepseek_v3_671b_fsdp_scan_4x8x8_mla()
    self.assertEqual(cfg.tpu_config.mfu_flops_mode, "default")
    unstacked = cfg.model_spec.model
    expected = unstacked.get_nparams_and_flops(_build(unstacked), seq_len=4096)

    apply_tpu_graph_trainer_model_transforms(cfg)
    scanned = cfg.model_spec.model
    self.assertTrue(builds_layer_loop(scanned))
    self.assertEqual(
        scanned.get_nparams_and_flops(_build(scanned), seq_len=4096),
        expected,
    )
    self.assertNotEqual(expected[1], 250_449_887_232)

  def test_maxtext_mode_periodic_scan_qwen3_8_matches_unstacked(self) -> None:
    cfg = tpu_qwen3_8_config_registry.qwen38_2_4t_a95b_bf16_champ()
    self.assertTrue(cfg.compile.use_scan_layers)
    unstacked = cfg.model_spec.model
    expected_nparams, expected_flops = get_maxtext_decoder_nparams_and_flops(
        unstacked, _build(unstacked), seq_len=4096
    )
    self.assertEqual(expected_flops, 553_719_791_616)

    cfg.tpu_config.mfu_flops_mode = "maxtext"
    apply_tpu_graph_trainer_model_transforms(cfg)
    scanned = cfg.model_spec.model
    self.assertTrue(builds_layer_loop(scanned))
    self.assertEqual(
        scanned.get_nparams_and_flops(_build(scanned), seq_len=4096),
        (expected_nparams, expected_flops),
    )

  def test_maxtext_mode_segmented_scan_deepseek_v3_matches_unstacked(
      self,
  ) -> None:
    cfg = tpu_dsv3_config_registry.deepseek_v3_671b_fsdp_scan_4x8x8_mla()
    self.assertTrue(cfg.compile.use_scan_layers)
    self.assertEqual(cfg.compile.scan_segment_lengths, (3, 58))
    unstacked = cfg.model_spec.model
    expected_nparams, expected_flops = get_maxtext_decoder_nparams_and_flops(
        unstacked, _build(unstacked), seq_len=4096
    )
    self.assertEqual(expected_flops, 250_449_887_232)

    cfg.tpu_config.mfu_flops_mode = "maxtext"
    apply_tpu_graph_trainer_model_transforms(cfg)
    scanned = cfg.model_spec.model
    self.assertTrue(builds_layer_loop(scanned))
    self.assertEqual(
        scanned.get_nparams_and_flops(_build(scanned), seq_len=4096),
        (expected_nparams, expected_flops),
    )

  def test_with_maxtext_flops_is_idempotent(self) -> None:
    model_config = tpu_qwen3_5_model_registry("35B-A3B", seq_len=4096).model
    wrapped = with_maxtext_flops(model_config)
    self.assertIs(with_maxtext_flops(wrapped), wrapped)
    self.assertEqual(
        wrapped.get_nparams_and_flops(_build(wrapped), seq_len=4096)[1],
        18_557_829_120,
    )

  def test_unsupported_models_and_modes_fail_loudly(self) -> None:
    gemma4_config = gemma4_configs["26B-A4B"]
    with self.assertRaises(ValueError):
      get_maxtext_decoder_nparams_and_flops(
          gemma4_config, _build(gemma4_config), seq_len=2048
      )

    qwen_config = qwen3_configs["8B"]
    with self.assertRaises(ValueError):
      get_maxtext_decoder_nparams_and_flops(
          qwen_config, _build(qwen_config), seq_len=0
      )
    with self.assertRaises(ValueError):
      maybe_apply_mfu_flops_mode(qwen_config, "invalid")  # type: ignore[arg-type]


if __name__ == "__main__":
  absltest.main()
