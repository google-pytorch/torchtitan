"""Unit tests for the TPU selective activation rematerialization configs.

Covers ``TPUSelectiveACConfig``, ``AttentionSavingSelectiveACConfig``, and
``tpu_selective_ac_config`` against upstream's region-based
``activation_remat`` API.
"""

import dataclasses

from absl.testing import absltest
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.experiments.tpu.components import activation_checkpoint as tpu_ac


class TPUSelectiveACConfigTest(absltest.TestCase):
  """Tests for ``TPUSelectiveACConfig`` and helpers."""

  def test_fields_and_regions_match_default(self):
    tpu_names = {f.name for f in dataclasses.fields(tpu_ac.TPUSelectiveACConfig)}
    core_names = {f.name for f in dataclasses.fields(DefaultActivationRematConfig)}
    self.assertEqual(tpu_names, core_names)
    config = tpu_ac.TPUSelectiveACConfig()
    core = DefaultActivationRematConfig()
    self.assertIsInstance(config, DefaultActivationRematConfig)
    self.assertEqual(config.save_regions, core.save_regions)
    self.assertEqual(config.recompute_regions, core.recompute_regions)
    self.assertIs(tpu_ac.TPUSelectiveAC.Config, tpu_ac.TPUSelectiveACConfig)

  def test_tpu_selective_ac_config_copies_fields(self):
    core = DefaultActivationRematConfig(
        determinism_check="none",
        offload_block_input=True,
    )
    converted = tpu_ac.tpu_selective_ac_config(core)
    self.assertIs(type(converted), tpu_ac.TPUSelectiveACConfig)
    self.assertEqual(converted.determinism_check, "none")
    self.assertTrue(converted.offload_block_input)
    self.assertEqual(converted.save_regions, core.save_regions)
    self.assertEqual(converted.recompute_regions, core.recompute_regions)

  def test_tpu_selective_ac_config_leaves_other_configs_alone(self):
    custom = ActivationRematConfig(save_regions=["*inner_attention*"])
    already = tpu_ac.TPUSelectiveACConfig()
    for other in (None, FullActivationRematConfig(), custom, already):
      self.assertIs(tpu_ac.tpu_selective_ac_config(other), other)

  def test_attention_saving_selective_ac_config(self):
    config = tpu_ac.AttentionSavingSelectiveACConfig()
    self.assertIs(
        tpu_ac.AttentionSavingSelectiveAC.Config,
        tpu_ac.AttentionSavingSelectiveACConfig,
    )
    self.assertEqual(config.save_regions, ["*inner_attention*"])
    self.assertEqual(config.recompute_regions, [])


if __name__ == "__main__":
  absltest.main()
