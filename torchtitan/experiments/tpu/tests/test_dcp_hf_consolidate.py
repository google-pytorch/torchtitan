# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Regression test for sharded Hugging Face checkpoint consolidation in DCP."""

import os
import tempfile

from absl.testing import absltest
from safetensors.torch import load_file
import torch
from torchtitan.components.checkpointer.dcp import AsyncMode
from torchtitan.components.checkpointer.dcp import CheckpointManager


class _ShardedAdapter:
  """Minimal StateDictAdapter stub exposing a two-shard FQN index mapping."""

  def __init__(self, fqn_to_index_mapping: dict[str, int]) -> None:
    self.fqn_to_index_mapping = fqn_to_index_mapping

  def to_hf(
      self, state_dict: dict[str, torch.Tensor]
  ) -> dict[str, torch.Tensor]:
    return dict(state_dict)


class DcpHfConsolidateTest(absltest.TestCase):
  """Verifies CheckpointManager consolidates sharded HF checkpoints."""

  def test_save_checkpoint_to_hf_consolidates_sharded_safetensors(self):
    """Checks sharded to_hf save writes consolidated safetensors shards."""
    w0 = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    w1 = torch.arange(6, 12, dtype=torch.float32).reshape(2, 3)
    state_dict = {"layer0.weight": w0, "layer1.weight": w1}
    mapping = {"layer0.weight": 1, "layer1.weight": 2}

    manager = object.__new__(CheckpointManager)
    manager.sd_adapter = _ShardedAdapter(mapping)
    manager.pg = None
    manager.stager = None

    with tempfile.TemporaryDirectory() as tmpdir:
      manager.dcp_save(
          state_dict=state_dict,
          checkpoint_id=tmpdir,
          async_mode=AsyncMode.DISABLED,
          enable_garbage_collection=False,
          to_hf=True,
      )
      shard1 = os.path.join(tmpdir, "model-00001-of-00002.safetensors")
      shard2 = os.path.join(tmpdir, "model-00002-of-00002.safetensors")
      self.assertTrue(os.path.isfile(shard1), os.listdir(tmpdir))
      self.assertTrue(os.path.isfile(shard2), os.listdir(tmpdir))

      loaded1 = load_file(shard1)
      loaded2 = load_file(shard2)
      self.assertEqual(set(loaded1), {"layer0.weight"})
      self.assertEqual(set(loaded2), {"layer1.weight"})
      torch.testing.assert_close(loaded1["layer0.weight"], w0, rtol=0, atol=0)
      torch.testing.assert_close(loaded2["layer1.weight"], w1, rtol=0, atol=0)


if __name__ == "__main__":
  absltest.main()
