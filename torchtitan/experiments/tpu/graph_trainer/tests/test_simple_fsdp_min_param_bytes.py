# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for replicating small parameters under SimpleFSDP."""

import contextlib

from absl.testing import absltest, parameterized
import torch
import torch.distributed as dist
import spmd_types as spmd
from torch import nn
from torch.distributed.tensor import (
    DTensor,
    Replicate,
    Shard,
    distribute_tensor,
    init_device_mesh,
)
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.graph_trainer.simple_fsdp import data_parallel
from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
    LayerStackHolder,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    configure_simple_fsdp_shard_dims,
    plan_stacked_gathers,
)


@contextlib.contextmanager
def _fake_pg(world: int):
  dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=world)
  try:
    yield
  finally:
    dist.destroy_process_group()


class _TinyBlock(nn.Module):

  def __init__(self):
    super().__init__()
    # 16 elements * 4 B = 64 B (strictly below 256 B).
    self.norm = nn.Parameter(torch.ones(16, dtype=torch.float32))
    # 64 elements * 4 B = 256 B (equal to 256 B -> stays sharded).
    self.edge = nn.Parameter(torch.ones(64, dtype=torch.float32))
    # 16 * 32 * 4 B = 2048 B -> stays sharded.
    self.proj = nn.Linear(32, 16, bias=False, dtype=torch.float32)


class SimpleFSDPMinParamBytesTest(parameterized.TestCase):

  def test_parallelism_config_defaults_and_validation(self):
    self.assertEqual(ParallelismConfig().fsdp_min_param_bytes, 0)
    with self.assertRaisesRegex(ValueError, "fsdp_min_param_bytes"):
      ParallelismConfig(fsdp_min_param_bytes=-1)

  def test_data_parallel_rejects_negative_min_param_bytes(self):
    with _fake_pg(4):
      mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("fsdp",))
      with self.assertRaisesRegex(ValueError, "min_param_bytes"):
        data_parallel(_TinyBlock(), mesh, "fully_shard", min_param_bytes=-1)

  @parameterized.named_parameters(
      ("fully_shard", (4,), ("fsdp",), "fully_shard", (Replicate(),), (Shard(0),)),
      (
          "hybrid_shard",
          (2, 4),
          ("dp_replicate", "fsdp"),
          "hybrid_shard",
          (Replicate(), Replicate()),
          (Replicate(), Shard(0)),
      ),
  )
  def test_replicates_strictly_below_threshold(
      self, shape, names, mode, expected_replicated, expected_sharded
  ):
    world = 1
    for s in shape:
      world *= s
    with _fake_pg(world):
      mesh = init_device_mesh("cpu", shape, mesh_dim_names=names)
      # Default (0): every param has dim 0 >= 4, so all stay sharded.
      base = data_parallel(_TinyBlock(), mesh, mode)
      for name, param in base.named_parameters():
        self.assertEqual(param.placements, expected_sharded, name)

      # Threshold 256 B: norm (64 B) is replicated; edge (256 B) and proj
      # (2048 B) stay sharded.
      mod = data_parallel(_TinyBlock(), mesh, mode, min_param_bytes=256)
      self.assertEqual(mod._parameters["norm"].placements, expected_replicated)
      self.assertEqual(mod._parameters["edge"].placements, expected_sharded)
      self.assertEqual(
          mod.proj._parameters["weight"].placements, expected_sharded
      )

  def test_shard_dim_none_replicates_selected_parameter(self):
    with _fake_pg(4):
      mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("fsdp",))
      holder = LayerStackHolder()
      holder.register_parameter("small", nn.Parameter(torch.zeros(4, 16)))
      holder.register_parameter("big", nn.Parameter(torch.zeros(4, 16, 32)))
      data_parallel(
          holder, mesh, "fully_shard", shard_dim={"small": None, "big": 1}
      )
      self.assertEqual(holder._parameters["small"].placements, (Replicate(),))
      self.assertEqual(holder._parameters["big"].placements, (Shard(1),))

  def test_non_dp_mesh_parametrization_uses_actual_sharding(self):
    # With a non_dp_mesh (e.g. TP), ReplicateComputation wraps the local tensor
    # using self.param_sharding; a replicated small param must record Replicate,
    # not Shard(0).
    with _fake_pg(4):
      mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("fsdp", "tp"))
      tp_group = mesh["tp"].get_group()
      mod = nn.Module()
      norm = nn.Parameter(torch.ones(16, dtype=torch.float32))
      spmd.assert_type(norm, {tp_group: spmd.R})
      mod.register_parameter("norm", norm)
      weight = nn.Parameter(torch.ones(16, 16, dtype=torch.float32))
      spmd.assert_type(weight, {tp_group: spmd.S(1)})
      mod.register_parameter("weight", weight)
      data_parallel(
          mod,
          mesh["fsdp"],
          "fully_shard",
          non_dp_mesh=mesh["tp"],
          min_param_bytes=256,
      )
      self.assertEqual(
          mod._parameters["norm"].placements, (Replicate(), Replicate())
      )
      self.assertEqual(
          mod._parameters["weight"].placements, (Shard(0), Shard(1))
      )
      comps = {
          c.param_fqn: c for c in mod._simple_fsdp_parametrization_list
      }
      self.assertEqual(comps["norm"].param_sharding, (Replicate(),))
      self.assertEqual(comps["weight"].param_sharding, (Shard(0),))

  def test_layer_stack_uses_per_layer_bytes_and_skips_flattening(self):
    # 15 layers (as in Qwen3.5-397B periodic scan) of BF16 params on 256 ranks:
    # - norm [15, 4096]: 8 KiB/layer (120 KiB total stack) -> replicated
    # - conv_q [15, 2048, 1, 4]: 16 KiB/layer (240 KiB total) -> replicated
    # - shared_gate [15, 1, 4096]: 8 KiB/layer -> replicated AND NOT flattened
    # - router [15, 512, 4096]: 4 MiB/layer -> sharded on dim 1
    # - wq [15, 4096, 4096]: 32 MiB/layer -> sharded on dim 1
    with _fake_pg(256):
      mesh = init_device_mesh("cpu", (256,), mesh_dim_names=("fsdp",))
      holder = LayerStackHolder()
      shapes = {
          "norm": (15, 4096),
          "conv_q": (15, 2048, 1, 4),
          "shared_gate": (15, 1, 4096),
          "router": (15, 512, 4096),
          "wq": (15, 4096, 4096),
      }
      for name, shape in shapes.items():
        holder.register_parameter(
            name,
            nn.Parameter(torch.empty(shape, dtype=torch.bfloat16, device="meta")),
        )

      class _FakeModel(nn.Module):

        def __init__(self, h):
          super().__init__()
          self.layer_stacks = h

      class _FakeDims:
        dp_shard = 256
        cp = 1

      model = _FakeModel(holder)
      configure_simple_fsdp_shard_dims(
          model, _FakeDims(), min_param_bytes=64 * 1024
      )
      # shared_gate [15, 1, 4096] was NOT flattened because it's < 64 KiB/layer.
      self.assertNotIn("shared_gate", holder.layer_shapes)
      self.assertIsNone(holder._fsdp_shard_dim["norm"])
      self.assertIsNone(holder._fsdp_shard_dim["conv_q"])
      self.assertIsNone(holder._fsdp_shard_dim["shared_gate"])
      self.assertEqual(holder._fsdp_shard_dim["router"], 2)
      self.assertEqual(holder._fsdp_shard_dim["wq"], 1)

      data_parallel(
          holder,
          mesh,
          "fully_shard",
          shard_dim=holder._fsdp_shard_dim,
          min_param_bytes=64 * 1024,
      )
      holder.build_split_meshes()
      plan = plan_stacked_gathers(holder)
      self.assertFalse(plan["norm"].sharded)
      self.assertFalse(plan["conv_q"].sharded)
      self.assertFalse(plan["shared_gate"].sharded)
      self.assertTrue(plan["router"].sharded)
      self.assertTrue(plan["wq"].sharded)

  def test_as_layer_shape_handles_replicated_flattened_stack(self):
    with _fake_pg(4):
      mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("fsdp",))
      holder = LayerStackHolder()
      holder.register_parameter("g", nn.Parameter(torch.zeros(2, 1, 8)))
      holder.flatten_for(4)
      self.assertEqual(holder.layer_shapes["g"], torch.Size([1, 8]))
      data_parallel(holder, mesh, "fully_shard", shard_dim={"g": None})
      holder.build_split_meshes()
      self.assertEmpty(holder.split_meshes)
      layer = holder.as_layer_shape("g", holder._parameters["g"][0])
      self.assertIsInstance(layer, DTensor)
      self.assertEqual(layer.shape, torch.Size([1, 8]))
      self.assertEqual(layer.placements, (Replicate(),))


if __name__ == "__main__":
  absltest.main()
