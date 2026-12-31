"""DeepSeek-V3 671B's SimpleFSDP placements on fake meshes of 256 and 512 ranks.

The 671B model with the TPU MoE modules is built on ``meta`` and put through
the two calls the TPU GraphTrainer parallelizer makes before upstream's
SimpleFSDP setup, so every placement asserted here is one the trainer would
install. 256 and 512 ranks are the TensorCores of a TPU7x 4x4x8 and 4x8x8.
An axis that does not divide the FSDP degree does not fail:
``Shard._split_tensor`` pads it, or ``data_parallel`` replicates it, and the run
trains anyway.
"""

import contextlib

from absl.testing import absltest
from absl.testing import parameterized
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, init_device_mesh, Replicate, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.config import PrecisionConfig
from torchtitan.experiments.graph_trainer.common_utils import apply_simple_fsdp
from torchtitan.experiments.tpu.deepseek_v3 import config_registry
from torchtitan.experiments.tpu.deepseek_v3 import model_registry
from torchtitan.experiments.tpu.deepseek_v3.infra.parallelize import (
    configure_deepseek_v3_simple_fsdp_shard_dims,
)


class _FakeParallelDims:
  """Pure FSDP on one mesh axis."""

  def __init__(self, mesh, fsdp_degree: int):
    self._mesh = mesh
    self.dp_shard = fsdp_degree
    self.cp = 1
    self.dp_replicate_enabled = False
    self.dp_shard_enabled = True
    self.cp_enabled = False
    self.ep_enabled = False

  def get_mesh(self, names):
    return self._mesh

  def get_optional_mesh(self, names, include_singleton_axes=False):
    # SimpleFSDP asks for ["dp_shard", "cp"] and flattens it to "fsdp".
    return self._mesh if "dp_shard" in names else None


@contextlib.contextmanager
def _placed_671b(world: int):
  """The 671B model on the TPU MoE modules, FSDP-wrapped on a fake mesh."""
  dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=world)
  try:
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
    model_config = model_registry(
        "671B",
        converters=config_registry._tpu_moe_converters(),  # pylint: disable=protected-access
    )
    with torch.device("meta"):
      model = model_config.build()
    parallelism_context = _FakeParallelDims(mesh, world)
    configure_deepseek_v3_simple_fsdp_shard_dims(model, parallelism_context)
    yield apply_simple_fsdp(
        model,
        parallelism_context=parallelism_context,
        precision=PrecisionConfig(
            param_dtype="bfloat16", reduce_dtype="float32"
        ),
    )
  finally:
    dist.destroy_process_group()


class DeepSeekV3_671BScaleTest(parameterized.TestCase):

  @parameterized.parameters(256, 512)
  def test_every_sharded_weight_divides_evenly(self, world: int) -> None:
    with _placed_671b(world) as model:
      for name, param in model.named_parameters():
        self.assertIsInstance(param, DTensor, name)
        placement = param.placements[-1]
        if isinstance(placement, Shard):
          self.assertEqual(
              param.shape[placement.dim] % world, 0, f"{name} {placement}"
          )

  @parameterized.parameters(256, 512)
  def test_only_vectors_are_replicated(self, world: int) -> None:
    # At 512 ranks the router gate (256 rows) is narrower than the mesh, and
    # `data_parallel` would replicate it in silence on dim 0. At 1.8M
    # parameters a size threshold misses it, so allow only 1-D (norm) weights.
    with _placed_671b(world) as model:
      for name, param in model.named_parameters():
        if isinstance(param.placements[-1], Replicate):
          self.assertEqual(param.ndim, 1, f"{name} {tuple(param.shape)}")

  def test_wkv_a_moves_to_dim_one_at_256_ranks(self) -> None:
    # 256 ranks (4x4x8): the 256 experts and the router gate divide and stay on
    # dim 0; only wkv_a (576 rows) is DeepSeek-V3's own uneven weight.
    with _placed_671b(256) as model:
      params = dict(model.named_parameters())
      self.assertEqual(
          params["layers.3.attention.wkv_a.weight"].placements[-1], Shard(1)
      )
      self.assertEqual(
          params["layers.3.feed_forward.router.gate.weight"].placements[-1], Shard(0)
      )
      self.assertEqual(params["tok_embeddings.weight"].placements[-1], Shard(0))

  def test_uneven_weights_move_off_dim_zero_at_512_ranks(self) -> None:
    # 512 ranks (4x8x8): 256 experts no longer divide, so the expert banks
    # follow the shared Qwen policy, and the router gate (256 rows) joins wkv_a
    # on dim 1.
    with _placed_671b(512) as model:
      params = dict(model.named_parameters())
      self.assertEqual(
          params["layers.3.attention.wkv_a.weight"].placements[-1], Shard(1)
      )
      self.assertEqual(
          params["layers.3.feed_forward.router.gate.weight"].placements[-1], Shard(1)
      )
      expert_placements = {
          name: param.placements[-1]
          for name, param in params.items()
          if name.startswith("layers.3.feed_forward.routed_experts.")
      }
      self.assertTrue(expert_placements)
      for name, placement in expert_placements.items():
        self.assertIsInstance(placement, Shard, name)
        self.assertNotEqual(placement.dim, 0, name)


if __name__ == "__main__":
  absltest.main()
