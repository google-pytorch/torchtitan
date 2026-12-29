# Copyright 2026 Google LLC

import logging
import os
import tempfile

from absl.testing import absltest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
import torch.multiprocessing as mp
from torchtitan.experiments.graph_trainer.simple_fsdp import data_parallel
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.distributed import distributed
from torchtitan.experiments.tpu.testing import base_distributed_device_test
from torchtitan.experiments.tpu.tests.test_two_proj_ffn import (
    _build_upstream_and_two_proj,
    DIM,
    HIDDEN_DIM,
)


def _full_tensor(tensor):
  return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def _assert_states_equal(actual, expected) -> None:
  assert actual.keys() == expected.keys()
  for key in expected:
    torch.testing.assert_close(
        _full_tensor(actual[key]),
        _full_tensor(expected[key]),
        rtol=0,
        atol=0,
    )


def _sharded_fused_and_packed(device: torch.device, mesh: DeviceMesh):
  mode = "hybrid_shard" if mesh.ndim == 2 else "fully_shard"
  fused, packed = (
      data_parallel(module.to(device), mesh, mode=mode)
      for module in _build_upstream_and_two_proj(bias=True, packed=True)
  )
  return fused, packed


def _test_simple_fsdp_checkpoint_roundtrip(
    device: torch.device,
    _rank: int,
    world_size: int,
    checkpoint_dir: str,
    hybrid: bool = False,
) -> None:
  if hybrid:
    if world_size < 4 or world_size % 2:
      logging.warning("skipped: hybrid_shard needs an even mesh of at least 4")
      return
    # HSDP: replicate across the first axis, shard within the second.
    mesh = init_device_mesh(
        device.type,
        (2, world_size // 2),
        mesh_dim_names=("dp_replicate", "dp_shard"),
    )
    replicate_axes = (Replicate(),)
  else:
    mesh = DeviceMesh(device.type, list(range(world_size)))
    replicate_axes = ()
  shard_degree = mesh.size(-1)
  fused, packed = _sharded_fused_and_packed(device, mesh)
  if not hybrid:
    for module in (fused, packed):
      torch.manual_seed(1234)
      module.init_states()
  # Under HSDP the modules keep the values `_build_fused_and_packed` gave them
  # before sharding, which are the same on every rank.

  parameters = dict(packed.named_parameters())
  assert set(parameters) == {
      "w13.weight",
      "w13.bias",
      "w2.weight",
      "w2.bias",
  }
  assert all(isinstance(p, DTensor) for p in parameters.values())
  packed_weight = parameters["w13.weight"]
  assert tuple(packed_weight.placements) == (*replicate_axes, Shard(0))

  # Upstream's stacked [2, F, D] entries arrive sharded on dim 1; the load hook
  # flattens them into the dim-0-sharded [2F, D] parameter.
  fused_state = fused.state_dict()
  packed.load_state_dict(fused_state)
  packed_state = packed.state_dict()
  _assert_states_equal(packed_state, fused_state)

  # The stacked w13 entry is what the checkpointer's ModelWrapper caches for
  # the whole run, so a weight must stay sharded on dim 2 (the last dim D):
  # only the shard axis moves off dim 0, leaving an HSDP replicate axis
  # replicated. A 1-D bias is replicated.
  max_local_columns = -(-DIM // shard_degree)
  weight = packed_state["w13.weight"]
  assert isinstance(weight, DTensor)
  assert tuple(weight.placements) == (*replicate_axes, Shard(2)), (
      weight.placements
  )
  local = weight.to_local()
  assert local.shape[:2] == (2, HIDDEN_DIM), local.shape
  assert local.shape[2] <= max_local_columns, local.shape
  bias = packed_state["w13.bias"]
  assert isinstance(bias, DTensor)
  assert tuple(bias.placements) == (Replicate(),) * mesh.ndim, (
      bias.placements
  )

  # Save the packed layout, then load it into the packed and into upstream's
  # layout. Both go through the load hook and DCP's resharding.
  packed_dir = os.path.join(checkpoint_dir, "packed")
  dcp.save({"model": packed_state}, checkpoint_id=packed_dir)
  dist.barrier()
  for restored in _sharded_fused_and_packed(device, mesh):
    load_state = {"model": restored.state_dict()}
    dcp.load(load_state, checkpoint_id=packed_dir)
    restored.load_state_dict(load_state["model"])
    _assert_states_equal(restored.state_dict(), packed_state)

  # And a checkpoint written by upstream's layout loads into the packed one.
  fused_dir = os.path.join(checkpoint_dir, "fused")
  dcp.save({"model": fused_state}, checkpoint_id=fused_dir)
  dist.barrier()
  _, restored = _sharded_fused_and_packed(device, mesh)
  load_state = {"model": restored.state_dict()}
  dcp.load(load_state, checkpoint_id=fused_dir)
  restored.load_state_dict(load_state["model"])
  _assert_states_equal(restored.state_dict(), fused_state)
  # `named_parameters()`, not attribute access: SimpleFSDP's parametrization
  # makes `module.w13.weight` the gathered plain tensor.
  torch.testing.assert_close(
      _full_tensor(dict(restored.named_parameters())["w13.weight"]),
      _full_tensor(parameters["w13.weight"]),
      rtol=0,
      atol=0,
  )


class TpuPackedFeedForwardDistributedTest(
    base_distributed_device_test.BaseDistributedDeviceTest
):

  def test_simple_fsdp_checkpoint_roundtrip(self) -> None:
    num_devices = self.num_devices
    if self.accelerator_device_type == device_type.AcceleratorDeviceType.CPU:
      num_devices = max(num_devices, 2)
    elif num_devices < 2:
      self.skipTest("SimpleFSDP checkpoint test requires at least two devices")

    with tempfile.TemporaryDirectory() as checkpoint_dir:
      distributed.run_distributed(
          num_devices,
          self.accelerator_device_type,
          _test_simple_fsdp_checkpoint_roundtrip,
          checkpoint_dir,
      )

  def test_simple_hsdp_checkpoint_roundtrip(self) -> None:
    num_devices = self.num_devices
    if self.accelerator_device_type == device_type.AcceleratorDeviceType.CPU:
      num_devices = max(num_devices, 4)
    if num_devices < 4 or num_devices % 2:
      self.skipTest("HSDP checkpoint test requires an even mesh of at least 4")

    with tempfile.TemporaryDirectory() as checkpoint_dir:
      distributed.run_distributed(
          num_devices,
          self.accelerator_device_type,
          _test_simple_fsdp_checkpoint_roundtrip,
          checkpoint_dir,
          True,
      )


if __name__ == "__main__":
  mp.set_start_method("spawn")  # pyrefly: ignore[missing-attribute]
  absltest.main()
