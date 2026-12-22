# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests for topology-aware EP device mesh construction."""

from unittest import mock

from absl.testing import absltest
import torch
from torch_tpu._internal.distributed import device_mesh as tpu_device_mesh
from torchtitan.distributed import parallelism_context as parallelism_context_lib


def _synth_tpu7x_stubs(
    bounds: tuple[int, int, int],
    *,
    num_slices: int = 1,
) -> list[tpu_device_mesh._DeviceStub]:
  """Synthesizes TPU7x (2 cores/chip) device stubs for a 3-D torus topology."""
  bx, by, bz = bounds
  stubs: list[tpu_device_mesh._DeviceStub] = []
  rank = 0
  for s in range(num_slices):
    for x in range(bx):
      for y in range(by):
        for z in range(bz):
          for core in range(2):
            stubs.append(
                tpu_device_mesh._DeviceStub(
                    id=rank,
                    coords=(x, y, z),
                    core_on_chip=core,
                    device_kind="TPU7x",
                    platform="tpu",
                    process_index=rank // 8,
                    slice_index=s,
                    has_slice_index=num_slices > 1,
                )
            )
            rank += 1
  return stubs


class TpuTopoMeshEpTest(absltest.TestCase):
  """Verifies sparse (efsdp, ep) TPU topology-aware mesh layout."""

  def _capture_build_mesh_call(self, **kwargs):
    seen = {}

    def fake_init_device_mesh(
        dev_type,
        mesh_shape,
        mesh_dim_names=None,
        enable_tpu_topo_mesh=False,
        topo_mesh_shape=None,
    ):
      seen["dev_type"] = dev_type
      seen["mesh_shape"] = mesh_shape
      seen["mesh_dim_names"] = mesh_dim_names
      seen["enable_tpu_topo_mesh"] = enable_tpu_topo_mesh
      seen["topo_mesh_shape"] = topo_mesh_shape
      raise StopIteration

    pctx = parallelism_context_lib.ParallelismContext(**kwargs)
    with mock.patch.object(
        parallelism_context_lib,
        "init_device_mesh",
        side_effect=fake_init_device_mesh,
    ):
      with self.assertRaises(StopIteration):
        pctx.build_mesh()
    return seen

  def test_build_mesh_passes_sparse_ep_shape_for_single_slice(self):
    seen = self._capture_build_mesh_call(
        dp_replicate=1,
        dp_shard=512,
        cp=1,
        tp=1,
        pp=1,
        ep=8,
        world_size=512,
        enable_tpu_topo_mesh=True,
        enable_tpu_ep_topo_mesh=True,
    )
    self.assertEqual(seen["mesh_shape"], (512,))
    self.assertEqual(seen["topo_mesh_shape"], (64, 8))
    self.assertTrue(seen["enable_tpu_topo_mesh"])

  def test_build_mesh_passes_sparse_ep_shape_with_hsdp(self):
    seen = self._capture_build_mesh_call(
        dp_replicate=2,
        dp_shard=512,
        cp=1,
        tp=1,
        pp=1,
        ep=8,
        world_size=1024,
        enable_tpu_topo_mesh=True,
        enable_tpu_ep_topo_mesh=True,
    )
    self.assertEqual(seen["mesh_shape"], (1024,))
    self.assertEqual(seen["topo_mesh_shape"], (2, 64, 8))

  def test_build_mesh_keeps_default_shape_when_non_ep_or_cp_tp(self):
    for extra in (
        dict(ep=1, dp_shard=512, cp=1, tp=1),
        dict(ep=8, dp_shard=256, cp=2, tp=1),
        dict(ep=8, dp_shard=256, cp=1, tp=2),
        dict(ep=8, dp_shard=512, cp=1, tp=1, enable_tpu_topo_mesh=False),
        dict(ep=8, dp_shard=512, cp=1, tp=1, enable_tpu_ep_topo_mesh=False),
    ):
      kwargs = dict(
          dp_replicate=1,
          pp=1,
          world_size=512,
          enable_tpu_topo_mesh=True,
          enable_tpu_ep_topo_mesh=True,
      )
      kwargs.update(extra)
      seen = self._capture_build_mesh_call(**kwargs)
      self.assertIsNone(seen["topo_mesh_shape"])

  def test_tpu7x_4x8x8_ep8_maps_efsdp_to_8x8_yz_torus_and_ep_to_4x2_x_torus(self):
    stubs = _synth_tpu7x_stubs((4, 8, 8))
    world_order = tpu_device_mesh._rank_mesh_from_infos(
        stubs, (64, 8), allow_split_physical_axes=True
    ).reshape(512)
    # Unflattening (512,) into (efsdp=64, ep=8) mirrors build_mesh().
    sparse_2d = world_order.reshape(64, 8)

    # Every EP=8 group must stay at a fixed (y, z) and span all 4 X x 2 cores.
    for efsdp_idx in range(64):
      group_ranks = sparse_2d[efsdp_idx, :].tolist()
      yz = {(stubs[r].coords[1], stubs[r].coords[2]) for r in group_ranks}
      x_core = {(stubs[r].coords[0], stubs[r].core_on_chip) for r in group_ranks}
      self.assertLen(yz, 1)
      self.assertLen(x_core, 8)

    # Every eFSDP=64 group must stay at a fixed (x, core) and span the full 8x8
    # (Y, Z) 2-D square torus (no 4-hop Z-chords).
    for ep_idx in range(8):
      group_ranks = sparse_2d[:, ep_idx].tolist()
      x_core = {(stubs[r].coords[0], stubs[r].core_on_chip) for r in group_ranks}
      yz = {(stubs[r].coords[1], stubs[r].coords[2]) for r in group_ranks}
      self.assertLen(x_core, 1)
      self.assertLen(yz, 64)

    # Dense dp_shard=512 still covers every device uniquely.
    self.assertEqual(sorted(world_order.tolist()), list(range(512)))

  def test_tpu7x_4x8x8_ep16_maps_efsdp_to_4x8_xz_torus_and_ep_to_8x2_y_torus(self):
    stubs = _synth_tpu7x_stubs((4, 8, 8))
    sparse_2d = tpu_device_mesh._rank_mesh_from_infos(
        stubs, (32, 16), allow_split_physical_axes=True
    )
    self.assertEqual(tuple(sparse_2d.shape), (32, 16))
    # Every EP=16 group stays at a fixed (x, z) and spans the full 8x2 (Y, Core)
    # torus (symmetric with MaxText's (Z, Core) x (X, Y) layout on 4x8x8).
    for efsdp_idx in range(32):
      group_ranks = sparse_2d[efsdp_idx, :].tolist()
      xz = {(stubs[r].coords[0], stubs[r].coords[2]) for r in group_ranks}
      y_core = {(stubs[r].coords[1], stubs[r].core_on_chip) for r in group_ranks}
      self.assertLen(xz, 1)
      self.assertLen(y_core, 16)
    # Every eFSDP=32 group stays at a fixed (y, core) and spans the full 4x8
    # (X, Z) 2-D torus with zero split physical axes.
    for ep_idx in range(16):
      group_ranks = sparse_2d[:, ep_idx].tolist()
      y_core = {(stubs[r].coords[1], stubs[r].core_on_chip) for r in group_ranks}
      xz = {(stubs[r].coords[0], stubs[r].coords[2]) for r in group_ranks}
      self.assertLen(y_core, 1)
      self.assertLen(xz, 32)

  def test_tpu7x_4x8x8_ep4_maps_efsdp_to_8x8x2_and_ep_to_x4_torus(self):
    stubs = _synth_tpu7x_stubs((4, 8, 8))
    sparse_2d = tpu_device_mesh._rank_mesh_from_infos(
        stubs, (128, 4), allow_split_physical_axes=True
    )
    self.assertEqual(tuple(sparse_2d.shape), (128, 4))
    for efsdp_idx in range(128):
      group_ranks = sparse_2d[efsdp_idx, :].tolist()
      yzc = {
          (stubs[r].coords[1], stubs[r].coords[2], stubs[r].core_on_chip)
          for r in group_ranks
      }
      xs = {stubs[r].coords[0] for r in group_ranks}
      self.assertLen(yzc, 1)
      self.assertLen(xs, 4)
    for ep_idx in range(4):
      group_ranks = sparse_2d[:, ep_idx].tolist()
      xs = {stubs[r].coords[0] for r in group_ranks}
      yzc = {
          (stubs[r].coords[1], stubs[r].coords[2], stubs[r].core_on_chip)
          for r in group_ranks
      }
      self.assertLen(xs, 1)
      self.assertLen(yzc, 128)

  def test_tpu7x_4x8x8_ep2_maps_ep_intrachip_and_efsdp_to_full_3d_torus(self):
    stubs = _synth_tpu7x_stubs((4, 8, 8))
    sparse_2d = tpu_device_mesh._rank_mesh_from_infos(
        stubs, (256, 2), allow_split_physical_axes=True
    )
    self.assertEqual(tuple(sparse_2d.shape), (256, 2))
    for efsdp_idx in range(256):
      group_ranks = sparse_2d[efsdp_idx, :].tolist()
      chips = {stubs[r].coords for r in group_ranks}
      cores = {stubs[r].core_on_chip for r in group_ranks}
      self.assertLen(chips, 1)
      self.assertLen(cores, 2)
    for ep_idx in range(2):
      group_ranks = sparse_2d[:, ep_idx].tolist()
      cores = {stubs[r].core_on_chip for r in group_ranks}
      chips = {stubs[r].coords for r in group_ranks}
      self.assertLen(cores, 1)
      self.assertLen(chips, 256)

  def test_tpu7x_4x4x4_ep8_maps_without_splitting_axes(self):
    stubs = _synth_tpu7x_stubs((4, 4, 4))
    sparse_2d = tpu_device_mesh._rank_mesh_from_infos(
        stubs, (16, 8), allow_split_physical_axes=True
    )
    self.assertEqual(tuple(sparse_2d.shape), (16, 8))
    # Every eFSDP=16 group spans a full 4x4 plane with fixed (remaining_axis, core).
    for ep_idx in range(8):
      group_ranks = sparse_2d[:, ep_idx].tolist()
      cores = {stubs[r].core_on_chip for r in group_ranks}
      self.assertLen(cores, 1)
      self.assertLen(set(group_ranks), 16)

  def test_tpu7x_2slice_4x8x8_hsdp_ep8_splits_across_slices_on_dp_replicate(self):
    stubs = _synth_tpu7x_stubs((4, 8, 8), num_slices=2)
    sparse_3d = tpu_device_mesh._rank_mesh_from_infos(
        stubs, (2, 64, 8), allow_split_physical_axes=True
    )
    self.assertEqual(tuple(sparse_3d.shape), (2, 64, 8))
    for rep_idx in range(2):
      slice_ids = {stubs[r].slice_index for r in sparse_3d[rep_idx].flatten().tolist()}
      self.assertLen(slice_ids, 1)
      for ep_idx in range(8):
        yz = {
            (stubs[r].coords[1], stubs[r].coords[2])
            for r in sparse_3d[rep_idx, :, ep_idx].tolist()
        }
        self.assertLen(yz, 64)

  def test_init_device_mesh_passes_topo_mesh_shape_and_reshapes(self):
    called = {}

    def fake_topology_aware_mesh(mesh_shape, *, allow_split_physical_axes=False):
      called["mesh_shape"] = mesh_shape
      called["allow_split_physical_axes"] = allow_split_physical_axes
      return torch.arange(512, dtype=torch.int64).reshape(mesh_shape)

    class _FakeDeviceMesh:

      def __init__(
          self,
          device_type,
          mesh,
          *,
          mesh_dim_names=None,
          preserve_rank_order=False,
      ):
        self.device_type = device_type
        self.mesh = mesh
        self.mesh_dim_names = mesh_dim_names
        self.preserve_rank_order = preserve_rank_order

    fake_tpu = mock.MagicMock()
    fake_tpu.topology_aware_mesh = fake_topology_aware_mesh
    with (
        mock.patch.object(torch, "tpu", fake_tpu, create=True),
        mock.patch.object(parallelism_context_lib, "DeviceMesh", _FakeDeviceMesh),
    ):
      result = parallelism_context_lib.init_device_mesh(
          "tpu",
          (512,),
          mesh_dim_names=("world",),
          enable_tpu_topo_mesh=True,
          topo_mesh_shape=(64, 8),
      )
    self.assertEqual(result.device_type, "tpu")
    self.assertEqual(tuple(result.mesh.shape), (512,))
    self.assertEqual(called["mesh_shape"], (64, 8))
    self.assertTrue(called["allow_split_physical_axes"])
    self.assertTrue(result.preserve_rank_order)

  def test_init_device_mesh_warns_and_falls_back_when_multi_axis_fails(self):
    class _FakeDeviceMesh:

      def __init__(
          self,
          device_type,
          mesh,
          *,
          mesh_dim_names=None,
          preserve_rank_order=False,
      ):
        self.device_type = device_type
        self.mesh = mesh
        self.mesh_dim_names = mesh_dim_names
        self.preserve_rank_order = preserve_rank_order

    for has_split_arg in (False, True):
      calls = []

      if has_split_arg:

        def fake_topology_aware_mesh(mesh_shape, allow_split_physical_axes=False):
          calls.append((mesh_shape, allow_split_physical_axes))
          if len(mesh_shape) > 1:
            raise ValueError("unsupported multi-slice layout")
          return torch.arange(512, dtype=torch.int64).reshape(mesh_shape)

      else:

        def fake_topology_aware_mesh(mesh_shape):
          calls.append((mesh_shape, None))
          if len(mesh_shape) > 1:
            raise ValueError("cannot split physical axes")
          return torch.arange(512, dtype=torch.int64).reshape(mesh_shape)

      fake_tpu = mock.MagicMock()
      fake_tpu.topology_aware_mesh = fake_topology_aware_mesh
      with (
          self.subTest(has_split_arg=has_split_arg),
          mock.patch.object(torch, "tpu", fake_tpu, create=True),
          mock.patch.object(parallelism_context_lib, "DeviceMesh", _FakeDeviceMesh),
          self.assertLogs(parallelism_context_lib.logger, level="WARNING") as cm,
      ):
        result = parallelism_context_lib.init_device_mesh(
            "tpu",
            (512,),
            mesh_dim_names=("world",),
            enable_tpu_topo_mesh=True,
            topo_mesh_shape=(64, 8),
        )
        expected_first = ((64, 8), True if has_split_arg else None)
        expected_second = ((512,), False if has_split_arg else None)
        self.assertEqual(calls, [expected_first, expected_second])
        self.assertEqual(tuple(result.mesh.shape), (512,))
        self.assertTrue(any("falling back" in msg for msg in cm.output))


if __name__ == "__main__":
  absltest.main()
