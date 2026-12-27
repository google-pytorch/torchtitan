# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests that TpuPackedQKVLinear checkpoint hooks preserve DTensor sharding."""

import os
import shutil
import tempfile
import unittest

import torch
from torch import nn
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor
from torch.distributed.tensor import Replicate
from torch.distributed.tensor import Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorOpTestBase,
)
from torchtitan.components.checkpointer.base import ModelWrapper
from torchtitan.experiments.tpu.components.qkv import TpuPackedQKVLinear
from torchtitan.models.common.linear import Linear

DIM, N_HEADS, N_KV_HEADS, HEAD_DIM = 16, 4, 2, 4
Q_ROWS, KV_ROWS = N_HEADS * HEAD_DIM, N_KV_HEADS * HEAD_DIM  # 16, 8
TOTAL_ROWS = Q_ROWS + 2 * KV_ROWS  # 32


def _build_qkv(
    full_w: torch.Tensor,
    mesh,
    placements,
    *,
    bias_t=None,
    bias_p=None,
    k_eq_v: bool = False,
) -> TpuPackedQKVLinear:
  """Builds TpuPackedQKVLinear with distributed weight and optional bias."""
  bias = bias_t is not None
  init = {"weight": nn.init.normal_}
  if bias:
    init["bias"] = nn.init.normal_
  wqkv = Linear.Config(
      in_features=DIM,
      out_features=full_w.shape[0],
      bias=bias,
      param_init=init,
  )
  mod = TpuPackedQKVLinear.Config(
      n_heads=N_HEADS,
      n_kv_heads=N_KV_HEADS,
      head_dim=HEAD_DIM,
      k_eq_v=k_eq_v,
      wqkv=wqkv,
  ).build()
  dt = distribute_tensor(full_w.clone(), mesh, placements)
  mod.wqkv_packed.weight = nn.Parameter(dt, requires_grad=False)
  if bias:
    b_dt = distribute_tensor(bias_t.clone(), mesh, bias_p)
    mod.wqkv_packed.bias = nn.Parameter(b_dt, requires_grad=False)
  return mod


def _interleaved(full_w: torch.Tensor, *, k_eq_v: bool = False) -> torch.Tensor:
  heads_per_kv = N_HEADS // N_KV_HEADS
  q_end = Q_ROWS
  tail = full_w.shape[1:]
  parts = [
      full_w[:q_end].reshape(N_KV_HEADS, heads_per_kv, HEAD_DIM, *tail),
      full_w[q_end : q_end + KV_ROWS].reshape(N_KV_HEADS, 1, HEAD_DIM, *tail),
  ]
  if not k_eq_v:
    parts.append(
        full_w[q_end + KV_ROWS :].reshape(N_KV_HEADS, 1, HEAD_DIM, *tail)
    )
  return torch.cat(parts, dim=1).reshape(-1, *tail).contiguous()


def _slices(full_w: torch.Tensor) -> dict[str, torch.Tensor]:
  return {
      "wq.weight": full_w[:Q_ROWS],
      "wk.weight": full_w[Q_ROWS : Q_ROWS + KV_ROWS],
      "wv.weight": full_w[Q_ROWS + KV_ROWS :],
  }


def _assert_eq(actual: torch.Tensor, expected: torch.Tensor) -> None:
  torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class TpuPackedQKVCheckpointDTensorTest(DTensorOpTestBase):
  """Multi-rank DTensor tests for TpuPackedQKVLinear checkpoint hooks."""

  world_size = 4
  device_type = "cpu"

  def _full_w(self, offset: float = 0.0) -> torch.Tensor:
    t = torch.arange(TOTAL_ROWS * DIM, dtype=torch.float32)
    return t.reshape(TOTAL_ROWS, DIM) + offset

  def test_dim1_sharded_save_load(self) -> None:
    """Dim-1 sharding stays sharded across save/load and ModelWrapper cache."""
    full_w = self._full_w()
    for shape, p in (((4,), (Shard(1),)), ((2, 2), (Replicate(), Shard(1)))):
      with self.subTest(shape=shape, placements=p):
        mesh = init_device_mesh("cpu", shape)
        src = _build_qkv(full_w, mesh, p)
        dst = _build_qkv(torch.zeros_like(full_w), mesh, p)
        wrapper = ModelWrapper(src)
        sd = wrapper.state_dict()
        src_local = src.wqkv_packed.weight.to_local()
        self.assertEqual(sd["wqkv.weight"].placements, p)
        self.assertEqual(
            tuple(sd["wqkv.weight"].to_local().shape),
            (TOTAL_ROWS, src_local.shape[1]),
        )
        _assert_eq(sd["wqkv.weight"].full_tensor(), _interleaved(full_w))

        hook_sd = dict(sd)
        TpuPackedQKVLinear._merge_qkv_on_load(src, hook_sd, "")  # pylint: disable=protected-access
        self.assertEqual(hook_sd["wqkv_packed.weight"].placements, p)
        dst.load_state_dict(sd)
        self.assertEqual(dst.wqkv_packed.weight.placements, p)
        _assert_eq(dst.wqkv_packed.weight.full_tensor(), full_w)
        # Logical wq/wk/wv entries also stay sharded on dim 1 on load.
        logical_sd = {
            k: distribute_tensor(v.clone(), mesh, p)
            for k, v in _slices(full_w).items()
        }
        TpuPackedQKVLinear._merge_qkv_on_load(src, logical_sd, "")  # pylint: disable=protected-access
        self.assertEqual(logical_sd["wqkv_packed.weight"].placements, p)
        self.assertIs(wrapper.state_dict(), sd)
        with torch.no_grad():
          src.wqkv_packed.weight.to_local().add_(10.0)
        refreshed = wrapper.state_dict()
        self.assertIs(refreshed, sd)
        _assert_eq(
            refreshed["wqkv.weight"].full_tensor(),
            _interleaved(full_w + 10.0),
        )

    # k_eq_v=True packs [Q; K] only and exposes interleaved [Q; K] wqkv.
    mesh = init_device_mesh("cpu", (2, 2))
    p = (Replicate(), Shard(1))
    full_qk = full_w[: Q_ROWS + KV_ROWS]
    src_kv = _build_qkv(full_qk, mesh, p, k_eq_v=True)
    dst_kv = _build_qkv(torch.zeros_like(full_qk), mesh, p, k_eq_v=True)
    sd_kv = src_kv.state_dict()
    self.assertEqual(set(sd_kv), {"wqkv.weight"})
    self.assertEqual(sd_kv["wqkv.weight"].placements, p)
    _assert_eq(
        sd_kv["wqkv.weight"].full_tensor(), _interleaved(full_qk, k_eq_v=True)
    )
    hook_kv = dict(sd_kv)
    TpuPackedQKVLinear._merge_qkv_on_load(src_kv, hook_kv, "")  # pylint: disable=protected-access
    self.assertEqual(hook_kv["wqkv_packed.weight"].placements, p)
    dst_kv.load_state_dict(sd_kv)
    self.assertEqual(dst_kv.wqkv_packed.weight.placements, p)
    _assert_eq(dst_kv.wqkv_packed.weight.full_tensor(), full_qk)

  def test_dim0_and_mixed_sharding(self) -> None:
    """Save row shards as column shards when safe; keep mixed layouts compatible."""
    full_w = self._full_w()
    s0, s1 = _StridedShard(0, split_factor=2), _StridedShard(1, split_factor=2)
    for shape, in_p, exp_p in (
        ((4,), (Shard(0),), (Shard(1),)),
        ((2, 2), (Replicate(), Shard(0)), (Replicate(), Shard(1))),
        ((2, 2), (Shard(0), Shard(1)), (Replicate(), Shard(1))),
        ((2, 2), (s0, Shard(0)), (Replicate(), Replicate())),
        ((2, 2), (s1, Shard(1)), (s1, Shard(1))),
    ):
      with self.subTest(shape=shape, placements=in_p):
        mesh = init_device_mesh("cpu", shape)
        src = _build_qkv(full_w, mesh, in_p)
        dst = _build_qkv(torch.zeros_like(full_w), mesh, in_p)
        sd = src.state_dict()
        self.assertEqual(sd["wqkv.weight"].placements, exp_p)
        _assert_eq(sd["wqkv.weight"].full_tensor(), _interleaved(full_w))
        dst.load_state_dict(sd)
        _assert_eq(dst.wqkv_packed.weight.full_tensor(), full_w)

    mesh1d = init_device_mesh("cpu", (4,))
    full_b = torch.arange(TOTAL_ROWS, dtype=torch.float32)
    src_b = _build_qkv(
        full_w, mesh1d, (Shard(1),), bias_t=full_b, bias_p=(Shard(0),)
    )
    dst_b = _build_qkv(
        torch.zeros_like(full_w),
        mesh1d,
        (Shard(1),),
        bias_t=torch.zeros_like(full_b),
        bias_p=(Shard(0),),
    )
    sd_b = src_b.state_dict()
    self.assertEqual(sd_b["wqkv.weight"].placements, (Shard(1),))
    self.assertEqual(sd_b["wqkv.bias"].placements, (Replicate(),))
    dst_b.load_state_dict(sd_b)
    _assert_eq(dst_b.wqkv_packed.bias.full_tensor(), full_b)

    mesh2d = init_device_mesh("cpu", (2, 2))
    for q_p, kv_p in (
        ((Replicate(), Replicate()), (Replicate(), Shard(1))),
        ((Replicate(), Shard(1)), (Shard(0), Shard(1))),
    ):
      with self.subTest(q_p=q_p, kv_p=kv_p):
        mixed = {
            k: distribute_tensor(
                v.clone(), mesh2d, q_p if k == "wq.weight" else kv_p
            )
            for k, v in _slices(full_w).items()
        }
        TpuPackedQKVLinear._merge_qkv_on_load(src_b, mixed, "")  # pylint: disable=protected-access
        merged = mixed["wqkv_packed.weight"]
        self.assertEqual(merged.placements, (Replicate(), Shard(1)))
        _assert_eq(merged.full_tensor(), full_w)

  def test_row_sharded_cache_and_dcp_roundtrip(self) -> None:
    """A sharded checkpoint must load into the original row-sharded model."""
    mesh = init_device_mesh("cpu", (self.world_size,))
    full_w = self._full_w()
    src = _build_qkv(full_w, mesh, (Shard(0),))
    wrapper = ModelWrapper(src)
    cached = wrapper.cached_state_dict["wqkv.weight"]
    self.assertEqual(cached.placements, (Shard(1),))
    self.assertEqual(cached.to_local().numel(), full_w.numel() // self.world_size)
    with torch.no_grad():
      src.wqkv_packed.weight.to_local().add_(1)
    _assert_eq(wrapper.state_dict()["wqkv.weight"].full_tensor(), _interleaved(full_w + 1))
    box = [tempfile.mkdtemp(prefix="qkv_rows_") if dist.get_rank() == 0 else ""]
    dist.broadcast_object_list(box, src=0)
    try:
      dcp.save({"model": wrapper}, checkpoint_id=box[0])
      metadata = dcp.FileSystemReader(box[0]).read_metadata()
      chunks = metadata.state_dict_metadata["model.wqkv.weight"].chunks
      self.assertEqual(len(chunks), self.world_size)
      dst = _build_qkv(torch.zeros_like(full_w), mesh, (Shard(0),))
      dcp.load({"model": ModelWrapper(dst)}, checkpoint_id=box[0])
      self.assertEqual(dst.wqkv_packed.weight.placements, (Shard(0),))
      _assert_eq(dst.wqkv_packed.weight.full_tensor(), full_w + 1)
    finally:
      dist.barrier()
      if dist.get_rank() == 0:
        shutil.rmtree(box[0], ignore_errors=True)

  def test_dcp_roundtrip_and_legacy_replicated_load(self) -> None:
    """DCP writes sharded chunks and loads sharded and legacy checkpoints."""
    box = [tempfile.mkdtemp(prefix="qkv_ckpt_") if dist.get_rank() == 0 else ""]
    dist.broadcast_object_list(box, src=0)
    tmpdir = box[0]
    try:
      mesh, p = init_device_mesh("cpu", (2, 2)), (Replicate(), Shard(1))
      full_w = self._full_w(offset=3.0)
      sharded_dir = os.path.join(tmpdir, "sharded")
      dcp.save(
          {"model": ModelWrapper(_build_qkv(full_w, mesh, p))},
          checkpoint_id=sharded_dir,
      )
      dist.barrier()
      meta = dcp.FileSystemReader(sharded_dir).read_metadata()
      cols = sorted(
          int(c.sizes[1])
          for c in meta.state_dict_metadata["model.wqkv.weight"].chunks
      )
      self.assertEqual(cols, [DIM // 2, DIM // 2])

      legacy_dir = os.path.join(tmpdir, "legacy")
      legacy_sd = {
          k: distribute_tensor(v.clone(), mesh, (Replicate(), Replicate()))
          for k, v in _slices(full_w).items()
      }
      dcp.save({"model": legacy_sd}, checkpoint_id=legacy_dir)
      dist.barrier()
      for ckpt_dir in (sharded_dir, legacy_dir):
        with self.subTest(ckpt=os.path.basename(ckpt_dir)):
          dst = _build_qkv(torch.zeros_like(full_w), mesh, p)
          dcp.load({"model": ModelWrapper(dst)}, checkpoint_id=ckpt_dir)
          self.assertEqual(dst.wqkv_packed.weight.placements, p)
          _assert_eq(dst.wqkv_packed.weight.full_tensor(), full_w)
    finally:
      dist.barrier()
      if dist.get_rank() == 0:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
  unittest.main()
