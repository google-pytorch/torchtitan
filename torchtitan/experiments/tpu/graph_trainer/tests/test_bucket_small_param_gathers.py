# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for ``bucket_small_param_gathers`` (two gloo ranks)."""

import os
import socket
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives  # noqa: F401  (registers the ops)
import torch.multiprocessing as mp
from torch.fx.experimental.proxy_tensor import make_fx

from torchtitan.experiments.tpu.graph_trainer.passes import (
  bucket_small_param_gathers as bucket_lib,
)

_WORLD = 2


def _free_port() -> int:
  with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    return s.getsockname()[1]


def _step(group_name: str):
  def fn(q, k, conv, big, x):
    def gather(shard):
      out = torch.ops._c10d_functional.all_gather_into_tensor.default(
        shard.to(torch.bfloat16), _WORLD, group_name
      )
      return torch.ops._c10d_functional.wait_tensor.default(out)

    q_full, k_full = gather(q), gather(k)
    conv_full, big_full = gather(conv), gather(big)
    y = x @ q_full.t() + x @ k_full.t()
    return y.sum() + conv_full.float().sum() * 3 + (x @ big_full.t()).sum()

  return fn


def _tag(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
  """Give the gathers module FQNs: q/k/conv in layer 0, big in layer 1."""
  launches = [
    n
    for n in gm.graph.nodes
    if n.target == torch.ops._c10d_functional.all_gather_into_tensor.default
  ]
  fqns = ["layers.0.q", "layers.0.k", "layers.0.conv", "layers.1.big"]
  for node, fqn in zip(launches, fqns, strict=True):
    for n in (node, next(iter(node.users))):
      n.meta.setdefault("custom", {})["module_fqn"] = fqn
  return launches


def _count_gathers(gm: torch.fx.GraphModule) -> int:
  return sum(
    n.target == torch.ops._c10d_functional.all_gather_into_tensor.default
    for n in gm.graph.nodes
  )


def _worker(rank: int, port: int, result_dir: str) -> None:
  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = str(port)
  dist.init_process_group("gloo", rank=rank, world_size=_WORLD)
  try:
    group_name = dist.group.WORLD.group_name
    torch.manual_seed(1234 + rank)  # per-rank shards differ
    q = torch.randn(4, 64)
    k = torch.randn(4, 64)
    conv = torch.randn(3, 1, 4)  # 12 elements: exercises the padding
    big = torch.randn(64, 64)
    x = torch.randn(5, 64, dtype=torch.bfloat16)
    inputs = (q, k, conv, big, x)
    fn = _step(group_name)
    gm = make_fx(fn, tracing_mode="fake")(*inputs)
    _tag(gm)
    expected = gm(*inputs)
    # Shards of 4x64 bf16 = 512 B qualify; big (64x64 bf16 = 8 KiB) does not.
    bucket_lib.bucket_small_param_gathers(gm, max_shard_bytes=1024)
    got = gm(*inputs)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    with open(os.path.join(result_dir, f"r{rank}"), "w") as f:
      f.write(f"{_count_gathers(gm)}\n")
  finally:
    dist.destroy_process_group()


class BucketSmallParamGathersTest(unittest.TestCase):
  def test_merges_small_gathers_per_layer_and_preserves_values(self):
    with tempfile.TemporaryDirectory() as d:
      mp.spawn(_worker, args=(_free_port(), d), nprocs=_WORLD, join=True)
      for rank in range(_WORLD):
        with open(os.path.join(d, f"r{rank}")) as f:
          # q, k, conv -> one bucket; big stays alone.
          self.assertEqual(int(f.read()), 2)

  def test_separates_forward_and_backward_copies(self):
    group_name = "fake_group"
    fn = _step(group_name)
    inputs = (
      torch.randn(4, 64),
      torch.randn(4, 64),
      torch.randn(3, 1, 4),
      torch.randn(64, 64),
      torch.randn(5, 64, dtype=torch.bfloat16),
    )
    gm = make_fx(fn, tracing_mode="fake")(*inputs)
    launches = _tag(gm)
    # Mark k's gather as a backward (recomputed) copy: q and conv still merge,
    # k does not join them.
    launches[1].meta["autograd_backward"] = True
    bucket_lib.bucket_small_param_gathers(gm, max_shard_bytes=1024)
    self.assertEqual(_count_gathers(gm), 3)
    merged = [n for n in gm.graph.nodes if n.name.startswith("bucket_ag_")]
    self.assertEqual(len(merged), 1)
    val = merged[0].meta["val"]
    # q (256) + conv padded (1024): 1280 elements -> [2, 1024] per rank.
    self.assertEqual(tuple(val.shape), (2 * _WORLD, 1024))
    self.assertEqual(merged[0].meta["custom"]["module_fqn"], "layers.0.q")

  def test_disabled_is_noop(self):
    fn = _step("fake_group")
    inputs = (
      torch.randn(4, 64),
      torch.randn(4, 64),
      torch.randn(3, 1, 4),
      torch.randn(64, 64),
      torch.randn(5, 64, dtype=torch.bfloat16),
    )
    gm = make_fx(fn, tracing_mode="fake")(*inputs)
    _tag(gm)
    bucket_lib.bucket_small_param_gathers(gm, max_shard_bytes=0)
    self.assertEqual(_count_gathers(gm), 4)


if __name__ == "__main__":
  unittest.main()
