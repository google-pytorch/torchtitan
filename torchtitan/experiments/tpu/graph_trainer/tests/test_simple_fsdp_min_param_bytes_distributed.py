# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Distributed parity, collective elimination, and DCP round-trip tests for
SimpleFSDP small-parameter replication (``min_param_bytes``).
"""

import copy
import os
import socket
import tempfile

from absl.testing import absltest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_state_dict,
    set_state_dict,
)
from torch.distributed.tensor import DTensor, Replicate, Shard, init_device_mesh
import torch.multiprocessing as mp
from torch import nn

from torchtitan.experiments.graph_trainer.common_utils import (
    PARAMETER_GRADIENT_FQNS_META,
)
from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
    run_traced,
)
from torchtitan.experiments.graph_trainer.simple_fsdp import (
    data_parallel,
    disable_active_parametrization,
)
from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
    LayerStackHolder,
)
from torchtitan.experiments.tpu.graph_trainer.passes.bucket_small_param_grads import (
    apply_small_param_grad_bucketing_pass,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    ScanFSDPSpec,
    gather_slice,
    plan_stacked_gathers,
)
from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
    scan_with_remat_policy,
)

_AG = torch.ops._c10d_functional.all_gather_into_tensor.default
_AR = torch.ops._c10d_functional.all_reduce.default
_RS = torch.ops._c10d_functional.reduce_scatter_tensor.default
_SCAN = torch.ops.higher_order.scan


class _SmallModel(nn.Module):

  def __init__(self, dim: int = 16, hidden: int = 32):
    super().__init__()
    # 16 * 8 B = 128 B in float64 (small)
    self.norm = nn.Parameter(torch.ones(dim, dtype=torch.float64))
    # 32 * 16 * 8 B = 4096 B in float64 (large)
    self.w1 = nn.Linear(dim, hidden, bias=False, dtype=torch.float64)
    self.w2 = nn.Linear(hidden, dim, bias=False, dtype=torch.float64)

  def forward(self, x):
    return self.w2(torch.tanh(self.w1(x * self.norm)))


def _full(t: torch.Tensor) -> torch.Tensor:
  return t.full_tensor() if isinstance(t, DTensor) else t


def _run_parity_and_collectives(rank: int, port: int):
  os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
  dist.init_process_group("gloo", rank=rank, world_size=2)
  try:
    mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("fsdp",))
    torch.manual_seed(42)
    ref = _SmallModel()

    m_shard = data_parallel(copy.deepcopy(ref), mesh, "fully_shard")
    m_repl = data_parallel(
        copy.deepcopy(ref), mesh, "fully_shard", min_param_bytes=512
    )
    assert m_shard._parameters["norm"].placements == (Shard(0),)
    assert m_repl._parameters["norm"].placements == (Replicate(),)
    assert m_repl.w1._parameters["weight"].placements == (Shard(0),)

    opt_shard = torch.optim.AdamW(m_shard.parameters(), lr=1e-2)
    opt_repl = torch.optim.AdamW(m_repl.parameters(), lr=1e-2)

    for step in range(3):
      torch.manual_seed(100 + step * 10 + rank)
      x = torch.randn(4, 16, dtype=torch.float64)
      loss_s = m_shard(x).square().mean()
      loss_r = m_repl(x).square().mean()
      assert torch.equal(loss_s, loss_r), (step, loss_s, loss_r)
      opt_shard.zero_grad()
      opt_repl.zero_grad()
      loss_s.backward()
      loss_r.backward()
      opt_shard.step()
      opt_repl.step()

    with disable_active_parametrization():
      for (n, ps), (_, pr) in zip(
          m_shard.named_parameters(), m_repl.named_parameters(), strict=True
      ):
        assert torch.allclose(
            _full(ps), _full(pr), rtol=1e-12, atol=1e-12
        ), (n, (_full(ps) - _full(pr)).abs().max())

    # Verify traced collectives inside a scan body: replicating norm removes
    # its forward all-gather and switches its backward from RS to AR.
    def _trace_scan(min_param_bytes: int):
      holder = LayerStackHolder()
      torch.manual_seed(7)
      holder.register_parameter(
          "norm", nn.Parameter(torch.randn(3, 16, dtype=torch.float64))
      )
      holder.register_parameter(
          "w", nn.Parameter(torch.randn(3, 16, 16, dtype=torch.float64))
      )
      holder.flatten_for(2, min_param_bytes=min_param_bytes)
      shard_dim = holder.plan_shard_dims(2, min_param_bytes=min_param_bytes)
      data_parallel(
          holder,
          mesh,
          "fully_shard",
          shard_dim=shard_dim,
          min_param_bytes=min_param_bytes,
      )
      plan = plan_stacked_gathers(holder)
      xs = {
          k: p.to_local().detach().requires_grad_(True)
          for k, p in holder._parameters.items()
      }

      def body(c, slices):
        n = gather_slice(slices["norm"], plan["norm"])
        w = gather_slice(slices["w"], plan["w"])
        return torch.tanh(c @ w) * n, c.new_zeros(())

      def step_fn(h, s):
        out, _ = scan_with_remat_policy(body, h, s, frozenset())
        return torch.autograd.grad(out.square().sum(), (h, *s.values()))

      torch._dynamo.reset()
      h = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
      traced = minimal_fx_tracer(step_fn)(h, xs)
      scans = traced.gm.graph.find_nodes(op="call_function", target=_SCAN)
      fwd = [s for s in scans if not s.meta.get("autograd_backward")][0]
      bwd = [s for s in scans if s.meta.get("autograd_backward")][0]
      fwd_body = getattr(traced.gm, fwd.args[0].target)
      bwd_body = getattr(traced.gm, bwd.args[0].target)
      return (
          len(fwd_body.graph.find_nodes(op="call_function", target=_AG)),
          len(bwd_body.graph.find_nodes(op="call_function", target=_RS)),
          len(bwd_body.graph.find_nodes(op="call_function", target=_AR)),
      )

    # Without threshold: 2 forward AGs (norm + w), 2 backward RSs, 0 ARs.
    assert _trace_scan(0) == (2, 2, 0), _trace_scan(0)
    # With threshold 512 B: norm (128 B/layer) is replicated -> 1 forward AG,
    # 1 backward RS (w), 1 backward AR (norm).
    assert _trace_scan(512) == (1, 1, 1), _trace_scan(512)
  finally:
    dist.destroy_process_group()


def _run_dcp_roundtrip(rank: int, port: int, ckpt_dir: str):
  os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
  dist.init_process_group("gloo", rank=rank, world_size=2)
  try:
    mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("fsdp",))

    def _make(min_bytes: int, seed: int):
      torch.manual_seed(seed)
      m = data_parallel(
          _SmallModel(), mesh, "fully_shard", min_param_bytes=min_bytes
      )
      opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
      return m, opt

    def _step(m, opt, step_idx: int):
      torch.manual_seed(200 + step_idx * 10 + rank)
      x = torch.randn(4, 16, dtype=torch.float64)
      loss = m(x).square().mean()
      opt.zero_grad()
      loss.backward()
      opt.step()
      return loss

    # Save from replicated (min_param_bytes=512), reload into both replicated
    # and sharded (min_param_bytes=0), then reverse.
    for save_min, load_mins in ((512, (512, 0)), (0, (512,))):
      src, src_opt = _make(save_min, seed=11)
      _step(src, src_opt, 0)
      _step(src, src_opt, 1)

      sub = os.path.join(ckpt_dir, f"save_{save_min}")
      with disable_active_parametrization():
        msd, osd = get_state_dict(src, src_opt)
        dcp.save({"model": msd, "optim": osd}, checkpoint_id=sub)

      # Reference next step on the source model.
      src_loss = _step(src, src_opt, 2)

      for load_min in load_mins:
        dst, dst_opt = _make(load_min, seed=99)
        with disable_active_parametrization():
          msd, osd = get_state_dict(dst, dst_opt)
          dcp.load({"model": msd, "optim": osd}, checkpoint_id=sub)
          set_state_dict(dst, dst_opt, model_state_dict=msd, optim_state_dict=osd)

        dst_loss = _step(dst, dst_opt, 2)
        assert torch.allclose(src_loss, dst_loss, rtol=1e-12, atol=1e-12), (
            save_min,
            load_min,
            src_loss,
            dst_loss,
        )
        with disable_active_parametrization():
          for (n, ps), (_, pd) in zip(
              src.named_parameters(), dst.named_parameters(), strict=True
          ):
            assert torch.allclose(
                _full(ps), _full(pd), rtol=1e-12, atol=1e-12
            ), (save_min, load_min, n)
  finally:
    dist.destroy_process_group()


def _run_scan_with_small_grad_bucketing(rank: int, port: int):
  """Verify fsdp_min_param_bytes + small_param_grad_bucketing compose on scan.

  Tiny stacked params (norm, bias) stay replicated (0 forward AGs, backward AR),
  and apply_small_param_grad_bucketing_pass hoists both out of the scan body and
  buckets them with an unstacked final norm into one end-of-backward all-reduce
  while keeping float64 gradients bit-identical.
  """
  os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
  dist.init_process_group("gloo", rank=rank, world_size=2)
  try:
    mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("fsdp",))
    pg = mesh.get_group("fsdp")
    holder = LayerStackHolder()
    torch.manual_seed(17)
    # 16 * 8 B = 128 B/layer (small -> replicated); w is 2048 B/layer (sharded).
    holder.register_parameter(
        "norm", nn.Parameter(torch.randn(3, 16, dtype=torch.float64))
    )
    holder.register_parameter(
        "bias", nn.Parameter(torch.randn(3, 16, dtype=torch.float64))
    )
    holder.register_parameter(
        "w", nn.Parameter(torch.randn(3, 16, 16, dtype=torch.float64))
    )
    holder.flatten_for(2, min_param_bytes=512)
    shard_dim = holder.plan_shard_dims(2, min_param_bytes=512)
    data_parallel(
        holder,
        mesh,
        "fully_shard",
        shard_dim=shard_dim,
        min_param_bytes=512,
    )
    plan = plan_stacked_gathers(holder)
    assert not plan["norm"].sharded
    assert not plan["bias"].sharded
    assert plan["w"].sharded

    xs = {
        k: p.to_local().detach().requires_grad_(True)
        for k, p in holder._parameters.items()
    }
    outer_spec = ScanFSDPSpec(
        group_name=pg.group_name,
        group=pg,
        param_dtype=None,
        reduce_dtype=None,
        sharded=False,
    )

    def body(c, slices):
      n = gather_slice(slices["norm"], plan["norm"])
      b = gather_slice(slices["bias"], plan["bias"])
      w = gather_slice(slices["w"], plan["w"])
      return torch.tanh(c @ w) * n + b, c.new_zeros(())

    def step_fn(h, s, final_norm):
      out, _ = scan_with_remat_policy(body, h, s, frozenset())
      out = out * gather_slice(final_norm, outer_spec)
      return torch.autograd.grad(
          out.square().sum(), (*s.values(), final_norm)
      )

    torch._dynamo.reset()
    torch.manual_seed(300 + rank)
    h = torch.randn(4, 16, dtype=torch.float64)
    final_norm = torch.randn(16, dtype=torch.float64, requires_grad=True)
    traced = minimal_fx_tracer(step_fn)(h, xs, final_norm)

    fqns = ("layers.norm", "layers.bias", "layers.w", "norm.weight")
    (out_node,) = traced.gm.graph.find_nodes(op="output")
    for node, fqn in zip(out_node.args[0], fqns, strict=True):
      node.meta.setdefault("custom", {})[PARAMETER_GRADIENT_FQNS_META] = (fqn,)

    scans = traced.gm.graph.find_nodes(op="call_function", target=_SCAN)
    fwd = [s for s in scans if not s.meta.get("autograd_backward")][0]
    bwd = [s for s in scans if s.meta.get("autograd_backward")][0]
    fwd_body = getattr(traced.gm, fwd.args[0].target)
    bwd_body = getattr(traced.gm, bwd.args[0].target)

    # Before bucketing: 1 forward AG (w only), 1 bwd RS (w), 2 bwd ARs in scan
    # body (norm, bias), 1 top-level AR (final_norm), 0 top-level AGs.
    assert len(fwd_body.graph.find_nodes(op="call_function", target=_AG)) == 1
    assert len(traced.gm.graph.find_nodes(op="call_function", target=_AG)) == 0
    assert len(bwd_body.graph.find_nodes(op="call_function", target=_RS)) == 1
    assert len(bwd_body.graph.find_nodes(op="call_function", target=_AR)) == 2
    assert len(traced.gm.graph.find_nodes(op="call_function", target=_AR)) == 1

    before = run_traced(traced)(h, xs, final_norm)

    apply_small_param_grad_bucketing_pass(traced.gm, max_input_bytes=512)

    # After bucketing: 0 ARs left inside the scan body, 1 RS (w) left inside,
    # and 1 single top-level AR bucketing norm + bias + final_norm.
    assert len(bwd_body.graph.find_nodes(op="call_function", target=_AR)) == 0
    assert len(bwd_body.graph.find_nodes(op="call_function", target=_RS)) == 1
    assert len(traced.gm.graph.find_nodes(op="call_function", target=_AR)) == 1

    after = run_traced(traced)(h, xs, final_norm)
    for x, y in zip(before, after, strict=True):
      assert x.shape == y.shape, (x.shape, y.shape)
      assert torch.equal(x, y), (x - y).abs().max()
  finally:
    dist.destroy_process_group()


class SimpleFSDPMinParamBytesDistributedTest(absltest.TestCase):

  def _free_port(self) -> int:
    with socket.socket() as s:
      s.bind(("127.0.0.1", 0))
      return s.getsockname()[1]

  def test_parity_and_scan_collectives(self):
    mp.spawn(_run_parity_and_collectives, args=(self._free_port(),), nprocs=2)

  def test_dcp_checkpoint_and_optimizer_roundtrip(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      mp.spawn(
          _run_dcp_roundtrip, args=(self._free_port(), tmpdir), nprocs=2
      )

  def test_scan_min_param_bytes_with_small_grad_bucketing(self):
    mp.spawn(
        _run_scan_with_small_grad_bucketing,
        args=(self._free_port(),),
        nprocs=2,
    )


if __name__ == "__main__":
  absltest.main()
