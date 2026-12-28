# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The small parameter-gradient bucketing pass on a real scan backward.

The scanned body gathers four stacked weight shards with ``gather_slice``: a
large sharded matrix, a sharded norm, a replicated vector and a sharded
short-conv kernel, so its backward has three FSDP reduce-scatters and one
all-reduce per layer. A final norm outside the scan adds one more
reduce-scatter to the joint graph. Gradient outputs carry GraphTrainer's
``parameter_gradient_fqns`` tag, as on the real joint graph.
"""

from absl.testing import absltest
import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.experiments.graph_trainer.common_utils import (
    PARAMETER_GRADIENT_FQNS_META,
)
from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
)
from torchtitan.experiments.tpu.graph_trainer.passes.bucket_reduce_scatters import (
    apply_scan_reduce_scatter_bucketing_pass,
)
from torchtitan.experiments.tpu.graph_trainer.passes.bucket_small_param_grads import (
    apply_small_param_grad_bucketing_pass,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    ScanFSDPSpec,
    gather_slice,
)
from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
    scan_with_remat_policy,
)

_AR = torch.ops._c10d_functional.all_reduce.default
_RS = torch.ops._c10d_functional.reduce_scatter_tensor.default
_SCAN = torch.ops.higher_order.scan
LAYERS = 3
# Gradient output order of ``trace_scan_step``'s step.
FQNS = (
    "layers.a",
    "layers.norm",
    "layers.gate_bias",
    "layers.conv",
    "norm.weight",
)


def trace_scan_step(dtype=torch.float32, dim=32, reduce_dtype=None):
  """The traced step, its inputs, and its backward scan node and body.

  Unreduced inputs per layer, in ``dtype`` at ``dim`` 32 / float32: ``a``
  [32, 32] (4 KiB), ``norm`` [32] and ``gate_bias`` [32] (128 B), ``conv``
  [32, 1, 4] (512 B); the final norm [32] (128 B) is outside the scan.
  """
  pg = dist.group.WORLD

  def spec(sharded):
    return ScanFSDPSpec(
        group_name=pg.group_name,
        group=pg,
        param_dtype=None,
        reduce_dtype=reduce_dtype,
        sharded=sharded,
    )

  shards = {
      "a": ((dim // 2, dim), spec(True)),
      "norm": ((dim // 2,), spec(True)),
      "gate_bias": ((dim,), spec(False)),
      "conv": ((dim // 2, 1, 4), spec(True)),
  }

  def body(c, ws):
    a, n, r, k = (gather_slice(ws[name], s) for name, (_, s) in shards.items())
    y = torch.tanh(c @ a) * n + r + c * k.reshape(dim, 4).sum(-1)
    return y, c.new_zeros(())

  def step(h, ws, final_norm):
    out, _ = scan_with_remat_policy(body, h, ws, frozenset())
    out = out * gather_slice(final_norm, spec(True))
    return torch.autograd.grad(
        out.square().sum(), (*ws.values(), final_norm)
    )

  torch._dynamo.reset()
  torch.manual_seed(dist.get_rank())
  h = torch.randn(4, dim, dtype=dtype)
  ws = {
      name: torch.randn(LAYERS, *shape, dtype=dtype, requires_grad=True)
      for name, (shape, _) in shards.items()
  }
  final_norm = torch.randn(dim // 2, dtype=dtype, requires_grad=True)
  traced = minimal_fx_tracer(step)(h, ws, final_norm)
  gm = traced.gm
  # GraphTrainer tags each gradient's producer with its parameter's FQN.
  (out,) = gm.graph.find_nodes(op="output")
  for node, fqn in zip(out.args[0], FQNS, strict=True):
    node.meta.setdefault("custom", {})[PARAMETER_GRADIENT_FQNS_META] = (fqn,)
  (scan,) = [
      n
      for n in gm.graph.find_nodes(op="call_function", target=_SCAN)
      if n.meta.get("autograd_backward")
  ]
  return traced, (h, ws, final_norm), scan, getattr(gm, scan.args[0].target)


def calls(gm, target):
  return gm.graph.find_nodes(op="call_function", target=target)


class BucketSmallParamGradsScanTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
    self.addCleanup(dist.destroy_process_group)

  def test_small_reductions_leave_the_scan_body(self):
    traced, _, scan, body = trace_scan_step()
    self.assertLen(calls(body, _RS), 3)
    self.assertLen(calls(body, _AR), 1)
    self.assertLen(calls(traced.gm, _RS), 1)
    # a's 4 KiB input stays; the norms, the bias and the conv kernel go.
    apply_small_param_grad_bucketing_pass(traced.gm, max_input_bytes=1024)
    (rs,) = calls(body, _RS)
    self.assertEqual(tuple(rs.args[0].meta["val"].shape), (32, 32))
    self.assertEmpty(calls(body, _AR))
    # One bucket in the joint graph, after the backward scan.
    self.assertEmpty(calls(traced.gm, _RS))
    (bucket,) = calls(traced.gm, _AR)
    pos = {n: i for i, n in enumerate(traced.gm.graph.nodes)}
    self.assertGreater(pos[bucket], pos[scan])
    # The scan now stacks the unreduced gradients of all layers.
    shapes = [tuple(v.shape) for v in scan.meta["val"]]
    self.assertEqual(
        shapes, [(4, 32), (LAYERS, 16, 32), (LAYERS, 32), (LAYERS, 32),
                 (LAYERS, 32, 1, 4)]
    )

  def test_gradient_outputs_keep_their_shapes(self):
    traced, _, _, _ = trace_scan_step()
    (out,) = traced.gm.graph.find_nodes(op="output")
    before = [tuple(n.meta["val"].shape) for n in out.args[0]]
    apply_small_param_grad_bucketing_pass(traced.gm, max_input_bytes=1024)
    (out,) = traced.gm.graph.find_nodes(op="output")
    self.assertEqual([tuple(n.meta["val"].shape) for n in out.args[0]], before)

  def test_reduce_scatters_take_this_ranks_chunk_of_every_layer(self):
    traced, _, _, _ = trace_scan_step()
    apply_small_param_grad_bucketing_pass(traced.gm, max_input_bytes=1024)
    selects = calls(traced.gm, torch.ops.aten.select.int)
    # The stacked norm and conv kernel select on dim 1 ([layers, group, k]),
    # the final norm on dim 0; the replicated bias keeps the whole sum.
    self.assertCountEqual(
        [(tuple(s.args[0].meta["val"].shape), s.args[1:]) for s in selects],
        [((LAYERS, 2, 16), (1, 0)), ((LAYERS, 2, 64), (1, 0)),
         ((2, 16), (0, 0))],
    )

  def test_scan_reduce_scatter_bucketing_takes_what_is_left(self):
    traced, _, _, body = trace_scan_step(dim=64)
    # a (16 KiB) stays for scan bucketing with the conv kernel (1 KiB).
    apply_small_param_grad_bucketing_pass(traced.gm, max_input_bytes=512)
    self.assertLen(calls(body, _RS), 2)
    apply_scan_reduce_scatter_bucketing_pass(
        traced.gm, max_input_bytes=1 << 30
    )
    self.assertLen(calls(body, _RS), 1)
    self.assertEmpty(calls(body, _AR))

  def test_body_ops_after_the_wait_are_replayed_on_the_stack(self):
    # Reducing in float32 makes the body cast each reduced float64 gradient
    # back; the bucket reduces in float32 and replays the cast per stack.
    traced, _, scan, body = trace_scan_step(
        torch.float64, reduce_dtype=torch.float32
    )
    apply_small_param_grad_bucketing_pass(traced.gm, max_input_bytes=1024)
    (bucket,) = calls(traced.gm, _AR)
    self.assertEqual(bucket.meta["val"].dtype, torch.float32)
    self.assertEqual(scan.meta["val"][2].dtype, torch.float32)
    casts = [
        tuple(n.meta["val"].shape)
        for n in calls(traced.gm, torch.ops.aten._to_copy.default)
        if n.kwargs.get("dtype") is torch.float64
    ]
    self.assertContainsSubset(
        [(LAYERS, 32), (LAYERS, 16), (LAYERS, 16, 1, 4)], casts
    )

  def test_untagged_and_activation_results_stay_in_the_body(self):
    traced, _, scan, body = trace_scan_step()
    (out,) = traced.gm.graph.find_nodes(op="output")
    # The bias gradient loses its tag.
    del out.args[0][2].meta["custom"][PARAMETER_GRADIENT_FQNS_META]
    # The body reads the norm's reduced gradient (an activation, not just a
    # gradient output).
    (body_out,) = body.graph.find_nodes(op="output")
    norm_wait = body_out.args[0][2]
    with body.graph.inserting_before(body_out):
      body.graph.call_function(torch.ops.aten.neg.default, (norm_wait,))
    apply_small_param_grad_bucketing_pass(traced.gm, max_input_bytes=1024)
    # Only the conv kernel left the body.
    self.assertLen(calls(body, _RS), 2)
    self.assertLen(calls(body, _AR), 1)
    self.assertEqual(tuple(scan.meta["val"][4].shape), (LAYERS, 32, 1, 4))

  def test_without_the_module_scan_bodies_are_left_alone(self):
    from torchtitan.experiments.tpu.graph_trainer.passes.bucket_small_param_grads import (
        bucket_small_param_grads,
    )

    traced, _, _, body = trace_scan_step()
    bucket_small_param_grads(traced.gm.graph, 1024)
    self.assertLen(calls(body, _RS), 3)
    self.assertLen(calls(body, _AR), 1)


if __name__ == "__main__":
  absltest.main()
