# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The small parameter-gradient bucketing pass on hand-built backward graphs.

Each graph mimics SimpleFSDP's backward: per layer, a sharded norm whose
gradient is reduce-scattered, a replicated gate whose gradient is all-reduced
and a large sharded weight, each ending in a tagged gradient output.
"""

from unittest import mock

from absl.testing import absltest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from torchtitan.experiments.graph_trainer.common_utils import (
    PARAMETER_GRADIENT_FQNS_META,
)
from torchtitan.experiments.tpu.graph_trainer.collectives import (
    chain_boundary,
    classify_fsdp_roles,
    collect_collective_chains,
)
from torchtitan.experiments.tpu.graph_trainer.graph_split import (
    split_backward_graph_by_layer,
)
from torchtitan.experiments.tpu.graph_trainer.passes.bucket_small_param_grads import (
    apply_small_param_grad_bucketing_pass,
    bucket_small_param_grads,
)

_AR = torch.ops._c10d_functional.all_reduce.default
_RS = torch.ops._c10d_functional.reduce_scatter_tensor.default
_WAIT = torch.ops._c10d_functional.wait_tensor.default
_GROUP = 2
_GROUP_NAME = "world"


def _params(dim):
  """Name -> (unreduced gradient shape, reduction kind)."""
  return {
      "attention_norm.weight": ((dim,), "rs"),
      "moe.shared_experts.gate.weight": ((1, dim), "ar"),
      "attention.wq.weight": ((128, dim), "rs"),
  }


def build_backward(
    *,
    dim=16,
    layers=2,
    dtype=torch.float32,
    group_name=_GROUP_NAME,
    fake=True,
):
  """A joint-graph backward and its placeholders, in backward layer order."""
  graph = torch.fx.Graph()
  outputs, placeholders = [], []
  mode = FakeTensorMode() if fake else None

  def val(shape, dt=dtype):
    if mode is None:
      return torch.empty(shape, dtype=dt)
    with mode:
      return torch.empty(shape, dtype=dt)

  for layer in reversed(range(layers)):
    for name, (shape, kind) in _params(dim).items():
      fqn = f"layers.{layer}.{name}"
      custom = {"module_fqn": fqn.rsplit(".", 1)[0]}
      x = graph.placeholder(fqn.replace(".", "_"))
      x.meta["val"] = val(shape)
      placeholders.append(x)
      dw = graph.call_function(torch.ops.aten.mul.Tensor, (x, 2.0))
      dw.meta.update(val=val(shape), autograd_backward=True, custom=custom)
      if kind == "rs":
        out_shape = (shape[0] // _GROUP, *shape[1:])
        c = graph.call_function(_RS, (dw, "sum", _GROUP, group_name))
      else:
        out_shape = shape
        c = graph.call_function(_AR, (dw, "sum", group_name))
      c.meta.update(
          val=val(out_shape), autograd_backward=True, custom=dict(custom)
      )
      wait = graph.call_function(_WAIT, (c,))
      wait.meta.update(
          val=val(out_shape), autograd_backward=True, custom=dict(custom)
      )
      grad = graph.call_function(
          torch.ops.aten._to_copy.default, (wait,), {"dtype": torch.float64}
      )
      grad.meta.update(
          val=val(out_shape, torch.float64),
          autograd_backward=True,
          custom={**custom, PARAMETER_GRADIENT_FQNS_META: (fqn,)},
      )
      outputs.append(grad)
  graph.output(tuple(outputs))
  return torch.fx.GraphModule({}, graph), placeholders


def _calls(gm, target):
  return gm.graph.find_nodes(op="call_function", target=target)


def _patched_group(rank=1):
  """Make this process rank ``rank`` of a two-rank ``world`` group."""
  return [
      mock.patch(
          "torch.distributed.distributed_c10d._resolve_process_group",
          return_value=mock.sentinel.group,
      ),
      mock.patch("torch.distributed.get_world_size", return_value=_GROUP),
      mock.patch("torch.distributed.get_rank", return_value=rank),
  ]


class BucketSmallParamGradsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    for patch in _patched_group():
      patch.start()
      self.addCleanup(patch.stop)

  def test_small_reductions_become_one_all_reduce(self):
    gm, _ = build_backward()
    self.assertLen(_calls(gm, _RS), 4)
    self.assertLen(_calls(gm, _AR), 2)
    # Norms (64 B) and gates (64 B) fit; wq (8 KiB) does not.
    apply_small_param_grad_bucketing_pass(gm, max_input_bytes=1024)
    (bucket,) = _calls(gm, _AR)
    rs = _calls(gm, _RS)
    self.assertLen(rs, 2)
    self.assertTrue(all(r.args[0].meta["val"].shape[0] == 128 for r in rs))
    self.assertEqual(bucket.args[1:], ("sum", _GROUP_NAME))

  def test_bucket_runs_after_the_last_small_gradient(self):
    gm, _ = build_backward()
    apply_small_param_grad_bucketing_pass(gm, max_input_bytes=1024)
    pos = {n: i for i, n in enumerate(gm.graph.nodes)}
    (bucket,) = _calls(gm, _AR)
    # The last small gradient is layer 0's gate; layer 0's wq comes later.
    small_inputs = [
        n
        for n in _calls(gm, torch.ops.aten.mul.Tensor)
        if n.meta["val"].numel() <= 16
    ]
    self.assertGreater(pos[bucket], max(pos[n] for n in small_inputs))
    large_rs = _calls(gm, _RS)
    self.assertLess(pos[large_rs[0]], pos[bucket])
    gm.graph.lint()

  def test_parts_start_on_a_row_and_bucket_is_whole_tiles(self):
    gm, _ = build_backward()
    apply_small_param_grad_bucketing_pass(gm, max_input_bytes=1024)
    (bucket,) = _calls(gm, _AR)
    rows, row = bucket.meta["val"].shape
    self.assertEqual(row, 1024)
    self.assertEqual(rows % 8, 0)  # [8, 1024] f32 tiles.
    slices = _calls(gm, torch.ops.aten.slice.Tensor)
    self.assertLen(slices, 4)
    self.assertTrue(all(s.args[2] % 1024 == 0 for s in slices))

  def test_reduce_scatter_takes_this_ranks_chunk(self):
    gm, _ = build_backward()
    apply_small_param_grad_bucketing_pass(gm, max_input_bytes=1024)
    selects = _calls(gm, torch.ops.aten.select.int)
    self.assertLen(selects, 2)  # One per norm; gates keep the whole sum.
    for select in selects:
      self.assertEqual(select.args[1:], (0, 1))
      self.assertEqual(tuple(select.args[0].meta["val"].shape), (_GROUP, 8))

  def test_new_nodes_belong_to_no_layer(self):
    gm, _ = build_backward()
    before = set(gm.graph.nodes)
    apply_small_param_grad_bucketing_pass(gm, max_input_bytes=1024)
    new = [n for n in gm.graph.nodes if n not in before]
    self.assertNotEmpty(new)
    for node in new:
      self.assertTrue(node.meta["autograd_backward"])
      self.assertNotIn("module_fqn", node.meta.get("custom", {}))

  def test_bucket_is_one_gradient_reduction_chain(self):
    # GraphSplitter must see the bucket, with its slices, views and the old
    # casts, as one gradient reduction read only by outputs.
    gm, _ = build_backward()
    apply_small_param_grad_bucketing_pass(gm, max_input_bytes=1024)
    chains = collect_collective_chains(gm)
    (bucket,) = _calls(gm, _AR)
    roles = classify_fsdp_roles(chains)
    self.assertEqual(roles[bucket], "rs")
    inputs, users = chain_boundary(chains[bucket])
    self.assertTrue(all(u.op == "output" for u in users))
    self.assertEqual([n.target for n in inputs], [torch.ops.aten.cat.default])

  def test_graph_splitter_puts_the_bucket_with_the_last_layer(self):
    for pipeline in (False, True):
      with self.subTest(pipeline=pipeline):
        gm, _ = build_backward(layers=3)
        apply_small_param_grad_bucketing_pass(gm, max_input_bytes=1024)
        split = split_backward_graph_by_layer(
            gm,
            n_layers=3,
            pipeline_collectives=pipeline,
            pipeline_kinds=("rs",),
        )
        (bucket,) = [n for n in split.partition_map if n.target is _AR]
        # Backward runs layer 0 last; its compute owns the bucket.
        self.assertEqual(
            split.partition_map[bucket], split.layer_to_partition[0]
        )

  def test_one_bucket_per_dtype_and_group(self):
    gm, _ = build_backward()
    other, _ = build_backward(group_name="other", dtype=torch.bfloat16)
    done = bucket_small_param_grads(gm.graph, 1024)
    self.assertEqual(list(done), [("sum", _GROUP_NAME, torch.float32)])
    done = bucket_small_param_grads(other.graph, 1024)
    self.assertEqual(list(done), [("sum", "other", torch.bfloat16)])

  def test_forward_activation_and_untagged_reductions_stay(self):
    gm, _ = build_backward(layers=1)
    rs, _ = _calls(gm, _RS)  # The norm's reduce-scatter.
    (ar,) = _calls(gm, _AR)
    # Forward: no autograd_backward.
    rs.meta["autograd_backward"] = False
    # Activation: other compute reads the result.
    (ar_wait,) = ar.users
    x = gm.graph.find_nodes(op="placeholder")[0]
    with gm.graph.inserting_after(ar_wait):
      gm.graph.call_function(torch.ops.aten.add.Tensor, (ar_wait, x))
    # wq is over the threshold, so nothing is left to defer.
    self.assertEqual(bucket_small_param_grads(gm.graph, 1024), {})

  def test_untagged_gradient_stays(self):
    gm, _ = build_backward(layers=1)
    for node in gm.graph.nodes:
      node.meta.get("custom", {}).pop(PARAMETER_GRADIENT_FQNS_META, None)
    self.assertEqual(bucket_small_param_grads(gm.graph, 1 << 30), {})

  def test_rejects_nonpositive_threshold(self):
    gm, _ = build_backward()
    with self.assertRaisesRegex(ValueError, "positive"):
      bucket_small_param_grads(gm.graph, 0)


if __name__ == "__main__":
  absltest.main()
