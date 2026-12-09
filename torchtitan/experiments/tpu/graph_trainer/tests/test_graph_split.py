import itertools
import operator
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
from torch.distributed.device_mesh import DeviceMesh
from torch import nn
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.passes.split_module import split_module
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch.utils.checkpoint import CheckpointPolicy

from torchtitan.experiments.graph_trainer.common_utils import (
    _get_layer_id,
    _get_module_fqn,
    annotate_module_fqns,
)
from torchtitan.experiments.graph_trainer.cpu_offload import (
    _is_view,
    apply_cpu_offload_pass,
    tag_all_offloadable_activations,
)
from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
    run_traced,
)
from torchtitan.experiments.graph_trainer.memory_policy import (
    _full_memory_policy_pass,
)
from torchtitan.experiments.graph_trainer.selective_activation_remat import (
    selective_activation_remat_pass,
)
from torchtitan.experiments.graph_trainer.simple_fsdp import (
    data_parallel,
    MixedPrecisionPolicy,
    ReplicateComputation,
)
from torchtitan.experiments.tpu.graph_trainer import collectives as collectives_lib
from torchtitan.experiments.tpu.graph_trainer import graph_split as graph_split_lib

# Importing `scan_fsdp` installs `_movedim_reduce_scatter_tensor` on `funcol`,
# matching real `TpuGraphTrainer` runs.
import torchtitan.experiments.tpu.graph_trainer.scan_fsdp  # pylint: disable=unused-import
from torchtitan.experiments.tpu.graph_trainer import simple_fsdp as tpu_simple_fsdp
from torchtitan.experiments.tpu.graph_trainer.passes import (
    expert_all_gathers_under_splash as under_splash_lib,
)
from torchtitan.experiments.tpu.graph_trainer.graph_split import (
    split_backward_graph_by_layer,
    split_forward_graph_by_layer,
    split_forward_backward_graph,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    _optimization_barrier,
)
from torchtitan.experiments.tpu.graph_trainer import (
    tpu_memory_policy as tpu_memory_policy_lib,
)
from torchtitan.experiments.tpu.graph_trainer.tests.test_tpu_memory_policy import (
    _SplashCore,
    _STOCK_STYLE_SPLASH,
)
from torchtitan.experiments.tpu.graph_trainer.split_cpu_offload import (
    thread_host_offload_donors,
)


if not hasattr(torch.ops.tpu, "_all_gather_dim"):
  # CPU stand-ins with TorchTPU's schemas, so SimpleFSDP traces its dim-d
  # collectives off TPU.
  def _all_gather_dim(
      shard: torch.Tensor, dim: int, group_size: int, group_name: str
  ) -> torch.Tensor:
    return torch.cat([shard] * group_size, dim)

  def _reduce_scatter_dim(
      grad: torch.Tensor,
      reduce_op: str,
      dim: int,
      group_size: int,
      group_name: str,
  ) -> torch.Tensor:
    return grad.chunk(group_size, dim)[0].clone()

  for _impl in (_all_gather_dim, _reduce_scatter_dim):
    torch.library.custom_op(
        f"tpu::{_impl.__name__}", mutates_args=()
    )(_impl).register_fake(_impl)

if not hasattr(torch.ops.test_graph_split, "splash_attn_bwd"):

  @torch.library.custom_op("test_graph_split::splash_attn_bwd", mutates_args=())
  def _test_splash_attn_bwd(
      dq: torch.Tensor, dk: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    return dq.clone(), dk.clone()

  @_test_splash_attn_bwd.register_fake
  def _test_splash_attn_bwd_fake(
      dq: torch.Tensor, dk: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(dq), torch.empty_like(dk)


def _tpu_dim_replicate_compute(self, x):
  return tpu_simple_fsdp.replicate_sharded_tensor(
      x.to_local(),
      group_name=self.device_mesh.get_group().group_name,
      shard_dim=0,
      param_dtype=self.param_dtype,
      reduce_dtype=self.reduce_dtype,
  )


class _ToyTransformer(nn.Module):

  def __init__(self, n_layers: int) -> None:
    super().__init__()
    self.layers = nn.ModuleList(
        nn.Linear(8, 8, bias=False) for _ in range(n_layers)
    )

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    inputs = torch.sin(inputs)
    for layer in self.layers:
      inputs = torch.relu(layer(inputs))
    return inputs


class _BufferMutatingToyTransformer(_ToyTransformer):

  def __init__(self, n_layers: int) -> None:
    super().__init__(n_layers)
    self.register_buffer("counters", torch.zeros(n_layers))

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    for layer_id, layer in enumerate(self.layers):
      with torch.no_grad():
        self.counters[layer_id].add_(inputs.detach().sum())
      inputs = torch.relu(layer(inputs))
    return inputs


class _OffloadToyTransformer(nn.Module):

  def __init__(self, n_layers: int) -> None:
    super().__init__()
    self.layers = nn.ModuleList(
        nn.Sequential(nn.Linear(8, 8, bias=False), nn.ReLU())
        for _ in range(n_layers)
    )

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    for layer in self.layers:
      inputs = layer(inputs)
    return inputs


class _ViewOutputLayer(nn.Module):
  """Ends in a view, like the TPU [B, L] block wrapper's ``.view(T, D)``."""

  def __init__(self) -> None:
    super().__init__()
    self.linear = nn.Linear(8, 8, bias=False)

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    return torch.relu(self.linear(inputs.view(4, -1, 8))).view(-1, 8)


class _RowFoldedToyTransformer(nn.Module):
  """2D weights (`[8, 256]`) that trigger `_movedim_reduce_scatter_tensor` fold.

  On 2 FSDP ranks, `shard_rows = 4` (`4 % 8 != 0`, `k = 2`, `256 % 256 == 0`),
  as Qwen3.5 35B `in_proj_a`/`in_proj_b` (`[32, 2048]` across 8 ranks) do.
  """

  def __init__(
      self, n_layers: int, dtype: torch.dtype = torch.bfloat16
  ) -> None:
    super().__init__()
    self.layers = nn.ModuleList(
        nn.Sequential(
            nn.Linear(256, 8, bias=False, dtype=dtype),
            nn.ReLU(),
            nn.Linear(8, 256, bias=False, dtype=dtype),
        )
        for _ in range(n_layers)
    )

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    for layer in self.layers:
      inputs = layer(inputs)
    return inputs


class _AttentionMoELayer(nn.Module):
  """A decoder-like layer: a projection into a Splash-like op, then experts."""

  def __init__(self) -> None:
    super().__init__()
    self.attention = nn.Linear(8, 8, bias=False)
    self.splash = _SplashCore(_STOCK_STYLE_SPLASH, model_layout=False)
    self.moe = nn.Linear(8, 8, bias=False)

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    return torch.relu(self.moe(self.splash(self.attention(inputs))))


class _AttentionMoEToy(_ToyTransformer):

  def __init__(self, n_layers: int) -> None:
    super().__init__(n_layers)
    self.layers = nn.ModuleList(_AttentionMoELayer() for _ in range(n_layers))


class GraphSplitTest(absltest.TestCase):

  def _build_toy_model(
      self, n_layers: int, model_cls: type[nn.Module] = _ToyTransformer
  ) -> nn.Module:
    """Build the shared prefix-plus-transformer-layer test model."""
    model = model_cls(n_layers)
    annotate_module_fqns(model)
    return model

  def _trace_toy_model(
      self,
      *,
      model: nn.Module,
      inputs: torch.Tensor,
      gradient_epilogue: bool = False,
      use_shape_scalar: bool = False,
  ):
    """Trace loss and explicit gradients for the shared test model."""

    def step(inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
      loss = model(inputs).float().sum()
      gradients = torch.autograd.grad(
          loss, (*tuple(model.parameters()), inputs)
      )
      if gradient_epilogue:
        gradients = tuple(
            torch.ops.aten.alias.default(gradient) for gradient in gradients
        )
      if use_shape_scalar:
        gradients = tuple(gradient * inputs.shape[0] for gradient in gradients)
      return (loss, *gradients)

    return minimal_fx_tracer(step, module=model)(inputs)

  def _apply_passes_and_split(
      self,
      traced,
      *,
      fsdp_reshard_after_forward: str,
      before_split=None,
  ):
    """Apply full remat, then split the real joint trace at fwd/bwd."""
    _full_memory_policy_pass(
        traced.gm,
        config=SimpleNamespace(
            compile=SimpleNamespace(full_recompute_save_ops=""),
            parallelism=SimpleNamespace(
                fsdp_reshard_after_forward=fsdp_reshard_after_forward,
                pipeline_parallel_degree=1,
            ),
        ),
    )
    selective_activation_remat_pass(traced.gm)
    if before_split is not None:
      before_split(traced.gm)
    return split_forward_backward_graph(traced.gm, traced.example_inputs)

  def _trace_simple_fsdp(
      self,
      *,
      n_layers: int,
      reduce_dtype: torch.dtype = torch.float32,
      fsdp_reshard_after_forward: str = "always",
      model_cls: type[nn.Module] = _ToyTransformer,
      before_split=None,
      dim_collectives: bool = False,
  ):
    """Trace the shared model through real SimpleFSDP with fake collectives.

    ``dim_collectives`` routes the gathers and reductions through TorchTPU's
    dim-d collective ops, as at world 512.
    """
    if dim_collectives:
      with (
          mock.patch.object(
              ReplicateComputation,
              "replicate_compute",
              _tpu_dim_replicate_compute,
          ),
          mock.patch.object(
              tpu_simple_fsdp,
              "_all_gather_on_dim",
              lambda shard, dim, group: torch.ops.tpu._all_gather_dim(
                  shard, dim, c10d._get_group_size_by_name(group), group
              ),
          ),
          mock.patch.object(
              tpu_simple_fsdp,
              "_reduce_scatter_on_dim",
              lambda grad, dim, group: torch.ops.tpu._reduce_scatter_dim(
                  grad, "sum", dim, c10d._get_group_size_by_name(group), group
              ),
          ),
      ):
        return self._trace_simple_fsdp(
            n_layers=n_layers,
            reduce_dtype=reduce_dtype,
            fsdp_reshard_after_forward=fsdp_reshard_after_forward,
            model_cls=model_cls,
            before_split=before_split,
        )

    self.assertFalse(dist.is_initialized())
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
    try:
      mesh = DeviceMesh("cpu", [0, 1])
      with torch._subclasses.FakeTensorMode(allow_non_fake_inputs=True):
        model = self._build_toy_model(n_layers, model_cls)
        model = data_parallel(
            model,
            device_mesh=mesh,
            mode="fully_shard",
            mp_policy=MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=reduce_dtype,
            ),
        )
        inputs = torch.randn(2, 8, dtype=torch.bfloat16, requires_grad=True)

        traced = self._trace_toy_model(model=model, inputs=inputs)
    finally:
      dist.destroy_process_group()

    return self._apply_passes_and_split(
        traced,
        fsdp_reshard_after_forward=fsdp_reshard_after_forward,
        before_split=before_split,
    )

  def _assert_collective_chains_are_atomic(
      self,
      gm: torch.fx.GraphModule,
      partition_map: dict[torch.fx.Node, int],
  ) -> None:
    chains = collectives_lib.collect_collective_chains(gm)
    self.assertNotEmpty(chains)
    for launch, nodes in chains.items():
      self.assertEqual(
          {partition_map[node] for node in nodes},
          {partition_map[launch]},
          f"collective chain rooted at {launch.name} was split",
      )

  def test_forward_backward_split_preserves_values_mutations_and_ordering(self):
    """Preserve values and forward mutations while ordering forward first.

    The traced result is ``(loss, parameter gradients..., input gradient)``.
    Splitting must preserve every value, keep autograd work in backward, and
    enqueue all forward children before any backward collective can run.
    """
    model = self._build_toy_model(n_layers=2)
    inputs = torch.randn(6, 8, requires_grad=True)
    traced = self._trace_toy_model(model=model, inputs=inputs)
    expected = run_traced(traced, module=model)(inputs)

    split = self._apply_passes_and_split(
        traced,
        fsdp_reshard_after_forward="never",
    )
    self.assertTrue(
        all(
            not node.meta.get("autograd_backward", False)
            for node in split.forward_graph.graph.nodes
        )
    )
    self.assertNotEmpty([
        node
        for node in split.backward_graph.graph.nodes
        if node.meta.get("autograd_backward", False)
    ])
    backward = split_backward_graph_by_layer(
        split.backward_graph,
        n_layers=2,
    )
    self.assertEqual(
        backward.collective_layer_to_partition,
        {"ag": {}, "rs": {}},
    )
    with self.assertRaisesRegex(
        ValueError, "requires AG and RS ownership for every layer"
    ):
      split_backward_graph_by_layer(
          split.backward_graph,
          n_layers=2,
          pipeline_collectives=True,
      )
    split.backward_graph = backward.module
    split.module.backward_graph = backward.module
    traced.gm = split.module
    with mock.patch.object(
        graph_split_lib, "_enqueue_forward_graph_outputs"
    ) as enqueue:
      actual = run_traced(traced, module=model)(inputs)

    self.assertLen(actual, len(expected))
    output_names = (
        "loss",
        *(f"parameter gradient {i}" for i, _ in enumerate(model.parameters())),
        "input gradient",
    )
    for name, expected_value, actual_value in zip(
        output_names, expected, actual, strict=True
    ):
      with self.subTest(output=name):
        torch.testing.assert_close(actual_value, expected_value)
    self.assertLen(output_names, len(actual))
    enqueue.assert_called_once()
    enqueued_outputs = enqueue.call_args.args[0]
    self.assertLen(
        enqueued_outputs,
        split.module.num_direct_forward_outputs + len(split.residual_nodes),
    )
    self.assertIs(enqueued_outputs[0], actual[0])

    # Side-effect-only writes have no users in the joint graph. They must still
    # become ignored forward outputs so each layer's persistent buffer updates.
    mutating_model = _BufferMutatingToyTransformer(n_layers=2)
    annotate_module_fqns(mutating_model)
    mutating_inputs = torch.randn(6, 8, requires_grad=True)
    mutating_trace = self._trace_toy_model(
        model=mutating_model,
        inputs=mutating_inputs,
    )
    joint_mutations = [
        node
        for node in mutating_trace.gm.graph.nodes
        if graph_split_lib.is_mutation_node(node)
    ]
    self.assertLen(joint_mutations, 2)
    self.assertTrue(all(not node.users for node in joint_mutations))
    initial_counters = mutating_model.counters.clone()
    run_traced(mutating_trace, module=mutating_model)(mutating_inputs)
    expected_counters = mutating_model.counters.clone()
    mutating_model.counters.copy_(initial_counters)

    mutating_split = self._apply_passes_and_split(
        mutating_trace,
        fsdp_reshard_after_forward="never",
    )
    self.assertLen(
        [
            node
            for node in mutating_split.forward_graph.graph.nodes
            if graph_split_lib.is_mutation_node(node)
        ],
        2,
    )
    mutating_trace.gm = mutating_split.module
    run_traced(mutating_trace, module=mutating_model)(mutating_inputs)
    torch.testing.assert_close(mutating_model.counters, expected_counters)

  def test_forward_backward_boundary_edge_cases(self):
    """Keep gradient epilogues and dynamic scalar uses on the backward side."""
    model = self._build_toy_model(n_layers=2)
    with self.subTest("untagged gradient epilogue stays in backward"):
      inputs = torch.randn(2, 8, requires_grad=True)
      traced = self._trace_toy_model(
          model=model,
          inputs=inputs,
          gradient_epilogue=True,
      )
      split = self._apply_passes_and_split(
          traced,
          fsdp_reshard_after_forward="never",
      )
      aliases = [
          node
          for node in traced.gm.graph.nodes
          if node.op == "call_function"
          and node.target is torch.ops.aten.alias.default
      ]
      backward_names = {node.name for node in split.backward_graph.graph.nodes}
      self.assertNotEmpty(aliases)
      self.assertTrue(
          all(alias.name in backward_names for alias in aliases),
      )

    with self.subTest("dynamic scalar is recomputed instead of saved"):
      inputs = torch.randn(2, 8, requires_grad=True)
      torch._dynamo.mark_dynamic(inputs, 0)
      traced = self._trace_toy_model(
          model=model,
          inputs=inputs,
          use_shape_scalar=True,
      )
      split = self._apply_passes_and_split(
          traced,
          fsdp_reshard_after_forward="never",
      )
      size_nodes = [
          node
          for node in traced.gm.graph.nodes
          if node.target is torch.ops.aten.sym_size.int
      ]
      self.assertLen(size_nodes, 1)
      self.assertNotIn(size_nodes[0], split.residual_nodes)
      self.assertIn(
          size_nodes[0].name,
          {node.name for node in split.backward_graph.graph.nodes},
      )

    with self.subTest("unclassified forward mutation fails closed"):
      late_mutation_model = self._build_toy_model(n_layers=2)
      late_mutation_model.register_buffer("counter", torch.zeros(()))
      inputs = torch.randn(2, 8, requires_grad=True)

      def step(inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        loss = late_mutation_model(inputs).sum()
        with torch.no_grad():
          late_mutation_model.counter.add_(inputs.detach().sum())
        return (loss, *torch.autograd.grad(loss, inputs))

      traced = minimal_fx_tracer(step, module=late_mutation_model)(inputs)
      with self.assertRaisesRegex(
          ValueError, "would discard forward mutation nodes"
      ):
        split_forward_backward_graph(traced.gm, traced.example_inputs)

  def _trace_cpu_offload_graph(self):
    model = _OffloadToyTransformer(n_layers=3)
    annotate_module_fqns(model)
    inputs = torch.randn(512, 8, requires_grad=True)
    traced = self._trace_toy_model(model=model, inputs=inputs)
    layer_0_output = next(
        node
        for node in traced.gm.graph.nodes
        if node.target is torch.ops.aten.relu.default
        and _get_layer_id(node) == 0
    )
    layer_0_output.meta["recompute"] = CheckpointPolicy.MUST_CPU_OFFLOAD
    apply_cpu_offload_pass(
        traced.gm,
        prefetch_lookahead=0,
        defer_n_layers=0,
    )
    return traced

  def test_cpu_offload_ops_are_compiled_inside_layer_children(self):
    """Keep each AO copy and wait together instead of in the eager parent."""
    traced = self._trace_cpu_offload_graph()
    split = split_forward_backward_graph(traced.gm, traced.example_inputs)
    donor_specs, donor_output_positions, donor_examples = (
        thread_host_offload_donors(split.forward_graph)
    )
    forward = split_forward_graph_by_layer(split.forward_graph, 1)
    backward = split_backward_graph_by_layer(
        split.backward_graph,
        n_layers=3,
    )

    ao_targets = {
        torch.ops.ao.offload.default,
        torch.ops.ao.reload.default,
        torch.ops.ao.wait_tensor.default,
    }

    def targets(module: torch.fx.GraphModule) -> set[object]:
      return {
          node.target
          for node in module.graph.nodes
          if node.op == "call_function"
      }

    self.assertTrue(
        all(target not in ao_targets for target in targets(forward.module))
    )
    self.assertTrue(
        all(target not in ao_targets for target in targets(backward.module))
    )
    forward_child_targets = set().union(
        *(targets(child) for child in forward.module.children())
    )
    backward_child_targets = set().union(
        *(targets(child) for child in backward.module.children())
    )
    self.assertIn(torch.ops.ao.offload.default, forward_child_targets)
    self.assertNotIn(torch.ops.ao.reload.default, forward_child_targets)
    self.assertIn(torch.ops.ao.reload.default, backward_child_targets)
    self.assertNotIn(torch.ops.ao.offload.default, backward_child_targets)
    for parent in (forward.module, backward.module):
      for child in parent.children():
        child_nodes = set(child.graph.nodes)
        for node in child_nodes:
          if node.target not in {
              torch.ops.ao.offload.default,
              torch.ops.ao.reload.default,
          }:
            continue
          self.assertTrue(
              any(
                  user.target == torch.ops.ao.wait_tensor.default
                  and user in child_nodes
                  for user in node.users
              )
          )

    self.assertLen(donor_specs, 1)
    self.assertLen(donor_output_positions, 1)
    self.assertLen(donor_examples, 1)
    split.module.forward_graph = forward.module
    split.module.host_donor_specs = donor_specs
    with self.assertRaisesRegex(RuntimeError, "compiled TPU forward program"):
      split.module._initialize_host_donors(split.forward_example_inputs)
    forward.module._tpu_executable = object()
    with self.assertRaisesRegex(RuntimeError, "without a TPU input"):
      split.module._initialize_host_donors(split.forward_example_inputs)
    del forward.module._tpu_executable
    for child in forward.module.children():
      wrapper = torch.nn.Module()
      wrapper._tpu_executable = object()
      child.add_module("compiled_child", wrapper)
    with self.assertRaisesRegex(RuntimeError, "without a TPU input"):
      split.module._initialize_host_donors(split.forward_example_inputs)
    parent_donors = [
        node
        for node in forward.module.graph.nodes
        if node.op == "placeholder" and node.meta.get("tpu_force_donate", False)
    ]
    self.assertLen(parent_donors, 1)
    child_donors = [
        node
        for child in forward.module.children()
        for node in child.graph.nodes
        if node.op == "placeholder" and node.meta.get("tpu_force_donate", False)
    ]
    self.assertLen(child_donors, 1)
    donor_waits = [
        node
        for child in forward.module.children()
        for node in child.graph.nodes
        if node.target == torch.ops.ao.wait_tensor.default
        and len(node.args) > 1
        and node.args[1] in child_donors
    ]
    self.assertLen(donor_waits, 1)

  def test_view_layer_boundaries_offload_and_split_by_layer(self):
    """Saved view boundaries offload their bases and stay with their consumers."""
    model = _OffloadToyTransformer(n_layers=3)
    model.layers = nn.ModuleList(_ViewOutputLayer() for _ in range(3))
    annotate_module_fqns(model)
    traced = self._trace_toy_model(
        model=model, inputs=torch.randn(512, 8, requires_grad=True)
    )
    _full_memory_policy_pass(
        traced.gm,
        config=SimpleNamespace(
            compile=SimpleNamespace(full_recompute_save_ops=""),
            parallelism=SimpleNamespace(
                fsdp_reshard_after_forward="always",
                pipeline_parallel_degree=1,
            ),
        ),
    )
    tag_all_offloadable_activations(traced.gm)
    apply_cpu_offload_pass(traced.gm, prefetch_lookahead=0, defer_n_layers=0)
    selective_activation_remat_pass(traced.gm)
    split = split_forward_backward_graph(traced.gm, traced.example_inputs)
    split_backward_graph_by_layer(split.backward_graph, n_layers=3)

    offloads = [
        node
        for node in split.forward_graph.graph.nodes
        if node.target is torch.ops.ao.offload.default
    ]
    self.assertLen(offloads, 2)

    forward = split_forward_graph_by_layer(split.forward_graph, 1)
    for child in forward.module.children():
      returned: list[torch.fx.Node] = []
      torch.fx.node.map_arg(child.graph.output_node().args, returned.append)
      self.assertFalse(
          [node.name for node in returned if _is_view(node)], child.code
      )

  def test_child_boundaries_order_inputs_by_last_read_and_outputs_by_depth(
      self,
  ):
    # Shaped like a backward layer: saved (add_1) is read first and last, dy
    # (add) once in between, dx is computed last, and reload (neg, standing in
    # for a host-to-device copy) depends only on an input.
    def fn(x, y, host):
      dy, saved = x + 1, y + 1
      scale = saved * 3
      early = dy * 2
      dx = saved.sin() * early * scale
      reload = host.neg()
      return dx.cos() + reload.exp()

    gm = make_fx(fn)(*(torch.empty(2, 3, device="meta") for _ in range(3)))
    partition = {"add": 0, "add_1": 0, "cos": 2, "exp": 2, "add_2": 2}
    gm = split_module(gm, None, lambda node: partition.get(node.name, 1))

    graph_split_lib._order_child_boundaries(gm)

    # XLA pairs donated inputs and equal-size outputs in order, so the input
    # freed first (dy) must line up with the output written first (reload).
    child = gm.submod_1
    self.assertEqual(
        [node.name for node in child.graph.find_nodes(op="placeholder")],
        ["add", "add_1", "host_1"],
    )
    self.assertEqual(
        [node.target for node in child.graph.output_node().args[0]],
        [torch.ops.aten.neg.default, torch.ops.aten.mul.Tensor],
    )
    inputs = (torch.randn(2, 3), torch.randn(2, 3), torch.randn(2, 3))
    torch.testing.assert_close(gm(*inputs), fn(*inputs))

  def test_cpu_reload_prefetch_distance_counts_executables(self):
    """Zero uses the consumer child; one uses its immediate predecessor."""
    for distance in (0, 1):
      with self.subTest(distance=distance):
        traced = self._trace_cpu_offload_graph()
        split = split_forward_backward_graph(traced.gm, traced.example_inputs)
        backward = split_backward_graph_by_layer(
            split.backward_graph,
            n_layers=3,
            cpu_offload_prefetch_executables=distance,
        )

        reload_0 = next(
            node
            for node in split.backward_graph.graph.nodes
            if node.target == torch.ops.ao.reload.default
            and _get_layer_id(node) == 0
        )
        wait_0 = next(
            user
            for user in reload_0.users
            if user.target == torch.ops.ao.wait_tensor.default
        )
        # Layer 0's output is consumed while recomputing layer 1. In backward
        # order, layer 2's child immediately precedes that consumer child.
        expected_partition = backward.layer_to_partition[1 + distance]
        self.assertEqual(backward.partition_map[reload_0], expected_partition)
        self.assertEqual(backward.partition_map[wait_0], expected_partition)

  def test_unsplit_forward_still_donates_persistent_host_slot(self):
    """The default forward setting must not fall back to per-step mappings."""
    traced = self._trace_cpu_offload_graph()
    splitter = graph_split_lib.GraphSplitter(
        enabled=True,
        config=SimpleNamespace(
            forward_layers_per_executable=-1,
            forward_isolate_prefix=False,
            backward_partition_mode="none",
            backward_layers_per_executable=1,
            cpu_offload_prefetch_executables=0,
            donate_internal_buffers=False,
            expert_all_gathers_under_splash=False,
        ),
        n_layers=3,
    )

    with (
        mock.patch.object(
            graph_split_lib, "tpu_backend_compile_pass"
        ) as compile_pass,
        mock.patch.object(
            graph_split_lib, "tpu_backend_compile_partitioned_pass"
        ) as compile_partitioned,
    ):
      module = splitter.split_and_compile(traced)

    compile_partitioned.assert_not_called()
    self.assertEqual(compile_pass.call_count, 2)
    forward_call = compile_pass.call_args_list[0]
    original_input_count = len(traced.example_inputs)
    self.assertEqual(
        forward_call.kwargs["donated_input_positions"],
        (original_input_count,),
    )
    self.assertLen(forward_call.args[1], original_input_count + 1)
    self.assertLen(module.host_donor_specs, 1)
    self.assertLen(module.host_donor_output_positions, 1)
    self.assertTrue(
        any(
            node.op == "placeholder"
            and node.meta.get("tpu_force_donate", False)
            for node in module.forward_graph.graph.nodes
        )
    )

  def test_off_fsdp_backward_gather_without_role_is_anchored_as_act(self):
    """A role-less float gather off the FSDP groups is owned by its layer.

    E.g. an expert-weight gather on its own mesh: left unowned it would float
    to the start of backward and hold its output through every later layer.
    """
    graph = torch.fx.Graph()
    grad = graph.placeholder("grad")
    grad.meta["val"] = torch.zeros(8)
    weight = graph.placeholder("expert_weight")
    weight.meta["val"] = torch.zeros(8)
    rs = graph.call_function(
        torch.ops._c10d_functional.reduce_scatter_tensor.default,
        args=(grad, "sum", 2, "fsdp_pg"),
    )
    rs.meta["val"] = torch.zeros(4)
    rs.meta["custom"] = {"module_fqn": "layers.1.attention"}

    def gather_on(group, fqn):
      gather = graph.call_function(
          torch.ops._c10d_functional.all_gather_into_tensor.default,
          args=(weight, 2, group),
      )
      gather.meta["val"] = torch.zeros(16)
      user = graph.call_function(torch.ops.aten.mul.Tensor, args=(gather, 2))
      user.meta["val"] = torch.zeros(16)
      if fqn is not None:
        user.meta["custom"] = {"module_fqn": fqn}
      return gather, user

    expert_gather, expert_user = gather_on("ep_fsdp_pg", "layers.2.moe.w1")
    fsdp_gather, fsdp_user = gather_on("fsdp_pg", "layers.3.moe.w1")
    orphan_gather, orphan_user = gather_on("ep_fsdp_pg", None)
    graph.output((rs, expert_user, fsdp_user, orphan_user))
    launches = (rs, expert_gather, fsdp_gather, orphan_gather)
    chains = {launch: {launch} for launch in launches}
    roles = dict.fromkeys(launches[1:])
    roles[rs] = "rs"

    with mock.patch.object(
        graph_split_lib, "classify_fsdp_roles", return_value=roles
    ):
      owners = graph_split_lib._collect_backward_collective_owners(chains, 4)
    self.assertEqual(owners[rs], ("rs", 1))
    # Off the FSDP group: anchored to its consumer's layer.
    self.assertEqual(owners[expert_gather], ("act", 2))
    # On the FSDP group, or with no layer to anchor to: stays with its inputs.
    self.assertNotIn(fsdp_gather, owners)
    self.assertNotIn(orphan_gather, owners)

  def test_gather_chain_excludes_ao_host_transfers(self):
    """``ao.offload`` / ``ao.reload`` feeding a gather stay out of its chain."""
    graph = torch.fx.Graph()
    weight = graph.placeholder("weight")
    weight.meta["val"] = torch.zeros(8, dtype=torch.bfloat16)
    offload = graph.call_function(torch.ops.ao.offload.default, args=(weight,))
    reload = graph.call_function(
        torch.ops.ao.reload.default, args=(offload, torch.device("cpu"))
    )
    cast = graph.call_function(
        torch.ops.aten._to_copy.default,
        args=(reload,),
        kwargs={"dtype": torch.float32},
    )
    gather = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(cast, 2, "fsdp_pg"),
    )
    graph.output((gather,))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    chains = collectives_lib.collect_collective_chains(gm)
    self.assertEqual(chains[gather], {gather, cast})

  def test_is_splash_output_under_gdn(self):
    """GDN forwards anchor expert gathers only under ``under_gdn``."""
    # A test-only namespace, so these fake schemas never collide with the real
    # tt_qwen35 ops that tokamax_gated_delta registers in the same process.
    lib = torch.library.Library("tt_qwen35_test_split", "FRAGMENT")
    self.addCleanup(lib._destroy)  # pylint: disable=protected-access
    lib.define("gdn_fwd(Tensor x) -> Tensor")
    lib.define("gdn_fwd_res(Tensor x) -> (Tensor, Tensor)")
    lib.define("gdn_bwd(Tensor x) -> Tensor")
    ns = torch.ops.tt_qwen35_test_split
    self.enter_context(
        mock.patch.object(
            tpu_memory_policy_lib,
            "GATED_DELTA_OP_PREFIXES",
            ("tt_qwen35_test_split::gdn_",),
        )
    )
    graph = torch.fx.Graph()
    x = graph.placeholder("x")

    def call(target, *args, val=None):
      node = graph.call_function(target, args=args)
      if val is not None:
        node.meta["val"] = val
      return node

    primal = call(ns.gdn_fwd.default, x, val=torch.zeros(2))
    res = call(
        ns.gdn_fwd_res.default, x, val=(torch.zeros(2), torch.zeros(2))
    )
    out = call(operator.getitem, res, 0, val=torch.zeros(2))
    residual = call(operator.getitem, res, 1, val=torch.zeros(2))
    bwd = call(ns.gdn_bwd.default, x, val=torch.zeros(2))
    no_val = call(ns.gdn_fwd.default, x)

    is_anchor = under_splash_lib._is_splash_output
    for under_gdn in (False, True):
      # A primal-only GDN forward, and getitem 0 of a residual-returning one.
      self.assertEqual(is_anchor(primal, under_gdn), under_gdn)
      self.assertEqual(is_anchor(out, under_gdn), under_gdn)
      for node in (res, residual, bwd, no_val):
        self.assertFalse(is_anchor(node, under_gdn), msg=node.name)

  def test_split_passes_expert_all_gathers_under_gdn(self):
    """``graph_split.expert_all_gathers_under_gdn`` reaches the pass."""
    for under_gdn in (False, True):
      splitter = graph_split_lib.GraphSplitter(
          enabled=True,
          config=SimpleNamespace(
              expert_all_gathers_under_splash=True,
              expert_all_gathers_under_gdn=under_gdn,
          ),
          n_layers=1,
      )
      traced = SimpleNamespace(gm=object(), example_inputs=())
      with (
          mock.patch.object(
              graph_split_lib, "apply_expert_all_gathers_under_splash"
          ) as apply_spy,
          mock.patch.object(
              graph_split_lib,
              "split_forward_backward_graph",
              side_effect=RuntimeError("stop after the pass"),
          ),
      ):
        with self.assertRaisesRegex(RuntimeError, "stop after the pass"):
          splitter.split_and_compile(traced)
      apply_spy.assert_called_once_with(traced.gm, under_gdn=under_gdn)

  def test_ep_count_gather_is_not_an_expert_weight_or_fsdp_gather(self):
    """The ragged EP transport's expert-count all-gather is routing metadata.

    ``dispatch`` is called directly, not through the dispatcher's ``forward``,
    so its nodes carry the routed experts' FQN, under ``.moe.``. The integer
    dtype is what keeps the gather out of both passes, also when a backward
    recompute gathers saved counts.
    """
    graph = torch.fx.Graph()
    counts = graph.placeholder("saved_counts")
    counts.meta["val"] = torch.zeros((8,), dtype=torch.int32)
    gather = graph.call_function(
        torch.ops.tpu._all_gather_dim.default, args=(counts, 0, 2, "ep_pg")
    )
    gather.meta["val"] = torch.zeros((16,), dtype=torch.int32)
    gather.meta["custom"] = {
        "module_fqn": "layers.0.moe.routed_experts",
        "EP": "dispatch",
    }
    graph.output((gather,))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    self.assertFalse(under_splash_lib._is_gathered_expert_weight(gather))
    roles = collectives_lib.classify_fsdp_roles(
        collectives_lib.collect_collective_chains(gm)
    )
    self.assertIsNone(roles[gather])

  def test_expert_all_gathers_under_splash(self):
    barriers = []

    def apply_deadline(gm: torch.fx.GraphModule) -> None:
      under_splash_lib.apply_expert_all_gathers_under_splash(gm)
      barriers.extend(
          node for node in gm.graph.nodes if node.target is _optimization_barrier
      )

    # The forward and the recomputed backward copy of each of the 2 layers.
    split = self._trace_simple_fsdp(
        n_layers=2, model_cls=_AttentionMoEToy, before_split=apply_deadline
    )
    self.assertLen(barriers, 4)
    for barrier in barriers:
      anchor, *weights = barrier.args
      self.assertTrue(under_splash_lib._is_splash_output(anchor))
      self.assertNotEmpty(weights)
      for weight in weights:
        self.assertIn(".moe", _get_module_fqn(weight))
        # Only the barrier reads the gathered weight in its copy of the layer.
        self.assertEqual(list(weight.users), [barrier])
    self.assertIsNotNone(split.backward_graph)
    # A model without MoE layers or Splash has nothing to join.
    with self.assertRaisesRegex(ValueError, "no layer with both"):
      self._trace_simple_fsdp(n_layers=2, before_split=apply_deadline)

  def _attention_moe_graph(
      self, ep_token_gather: bool
  ) -> tuple[torch.fx.GraphModule, dict[str, torch.fx.Node]]:
    """One forward layer: attention into Splash, then the routed experts.

    With ``ep_token_gather``, the routed experts all-gather their tokens over
    the EP group first, like Ring-of-Experts dispatch. ``dispatch`` is called
    directly, not through the dispatcher's ``forward``, so the gather carries
    the routed experts' FQN. It is a float gather under ``.moe.``, but it
    reads the layer's Splash output through ``wo`` and the residual.
    """
    tokens, dim, ffn = 8, 16, 4
    graph = torch.fx.Graph()
    nodes = {}

    def add(name, target, args, fqn, val):
      node = graph.call_function(target, args)
      node.meta["custom"] = {"module_fqn": fqn}
      node.meta["val"] = val
      nodes[name] = node
      return node

    x = graph.placeholder("x")
    x.meta["val"] = torch.empty(tokens, dim)
    wq = graph.placeholder("wq")
    wq.meta["val"] = torch.empty(dim, dim)
    w_shard = graph.placeholder("w_shard")
    w_shard.meta["val"] = torch.empty(dim, ffn // 2)
    attention = "layers.0.attention"
    experts = "layers.0.moe.routed_experts"
    act = torch.empty(tokens, dim)
    q = add("q", torch.ops.aten.mm.default, (x, wq), attention, act)
    splash = add(
        "splash",
        _STOCK_STYLE_SPLASH._opoverload,
        (q, q, q),
        f"{attention}.inner_attention",
        (act, torch.empty(tokens)),
    )
    anchor = add(
        "anchor",
        operator.getitem,
        (splash, 0),
        f"{attention}.inner_attention",
        act,
    )
    view = add(
        "view",
        torch.ops.aten.view.default,
        (anchor, [tokens, dim]),
        attention,
        act,
    )
    out = add("wo", torch.ops.aten.mm.default, (view, wq), attention, act)
    hidden = add("h", torch.ops.aten.add.Tensor, (x, out), "layers.0", act)
    routed = hidden
    if ep_token_gather:
      routed = add(
          "token_gather",
          torch.ops.tpu._all_gather_dim.default,
          (hidden, 0, 2, "ep_pg"),
          experts,
          torch.empty(2 * tokens, dim),
      )
    weight = add(
        "weight_gather",
        torch.ops.tpu._all_gather_dim.default,
        (w_shard, 1, 2, "fsdp_pg"),
        f"{experts}.inner_experts",
        torch.empty(dim, ffn),
    )
    moe = add(
        "moe",
        torch.ops.aten.mm.default,
        (routed, weight),
        experts,
        torch.empty(routed.meta["val"].shape[0], ffn),
    )
    residual = add(
        "residual",
        torch.ops.aten.sum.default,
        (hidden,),
        "layers.0",
        torch.empty(()),
    )
    graph.output((moe, residual))
    return torch.fx.GraphModule(torch.nn.Module(), graph), nodes

  def _assert_weight_joined_with_splash(
      self, gm: torch.fx.GraphModule, nodes: dict[str, torch.fx.Node]
  ) -> None:
    (barrier,) = [
        node for node in gm.graph.nodes if node.target is _optimization_barrier
    ]
    anchor, weight = nodes["anchor"], nodes["weight_gather"]
    self.assertEqual(barrier.args, (anchor, weight))
    self.assertEqual(list(anchor.users), [barrier])
    self.assertEqual(list(weight.users), [barrier])
    outputs = {node.args[1]: node for node in barrier.users}
    self.assertEqual(nodes["view"].args[0], outputs[0])
    self.assertEqual(nodes["moe"].args[1], outputs[1])
    order = {node: index for index, node in enumerate(gm.graph.nodes)}
    self.assertLess(order[weight], order[barrier])
    self.assertLess(order[barrier], order[nodes["view"]])

  def test_expert_all_gathers_under_splash_skips_ep_token_gather(self):
    """The EP token gather reads the Splash output, so it is not joined.

    Joining it hoisted the Splash output's reader ahead of the barrier and then
    rewired that reader to the barrier's output: a cycle that failed lint with
    "used before it has been defined".
    """
    gm, nodes = self._attention_moe_graph(ep_token_gather=True)
    token_gather = nodes["token_gather"]
    # The token gather matches the weight pattern; only its inputs set it apart.
    self.assertTrue(under_splash_lib._is_gathered_expert_weight(token_gather))
    under_splash_lib.apply_expert_all_gathers_under_splash(gm)  # Lints.
    self._assert_weight_joined_with_splash(gm, nodes)
    self.assertEqual(token_gather.args[0], nodes["h"])
    self.assertEqual(list(token_gather.users), [nodes["moe"]])

  def test_expert_all_gathers_under_splash_without_ep(self):
    gm, nodes = self._attention_moe_graph(ep_token_gather=False)
    under_splash_lib.apply_expert_all_gathers_under_splash(gm)
    self._assert_weight_joined_with_splash(gm, nodes)

  @staticmethod
  def _wrap_in_scan(sub_gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    outer_graph = torch.fx.Graph()
    body_attr = outer_graph.get_attr("scan_body")
    init_ph = outer_graph.placeholder("init")
    xs_ph = outer_graph.placeholder("xs")
    scan_node = outer_graph.call_function(
        torch.ops.higher_order.scan, args=(body_attr, [init_ph], [xs_ph], [])
    )
    outer_graph.output(scan_node)
    root = nn.Module()
    root.scan_body = sub_gm
    return torch.fx.GraphModule(root, outer_graph)

  def test_scan_expert_all_gathers_under_attn_fqn_and_excludes_dim0(self):
    """Scan body pass matches small .moe. expert weights via FQN and skips dim=0 token gathers."""
    sub_gm, nodes = self._attention_moe_graph(ep_token_gather=True)
    outer_gm = self._wrap_in_scan(sub_gm)
    # Default min_bytes (128 MiB) is far larger than the tiny test weight;
    # FQN metadata matches the expert weight gather regardless of size.
    under_splash_lib.apply_scan_expert_all_gathers_under_attn(outer_gm)
    self._assert_weight_joined_with_splash(sub_gm, nodes)
    self.assertEqual(nodes["token_gather"].args[0], nodes["h"])
    self.assertEqual(list(nodes["token_gather"].users), [nodes["moe"]])

  def test_scan_expert_all_gathers_under_attn_min_bytes_fallback(self):
    """Without FQN metadata (functional_call), falls back to configurable min_bytes."""
    sub_gm, nodes = self._attention_moe_graph(ep_token_gather=True)
    for node in sub_gm.graph.nodes:
      node.meta.pop("custom", None)
    outer_gm = self._wrap_in_scan(sub_gm)
    # Default 128 MiB threshold skips tiny FQN-less gathers.
    under_splash_lib.apply_scan_expert_all_gathers_under_attn(outer_gm)
    self.assertEmpty([
        n for n in sub_gm.graph.nodes if n.target is _optimization_barrier
    ])
    # Lower min_bytes matches the dim=1 weight gather while still skipping dim=0.
    under_splash_lib.apply_scan_expert_all_gathers_under_attn(
        outer_gm, min_bytes=1
    )
    self._assert_weight_joined_with_splash(sub_gm, nodes)
    self.assertEqual(nodes["token_gather"].args[0], nodes["h"])

  def test_scan_expert_all_gathers_under_attn_bwd_anchor(self):
    """Backward scan bodies anchor expert weight gathers only when include_bwd=True."""
    graph = torch.fx.Graph()
    act = torch.empty(4, 8)
    grad_in = graph.placeholder("grad_in")
    grad_in.meta["val"] = act
    w_shard = graph.placeholder("w_shard")
    w_shard.meta["val"] = torch.empty(8, 4)

    bwd_op = graph.call_function(
        torch.ops.test_graph_split.splash_attn_bwd.default,
        args=(grad_in, grad_in),
    )
    bwd_op.meta["val"] = (act, act)
    anchor = graph.call_function(operator.getitem, args=(bwd_op, 0))
    anchor.meta["val"] = act
    post = graph.call_function(
        torch.ops.aten.add.Tensor, args=(anchor, grad_in)
    )
    post.meta["val"] = act
    weight = graph.call_function(
        torch.ops.tpu._all_gather_dim.default,
        args=(w_shard, 1, 2, "fsdp_pg"),
    )
    weight.meta["val"] = torch.empty(8, 8)
    weight.meta["custom"] = {"module_fqn": "layers.0.moe.inner_experts"}
    moe_bwd = graph.call_function(
        torch.ops.aten.mm.default, args=(post, weight)
    )
    moe_bwd.meta["val"] = act
    graph.output((moe_bwd,))
    sub_gm = torch.fx.GraphModule(nn.Module(), graph)
    outer_gm = self._wrap_in_scan(sub_gm)

    under_splash_lib.apply_scan_expert_all_gathers_under_attn(
        outer_gm, include_bwd=False
    )
    self.assertEmpty([
        n for n in sub_gm.graph.nodes if n.target is _optimization_barrier
    ])

    under_splash_lib.apply_scan_expert_all_gathers_under_attn(
        outer_gm, include_bwd=True
    )
    (barrier,) = [
        n for n in sub_gm.graph.nodes if n.target is _optimization_barrier
    ]
    self.assertEqual(barrier.args, (anchor, weight))
    outputs = {n.args[1]: n for n in barrier.users}
    self.assertEqual(post.args[0], outputs[0])
    self.assertEqual(moe_bwd.args[1], outputs[1])

  def test_ep_collectives_are_not_classified_as_expert_weights_or_fsdp_ag(self):
    graph = torch.fx.Graph()
    ids_ph = graph.placeholder("saved_ids")
    ids_ph.meta["val"] = torch.zeros((4, 2), dtype=torch.int32)
    param_ph = graph.placeholder("expert_w")
    param_ph.meta["val"] = torch.zeros((4, 8), dtype=torch.bfloat16)

    ids_ag = graph.call_function(
        torch.ops.tpu._all_gather_dim.default, args=(ids_ph, 0, "ep_pg")
    )
    ids_ag.meta["val"] = torch.zeros((8, 2), dtype=torch.int32)
    ids_ag.meta["custom"] = {
        "module_fqn": "layers.0.moe.routed_experts.token_dispatcher"
    }

    tok_ag = graph.call_function(
        torch.ops.tpu._all_gather_dim.default, args=(param_ph, 0, "ep_pg")
    )
    tok_ag.meta["val"] = torch.zeros((8, 8), dtype=torch.bfloat16)
    tok_ag.meta["custom"] = {
        "module_fqn": "layers.0.moe.routed_experts.token_dispatcher"
    }

    weight_ag = graph.call_function(
        torch.ops.tpu._all_gather_dim.default, args=(param_ph, 0, "fsdp_pg")
    )
    weight_ag.meta["val"] = torch.zeros((8, 8), dtype=torch.bfloat16)
    weight_ag.meta["custom"] = {
        "module_fqn": "layers.0.moe.routed_experts.inner_experts"
    }
    graph.output((ids_ag, tok_ag, weight_ag))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    self.assertFalse(under_splash_lib._is_gathered_expert_weight(ids_ag))
    self.assertFalse(under_splash_lib._is_gathered_expert_weight(tok_ag))
    self.assertTrue(under_splash_lib._is_gathered_expert_weight(weight_ag))

    chains = collectives_lib.collect_collective_chains(gm)
    roles = collectives_lib.classify_fsdp_roles(chains)
    self.assertIsNone(roles[ids_ag])
    self.assertEqual(roles[weight_ag], "ag")

  def test_prefetch_hoists_gathers_to_executable_start(self):
    """prefetch_parameter_gathers hoists prefetched gathers after inputs."""
    split = self._trace_simple_fsdp(n_layers=4)
    chunked = split_forward_graph_by_layer(
        split.forward_graph,
        1,
        prefetch_parameter_gathers=True,
    )
    hoisted_any = False
    for call in chunked.module.graph.nodes:
      if call.op != "call_module":
        continue
      child = chunked.module.get_submodule(call.target)
      ops = [n for n in child.graph.nodes if n.op == "call_function"]
      launches = [
          i for i, n in enumerate(ops) if collectives_lib.is_gather(n)
      ]
      if not launches:
        continue
      if call.target == "submod_0":
        # Partition 0 keeps its own layer-0 gather launches ahead of the
        # prefetched layer-1 gathers.
        local_idx = [
            i
            for i in launches
            if any(
                u.op != "output" and not collectives_lib.is_wait_tensor(u)
                for u in ops[i].users
            )
            or any(
                any(w.op != "output" for w in u.users)
                for u in ops[i].users
                if collectives_lib.is_wait_tensor(u)
            )
        ]
        prefetched_idx = [i for i in launches if i not in local_idx]
        self.assertTrue(local_idx)
        self.assertTrue(prefetched_idx)
        self.assertLess(max(local_idx), min(prefetched_idx))
        continue
      feeds = set()
      for i in launches:
        pending = [ops[i]]
        while pending:
          node = pending.pop()
          for inp in node.all_input_nodes:
            if inp.op == "call_function" and inp not in feeds:
              feeds.add(inp)
              pending.append(inp)
      first_other = next(
          (i for i, n in enumerate(ops)
           if not collectives_lib.is_gather(n) and n not in feeds),
          len(ops),
      )
      self.assertLess(max(launches), first_other, call.target)
      hoisted_any = True
    self.assertTrue(hoisted_any)
    for call in chunked.module.graph.nodes:
      if call.op == "call_module":
        chunked.module.get_submodule(call.target).graph.lint()

  def test_prefetch_hoist_ignores_activation_gathers_and_preserves_order(self):
    """Hoist stays ahead of activation gathers and never moves nodes forward."""
    g = torch.fx.Graph()
    x = g.placeholder("x")
    x.meta["val"] = torch.zeros((4, 8), dtype=torch.bfloat16)
    weights = []
    for layer in range(3):
      w = g.placeholder(f"w_{layer}")
      w.meta["val"] = torch.zeros((4, 8), dtype=torch.bfloat16)
      weights.append(w)
    cur = x
    for layer in range(3):
      fqn = f"layers.{layer}.proj"
      w_ag = g.call_function(
          torch.ops._c10d_functional.all_gather_into_tensor.default,
          args=(weights[layer], 2, "fsdp_pg"),
      )
      w_ag.meta["val"] = torch.zeros((8, 8), dtype=torch.bfloat16)
      w_ag.meta["custom"] = {"module_fqn": fqn}
      w_wait = g.call_function(
          torch.ops._c10d_functional.wait_tensor.default, args=(w_ag,)
      )
      w_wait.meta["val"] = w_ag.meta["val"]
      w_wait.meta["custom"] = {"module_fqn": fqn}
      # Layer 1 has an activation all-gather (e.g. CP K/V) before compute.
      if layer == 1:
        act_ag = g.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            args=(cur, 2, "cp_pg"),
        )
        act_ag.meta["val"] = torch.zeros((8, 8), dtype=torch.bfloat16)
        act_ag.meta["custom"] = {"module_fqn": fqn}
        act_wait = g.call_function(
            torch.ops._c10d_functional.wait_tensor.default, args=(act_ag,)
        )
        act_wait.meta["val"] = act_ag.meta["val"]
        act_wait.meta["custom"] = {"module_fqn": fqn}
        cur = act_wait
      cur = g.call_function(torch.ops.aten.add.Tensor, args=(cur, w_wait))
      cur.meta["val"] = torch.zeros((8, 8), dtype=torch.bfloat16)
      cur.meta["custom"] = {"module_fqn": fqn}
    g.output(cur)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    chunked = split_forward_graph_by_layer(
        gm, 1, prefetch_parameter_gathers=True
    )
    # In submod_1 (layer 1), layer 2's prefetched param gather must be hoisted
    # ahead of layer 1's CP activation all-gather.
    submod_1 = chunked.module.get_submodule("submod_1")
    ops = [n for n in submod_1.graph.nodes if n.op == "call_function"]
    gathers = [n for n in ops if collectives_lib.is_gather(n)]
    self.assertEqual(len(gathers), 2)
    self.assertEqual(gathers[0].args[2], "fsdp_pg")
    self.assertEqual(gathers[1].args[2], "cp_pg")
    submod_1.graph.lint()

  def test_partition_layouts_reuse_one_simple_fsdp_trace(self):
    """Check forward, by-layer, and pipelined four-layer layouts.

    Forward visits ``L0 -> L1 -> L2 -> L3``; backward visits the layers in
    reverse. ``AGn``, layer ``Ln`` compute, ``RSn``, and every collective's
    launch/getitem/wait chain must retain the ownership shown below.
    """
    split = self._trace_simple_fsdp(n_layers=4)
    forward = split.forward_graph
    backward = split.backward_graph
    # TorchTPU's dim-d collectives have no wait nodes; they must take the same
    # places as SimpleFSDP's functional collectives.
    dim_split = self._trace_simple_fsdp(n_layers=4, dim_collectives=True)
    self.assertFalse(
        any("fsdp_bucket" in node.meta for node in backward.graph.nodes)
    )

    forward_scenarios = (
        # [prefix,L0,L1] [L2,L3]
        (2, False, {0: 0, 1: 0, 2: 1, 3: 1}),
        # [prefix] [L0] [L1] [L2] [L3]
        (1, True, {0: 1, 1: 2, 2: 3, 3: 4}),
    )
    for graph, (layers_per_executable, isolate_prefix, expected) in (
        itertools.product((forward, dim_split.forward_graph), forward_scenarios)
    ):
      with self.subTest(
          direction="forward",
          layers_per_executable=layers_per_executable,
          isolate_prefix=isolate_prefix,
      ):
        chunked = split_forward_graph_by_layer(
            graph,
            layers_per_executable,
            isolate_prefix=isolate_prefix,
        )
        self.assertEqual(chunked.layer_to_partition, expected)

    # Prefetch: each layer's parameter gather moves to the executable before
    # its consumer, except where the consumer is the first executable.
    for graph, isolate_prefix in itertools.product(
        (forward, dim_split.forward_graph), (False, True)
    ):
      with self.subTest(direction="forward-prefetch", prefix=isolate_prefix):
        chunked = split_forward_graph_by_layer(
            graph,
            1,
            isolate_prefix=isolate_prefix,
            prefetch_parameter_gathers=True,
        )
        self._assert_collective_chains_are_atomic(graph, chunked.partition_map)
        chains = collectives_lib.collect_collective_chains(graph)
        roles = collectives_lib.classify_fsdp_roles(chains)
        gathers = [launch for launch, role in roles.items() if role == "ag"]
        self.assertGreaterEqual(len(gathers), 4)
        for launch in gathers:
          _, users = collectives_lib.chain_boundary(chains[launch])
          consumer = min(chunked.partition_map[user] for user in users)
          self.assertEqual(
              chunked.partition_map[launch], max(0, consumer - 1), launch.name
          )
    by_layer_one = (1, 2, 3, 4)
    by_layer_three = (1, 1, 1, 2)
    backward_scenarios = (
        # [AG3] [AG2,C3] [AG1,RS3,C2] ... [RS0]
        (
            "staggered-one-layer",
            1,
            True,
            (2, 3, 4, 5),
            (1, 2, 3, 4),
            (3, 4, 5, 6),
        ),
        # Coalesce pairs of compute stages while preserving pipeline fill/drain.
        (
            "staggered-two-layers",
            2,
            True,
            (2, 2, 3, 3),
            (1, 2, 2, 3),
            (2, 3, 3, 4),
        ),
        # By-layer mode keeps each AG/compute/RS chain in one executable.
        (
            "by-layer-one-layer",
            1,
            False,
            by_layer_one,
            by_layer_one,
            by_layer_one,
        ),
        # Width three accepts a partial final group for L0.
        (
            "by-layer-three-layers",
            3,
            False,
            by_layer_three,
            by_layer_three,
            by_layer_three,
        ),
    )
    graphs = {"functional": backward, "dim": dim_split.backward_graph}
    for (collectives, graph), (name, width, pipeline, compute, ag, rs) in (
        itertools.product(graphs.items(), backward_scenarios)
    ):
      with self.subTest(name, collectives=collectives):
        chunked = split_backward_graph_by_layer(
            graph,
            n_layers=4,
            layers_per_executable=width,
            pipeline_collectives=pipeline,
        )
        layer_ids = (3, 2, 1, 0)
        self.assertEqual(
            chunked.layer_to_partition,
            dict(zip(layer_ids, compute, strict=True)),
        )
        self.assertEqual(
            chunked.collective_layer_to_partition["ag"],
            dict(zip(layer_ids, ag, strict=True)),
        )
        self.assertEqual(
            chunked.collective_layer_to_partition["rs"],
            dict(zip(layer_ids, rs, strict=True)),
        )
        self._assert_collective_chains_are_atomic(
            graph, chunked.partition_map
        )
        # An FP32 reduction carries the BF16 gradient across the boundary and
        # casts it in the RS executable.
        for node in graph.graph.nodes:
          if collectives_lib.is_reduce_scatter(node):
            cast = node.args[0]
            self.assertEqual(cast.meta["val"].dtype, torch.float32)
            self.assertEqual(
                cast.all_input_nodes[0].meta["val"].dtype, torch.bfloat16
            )
            self.assertEqual(
                chunked.partition_map[cast], chunked.partition_map[node]
            )

    # Pipelining only RS keeps each AG with its layer's compute.
    rs_only = split_backward_graph_by_layer(
        backward, n_layers=4, pipeline_collectives=True, pipeline_kinds=("rs",)
    )
    self.assertEqual(
        rs_only.collective_layer_to_partition["ag"], rs_only.layer_to_partition
    )
    self.assertEqual(
        rs_only.collective_layer_to_partition["rs"],
        {layer: part + 1 for layer, part in rs_only.layer_to_partition.items()},
    )

    # A reduce-scatter that is not a gradient reduction (like a TP activation
    # reduce-scatter): truncating a reduction's chain to its launch makes its
    # consumer ordinary compute. It stays with its inputs unless RS are
    # pipelined, which cannot move it.
    chains = collectives_lib.collect_collective_chains(backward)
    launch = next(n for n in chains if collectives_lib.is_reduce_scatter(n))
    chains[launch] = {launch}
    for pipelined_kinds in ((), ("ag",)):
      owners = graph_split_lib._collect_backward_collective_owners(
          chains, 4, pipelined_kinds
      )
      self.assertNotIn(launch, owners)
    with self.assertRaisesRegex(ValueError, "neither a parameter gather"):
      graph_split_lib._collect_backward_collective_owners(chains, 4, ("rs",))
    # On another process group (e.g. a context-parallel K/V gradient
    # reduce-scatter) it is not FSDP traffic: it stays with its inputs even
    # when RS are pipelined.
    group_index = [a.name for a in launch.target._schema.arguments].index(
        "group_name"
    )
    cp_args = (
        launch.args[:group_index]
        + ("cp_group",)
        + launch.args[group_index + 1 :]
    )
    fsdp_args, launch.args = launch.args, cp_args
    try:
      owners = graph_split_lib._collect_backward_collective_owners(
          chains, 4, ("ag", "rs")
      )
    finally:
      launch.args = fsdp_args
    self.assertNotIn(launch, owners)
    self.assertEqual(
        graph_split_lib._collective_group_name(launch),
        launch.args[group_index],
    )
    # A gather fed only by graph inputs on another process group (e.g. a
    # context-parallel K/V gather of activations saved from forward) is not a
    # parameter gather: it stays with its consumer layer as "act", is never
    # pipelined, and does not count as that layer's FSDP AG.
    chains = collectives_lib.collect_collective_chains(backward)
    fsdp_owners = graph_split_lib._collect_backward_collective_owners(
        chains, 4, ("ag", "rs")
    )
    gather = next(
        n
        for n, (kind, _) in fsdp_owners.items()
        if kind == "ag" and collectives_lib.is_gather(n)
    )
    gather_layer = fsdp_owners[gather][1]
    group_index = [a.name for a in gather.target._schema.arguments].index(
        "group_name"
    )
    fsdp_args = gather.args
    gather.args = (
        fsdp_args[:group_index] + ("cp_group",) + fsdp_args[group_index + 1 :]
    )
    try:
      for pipelined_kinds in ((), ("ag", "rs")):
        owners = graph_split_lib._collect_backward_collective_owners(
            chains, 4, pipelined_kinds
        )
        self.assertEqual(owners[gather], ("act", gather_layer))
      with self.assertRaisesRegex(
          ValueError, "requires AG and RS ownership for every layer"
      ):
        split_backward_graph_by_layer(
            backward, n_layers=4, pipeline_collectives=True
        )
      unpipelined = split_backward_graph_by_layer(backward, n_layers=4)
      self.assertEqual(
          unpipelined.partition_map[gather],
          unpipelined.layer_to_partition[gather_layer],
      )
    finally:
      gather.args = fsdp_args

    with self.assertRaisesRegex(ValueError, "at least one of pipeline_kinds"):
      split_backward_graph_by_layer(
          backward, n_layers=4, pipeline_collectives=True, pipeline_kinds=()
      )

    # A real Zero2-like trace has RS but no backward AG ownership.
    zero2_backward = self._trace_simple_fsdp(
        n_layers=2,
        fsdp_reshard_after_forward="never",
    ).backward_graph
    zero2_like = split_backward_graph_by_layer(
        zero2_backward,
        n_layers=2,
    )
    self.assertEmpty(zero2_like.collective_layer_to_partition["ag"])
    self.assertEqual(
        set(zero2_like.collective_layer_to_partition["rs"]),
        {0, 1},
    )
    self.assertEqual(
        zero2_like.collective_layer_to_partition["rs"],
        zero2_like.layer_to_partition,
    )
    self._assert_collective_chains_are_atomic(
        zero2_backward, zero2_like.partition_map
    )
    with self.assertRaisesRegex(
        ValueError, "requires AG and RS ownership for every layer"
    ):
      split_backward_graph_by_layer(
          zero2_backward,
          n_layers=2,
          pipeline_collectives=True,
      )

    # Missing layer ownership must fail instead of silently cutting by position.
    for node in backward.graph.nodes:
      node.meta.pop("custom", None)
    with self.assertRaisesRegex(ValueError, "compute metadata for every layer"):
      split_backward_graph_by_layer(backward, n_layers=4)

  def test_backward_fsdp_pipeline_keeps_bf16_reduce_cast_with_wait(self):
    """Keep ``dW -> RS(BF16) -> wait -> cast(FP32)`` in one executable."""
    gm = self._trace_simple_fsdp(
        n_layers=2,
        reduce_dtype=torch.bfloat16,
    ).backward_graph

    chunked = split_backward_graph_by_layer(
        gm,
        n_layers=2,
        pipeline_collectives=True,
    )

    reduce_casts = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function"
        and node.target is torch.ops.aten._to_copy.default
        and len(node.all_input_nodes) == 1
        and graph_split_lib.is_wait_tensor(node.all_input_nodes[0])
    ]
    self.assertLen(reduce_casts, 2)
    for cast in reduce_casts:
      wait = cast.all_input_nodes[0]
      self.assertEqual(chunked.partition_map[cast], chunked.partition_map[wait])

    # Also verify that when `_movedim_reduce_scatter_tensor` inserts a post-RS
    # view (`reshape` / `movedim`) between `wait_tensor` and the post-RS
    # `_to_copy` cast, both the view and the cast stay with `wait_tensor`.
    gm_with_post_rs_view = self._trace_simple_fsdp(
        n_layers=2,
        reduce_dtype=torch.bfloat16,
    ).backward_graph
    inserted_views = []
    for node in list(gm_with_post_rs_view.graph.nodes):
      if (
          node.op == "call_function"
          and node.target is torch.ops.aten._to_copy.default
          and len(node.all_input_nodes) == 1
          and graph_split_lib.is_wait_tensor(node.all_input_nodes[0])
      ):
        wait = node.all_input_nodes[0]
        with gm_with_post_rs_view.graph.inserting_before(node):
          view = gm_with_post_rs_view.graph.call_function(
              torch.ops.aten.view.default, (wait, list(wait.meta["val"].shape))
          )
          view.meta["val"] = wait.meta["val"]
        node.replace_input_with(wait, view)
        inserted_views.append((wait, view, node))
    gm_with_post_rs_view.recompile()

    chunked_view = split_backward_graph_by_layer(
        gm_with_post_rs_view,
        n_layers=2,
        pipeline_collectives=True,
    )
    self.assertLen(inserted_views, 2)
    for wait, view, cast in inserted_views:
      self.assertEqual(
          chunked_view.partition_map[view], chunked_view.partition_map[wait]
      )
      self.assertEqual(
          chunked_view.partition_map[cast], chunked_view.partition_map[wait]
      )

  def test_backward_fsdp_pipeline_keeps_row_folded_rs_view_and_cast_with_wait(
      self,
  ):
    """Real `_movedim_reduce_scatter_tensor` fold + bf16 cast stays atomic."""
    self.assertFalse(dist.is_initialized())
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
    try:
      mesh = DeviceMesh("cpu", [0, 1])
      with torch._subclasses.FakeTensorMode(allow_non_fake_inputs=True):
        model = _RowFoldedToyTransformer(n_layers=2, dtype=torch.bfloat16)
        annotate_module_fqns(model)
        model = data_parallel(
            model,
            device_mesh=mesh,
            mode="fully_shard",
            mp_policy=MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
            ),
        )
        inputs = torch.randn(2, 256, dtype=torch.bfloat16, requires_grad=True)
        traced = self._trace_toy_model(model=model, inputs=inputs)
    finally:
      dist.destroy_process_group()

    gm = self._apply_passes_and_split(
        traced, fsdp_reshard_after_forward="always"
    ).backward_graph
    folded_epilogues = []
    for node in gm.graph.nodes:
      if (
          node.op == "call_function"
          and node.target is torch.ops.aten._to_copy.default
          and len(node.all_input_nodes) == 1
          and _is_view(node.all_input_nodes[0])
      ):
        view = node.all_input_nodes[0]
        if len(view.all_input_nodes) == 1 and graph_split_lib.is_wait_tensor(
            view.all_input_nodes[0]
        ):
          folded_epilogues.append((view.all_input_nodes[0], view, node))
    self.assertLen(folded_epilogues, 2)

    chunked = split_backward_graph_by_layer(
        gm, n_layers=2, pipeline_collectives=True
    )
    for wait, view, cast in folded_epilogues:
      self.assertEqual(chunked.partition_map[view], chunked.partition_map[wait])
      self.assertEqual(chunked.partition_map[cast], chunked.partition_map[wait])

  def test_reduce_scatter_chain_stops_at_compute(self):
    """Compute after an RS wait stays out of its chain and fails closed."""
    gm = self._trace_simple_fsdp(
        n_layers=2,
        reduce_dtype=torch.bfloat16,
    ).backward_graph
    graph = gm.graph
    reduce_casts = [
        node
        for node in graph.nodes
        if node.op == "call_function"
        and node.target is torch.ops.aten._to_copy.default
        and len(node.all_input_nodes) == 1
        and graph_split_lib.is_wait_tensor(node.all_input_nodes[0])
    ]
    self.assertLen(reduce_casts, 2)
    cast = reduce_casts[0]
    wait = cast.all_input_nodes[0]
    with graph.inserting_before(cast):
      mul = graph.call_function(torch.ops.aten.mul.Tensor, (wait, 2.0))
    mul.meta["val"] = wait.meta["val"]
    cast.replace_input_with(wait, mul)
    gm.recompile()

    chains = collectives_lib.collect_collective_chains(gm)
    chain = next(chain for chain in chains.values() if wait in chain)
    self.assertNotIn(mul, chain)
    self.assertNotIn(cast, chain)
    with self.assertRaisesRegex(
        ValueError,
        "reverse dependency|neither a parameter gather nor a gradient"
        " reduction",
    ):
      split_backward_graph_by_layer(gm, n_layers=2, pipeline_collectives=True)

  def test_fsdp_pipeline_with_ep_collectives(self):
    """EP collectives stay in their layer while MoE FSDP collectives pipeline.

    Verifies both distinct (``ep_pg``) and aliased (``fsdp_pg``, when
    ``ep_degree == world_size``) process groups, with 1 and 2 layers per
    executable:
    - Expert FSDP parameter gathers and gradient reductions carry
      ``"EP": "compute"`` from ``annotate_moe_ep_regions`` and MUST still be
      pipelined one executable ahead / behind.
    - EP dispatcher collectives (``"EP": "dispatch"`` / ``"combine"`` on
      ``layers.N.moe.routed_experts``) and int32 count gathers MUST stay in
      their layer's compute partition.
    """
    for ep_group in ("ep_pg", "fsdp_pg"):
      for layers_per_exec in (1, 2):
        with self.subTest(ep_group=ep_group, layers_per_exec=layers_per_exec):
          self._assert_fsdp_pipeline_with_ep_collectives(
              ep_group, layers_per_exec
          )

  def _assert_fsdp_pipeline_with_ep_collectives(
      self, ep_group: str, layers_per_exec: int
  ):
    n_layers = 4
    graph = torch.fx.Graph()
    grad_out = graph.placeholder("grad_out")
    grad_out.meta["val"] = torch.zeros((4, 8), dtype=torch.bfloat16)
    saved_scores = graph.placeholder("saved_scores")
    saved_scores.meta["val"] = torch.zeros((4, 2), dtype=torch.bfloat16)
    saved_counts = graph.placeholder("saved_counts")
    saved_counts.meta["val"] = torch.zeros((4,), dtype=torch.int32)
    dense_params = []
    expert_params = []
    for i in range(n_layers):
      p = graph.placeholder(f"dense_param_{i}")
      p.meta["val"] = torch.zeros((4, 8), dtype=torch.bfloat16)
      dense_params.append(p)
      ep_p = graph.placeholder(f"expert_param_{i}")
      ep_p.meta["val"] = torch.zeros((4, 8), dtype=torch.bfloat16)
      expert_params.append(ep_p)

    grad_outputs = []
    cur = grad_out
    ep_nodes: dict[int, list[torch.fx.Node]] = {i: [] for i in range(n_layers)}
    layer_compute: dict[int, torch.fx.Node] = {}
    fsdp_ags: dict[int, list[torch.fx.Node]] = {i: [] for i in range(n_layers)}
    fsdp_rss: dict[int, list[torch.fx.Node]] = {i: [] for i in range(n_layers)}

    for layer in reversed(range(n_layers)):
      fqn_dense = f"layers.{layer}.mlp"
      fqn_experts = f"layers.{layer}.moe.routed_experts.inner_experts"
      # In production, TpuAllToAllTokenDispatcher is not an nn.Module so its
      # nodes carry the enclosing routed_experts FQN with EP dispatch/combine.
      fqn_routed = f"layers.{layer}.moe.routed_experts"

      # Dense FSDP parameter gather.
      w_ag = graph.call_function(
          torch.ops.tpu._all_gather_dim.default,
          args=(dense_params[layer], 0, 2, "fsdp_pg"),
      )
      w_ag.meta["val"] = torch.zeros((8, 8), dtype=torch.bfloat16)
      w_ag.meta["custom"] = {"module_fqn": fqn_dense}

      # Expert FSDP parameter gather inside MoE.forward ("EP": "compute").
      ew_ag = graph.call_function(
          torch.ops.tpu._all_gather_dim.default,
          args=(expert_params[layer], 0, 2, "efsdp_pg"),
      )
      ew_ag.meta["val"] = torch.zeros((8, 8), dtype=torch.bfloat16)
      ew_ag.meta["custom"] = {"module_fqn": fqn_experts, "EP": "compute"}
      fsdp_ags[layer] = [w_ag, ew_ag]

      # Recomputed float EP gather (fed only by saved residual placeholder).
      scores_ag = graph.call_function(
          torch.ops.tpu._all_gather_dim.default,
          args=(saved_scores, 0, 2, ep_group),
      )
      scores_ag.meta["val"] = torch.zeros((8, 2), dtype=torch.bfloat16)
      scores_ag.meta["custom"] = {"module_fqn": fqn_routed, "EP": "dispatch"}

      # Recomputed int32 EP count gather (fed only by saved placeholder).
      counts_ag = graph.call_function(
          torch.ops.tpu._all_gather_dim.default,
          args=(saved_counts, 0, 2, ep_group),
      )
      counts_ag.meta["val"] = torch.zeros((8,), dtype=torch.int32)
      counts_ag.meta["custom"] = {"module_fqn": fqn_routed, "EP": "dispatch"}

      # RoE combine backward: float all-gather depending on upstream grad.
      roe_bwd_ag = graph.call_function(
          torch.ops.tpu._all_gather_dim.default, args=(cur, 0, 2, ep_group)
      )
      roe_bwd_ag.meta["val"] = torch.zeros((8, 8), dtype=torch.bfloat16)
      roe_bwd_ag.meta["custom"] = {"module_fqn": fqn_routed, "EP": "combine"}

      # Layer compute consuming dense + expert FSDP AGs and EP gathers.
      comp = graph.call_function(
          torch.ops.aten.add.Tensor, args=(roe_bwd_ag, w_ag)
      )
      comp.meta["val"] = torch.zeros((8, 8), dtype=torch.bfloat16)
      comp.meta["custom"] = {"module_fqn": fqn_dense}
      comp_e = graph.call_function(
          torch.ops.aten.add.Tensor, args=(comp, ew_ag)
      )
      comp_e.meta["val"] = torch.zeros((8, 8), dtype=torch.bfloat16)
      comp_e.meta["custom"] = {"module_fqn": fqn_experts, "EP": "compute"}
      use_scores = graph.call_function(
          torch.ops.aten.sum.default, args=(scores_ag,)
      )
      use_scores.meta["val"] = torch.zeros((), dtype=torch.bfloat16)
      use_scores.meta["custom"] = {"module_fqn": fqn_dense}
      use_counts = graph.call_function(
          torch.ops.aten.sum.default, args=(counts_ag,)
      )
      use_counts.meta["val"] = torch.zeros((), dtype=torch.int64)
      use_counts.meta["custom"] = {"module_fqn": fqn_dense}
      comp2 = graph.call_function(
          torch.ops.aten.add.Tensor, args=(comp_e, use_scores)
      )
      comp2.meta["val"] = torch.zeros((8, 8), dtype=torch.bfloat16)
      comp2.meta["custom"] = {"module_fqn": fqn_dense}
      comp3 = graph.call_function(
          torch.ops.aten.add.Tensor, args=(comp2, use_counts)
      )
      comp3.meta["val"] = torch.zeros((8, 8), dtype=torch.bfloat16)
      comp3.meta["custom"] = {"module_fqn": fqn_dense}
      layer_compute[layer] = comp3

      # RoE dispatch backward: float reduce-scatter producing downstream grad.
      roe_bwd_rs = graph.call_function(
          torch.ops.tpu._reduce_scatter_dim.default,
          args=(comp3, 0, 2, "sum", ep_group),
      )
      roe_bwd_rs.meta["val"] = torch.zeros((4, 8), dtype=torch.bfloat16)
      roe_bwd_rs.meta["custom"] = {"module_fqn": fqn_routed, "EP": "dispatch"}

      # Dense FSDP gradient reduce-scatter.
      w_rs = graph.call_function(
          torch.ops.tpu._reduce_scatter_dim.default,
          args=(comp3, 0, 2, "avg", "fsdp_pg"),
      )
      w_rs.meta["val"] = torch.zeros((4, 8), dtype=torch.bfloat16)
      w_rs.meta["custom"] = {"module_fqn": fqn_dense}

      # Expert FSDP gradient reduce-scatter ("EP": "compute").
      ew_rs = graph.call_function(
          torch.ops.tpu._reduce_scatter_dim.default,
          args=(comp3, 0, 2, "avg", "efsdp_pg"),
      )
      ew_rs.meta["val"] = torch.zeros((4, 8), dtype=torch.bfloat16)
      ew_rs.meta["custom"] = {"module_fqn": fqn_experts, "EP": "compute"}

      fsdp_rss[layer] = [w_rs, ew_rs]
      grad_outputs.extend([w_rs, ew_rs])
      ep_nodes[layer] = [scores_ag, counts_ag, roe_bwd_ag, roe_bwd_rs]
      cur = roe_bwd_rs

    graph.output((cur, *grad_outputs))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    split = split_backward_graph_by_layer(
        gm,
        n_layers=n_layers,
        layers_per_executable=layers_per_exec,
        pipeline_collectives=True,
    )
    pm = split.partition_map
    for layer in reversed(range(n_layers)):
      lp = pm[layer_compute[layer]]
      # Dense and expert ("EP": "compute") FSDP collectives must both pipeline.
      for ag in fsdp_ags[layer]:
        self.assertEqual(pm[ag], pm[fsdp_ags[layer][0]], msg=ag.name)
      for rs in fsdp_rss[layer]:
        self.assertEqual(pm[rs], pm[fsdp_rss[layer][0]], msg=rs.name)
      if layers_per_exec == 1:
        for ag in fsdp_ags[layer]:
          self.assertEqual(pm[ag], lp - 1, msg=f"{ag.name} in layer {layer}")
        for rs in fsdp_rss[layer]:
          self.assertEqual(pm[rs], lp + 1, msg=f"{rs.name} in layer {layer}")
      else:
        # With lpe=2 and n_layers=4, layers (3, 2) and (1, 0) share executables:
        # the first layer in each pair prefetches AGs into lp - 1 and the last
        # layer drains RSs into lp + 1.
        expected_ag = lp - 1 if layer in (3, 1) else lp
        expected_rs = lp + 1 if layer in (2, 0) else lp
        for ag in fsdp_ags[layer]:
          self.assertEqual(
              pm[ag], expected_ag, msg=f"{ag.name} in layer {layer}"
          )
        for rs in fsdp_rss[layer]:
          self.assertEqual(
              pm[rs], expected_rs, msg=f"{rs.name} in layer {layer}"
          )
      # Every EP dispatcher collective stays in its layer's compute partition.
      for ep_node in ep_nodes[layer]:
        self.assertEqual(
            pm[ep_node], lp, msg=f"{ep_node.name} in layer {layer}"
        )


if __name__ == "__main__":
  absltest.main()
