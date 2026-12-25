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
from torchtitan.experiments.tpu.graph_trainer.config import (
    GraphSplitterConfig,
    validate_graph_split_pin_options,
)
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
from torchtitan.experiments.tpu.graph_trainer.tests.fake_splash_ops import (
    _SplashCore,
    _STOCK_STYLE_SPLASH,
)
from torchtitan.experiments.tpu.graph_trainer.split_cpu_offload import (
    thread_host_offload_donors,
)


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


# CPU stand-ins with TorchTPU's schemas, so SimpleFSDP traces its dim-d
# collectives off TPU and the traced graphs run on real CPU tensors. The
# registration is process-global and lasts for the whole pytest process: any
# other test that runs these ops on CPU tensors gets these fakes (a cat and a
# chunk, not real collectives) instead of a missing-kernel error.
if not hasattr(torch.ops.tpu, "_all_gather_dim"):
  for _impl in (_all_gather_dim, _reduce_scatter_dim):
    torch.library.custom_op(
        f"tpu::{_impl.__name__}", mutates_args=()
    )(_impl).register_fake(_impl)
else:
  # TorchTPU defines these ops with device and Meta kernels only; add CPU
  # kernels where it has none.
  _TPU_CPU_STAND_INS = torch.library.Library("tpu", "IMPL")
  for _impl in (_all_gather_dim, _reduce_scatter_dim):
    if not torch._C._dispatch_has_kernel_for_dispatch_key(
        getattr(torch.ops.tpu, _impl.__name__).default.name(), "CPU"
    ):
      _TPU_CPU_STAND_INS.impl(_impl.__name__, _impl, "CPU")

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


class _DeepToyLayer(nn.Module):
  """A layer with several compute nodes, so pin fractions can differ."""

  def __init__(self) -> None:
    super().__init__()
    self.linear = nn.Linear(8, 8, bias=False)

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    hidden = self.linear(inputs)
    for _ in range(3):
      hidden = torch.relu(torch.sin(hidden) * inputs + hidden)
    return hidden


class _DeepToyTransformer(nn.Module):

  def __init__(self, n_layers: int) -> None:
    super().__init__()
    self.layers = nn.ModuleList(_DeepToyLayer() for _ in range(n_layers))

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    inputs = torch.sin(inputs)
    for layer in self.layers:
      inputs = layer(inputs)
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



def _fake_fp8_pre_op():
  """A test-only op named like the pre-quantized FP8 expert ops (``tt_experts::fp8_*_pre``).

  Not one of the real op names: defining a real one here with a fake schema
  would collide with ``@pallas.jax_op`` when the FP8 kernels are imported
  later in the same process.
  """
  if not hasattr(torch.ops.tt_experts, "fp8_test_only_pre"):
    torch.library.define(
        "tt_experts::fp8_test_only_pre",
        "(Tensor x, Tensor w1_bf16, Tensor w13_q) -> Tensor",
    )
  return torch.ops.tt_experts.fp8_test_only_pre.default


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
            async_compile=False,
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

  def test_async_compile_reaches_every_compile_pass(self):
    """``graph_split.async_compile`` is checked and passed to each compile."""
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
            async_compile=True,
        ),
        n_layers=3,
    )

    with (
        mock.patch.object(
            graph_split_lib, "check_async_compile_supported"
        ) as check_supported,
        mock.patch.object(
            graph_split_lib, "tpu_backend_compile_pass"
        ) as compile_pass,
        mock.patch.object(
            graph_split_lib, "tpu_backend_compile_partitioned_pass"
        ) as compile_partitioned,
    ):
      splitter.split_and_compile(traced)

    check_supported.assert_called_once_with()
    compile_partitioned.assert_not_called()
    self.assertEqual(compile_pass.call_count, 2)
    for call in compile_pass.call_args_list:
      self.assertIs(call.kwargs["async_compile"], True)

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
              async_compile=False,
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

  def test_expert_all_gathers_under_splash_skips_dead_prequant_bf16(self):
    """Non-scan path: a BF16 gather read only by fp8_*_pre is not joined."""
    gm, nodes = self._attention_moe_graph(ep_token_gather=False)
    moe, weight = nodes["moe"], nodes["weight_gather"]
    moe.target = _fake_fp8_pre_op()
    moe.args = (moe.args[0], weight, weight)
    under_splash_lib.apply_expert_all_gathers_under_splash(gm)
    self.assertEmpty(
        [n for n in gm.graph.nodes if n.target is _optimization_barrier]
    )
    self.assertEqual(list(weight.users), [moe])

  def test_view_ops_are_recognized_by_is_view(self):
    # `transpose` matches by name; `unfold` and `as_strided` only via is_view.
    for op in (
        torch.ops.aten.transpose.int,
        torch.ops.aten.unfold.default,
        torch.ops.aten.as_strided.default,
    ):
      self.assertTrue(under_splash_lib._is_view_op(op), op)
    self.assertFalse(under_splash_lib._is_view_op(torch.ops.aten.add.Tensor))
    # Multi-output views return a tuple the barrier walk must not wrap.
    for op in (torch.ops.aten.split.Tensor, torch.ops.aten.unbind.int):
      self.assertFalse(under_splash_lib._is_view_op(op), op)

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

  def test_scan_expert_all_gathers_under_attn_fp8_min_bytes_and_skips_dead_bf16(
      self,
  ):
    """1-byte FP8 weights use BF16-equivalent size; dead BF16 prequant inputs are skipped."""
    # Register a lightweight custom op matching the tt_experts::fp8_*_pre naming
    # used by pre-quantized FP8 grouped matmuls.
    fp8_pre_op = _fake_fp8_pre_op()

    graph = torch.fx.Graph()
    act = torch.empty(4, 8, dtype=torch.bfloat16)
    x_ph = graph.placeholder("x")
    x_ph.meta["val"] = act
    w_bf16_shard = graph.placeholder("w_bf16_shard")
    w_bf16_shard.meta["val"] = torch.empty(4, 1024, dtype=torch.bfloat16)
    w_fp8_shard = graph.placeholder("w_fp8_shard")
    w_fp8_shard.meta["val"] = torch.empty(4, 1024, dtype=torch.float8_e4m3fn)
    wq_bf16_shard = graph.placeholder("wq_bf16_shard")
    wq_bf16_shard.meta["val"] = torch.empty(2, 1024, dtype=torch.bfloat16)

    splash = graph.call_function(
        _STOCK_STYLE_SPLASH._opoverload, args=(x_ph, x_ph, x_ph)
    )
    splash.meta["val"] = (act, act)
    anchor = graph.call_function(operator.getitem, args=(splash, 0))
    anchor.meta["val"] = act

    # Three FQN-less all-gathers (simulating scan_body functional_call):
    # 1) BF16 expert weight (8 * 1024 * 2 = 16 KiB) feeding ONLY fp8_*_pre -> skip!
    ag_bf16 = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(w_bf16_shard, 2, "efsdp"),
    )
    ag_bf16.meta["val"] = torch.empty(8, 1024, dtype=torch.bfloat16)
    w_bf16 = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default, args=(ag_bf16,)
    )
    w_bf16.meta["val"] = torch.empty(8, 1024, dtype=torch.bfloat16)

    # 2) FP8 expert weight (8 * 1024 * 1 = 8 KiB, BF16-equiv 16 KiB >= 12 KiB) -> anchor!
    ag_fp8 = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(w_fp8_shard, 2, "efsdp"),
    )
    ag_fp8.meta["val"] = torch.empty(8, 1024, dtype=torch.float8_e4m3fn)
    w_fp8 = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default, args=(ag_fp8,)
    )
    w_fp8.meta["val"] = torch.empty(8, 1024, dtype=torch.float8_e4m3fn)

    # 3) Smaller BF16 dense weight (4 * 1024 * 2 = 8 KiB < 12 KiB) -> skip!
    ag_wq = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(wq_bf16_shard, 2, "fsdp"),
    )
    ag_wq.meta["val"] = torch.empty(4, 1024, dtype=torch.bfloat16)
    wq_bf16 = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default, args=(ag_wq,)
    )
    wq_bf16.meta["val"] = torch.empty(4, 1024, dtype=torch.bfloat16)

    moe_out = graph.call_function(fp8_pre_op, args=(anchor, w_bf16, w_fp8))
    moe_out.meta["val"] = act
    dense_out = graph.call_function(
        torch.ops.aten.add.Tensor, args=(moe_out, wq_bf16)
    )
    dense_out.meta["val"] = act
    graph.output((dense_out,))

    sub_gm = torch.fx.GraphModule(nn.Module(), graph)
    outer_gm = self._wrap_in_scan(sub_gm)
    under_splash_lib.apply_scan_expert_all_gathers_under_attn(
        outer_gm, min_bytes=12 * 1024
    )
    (barrier,) = [
        n for n in sub_gm.graph.nodes if n.target is _optimization_barrier
    ]
    # Only the live FP8 weight is anchored with Splash; dead BF16 prequant
    # weight stays outside the barrier so XLA DCE drops it, and smaller BF16
    # dense weight stays below min_bytes.
    self.assertEqual(barrier.args, (anchor, w_fp8))
    self.assertNotIn(w_bf16, barrier.args)
    self.assertNotIn(wq_bf16, barrier.args)

  def test_prequant_bf16_weight_through_alias_detach_and_dead_views(self):
    """A BF16 weight read only by fp8_*_pre is ignored through alias/detach views.

    `_ChunkWeight.apply` (ep_token_chunks >= 2) reaches the FP8 op through
    alias/detach nodes, and tracing can leave views nobody reads. Neither makes
    the BF16 value live. A real reader (here an add) still does.
    """
    fp8_pre_op = _fake_fp8_pre_op()

    def build(extra_reader):
      graph = torch.fx.Graph()
      x = graph.placeholder("x")
      x.meta["val"] = torch.empty(4, 8, dtype=torch.bfloat16)
      w = graph.placeholder("w_bf16")
      w.meta["val"] = torch.empty(8, 1024, dtype=torch.bfloat16)
      wq = graph.placeholder("w_fp8")
      wq.meta["val"] = torch.empty(8, 1024, dtype=torch.float8_e4m3fn)
      alias = graph.call_function(torch.ops.aten.alias.default, args=(w,))
      detach = graph.call_function(torch.ops.aten.detach.default, args=(alias,))
      graph.call_function(torch.ops.aten.view.default, args=(w, [8192]))
      out = graph.call_function(fp8_pre_op, args=(x, detach, wq))
      if extra_reader:
        out = graph.call_function(torch.ops.aten.add.Tensor, args=(out, w))
      graph.output((out,))
      return w

    self.assertTrue(under_splash_lib._is_ignored_prequant_weight(build(False)))
    self.assertFalse(under_splash_lib._is_ignored_prequant_weight(build(True)))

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

  def _barrier_nodes(self, chunked):
    barriers = []
    for call in chunked.module.graph.nodes:
      if call.op != "call_module":
        continue
      child = chunked.module.get_submodule(call.target)
      child.graph.lint()
      barriers.extend(
          (call.target, n)
          for n in child.graph.nodes
          if n.op == "call_function" and n.target is _optimization_barrier
      )
    return barriers

  def _barrier_count(self, chunked):
    return len(self._barrier_nodes(chunked))

  def _assert_barrier_wiring(self, pinned, unpinned):
    """Each barrier output feeds exactly the original users of its input.

    For every barrier, its inputs (pivot first, then the pinned waits) are read
    only by the barrier, ``getitem(barrier, i)`` exists once per input, and its
    users are (by node name) the users of ``barrier.args[i]`` in the unpinned
    split, so no value is swapped even when shapes match.
    """
    wired = 0
    for call in pinned.module.graph.nodes:
      if call.op != "call_module":
        continue
      child = pinned.module.get_submodule(call.target)
      ref = {
          n.name: n
          for n in unpinned.module.get_submodule(call.target).graph.nodes
      }
      for barrier in child.graph.nodes:
        if barrier.target is not _optimization_barrier:
          continue
        outs = {}
        for user in barrier.users:
          self.assertIs(user.target, operator.getitem)
          self.assertIs(user.args[0], barrier)
          self.assertNotIn(user.args[1], outs)
          outs[user.args[1]] = user
        self.assertEqual(sorted(outs), list(range(len(barrier.args))))
        for i, value in enumerate(barrier.args):
          self.assertEqual(set(value.users), {barrier})
          self.assertEqual(
              outs[i].meta["val"].shape, value.meta["val"].shape
          )
          self.assertEqual(
              {u.name for u in outs[i].users},
              {u.name for u in ref[value.name].users},
          )
          wired += 1
    return wired

  def _assert_rs_hoisted_to_start(self, chunked):
    """Pinned reductions' launch chains lead each child with a barrier.

    In each child with a barrier, the launches of the pinned reductions (the
    collective producers of ``barrier.args[1:]``) and their non-placeholder
    inputs all sit before the first node that is not a placeholder, not one of
    them, and not in the pre-launch chain of a parameter gather (one whose
    pre-launch nodes feed only that gather), i.e. right after the placeholders
    and any leading in-layer parameter gathers. The launches also follow every
    parameter gather launch of the child's first-executed backward layer.
    """
    checked = 0
    for target, barrier in self._barrier_nodes(chunked):
      nodes = list(chunked.module.get_submodule(target).graph.nodes)

      def pre_launch(roots):
        out, stack = set(), list(roots)
        while stack:
          n = stack.pop()
          if n.op == "placeholder" or n in out:
            continue
          out.add(n)
          stack.extend(n.all_input_nodes)
        return out

      launches = [
          w
          if graph_split_lib.is_collective(w)
          else graph_split_lib.collective_producer(w)
          for w in barrier.args[1:]
      ]
      for launch in launches:
        self.assertTrue(graph_split_lib.is_reduce_scatter(launch))
      rs_chains = pre_launch(launches)
      gather_chains = set()
      for gather in nodes:
        if not graph_split_lib.is_gather(gather):
          continue
        chain_nodes = pre_launch([gather])
        if all(
            set(n.users) <= chain_nodes
            for n in chain_nodes
            if n is not gather
        ):
          gather_chains |= chain_nodes
      first_other = next(
          i
          for i, n in enumerate(nodes)
          if n.op != "placeholder"
          and n not in rs_chains
          and n not in gather_chains
      )
      for n in rs_chains:
        self.assertLess(nodes.index(n), first_other, n.name)
        checked += 1
      # First-executed layer's parameter gathers are issued first.
      first_layer = max(
          (
              lid
              for lid, part in chunked.layer_to_partition.items()
              if f"submod_{part}" == target
          ),
          default=-1,
      )
      in_layer_gathers = [
          nodes.index(graph_split_lib.collective_producer(n))
          for n in nodes
          if graph_split_lib.is_wait_tensor(n)
          and graph_split_lib.collective_producer(n) in gather_chains
          and any(u.op != "output" for u in n.users)
          and (
              first_layer < 0
              or any(
                  graph_split_lib._get_layer_id(u) == first_layer
                  for u in n.users
                  if u.op != "output"
              )
          )
      ]
      for launch in launches:
        self.assertGreater(
            nodes.index(launch), max(in_layer_gathers, default=-1), launch.name
        )
    return checked

  def _assert_no_pin_meta(self, gm):
    keys = (
        graph_split_lib._HOIST_META,
        graph_split_lib._LOCAL_GATHER_META,
        graph_split_lib._BWD_RS_META,
    )
    for node in gm.graph.nodes:
      for key in keys:
        self.assertNotIn(key, node.meta)
    for mod in gm.children():
      if isinstance(mod, torch.fx.GraphModule):
        self._assert_no_pin_meta(mod)

  def test_prefetch_pin_fraction_pins_prefetched_gather_waits(self):
    """prefetch_pin_fraction pins prefetched gathers without changing values."""
    base_split = self._trace_simple_fsdp(
        n_layers=4, model_cls=_DeepToyTransformer
    )
    unpinned = split_forward_graph_by_layer(
        base_split.forward_graph,
        1,
        prefetch_parameter_gathers=True,
    )
    self.assertEqual(self._barrier_count(unpinned), 0)
    expected_out = unpinned.module(*base_split.forward_example_inputs)

    positions = {}
    for frac in (0.3, 0.5, 0.9):
      with self.subTest(frac=frac):
        split = self._trace_simple_fsdp(
            n_layers=4, model_cls=_DeepToyTransformer
        )
        chunked = split_forward_graph_by_layer(
            split.forward_graph,
            1,
            prefetch_parameter_gathers=True,
            prefetch_pin_fraction=frac,
        )
        self.assertGreater(self._assert_barrier_wiring(chunked, unpinned), 0)
        barriers = self._barrier_nodes(chunked)
        self.assertGreater(len(barriers), 0)
        self._assert_no_pin_meta(split.forward_graph)
        self._assert_no_pin_meta(chunked.module)
        # Barrier inputs past index 0 must be collective waits/outputs.
        for _, barrier in barriers:
          self.assertGreater(len(barrier.args), 1)
          for arg in barrier.args[1:]:
            self.assertTrue(graph_split_lib.is_wait_tensor(arg))
        actual_out = chunked.module(*split.forward_example_inputs)
        self.assertLen(actual_out, len(expected_out))
        for a, b in zip(actual_out, expected_out):
          self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
        first_target, first_barrier = barriers[0]
        child_nodes = list(
            chunked.module.get_submodule(first_target).graph.nodes
        )
        positions[frac] = child_nodes.index(first_barrier)
    self.assertLessEqual(positions[0.3], positions[0.5])
    self.assertLessEqual(positions[0.5], positions[0.9])
    self.assertLess(positions[0.3], positions[0.9])

  def test_pin_supports_single_op_tpu_dim_collectives(self):
    """Single-op tpu::_all_gather_dim / _reduce_scatter_dim are pinned too."""
    fwd_unpinned_split = self._trace_simple_fsdp(
        n_layers=4, dim_collectives=True
    )
    fwd_unpinned = split_forward_graph_by_layer(
        fwd_unpinned_split.forward_graph, 1, prefetch_parameter_gathers=True
    )
    fwd_split = self._trace_simple_fsdp(n_layers=4, dim_collectives=True)
    fwd = split_forward_graph_by_layer(
        fwd_split.forward_graph,
        1,
        prefetch_parameter_gathers=True,
        prefetch_pin_fraction=0.5,
    )
    fwd_barriers = self._barrier_nodes(fwd)
    self.assertGreater(len(fwd_barriers), 0)
    self.assertGreater(self._assert_barrier_wiring(fwd, fwd_unpinned), 0)
    for _, barrier in fwd_barriers:
      for arg in barrier.args[1:]:
        self.assertEqual(graph_split_lib.op_name(arg), "tpu::_all_gather_dim")
    torch.manual_seed(0)
    fwd_real_inputs = tuple(
        torch.randn(t.shape, dtype=t.dtype)
        if isinstance(t, torch.Tensor)
        else t
        for t in fwd_split.forward_example_inputs
    )
    for a, b in zip(
        fwd.module(*fwd_real_inputs), fwd_unpinned.module(*fwd_real_inputs)
    ):
      if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b)

    bwd_unpinned_split = self._trace_simple_fsdp(
        n_layers=4, dim_collectives=True
    )
    bwd_unpinned = split_backward_graph_by_layer(
        bwd_unpinned_split.backward_graph,
        n_layers=4,
        layers_per_executable=1,
        pipeline_collectives=True,
    )
    bwd_split = self._trace_simple_fsdp(n_layers=4, dim_collectives=True)
    bwd = split_backward_graph_by_layer(
        bwd_split.backward_graph,
        n_layers=4,
        layers_per_executable=1,
        pipeline_collectives=True,
        pin_deferred_rs_fraction=0.5,
    )
    bwd_barriers = self._barrier_nodes(bwd)
    self.assertGreater(len(bwd_barriers), 0)
    self.assertGreater(self._assert_barrier_wiring(bwd, bwd_unpinned), 0)
    self.assertGreater(self._assert_rs_hoisted_to_start(bwd), 0)
    for _, barrier in bwd_barriers:
      for arg in barrier.args[1:]:
        self.assertEqual(
            graph_split_lib.op_name(arg), "tpu::_reduce_scatter_dim"
        )
    torch.manual_seed(1)
    bwd_real_inputs = tuple(
        torch.randn(t.shape, dtype=t.dtype)
        if isinstance(t, torch.Tensor)
        else t
        for t in bwd_split.backward_example_inputs
    )
    for a, b in zip(
        bwd.module(*bwd_real_inputs), bwd_unpinned.module(*bwd_real_inputs)
    ):
      if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b)

  def test_pin_waits_to_pivot_pins_waits_already_before_pivot(self):
    """Waits that already precede the pivot in FX order are still pinned."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    w = graph.placeholder("w")
    x.meta["val"] = torch.empty(4, 4)
    w.meta["val"] = torch.empty(2, 4)
    ag = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(w, 2, "0"),
    )
    ag.meta["val"] = torch.empty(4, 4)
    wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default, args=(ag,)
    )
    wait.meta["val"] = torch.empty(4, 4)
    # Downstream view of wait that precedes the compute pivot.
    view = graph.call_function(torch.ops.aten.view.default, args=(wait, [16]))
    view.meta["val"] = torch.empty(16)
    c1 = graph.call_function(torch.ops.aten.add.Tensor, args=(x, x))
    c1.meta["val"] = torch.empty(4, 4)
    c2 = graph.call_function(torch.ops.aten.mul.Tensor, args=(c1, x))
    c2.meta["val"] = torch.empty(4, 4)
    c3 = graph.call_function(torch.ops.aten.add.Tensor, args=(c2, x))
    c3.meta["val"] = torch.empty(4, 4)
    graph.output((c3, view))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    pinned = graph_split_lib._pin_waits_to_pivot(gm, [ag], 0.5)
    gm.graph.lint()
    gm.recompile()
    self.assertEqual(pinned, 1)
    nodes = list(gm.graph.nodes)
    barriers = [
        n
        for n in nodes
        if n.op == "call_function" and n.target is _optimization_barrier
    ]
    self.assertLen(barriers, 1)
    self.assertIn(wait, barriers[0].args)
    # ``view`` moved after the barrier and now reads the barrier's output.
    self.assertGreater(nodes.index(view), nodes.index(barriers[0]))
    self.assertEqual(view.args[0].target, operator.getitem)
    self.assertIs(view.args[0].args[0], barriers[0])

  def test_pin_pivot_skips_ao_transfer_and_mismatched_device_nodes(self):
    """_pin_pivot never selects AO offload nodes or mismatched-device values."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    w = graph.placeholder("w")
    x.meta["val"] = torch.empty(4, 4, device="meta")
    w.meta["val"] = torch.empty(2, 4, device="meta")
    ag = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(w, 2, "0"),
    )
    ag.meta["val"] = torch.empty(4, 4, device="meta")
    wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default, args=(ag,)
    )
    wait.meta["val"] = torch.empty(4, 4, device="meta")
    # CPU-device compute node (simulating an AO host-offload tensor) must be
    # ignored even though it sits at frac=0.5 of the graph.
    cpu_op = graph.call_function(torch.ops.aten.add.Tensor, args=(x, x))
    cpu_op.meta["val"] = torch.empty(4, 4, device="cpu")
    cpu_use = graph.call_function(torch.ops.aten.mul.Tensor, args=(cpu_op, x))
    cpu_use.meta["val"] = torch.empty(4, 4, device="cpu")
    dev_op = graph.call_function(torch.ops.aten.mul.Tensor, args=(x, x))
    dev_op.meta["val"] = torch.empty(4, 4, device="meta")
    dev_out = graph.call_function(torch.ops.aten.add.Tensor, args=(dev_op, x))
    dev_out.meta["val"] = torch.empty(4, 4, device="meta")
    graph.output((dev_out, cpu_use, wait))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    pinned = graph_split_lib._pin_waits_to_pivot(gm, [ag], 0.5)
    gm.graph.lint()
    self.assertEqual(pinned, 1)
    barriers = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is _optimization_barrier
    ]
    self.assertLen(barriers, 1)
    self.assertIs(barriers[0].args[0], dev_op)

  def test_backward_pin_deferred_rs_hoists_and_pins_waits(self):
    """pin_deferred_rs_fraction hoists, pins, and preserves backward values."""
    base_split = self._trace_simple_fsdp(n_layers=4)
    unpinned = split_backward_graph_by_layer(
        base_split.backward_graph,
        n_layers=4,
        layers_per_executable=1,
        pipeline_collectives=True,
    )
    self.assertEqual(self._barrier_count(unpinned), 0)
    expected_out = unpinned.module(*base_split.backward_example_inputs)

    counts = {}
    for frac, max_bytes in ((0.4, 0), (0.75, 1), (0.75, 1 << 40)):
      with self.subTest(frac=frac, max_bytes=max_bytes):
        split = self._trace_simple_fsdp(n_layers=4)
        chunked = split_backward_graph_by_layer(
            split.backward_graph,
            n_layers=4,
            layers_per_executable=1,
            pipeline_collectives=True,
            pin_deferred_rs_fraction=frac,
            pin_deferred_rs_max_bytes=max_bytes,
        )
        barriers = self._barrier_nodes(chunked)
        counts[(frac, max_bytes)] = len(barriers)
        self._assert_barrier_wiring(chunked, unpinned)
        self.assertEqual(
            self._assert_rs_hoisted_to_start(chunked) > 0, bool(barriers)
        )
        self._assert_no_pin_meta(split.backward_graph)
        self._assert_no_pin_meta(chunked.module)
        actual_out = chunked.module(*split.backward_example_inputs)
        self.assertLen(actual_out, len(expected_out))
        for a, b in zip(actual_out, expected_out):
          self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
    self.assertGreater(counts[(0.4, 0)], 0)
    # A 1-byte cap excludes every reduction; a huge cap excludes none.
    self.assertEqual(counts[(0.75, 1)], 0)
    self.assertGreater(counts[(0.75, 1 << 40)], 0)

    # Multi-layer backward executables also pin deferred RS chains cleanly.
    split_l2 = self._trace_simple_fsdp(n_layers=4)
    chunked_l2 = split_backward_graph_by_layer(
        split_l2.backward_graph,
        n_layers=4,
        layers_per_executable=2,
        pipeline_collectives=True,
        pin_deferred_rs_fraction=0.5,
    )
    self.assertGreater(self._barrier_count(chunked_l2), 0)
    self._assert_no_pin_meta(chunked_l2.module)

  def test_backward_pin_skips_in_layer_reductions(self):
    """Only reductions deferred past their layer's executable are pinned.

    With 4 layers and 2 layers per executable, ``fsdp_pipeline`` keeps the
    reductions of backward layer indices 0 and 2 in their layer's executable
    and defers those of indices 1 and 3 by one executable; index 3 lands in
    the drain executable, which has no compute to pin to. So exactly one
    reduction is pinned and the three others are not. (On this toy the
    in-layer reductions also read in-executable compute, so the partition
    check itself is covered by
    ``test_mark_deferred_backward_rs_tags_only_deferred_sized_reductions``.)
    """
    unpinned = split_backward_graph_by_layer(
        self._trace_simple_fsdp(n_layers=4).backward_graph,
        n_layers=4,
        layers_per_executable=2,
        pipeline_collectives=True,
    )
    chunked = split_backward_graph_by_layer(
        self._trace_simple_fsdp(n_layers=4).backward_graph,
        n_layers=4,
        layers_per_executable=2,
        pipeline_collectives=True,
        pin_deferred_rs_fraction=0.5,
    )
    pinned_rs = set()
    for _, barrier in self._barrier_nodes(chunked):
      pinned_rs.update(
          graph_split_lib.collective_producer(w) for w in barrier.args[1:]
      )
    all_rs = [
        n
        for mod in chunked.module.children()
        for n in mod.graph.nodes
        if graph_split_lib.is_reduce_scatter(n)
    ]
    self.assertLen(all_rs, 4)
    self.assertLen(pinned_rs, 1)
    self.assertGreater(self._assert_rs_hoisted_to_start(chunked), 0)
    self.assertEqual(self._assert_barrier_wiring(chunked, unpinned), 2)

  def test_mark_deferred_backward_rs_tags_only_deferred_sized_reductions(self):
    """Tags deferred reductions, but not in-layer, oversized or unsized ones."""

    def build(rs_partition, with_val):
      graph = torch.fx.Graph()
      grad = graph.placeholder("grad")
      grad.meta["val"] = torch.empty(4, 4)
      cast = graph.call_function(
          torch.ops.aten._to_copy.default,
          args=(grad,),
          kwargs={"dtype": torch.float32},
      )
      if with_val:
        cast.meta["val"] = torch.empty(4, 4)
      rs = graph.call_function(
          torch.ops._c10d_functional.reduce_scatter_tensor.default,
          args=(cast, "sum", 2, "0"),
      )
      wait = graph.call_function(
          torch.ops._c10d_functional.wait_tensor.default, args=(rs,)
      )
      w = graph.placeholder("w")
      ag = graph.call_function(
          torch.ops._c10d_functional.all_gather_into_tensor.default,
          args=(w, 2, "0"),
      )
      ag_wait = graph.call_function(
          torch.ops._c10d_functional.wait_tensor.default, args=(ag,)
      )
      # An in-layer "act" gather (e.g. a RoE combine-backward all-gather).
      act = graph.call_function(
          torch.ops._c10d_functional.all_gather_into_tensor.default,
          args=(grad, 2, "0"),
      )
      act_wait = graph.call_function(
          torch.ops._c10d_functional.wait_tensor.default, args=(act,)
      )
      graph.output((wait, ag_wait, act_wait))
      chains = {rs: {cast, rs, wait}, ag: {ag, ag_wait}, act: {act, act_wait}}
      owners = {rs: ("rs", 0), ag: ("ag", 0), act: ("act", 0)}
      partition_map = {
          cast: rs_partition,
          rs: rs_partition,
          wait: rs_partition,
          ag: 2,
          ag_wait: 2,
          act: 2,
          act_wait: 2,
      }
      return chains, owners, partition_map, (cast, rs, wait, ag, act)

    def tagged(rs_partition, with_val, max_bytes):
      chains, owners, partition_map, (cast, rs, wait, ag, act) = build(
          rs_partition, with_val
      )
      graph_split_lib._mark_deferred_backward_rs(
          chains, owners, partition_map, {0: 2}, max_bytes=max_bytes
      )
      self.assertTrue(ag.meta.get(graph_split_lib._LOCAL_GATHER_META))
      for node in chains[ag] | chains[act]:
        if node is not ag:
          self.assertNotIn(graph_split_lib._LOCAL_GATHER_META, node.meta)
      self.assertNotIn(graph_split_lib._BWD_RS_META, wait.meta)
      marks = [graph_split_lib._BWD_RS_META in n.meta for n in (cast, rs)]
      self.assertEqual(marks[0], marks[1])
      return marks[0]

    # Deferred (partition 3 > layer partition 2): tagged.
    self.assertTrue(tagged(3, with_val=True, max_bytes=0))
    self.assertTrue(tagged(3, with_val=True, max_bytes=64))
    # In-layer reductions are never tagged.
    self.assertFalse(tagged(2, with_val=True, max_bytes=0))
    # 4x4 fp32 = 64 bytes exceeds a 63-byte cap.
    self.assertFalse(tagged(3, with_val=True, max_bytes=63))
    # No static input size: kept without a cap, skipped under any cap.
    self.assertTrue(tagged(3, with_val=False, max_bytes=0))
    self.assertFalse(tagged(3, with_val=False, max_bytes=1 << 40))

  def test_mark_deferred_backward_rs_tags_only_first_layer_gathers(self):
    """In a multi-layer partition, only the first-executed layer's AG is tagged.

    Backward runs layers in reverse order (layer 1 before layer 0 when both
    share partition 2), so only layer 1's gather is tagged
    ``_LOCAL_GATHER_META``; layer 0's gather stays untagged so it is not
    hoisted to executable start.
    """
    graph = torch.fx.Graph()
    w0 = graph.placeholder("w0")
    w1 = graph.placeholder("w1")
    ag1 = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(w1, 2, "0"),
    )
    ag1_wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default, args=(ag1,)
    )
    ag0 = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(w0, 2, "0"),
    )
    ag0_wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default, args=(ag0,)
    )
    graph.output((ag1_wait, ag0_wait))
    chains = {ag1: {ag1, ag1_wait}, ag0: {ag0, ag0_wait}}
    owners = {ag1: ("ag", 1), ag0: ("ag", 0)}
    partition_map = dict.fromkeys(chains[ag1] | chains[ag0], 2)
    graph_split_lib._mark_deferred_backward_rs(
        chains, owners, partition_map, {0: 2, 1: 2}
    )
    self.assertTrue(ag1.meta.get(graph_split_lib._LOCAL_GATHER_META))
    self.assertNotIn(graph_split_lib._LOCAL_GATHER_META, ag1_wait.meta)
    self.assertNotIn(graph_split_lib._LOCAL_GATHER_META, ag0.meta)
    self.assertNotIn(graph_split_lib._LOCAL_GATHER_META, ag0_wait.meta)

  def test_pin_pivot_skips_nodes_inside_spmd_safe_region(self):
    """_pin_pivot ignores compute nodes between enter/exit SPMD safe markers."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty(4, 4)

    class _FakeOp:

      def __init__(self, name: str):
        self.overloadpacket = name
        self.__name__ = name.replace(".", "_")

      def __call__(self, x):
        return x

    enter_op = _FakeOp("torch_tpu.enter_spmd_safe_region")
    exit_op = _FakeOp("torch_tpu.exit_spmd_safe_region")
    c_before = graph.call_function(torch.ops.aten.mul.Tensor, args=(x, x))
    c_before.meta["val"] = torch.empty(4, 4)
    enter = graph.call_function(enter_op, args=(c_before,))
    enter.meta["val"] = torch.empty(4, 4)
    c_inside_1 = graph.call_function(torch.ops.aten.add.Tensor, args=(enter, x))
    c_inside_1.meta["val"] = torch.empty(4, 4)
    c_inside_2 = graph.call_function(
        torch.ops.aten.mul.Tensor, args=(c_inside_1, x)
    )
    c_inside_2.meta["val"] = torch.empty(4, 4)
    exit_node = graph.call_function(exit_op, args=(c_inside_2,))
    exit_node.meta["val"] = torch.empty(4, 4)
    c_after = graph.call_function(
        torch.ops.aten.add.Tensor, args=(exit_node, x)
    )
    c_after.meta["val"] = torch.empty(4, 4)
    out = graph.call_function(torch.ops.aten.sum.default, args=(c_after,))
    out.meta["val"] = torch.empty(())
    graph.output(out)
    order = {n: i for i, n in enumerate(graph.nodes)}
    # Only c_before and c_after are eligible (c_inside_1/2 are inside the
    # SPMD-safe region); frac=0.5 picks c_after rather than c_inside_1/2.
    pivot_lo = graph_split_lib._pin_pivot(
        graph, set(), 0.0, device_type="cpu", order=order
    )
    pivot_mid = graph_split_lib._pin_pivot(
        graph, set(), 0.5, device_type="cpu", order=order
    )
    self.assertIs(pivot_lo, c_before)
    self.assertIs(pivot_mid, c_after)

  def test_backward_pin_reorders_child_inputs_for_hoisted_rs(self):
    """Re-running _order_child_boundaries places hoisted RS inputs early."""
    traced = self._trace_simple_fsdp(n_layers=4, model_cls=_ToyTransformer)
    chunked = split_backward_graph_by_layer(
        traced.backward_graph,
        n_layers=4,
        layers_per_executable=1,
        pipeline_collectives=True,
        pipeline_kinds=("rs",),
        pin_deferred_rs_fraction=0.5,
    )
    checked = 0
    for call in chunked.module.graph.nodes:
      if call.op != "call_module":
        continue
      child = chunked.module.get_submodule(call.target)
      nodes = list(child.graph.nodes)
      if not any(n.target is _optimization_barrier for n in nodes):
        continue
      pos = {n: i for i, n in enumerate(nodes)}
      inputs = [n for n in nodes if n.op == "placeholder"]
      last_reads = [
          max((pos[u] for u in inp.users), default=-1) for inp in inputs
      ]
      self.assertEqual(last_reads, sorted(last_reads))
      checked += 1
    self.assertGreater(checked, 0)

  def test_hoist_helpers_blocked_and_already_before_anchor(self):
    """Covers blocked nodes in _hoisted_launch_nodes and pre-anchor early nodes."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    w = graph.placeholder("w")
    early_before = graph.call_function(torch.ops.aten.neg.default, args=(x,))
    early_before.meta[graph_split_lib._HOIST_META] = True
    local_ag = graph.call_function(torch.ops.aten.abs.default, args=(w,))
    local_ag.meta[graph_split_lib._LOCAL_GATHER_META] = True
    mid = graph.call_function(torch.ops.aten.add.Tensor, args=(early_before, local_ag))
    blocked_node = graph.call_function(torch.ops.aten.neg.default, args=(mid,))
    blocked_node.meta[graph_split_lib._HOIST_META] = True
    early_after = graph.call_function(torch.ops.aten.abs.default, args=(x,))
    early_after.meta[graph_split_lib._HOIST_META] = True
    graph.output((blocked_node, early_after))

    nodes = list(graph.nodes)
    ok, blocked = graph_split_lib._hoisted_launch_nodes(
        nodes, graph_split_lib._HOIST_META
    )
    self.assertEqual(ok, [early_before, early_after])
    self.assertEqual(blocked, [blocked_node])

    graph_split_lib._hoist_after_local_gathers(nodes, ok)
    graph.lint()
    after = list(graph.nodes)
    # early_before stays before local_ag; early_after moves right after local_ag.
    self.assertLess(after.index(early_before), after.index(local_ag))
    self.assertEqual(after.index(early_after), after.index(local_ag) + 1)

  def test_backward_hoist_issues_reductions_after_in_layer_gathers(self):
    """Deferred RS launches go after in-layer gathers, before prefetches."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    grad = graph.placeholder("grad")
    w_loc = graph.placeholder("w_loc")
    w_pre = graph.placeholder("w_pre")
    shapes = {x: (4, 4), grad: (4, 4), w_loc: (2, 4), w_pre: (2, 4)}
    for placeholder, shape in shapes.items():
      placeholder.meta["val"] = torch.empty(*shape)

    def call(target, *args, shape=(4, 4)):
      node = graph.call_function(target, args=args)
      node.meta["val"] = torch.empty(*shape)
      return node

    funcol = torch.ops._c10d_functional
    loc_ag = call(funcol.all_gather_into_tensor.default, w_loc, 2, "0")
    loc_ag.meta[graph_split_lib._LOCAL_GATHER_META] = True
    loc_wait = call(funcol.wait_tensor.default, loc_ag)
    pre_ag = call(funcol.all_gather_into_tensor.default, w_pre, 2, "0")
    pre_wait = call(funcol.wait_tensor.default, pre_ag)
    c1 = call(torch.ops.aten.mul.Tensor, x, loc_wait)
    c2 = call(torch.ops.aten.add.Tensor, c1, x)
    c3 = call(torch.ops.aten.mul.Tensor, c2, x)
    c4 = call(torch.ops.aten.add.Tensor, c3, x)
    rs = call(
        funcol.reduce_scatter_tensor.default,
        grad,
        "sum",
        2,
        "0",
        shape=(2, 4),
    )
    rs.meta[graph_split_lib._BWD_RS_META] = True
    rs_wait = call(funcol.wait_tensor.default, rs, shape=(2, 4))
    graph.output((c4, rs_wait, pre_wait))
    child = torch.fx.GraphModule(torch.nn.Module(), graph)
    parent_g = torch.fx.Graph()
    args = [parent_g.placeholder(n) for n in ("x", "grad", "w_loc", "w_pre")]
    parent_g.output(parent_g.call_module("submod_0", args=tuple(args)))
    parent = torch.fx.GraphModule({"submod_0": child}, parent_g)

    graph_split_lib._hoist_and_pin_backward_rs(parent, 0.5)
    child.graph.lint()
    nodes = list(child.graph.nodes)
    self.assertEqual(nodes.index(rs), nodes.index(loc_ag) + 1)
    self.assertLess(nodes.index(rs), nodes.index(pre_ag))
    barriers = [n for n in nodes if n.target is _optimization_barrier]
    self.assertLen(barriers, 1)
    self.assertEqual(barriers[0].args[1:], (rs_wait,))
    for n in nodes:
      self.assertNotIn(graph_split_lib._BWD_RS_META, n.meta)
      self.assertNotIn(graph_split_lib._LOCAL_GATHER_META, n.meta)

  def test_backward_hoist_ignores_activation_gathers(self):
    """Deferred RS trails hoisted in-layer parameter gathers, not 'act' ones.

    Tags come from ``_mark_deferred_backward_rs`` on real owners: the mid-graph
    parameter gather is moved to the start with its cast, the reduction goes
    right after it, and the mid-layer "act" gather (which reads compute, like
    a RoE combine-backward all-gather) neither moves nor delays the reduction.
    """
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    grad = graph.placeholder("grad")
    w_loc = graph.placeholder("w_loc")
    shapes = {x: (4, 4), grad: (4, 4), w_loc: (2, 4)}
    for placeholder, shape in shapes.items():
      placeholder.meta["val"] = torch.empty(*shape)

    def call(target, *args, shape=(4, 4)):
      node = graph.call_function(target, args=args)
      node.meta["val"] = torch.empty(*shape)
      return node

    funcol = torch.ops._c10d_functional
    c1 = call(torch.ops.aten.mul.Tensor, x, x)
    act = call(funcol.all_gather_into_tensor.default, c1, 2, "0", shape=(8, 4))
    act_wait = call(funcol.wait_tensor.default, act, shape=(8, 4))
    c2 = call(torch.ops.aten.sum.dim_IntList, act_wait, [0], shape=(4,))
    loc_cast = call(torch.ops.aten.mul.Tensor, w_loc, 2.0, shape=(2, 4))
    loc_ag = call(funcol.all_gather_into_tensor.default, loc_cast, 2, "0")
    loc_wait = call(funcol.wait_tensor.default, loc_ag)
    c3 = call(torch.ops.aten.mul.Tensor, c1, loc_wait)
    c4 = call(torch.ops.aten.add.Tensor, c3, c2)
    c5 = call(torch.ops.aten.mul.Tensor, c4, x)
    rs = call(
        funcol.reduce_scatter_tensor.default,
        grad,
        "sum",
        2,
        "0",
        shape=(2, 4),
    )
    rs_wait = call(funcol.wait_tensor.default, rs, shape=(2, 4))
    graph.output((c5, rs_wait))
    chains = {
        rs: {rs, rs_wait},
        loc_ag: {loc_cast, loc_ag, loc_wait},
        act: {act, act_wait},
    }
    owners = {rs: ("rs", 0), loc_ag: ("ag", 0), act: ("act", 0)}
    partition_map = dict.fromkeys(chains[loc_ag] | chains[act], 2)
    partition_map.update(dict.fromkeys(chains[rs], 3))
    graph_split_lib._mark_deferred_backward_rs(
        chains, owners, partition_map, {0: 2}
    )
    child = torch.fx.GraphModule(torch.nn.Module(), graph)
    parent_g = torch.fx.Graph()
    args = [parent_g.placeholder(n) for n in ("x", "grad", "w_loc")]
    parent_g.output(parent_g.call_module("submod_0", args=tuple(args)))
    parent = torch.fx.GraphModule({"submod_0": child}, parent_g)

    graph_split_lib._hoist_and_pin_backward_rs(parent, 0.5)
    child.graph.lint()
    nodes = list(child.graph.nodes)
    self.assertEqual(nodes[3:6], [loc_cast, loc_ag, rs])
    self.assertLess(nodes.index(rs), nodes.index(c1))
    self.assertLess(nodes.index(rs), nodes.index(act))
    self.assertLess(nodes.index(c1), nodes.index(act))
    barriers = [n for n in nodes if n.target is _optimization_barrier]
    self.assertLen(barriers, 1)
    self.assertEqual(barriers[0].args[1:], (rs_wait,))

  def test_backward_pin_rs_only_pipeline_issues_rs_after_in_layer_gathers(
      self,
  ):
    """With pipeline_kinds=("rs",), pinned RS trails leading in-layer gathers.

    Parameter gathers stay in their layer's executable, so in each child with
    a barrier the pinned reduction launches must come after the first-executed
    layer's parameter gather launches and before any compute reading them. In
    multi-layer executables, later layers' gathers stay mid-executable after
    the first layer's compute instead of being hoisted to executable start.
    """
    for model_cls, layers_per_executable in itertools.product(
        (_ToyTransformer, _DeepToyTransformer), (1, 2)
    ):
      with self.subTest(
          model=model_cls.__name__,
          layers_per_executable=layers_per_executable,
      ):

        def split(**kwargs):
          traced = self._trace_simple_fsdp(n_layers=4, model_cls=model_cls)
          return traced, split_backward_graph_by_layer(
              traced.backward_graph,
              n_layers=4,
              layers_per_executable=layers_per_executable,
              pipeline_collectives=True,
              pipeline_kinds=("rs",),
              **kwargs,
          )

        _, unpinned = split()
        traced, chunked = split(pin_deferred_rs_fraction=0.5)
        barriers = self._barrier_nodes(chunked)
        self.assertNotEmpty(barriers)
        self.assertGreater(self._assert_barrier_wiring(chunked, unpinned), 0)
        self.assertGreater(self._assert_rs_hoisted_to_start(chunked), 0)
        self._assert_no_pin_meta(traced.backward_graph)
        self._assert_no_pin_meta(chunked.module)
        for target, barrier in barriers:
          nodes = list(chunked.module.get_submodule(target).graph.nodes)
          pos = {n: i for i, n in enumerate(nodes)}
          first_layer = max(
              lid
              for lid, part in chunked.layer_to_partition.items()
              if f"submod_{part}" == target
          )
          gather_waits = [
              n
              for n in nodes
              if graph_split_lib.is_wait_tensor(n)
              and graph_split_lib.is_gather(
                  graph_split_lib.collective_producer(n)
              )
              and any(u.op != "output" for u in n.users)
          ]
          self.assertNotEmpty(gather_waits, target)
          first_layer_waits = [
              w
              for w in gather_waits
              if any(
                  graph_split_lib._get_layer_id(u) == first_layer
                  for u in w.users
                  if u.op != "output"
              )
          ]
          later_layer_waits = [
              w for w in gather_waits if w not in first_layer_waits
          ]
          self.assertNotEmpty(first_layer_waits, target)
          last_first_gather = max(
              pos[graph_split_lib.collective_producer(w)]
              for w in first_layer_waits
          )
          first_reader = min(
              pos[u]
              for w in first_layer_waits
              for u in w.users
              if u.op != "output"
          )
          for wait in barrier.args[1:]:
            launch = graph_split_lib.collective_producer(wait)
            self.assertGreater(pos[launch], last_first_gather, target)
            self.assertLess(pos[launch], first_reader, target)
          if layers_per_executable > 1:
            self.assertNotEmpty(later_layer_waits, target)
            for w in later_layer_waits:
              later_launch = graph_split_lib.collective_producer(w)
              self.assertGreater(pos[later_launch], first_reader, target)
        expected = unpinned.module(*traced.backward_example_inputs)
        actual = chunked.module(*traced.backward_example_inputs)
        self.assertLen(actual, len(expected))
        for a, b in zip(actual, expected):
          self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))

  def test_pin_pivot_selects_fraction_of_compute_candidates(self):
    """_pin_pivot picks candidates[int(frac * N)] of plain compute nodes."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty(4, 4)

    def call(target, *args, val=None):
      node = graph.call_function(target, args=args)
      node.meta["val"] = torch.empty(4, 4) if val is None else val
      return node

    compute = []
    prev = x
    for _ in range(10):
      c = call(torch.ops.aten.add.Tensor, prev, x)
      compute.append(c)
      # Zero-cost views between compute nodes are not candidates.
      flat = call(torch.ops.aten.view.default, c, [16], val=torch.empty(16))
      prev = call(torch.ops.aten.view.default, flat, [4, 4])
    # Neither are getitems, nor nodes whose users mutate them in place.
    parts = call(
        torch.ops.aten.split.Tensor,
        prev,
        2,
        val=[torch.empty(2, 4), torch.empty(2, 4)],
    )
    part = graph.call_function(operator.getitem, args=(parts, 0))
    part.meta["val"] = torch.empty(2, 4)
    part_view = call(
        torch.ops.aten.view.default, part, [8], val=torch.empty(8)
    )
    mutated = call(torch.ops.aten.mul.Tensor, prev, x)
    copied = call(torch.ops.aten.copy_.default, mutated, x)
    graph.output((part_view, copied))
    order = {n: i for i, n in enumerate(graph.nodes)}

    def pivot(frac, min_pos=-1):
      return graph_split_lib._pin_pivot(
          graph, set(), frac, device_type="cpu", order=order, min_pos=min_pos
      )

    for frac in (0.05, 0.5, 0.75, 0.99):
      with self.subTest(frac=frac):
        self.assertIs(pivot(frac), compute[int(frac * 10)])
    # Out-of-range fractions are clamped to the last candidate.
    self.assertIs(pivot(1.0), compute[-1])
    # Only candidates after ``min_pos`` count: 6 remain after compute[3].
    self.assertIs(pivot(0.5, min_pos=order[compute[3]]), compute[4 + 3])
    self.assertIs(pivot(0.75, min_pos=order[compute[3]]), compute[4 + 4])

  def test_backward_pin_deferred_rs_max_bytes_selects_smaller_reductions(self):
    """Intermediate max_bytes pins only reductions within the byte cap."""

    class _TwoSizeLayer(nn.Module):
      def __init__(self) -> None:
        super().__init__()
        self.small = nn.Linear(8, 8, bias=False)  # 64 elems -> 256 B fp32
        self.large = nn.Linear(8, 32, bias=False)  # 256 elems -> 1024 B fp32
        self.proj = nn.Linear(32, 8, bias=False)  # 256 elems -> 1024 B fp32

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.small(x) + self.proj(torch.relu(self.large(x))))

    class _TwoSizeModel(nn.Module):
      def __init__(self, n_layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_TwoSizeLayer() for _ in range(n_layers))

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.sin(x)
        for layer in self.layers:
          x = layer(x)
        return x

    def _pinned_wait_count(max_bytes: int) -> int:
      split = self._trace_simple_fsdp(n_layers=3, model_cls=_TwoSizeModel)
      chunked = split_backward_graph_by_layer(
          split.backward_graph,
          n_layers=3,
          layers_per_executable=1,
          pipeline_collectives=True,
          pin_deferred_rs_fraction=0.5,
          pin_deferred_rs_max_bytes=max_bytes,
      )
      return sum(len(b.args) - 1 for _, b in self._barrier_nodes(chunked))

    all_pinned = _pinned_wait_count(0)
    small_only = _pinned_wait_count(512)
    none_pinned = _pinned_wait_count(1)
    self.assertEqual(none_pinned, 0)
    self.assertGreater(small_only, 0)
    self.assertLess(small_only, all_pinned)

  def test_pin_respects_late_local_gather_and_antichain(self):
    """Pinning keeps prefetched gathers after late local gathers and acyclic."""
    for use_tpu_dim in (False, True):
      with self.subTest(use_tpu_dim=use_tpu_dim):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        w_loc = graph.placeholder("w_loc")
        w_pre = graph.placeholder("w_pre")
        x.meta["val"] = torch.empty(4, 4)
        w_loc.meta["val"] = torch.empty(2, 4)
        w_pre.meta["val"] = torch.empty(2, 4)
        # Early compute before a late local gather.
        c0 = graph.call_function(torch.ops.aten.add.Tensor, args=(x, x))
        c0.meta["val"] = torch.empty(4, 4)
        c1 = graph.call_function(torch.ops.aten.mul.Tensor, args=(c0, x))
        c1.meta["val"] = torch.empty(4, 4)
        loc_ag = graph.call_function(
            torch.ops.tpu._all_gather_dim.default,
            args=(w_loc, 0, 2, "0"),
        )
        loc_ag.meta["val"] = torch.empty(4, 4)
        loc_ag.meta[graph_split_lib._LOCAL_GATHER_META] = True
        # Compute after the late local gather.
        c2 = graph.call_function(torch.ops.aten.add.Tensor, args=(c1, loc_ag))
        c2.meta["val"] = torch.empty(4, 4)
        c3 = graph.call_function(torch.ops.aten.mul.Tensor, args=(c2, x))
        c3.meta["val"] = torch.empty(4, 4)
        if use_tpu_dim:
          pre = graph.call_function(
              torch.ops.tpu._all_gather_dim.default,
              args=(w_pre, 0, 2, "0"),
          )
          pre.meta["val"] = torch.empty(4, 4)
          pre.meta[graph_split_lib._HOIST_META] = True
          pre_out = pre
        else:
          pre = graph.call_function(
              torch.ops._c10d_functional.all_gather_into_tensor.default,
              args=(w_pre, 2, "0"),
          )
          pre.meta["val"] = torch.empty(4, 4)
          pre.meta[graph_split_lib._HOIST_META] = True
          pre_out = graph.call_function(
              torch.ops._c10d_functional.wait_tensor.default, args=(pre,)
          )
          pre_out.meta["val"] = torch.empty(4, 4)
        graph.output((c3, pre_out))
        child = torch.fx.GraphModule(torch.nn.Module(), graph)
        parent_g = torch.fx.Graph()
        px, pwl, pwp = (
            parent_g.placeholder("x"),
            parent_g.placeholder("w_loc"),
            parent_g.placeholder("w_pre"),
        )
        call = parent_g.call_module("submod_0", args=(px, pwl, pwp))
        parent_g.output(call)
        parent = torch.fx.GraphModule({"submod_0": child}, parent_g)

        graph_split_lib._hoist_prefetched_gathers(parent, pin_fraction=0.3)
        child.graph.lint()
        nodes = list(child.graph.nodes)
        barriers = [
            n
            for n in nodes
            if n.op == "call_function" and n.target is _optimization_barrier
        ]
        self.assertLen(barriers, 1)
        # Prefetched gather stays after loc_ag, and barrier is placed after it.
        self.assertGreater(nodes.index(pre), nodes.index(loc_ag))
        self.assertGreater(nodes.index(barriers[0]), nodes.index(pre))
        self.assertIn(pre_out, barriers[0].args)

    # Antichain: chained single-op collectives in ``early`` pin only the
    # downstream one so the barrier never introduces a cycle.
    g2 = torch.fx.Graph()
    x = g2.placeholder("x")
    w = g2.placeholder("w")
    x.meta["val"] = torch.empty(4, 4)
    w.meta["val"] = torch.empty(2, 4)
    col1 = g2.call_function(
        torch.ops.tpu._all_gather_dim.default, args=(w, 0, 2, "0")
    )
    col1.meta["val"] = torch.empty(4, 4)
    col2 = g2.call_function(
        torch.ops.tpu._reduce_scatter_dim.default,
        args=(col1, "sum", 0, 2, "0"),
    )
    col2.meta["val"] = torch.empty(2, 4)
    c1 = g2.call_function(torch.ops.aten.add.Tensor, args=(x, x))
    c1.meta["val"] = torch.empty(4, 4)
    c2 = g2.call_function(torch.ops.aten.mul.Tensor, args=(c1, x))
    c2.meta["val"] = torch.empty(4, 4)
    g2.output((c2, col2))
    gm2 = torch.fx.GraphModule(torch.nn.Module(), g2)
    pinned = graph_split_lib._pin_waits_to_pivot(gm2, [col1, col2], 0.5)
    gm2.graph.lint()
    self.assertEqual(pinned, 1)
    barriers = [
        n
        for n in gm2.graph.nodes
        if n.op == "call_function" and n.target is _optimization_barrier
    ]
    self.assertLen(barriers, 1)
    self.assertEqual(barriers[0].args, (c1, col2))

  def test_pin_options_are_validated(self):
    """The pin options reject bad fractions and missing prerequisites."""
    base = dict(
        enabled=True,
        forward_layers_per_executable=1,
        forward_prefetch_parameter_gathers=True,
        backward_partition_mode="fsdp_pipeline",
        backward_layers_per_executable=1,
        pipeline_kinds=("rs",),
    )
    bad = (
        dict(forward_prefetch_pin_fraction=0.0),
        dict(forward_prefetch_pin_fraction=1.0),
        dict(forward_prefetch_pin_fraction=-0.2),
        dict(forward_prefetch_pin_fraction=float("nan")),
        dict(forward_prefetch_pin_fraction=float("inf")),
        dict(forward_prefetch_pin_fraction=True),
        dict(
            forward_prefetch_pin_fraction=0.4,
            forward_prefetch_parameter_gathers=False,
        ),
        dict(
            forward_prefetch_pin_fraction=0.4,
            forward_layers_per_executable=-1,
        ),
        dict(backward_pin_deferred_rs_fraction=1.5),
        dict(backward_pin_deferred_rs_fraction=-0.1),
        dict(backward_pin_deferred_rs_fraction=float("-inf")),
        dict(backward_pin_deferred_rs_fraction=True),
        dict(
            backward_pin_deferred_rs_fraction=0.5,
            backward_partition_mode="by_layer",
        ),
        dict(
            backward_pin_deferred_rs_fraction=0.5,
            pipeline_kinds=("ag",),
        ),
        dict(backward_pin_deferred_rs_max_bytes=-1),
        dict(backward_pin_deferred_rs_max_bytes=True),
        dict(backward_pin_deferred_rs_max_bytes=1024),  # No fraction set.
        dict(forward_prefetch_pin_fraction=0.5, enabled=False),
        dict(backward_pin_deferred_rs_fraction=0.5, enabled=False),
        dict(forward_prefetch_pin_fraction="0.5"),
        dict(backward_pin_deferred_rs_max_bytes=1.5),
    )
    for overrides in bad:
      with self.subTest(**overrides):
        with self.assertRaises(ValueError):
          validate_graph_split_pin_options(
              GraphSplitterConfig(**{**base, **overrides})
          )
    validate_graph_split_pin_options(
        GraphSplitterConfig(
            **base,
            forward_prefetch_pin_fraction=0.4,
            backward_pin_deferred_rs_fraction=0.75,
            backward_pin_deferred_rs_max_bytes=150_000_000,
        )
    )
    # Direct split entry points reject bad pin arguments too.
    with self.assertRaises(ValueError):
      split_forward_graph_by_layer(
          self._trace_simple_fsdp(n_layers=2).forward_graph,
          1,
          prefetch_parameter_gathers=False,
          prefetch_pin_fraction=0.5,
      )
    with self.assertRaises(ValueError):
      split_backward_graph_by_layer(
          self._trace_simple_fsdp(n_layers=2).backward_graph,
          n_layers=2,
          layers_per_executable=1,
          pipeline_collectives=True,
          pipeline_kinds=("ag",),
          pin_deferred_rs_fraction=0.5,
      )
    with self.assertRaises(ValueError):
      split_backward_graph_by_layer(
          self._trace_simple_fsdp(n_layers=2).backward_graph,
          n_layers=2,
          layers_per_executable=1,
          pipeline_collectives=True,
          pin_deferred_rs_max_bytes=1024,
      )

  def test_pin_options_default_off(self):
    """The GraphSplitterConfig defaults leave the pin options off."""
    cfg = GraphSplitterConfig()
    self.assertIsNone(cfg.forward_prefetch_pin_fraction)
    self.assertIsNone(cfg.backward_pin_deferred_rs_fraction)
    self.assertEqual(cfg.backward_pin_deferred_rs_max_bytes, 0)

    # Explicit default-off pin arguments produce byte-identical child graphs.
    fwd_default = split_forward_graph_by_layer(
        self._trace_simple_fsdp(n_layers=3).forward_graph,
        1,
        prefetch_parameter_gathers=True,
    )
    fwd_none = split_forward_graph_by_layer(
        self._trace_simple_fsdp(n_layers=3).forward_graph,
        1,
        prefetch_parameter_gathers=True,
        prefetch_pin_fraction=None,
    )
    self.assertEqual(fwd_default.module.code, fwd_none.module.code)
    for name, mod in fwd_default.module.named_children():
      self.assertEqual(mod.code, getattr(fwd_none.module, name).code)

    bwd_default = split_backward_graph_by_layer(
        self._trace_simple_fsdp(n_layers=3).backward_graph,
        n_layers=3,
        layers_per_executable=1,
        pipeline_collectives=True,
    )
    bwd_none = split_backward_graph_by_layer(
        self._trace_simple_fsdp(n_layers=3).backward_graph,
        n_layers=3,
        layers_per_executable=1,
        pipeline_collectives=True,
        pin_deferred_rs_fraction=None,
        pin_deferred_rs_max_bytes=0,
    )
    self.assertEqual(bwd_default.module.code, bwd_none.module.code)
    for name, mod in bwd_default.module.named_children():
      self.assertEqual(mod.code, getattr(bwd_none.module, name).code)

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
          args=(expert_params[layer], 0, 2, "edp_shard_pg"),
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
          args=(comp3, 0, 2, "avg", "edp_shard_pg"),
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
