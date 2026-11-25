# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Split a GraphTrainer joint FX graph into independently compiled modules.

``compile.graph_split.enabled`` divides the mandatory joint graph into forward
and backward GraphModules connected by explicit residual tensors. The forward
graph can then be divided into sequential layer ranges. The backward graph can remain
whole, group adjacent layer computations with their FSDP collectives, or form
staggered all-gather/compute/reduce-scatter pipeline stages. These subdivisions
are therefore always nested under the forward/backward split.

Each rematerialization region is one transformer layer. Combining regions in
one executable changes only the compiler scheduling scope; it preserves the
per-layer activation-checkpoint boundaries and just-in-time recompute order.
Multi-layer rematerialization instead trades fewer saved or offloaded boundaries
for longer-lived intermediates or repeated recompute and is outside this pass.

The result wrapper retains both the executable GraphModule and the node-to-
partition metadata used to validate that layers and collective chains remain
indivisible.
"""

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import chain
import operator
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch._inductor.fx_passes.bucketing import is_wait_tensor
from torch.fx.passes.split_module import split_module

from torchtitan.experiments.graph_trainer.cpu_offload import _is_view
from torchtitan.experiments.graph_trainer.common_utils import (
    _get_layer_id,
    _is_backward_node,
)
from torchtitan.experiments.graph_trainer.graph_pp.partition import (
    _forward_mutations_to_materialize,
)
from torchtitan.experiments.graph_trainer.graph_pp.utils import (
    is_mutation_node,
)
from torchtitan.experiments.tpu.graph_trainer.collectives import (
    chain_boundary,
    classify_fsdp_roles,
    collect_collective_chains,
    collective_producer,
    is_collective,
    is_ep_collective,
    is_floating_collective,
    is_gather,
    is_getitem,
    is_reduce_scatter,
    op_name,
)
from torchtitan.experiments.tpu.graph_trainer.graph_split_options import (
    check_deferred_rs_pin_options,
    check_prefetch_pin_options,
)
from torchtitan.experiments.tpu.graph_trainer.passes.expert_all_gathers_under_splash import (
    apply_expert_all_gathers_under_splash,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    _optimization_barrier,
)
from torchtitan.experiments.tpu.graph_trainer.split_cpu_offload import (
  HostDonorSpec,
  initialize_pinned_host_buffer,
  is_ao_transfer,
  place_ao_transfer_pairs,
  thread_host_offload_donors,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_backend_pass import (
    check_async_compile_supported,
    tpu_backend_compile_partitioned_pass,
    tpu_backend_compile_pass,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
  from torchtitan.experiments.graph_trainer.make_fx_tracer import TracedResult
  from torchtitan.experiments.tpu.graph_trainer.config import (
      GraphSplitterConfig,
  )
  from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
      TpuGraphTrainer,
  )


def _synchronize_tpu(values: list[torch.Tensor], *, wait: bool) -> None:
  """Synchronize lazily so host-only graph-split tests need no TorchTPU."""
  from torch_tpu._internal.sync import synchronize  # pytype: disable=import-error

  synchronize(values, wait=wait)


def _enqueue_forward_graph_outputs(values: list[torch.Tensor]) -> None:
  values = [value for value in values if value.device.type == "tpu"]
  if values:
    _synchronize_tpu(values, wait=False)


def _as_tuple(value: Any) -> tuple[Any, ...]:
  if isinstance(value, tuple):
    return value
  if isinstance(value, list):
    return tuple(value)
  return (value,)


class SplitForwardBackwardModule(nn.Module):

  def __init__(
      self,
      forward_graph: torch.fx.GraphModule,
      backward_graph: torch.fx.GraphModule,
      *,
      forward_output_positions: tuple[int, ...],
      backward_output_positions: tuple[int, ...],
      constant_outputs: dict[int, Any],
      num_direct_forward_outputs: int,
      num_residual_outputs: int,
      num_outputs: int,
      host_donor_specs: tuple[HostDonorSpec, ...] = (),
      host_donor_output_positions: tuple[int, ...] = (),
  ) -> None:
    super().__init__()
    self.forward_graph = forward_graph
    self.backward_graph = backward_graph
    self.forward_output_positions = forward_output_positions
    self.backward_output_positions = backward_output_positions
    self.constant_outputs = constant_outputs
    self.num_direct_forward_outputs = num_direct_forward_outputs
    self.num_residual_outputs = num_residual_outputs
    self.num_outputs = num_outputs
    self.host_donor_specs: tuple[HostDonorSpec, ...] = host_donor_specs
    self.host_donor_output_positions: tuple[int, ...] = (
        host_donor_output_positions
    )
    self._host_donors: tuple[torch.Tensor, ...] | None = None

  def _initialize_host_donors(
      self,
      flat_program_inputs: tuple[Any, ...],
  ) -> tuple[torch.Tensor, ...]:
    """Create one persistent pinned-host tensor per offloaded activation.

    ``host_donor_specs`` describes the slots; ``flat_program_inputs`` is scanned
    only to select their TPU device. An ordinary pinned CPU tensor is not a TPU
    tensor backed by PJRT pinned-host memory. TorchTPU does not currently expose
    a direct allocator for the latter, so each slot is created through AO D2H.
    Materializing one at a time bounds temporary device storage to one
    activation.
    """
    children = tuple(self.forward_graph.children())
    directly_compiled = hasattr(self.forward_graph, "_tpu_executable")
    children_compiled = bool(children) and all(
        any(hasattr(module, "_tpu_executable") for module in child.modules())
        for child in children
    )
    if not directly_compiled and not children_compiled:
      raise RuntimeError(
          "Host-donor threading requires a compiled TPU forward program"
      )
    device = next(
        (
            value.device
            for value in flat_program_inputs
            if isinstance(value, torch.Tensor) and value.device.type == "tpu"
        ),
        None,
    )
    if device is None:
      raise RuntimeError("Cannot initialize host donors without a TPU input")
    donors = []
    for spec in self.host_donor_specs:
      source = torch.empty_strided(
          spec.shape,
          spec.stride,
          dtype=spec.dtype,
          device=device,
      )
      donor = initialize_pinned_host_buffer(source)
      # Bound temporary HBM usage while constructing the persistent host pool.
      _synchronize_tpu([donor], wait=True)
      donors.append(donor)
      del source
    logger.info(
        "Initialized %d persistent pinned-host activation donor buffers",
        len(donors),
    )
    return tuple(donors)

  def forward(self, *flat_inputs: Any) -> tuple[Any, ...]:
    if self.host_donor_specs and self._host_donors is None:
      self._host_donors = self._initialize_host_donors(flat_inputs)
    donor_inputs = self._host_donors or ()
    forward_outputs = _as_tuple(
        self.forward_graph(*flat_inputs, *donor_inputs)
    )
    direct_forward_outputs = forward_outputs[
        : self.num_direct_forward_outputs
    ]
    residual_end = (
        self.num_direct_forward_outputs + self.num_residual_outputs
    )
    residuals = forward_outputs[
        self.num_direct_forward_outputs : residual_end
    ]
    # A compiled child may return lazy outputs without enqueueing its executable.
    # Residual dependencies cover only the forward children that produce those
    # residuals; direct outputs such as loss may come from other children. Enqueue
    # every tensor output before invoking backward so all forward children precede
    # backward collectives. wait=False preserves asynchronous host execution.
    _enqueue_forward_graph_outputs(list(forward_outputs))
    backward_outputs = _as_tuple(
        self.backward_graph(*flat_inputs, *residuals)
    )
    if self.host_donor_output_positions:
      self._host_donors = tuple(
          forward_outputs[position]
          for position in self.host_donor_output_positions
      )

    outputs = [None] * self.num_outputs
    positioned_outputs = chain(
        zip(
            self.forward_output_positions,
            direct_forward_outputs,
            strict=True,
        ),
        zip(
            self.backward_output_positions,
            backward_outputs,
            strict=True,
        ),
        self.constant_outputs.items(),
    )
    for position, value in positioned_outputs:
      outputs[position] = value
    return tuple(outputs)


@dataclass
class SplitForwardBackwardGraph:
  module: SplitForwardBackwardModule
  forward_graph: torch.fx.GraphModule
  backward_graph: torch.fx.GraphModule
  forward_example_inputs: tuple[Any, ...]
  backward_example_inputs: tuple[Any, ...]
  residual_nodes: tuple[torch.fx.Node, ...]


@dataclass
class PartitionedGraph:
  module: torch.fx.GraphModule
  partition_map: dict[torch.fx.Node, int]
  layer_to_partition: dict[int, int]
  collective_layer_to_partition: dict[str, dict[int, int]]


@dataclass(frozen=True)
class GraphSplitter:
  """Validate, partition, and compile one GraphTrainer trace."""

  enabled: bool
  config: "GraphSplitterConfig"
  n_layers: int

  @classmethod
  def from_trainer_config(
      cls,
      config: "TpuGraphTrainer.Config",
      *,
      optimizer_in_graph: bool,
  ) -> "GraphSplitter":
    split_config = config.compile.graph_split
    enabled = split_config.enabled
    if split_config.forward_layers_per_executable == 0 or (
        split_config.forward_layers_per_executable < -1
    ):
      raise ValueError(
          "forward_layers_per_executable must be -1 or positive"
      )
    if (
        split_config.forward_prefetch_parameter_gathers
        and split_config.forward_layers_per_executable < 1
    ):
      raise ValueError(
          "forward_prefetch_parameter_gathers requires "
          "forward_layers_per_executable > 0"
      )
    if split_config.backward_partition_mode not in (
        "none",
        "by_layer",
        "fsdp_pipeline",
    ):
      raise ValueError(
          "backward_partition_mode must be none, by_layer, or fsdp_pipeline"
      )
    if split_config.backward_layers_per_executable < 1:
      raise ValueError(
          "backward_layers_per_executable must be at least 1"
      )
    if split_config.backward_partition_mode != "none" and not enabled:
      raise ValueError(
          "backward_partition_mode requires compile.graph_split.enabled"
      )
    if split_config.cpu_offload_prefetch_executables < 0:
      raise ValueError(
          "cpu_offload_prefetch_executables must be nonnegative"
      )
    if split_config.cpu_offload_prefetch_executables and (
        not enabled or split_config.backward_partition_mode == "none"
    ):
      raise ValueError(
          "cpu_offload_prefetch_executables requires a split backward graph"
      )
    if enabled and config.compile.fsdp_barrier_policy != "none":
      raise ValueError(
          "Graph splitting does not currently compose with "
          "compile.fsdp_barrier_policy because the whole-graph collective "
          "placement pass is not partition-boundary aware"
      )
    # Optimizer-in-graph needs a third explicit phase rather than treating its
    # state reads, mutations, and parameter updates as backward.
    if enabled and optimizer_in_graph:
      raise ValueError(
          "TPU GraphTrainer graph split does not support "
          "optimizer_compile='in_graph'"
      )
    # This artifact format stores one transformed FX graph. TorchTPU's XLA and
    # Tier-2 executable caches remain supported for every compiled child.
    if enabled and config.compile.precompile_artifact_dir:
      raise ValueError(
          "TPU GraphTrainer graph split does not support serialized "
          "precompiled FX artifacts"
      )
    return cls(
        enabled=enabled,
        config=split_config,
        n_layers=len(config.model_spec.model.layers) if enabled else 0,
    )

  def split_and_compile(self, traced: "TracedResult") -> torch.fx.GraphModule:
    """Split one transformed joint graph and compile its child executables."""
    if not self.enabled:
      raise RuntimeError("GraphSplitter is disabled")

    async_compile = self.config.async_compile
    if async_compile:
      check_async_compile_supported()
    if self.config.expert_all_gathers_under_splash:
      apply_expert_all_gathers_under_splash(
          traced.gm, under_gdn=self.config.expert_all_gathers_under_gdn
      )
    split = split_forward_backward_graph(traced.gm, traced.example_inputs)

    # Host-slot recurrence belongs to the top-level forward signature, whether
    # that program is compiled whole or subdivided into layer children.
    donor_specs, donor_output_positions, donor_examples = (
        thread_host_offload_donors(split.forward_graph)
    )
    split.module.host_donor_specs = donor_specs
    split.module.host_donor_output_positions = donor_output_positions
    forward_example_inputs = (*split.forward_example_inputs, *donor_examples)
    donor_input_positions = tuple(
        range(len(split.forward_example_inputs), len(forward_example_inputs))
    )

    if self.config.forward_layers_per_executable > 0:
      forward = split_forward_graph_by_layer(
          split.forward_graph,
          self.config.forward_layers_per_executable,
          isolate_prefix=self.config.forward_isolate_prefix,
          prefetch_parameter_gathers=(
              self.config.forward_prefetch_parameter_gathers
          ),
          prefetch_pin_fraction=self.config.forward_prefetch_pin_fraction,
      )
      split.forward_graph = forward.module
      split.module.forward_graph = forward.module
      tpu_backend_compile_partitioned_pass(
          forward.module,
          forward_example_inputs,
          donate_internal_buffers=self.config.donate_internal_buffers,
          async_compile=async_compile,
      )
    else:
      tpu_backend_compile_pass(
          split.forward_graph,
          forward_example_inputs,
          donated_input_positions=donor_input_positions,
          async_compile=async_compile,
      )

    mode = self.config.backward_partition_mode
    if mode in ("by_layer", "fsdp_pipeline"):
      backward = split_backward_graph_by_layer(
          split.backward_graph,
          n_layers=self.n_layers,
          layers_per_executable=self.config.backward_layers_per_executable,
          pipeline_collectives=mode == "fsdp_pipeline",
          pipeline_kinds=self.config.pipeline_kinds or ("ag", "rs"),
          cpu_offload_prefetch_executables=(
              self.config.cpu_offload_prefetch_executables
          ),
          pin_deferred_rs_fraction=(
              self.config.backward_pin_deferred_rs_fraction
          ),
          pin_deferred_rs_max_bytes=(
              self.config.backward_pin_deferred_rs_max_bytes
          ),
      )
      split.backward_graph = backward.module
      split.module.backward_graph = backward.module
      tpu_backend_compile_partitioned_pass(
          backward.module,
          split.backward_example_inputs,
          is_fwd=False,
          donate_internal_buffers=self.config.donate_internal_buffers,
          async_compile=async_compile,
      )
    else:
      tpu_backend_compile_pass(
          split.backward_graph,
          split.backward_example_inputs,
          is_fwd=False,
          async_compile=async_compile,
      )
    return split.module


def _is_spmd_region_marker(node: torch.fx.Node, marker: str) -> bool:
  return (
      node.op == "call_function"
      and str(getattr(node.target, "overloadpacket", node.target))
      == f"torch_tpu.{marker}"
  )


def _body_nodes(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
  return [
      node
      for node in gm.graph.nodes
      if node.op not in ("placeholder", "output")
  ]


def _group_nodes_by_layer(
    nodes: list[torch.fx.Node],
    *,
    excluded: set[torch.fx.Node] | None = None,
) -> tuple[dict[torch.fx.Node, int], dict[int, set[torch.fx.Node]]]:
  excluded = excluded or set()
  node_layer_ids = {node: _get_layer_id(node) for node in nodes}
  layer_nodes: dict[int, set[torch.fx.Node]] = defaultdict(set)
  for node, layer_id in node_layer_ids.items():
    if layer_id >= 0 and node not in excluded:
      layer_nodes[layer_id].add(node)
  return node_layer_ids, dict(layer_nodes)


def _assign_partition(
    partition_map: dict[torch.fx.Node, int],
    nodes: set[torch.fx.Node],
    partition: int,
    owner: str,
) -> None:
  conflicts = {
      node.name: partition_map[node]
      for node in nodes
      if node in partition_map and partition_map[node] != partition
  }
  if conflicts:
    raise ValueError(f"{owner} has conflicting ownership: {conflicts}")
  partition_map.update(dict.fromkeys(nodes, partition))


def _order_child_boundaries(parent: torch.fx.GraphModule) -> None:
  """Order each child's inputs by last read and outputs by first availability.

  ``split_module`` numbers a child's inputs and outputs in discovery order, and
  only ``parent`` calls the child, so the order carries no meaning. It does
  matter to donation: XLA aliases donated inputs to equal-size outputs pairwise
  in that order, and an output cannot be written before its donor's last read.
  Sorting both sides lets the earliest-freed input back the earliest-ready
  output, e.g. a host-to-device reload that depends on nothing else.

  TODO: drop this ordering once TorchTPU can pass explicit input->output
  aliases to XLA; today it only marks donatable inputs (``jax.buffer_donor``)
  and XLA picks the pairs. To check the pairs XLA picked, dump HLO with
  ``XLA_FLAGS=--xla_dump_to=<dir>`` and read each module's
  ``input_output_alias``.
  """
  calls = parent.graph.find_nodes(op="call_module")
  # Each child is rewritten together with its one call site.
  assert len({call.target for call in calls}) == len(calls), (
      "a split child is called more than once"
  )
  for call in calls:
    child = parent.get_submodule(call.target)
    nodes = list(child.graph.nodes)
    position = {node: index for index, node in enumerate(nodes)}
    depth: dict[torch.fx.Node, int] = {}
    for node in nodes:
      depth[node] = 1 + max(map(depth.get, node.all_input_nodes), default=-1)

    inputs = [node for node in nodes if node.op == "placeholder"]
    assert all(node.op == "placeholder" for node in nodes[: len(inputs)])
    last_read = {
        node: max((position[user] for user in node.users), default=-1)
        for node in inputs
    }
    inputs_by_read = sorted(inputs, key=last_read.__getitem__)
    first_op = nodes[len(inputs)]
    for node in inputs_by_read:
      first_op.prepend(node)
    call.args = tuple(call.args[inputs.index(node)] for node in inputs_by_read)

    output = child.graph.output_node()
    values = output.args[0]
    if isinstance(values, (tuple, list)):
      order = sorted(
          range(len(values)),
          key=lambda i: (depth[values[i]], position[values[i]]),
      )
      output.args = (tuple(values[i] for i in order),)
      new_index = {old: new for new, old in enumerate(order)}
      assert all(is_getitem(user) for user in call.users)
      for user in list(call.users):
        user.args = (call, new_index[user.args[1]])
    child.recompile()
  parent.recompile()


def _materialize_partitioned_graph(
    gm: torch.fx.GraphModule,
    partition_map: dict[torch.fx.Node, int],
    layer_nodes: dict[int, set[torch.fx.Node]],
    collective_layer_to_partition: dict[str, dict[int, int]] | None = None,
) -> PartitionedGraph:
  actual_partitions = sorted(set(partition_map.values()))
  normalized = {
      partition: index for index, partition in enumerate(actual_partitions)
  }
  partition_map = {
      node: normalized[partition] for node, partition in partition_map.items()
  }

  layer_to_partition = {}
  for layer_id, nodes in layer_nodes.items():
    partitions = {partition_map[node] for node in nodes}
    if len(partitions) != 1:
      raise ValueError(
          f"Layer {layer_id} spans partitions {sorted(partitions)}"
      )
    layer_to_partition[layer_id] = next(iter(partitions))

  collective_layer_to_partition = {
      kind: {
          layer_id: normalized[partition]
          for layer_id, partition in layer_partitions.items()
      }
      for kind, layer_partitions in (
          collective_layer_to_partition or {}
      ).items()
  }
  chunked_gm = split_module(gm, None, lambda node: partition_map[node])
  _order_child_boundaries(chunked_gm)
  chunked_gm.graph.lint()
  chunked_gm.recompile()
  return PartitionedGraph(
      module=chunked_gm,
      partition_map=partition_map,
      layer_to_partition=layer_to_partition,
      collective_layer_to_partition=collective_layer_to_partition,
  )


def _preserves_numel(view: torch.fx.Node) -> bool:
  source = view.args[0] if view.args else None
  if not isinstance(source, torch.fx.Node):
    return False
  out, src = view.meta.get("val"), source.meta.get("val")
  return (
      isinstance(out, torch.Tensor)
      and isinstance(src, torch.Tensor)
      and out.numel() == src.numel()
  )


_HOIST_META = "tt_prefetch_hoist"
_LOCAL_GATHER_META = "tt_local_param_gather"


def _is_single_op_tpu_collective(node: torch.fx.Node) -> bool:
  """Whether ``node`` is a single-op TorchTPU collective (no wait_tensor)."""
  return is_collective(node) and str(op_name(node)).startswith("tpu::")


def _downstream_of_waits(chain_nodes: set[torch.fx.Node]) -> set[torch.fx.Node]:
  """Chain nodes that read a collective output (directly or transitively)."""
  out: set[torch.fx.Node] = set()
  pending = [
      n
      for n in chain_nodes
      if is_wait_tensor(n) or _is_single_op_tpu_collective(n)
  ]
  while pending:
    for user in pending.pop().users:
      if user in chain_nodes and user not in out:
        out.add(user)
        pending.append(user)
  return out


def _prefetch_forward_parameter_gathers(
    gm: torch.fx.GraphModule,
    partition_map: dict[torch.fx.Node, int],
    layer_nodes: dict[int, set[torch.fx.Node]],
) -> bool:
  """Move each forward parameter gather one executable before its consumer.

  A parameter gather (``classify_fsdp_roles`` role ``"ag"``) reads only graph
  inputs, so it can run in any earlier executable. Issuing it in the previous
  executable lets that executable's compute hide it, at the cost of holding
  one executable's gathered parameters across the boundary. Gathers whose
  first consumer is in the first executable stay put. Moved nodes leave
  ``layer_nodes``: they no longer run with their layer's compute.
  """
  hoisted_any = False
  for node in gm.graph.nodes:
    node.meta.pop(_HOIST_META, None)
    node.meta.pop(_LOCAL_GATHER_META, None)
  chains = collect_collective_chains(gm)
  roles = classify_fsdp_roles(chains)
  ordered = sorted(set(partition_map.values()))
  prev_partition = {
      p: ordered[max(0, i - 1)] for i, p in enumerate(ordered)
  }
  moved = Counter()
  for launch, role in roles.items():
    if role != "ag" or not is_gather(launch):
      continue
    chain_nodes = chains[launch]
    if any(node not in partition_map for node in chain_nodes):
      continue
    _, users = chain_boundary(chain_nodes)
    user_partitions = [
        partition_map[user] for user in users if user in partition_map
    ]
    if not user_partitions:
      continue
    target = prev_partition[min(user_partitions)]
    current = {partition_map[node] for node in chain_nodes}
    if current == {target}:
      launch.meta[_LOCAL_GATHER_META] = True
      continue
    partition_map.update(dict.fromkeys(chain_nodes, target))
    for nodes in layer_nodes.values():
      nodes.difference_update(chain_nodes)
    moved[min(user_partitions)] += 1
    after_wait = _downstream_of_waits(chain_nodes)
    early = {
        node
        for node in chain_nodes
        if not is_wait_tensor(node)
        and not is_getitem(node)
        and collective_producer(node) is None
        and node not in after_wait
    }
    # split_module renames nodes but copies their meta.
    for node in early:
      node.meta[_HOIST_META] = True
    if early:
      hoisted_any = True
  logger.info(
      "Prefetched %d forward parameter gathers by one executable (per "
      "consumer executable: %s)",
      sum(moved.values()),
      dict(sorted(moved.items())),
  )
  return hoisted_any


def _hoisted_launch_nodes(
    nodes: list[torch.fx.Node], meta_key: str
) -> tuple[list[torch.fx.Node], list[torch.fx.Node]]:
  """Nodes tagged ``meta_key`` that can be hoisted, and those that cannot.

  A tagged node can be hoisted when every input is a placeholder or another
  hoistable node, i.e. its value is closed over the executable's inputs.
  Returns both lists in FX order.
  """
  ok: set[torch.fx.Node] = set()
  blocked: list[torch.fx.Node] = []
  for n in nodes:
    if n.op != "call_function" or not n.meta.get(meta_key, False):
      continue
    if all(i.op == "placeholder" or i in ok for i in n.all_input_nodes):
      ok.add(n)
    else:
      blocked.append(n)
  return [n for n in nodes if n in ok], blocked


def _hoist_after_local_gathers(
    nodes: list[torch.fx.Node], early: list[torch.fx.Node]
) -> None:
  """Moves ``early`` (in the given order) to the start of one child executable.

  If the child has gathers that its own compute reads (launches marked
  ``_LOCAL_GATHER_META``, not in ``early``), ``early`` goes right after the
  last of them rather than ahead of them: those gathers are on the critical
  path at executable start, while hoisted collectives have slack until their
  pin pivot or the executable exit. Otherwise ``early`` goes right after the
  placeholders. Nodes already before the anchor stay put, so nothing moves
  later than its current position.
  """
  early_set = set(early)
  last_local_gather = None
  for n in nodes:
    if n not in early_set and n.meta.get(_LOCAL_GATHER_META, False):
      last_local_gather = n
  anchor = (
      last_local_gather.next
      if last_local_gather is not None
      else next(n for n in nodes if n.op != "placeholder")
  )
  pos = {n: i for i, n in enumerate(nodes)}
  anchor_pos = pos[anchor]
  for node in early:
    if node is anchor:
      anchor = node.next
      anchor_pos = pos[anchor]
      continue
    if pos[node] < anchor_pos:
      continue
    anchor.prepend(node)


def _hoist_prefetched_gathers(
    parent: torch.fx.GraphModule, pin_fraction: float | None = None
) -> None:
  """Move prefetched parameter-gather launches to the start of each submodule.

  If the submodule already has non-moved parameter gathers that its own compute
  needs first (marked ``_LOCAL_GATHER_META``, e.g. partition 0's embedding or
  layer-0 gathers), place the prefetched gathers right after those launches
  rather than ahead of them. Nodes are never moved forward past their current
  position. With ``pin_fraction``, their waits are then joined with a compute
  node at that fraction of the submodule (``_pin_waits_to_pivot``).
  """
  hoisted = 0
  pinned = 0
  for call in parent.graph.nodes:
    if call.op != "call_module":
      continue
    child = parent.get_submodule(call.target)
    nodes = list(child.graph.nodes)
    early, _ = _hoisted_launch_nodes(nodes, _HOIST_META)
    if early:
      _hoist_after_local_gathers(nodes, early)
      hoisted += len(early)
    for node in nodes:
      node.meta.pop(_HOIST_META, None)
      node.meta.pop(_LOCAL_GATHER_META, None)
    if early:
      if pin_fraction is not None:
        pinned += _pin_waits_to_pivot(child, early, pin_fraction)
      child.graph.lint()
      child.recompile()
  logger.info(
      "Hoisted %d prefetched parameter-gather nodes, pinned %d waits "
      "(forward_prefetch_pin_fraction=%s)",
      hoisted,
      pinned,
      pin_fraction,
  )


_BWD_RS_META = "tt_bwd_rs_pin"


def _join_waits_with_pivot(
    graph: torch.fx.Graph,
    pivot: torch.fx.Node,
    waits: list[torch.fx.Node],
) -> tuple[torch.fx.Node, ...]:
  """Joins ``pivot`` and ``waits`` through one optimization barrier.

  Users of each value are rewired to the barrier's matching output, so XLA must
  finish every wait before anything that reads ``pivot`` runs. Returns the
  barrier's getitem outputs (``pivot`` first). Values are unchanged.
  """
  values = (pivot, *waits)
  pivot_users = list(pivot.users)
  wait_users = {w: list(w.users) for w in waits}
  with graph.inserting_after(pivot):
    barrier = graph.call_function(_optimization_barrier, args=values)
  barrier.meta["val"] = tuple(v.meta["val"] for v in values)
  outputs = []
  insert_at = barrier
  for idx, value in enumerate(values):
    with graph.inserting_after(insert_at):
      out = graph.call_function(operator.getitem, args=(barrier, idx))
    out.meta = dict(value.meta)
    outputs.append(out)
    insert_at = out
  for user in pivot_users:
    user.replace_input_with(pivot, outputs[0])
  for wait, out in zip(waits, outputs[1:]):
    for user in wait_users[wait]:
      user.replace_input_with(wait, out)
  return tuple(outputs)


def _pin_pivot(
    graph: torch.fx.Graph,
    excluded: set[torch.fx.Node],
    frac: float,
    *,
    device_type: str,
    order: dict[torch.fx.Node, int],
    min_pos: int = -1,
) -> torch.fx.Node | None:
  """Plain compute node on ``device_type`` after ``min_pos`` at ``frac``.

  Candidates are the eligible compute nodes after ``min_pos`` in FX order, and
  the pivot is ``candidates[int(frac * len(candidates))]`` (clamped to the last
  one): a fraction by FX node count, not by compute time. Zero-cost getitem
  and view nodes are not candidates, so they do not skew the fraction. Nodes
  inside an SPMD-safe region are also skipped so barriers and pinned waits are
  never inserted inside one. Neither are nodes whose users mutate them in
  place: the barrier rewires the pivot's users to a separate barrier output, so
  a write through it (or through an aliasing view) would no longer reach the
  original storage.
  """
  candidates = []
  spmd_safe_depth = 0
  for n in graph.nodes:
    if _is_spmd_region_marker(n, "enter_spmd_safe_region"):
      spmd_safe_depth += 1
      continue
    if _is_spmd_region_marker(n, "exit_spmd_safe_region"):
      spmd_safe_depth = max(0, spmd_safe_depth - 1)
      continue
    if (
        spmd_safe_depth == 0
        and order[n] > min_pos
        and n.op == "call_function"
        and n not in excluded
        and isinstance(n.meta.get("val"), torch.Tensor)
        and n.meta["val"].device.type == device_type
        and n.users
        and all(u.op != "output" for u in n.users)
        and not is_getitem(n)
        and not _is_view(n)
        and not is_collective(n)
        and not is_wait_tensor(n)
        and not is_ao_transfer(n)
        and not is_mutation_node(n)
        and not any(is_mutation_node(u) for u in n.users)
        and n.target is not _optimization_barrier
    ):
      candidates.append(n)
  if not candidates:
    return None
  return candidates[min(int(frac * len(candidates)), len(candidates) - 1)]


def _downstream_nodes(roots: list[torch.fx.Node]) -> set[torch.fx.Node]:
  """Non-output nodes transitively reachable from ``roots``."""
  downstream: set[torch.fx.Node] = set()
  stack = list(roots)
  while stack:
    for user in stack.pop().users:
      if user.op != "output" and user not in downstream:
        downstream.add(user)
        stack.append(user)
  return downstream


def _pin_waits_to_pivot(
    child: torch.fx.GraphModule,
    early: list[torch.fx.Node],
    frac: float,
) -> int:
  """Joins hoisted collectives' outputs with a compute node at ``frac``.

  An optimization barrier joins the waits (or single-op ``tpu::`` collective
  outputs) of collectives launched in ``early`` with a plain compute node
  ``frac`` of the way through ``child`` after ``early``, so XLA must finish
  those collectives by then instead of delaying them to executable exit. Both
  waits before and after the pivot are pinned; any downstream users of a pinned
  output that precede the pivot move right after the barrier to preserve FX
  order. Returns the number of pinned outputs (0 when no safe pivot exists).
  """
  graph = child.graph
  early_set = set(early)
  waits = [
      n
      for n in graph.nodes
      if isinstance(n.meta.get("val"), torch.Tensor)
      and (
          (is_wait_tensor(n) and collective_producer(n) in early_set)
          or (n in early_set and _is_single_op_tpu_collective(n))
      )
  ]
  if not waits:
    return 0
  device_type = waits[0].meta["val"].device.type
  waits = [w for w in waits if w.meta["val"].device.type == device_type]
  # Keep only maximal waits (antichain): if w1 reaches w2, pinning w2 already
  # forces w1 to finish and joining both in one barrier would create a cycle.
  wait_set = set(waits)
  waits = [w for w in waits if not (wait_set & _downstream_nodes([w]))]
  if not waits:
    return 0
  order = {n: i for i, n in enumerate(graph.nodes)}
  min_pos = max(order[n] for n in early)
  all_downstream = _downstream_nodes(waits)
  pivot = _pin_pivot(
      graph,
      early_set | set(waits) | all_downstream,
      frac,
      device_type=device_type,
      order=order,
      min_pos=min_pos,
  )
  if pivot is None:
    return 0
  pivot_pos = order[pivot]
  # Defense-in-depth: only pin waits whose inputs precede ``pivot`` so moving
  # any wait that follows ``pivot`` before it never creates a use-before-def.
  waits = [
      w
      for w in waits
      if all(order[inp] < pivot_pos for inp in w.all_input_nodes)
  ]
  if not waits:
    return 0
  # ``pivot`` was excluded from ``all_downstream``, so no ancestor of ``pivot``
  # can belong to ``downstream | set(waits)`` (otherwise ``pivot`` would be
  # reachable from ``waits`` and thus in ``all_downstream``).
  downstream = _downstream_nodes(waits)
  # Only downstream nodes before the pivot move; later ones already follow it.
  moved = sorted(
      (n for n in downstream if order[n] < pivot_pos), key=order.__getitem__
  )
  for wait in waits:
    if order[wait] > pivot_pos:
      pivot.prepend(wait)
  outputs = _join_waits_with_pivot(graph, pivot, waits)
  insert_at = outputs[-1]
  for node in moved:
    insert_at.append(node)
    insert_at = node
  return len(waits)


def _pre_wait_nodes(chain_nodes: set[torch.fx.Node]) -> set[torch.fx.Node]:
  """A collective chain's launch and the nodes feeding it, without its waits."""
  after_wait = _downstream_of_waits(chain_nodes)
  return {
      node
      for node in chain_nodes
      if not is_wait_tensor(node)
      and not is_getitem(node)
      and collective_producer(node) is None
      and node not in after_wait
  }


def _mark_deferred_backward_rs(
    collective_chains: dict[torch.fx.Node, set[torch.fx.Node]],
    owners: dict[torch.fx.Node, tuple[str, int]],
    partition_map: dict[torch.fx.Node, int],
    raw_layer_to_partition: dict[int, int],
    *,
    max_bytes: int = 0,
) -> None:
  """Tags deferred gradient reductions and leading in-layer parameter gathers.

  Tags the pre-wait nodes of each gradient reduction chain placed in a later
  partition than its producing layer (``_BWD_RS_META``); reductions kept in
  their layer's partition are not tagged. With ``max_bytes`` > 0, reductions
  whose collective input exceeds it, or has no static size, are left alone.
  Also tags the pre-wait nodes of parameter gathers (kind ``"ag"``, as in the
  forward prefetch) kept in their layer's partition (``_LOCAL_GATHER_META``),
  restricted to the first-executed layer in that partition (the highest
  ``layer_id``, since backward runs layers in reverse order), so
  ``_hoist_and_pin_backward_rs`` issues them first and the reductions right
  after them. In multi-layer executables, later layers' gathers are not
  tagged so they stay mid-executable right before their own layer's compute
  instead of keeping gathered weights live across earlier layers. ``"act"``
  gathers (RoE combine-backward and EP dispatch gathers, off-FSDP
  expert-weight gathers, recomputed context-parallel K/V gathers) read this
  executable's compute or sit mid-layer, so they are not tagged.
  """
  for node in chain.from_iterable(collective_chains.values()):
    node.meta.pop(_BWD_RS_META, None)
    node.meta.pop(_LOCAL_GATHER_META, None)
  # Backward executes layers in descending layer_id order, so the first layer
  # to run in each partition has the highest layer_id.
  first_bwd_layer_in_part: dict[int, int] = {}
  for layer_id, part in raw_layer_to_partition.items():
    prev = first_bwd_layer_in_part.get(part)
    if prev is None or layer_id > prev:
      first_bwd_layer_in_part[part] = layer_id
  unsized: Counter[int] = Counter()
  for launch, (kind, layer_id) in owners.items():
    part = partition_map[launch]
    in_first_layer = (
        part == raw_layer_to_partition[layer_id]
        and layer_id == first_bwd_layer_in_part[part]
    )
    if kind == "ag" and is_gather(launch) and in_first_layer:
      for node in _pre_wait_nodes(collective_chains[launch]):
        node.meta[_LOCAL_GATHER_META] = True
    if kind != "rs":
      continue
    if part <= raw_layer_to_partition[layer_id]:
      continue
    if max_bytes > 0:
      in_node = launch.args[0] if launch.args else None
      in_val = (
          in_node.meta.get("val")
          if isinstance(in_node, torch.fx.Node)
          else None
      )
      if not isinstance(in_val, torch.Tensor):
        unsized[part] += 1
        continue
      if in_val.numel() * in_val.element_size() > max_bytes:
        continue
    for node in _pre_wait_nodes(collective_chains[launch]):
      node.meta[_BWD_RS_META] = True
  if unsized:
    logger.info(
        "Not pinning %d deferred gradient reductions whose input has no "
        "static size under backward_pin_deferred_rs_max_bytes=%d (per "
        "executable: %s)",
        sum(unsized.values()),
        max_bytes,
        dict(sorted(unsized.items())),
    )


def _hoist_and_pin_backward_rs(
    parent: torch.fx.GraphModule,
    frac: float,
) -> None:
  """Starts deferred gradient reductions early and pins their waits.

  A reduction deferred to this executable reads only its inputs, so its launch
  is hoisted to the start of the executable, and an optimization barrier joins
  its wait to a compute node ``frac`` of the way through the executable
  (``_pin_waits_to_pivot``). The FX-order hoist alone does not constrain XLA's
  scheduler; the barrier bounds when the reduction must finish, so it is not
  left as a serial tail at executable exit. Its input buffer can be released
  early only when it is a donated internal split buffer.

  The launches go right after the child's first-executed layer's in-layer
  parameter gathers (marked ``_LOCAL_GATHER_META``), not ahead of them: with
  ``pipeline_kinds=("rs",)``, the executable's leading compute waits on those
  gathers, while a deferred reduction has slack until the pivot. In children
  with hoisted reductions, those tagged gathers whose inputs are closed over
  the executable inputs are first moved to the start too, so the reductions
  trail only that leading gather prologue rather than mid-layer compute;
  tagged gathers that cannot be hoisted are ignored. In multi-layer
  executables, later layers' gathers are not tagged and stay mid-executable
  before their own layer's compute instead of being hoisted to executable
  start and keeping their outputs live across earlier layers. Prefetched
  gathers for the next executable stay after the reductions: their deadline
  is the executable exit, later than the pivot.
  """
  hoisted = pinned = 0
  for call in parent.graph.nodes:
    if call.op != "call_module":
      continue
    child = parent.get_submodule(call.target)
    nodes = list(child.graph.nodes)
    early, blocked = _hoisted_launch_nodes(nodes, _BWD_RS_META)
    skipped = sum(1 for n in blocked if is_collective(n))
    local, _ = _hoisted_launch_nodes(nodes, _LOCAL_GATHER_META)
    for n in nodes:
      n.meta.pop(_BWD_RS_META, None)
      n.meta.pop(_LOCAL_GATHER_META, None)
    if early:
      # With no tags left, this places ``local`` then ``early`` right after
      # the placeholders (nodes already earlier stay put).
      _hoist_after_local_gathers(nodes, local + early)
    child_pinned = 0
    if early:
      child_pinned = _pin_waits_to_pivot(child, early, frac)
      child.graph.lint()
      child.recompile()
    if early or skipped:
      logger.info(
          "Backward executable %s: hoisted %d deferred gradient-reduction "
          "nodes, pinned %d waits, skipped %d reductions whose inputs are not "
          "closed over the executable inputs",
          call.target,
          len(early),
          child_pinned,
          skipped,
      )
    hoisted += len(early)
    pinned += child_pinned
  logger.info(
      "Hoisted %d deferred gradient-reduction nodes, pinned %d waits "
      "(backward_pin_deferred_rs_fraction=%.2f)",
      hoisted,
      pinned,
      frac,
  )


def split_forward_graph_by_layer(
    gm: torch.fx.GraphModule,
    layers_per_executable: int,
    *,
    isolate_prefix: bool = False,
    prefetch_parameter_gathers: bool = False,
    prefetch_pin_fraction: float | None = None,
) -> PartitionedGraph:
  """Split forward into ascending, complete transformer-layer ranges.

  With ``prefetch_parameter_gathers``, each parameter all-gather runs in the
  executable before the one that reads it (see
  ``_prefetch_forward_parameter_gathers``). With ``prefetch_pin_fraction``,
  their waits are also pinned at that fraction of the executable (see
  ``_pin_waits_to_pivot``).
  """
  if layers_per_executable < 1:
    raise ValueError(
        "layers_per_executable must be at least 1, got "
        f"{layers_per_executable}"
    )
  check_prefetch_pin_options(
      prefetch_pin_fraction,
      prefetch_parameter_gathers=prefetch_parameter_gathers,
  )

  body_nodes = _body_nodes(gm)
  ao_nodes = {node for node in body_nodes if is_ao_transfer(node)}
  view_nodes = {node for node in body_nodes if _is_view(node)}
  node_layer_ids, layer_nodes = _group_nodes_by_layer(
      body_nodes, excluded=ao_nodes | view_nodes
  )
  layer_ids = sorted(layer_nodes)
  if not layer_ids:
    raise ValueError("Cannot split forward: no layer metadata was found")

  first_layer_index = next(
      index
      for index, node in enumerate(body_nodes)
      if node_layer_ids[node] >= 0
  )
  has_prefix = isolate_prefix and any(
      node.op == "call_function" and not is_ao_transfer(node)
      for node in body_nodes[:first_layer_index]
  )
  partition_offset = int(has_prefix)
  layer_to_target = {
      layer_id: partition_offset + index // layers_per_executable
      for index, layer_id in enumerate(layer_ids)
  }

  partition_map: dict[torch.fx.Node, int] = {}
  current_partition = 0
  target_partition = 0
  current_layer_id = -1
  collective_wait_counts = Counter(
      producer
      for node in body_nodes
      if is_wait_tensor(node)
      and (producer := collective_producer(node)) is not None
  )
  pending_collectives: dict[torch.fx.Node, int] = {}
  spmd_safe_depth = 0
  for node in body_nodes:
    if node in ao_nodes:
      continue
    layer_id = node_layer_ids[node]
    starts_layer = layer_id >= 0 and layer_id != current_layer_id
    if starts_layer:
      current_layer_id = layer_id
      target_partition = max(target_partition, layer_to_target[layer_id])
      if not pending_collectives and spmd_safe_depth == 0:
        current_partition = target_partition

    producer = collective_producer(node)
    if is_wait_tensor(node):
      if producer not in partition_map:
        raise ValueError(
            f"Collective producer for {node.name!r} is not partitioned"
        )
      partition_map[node] = partition_map[producer]
      remaining_waits = pending_collectives[producer] - 1
      if remaining_waits:
        pending_collectives[producer] = remaining_waits
      else:
        del pending_collectives[producer]
    elif is_getitem(node) and producer is not None:
      if producer not in partition_map:
        raise ValueError(
            f"Collective producer for {node.name!r} is not partitioned"
        )
      partition_map[node] = partition_map[producer]
    else:
      partition_map[node] = current_partition
      if is_collective(node) and not str(op_name(node)).startswith("tpu::"):
        pending_collectives[node] = max(1, collective_wait_counts[node])

    if _is_spmd_region_marker(node, "enter_spmd_safe_region"):
      spmd_safe_depth += 1
    elif _is_spmd_region_marker(node, "exit_spmd_safe_region"):
      spmd_safe_depth -= 1
      if spmd_safe_depth < 0:
        raise ValueError("Unbalanced TPU SPMD safe-region exit")

  if pending_collectives:
    raise ValueError(
        f"Forward graph has {len(pending_collectives)} unwaited collectives"
    )
  if spmd_safe_depth:
    raise ValueError("Unbalanced TPU SPMD safe-region entry")

  # A view left with its producer layer becomes a second executable output
  # beside its base, which XLA must materialize as a copy. Place each
  # size-preserving view with its earliest consumer so only the base crosses
  # the boundary. Slices stay put: moving one would pass its whole base.
  moved_views: Counter = Counter()
  for node in reversed(body_nodes):
    if node not in view_nodes or not _preserves_numel(node):
      continue
    user_partitions = [partition_map.get(user) for user in node.users]
    if user_partitions and None not in user_partitions:
      target = max(partition_map[node], min(user_partitions))
      if target != partition_map[node]:
        partition_map[node] = target
        moved_views[str(node.target)] += 1
  if moved_views:
    logger.info(
        "Placed %d forward views with their consumers: %s",
        sum(moved_views.values()),
        dict(moved_views),
    )

  place_ao_transfer_pairs(gm, partition_map)

  hoisted_any = False
  try:
    if prefetch_parameter_gathers:
      hoisted_any = _prefetch_forward_parameter_gathers(
          gm,
          partition_map,
          layer_nodes,
      )
    chunked = _materialize_partitioned_graph(
        gm, partition_map, layer_nodes
    )
  finally:
    for node in gm.graph.nodes:
      node.meta.pop(_HOIST_META, None)
      node.meta.pop(_LOCAL_GATHER_META, None)
  if hoisted_any:
    _hoist_prefetched_gathers(
        chunked.module, pin_fraction=prefetch_pin_fraction
    )
  target_count = (
      len(layer_ids) + layers_per_executable - 1
  ) // layers_per_executable + partition_offset
  actual_count = len(set(chunked.partition_map.values()))
  if actual_count != target_count:
    logger.warning(
        "Targeted %d TPU forward executables, produced %d after preserving "
        "layer, collective, and SPMD-safe boundaries",
        target_count,
        actual_count,
    )
  logger.info(
      "Split TPU forward graph into %d executables (prefix=%s): layers=%s",
      actual_count,
      has_prefix,
      chunked.layer_to_partition,
  )
  return chunked


def _collective_group_name(node: torch.fx.Node) -> str | None:
  """The ``group_name`` argument of a functional collective node, if any."""
  if "group_name" in node.kwargs:
    return node.kwargs["group_name"]
  schema = getattr(node.target, "_schema", None)
  if schema is None:
    return None
  for i, arg in enumerate(schema.arguments):
    if arg.name == "group_name" and i < len(node.args):
      return node.args[i]
  return None


def _collect_backward_collective_owners(
    collective_chains: dict[torch.fx.Node, set[torch.fx.Node]],
    n_layers: int,
    pipelined_kinds: tuple[str, ...] = (),
) -> dict[torch.fx.Node, tuple[str, int]]:
  """Assign each backward FSDP collective chain to the layer it serves.

  A parameter gather is owned by the layer of its first consumer, a gradient
  reduction by the layer that produced its input (``classify_fsdp_roles``).
  Collectives with neither role stay with their inputs. An all-gather or
  reduce-scatter of a ``pipelined_kinds`` kind that has neither role raises if
  it runs on the process group of a gradient reduction, since pipelining it as
  FSDP traffic would be wrong; on another group (e.g. the context-parallel K/V
  gathers and their gradient reduce-scatters) it is not FSDP traffic and stays
  with its inputs, except that such an off-FSDP gather (e.g. an expert-weight
  gather on its own mesh) is anchored as ``"act"`` to the latest layer among
  its chain's inputs, users and itself, so it does not float to the start of
  backward. Only gradient reductions name the FSDP groups: a gather of
  activations saved from forward is also fed only by graph inputs. Such a
  gather on another group (e.g. a recomputed context-parallel K/V gather) is
  owned as ``"act"``: it stays with the layer that reads it, is never
  pipelined, and does not count as that layer's parameter gather. Expert-
  parallel dispatcher collectives and non-float collectives are likewise
  anchored as ``"act"`` to their layer even when their process group aliases an
  FSDP group (``ep_degree == world_size``). Without any recognized gradient
  reduction, every other unrecognized collective raises.
  """
  owners: dict[torch.fx.Node, tuple[str, int]] = {}
  roles = classify_fsdp_roles(collective_chains)
  fsdp_groups = {
      _collective_group_name(launch)
      for launch, role in roles.items()
      if role == "rs"
  }
  for launch, role in roles.items():
    if role is None:
      if is_ep_collective(launch) or not is_floating_collective(launch):
        # EP token/routing collectives are never FSDP traffic, even when
        # ep_degree == world_size causes ep_pg to alias the default FSDP group.
        # Anchor them as "act" to their own layer (falling back to their
        # consumer layer for gathers fed only by saved residuals) so they stay
        # in their layer's compute partition rather than floating earlier.
        layer_id = _get_layer_id(launch)
        if 0 <= layer_id < n_layers:
          owners[launch] = ("act", layer_id)
        else:
          _, users = chain_boundary(collective_chains[launch])
          layer_ids = {
              i for i in (_get_layer_id(n) for n in users) if 0 <= i < n_layers
          }
          if layer_ids:
            owners[launch] = ("act", max(layer_ids))
        continue
      # Without a recognized gradient reduction there is no FSDP group to
      # tell CP traffic apart by, so keep the strict check.
      on_fsdp_group = (
          not fsdp_groups or _collective_group_name(launch) in fsdp_groups
      )
      if (
          (is_gather(launch) and "ag" in pipelined_kinds)
          or (is_reduce_scatter(launch) and "rs" in pipelined_kinds)
      ) and on_fsdp_group:
        raise ValueError(
            f"Backward collective {launch.name!r} is neither a parameter "
            "gather nor a gradient reduction, so fsdp_pipeline cannot move it "
            f"(group {_collective_group_name(launch)!r}; gradient reductions "
            f"run on {sorted(map(str, fsdp_groups))})"
        )
      if is_gather(launch) and not on_fsdp_group:
        # A backward gather off the FSDP groups (e.g. an expert-weight gather
        # on its own mesh) would otherwise float to the start of backward and
        # hold its output through every later layer. Anchor it as "act" to the
        # latest layer among its chain's inputs, users and itself.
        inputs, users = chain_boundary(collective_chains[launch])
        layer_ids = {
            i
            for i in (_get_layer_id(n) for n in (inputs | users | {launch}))
            if 0 <= i < n_layers
        }
        if layer_ids:
          owners[launch] = ("act", max(layer_ids))
      continue
    kind = role
    if (
        role == "ag"
        and fsdp_groups
        and _collective_group_name(launch) not in fsdp_groups
    ):
      # A gather of saved activations, not parameters: keep it with its
      # consumer layer. Leaving it unowned would place it with its graph
      # inputs, i.e. at the start of backward, holding every layer's gathered
      # activations at once.
      kind = "act"
    inputs, users = chain_boundary(collective_chains[launch])
    nodes = users if role == "ag" else inputs | {launch}
    layer_ids = {
        i for i in (_get_layer_id(n) for n in nodes) if 0 <= i < n_layers
    }
    if layer_ids:
      owners[launch] = (kind, max(layer_ids))
  return owners


def _validate_backward_partitions(
    partition_map: dict[torch.fx.Node, int],
    collective_chains: dict[torch.fx.Node, set[torch.fx.Node]],
) -> None:
  for producer, chain in collective_chains.items():
    partitions = {partition_map[node] for node in chain}
    if len(partitions) != 1:
      raise ValueError(
          f"Collective {producer.name!r} spans backward partitions "
          f"{sorted(partitions)}"
      )
  for node, partition in partition_map.items():
    for input_node in node.all_input_nodes:
      input_partition = partition_map.get(input_node)
      if input_partition is not None and input_partition > partition:
        raise ValueError(
            "Backward split has a reverse dependency: "
            f"{input_node.name} ({input_partition}) -> "
            f"{node.name} ({partition})"
        )


def split_backward_graph_by_layer(
    gm: torch.fx.GraphModule,
    *,
    n_layers: int,
    layers_per_executable: int = 1,
    pipeline_collectives: bool = False,
    pipeline_kinds: tuple[str, ...] = ("ag", "rs"),
    cpu_offload_prefetch_executables: int = 0,
    pin_deferred_rs_fraction: float | None = None,
    pin_deferred_rs_max_bytes: int = 0,
) -> PartitionedGraph:
  """Split backward by layer, optionally pipelining complete FSDP AG/RS pairs.

  The default keeps attributable FSDP collective chains with their layer and
  also supports backward graphs with no FSDP collectives; other collectives
  stay with their inputs. Pipelining moves the collectives of
  ``pipeline_kinds`` and requires their ownership for every layer so it can
  safely form fill, overlap, and drain stages; the rest stay with their layer.
  CPU-offload reload pairs may be placed a configured number of complete child
  executables before their first consumer; zero keeps the pair in the consumer
  child. With ``pin_deferred_rs_fraction``, gradient reductions deferred past
  their layer's executable (up to ``pin_deferred_rs_max_bytes`` when positive)
  are hoisted to the start of their executable and their waits are pinned at
  that fraction (``_hoist_and_pin_backward_rs``).
  """
  if n_layers < 1:
    raise ValueError(f"n_layers must be positive, got {n_layers}")
  if layers_per_executable < 1:
    raise ValueError(
        "layers_per_executable must be at least 1, got "
        f"{layers_per_executable}"
    )

  if pipeline_collectives and not pipeline_kinds:
    raise ValueError(
        "pipeline_collectives needs at least one of pipeline_kinds 'ag', 'rs'"
    )
  check_deferred_rs_pin_options(
      pin_deferred_rs_fraction, pin_deferred_rs_max_bytes
  )
  if pin_deferred_rs_fraction is not None and (
      not pipeline_collectives or "rs" not in pipeline_kinds
  ):
    raise ValueError(
        "pin_deferred_rs_fraction requires pipeline_collectives with 'rs' "
        "in pipeline_kinds"
    )

  body_nodes = _body_nodes(gm)
  ao_nodes = {node for node in body_nodes if is_ao_transfer(node)}
  collective_chains = collect_collective_chains(gm)
  collective_nodes: set[torch.fx.Node] = set().union(
      *collective_chains.values()
  )
  # A recomputed view keeps its producer layer's FQN but is consumed by the
  # layer being differentiated; place views with their first consumer instead.
  view_nodes = {node for node in body_nodes if _is_view(node)}
  _, layer_nodes = _group_nodes_by_layer(
      body_nodes, excluded=collective_nodes | ao_nodes | view_nodes
  )
  expected_layers = set(range(n_layers))
  if set(layer_nodes) != expected_layers:
    missing = sorted(expected_layers - layer_nodes.keys())
    unexpected = sorted(layer_nodes.keys() - expected_layers)
    raise ValueError(
        "Backward split requires compute metadata for every layer; "
        f"missing layers {missing}, unexpected layers {unexpected}"
    )

  layer_ids = sorted(layer_nodes, reverse=True)
  layer_indices = {
      layer_id: index for index, layer_id in enumerate(layer_ids)
  }
  compute_offset = 2 if pipeline_collectives else 1
  raw_layer_to_partition = {
      layer_id: compute_offset + index // layers_per_executable
      for layer_id, index in layer_indices.items()
  }
  owners = _collect_backward_collective_owners(
      collective_chains,
      n_layers,
      pipelined_kinds=pipeline_kinds if pipeline_collectives else (),
  )

  if pipeline_collectives:
    owned_collectives = set(owners.values())
    missing_comms = {}
    for layer_id in layer_ids:
      missing = tuple(
          kind
          for kind in pipeline_kinds
          if (kind, layer_id) not in owned_collectives
      )
      if missing:
        missing_comms[layer_id] = missing
    if missing_comms:
      raise ValueError(
          "FSDP backward pipeline requires AG and RS ownership for every "
          f"layer; missing {missing_comms}"
      )

  def collective_partition(kind: str, layer_id: int) -> int:
    if not pipeline_collectives or kind not in pipeline_kinds:
      return raw_layer_to_partition[layer_id]
    index = layer_indices[layer_id]
    if kind == "ag":
      return 1 if index == 0 else 2 + (index - 1) // layers_per_executable
    if index == len(layer_ids) - 1:
      return 3 + (len(layer_ids) - 1) // layers_per_executable
    return 2 + (index + 1) // layers_per_executable

  partition_map: dict[torch.fx.Node, int] = {}
  raw_collective_partitions: dict[str, dict[int, int]] = {
      "ag": {},
      "rs": {},
  }
  for launch, (kind, layer_id) in owners.items():
    partition = collective_partition(kind, layer_id)
    _assign_partition(
        partition_map,
        collective_chains[launch],
        partition,
        f"FSDP {kind} layer {layer_id}",
    )
    if kind in raw_collective_partitions:
      raw_collective_partitions[kind][layer_id] = partition

  for layer_id, nodes in layer_nodes.items():
    _assign_partition(
        partition_map,
        nodes,
        raw_layer_to_partition[layer_id],
        f"layer {layer_id}",
    )
  for node in reversed(body_nodes):
    if node in view_nodes and node not in partition_map:
      user_partitions = [
          partition_map[user] for user in node.users if user in partition_map
      ]
      if user_partitions:
        partition_map[node] = min(user_partitions)
  for node in body_nodes:
    if node not in partition_map and node not in ao_nodes:
      partition_map[node] = max(
          (
              partition_map[input_node]
              for input_node in node.all_input_nodes
              if input_node in partition_map
          ),
          default=0,
      )

  place_ao_transfer_pairs(
      gm,
      partition_map,
      backward_prefetch_executables=cpu_offload_prefetch_executables,
  )
  _validate_backward_partitions(partition_map, collective_chains)
  try:
    if pin_deferred_rs_fraction is not None:
      _mark_deferred_backward_rs(
          collective_chains,
          owners,
          partition_map,
          raw_layer_to_partition,
          max_bytes=pin_deferred_rs_max_bytes,
      )
    chunked = _materialize_partitioned_graph(
        gm,
        partition_map,
        layer_nodes,
        raw_collective_partitions,
    )
  finally:
    if pin_deferred_rs_fraction is not None:
      for node in gm.graph.nodes:
        node.meta.pop(_BWD_RS_META, None)
        node.meta.pop(_LOCAL_GATHER_META, None)
  if pin_deferred_rs_fraction is not None:
    _hoist_and_pin_backward_rs(chunked.module, pin_deferred_rs_fraction)
    # Re-order child inputs/outputs after hoisting deferred RS launches so
    # their newly early-read gradient inputs are ordered first for donation.
    _order_child_boundaries(chunked.module)
  logger.info(
      "Split TPU backward into %d executables with at most %d layers each "
      "(pipeline_collectives=%s): compute=%s collectives=%s",
      len(set(chunked.partition_map.values())),
      layers_per_executable,
      pipeline_collectives,
      chunked.layer_to_partition,
      chunked.collective_layer_to_partition,
  )
  return chunked


def split_forward_backward_graph(
    gm: torch.fx.GraphModule,
    example_inputs: tuple[Any, ...],
) -> SplitForwardBackwardGraph:
  """Partition a make_fx joint graph using ``autograd_backward`` metadata."""
  nodes = list(gm.graph.nodes)
  placeholders = [node for node in nodes if node.op == "placeholder"]
  if len(placeholders) != len(example_inputs):
    raise ValueError(
        "Graph input count does not match example inputs: "
        f"{len(placeholders)} != {len(example_inputs)}"
    )

  output_node = next(node for node in nodes if node.op == "output")
  original_outputs = _as_tuple(output_node.args[0])
  backward_node_set: set[torch.fx.Node] = set()
  for node in nodes:
    if node.op == "output":
      continue
    if _is_backward_node(node) or any(
        input_node in backward_node_set for input_node in node.all_input_nodes
    ):
      backward_node_set.add(node)
  backward_nodes = [node for node in nodes if node in backward_node_set]
  if not backward_nodes:
    raise ValueError("Cannot split a graph with no autograd_backward nodes")

  residual_nodes: list[torch.fx.Node] = []
  residual_set: set[torch.fx.Node] = set()
  backward_recomputed_nodes: set[torch.fx.Node] = set()
  missing = object()

  def make_available_to_backward(node: torch.fx.Node) -> None:
    if node in backward_node_set or node.op in ("placeholder", "get_attr"):
      return
    value = node.meta.get("val", missing)
    if value is missing:
      raise ValueError(
          f"Graph split boundary node {node.name!r} has no example value"
      )
    if isinstance(value, torch.Tensor):
      if node not in residual_set:
        residual_set.add(node)
        residual_nodes.append(node)
      return
    if node in backward_recomputed_nodes:
      return
    backward_recomputed_nodes.add(node)
    for input_node in node.all_input_nodes:
      make_available_to_backward(input_node)

  for node in backward_nodes:
    for input_node in node.all_input_nodes:
      make_available_to_backward(input_node)

  forward_output_positions: list[int] = []
  backward_output_positions: list[int] = []
  constant_outputs: dict[int, Any] = {}
  forward_output_nodes: list[torch.fx.Node] = []
  backward_output_nodes: list[torch.fx.Node] = []
  for position, output in enumerate(original_outputs):
    if not isinstance(output, torch.fx.Node):
      constant_outputs[position] = output
    elif (
        "val" in output.meta
        and not isinstance(output.meta["val"], torch.Tensor)
    ):
      constant_outputs[position] = output.meta["val"]
    elif output in backward_node_set:
      backward_output_positions.append(position)
      backward_output_nodes.append(output)
    else:
      forward_output_positions.append(position)
      forward_output_nodes.append(output)

  # Reuse GraphPP's forward-mutation analysis. ``mutation_saved_values`` are
  # forward-created tensor bases whose mutated contents backward must receive
  # as residuals. ``forward_mutation_outputs`` are otherwise-dead mutation
  # results exposed only to keep state updates (for example, MoE token-count
  # buffer writes) live in the forward graph; the wrapper ignores their values.
  mutation_saved_values, forward_mutation_outputs = (
      _forward_mutations_to_materialize(
          gm,
          fwd_outputs=forward_output_nodes,
          bwd_outputs=backward_output_nodes,
          backward_only_names=set(),
      )
  )
  for node in mutation_saved_values:
    make_available_to_backward(node)
  forward_mutation_outputs = [
      node
      for node in forward_mutation_outputs
      if node not in forward_output_nodes and node not in residual_set
  ]
  forward_roots = [
      *forward_output_nodes,
      *residual_nodes,
      *forward_mutation_outputs,
  ]
  forward_needed: set[torch.fx.Node] = set(placeholders)

  def add_forward_dependencies(node: torch.fx.Node) -> None:
    if node in forward_needed:
      return
    if node in backward_node_set:
      raise ValueError(
          f"Forward output {node.name!r} depends on a backward graph node"
      )
    forward_needed.add(node)
    for input_node in node.all_input_nodes:
      add_forward_dependencies(input_node)

  for root in forward_roots:
    add_forward_dependencies(root)

  discarded_forward_mutations = [
      node.name
      for node in nodes
      if node not in backward_node_set
      and node not in forward_needed
      and is_mutation_node(node)
  ]
  if discarded_forward_mutations:
    raise ValueError(
        "Graph split would discard forward mutation nodes: "
        f"{discarded_forward_mutations}"
    )

  forward_fx = torch.fx.Graph()
  forward_env: dict[torch.fx.Node, torch.fx.Node] = {}
  for node in nodes:
    if node.op == "output" or node not in forward_needed:
      continue
    forward_env[node] = forward_fx.node_copy(node, forward_env.__getitem__)
  forward_fx.output(
      tuple(forward_env[node] for node in forward_roots)
  )
  forward_gm = torch.fx.GraphModule(gm, forward_fx)
  forward_gm.graph.lint()
  forward_gm.recompile()

  backward_fx = torch.fx.Graph()
  backward_env: dict[torch.fx.Node, torch.fx.Node] = {}
  for node in placeholders:
    backward_env[node] = backward_fx.node_copy(node, lambda _: None)
  backward_get_attrs = {
      input_node
      for copied_node in [*backward_recomputed_nodes, *backward_nodes]
      for input_node in copied_node.all_input_nodes
      if input_node.op == "get_attr"
  }
  for node in nodes:
    if node in backward_get_attrs:
      backward_env[node] = backward_fx.node_copy(node, backward_env.__getitem__)
  for residual in residual_nodes:
    placeholder = backward_fx.placeholder(f"residual_{residual.name}")
    placeholder.meta = dict(residual.meta)
    backward_env[residual] = placeholder
  for node in nodes:
    if node in backward_recomputed_nodes or node in backward_node_set:
      backward_env[node] = backward_fx.node_copy(node, backward_env.__getitem__)
  backward_fx.output(tuple(backward_env[node] for node in backward_output_nodes))
  backward_gm = torch.fx.GraphModule(gm, backward_fx)
  backward_gm.graph.lint()
  backward_gm.recompile()

  residual_examples = tuple(node.meta["val"] for node in residual_nodes)
  logger.info(
      "Split TPU graph into %d forward and %d backward nodes with %d tensor "
      "residuals and %d side-effect outputs",
      len(list(forward_gm.graph.nodes)),
      len(list(backward_gm.graph.nodes)),
      len(residual_nodes),
      len(forward_mutation_outputs),
  )
  module = SplitForwardBackwardModule(
      forward_gm,
      backward_gm,
      forward_output_positions=tuple(forward_output_positions),
      backward_output_positions=tuple(backward_output_positions),
      constant_outputs=constant_outputs,
      num_direct_forward_outputs=len(forward_output_nodes),
      num_residual_outputs=len(residual_nodes),
      num_outputs=len(original_outputs),
  )
  return SplitForwardBackwardGraph(
      module=module,
      forward_graph=forward_gm,
      backward_graph=backward_gm,
      forward_example_inputs=example_inputs,
      backward_example_inputs=(*example_inputs, *residual_examples),
      residual_nodes=tuple(residual_nodes),
  )


__all__ = [
    "GraphSplitter",
    "PartitionedGraph",
    "SplitForwardBackwardGraph",
    "SplitForwardBackwardModule",
    "split_backward_graph_by_layer",
    "split_forward_backward_graph",
    "split_forward_graph_by_layer",
]
