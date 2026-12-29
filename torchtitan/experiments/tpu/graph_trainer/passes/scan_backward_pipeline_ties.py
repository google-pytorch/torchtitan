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

"""Drop the MoE pipeline's forward ties from the backward scan body.

The 2-microbatch MoE pipeline (``layer_stack._prepare_moe_pipeline``) ties
each stage's outputs to the other microbatch's inputs with an optimization
barrier, so XLA overlaps one microbatch's collectives with the other's
compute. ``scan_remat_policy`` recomputes the forward in the backward body,
barriers included. There the recomputed tie (gathered tokens of microbatch
a, the normed input of microbatch b) makes microbatch a's dispatch gather
finish before microbatch b's starts, long before the gather's first use.
In the DeepSeek-V3 671B bf16 recipe on 256 chips, the backward body's two
recompute-dispatch gathers finish 300-600 instructions before their first
use (optimized HLO). The barriers that order the backward itself (the
``mode >= 2`` mirror ties on the gradients) stay.

The recomputed forward tie is the barrier that carries
``layer_stack.MOE_PIPELINE_TIE`` and the partitioner's forward tag inside a
backward scan body; each of its outputs is replaced by the matching input.
Values are unchanged. Cost: the gathered tokens can stay alive longer.

With ``fence_gather_inputs``, a tied value that a token all-gather reads (the
dispatch's local shard, ``normed_a``/``normed_b``) keeps its own
single-operand barrier. The tie also fenced the shard's layout: without it,
the gather reads the normed tokens that the shared expert's matmuls read, XLA
picks a transposed layout for them, and each gather kernel input needs a
full-size copy back (DeepSeek-V3 671B bf16 recipe, 256 chips, 4
sequences/core: 4 copies of bf16[131072, 56, 128] per layer, +0.59 s/step in
the optimized HLO and the profile).
The single-operand barrier ties the shard to nothing else, so the gather can
still finish at its first use.
"""

from __future__ import annotations

import logging
import operator

import torch
from torch import fx
from torch._inductor.fx_passes.bucketing import is_all_gather_into_tensor

from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
    MOE_PIPELINE_TIE,
)
from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_weight_prefetch import (
    is_gathered_tensor,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    _optimization_barrier,
)

logger = logging.getLogger(__name__)

_SCAN = torch.ops.higher_order.scan


def _is_backward_scan(node: fx.Node) -> bool:
    return (
        node.op == "call_function"
        and node.target is _SCAN
        and bool(node.meta.get("autograd_backward"))
    )


def _is_recomputed_pipeline_tie(node: fx.Node) -> bool:
    """A forward pipeline tie barrier that the partitioner replayed in backward."""
    return (
        node.op == "call_function"
        and "optimization_barrier" in str(node.target)
        and (node.meta.get("custom") or {}).get(MOE_PIPELINE_TIE, False)
        and node.meta.get("partitioner_tag") == "is_forward"
    )


def _is_view(node: fx.Node) -> bool:
    """A view, or the copy a functionalized graph traces it as."""
    target = node.target
    return isinstance(target, torch._ops.OpOverload) and (
        target.is_view
        or torch.Tag.view_copy in target.tags
        or target is torch.ops.aten._unsafe_view.default
    )


def _feeds_all_gather(value: fx.Node) -> bool:
    """Whether an all-gather reads ``value``, directly or through views/clones.

    A clone is followed because ``.contiguous()`` on a non-contiguous shard
    traces as one. FP8's token quantize (``ep_quantize_token_all_gather``) is
    not: the fence was measured only for BF16, and the pass raises there.
    """
    stack, visited = [value], {value}
    while stack:
        node = stack.pop()
        for user in node.users:
            if is_all_gather_into_tensor(user) or is_gathered_tensor(user):
                return True
            if user not in visited and (
                _is_view(user) or user.target is torch.ops.aten.clone.default
            ):
                visited.add(user)
                stack.append(user)
    return False


def _fence(graph: fx.Graph, value: fx.Node) -> fx.Node:
    """``value`` through its own single-operand optimization barrier."""
    barrier = graph.call_function(_optimization_barrier, (value,))
    barrier.meta = {"val": (value.meta["val"],)}
    fenced = graph.call_function(operator.getitem, (barrier, 0))
    fenced.meta = {**value.meta}
    return fenced


def _drop_ties(
    body: fx.GraphModule, *, fence_gather_inputs: bool
) -> tuple[int, int]:
    """Drops the recomputed ties; returns (ties, gather inputs fenced)."""
    ties = [n for n in body.graph.nodes if _is_recomputed_pipeline_tie(n)]
    fenced = 0
    for tie in ties:
        inputs = tie.args[0]
        for user in list(tie.users):
            assert user.target is operator.getitem, (
                f"pipeline tie {tie.name} has a non-getitem user {user.name}"
            )
            value = inputs[user.args[1]]
            if fence_gather_inputs and _feeds_all_gather(user):
                with body.graph.inserting_before(tie):
                    value = _fence(body.graph, value)
                fenced += 1
            user.replace_all_uses_with(value)
            body.graph.erase_node(user)
        body.graph.erase_node(tie)
    if ties:
        body.graph.lint()
        body.recompile()
    return len(ties), fenced


def apply_scan_backward_drop_pipeline_ties(
    gm: fx.GraphModule,
    example_inputs=None,
    *,
    fence_gather_inputs: bool = False,
) -> fx.GraphModule:
    """Removes the recomputed forward pipeline ties from each backward scan body.

    Args:
        gm: The traced step, modified in place.
        example_inputs: Unused; the pass-pipeline signature.
        fence_gather_inputs: Keep a single-operand barrier on each tied value
            a token all-gather reads (see the module docstring).

    Returns:
        ``gm``.

    Raises:
        ValueError: if no backward scan body has a recomputed pipeline tie
            (the MoE pipeline is off or not eligible), since enabling the
            pass there is a configuration error; or if
            ``fence_gather_inputs`` is set and no tied value feeds a gather.
    """
    del example_inputs
    dropped = total_fenced = 0
    scans = [n for n in gm.graph.nodes if _is_backward_scan(n)]
    for scan in scans:
        count, fenced = _drop_ties(
            getattr(gm, scan.args[0].target),
            fence_gather_inputs=fence_gather_inputs,
        )
        logger.info(
            "[scan_bwd_pipeline_ties] %s: %d recomputed forward ties dropped,"
            " %d gather inputs fenced",
            scan.name,
            count,
            fenced,
        )
        dropped += count
        total_fenced += fenced
    if not dropped:
        raise ValueError(
            "compile.scan_backward_drop_pipeline_ties found no recomputed MoE "
            f"pipeline tie in {len(scans)} backward scans; it needs "
            "compile.scan_moe_pipeline, compile.scan_moe_pipeline_barriers "
            ">= 1, and a pipeline-eligible MoE scan"
        )
    if fence_gather_inputs and not total_fenced:
        raise ValueError(
            "compile.scan_backward_drop_pipeline_ties_fence_gather_inputs "
            "found no tied value that feeds an all-gather in "
            f"{dropped} dropped ties"
        )
    return gm
