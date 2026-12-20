# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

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
"""

from __future__ import annotations

import logging
import operator

import torch
from torch import fx

from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
    MOE_PIPELINE_TIE,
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


def _drop_ties(body: fx.GraphModule) -> int:
    ties = [n for n in body.graph.nodes if _is_recomputed_pipeline_tie(n)]
    for tie in ties:
        inputs = tie.args[0]
        for user in list(tie.users):
            assert user.target is operator.getitem, (
                f"pipeline tie {tie.name} has a non-getitem user {user.name}"
            )
            user.replace_all_uses_with(inputs[user.args[1]])
            body.graph.erase_node(user)
        body.graph.erase_node(tie)
    if ties:
        body.graph.lint()
        body.recompile()
    return len(ties)


def apply_scan_backward_drop_pipeline_ties(
    gm: fx.GraphModule, example_inputs=None
) -> fx.GraphModule:
    """Removes the recomputed forward pipeline ties from each backward scan body.

    Args:
        gm: The traced step, modified in place.
        example_inputs: Unused; the pass-pipeline signature.

    Returns:
        ``gm``.

    Raises:
        ValueError: if no backward scan body has a recomputed pipeline tie
            (the MoE pipeline is off or not eligible), since enabling the
            pass there is a configuration error.
    """
    del example_inputs
    dropped = 0
    scans = [n for n in gm.graph.nodes if _is_backward_scan(n)]
    for scan in scans:
        count = _drop_ties(getattr(gm, scan.args[0].target))
        logger.info(
            "[scan_bwd_pipeline_ties] %s: %d recomputed forward ties dropped",
            scan.name,
            count,
        )
        dropped += count
    if not dropped:
        raise ValueError(
            "compile.scan_backward_drop_pipeline_ties found no recomputed MoE "
            f"pipeline tie in {len(scans)} backward scans; it needs "
            "TT_SCAN_MOE_PIPELINE and a pipeline-eligible MoE scan"
        )
    return gm
