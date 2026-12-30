# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Names of the regions that TPU selective memory policies can save.

The names use upstream ``RegionAC``'s naming (``<block-relative module
FQN>.<local name>``), so eager and graph AC can later share one vocabulary.
``compile.save_regions`` and ``compile.save_last_n_layers`` take
these names.

Model code marks values that op names alone cannot tell apart by computing
them inside ``with annotate_region(<region name>):``.

This module imports only torch, so model code can use it without importing
the graph trainer.
"""

from contextlib import AbstractContextManager

from torch.fx.traceback import annotate

# The FX node annotation key whose value names a region.
REMAT_REGION = "remat_region"

# The Splash output and LSE that the attention backward reads.
ATTENTION_INNER_ATTENTION = "attention.inner_attention"
# The attention output projection ``wo(o)`` before the post-attention residual
# add. Saving it avoids recomputing ``wo(o)`` in backward to rebuild ``x + wo(o)``.
ATTENTION_WO = "attention.wo"
# The MLA low-rank query/KV input projections ``wq_a(x)`` and ``wkv_a(x)``
# (leaving ``q_norm``, ``kv_norm``, and RoPE untagged so they recompute on VPU).
ATTENTION_QKV_A = "attention.qkv_a"
# DeepSeek-V3.2's packed top-k mask (``mask_bits``) that the MLA Splash
# backward reads. Saving it lets backward skip re-running the indexer (score
# einsum and top-k), at 1/8 of a bool mask's bytes.
ATTENTION_INDEXER_MASK = "attention.indexer_mask"
# Each MoE layer's routing: the router's top-k expert ids (upstream's
# ``routing_decision`` region in ``TokenChoiceTopKRouter``) and the
# expert-sort permutation that ``token_dispatcher.local_reorder`` computes from
# them.
MOE_ROUTING = "moe.routing"
# Ring-of-Experts routing tables (expert sort, window, gather-reduce block
# tables) computed from the all-gathered top-k ids; small integer tensors.
MOE_ROE_ROUTING = "moe.roe_routing"
# Expert-parallel activation dispatch outputs (Ring-of-Experts all-gather and
# ragged_all_to_all dispatch).
MOE_EP_DISPATCH = "moe.ep_dispatch"
# Each layer's FFN gate+up pre-activation projection (``w13(x)`` before SwiGLU).
# Saving pre-SwiGLU ``[T, 2F]`` while keeping SwiGLU ``MUST_RECOMPUTE`` avoids
# recomputing the ``w13`` MXU matmul in backward.
FEED_FORWARD_W13 = "feed_forward.w13"
# Each MoE layer's shared-expert gate+up pre-activation projection (``w13(x)``
# before SwiGLU), separated from ``feed_forward.w13`` for independent toggling.
MOE_SHARED_EXPERTS_W13 = "moe.shared_experts.w13"
# Each layer's FFN down-projection output (the w2 matmul), which the post-FFN
# norm backward reads; saving it avoids recomputing that matmul.
FEED_FORWARD_W2 = "feed_forward.w2"
# The MoE aux loss's all-reduced expert counts. The scan body always saves
# them: redoing the all-reduce in backward is an exposed round trip per layer.
# Set on `_all_reduce_expert_counts` in `models/common/moe.py`; keep in sync.
MOE_EXPERT_COUNTS = "moe.expert_counts"
# Each non-last layer's output in a scan body that runs several layers (a
# hybrid model's period). `LayerStack` marks it; scan only.
LAYER_OUTPUT = "layer_output"
# The fused Conv1D + GatedDeltaNet forward kernel's output and VJP residuals
# (`kernels/fused_gdn_op.py`). Saving them skips the forward kernel replay in
# backward at the cost of keeping the residuals. Scan only.
GATED_DELTA_CORE = "gated_delta.core"
# The GatedDeltaNet input projections (q, k, v, z, a, b) in
# `qwen3_5/gated_delta.py`. Weight accesses happen outside the region so an
# FSDP all-gather is never tagged. Scan only.
GATED_DELTA_IN_PROJ = "gated_delta.in_proj"


def annotate_region(name: str) -> AbstractContextManager[None]:
  """Mark the FX nodes traced inside this ``with`` block as region ``name``.

  This only adds node metadata (``node.meta["custom"][REMAT_REGION]``); it does
  not change what runs.
  """
  return annotate({REMAT_REGION: name})
