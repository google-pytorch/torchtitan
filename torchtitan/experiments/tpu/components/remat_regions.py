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

import contextlib
import os
from contextlib import AbstractContextManager

from torch.fx.traceback import annotate

# The FX node annotation key whose value names a region.
REMAT_REGION = "remat_region"

# The Splash output and LSE that the attention backward reads.
ATTENTION_INNER_ATTENTION = "attention.inner_attention"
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
# The local FP8 token rows + scales that the EP dispatch all-gather sends,
# saved for the first pipeline chunk only (see `mark_first_pipeline_chunk`) so
# the backward does not re-quantize them. Scan only.
MOE_EP_DISPATCH_Q = "moe.ep_dispatch_q"
# Node meta key marking the first pipeline chunk. A key of its own, so inner
# regions keep it.
FIRST_PIPELINE_CHUNK = "tt_first_pipeline_chunk"
# TODO(jackoh): replace with a config field before review. The tag is applied
# in model code at trace time, which has no job config.
_SAVE_DISPATCH_ROWS_ENV = "TT_M1_SAVE_Q"


def save_dispatch_rows_enabled() -> bool:
  """Whether the dispatch rows are tagged for saving (``TT_M1_SAVE_Q=1``)."""
  return os.environ.get(_SAVE_DISPATCH_ROWS_ENV) == "1"


def mark_first_pipeline_chunk() -> AbstractContextManager[None]:
  """Tags the nodes traced inside as the first pipeline chunk's."""
  if not save_dispatch_rows_enabled():
    return contextlib.nullcontext()
  return annotate({FIRST_PIPELINE_CHUNK: True})


def dispatch_rows_region() -> AbstractContextManager[None]:
  """``MOE_EP_DISPATCH_Q`` around the dispatch rows' quantize, when enabled."""
  if not save_dispatch_rows_enabled():
    return contextlib.nullcontext()
  return annotate_region(MOE_EP_DISPATCH_Q)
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


def annotate_region(name: str) -> AbstractContextManager[None]:
  """Mark the FX nodes traced inside this ``with`` block as region ``name``.

  This only adds node metadata (``node.meta["custom"][REMAT_REGION]``); it does
  not change what runs.
  """
  return annotate({REMAT_REGION: name})
