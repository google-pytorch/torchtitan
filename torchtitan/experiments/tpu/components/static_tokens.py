"""`TT_STATIC_RANDOM_TOKENS=<seed>`: a benchmark workload switch for the TPU trainers.

Every microbatch's `input` and `labels` are replaced by one static batch of uniform random token ids
in `[0, TT_STATIC_RANDOM_VOCAB)` (default 129280, DeepSeek-V3's vocabulary), seeded by `<seed>` and
the global rank: the workload MaxLean's `synthetic_static_rbg` and MaxText's `dataset_type=synthetic`
benchmark on (uniform tokens, so balanced expert routing). The loader still runs (positions, padding
mask and the valid-token count are kept). Off when unset.
"""

import dataclasses
import logging
import os
from collections.abc import Iterator
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

__all__ = ["static_random_tokens"]


def static_random_tokens(gen: Iterator[Any]) -> Iterator[Any]:
  """`gen`'s microbatches, with `input` / `labels` replaced when `TT_STATIC_RANDOM_TOKENS` is set."""
  seed = os.environ.get("TT_STATIC_RANDOM_TOKENS")
  if not seed:
    yield from gen
    return
  vocab = int(os.environ.get("TT_STATIC_RANDOM_VOCAB", "129280"))
  rank = dist.get_rank() if dist.is_initialized() else 0
  static = None
  for mb in gen:
    if static is None:
      g = torch.Generator().manual_seed(int(seed) * 1000003 + rank)
      inp = torch.randint(0, vocab, mb.input.shape, generator=g, dtype=mb.input.dtype)
      lab = torch.randint(0, vocab, mb.labels.shape, generator=g, dtype=mb.labels.dtype)
      static = (inp, lab)
      logger.info("TT_STATIC_RANDOM_TOKENS=%s: static uniform tokens %s, vocab %d", seed,
                  tuple(inp.shape), vocab)
    yield dataclasses.replace(mb, input=static[0], labels=static[1])
