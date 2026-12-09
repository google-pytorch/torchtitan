# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Uninitialized TPU row buffers for ops that overwrite the rows they use.

torch_tpu lowers ``torch.empty`` / ``Tensor.new_empty`` to a fill with NaN (it
follows ``torch.utils.deterministic.fill_uninitialized_memory``), so on TPU an
"empty" buffer costs a full write of the buffer, the same as ``new_zeros``.
``jax.lax.empty`` lowers to XLA's ``AllocateBuffer`` custom call instead: a
buffer with undefined contents and no fill.

The EP ragged all-to-all uses it for receive buffers whose unwritten rows no
consumer reads (``ragged_uninitialized_buffers`` in ``token_dispatcher.py``).
"""

import jax
import torch
from torch_tpu._internal import pallas


def _empty_rows_jax(like: jax.Array, rows: int) -> jax.Array:
  # `like` only carries the dtype, the trailing dims and the device.
  return jax.lax.empty((rows, *like.shape[1:]), like.dtype)


_empty_rows = pallas.jax_op("tt_moe::empty_rows", _empty_rows_jax)


def empty_rows(like: torch.Tensor, rows: int) -> torch.Tensor:
  """An uninitialized ``[rows, *like.shape[1:]]`` buffer of ``like``'s dtype."""
  return _empty_rows(like, rows)
