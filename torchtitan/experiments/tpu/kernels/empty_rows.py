# Copyright 2026 Google LLC

"""Uninitialized TPU row buffers for ops that overwrite the rows they use.

torch_tpu lowers ``torch.empty`` / ``Tensor.new_empty`` to a fill with NaN (it
follows ``torch.utils.deterministic.fill_uninitialized_memory``), so on TPU an
"empty" buffer costs a full write of the buffer, the same as ``new_zeros``.
``jax.lax.empty`` lowers to XLA's ``AllocateBuffer`` custom call instead: a
buffer with undefined contents and no fill.

The EP ragged all-to-all uses it for receive buffers whose unwritten rows no
consumer reads (``ragged_uninitialized_buffers`` in ``token_dispatcher.py``).

``zero_rows`` is the zero-filled counterpart for FP8 buffers: torch_tpu cannot
build an FP8 scalar constant, so ``new_zeros`` fails on ``float8_e4m3fn`` TPU
tensors, while ``jnp.zeros`` in a JAX op works for any dtype.
"""

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas


def _empty_rows_jax(like: jax.Array, rows: int) -> jax.Array:
  # `like` only carries the dtype, the trailing dims and the device.
  return jax.lax.empty((rows, *like.shape[1:]), like.dtype)


_empty_rows = pallas.jax_op("tt_moe::empty_rows", _empty_rows_jax)


def empty_rows(like: torch.Tensor, rows: int) -> torch.Tensor:
  """An uninitialized ``[rows, *like.shape[1:]]`` buffer of ``like``'s dtype."""
  return _empty_rows(like, rows)


def _zero_rows_jax(like: jax.Array, rows: int) -> jax.Array:
  # `like` only carries the dtype, the trailing dims and the device.
  return jnp.zeros((rows, *like.shape[1:]), like.dtype)


_zero_rows = pallas.jax_op("tt_moe::zero_rows", _zero_rows_jax)


def zero_rows(like: torch.Tensor, rows: int) -> torch.Tensor:
  """A zero ``[rows, *like.shape[1:]]`` buffer of ``like``'s dtype (FP8 too)."""
  return _zero_rows(like, rows)
