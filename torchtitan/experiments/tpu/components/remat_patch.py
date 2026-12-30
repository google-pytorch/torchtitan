# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Temporary TPU workaround for ``torch_remat`` null-storage placeholder tensors.

Upstream ``torch_remat._placeholder._make_placeholder_tensor`` constructs
activation-checkpointing sentinels via ``placeholder.set_(_null_storage(...))``.
On ``PrivateUse1`` (``torch_tpu``), ``set_()`` with a null ``data_ptr`` raises
``NotImplementedError`` in eager mode. This patch catches that error on TPU
devices only and falls back to a zero-initialized strided tensor so eager
``activation_remat`` tests and runs work without modifying upstream
``torch_remat``.
"""

from functools import wraps
from typing import Any

import torch


def patch_torch_remat_tpu_placeholder() -> None:
  """Patches ``torch_remat`` placeholder creation for TPU devices."""
  try:
    from torch_remat import _api as remat_api  # pylint: disable=g-import-not-at-top
    from torch_remat import _placeholder as remat_placeholder  # pylint: disable=g-import-not-at-top
  except ImportError:
    return

  orig = getattr(remat_placeholder, "_make_placeholder_tensor", None)
  if orig is None or getattr(orig, "_tpu_placeholder_patched", False):
    return

  @wraps(orig)
  def _tpu_make_placeholder_tensor(
      metadata: Any, message: Any, *, requires_grad: bool = False
  ) -> torch.Tensor:
    try:
      return orig(metadata, message, requires_grad=requires_grad)
    except NotImplementedError:
      device = metadata.device
      if device.type not in ("tpu", "privateuseone"):
        raise
      shape = tuple(metadata.shape)
      stride = tuple(metadata.stride)
      contiguous_stride = []
      acc = 1
      for dim in reversed(shape):
        contiguous_stride.append(acc)
        acc *= max(dim, 1)
      contiguous_stride.reverse()
      if stride == tuple(contiguous_stride):
        tensor = torch.zeros(shape, dtype=metadata.dtype, device=device)
      else:
        elem_size = torch.empty(
            (), dtype=metadata.dtype, device="meta"
        ).element_size()
        storage_elems = (
            metadata.storage_nbytes + elem_size - 1
        ) // elem_size
        tensor = torch.zeros(
            (storage_elems,), dtype=metadata.dtype, device=device
        ).as_strided(shape, stride)
      if requires_grad:
        tensor.requires_grad_(True)
      return tensor

  _tpu_make_placeholder_tensor._tpu_placeholder_patched = True  # type: ignore[attr-defined]
  remat_placeholder._make_placeholder_tensor = _tpu_make_placeholder_tensor  # type: ignore[attr-defined]
  if hasattr(remat_api, "_make_placeholder_tensor"):
    remat_api._make_placeholder_tensor = _tpu_make_placeholder_tensor  # type: ignore[attr-defined]
