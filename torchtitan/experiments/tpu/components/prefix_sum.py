"""Exact integer prefix sums without XLA's associative-scan lowering."""

import torch
import torch.nn.functional as F


def int_cumsum(x: torch.Tensor, dim: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
  """``torch.cumsum(x, dim, dtype=dtype)`` for small integer tensors.

  ``torch.cumsum`` lowers to an associative ``scan``. Inside a scanned decoder
  layer the TPU7x compiler aborts on it in bf16 propagation ("Associative scan
  body has multiple callers"): XLA's collective pipeliner peels iterations of
  the layer ``while`` loop and leaves the cloned scans sharing one reducer
  computation (libtpu 0.0.50 and 0.0.51). The EP routing counts are short
  (experts or ranks along ``dim``), so add shifted copies instead:
  ceil(log2(n)) adds, exact on integers, nothing for XLA to scan.
  """
  y = x.to(dtype).movedim(dim, -1)
  n = y.shape[-1]
  shift = 1
  while shift < n:
    y = y + F.pad(y[..., :-shift], (shift, 0))
    shift *= 2
  return y.movedim(-1, dim)
