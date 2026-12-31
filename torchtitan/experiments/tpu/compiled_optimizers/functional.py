# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Functional optimizer step implementations for PyTorch-on-TPU.

Provides stateless functional optimizer kernels (such as `functional_adamw_step`)
used by `separate_graph` compiled optimizer execution. In-graph optimizer
execution delegates to upstream `TracedOptimizerStep`.
"""

from typing import List, Sequence, Tuple
import torch
import torch.optim.adamw as _adamw_mod


def functional_adamw_step(
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor],
    exp_avgs: Sequence[torch.Tensor],
    exp_avg_sqs: Sequence[torch.Tensor],
    steps: Sequence[torch.Tensor],
    lr: torch.Tensor,
    *,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    maximize: bool = False,
    foreach: bool = True,
    capturable: bool = True,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
  """Runs AdamW functionally by cloning state tensors before in-place modification.

    Args:
        params: Trainable parameter tensors.
        grads: Gradient tensors corresponding to params.
        exp_avgs: Exponential moving average of gradient tensors.
        exp_avg_sqs: Exponential moving average of squared gradient tensors.
        steps: Step counter tensors (one per parameter).
        lr: Scalar tensor representing learning rate.
        beta1: Coefficient used for computing running averages of gradient.
        beta2: Coefficient used for computing running averages of squared gradient.
        eps: Term added to the denominator to improve numerical stability.
        weight_decay: Weight decay (L2 penalty).
        maximize: Maximize the params based on the objective, instead of minimizing.
        foreach: Whether to use the foreach implementation of AdamW.
        capturable: Whether the optimizer step is capturable in CUDA/XLA graphs.

    Returns:
        A tuple of (new_params, new_exp_avgs, new_exp_avg_sqs, new_steps).
    """
  new_params = [p.clone() for p in params]
  new_eas = [ea.clone() for ea in exp_avgs]
  new_eass = [eas.clone() for eas in exp_avg_sqs]
  new_steps = [s.clone() for s in steps]
  grads_cast = [g.to(p.dtype) for g, p in zip(grads, params, strict=True)]

  _adamw_mod.adamw(
      new_params,
      grads_cast,
      new_eas,
      new_eass,
      [],
      new_steps,
      foreach=foreach,
      capturable=capturable,
      differentiable=False,
      fused=False,
      grad_scale=None,
      found_inf=None,
      has_complex=False,
      amsgrad=False,
      beta1=beta1,
      beta2=beta2,
      lr=lr,
      weight_decay=weight_decay,
      eps=eps,
      maximize=maximize,
  )
  return new_params, new_eas, new_eass, new_steps


__all__ = [
    "functional_adamw_step",
]
