"""Expert weight init without ``trunc_normal_``'s mask all-gather.

Workaround for torch < 2.17.0.dev20261208: there, DTensor ``any()`` in
``trunc_normal_``'s rejection loop all-gathers the bool mask, and on tpu7x these
subgroup all-gathers can halt the SparseCore. Only this init site is fixed:
any other ``any()`` / ``all()`` on a DTensor sharded over 3 mesh dims (e.g. a
NaN check on expert weights or grads) still all-gathers on 3 subgroups and can
halt the same way on those torch versions. Remove when the minimum torch pin
is >= 2.17.0.dev20261208 (PyTorch #204895).
"""

import functools
import inspect

import torch
from torch.distributed.tensor import DTensor

from torchtitan.models.base.module import Module

# Bounds this many std from the mean are never hit: one draw lands outside
# with chance 2 * Phi(-10) ~ 1.5e-23.
_UNREACHABLE_STDS = 10.0


def init_expert_param(module: Module, name: str, param: torch.Tensor) -> None:
    """Runs ``module``'s initializer for ``name``.

    A ``trunc_normal_`` on a sharded weight whose bounds are out of reach runs
    as ``normal_`` then ``clamp_``: the same distribution, with no collective.
    Every other initializer runs unchanged.
    """
    init_fn = (module._param_init or {}).get(name)
    if (
        isinstance(param, DTensor)
        and isinstance(init_fn, functools.partial)
        and init_fn.func is torch.nn.init.trunc_normal_
    ):
        bound = inspect.signature(torch.nn.init.trunc_normal_).bind(
            param, *init_fn.args, **init_fn.keywords
        )
        bound.apply_defaults()
        mean, std, a, b, generator = (
            bound.arguments[key] for key in ("mean", "std", "a", "b", "generator")
        )
        if std > 0 and min(mean - a, b - mean) >= _UNREACHABLE_STDS * std:
            with torch.no_grad():
                param.normal_(mean, std, generator=generator).clamp_(a, b)
            return
    Module._init_param(module, name, param)
