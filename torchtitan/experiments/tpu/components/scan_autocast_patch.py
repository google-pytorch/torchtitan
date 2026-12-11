"""Let `scan` run under TPU autocast.

Autocast is a dispatch key. A higher-order op such as `scan` has no dtype rule
of its own, so for autocast it must fall through: skip the key at the `scan`
level and let autocast act on the ops inside the body. PyTorch does that for
every higher-order op through
`torch._ops._HIGHER_ORDER_OP_DEFAULT_FALLTHROUGH_DISPATCH_KEYS`, but that list
holds `AutocastCPU`, `AutocastCUDA` and `AutocastXPU` only. Out-of-tree backends
such as torch_tpu are `PrivateUse1` devices, whose autocast key is
`AutocastPrivateUse1`, so tracing `scan` under `torch.autocast("tpu", ...)`
fails with

  NotImplementedError: could not find kernel for HigherOrderOperator scan at
  dispatch key DispatchKey.AutocastPrivateUse1

TorchTitan's own TPU recipes do not run under TPU autocast (they cast to bf16
in FSDP), so they never reach this. verl's TPU engine does: it runs the
training step inside `torch.autocast("tpu", dtype=torch.bfloat16)`.

This file registers `AutocastPrivateUse1` as a fallthrough key of `scan_op`,
and of nothing else. With the key inactive, which is every TorchTitan recipe
today, the registration is never consulted, so traces and numerics do not
change. Under TPU autocast, the scan body then gets the same casts as the
unrolled layers, as it already does under CUDA autocast.

Delete this file once PyTorch adds `AutocastPrivateUse1` to
`_HIGHER_ORDER_OP_DEFAULT_FALLTHROUGH_DISPATCH_KEYS`; the patch then finds the
key already falling through and says so.
"""

import logging

import torch
from torch._higher_order_ops.scan import scan_op

logger = logging.getLogger(__name__)


def apply_scan_autocast_fallthrough_patch() -> bool:
    """Makes `scan_op` fall through `AutocastPrivateUse1`. Returns whether it did.

    Idempotent. Returns True when there is nothing to do as well (no such key in
    this torch, already falling through, or a real kernel registered for it).
    Returns False, with a warning, only when torch's private higher-order-op API
    no longer looks the way this expects; a run that never enters TPU autocast
    is unaffected by that, so the caller does not need to fail.
    """
    key = getattr(torch._C.DispatchKey, "AutocastPrivateUse1", None)
    if key is None:
        return True  # No out-of-tree autocast in this torch, so nothing to fix.
    keys = getattr(scan_op, "non_fallthrough_keys", None)
    kernels = getattr(scan_op, "py_kernels", None)
    if keys is None or kernels is None or not hasattr(scan_op, "fallthrough"):
        logger.warning(
            "Not letting scan fall through AutocastPrivateUse1: torch's"
            " HigherOrderOperator no longer has non_fallthrough_keys /"
            " py_kernels / fallthrough. scan under torch.autocast on TPU may"
            " fail; see"
            " torchtitan/experiments/tpu/components/scan_autocast_patch.py."
        )
        return False
    if key in kernels:
        return True  # Someone (e.g. torch_tpu) handles it for real; keep that.
    if not keys.has(key):
        if getattr(scan_op, "_torchtitan_autocast_patched", False):
            return True
        logger.info(
            "scan already falls through AutocastPrivateUse1; if torch now does"
            " this by default, delete"
            " torchtitan/experiments/tpu/components/scan_autocast_patch.py."
        )
        return True
    scan_op.fallthrough(key)
    scan_op._torchtitan_autocast_patched = True
    logger.info("Registered AutocastPrivateUse1 as a fallthrough key of scan")
    return True
