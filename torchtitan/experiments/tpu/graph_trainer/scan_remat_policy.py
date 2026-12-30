"""Which values the scan body keeps for its backward, chosen by region.

``scan`` splits its body into forward and backward while it traces, before any
GraphTrainer memory policy runs. So ``scan_with_remat_policy`` runs the body
under selective activation checkpointing, and the policy decides from each
op's ``remat_region`` (see ``remat_regions.py``):

* ``moe.expert_counts``: save. Redoing the all-reduce is an exposed round trip.
* a region in ``save_regions``, e.g. ``attention.inner_attention``: save.
  ``layer_output`` is each layer's output in a body of several layers (a
  hybrid model's period), so backward does not replay a layer to rebuild the
  next one's input.
* everything else, the FSDP all-gather included: recompute. Saving the
  gather would keep every layer's whole weight.
"""

import functools
import warnings
from collections.abc import Callable, Collection

import torch
from torch._functorch import config as functorch_config
from torch import fx
from torch._higher_order_ops.scan import scan
from torch.utils.checkpoint import (
    checkpoint,
    CheckpointPolicy,
    create_selective_checkpoint_contexts,
)

from torchtitan.experiments.tpu.components.remat_regions import (
    ATTENTION_INDEXER_MASK,
    ATTENTION_INNER_ATTENTION,
    ATTENTION_QKV_A,
    ATTENTION_WO,
    FEED_FORWARD_W13,
    GATED_DELTA_CORE,
    GATED_DELTA_IN_PROJ,
    LAYER_OUTPUT,
    MOE_EXPERT_COUNTS,
    MOE_ROE_ROUTING,
    MOE_ROUTING,
    MOE_SHARED_EXPERTS_W13,
    REMAT_REGION,
)

__all__ = [
    "SCAN_ONLY_SAVE_REGIONS",
    "SCAN_SAVE_REGIONS",
    "scan_body_policy",
    "scan_with_remat_policy",
]

# The regions a scan body can be asked to save.
SCAN_SAVE_REGIONS = frozenset({
    ATTENTION_INDEXER_MASK,
    ATTENTION_INNER_ATTENTION,
    ATTENTION_QKV_A,
    ATTENTION_WO,
    FEED_FORWARD_W13,
    GATED_DELTA_CORE,
    GATED_DELTA_IN_PROJ,
    LAYER_OUTPUT,
    MOE_ROUTING,
    MOE_ROE_ROUTING,
    MOE_SHARED_EXPERTS_W13,
})
# The ones only the scan body marks, so the unrolled policy does not know them.
SCAN_ONLY_SAVE_REGIONS = frozenset({
    GATED_DELTA_CORE,
    GATED_DELTA_IN_PROJ,
    LAYER_OUTPUT,
})
# The ones a model may leave out of the body on purpose: DeepSeek-V3.2 builds
# no top-k mask when its sequences fit in the top-k, and runs as V3.
_OPTIONAL_SAVE_REGIONS = frozenset({ATTENTION_INDEXER_MASK})


def scan_body_policy(
    save_regions: Collection[str], saved: set[str] | None = None
) -> Callable:
    """The SAC policy: save the expert counts and ``save_regions``, recompute the rest.

    Adds each region it saves to ``saved``, if given.
    """
    save = {MOE_EXPERT_COUNTS, *save_regions}

    def policy(ctx, op, *args, **kwargs) -> CheckpointPolicy:
        custom = fx.traceback.get_current_meta().get("custom") or {}
        region = custom.get(REMAT_REGION)
        if region in save:
            if saved is not None:
                saved.add(region)
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.MUST_RECOMPUTE

    return policy


def _torch_has_scan_sac_fixes() -> bool:
    """Whether PyTorch has pytorch/pytorch#203334 and #203534.

    `_tag_recompute_for_partitioner` is #203534's switch. #203334's fix (re-running the
    body through an interpreter so node meta survives) adds no new name;
    `HopJointGraph._mark_rng_ops_as_must_save` was added in the same commit.
    """
    from torch._higher_order_ops import partitioner
    from torch.utils import checkpoint
    return hasattr(checkpoint, "_tag_recompute_for_partitioner") and hasattr(
        partitioner.HopJointGraph, "_mark_rng_ops_as_must_save"
    )


def _scan_with_static_shapes(body: Callable, init, xs):
    """``scan(body, init, xs)``, traced with the shapes it is given.

    Outside dynamo, ``scan`` runs through ``torch.compile``
    (``_hop_compile_and_call`` in torch/_higher_order_ops/utils.py), and every
    call compiles the same wrapper code. A second scan with other shapes in one
    trace -- a model scanned in segments, e.g. DeepSeek-V3's MoE layers after
    its dense layers -- recompiles it with automatic dynamic shapes, so the body
    sees symbolic weight shapes. Kernels without a symbolic fake kernel (the
    Pallas grouped matmul) then fail to trace. The shapes are static, so keep
    them static.
    """
    with torch._dynamo.config.patch(automatic_dynamic_shapes=False):
        return scan(body, init, xs)


def _validate_saved_regions(
    save_regions: Collection[str],
    saved: Collection[str],
    *,
    scope: str = "the scan body",
) -> None:
    """Validates requested save regions, warning on optional regions (e.g. V3.2 mask)."""
    missing = set(save_regions) - set(saved)
    if skipped := sorted(missing & _OPTIONAL_SAVE_REGIONS):
        warnings.warn(
            f"Save region(s) {skipped} matched no op in {scope}, so there "
            "is nothing to save (e.g. DeepSeek-V3.2 sequences no longer than "
            "the indexer's top-k run as V3)."
        )
        missing -= _OPTIONAL_SAVE_REGIONS
    if missing:
        raise ValueError(
            f"Save region(s) {sorted(missing)} matched no op in {scope}; "
            "the model or its tracing no longer exposes them (e.g. SDPA "
            "instead of Splash for attention.inner_attention)."
        )


def scan_with_remat_policy(
    body: Callable,
    init,
    xs,
    save_regions: Collection[str] = frozenset(),
    *,
    require_all: bool = True,
    saved_out: set[str] | None = None,
):
    """``scan(body, init, xs)``, with the body saving only what the policy picks.

    Raises if a requested save region matches no op in the body (when
    ``require_all=True``), e.g. ``attention.inner_attention`` with SDPA instead
    of Splash. Multi-segment callers (e.g. dense + MoE scans) may pass
    ``require_all=False`` and a shared ``saved_out`` set to validate coverage
    across the union of segments instead of requiring every segment to expose
    every region.
    """
    if not _torch_has_scan_sac_fixes():
        # The scan SAC fixes (pytorch/pytorch#203334, #203534) are in PyTorch 2.16.
        # Without them the policy cannot keep the gathered weights out of the
        # saved set, so recompute everything instead.
        warnings.warn(
            "PyTorch without pytorch/pytorch#203334 and #203534 (in 2.16): the "
            "scan body falls back to full recompute and saves no regions."
        )
        with functorch_config.patch(activation_memory_budget=0.0):
            return _scan_with_static_shapes(body, init, xs)
    unknown = set(save_regions) - SCAN_SAVE_REGIONS
    if unknown:
        raise ValueError(f"a scan body cannot save regions {sorted(unknown)}")
    if not torch.is_grad_enabled():
        # No backward (validation, inference): checkpoint would not run the policy
        # (it yields early without grad), so run plain scan and skip the region check.
        return _scan_with_static_shapes(body, init, xs)
    # Mutation allowed: the MoE aux loss all-reduces its saved counts in place,
    # once per mesh axis. This turns off SAC's mutation check for the whole
    # body. Safe: scan traces and functionalizes the body to build its backward,
    # so backward reads each saved value as it was when saved.
    saved: set[str] = set()
    context_fn = functools.partial(
        create_selective_checkpoint_contexts,
        scan_body_policy(save_regions, saved),
        allow_cache_entry_mutation=True,
    )

    def checkpointed(*args):
        return checkpoint(body, *args, use_reentrant=False, context_fn=context_fn)

    # No budget pin and no preserve_node_meta: min-cut honours every tag at
    # torch's default budget (1.0), and scan's partitioner keeps node meta
    # while it re-traces the body.
    result = _scan_with_static_shapes(checkpointed, init, xs)
    if saved_out is not None:
        saved_out.update(saved)
    if require_all:
        _validate_saved_regions(save_regions, saved, scope="the scan body")
    return result
