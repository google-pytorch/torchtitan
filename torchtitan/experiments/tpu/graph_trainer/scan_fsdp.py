"""All-gather one decoder layer's weights, inside the scan body.

SimpleFSDP gathers on attribute access. Reading a stacked parameter therefore
pulls the whole ``[n_layers, ...]`` tensor, before the loop that consumes it, so
every layer's weights are resident at once. That stops fitting past a few tens
of billions of parameters.

Here the body takes this rank's shard of one layer and gathers that instead --
``n_layers`` times smaller. A functional collective traces into a scan body, so
the gather lowers into the loop and lands next to the compute that needs it.

``plan_stacked_gathers`` reads back what SimpleFSDP installed on the stacks;
``gather_slice`` is what the body calls on one row.

Recomputing this gather in the backward is safe, despite upstream's *Note
[Recomputing collectives in the partitioner]*: what that bans is a duplication
some ranks make and others don't, and every rank here compiles the same SPMD
graph.
"""

import dataclasses
import logging
import math
from typing import Any

# With torch_tpu, torch must be imported before spmd_types to avoid a circular
# import error. Import of torch autoloads torch_tpu which imports
# torch.distributed.fsdp which imports spmd_types still initializing.
import torch  # isort: skip

import spmd_types as spmd
import torch.distributed._functional_collectives as funcol
import torch.distributed.distributed_c10d as c10d
from torch import nn
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard

logger = logging.getLogger(__name__)

__all__ = [
    "ScanFSDPSpec",
    "check_grad_reduce_deferrable",
    "fence_deferred_carry_grad_init",
    "configure_simple_fsdp_shard_dims",
    "gather_like",
    "gather_slice",
    "gather_slice_deferred",
    "gathered_shape",
    "pending_grad",
    "plan_stacked_gathers",
    "reduce_max_like",
    "set_native_all_gather_dim",
]


@dataclasses.dataclass(frozen=True)
class ScanFSDPSpec:
    """How the scan body should gather one stacked parameter.

    Attributes:
        group_name: name of ``group``, kept for logging and ``repr``. The body
            never resolves it: ``""`` when there is no mesh at all.
        group: the shard axis's ``ProcessGroup``, or ``None`` when there is no
            mesh at all. Resolved here, outside ``scan``, because ``spmd_types``
            collectives take a ``ProcessGroup`` and resolving one by name is a
            C++ call (``c10d._resolve_process_group``) that Dynamo cannot trace
            inside ``scan``'s ``fullgraph=True`` capture of the body.
        param_dtype: compute dtype for the gathered weight; ``None`` leaves it
            alone.
        reduce_dtype: dtype to reduce the gradient in; ``None`` means reduce in
            whatever dtype the forward gathered in.
        sharded: ``False`` for a parameter SimpleFSDP left replicated. Nothing
            to gather in the forward; the gradient still has to be summed.
        replicate_group_name: name of ``replicate_group``, for logging.
        replicate_group: under ``hybrid_shard``, the ``ProcessGroup`` of the
            *replicate* mesh axis; ``None`` for a 1-D dp mesh. The forward needs
            nothing from it -- the weight is already replicated along it -- but
            the gradient is ``Partial`` on it and has to be summed.
        gather_dim: which axis of the per-layer slice to gather on -- the
            stack's shard axis minus the scan axis, so dim 1 becomes 0.

    Raises:
        ValueError: at construction, if a group name is given without its
            resolved group or vice versa. Failing here is deliberate: a spec
            that made the body resolve the name itself would only fail later,
            at trace time, inside ``scan``.
    """

    group_name: str
    group: c10d.ProcessGroup | None
    param_dtype: torch.dtype | None
    reduce_dtype: torch.dtype | None
    sharded: bool
    replicate_group_name: str | None = None
    replicate_group: c10d.ProcessGroup | None = None
    gather_dim: int = 0

    def __post_init__(self) -> None:
        if bool(self.group_name) != (self.group is not None):
            raise ValueError(
                "ScanFSDPSpec needs group_name and group together: got "
                f"group_name={self.group_name!r}, group={self.group!r}"
            )
        if (self.replicate_group_name is None) != (self.replicate_group is None):
            raise ValueError(
                "ScanFSDPSpec needs replicate_group_name and replicate_group "
                f"together: got replicate_group_name={self.replicate_group_name!r}, "
                f"replicate_group={self.replicate_group!r}"
            )


_orig_all_gather_single = funcol.all_gather_single
_orig_reduce_scatter_single = funcol.reduce_scatter_single

# `compile.scan_native_all_gather_dim`. Process-wide because the patched funcol
# collectives below are reached from `spmd.all_gather`, which has no config in
# hand; set by `apply_tpu_graph_trainer_model_transforms` for scanned models.
_native_all_gather_dim = False


def set_native_all_gather_dim(enabled: bool) -> None:
    """Sets whether aligned collectives on dim > 0 use TorchTPU's native dim ops.

    See ``_movedim_all_gather_tensor`` and ``_movedim_reduce_scatter_tensor``.
    """
    global _native_all_gather_dim
    _native_all_gather_dim = enabled


def _fold_rows(t: torch.Tensor, k: int) -> torch.Tensor:
    """Views 2-D `t` as `[rows * k, cols // k]`.

    `.contiguous()` can't be used here: it is a no-op at trace time when the
    fake tensor looks row-major, but TorchTPU may replay the graph with a
    transposed input (e.g. the fused loss's `lm_head` gradient), and `view`
    would then read it in the wrong order.
    `clone(memory_format=torch.contiguous_format)` always records the copy.
    """
    return t.clone(memory_format=torch.contiguous_format).view(
        t.shape[0] * k, t.shape[1] // k
    )


def _resolve_tpu_group(group: Any, tag: str = "") -> tuple[int, str] | None:
    """Resolves ``(group_size, group_name)`` for TorchTPU dim collectives."""
    if hasattr(group, "group_name") and hasattr(group, "size"):
        return int(group.size()), str(group.group_name)
    if isinstance(group, str):
        try:
            return int(c10d._get_group_size_by_name(group)), group
        except Exception:  # pylint: disable=broad-except
            return None
    try:
        group_name = funcol._resolve_group(group, tag)
        return int(c10d._get_group_size_by_name(group_name)), str(group_name)
    except Exception:  # pylint: disable=broad-except
        return None


def _is_native_tpu_ag_dim_aligned(
    shape: tuple[int, ...], gather_dim: int, itemsize: int = 2
) -> bool:
    """Checks TPU SparseCore tile alignment for native non-leading all-gather.

    Only targets large 3-D expert weight shards ``[E, D_shard, F]`` (``gather_dim=1``)
    so tiny 4-D params like ``conv1d`` weights ``[1, 2, 1, 4]`` stay on the
    ``funcol`` path where ``bucket_all_gathers`` packs them into a single async AG.
    8-bit tensors (FP8) pack 32 rows per sublane tile on TPU; wider dtypes use 8.
    """
    sublane = 32 if itemsize == 1 else 8
    return (
        len(shape) == 3
        and gather_dim == 1
        and shape[1] % sublane == 0
        and shape[2] % 128 == 0
        and shape[0] * shape[1] * shape[2] >= 1024 * 1024
    )


def _movedim_all_gather_tensor(
    self: torch.Tensor,
    gather_dim: int,
    group: Any,
    tag: str = "",
) -> torch.Tensor:
    """TPU-friendly drop-in replacement for `funcol.all_gather_single` / `all_gather_tensor`.

    Addresses two TPU performance issues in PyTorch's default all-gather:

    1. Gathering on `gather_dim > 0`:
       - Problem: PyTorch's default `funcol` implementation splits the output
         into `world_size` chunks and concatenates them along `gather_dim`,
         creating thousands of slice/concat ops at large scale.
       - Solution: When ``scan_native_all_gather_dim`` and gathering a tile-aligned
         3D+ TPU tensor on ``gather_dim > 0`` (e.g. MoE expert weights
         ``[E, D_shard, F]``), emit TorchTPU's native ``tpu::_all_gather_dim``
         directly so XLA SparseCore offload produces the consumer's ``{2,1,0}``
         layout with zero HBM transpose copies. Otherwise transpose
         ``gather_dim`` to dim 0, run a dim-0 all-gather, and transpose back.

    2. Unaligned 2-D weight shards (`rows % 8 != 0`):
       - Problem: TPU stores 2-D tensors in `(8, 128)` tiles. At high FSDP
         degrees, a rank's 2-D shard can have a row count not divisible by 8
         (e.g. 18 or 36 rows for fused `wqkv` at 512 ranks), forcing XLA to pad
         or relayout the collective.
       - Solution: Reshape `[rows, cols]` into `[rows * k, cols // k]` before
         the all-gather so the row count is a multiple of 8, then reshape back
         to `[-1, cols]` afterward.
    """
    if gather_dim < 0:
        gather_dim += self.ndim
    if (
        gather_dim != 0
        and _native_all_gather_dim
        and self.device.type == "tpu"
        and _is_native_tpu_ag_dim_aligned(
            tuple(self.shape), gather_dim, self.element_size()
        )
        and hasattr(getattr(torch.ops, "tpu", None), "_all_gather_dim")
    ):
        resolved = _resolve_tpu_group(group, tag)
        if resolved is not None:
            group_size, group_name = resolved
            return torch.ops.tpu._all_gather_dim.default(
                self.contiguous(), gather_dim, group_size, group_name
            )
    t = self.movedim(gather_dim, 0).contiguous() if gather_dim != 0 else self
    # Only 2-D shards fold: 1-D norms use 1-D tiles, and 3-D expert slices
    # `[E, D, F]` already tile on `(D, F)`.
    orig_cols = None
    if t.ndim == 2 and t.shape[0] % 8 != 0:
        k = 8 // math.gcd(t.shape[0], 8)
        if t.shape[1] % (k * 128) == 0:
            orig_cols = t.shape[1]
            t = _fold_rows(t, k)
    out = _orig_all_gather_single(t, gather_dim=0, group=group, tag=tag)
    if orig_cols is not None:
        out = out.reshape(-1, orig_cols)
    return out.movedim(0, gather_dim) if gather_dim != 0 else out


def _movedim_reduce_scatter_tensor(
    self: torch.Tensor,
    reduceOp: str,
    scatter_dim: int,
    group: Any,
    tag: str = "",
) -> torch.Tensor:
    """TPU-friendly drop-in replacement for `funcol.reduce_scatter_single` / `reduce_scatter_tensor`.

    The backward counterpart of `_movedim_all_gather_tensor`, applying the same
    two fixes:
    1. Transposes `scatter_dim` to dim 0 before reduce-scattering and back after.
    2. If a 2-D tensor's per-rank scattered output would have `shard_rows % 8 != 0`,
       folds `cols` into `rows` by `k = 8 // gcd(shard_rows, 8)` before the
       reduce-scatter and reshapes back after.
    """
    if scatter_dim < 0:
        scatter_dim += self.ndim
    if (
        scatter_dim != 0
        and _native_all_gather_dim
        and self.device.type == "tpu"
        and self.ndim == 3
        and hasattr(getattr(torch.ops, "tpu", None), "_reduce_scatter_dim")
    ):
        resolved = _resolve_tpu_group(group, tag)
        if resolved is not None:
            group_size, group_name = resolved
            if self.shape[scatter_dim] % group_size == 0:
                shard_shape = tuple(
                    s // group_size if i == scatter_dim else s
                    for i, s in enumerate(self.shape)
                )
                if _is_native_tpu_ag_dim_aligned(
                    shard_shape, scatter_dim, self.element_size()
                ):
                    return torch.ops.tpu._reduce_scatter_dim.default(
                        self.contiguous(),
                        reduceOp,
                        scatter_dim,
                        group_size,
                        group_name,
                    )
    t = self.movedim(scatter_dim, 0).contiguous() if scatter_dim != 0 else self
    orig_cols = None
    if t.ndim == 2:
        try:
            group_size = funcol.c10d._get_group_size_by_name(
                funcol._resolve_group(group, tag)
            )
        except Exception:  # pylint: disable=broad-except
            group_size = 0
        shard_rows = t.shape[0] // group_size if group_size > 0 else 0
        if (
            shard_rows > 0
            and t.shape[0] % group_size == 0
            and shard_rows % 8 != 0
        ):
            k = 8 // math.gcd(shard_rows, 8)
            if t.shape[1] % (k * 128) == 0:
                orig_cols = t.shape[1]
                t = _fold_rows(t, k)
    out = _orig_reduce_scatter_single(
        t, reduceOp=reduceOp, scatter_dim=0, group=group, tag=tag
    )
    if orig_cols is not None:
        out = out.reshape(-1, orig_cols)
    return out.movedim(0, scatter_dim) if scatter_dim != 0 else out


funcol.all_gather_single = _movedim_all_gather_tensor
funcol.all_gather_tensor = _movedim_all_gather_tensor
funcol.reduce_scatter_single = _movedim_reduce_scatter_tensor
funcol.reduce_scatter_tensor = _movedim_reduce_scatter_tensor


def gather_like(x: torch.Tensor, spec: ScanFSDPSpec) -> torch.Tensor:
    """All-gathers ``x`` as ``gather_slice`` gathers a sharded layer, no grad.

    For tensors derived from a shard -- e.g. its FP8 bits -- that must be
    gathered across the same group along ``spec.gather_dim``. Takes the
    already-resolved ``spec.group``, like ``gather_slice``, since the body must
    not resolve group names itself.
    """
    return _movedim_all_gather_tensor(x, spec.gather_dim, spec.group)


def reduce_max_like(x: torch.Tensor, spec: ScanFSDPSpec) -> torch.Tensor:
    """All-reduces ``x`` with elementwise max across ``spec.group``, no grad.

    Used for per-column FP8 absmax scales ``[1, N]`` whose reduction axis is
    independent of ``spec.gather_dim``.
    """
    return funcol.wait_tensor(funcol.all_reduce(x, "max", spec.group))


def gather_slice(shard: torch.Tensor, spec: ScanFSDPSpec | None) -> torch.Tensor:
    """Turns one layer's local shard into that layer's whole weight.

    Uses ``spmd_types`` explicit local collectives (``spmd.all_gather`` and
    ``spmd.convert``) so forward all-gather, backward reduce-scatter, HSDP
    replicate all-reduce, and mixed-precision ``param_dtype`` / ``reduce_dtype``
    casts all go through ``spmd_types``'s local autograd functions while routing
    through ``_movedim_all_gather_tensor`` and ``_movedim_reduce_scatter_tensor``
    above.
    """
    if spec is None:
        return shard
    shard_dtype = shard.dtype
    out_dtype = spec.param_dtype or shard_dtype
    bw_op_dtype = spec.reduce_dtype or out_dtype
    # Dtype of the tensor between two hops. Autograd casts each hop's incoming
    # gradient to that hop's output dtype, so it must be wide enough to hold
    # the previous reduction's `bw_op_dtype` result (bf16 master weights with
    # `reduce_dtype=float32` would otherwise round between reductions).
    mid_dtype = torch.promote_types(shard_dtype, bw_op_dtype)
    # Already-resolved `ProcessGroup`s: the body must not resolve names itself
    # (see `ScanFSDPSpec.group`).
    pg = spec.group
    rep_pg = spec.replicate_group

    # Disable spmd_types's thread-local traceback filter while inside the
    # `torch.ops.higher_order.scan` body so Dynamo does not reject `_tls`
    # attribute mutation during `scan`'s sub-trace.
    with spmd.traceback_filtering("off"):
        if not spec.sharded:
            if pg is None:
                # No mesh at all, so no other rank holds a gradient to add.
                return shard if spec.param_dtype is None else shard.to(spec.param_dtype)
            # Replicated on every axis it has: `spmd.convert(src=I, dst=R)` is a
            # forward identity (with optional `param_dtype` cast) whose backward
            # runs `spmd.all_reduce(src=P, dst=I)` in `bw_op_dtype`. Autograd
            # unwinds the hops in reverse, so the replicate axis goes first
            # here for the backward to reduce the shard axis first, as the
            # unrolled path does.
            group_pgs = (pg,) if rep_pg is None else (rep_pg, pg)
            x = shard
            # Only the last hop casts to `param_dtype`; earlier hops stay in
            # `mid_dtype` so every reduction sees an unrounded input, and only
            # the first hop's backward casts back to `shard_dtype`.
            for i, group_pg in enumerate(group_pgs):
                is_last = i == len(group_pgs) - 1
                x = spmd.convert(
                    x,
                    group_pg,
                    src=spmd.I,
                    dst=spmd.R,
                    op_dtype=out_dtype if is_last else mid_dtype,
                    out_dtype=out_dtype if is_last else mid_dtype,
                    backward_options={
                        "op_dtype": bw_op_dtype,
                        "out_dtype": shard_dtype if i == 0 else mid_dtype,
                    },
                )
            return x

        if rep_pg is not None:
            # HSDP: `convert(I -> R)` on the replicate axis first, then the
            # shard-axis `all_gather` below. In the backward, `all_gather`
            # reduce-scatters along the shard axis, and `convert` then
            # all-reduces the already-scattered `1/shard_degree` shard across
            # the replicate axis. The `convert` stays in `mid_dtype` so the
            # gradient between the two reductions is not rounded (see the
            # replicated case above); only the `all_gather` casts to
            # `param_dtype`.
            shard = spmd.convert(
                shard,
                rep_pg,
                src=spmd.I,
                dst=spmd.R,
                op_dtype=mid_dtype,
                out_dtype=mid_dtype,
                backward_options={
                    "op_dtype": bw_op_dtype,
                    "out_dtype": shard_dtype,
                },
            )
        return spmd.all_gather(
            shard,
            pg,
            src=spmd.S(spec.gather_dim),
            dst=spmd.R,
            op_dtype=spec.param_dtype,
            out_dtype=out_dtype,
            backward_options={
                "op_dtype": bw_op_dtype,
                "out_dtype": mid_dtype if rep_pg is not None else shard_dtype,
            },
        )


def check_grad_reduce_deferrable(name: str, spec: ScanFSDPSpec | None) -> None:
    """Raises unless ``name``'s gradient reduction can move to the next step.

    The deferred path reproduces only ``gather_slice``'s sharded case without a
    replicate axis: one reduce-scatter over ``spec.group``. A replicated stack
    (all-reduce) or an HSDP stack (reduce-scatter, then all-reduce) would need
    its own deferred reduction, so refuse them rather than reduce differently.
    """
    if spec is None or not spec.sharded or spec.replicate_group is not None:
        raise ValueError(
            f"compile.scan_deferred_grad_reduce lists {name}, but only a stack "
            "sharded over one axis, with no replicate axis, can defer its "
            f"reduce-scatter; its plan is {spec}"
        )


def gathered_shape(shard_shape: torch.Size, spec: ScanFSDPSpec) -> torch.Size:
    """The shape ``gather_slice`` returns for a layer shard of ``shard_shape``.

    Read outside ``scan``: ``ProcessGroup.size()`` is a C++ call Dynamo cannot
    trace inside the body (see ``ScanFSDPSpec.group``).
    """
    shape = list(shard_shape)
    shape[spec.gather_dim] *= spec.group.size()
    return torch.Size(shape)


def _deferred_carry_shape(shape: torch.Size, gather_dim: int) -> torch.Size:
    """Move ``gather_dim`` to axis 0 so deferred RS carries need no loop transpose."""
    if gather_dim == 0 or gather_dim >= len(shape):
        return torch.Size(shape)
    return torch.Size(
        (shape[gather_dim], *shape[:gather_dim], *shape[gather_dim + 1 :])
    )


class _GatherGradToCarry(torch.autograd.Function):
    """``gather_slice``'s forward; the gradient goes to ``pending``, unreduced.

    ``pending`` is a scan carry whose forward value is never read. Its gradient
    is the backward scan's carry, so this layer's gathered-weight gradient
    reaches the next backward step (the previous layer) whole, and that step's
    ``_ReduceCarriedGrad`` reduce-scatters it.
    """

    @staticmethod
    def forward(ctx, shard, pending, spec):
        del pending
        ctx.gather_dim = spec.gather_dim if spec.sharded else 0
        # Dynamo traces this inside the scan body: see `gather_slice`.
        with spmd.traceback_filtering("off"):
            return spmd.all_gather(
                shard,
                spec.group,
                src=spmd.S(spec.gather_dim),
                dst=spmd.R,
                op_dtype=spec.param_dtype,
                out_dtype=spec.param_dtype or shard.dtype,
            )

    @staticmethod
    def backward(ctx, grad):
        if ctx.gather_dim != 0:
            grad = grad.movedim(ctx.gather_dim, 0).contiguous()
        return None, grad, None


class _ReduceCarriedGrad(torch.autograd.Function):
    """Zeros forward; backward reduce-scatters the carried gradient.

    The reduce-scatter is the one ``gather_slice``'s ``spmd.all_gather``
    backward runs, with the same dtypes (``bw_op_dtype`` in, the shard's dtype
    out), so the reduced gradient is the in-step one, one scan step later. The
    carry is in ``bw_op_dtype`` too, so it does not round a gradient the
    in-step reduce-scatter would get unrounded. Carries with ``gather_dim != 0``
    (e.g. ``attention.wo``) store ``gather_dim`` at axis 0 across the ``while``
    back-edge so XLA folds the transpose into the producer matmul instead of
    emitting a 448 MiB HBM transpose copy before ``reduce-scatter``.
    """

    @staticmethod
    def forward(ctx, receiver, spec, shape):
        gather_dim = spec.gather_dim if spec.sharded else 0
        carry_shape = _deferred_carry_shape(shape, gather_dim)
        ctx.spec = spec
        ctx.shard_dtype = receiver.dtype
        ctx.gather_dim = gather_dim
        return torch.zeros(
            carry_shape,
            dtype=spec.reduce_dtype or spec.param_dtype or receiver.dtype,
            device=receiver.device,
        )

    @staticmethod
    def backward(ctx, grad):
        spec = ctx.spec
        d = ctx.gather_dim
        # Dynamo traces this backward with the scan body: see `gather_slice`.
        with spmd.traceback_filtering("off"):
            reduced = spmd.reduce_scatter(
                grad,
                spec.group,
                src=spmd.P,
                dst=spmd.S(0),
                scatter_dim=0,
                op_dtype=spec.reduce_dtype or spec.param_dtype or ctx.shard_dtype,
                out_dtype=ctx.shard_dtype,
            )
            if d != 0:
                reduced = reduced.movedim(0, d)
        return reduced, None, None


def gather_slice_deferred(
    shard: torch.Tensor, pending: torch.Tensor, spec: ScanFSDPSpec
) -> torch.Tensor:
    """``gather_slice``, with the gradient left unreduced in ``pending``.

    MaxText Lineage's backward scan does the same: it carries
    ``w_prev_grad_unreduced`` and reduces it in the next step
    (``maxtext/experimental/lineage/ops.py:806-815``). ``shard`` gets no
    gradient here; ``pending_grad`` delivers it.
    """
    return _GatherGradToCarry.apply(shard, pending, spec)


def pending_grad(
    receiver: torch.Tensor, spec: ScanFSDPSpec, shape: torch.Size
) -> torch.Tensor:
    """A zero carry of ``shape``; its gradient is reduce-scattered into ``receiver``.

    ``receiver`` is a layer shard (its shape and dtype); only its gradient is
    used.
    """
    return _ReduceCarriedGrad.apply(receiver, spec, shape)


class _FenceDeferredCarryInit(torch.autograd.Function):
    """Drops ``pending`` outputs in forward; fences zero grad-carries on TPU.

    Without an ``optimization_barrier`` on the zero initial backward carries,
    XLA's ``WhileLoopFusibleSinking::TryRewritingBroadcastAsAllocateBuffer``
    replaces each initial ``broadcast(0)`` carry outside ``while`` with
    ``AllocateBuffer`` and sinks ``select(iter == 0, 0, carry)`` into the
    ``while`` body. Because ``_ReduceCarriedGrad`` consumes ``carry`` in a
    non-fusible ``reduce-scatter`` collective, that sunken ``select``
    materializes a full-tensor HBM read+write on every backward layer (e.g.
    3.06 GiB x 2 per layer = 144.9 ms/step on DeepSeek-V3 671B). Wrapping the
    zero initial backward carries in ``optimization_barrier`` keeps the
    one-time zero initialization outside the backward ``while`` loop while
    leaving forward and backward values bit-identical.
    """

    @staticmethod
    def forward(ctx, carry: torch.Tensor, *pending_tensors: torch.Tensor):
        ctx.specs = [(t.shape, t.dtype) for t in pending_tensors]
        return carry.view_as(carry)

    @staticmethod
    def backward(ctx, grad_carry: torch.Tensor):
        zeros = [
            grad_carry.new_zeros(shape, dtype=dtype)
            for shape, dtype in ctx.specs
        ]
        tpu_mod = getattr(torch, "tpu", None)
        tpu_ops = getattr(tpu_mod, "ops", None)
        barrier = getattr(tpu_ops, "optimization_barrier", None)
        if (
            barrier is not None
            and zeros
            and grad_carry.device.type == "tpu"
        ):
            zeros = list(barrier(zeros))
        return (grad_carry, *zeros)


def fence_deferred_carry_grad_init(
    carry: torch.Tensor, pending: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Drops ``pending`` in forward and fences its zero backward init on TPU."""
    if not pending:
        return carry
    return _FenceDeferredCarryInit.apply(carry, *pending.values())


def plan_stacked_gathers(holder: nn.Module) -> dict[str, ScanFSDPSpec]:
    """Save what the body needs to know about each stack, before ``to_local``.

    The scan takes plain tensors, so the placements and dtypes that told
    SimpleFSDP how to gather are gone by the time the body runs. This reads
    them off the holder while they are still there and keeps them in a
    ``ScanFSDPSpec``, which is what ``gather_slice`` then dispatches on.

    The caller runs this on the first forward, not at construction: the model
    stacks itself in ``__init__``, which is before ``data_parallel`` and
    ``to_empty``, so there is nothing to read back yet.

    Raises:
        ValueError: on a mesh, placement or shard size the body cannot gather.
    """
    # Registered by `_register_parametrization` (see `simple_fsdp.py`). It is
    # missing only when the holder never went through `data_parallel`, and in
    # that case there is no mixed precision to mirror either.
    computation = getattr(holder, "_simple_fsdp_parametrization_list", [None])[0]
    param_dtype = computation.param_dtype if computation else None
    reduce_dtype = computation.reduce_dtype if computation else None

    plan: dict[str, ScanFSDPSpec] = {}
    n_sharded = 0
    for name, param in holder._parameters.items():
        if param is None:
            continue
        if not isinstance(param, DTensor):
            # Not under FSDP at all, so there is nothing to gather. Still
            # honour the compute dtype, so the scanned and unrolled paths agree.
            plan[name] = ScanFSDPSpec(
                group_name="",
                group=None,
                param_dtype=param_dtype,
                reduce_dtype=reduce_dtype,
                sharded=False,
            )
            continue

        mesh = param.device_mesh
        # 1-D: `fully_shard`, one Shard placement. 2-D: `hybrid_shard`, which
        # SimpleFSDP builds as exactly (Replicate(), Shard(dim)) over
        # ("dp_replicate", "fsdp") -- so the shard axis is the last one, and the
        # first contributes only the backward all-reduce.
        # The mesh axis FSDP shards on: the last one, except under EP, where
        # SimpleFSDP appends the model-parallel `ep` axis after it.
        fsdp_axis = mesh.ndim - 1
        if mesh.ndim == 1:
            replicate_group = None
            replicate_group_name = None
        elif (
            mesh.ndim == 2
            and mesh.mesh_dim_names is not None
            and mesh.mesh_dim_names[-1] == "ep"
            and isinstance(param.placements[-1], Shard)
        ):
            # A routed-expert stack under EP: (edp_shard, ep). The body works on
            # this rank's EP-local experts, so the `ep` axis stays local and
            # only `edp_shard` is gathered (see `shard_expert_stacks`).
            fsdp_axis = 0
            replicate_group = None
            replicate_group_name = None
        elif mesh.ndim == 2 and isinstance(param.placements[0], Replicate):
            replicate_group = mesh.get_group(0)
            replicate_group_name = replicate_group.group_name
        else:
            raise ValueError(
                "the scan body's gather understands a 1-D dp mesh or a 2-D "
                f"hybrid_shard mesh, got {mesh.ndim}-D with placements "
                f"{param.placements} for {name}"
            )
        placement = param.placements[fsdp_axis]
        if fsdp_axis != mesh.ndim - 1 and isinstance(placement, _StridedShard):
            # edp_shard on the expert axis that `ep` already splits: SimpleFSDP
            # records it as strided over the ep blocks. Each rank's edp_shard
            # pieces concatenate into its contiguous EP-local experts, so for
            # the body's gather it is a plain Shard of that axis.
            ep_placement = param.placements[-1]
            if (
                placement.dim != ep_placement.dim
                or placement.split_factor != mesh.size(mesh.ndim - 1)
            ):
                raise ValueError(
                    f"{name} is {placement} on edp_shard with {ep_placement} on "
                    "ep, which the scan body's gather does not handle"
                )
            placement = Shard(placement.dim)
        if isinstance(placement, Shard):
            if placement.dim == 0:
                raise ValueError(
                    f"{name} is sharded on dim 0, but dim 0 is the scan axis "
                    "and the body only ever sees one layer"
                )
            # Only the last axis shards the tensor, so only its degree matters.
            # `mesh.size()` is every axis multiplied together, which under
            # hybrid_shard asks for `replicate * shard` and rejects sizes that
            # shard fine.
            shard_degree = mesh.size(fsdp_axis)
            if param.shape[placement.dim] % shard_degree:
                # Uneven shards. `redistribute` pads around its all-gather, so
                # the unrolled path handles them; a bare collective cannot.
                raise ValueError(
                    f"{name} has dim {placement.dim} = {param.shape[placement.dim]}, "
                    f"which {shard_degree} ranks cannot shard evenly, and the "
                    "scan body's all-gather needs equal shards"
                )
            gather_dim = placement.dim - 1
            sharded = True
            n_sharded += 1
        elif isinstance(placement, Replicate):
            # `data_parallel` downgrades Shard to Replicate when the shard axis
            # is smaller than the mesh. Mirror that: no gather, but keep the
            # group, because the backward still has to sum the gradient.
            sharded = False
            gather_dim = 0
        else:
            # `Partial` would reach the body as a tensor still owing a sum, and
            # skipping it here would read it as a finished weight.
            raise ValueError(
                f"{name} is {placement} on the shard axis, and the scan body's "
                "gather handles only Shard and Replicate"
            )
        shard_group = mesh.get_group(fsdp_axis)
        plan[name] = ScanFSDPSpec(
            group_name=shard_group.group_name,
            group=shard_group,
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
            sharded=sharded,
            replicate_group_name=replicate_group_name,
            replicate_group=replicate_group,
            gather_dim=gather_dim,
        )

    logger.info(
        "Gathering %d/%d stacked weights per layer inside the scan body",
        n_sharded,
        len(plan),
    )
    return plan


def configure_simple_fsdp_shard_dims(
    model: nn.Module,
    parallelism_context: Any,
) -> list[str]:
    """Picks SimpleFSDP shard axes that divide evenly, for any decoder model.

    Plans an axis per layer stack (calling ``flatten_for`` first if present) and
    moves ``tok_embeddings`` / ``lm_head`` to their hidden axis (dim 1) when the
    vocabulary does not divide the FSDP degree (e.g. Llama 3's 128,256 over 512+ ranks).

    Args:
        model: The model to configure, before ``apply_simple_fsdp``.
        parallelism_context: Parallel dimensions; FSDP degree is ``dp_shard * cp``.

    Returns:
        FQNs of the modules moved to dim 1.
    """
    if parallelism_context is None:
        return []
    fsdp_degree = getattr(parallelism_context, "dp_shard", 1) * getattr(
        parallelism_context, "cp", 1
    )
    if fsdp_degree <= 1:
        return []

    # Layer stacking moves the layer weights into a holder, which plans an axis
    # per stack -- dim 1 of a stack is one axis further in than dim 1 of a layer.
    for holder in model.modules():
        if hasattr(holder, "plan_shard_dims"):
            if hasattr(holder, "flatten_for"):
                holder.flatten_for(fsdp_degree)
            holder._fsdp_shard_dim = holder.plan_shard_dims(fsdp_degree)

    hidden_axis_modules: list[str] = []
    for module_fqn in ("tok_embeddings", "lm_head"):
        module = getattr(model, module_fqn, None)
        if module is None or not hasattr(module, "weight"):
            continue
        weight = module.weight
        if weight.shape[0] % fsdp_degree == 0:
            continue
        if weight.ndim != 2 or (
            weight.shape[1] % fsdp_degree != 0 and weight.shape[1] >= fsdp_degree
        ):
            raise ValueError(
                f"Cannot FSDP-shard {module_fqn}.weight with shape "
                f"{tuple(weight.shape)} over {fsdp_degree} ranks"
            )
        # This is apply_simple_fsdp's documented per-submodule shard-axis hook,
        # also used by LayerStackHolder for stacked layer weights. When
        # `weight.shape[1] < fsdp_degree` (e.g. Llama 3 8B at 8192 ranks),
        # `data_parallel` downgrades `Shard(1)` to `Replicate()`.
        if weight.shape[1] < fsdp_degree:
            replicated_mib = weight.numel() * weight.element_size() / (1024**2)
            logger.warning(
                "%s.weight with shape %s has hidden dim %d < fsdp_degree %d; "
                "SimpleFSDP will replicate it (%.1f MiB parameter) instead of "
                "sharding.",
                module_fqn,
                tuple(weight.shape),
                weight.shape[1],
                fsdp_degree,
                replicated_mib,
            )
        setattr(module, "_fsdp_shard_dim", 1)
        hidden_axis_modules.append(module_fqn)
    return hidden_axis_modules
