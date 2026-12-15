# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Redistribution execution that builds fresh buffers with concatenation.

``_BucketedRedistributionRuntime`` packs into reserved, fixed-capacity buffers
with one region copy per span, and a backend whose buffers are immutable turns
each such write into a rebuild of the whole buffer. This runtime builds each
all-to-all input, compute tensor and storage update as one fresh tensor with
``torch.cat``, and runs the buckets one after another on the caller stream.

Every exchange is the schedule's ragged all-to-all (plans built with
``ragged=True``) on a ``[rows, 128]`` view, which is a bitcast of the packed
bytes in TPU's 2-D tiling, so the collective needs no relayout.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Generic

import torch
from torch import Tensor

from ._optimizer_reshard_runtime import _batched_copy_, _tensor_region_view
from ._optimizer_reshard_schedule import (
    _BucketPlan,
    _ItemT,
    _LocalBucketPlan,
    _PackedAllToAllSchedule,
    _PackedSpan,
    _RAGGED_ROW_WIDTH,
    _RedistributionBucketPlan,
    _TensorRegion,
)


__all__: list[str] = []


class _ConcatRedistributionRuntime(Generic[_ItemT]):
    """Execute bucket plans with fresh, concatenated buffers.

    Same interface and callback contract as ``_BucketedRedistributionRuntime``.
    Every bucket runs storage-to-compute, compute and compute-to-storage before
    the next one starts.
    """

    def __init__(self) -> None:
        # _get_ragged_metadata's device tensors, by id(schedule).
        self._ragged_metadata_cache: dict[
            int, tuple[_PackedAllToAllSchedule, tuple[Tensor, ...]]
        ] = {}
        # Materialized zeros templates for the ragged all-to-all's output
        # operand, by (rows, dtype). The op returns a new tensor and never
        # writes into the template, so one per size serves every call. Kept
        # only to keep a fresh fill out of the op's program (see _all_to_all).
        # TODO: delete this cache once torch-tpu PR 7342 lands; then pass a
        # fresh zeros tensor per call.
        self._ragged_outputs: dict[tuple[int, torch.dtype], Tensor] = {}

    def reserve_buffers(self, plans, *, local_tensor_spec) -> None:
        """Nothing to reserve: every buffer is built fresh."""

    def release_buffers(self) -> None:
        """Nothing reserved."""

    def run(
        self,
        plans: Sequence[_BucketPlan[_ItemT]],
        *,
        local_tensor_spec: Callable[
            [_ItemT], tuple[torch.Size, torch.dtype, torch.device]
        ],
        prepare: Callable[[_ItemT, Tensor], None],
        compute: Callable[[_ItemT, Tensor], None],
        finalize: Callable[[_ItemT, Tensor], None],
    ) -> None:
        for plan in plans:
            local_items = (
                plan.items
                if isinstance(plan, _LocalBucketPlan)
                else plan.unredistributed_items
            )
            for item in local_items:
                shape, dtype, device = local_tensor_spec(item)
                prepared = torch.empty(shape, dtype=dtype, device=device)
                prepare(item, prepared)
                compute(item, prepared)
                finalize(item, prepared)
            if isinstance(plan, _RedistributionBucketPlan):
                self._run_with_redistribution(plan, prepare, compute, finalize)

    def _run_with_redistribution(
        self,
        plan: _RedistributionBucketPlan[_ItemT],
        prepare: Callable[[_ItemT, Tensor], None],
        compute: Callable[[_ItemT, Tensor], None],
        finalize: Callable[[_ItemT, Tensor], None],
    ) -> None:
        participant = plan.group.local_participant
        to_compute = plan.storage_to_compute_schedule
        to_storage = plan.compute_to_storage_schedule
        items = plan.redistributed_items
        redistribution_plans = plan.redistribution_plans

        # Storage to compute.
        prepared_by_item = []
        for item, redistribution_plan in zip(items, redistribution_plans, strict=True):
            prepared = torch.empty(
                redistribution_plan.storage_partition(participant).tensor_shape,
                dtype=plan.dtype,
                device=plan.device,
            )
            prepare(item, prepared)
            prepared_by_item.append(prepared.to(plan.compute_dtype))
        received = self._all_to_all(
            to_compute,
            _pack(to_compute, prepared_by_item, plan.compute_dtype, plan.device),
        )
        del prepared_by_item

        # Compute.
        computed_by_item: list[Tensor | None] = []
        for index, (item, redistribution_plan) in enumerate(
            zip(items, redistribution_plans, strict=True)
        ):
            shape = redistribution_plan.compute_partition(participant).tensor_shape
            if not math.prod(shape):
                computed_by_item.append(None)
                continue
            compute_tensor = _unpack(
                received, to_compute.output_spans_by_parameter[index], shape
            )
            compute(item, compute_tensor)
            computed_by_item.append(compute_tensor)
        del received

        # Compute to storage.
        returned = self._all_to_all(
            to_storage,
            _pack(to_storage, computed_by_item, plan.compute_dtype, plan.device),
        )
        del computed_by_item
        for index, (item, redistribution_plan) in enumerate(
            zip(items, redistribution_plans, strict=True)
        ):
            update = _unpack(
                returned,
                to_storage.output_spans_by_parameter[index],
                redistribution_plan.storage_partition(participant).tensor_shape,
            )
            finalize(item, update.to(plan.dtype))

    def _all_to_all(self, schedule: _PackedAllToAllSchedule, input: Tensor) -> Tensor:
        """Run the schedule's ragged all-to-all (``torch.tpu.ops``, TPU process
        groups only); flat output of ``schedule.output_buffer_numel`` elements.
        """
        if not schedule.has_remote_transfers:
            return input.reshape(-1)
        layout = schedule.ragged
        assert layout is not None
        group = schedule.process_group
        operand = input.reshape(-1, _RAGGED_ROW_WIDTH)
        # TODO: Works around a race in TorchTPU's eager ragged all-to-all
        # (fix pending: torch-tpu PR 7342). TorchTPU fuses neighbouring eager
        # ops into the op's program, and the inlined fill of a fresh output
        # buffer can overwrite incoming transfers. So each call is fenced: the
        # output is a persistent zeros template, materialized once, and
        # operand and output are materialized before the call (without
        # waiting for the device). Drop the fences and the template cache
        # once PR 7342 lands.
        from torch_tpu._internal.sync import (  # pyre-ignore[21]
            synchronize as materialize,
        )

        key = (layout.output_rows, input.dtype)
        output = self._ragged_outputs.get(key)
        if output is None:
            output = input.new_zeros((layout.output_rows, _RAGGED_ROW_WIDTH))
            materialize([output], wait=True)
            self._ragged_outputs[key] = output
        materialize([operand, output], wait=False)
        received = torch.tpu.ops.ragged_all_to_all(  # type: ignore[attr-defined]
            operand,
            output,
            *self._get_ragged_metadata(schedule, input.device),
            group.group_name,
        )
        return received.reshape(-1)

    def _get_ragged_metadata(
        self, schedule: _PackedAllToAllSchedule, device: torch.device
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """The schedule's ragged layout as the collective's int32 device
        tensors (input offsets, send sizes, output offsets, receive sizes),
        built on first use. Plans are static, so this saves four host-to-device
        transfers per exchange."""
        cached = self._ragged_metadata_cache.get(id(schedule))
        if cached is None:
            layout = schedule.ragged
            assert layout is not None
            metadata = tuple(
                torch.tensor(values, dtype=torch.int32, device=device)
                for values in (
                    layout.input_offsets,
                    layout.send_sizes,
                    layout.output_offsets,
                    layout.recv_sizes,
                )
            )
            # The entry holds the schedule, so its id is not reused while cached.
            cached = (schedule, metadata)
            self._ragged_metadata_cache[id(schedule)] = cached
        return cached[1]


def _pack(
    schedule: _PackedAllToAllSchedule,
    sources: Sequence[Tensor | None],
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """The schedule's all-to-all input as one ``torch.cat``: each input span's
    data at its buffer offset, with zeros in the gaps.

    Returns ``[rows, 128]``: the planner makes every span and gap a multiple of
    128 elements, so the pieces concatenate straight into the collective's
    2-D tiling (a flat buffer would be relaid out).
    """
    # (buffer offset, data) for every span of every parameter, in buffer order.
    spans = sorted(
        (
            (span.buffer_offset, index, span.region)
            for index, parameter_spans in enumerate(schedule.input_spans_by_parameter)
            for span in parameter_spans
        ),
        key=lambda entry: entry[0],
    )
    starts = [offset for offset, _, _ in spans]
    data = []
    for _, index, region in spans:
        source = sources[index]
        assert source is not None
        data.append(_tensor_region_view(source, region).reshape(-1))
    # The gap before each span, and after the last one.
    ends = [start + piece.numel() for start, piece in zip(starts, data)]
    gaps = [
        start - end
        for end, start in zip([0, *ends], [*starts, schedule.input_buffer_numel])
    ]
    # One zeros tensor sliced for every gap: an owner gathering a matrix from
    # every rank can have a gap per piece, and on TPU eager each separate
    # torch.zeros is its own program (launch-bound at ~1024 per bucket).
    zeros = torch.zeros(max(gaps), dtype=dtype, device=device)
    pieces = []
    for gap, piece in zip(gaps, [*data, None]):
        if gap > 0:
            pieces.append(zeros[:gap])
        if piece is not None:
            pieces.append(piece)
    if not pieces:
        return torch.empty(0, _RAGGED_ROW_WIDTH, dtype=dtype, device=device)
    return torch.cat([piece.view(-1, _RAGGED_ROW_WIDTH) for piece in pieces])


def _unpack(
    buffer: Tensor, spans: Sequence[_PackedSpan], shape: tuple[int, ...]
) -> Tensor:
    """Build one tensor of ``shape`` from its received spans of ``buffer``.

    The spans tile the target exactly. When every span is full width (the
    target was split only along dim 0), they are row blocks: in row order,
    their views concatenate into the target (one span is the target).
    Otherwise (column blocks, or a grid) each span is copied into its region
    of a fresh tensor.
    """
    spans = sorted(spans, key=lambda span: span.region.offsets)
    views = [
        buffer[span.buffer_offset : span.buffer_offset + span.numel].view(
            span.region.shape
        )
        for span in spans
    ]
    if spans and all(tuple(span.region.shape[1:]) == shape[1:] for span in spans):
        return views[0] if len(views) == 1 else torch.cat(views)
    result = torch.empty(shape, dtype=buffer.dtype, device=buffer.device)
    _batched_copy_(
        tuple(_tensor_region_view(result, span.region) for span in spans),
        tuple(views),
    )
    return result
