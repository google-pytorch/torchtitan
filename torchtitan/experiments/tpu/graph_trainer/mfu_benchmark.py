# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class MfuBenchmark:
    """Get a longer-time average without requiring a less frequent ``log_freq``
    for other metrics.
    """

    metrics_processor: Any
    start_step: int
    final_step: int
    num_flops_per_token: float | None = None
    _start_time: float | None = None
    _start_tokens: int | None = None
    _interval_flops: list[Any] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0 < self.start_step < self.final_step:
            raise ValueError("MFU benchmark requires 0 < start_step < final_step")
        for step in (self.start_step, self.final_step):
            if not self.metrics_processor.should_log(step):
                raise ValueError(
                    "MFU benchmark boundaries must also be metric log steps; "
                    f"step {step} is not logged"
                )
        if self.num_flops_per_token is None and not hasattr(
            self.metrics_processor, "num_flops_per_token"
        ):
            orig_log_async = getattr(self.metrics_processor, "log_async", None)
            if orig_log_async is not None:

                def _wrapped_log_async(step: int, *args: Any, **kwargs: Any) -> Any:
                    if self.start_step < step <= self.final_step:
                        if "num_flops" in kwargs:
                            self._interval_flops.append(kwargs["num_flops"])
                    return orig_log_async(step, *args, **kwargs)

                self.metrics_processor.log_async = _wrapped_log_async

    def record(
        self, step: int, ntokens_seen: int, num_flops: float | None = None
    ) -> None:
        """Record a boundary after the normal metrics path has drained the device."""
        if step == self.start_step:
            self._start_time = time.perf_counter()
            self._start_tokens = ntokens_seen
            return
        if step != self.final_step:
            return
        if self._start_time is None or self._start_tokens is None:
            raise RuntimeError("MFU benchmark final step reached before start step")

        elapsed = time.perf_counter() - self._start_time
        measured_steps = self.final_step - self.start_step
        tokens_per_rank = ntokens_seen - self._start_tokens
        non_data_parallel_size = (
            self.metrics_processor.parallelism_context.non_data_parallel_size
        )
        if num_flops is not None:
            total_flops = num_flops
        elif self._interval_flops:
            total_flops = sum(
                float(v.item() if hasattr(v, "item") else v)
                for v in self._interval_flops
            )
        else:
            flops_per_token = (
                self.num_flops_per_token
                if self.num_flops_per_token is not None
                else getattr(self.metrics_processor, "num_flops_per_token", 0.0)
            )
            total_flops = flops_per_token * tokens_per_rank
        tflops = total_flops / (elapsed * non_data_parallel_size) / 1e12
        peak_flops = self.metrics_processor.gpu_peak_flops
        mfu = 100 * tflops * 1e12 / peak_flops if peak_flops else 0.0
        logger.info(
            "[mfu_benchmark] start_step=%d final_step=%d "
            "measured_steps=%d wall=%.6fs mean_step_time=%.6fs "
            "tokens_per_rank=%d tflops=%.6f mfu=%.6f%%",
            self.start_step,
            self.final_step,
            measured_steps,
            elapsed,
            elapsed / measured_steps,
            tokens_per_rank,
            tflops,
            mfu,
        )
