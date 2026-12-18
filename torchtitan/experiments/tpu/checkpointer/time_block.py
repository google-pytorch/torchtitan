# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Structured timing block logging for Multi-Tier Checkpointing."""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

_IEC_UNITS: tuple[str, ...] = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")


def _format_bytes(num_bytes: float) -> str:
  value = float(num_bytes)
  for unit in _IEC_UNITS[:-1]:
    if abs(value) < 1024.0:
      if unit == "B":
        return f"{int(value)} B"
      return f"{value:.2f} {unit}"
    value /= 1024.0
  return f"{value:.2f} {_IEC_UNITS[-1]}"


class TimeBlock:
  """Context manager logging start, duration, and optional rate metrics."""

  def __init__(self, msg: str, level: int = logging.INFO) -> None:
    """Initializes the timing block."""
    self.msg = msg
    self.level = level
    self.data: dict[str, tuple[Any, str, bool]] = {}
    self.start_time = 0.0
    self.duration = 0.0

  def __enter__(self) -> TimeBlock:
    logger.log(self.level, "+ %s", self.msg)
    self.start_time = time.monotonic()
    return self

  def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
    del exc_val, exc_tb
    self.duration = time.monotonic() - self.start_time
    prefix = "! " if exc_type is not None else "- "
    parts = [f"{prefix}{self.msg}"]
    entries = dict(self.data)
    entries["duration"] = (self.duration, "s", False)
    for key, (value, unit, log_rate) in entries.items():
      parts.append(f"{key}={self._format_value(value, unit, log_rate)}")
    logger.log(self.level, "%s", "; ".join(parts))

  def _format_value(self, value: Any, unit: str, log_rate: bool) -> str:
    """Formats a metric value and optional throughput rate for exit logging."""
    if not isinstance(value, (int, float)):
      return str(value)
    effective_rate = log_rate and self.duration > 0.0
    if unit == "s":
      return f"{value:.2f} s"
    if unit == "B":
      formatted = _format_bytes(value)
      if effective_rate:
        formatted = f"{formatted} @ {_format_bytes(value / self.duration)}/s"
      return formatted
    formatted = f"{value:,}" + (f" {unit}" if unit else "")
    if effective_rate:
      rate = value / self.duration
      rate_unit = f" {unit}/s" if unit else "/s"
      formatted = f"{formatted} @ {rate:.3f}{rate_unit}"
    return formatted

  def append_msg(self, msg: str) -> None:
    """Appends extra detail to the operation description."""
    self.msg = f"{self.msg}; {msg}"

  def append_data(
      self,
      key: str,
      value: Any,
      unit: str = "",
      log_rate: bool = False,
  ) -> None:
    """Attaches a metric entry logged on block exit."""
    self.data[key] = (value, unit, log_rate)
