# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Value checks shared by the graph-split barrier pin options.

A dependency-free leaf module: the trainer config validation (``config.py``)
and the split pass entry points (``graph_split.py``) both call these, so the
rules live in one place and neither module imports the other at runtime.
"""

import math


def check_open_unit_fraction(name: str, value: object) -> None:
  """Raises unless ``value`` is a real number strictly inside (0, 1)."""
  if (
      isinstance(value, bool)
      or not isinstance(value, (int, float))
      or math.isnan(value)
      or not 0.0 < value < 1.0
  ):
    raise ValueError(f"{name} must be in (0, 1), got {value!r}")


def check_nonneg_bytes(name: str, value: object) -> None:
  """Raises unless ``value`` is a nonnegative integer byte count."""
  if isinstance(value, bool) or not isinstance(value, int) or value < 0:
    raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")


def check_prefetch_pin_options(
    pin_fraction: float | None,
    *,
    prefetch_parameter_gathers: bool,
    fraction_name: str = "prefetch_pin_fraction",
    prefetch_name: str = "prefetch_parameter_gathers",
) -> None:
  """Checks the forward prefetched-gather pin fraction.

  Args:
    pin_fraction: The pin fraction, or None when pinning is off.
    prefetch_parameter_gathers: Whether forward parameter gathers are
      prefetched; the pin applies only to prefetched gathers.
    fraction_name: Name of the fraction option in error messages.
    prefetch_name: Name of the prefetch option in error messages.
  """
  if pin_fraction is None:
    return
  if not prefetch_parameter_gathers:
    raise ValueError(f"{fraction_name} requires {prefetch_name}")
  check_open_unit_fraction(fraction_name, pin_fraction)


def check_deferred_rs_pin_options(
    pin_fraction: float | None,
    max_bytes: int,
    *,
    fraction_name: str = "pin_deferred_rs_fraction",
    bytes_name: str = "pin_deferred_rs_max_bytes",
) -> None:
  """Checks the backward deferred gradient-reduction pin fraction and cap.

  Args:
    pin_fraction: The pin fraction, or None when pinning is off.
    max_bytes: Byte cap on pinned reductions' inputs; 0 means no cap.
    fraction_name: Name of the fraction option in error messages.
    bytes_name: Name of the byte-cap option in error messages.
  """
  check_nonneg_bytes(bytes_name, max_bytes)
  if max_bytes > 0 and pin_fraction is None:
    raise ValueError(f"{bytes_name} requires {fraction_name}")
  if pin_fraction is not None:
    check_open_unit_fraction(fraction_name, pin_fraction)
