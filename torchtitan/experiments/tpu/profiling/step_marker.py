"""Marks TPU training steps for XProf.

`torch.profiler.profile` with a schedule records each step as a
"ProfilerStep#<N>" span, which TorchTPU turns into an XProf training step. When
TorchTitan's `torch.profiler` isn't recording steps, for example when XProf
captures a profile on demand or TorchTitan runs the JAX profiler, this records
the same span itself so that XProf still finds the steps.
"""

from collections.abc import Iterator
import contextlib

import torch

# Whether TorchTitan's `torch.profiler` records its own ProfilerStep spans; set
# by profiler_workaround.py when the profiler is entered and exited.
_torch_profiler_records_steps = False


def set_torch_profiler_records_steps(records_steps: bool) -> None:
  """Sets whether `torch.profiler` records the ProfilerStep spans itself."""
  global _torch_profiler_records_steps
  _torch_profiler_records_steps = records_steps


@contextlib.contextmanager
def training_step_marker(step: int) -> Iterator[None]:
  """Marks the enclosed code as training step `step` for XProf."""
  if _torch_profiler_records_steps:
    yield
    return
  with torch.profiler.record_function(f"ProfilerStep#{step}"):
    yield
