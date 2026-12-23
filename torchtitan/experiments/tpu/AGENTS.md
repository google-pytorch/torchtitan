# TorchTitan TPU Development Guide

This directory contains the Cloud TPU integration for `google-pytorch/torchtitan`.
Follow upstream conventions in `.claude/CLAUDE.md` alongside the TPU-specific
rules below.

## Configuration and Knobs

- **Knobs controlling training behavior belong in typed configs, not env vars.**
  Expose new training, model, or parallelism knobs as typed config fields (e.g.
  `tpu_job_config.py`, `graph_trainer/config.py`, `config_registry.py`) rather
  than `os.environ` / `os.getenv` flags or ad-hoc global state.
- **Gate fork behavior on explicit config, not implicit upstream state.** Do not
  infer opt-in behavior from whether an upstream-controlled argument or default
  happens to be `None` or unset; use an explicit config field.

## Upstream Compatibility and Code Placement

- **Keep TPU code in `torchtitan/experiments/tpu/`.** Avoid adding TPU-specific
  logic, imports (`torch_tpu`, `jax`, `tokamax`, `pallas`), or flags to shared
  `torchtitan/` code outside `torchtitan/experiments/tpu/` unless behind a
  device-neutral extension point. Prefer converters, overrides, or subclasses.
- **Isolate and document unavoidable shared-code divergences.** When a change to
  shared core code is required, keep it a small, device-neutral hook and add a
  brief comment explaining why it diverges and what upstream PR/issue tracks it.
- **No internal-only references.** Do not include non-public URLs, internal
  shortlinks, internal repository paths, or internal-only hostnames in code,
  comments, or PR descriptions. `b/` bug IDs (e.g. `TODO(b/123456)`) are okay,
  though public GitHub issues are preferred when appropriate.

## Graph Safety and Testing

- **Graph/compile safety.** Avoid patterns that cause graph breaks,
  recompilations per step, or unguarded `os.environ` mutations inside
  model/config constructors.
- **Test naming and base classes (`CONTRIBUTING.md`).**
  - `test_*.py`: CPU tests.
  - `*_tpu.py` (or `torchtitan/experiments/tpu/kernels/tests/*.py`): 1-chip
    `BaseAcceleratorDeviceTest`.
  - `*_distributed.py`: 8-chip `BaseDistributedDeviceTest`.
  - List temporarily broken tests in `.ci/discover_tpu_tests.py` with a reason
    instead of skipping or deleting them inline.
