# Review guide: google-pytorch/torchtitan

This repository is Google's distribution of `pytorch/torchtitan`, adding Cloud TPU
training support via `torch_tpu`. It tracks upstream closely (`CONTRIBUTING.md`).

## 1. How to review

Read the PR description, the diff, and each changed file in `./pr` along with its
callers. Check every repo-wide rule below and any area rule matching a changed path.

Anchor each finding on a line the PR adds or changes. For a missed sibling file or
missing test/evidence, anchor on the changed line that causes or needs it. Put
title/description issues in the summary.

Order findings blocking first, then should-fix, most severe first within each.
Drop anything covered by section 5 before posting.

## 2. How to comment

- Put the severity in the label field (`blocking` or `should-fix`), not in the
  comment text. Put minor polish under `nits` and unconfirmed items under `questions`
  in the summary.
- One issue per inline comment, on the exact line, concise and concrete.
- You can read only this repository (`./` base and `./pr` head). Do not cite
  upstream `pytorch/torchtitan` or `torch_tpu` files you cannot read; frame any
  suspected external mismatch as a question stating what to verify.
- Write people's names as plain text, never as `@`-mentions.

## 3. Repo-wide rules

### Internal references
- [B] **No Google-internal references.** Flag internal URLs/shortlinks (`go/`,
  `cl/`), `google3` paths, Borg/XManager references, or internal-only hostnames
  that outside readers cannot open (including in PR descriptions). For `cl/`
  links, ask the author to consider replacing them with the public commit or PR
  link.
- [N] **Buganizer (`b/`) links.** `b/` bug IDs (e.g. `TODO(b/123456)`) are
  okay, but flag new `b/` links as a nit to ask the author to consider whether
  a GitHub issue exists or is more appropriate.

### Upstream compatibility and placement
- [B] **Keep TPU code in `torchtitan/experiments/tpu/`.** Flag TPU-specific logic,
  imports (`torch_tpu`, `jax`, `tokamax`, `pallas`), or flags added to shared
  `torchtitan/` code outside `torchtitan/experiments/tpu/` unless behind a
  device-neutral extension point. Prefer converters, overrides, or subclasses over
  editing shared upstream files directly.
- [S] **Isolate and document unavoidable shared-code divergences.** When a change
  to shared core code (`models/`, `components/`, `config/`, `distributed/`,
  `train.py`, `trainer.py`) is truly required, keep it a small, device-neutral
  hook that follows upstream config dataclass, registry, naming, and test layout
  conventions so it can be upstreamed cleanly. Add a brief comment explaining why
  it diverges and what upstream PR/issue tracks it.
- [B] **Gate fork behavior on explicit config, not implicit upstream state.** Do
  not infer opt-in behavior from whether an upstream-controlled argument or
  default happens to be `None` or unset; upstream may start populating it
  unconditionally in a future sync. Use an explicit config field instead.
- [S] **Do not couple to private upstream internals or tensor layouts.** Flag code
  that duplicates private hooks, hardcodes internal parameter names/shapes, or
  reaches into internal modules across package boundaries; prefer centralized
  adapters behind public interfaces.

### Correctness and tests
- [B] **Crashes, wrong output, and silent regressions.** Flag bugs that cause
  crashes, numerical/gradient mismatches, shape/sharding mismatches, missing
  collectives, or silent fallbacks/regressions. Give the concrete inputs/config
  that trigger the bug.
- [S] **Tests and verification.** Changes to shared code should include CPU unit
  tests (`tests/unit_tests/`). Changes under `torchtitan/experiments/tpu/` should
  include unit/distributed tests or training verification in the PR description
  (per `CONTRIBUTING.md`).
- [S] **Bug fixes need a regression test.** A bug fix in testable code should
  include a test that fails without the fix (not just testing inputs where old
  and new code agree).
- [B] **Test naming and base classes (`CONTRIBUTING.md`).** Follow the
  filename-to-hardware convention (`test_*.py` for CPU, `*_tpu.py` or
  `torchtitan/experiments/tpu/kernels/tests/*.py` for 1-chip
  `BaseAcceleratorDeviceTest`, and `*_distributed.py` for 8-chip
  `BaseDistributedDeviceTest`; `.ci/discover_tpu_tests.py` routes GitHub CI by
  base class while internal builds route by filename). Flag
  `BaseDistributedDeviceTest` outside `*_distributed.py`,
  `BaseAcceleratorDeviceTest` in plain `test_*.py` outside
  `torchtitan/experiments/tpu/kernels/tests/`, or tests skipped/deleted inline
  instead of listed in `.ci/discover_tpu_tests.py` with a reason.
- [S] **PR description.** The description should explain what changed, why, and how
  it was tested.

## 4. Area rules

- `torchtitan/experiments/tpu/**`:
  - [B] **Graph/compile safety.** Flag patterns that cause graph breaks,
    recompilations per step, or unguarded `os.environ` mutations inside model/config
    constructors.
  - [S] **Config and recipe isolation.** New recipes and flags should use typed
    config fields (`config_registry.py`, `tpu_job_config.py`) rather than ad-hoc
    global state.
- `.github/workflows/**`, `.ci/**`:
  - [B] **Workflow security.** Flag `pull_request_target` or comment-triggered
    workflows that check out or execute untrusted PR code with repo secrets.

## 5. Do not flag

- Do not suggest an alternative design solely because another approach exists;
  only offer one if it clearly simplifies the code, makes upstreaming easier,
  or integrates better with existing patterns.
- Do not claim a change is faster or slower; ask for a benchmark, step time, or
  XProf trace if performance is the PR's stated goal.
- Do not comment on `tests/assets/**` golden loss/fixture files unless malformed.
- Do not nitpick formatting, import ordering, or docstring style unless it violates
  an explicit repo convention or hurts readability.
- **Pre-existing issues:** Do not flag bugs or style issues in untouched or merely
  moved code unless the PR starts relying on or exposing them.
- **Defensive boilerplate:** Do not ask for checks on inputs no caller passes, or
  `getattr` defaults on fields the type already guarantees.
