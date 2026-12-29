# Review guide: google-pytorch/torchtitan

This repository is Google's distribution of `pytorch/torchtitan`, adding Cloud TPU
training support via `torch_tpu`. It tracks upstream closely (`CONTRIBUTING.md`).

## 1. How to review

Start with a **design pass** before checking line-level details: does the change
fit upstream `pytorch/torchtitan` conventions, reuse existing helpers/registries,
and avoid unnecessary complexity or local forks?

Then read the PR description, the diff, and each changed file in `./pr` with its
callers. Check every repo-wide rule below and any area rule matching a changed
path.

**Rebase / upstream-sync PRs** (PRs merging or rebasing commits from upstream
`pytorch/torchtitan`): Ignore pre-existing issues in unmodified upstream code.
Review *only* merge-conflict resolutions, fork-specific edits to shared files
(including follow-up `[rebase]` fix-up commits), TPU integration glue
(`torchtitan/experiments/tpu/`, `.ci/`, `.github/`), and upstream changes that
break TPU code.

**Re-reviews:** Focus on changes pushed since the last review
(`.review/since-last.diff`). Do not repeat issues the author has already
addressed or explained as intentional/upstream-identical unless the new changes
introduce a fresh problem.

Anchor each finding on a line the PR adds or changes. For a missed sibling file
or missing test/evidence, anchor on the changed line that causes or needs it. Put
title/description issues in the summary.

Order findings blocking first, then should-fix, most severe first within each.
Drop anything covered by section 5 before posting.

## 2. How to comment

- **Keep every comment short, plain, and scannable (2–4 sentences max).** Use
  this structure:
  1. **What's wrong** — one plain-language sentence stating the concrete problem.
  2. **Why it matters** — concrete impact (crash, wrong output, upstream merge
     conflict, etc.).
  3. **Suggested fix** — brief concrete change or cleaner pattern, if
     non-obvious.
- **High-signal only; minimize nits.** Put the severity in the label field
  (`blocking` or `should-fix`), not in the comment text. Put minor polish under
  `nits` (at most **2–3** genuinely helpful items, or omit if none) and
  unconfirmed items under `questions` in the summary.
- **One thread per root cause.** Post one inline comment per distinct issue,
  anchored at the primary site. If the same root cause appears at other lines or
  files, list those locations inside that comment instead of opening duplicate
  threads.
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

### Design and upstream compatibility
- [B] **Keep TPU code in `torchtitan/experiments/tpu/`.** Flag TPU-specific logic,
  imports (`torch_tpu`, `jax`, `tokamax`, `pallas`), or flags added to shared
  `torchtitan/` code outside `torchtitan/experiments/tpu/` unless behind a
  device-neutral extension point. Prefer converters, overrides, or subclasses
  over editing shared upstream files directly.
- [S] **Knobs controlling training behavior belong in typed configs, not env vars.**
  New knobs that control training behavior must be typed config fields (e.g.
  `config_registry.py`, `tpu_job_config.py`, `graph_trainer/config.py`) rather
  than environment variables (`os.environ` / `os.getenv`) or ad-hoc global state.
- [S] **Design, simplicity, and repo patterns.** Flag over-engineering,
  duplicated logic, or ad-hoc workarounds when a simpler approach, existing
  helper/registry, or upstream-aligned pattern clearly fits better. Name the
  specific alternative.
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
- [S] **Do not couple to private upstream internals or tensor layouts.** Flag
  code that duplicates private hooks, hardcodes internal parameter names/shapes,
  or reaches into internal modules across package boundaries; prefer centralized
  adapters behind public interfaces.

### Correctness and tests
- [B] **Crashes, wrong output, and silent regressions.** Flag bugs that cause
  crashes, import/NameErrors, numerical/gradient mismatches, shape/sharding
  mismatches, missing collectives, or silent fallbacks/regressions. Give the
  concrete inputs/config that trigger the bug.
- [S] **Tests for new behavior and bug fixes.** Flag completely untested new
  behavior or bug fixes missing a regression test that fails without the fix
  (CPU tests in `tests/unit_tests/` for shared code; unit/distributed tests or
  training verification in the PR description for `torchtitan/experiments/tpu/`).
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
- [S] **PR description.** The description should explain what changed, why, and
  how it was tested.

## 4. Area rules

- `torchtitan/experiments/tpu/**`:
  - [B] **Graph/compile safety.** Flag patterns that cause graph breaks,
    recompilations per step, or unguarded `os.environ` mutations inside
    model/config constructors.
- `.github/workflows/**`, `.ci/**`:
  - [B] **Workflow security.** Flag `pull_request_target` or comment-triggered
    workflows that check out or execute untrusted PR code with repo secrets.

## 5. Do not flag

- **Pre-existing and upstream issues:** Do not flag bugs or style issues in
  untouched code, merely moved code, or unmodified upstream commits brought in
  by a rebase/sync PR unless the PR's TPU integration relies on or breaks
  because of them.
- **Minor test-assertion nits:** Do not demand extra assertions on code already
  exercised by a test unless a real bug or untested failure path is exposed.
- **Unmotivated alternatives:** Do not suggest an alternative design solely
  because another approach exists; only offer one when it clearly simplifies the
  code, makes upstreaming easier, or integrates better with existing patterns.
- **Unsubstantiated perf claims:** Do not claim a change is faster or slower;
  ask for a benchmark, step time, or XProf trace only if performance is the PR's
  stated goal.
- **Defensive boilerplate:** Do not ask for checks on inputs no caller passes, or
  `getattr` defaults on fields the type already guarantees.
- **Style and fixtures:** Do not comment on `tests/assets/**` golden files
  unless malformed, and do not nitpick formatting, import ordering, or docstring
  style unless it violates an explicit repo convention or hurts readability.
