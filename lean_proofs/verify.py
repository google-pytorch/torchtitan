#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Three-mode runner for TorchTitan <-> HuggingFace Lean 4 equivalence proofs.

Modes (controlled via ``TORCHTITAN_LEAN_MODE`` or ``--mode``):
  - ``off`` (default): skip immediately and exit 0.
  - ``advisory``: run ``lake build``, source-level ``sorry``/``admit``/``axiom``
    audit, and kernel ``#print axioms`` verification; print a clear summary and
    always exit 0 (report-only, never blocks CI).
  - ``gate``: run the exact same verification suite and exit non-zero on any
    failure.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ENV_MODE_VAR = "TORCHTITAN_LEAN_MODE"
VALID_MODES = ("off", "advisory", "gate")
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

# Matches bare Lean tokens indicating incomplete proofs or custom axioms once
# comments and string literals have been stripped.
FORBIDDEN_TOKEN_RE = re.compile(r"\b(sorry|admit|axiom)\b")
NAMESPACE_RE = re.compile(r"^\s*namespace\s+([A-Za-z0-9_.']+)\s*$")
END_NAMESPACE_RE = re.compile(r"^\s*end\s+([A-Za-z0-9_.']+)\s*$")
PRINT_AXIOMS_DECL_RE = re.compile(r"^\s*#print\s+axioms\s+([A-Za-z0-9_.']+)\s*$")
AXIOMS_OUTPUT_RE = re.compile(
    r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]"
)
NO_AXIOMS_OUTPUT_RE = re.compile(
    r"'([^']+)'\s+does not depend on any axioms"
)


@dataclass
class AuditResult:
    """Structured result of a single Lean verification run."""

    mode: str
    passed: bool
    skipped: bool = False
    duration_sec: float = 0.0
    lean_version: str = ""
    theorems_checked: int = 0
    expected_theorems: int = 0
    forbidden_hits: list[str] = field(default_factory=list)
    bad_axioms: list[str] = field(default_factory=list)
    missing_theorems: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    build_output: str = ""


def resolve_mode(cli_mode: str | None = None) -> str:
    """Resolve verification mode from CLI flag or ``TORCHTITAN_LEAN_MODE``."""
    raw = cli_mode if cli_mode is not None else os.environ.get(ENV_MODE_VAR, "off")
    mode = raw.strip().lower() or "off"
    if mode not in VALID_MODES:
        raise ValueError(
            f"Invalid {ENV_MODE_VAR}='{raw}'. Expected one of: {', '.join(VALID_MODES)}."
        )
    return mode


def strip_lean_comments_and_strings(source: str) -> str:
    """Strip Lean 4 ``--`` line comments, nested ``/- ... -/`` blocks, and strings.

    Preserves newlines so line numbers remain accurate for diagnostics.
    """
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_line_comment = False
    in_string = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                if nxt == "\n":
                    out.append("\n")
                i += 2
            elif ch == '"':
                in_string = False
                out.append(" ")
                i += 1
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
        elif ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
        elif ch == '"':
            in_string = True
            out.append(" ")
            i += 1
        else:
            out.append(ch)
            i += 1

    return "".join(out)


def scan_forbidden_tokens(proof_dir: Path) -> list[str]:
    """Return ``relpath:line: token`` hits for ``sorry``/``admit``/``axiom`` in code."""
    hits: list[str] = []
    lean_files = sorted(
        p for p in proof_dir.rglob("*.lean") if ".lake" not in p.parts
    )
    for lean_file in lean_files:
        cleaned = strip_lean_comments_and_strings(lean_file.read_text(encoding="utf-8"))
        rel = lean_file.relative_to(proof_dir)
        for lineno, line in enumerate(cleaned.splitlines(), start=1):
            for match in FORBIDDEN_TOKEN_RE.finditer(line):
                hits.append(f"{rel}:{lineno}: forbidden `{match.group(1)}`")
    return hits


def discover_print_axiom_targets(proof_dir: Path) -> list[str]:
    """Collect fully-qualified theorem names from ``#print axioms`` lines."""
    targets: list[str] = []
    lean_files = sorted(
        p for p in proof_dir.rglob("*.lean") if ".lake" not in p.parts
    )
    for lean_file in lean_files:
        cleaned = strip_lean_comments_and_strings(lean_file.read_text(encoding="utf-8"))
        ns_stack: list[str] = []
        for line in cleaned.splitlines():
            m_ns = NAMESPACE_RE.match(line)
            if m_ns:
                ns_stack.append(m_ns.group(1))
                continue
            m_end = END_NAMESPACE_RE.match(line)
            if m_end and ns_stack and ns_stack[-1] == m_end.group(1):
                ns_stack.pop()
                continue
            m_ax = PRINT_AXIOMS_DECL_RE.match(line)
            if m_ax:
                name = m_ax.group(1)
                prefix = ".".join(ns_stack)
                full_name = f"{prefix}.{name}" if prefix and not name.startswith(prefix + ".") else name
                if full_name not in targets:
                    targets.append(full_name)
    return targets


def parse_axiom_report(output: str) -> dict[str, list[str]]:
    """Parse Lean ``#print axioms`` output into ``{theorem_name: [axioms]}``."""
    parsed: dict[str, list[str]] = {}
    for match in AXIOMS_OUTPUT_RE.finditer(output):
        thm = match.group(1).strip()
        raw_axioms = [a.strip() for a in match.group(2).split(",") if a.strip()]
        parsed[thm] = raw_axioms
    for match in NO_AXIOMS_OUTPUT_RE.finditer(output):
        thm = match.group(1).strip()
        parsed[thm] = []
    return parsed


def validate_axioms(
    axiom_map: dict[str, list[str]],
    expected_theorems: list[str],
) -> tuple[list[str], list[str]]:
    """Validate that all expected theorems only depend on standard Lean axioms."""
    bad_axioms: list[str] = []
    for thm, axioms in sorted(axiom_map.items()):
        disallowed = [ax for ax in axioms if ax not in ALLOWED_AXIOMS]
        if disallowed:
            bad_axioms.append(
                f"{thm}: disallowed axiom(s) [{', '.join(disallowed)}]"
            )
    missing = [thm for thm in expected_theorems if thm not in axiom_map]
    return bad_axioms, missing


def run_verification(
    proof_dir: Path,
    mode: str,
    *,
    clean: bool = False,
    lake_bin: str | None = None,
) -> AuditResult:
    """Execute Lean proof verification under the requested rollout mode."""
    t0 = time.monotonic()
    if mode == "off":
        return AuditResult(
            mode=mode,
            passed=True,
            skipped=True,
            duration_sec=time.monotonic() - t0,
        )

    errors: list[str] = []
    forbidden_hits = scan_forbidden_tokens(proof_dir)
    if forbidden_hits:
        errors.append(
            f"Found {len(forbidden_hits)} forbidden source token(s) (sorry/admit/axiom)."
        )

    expected_theorems = discover_print_axiom_targets(proof_dir)
    if not expected_theorems:
        errors.append("No `#print axioms` targets found in proof directory.")

    lake = lake_bin or shutil.which("lake")
    if not lake:
        errors.append(
            "`lake` executable not found on PATH. Install Lean 4 matching "
            f"`{(proof_dir / 'lean-toolchain').read_text(encoding='utf-8').strip()}`."
        )
        return AuditResult(
            mode=mode,
            passed=False,
            duration_sec=time.monotonic() - t0,
            expected_theorems=len(expected_theorems),
            forbidden_hits=forbidden_hits,
            errors=errors,
        )

    # Record Lean version for clear CI diagnostics.
    ver_proc = subprocess.run(
        [lake, "env", "lean", "--version"],
        cwd=proof_dir,
        text=True,
        capture_output=True,
        check=False,
    )
    lean_version = (ver_proc.stdout or ver_proc.stderr).strip().splitlines()[0] if (ver_proc.stdout or ver_proc.stderr).strip() else "unknown"

    if clean:
        clean_proc = subprocess.run(
            [lake, "clean"],
            cwd=proof_dir,
            text=True,
            capture_output=True,
            check=False,
        )
        if clean_proc.returncode != 0:
            errors.append(
                f"`lake clean` failed (rc={clean_proc.returncode}): "
                f"{(clean_proc.stderr or clean_proc.stdout).strip()}"
            )

    build_proc = subprocess.run(
        [lake, "build"],
        cwd=proof_dir,
        text=True,
        capture_output=True,
        check=False,
    )
    build_output = "\n".join(
        s for s in (build_proc.stdout.strip(), build_proc.stderr.strip()) if s
    )
    if build_proc.returncode != 0:
        errors.append(f"`lake build` failed with exit code {build_proc.returncode}.")
        return AuditResult(
            mode=mode,
            passed=False,
            duration_sec=time.monotonic() - t0,
            lean_version=lean_version,
            expected_theorems=len(expected_theorems),
            forbidden_hits=forbidden_hits,
            errors=errors,
            build_output=build_output,
        )

    # Always run an explicit kernel `#print axioms` query via `lake env lean --stdin`
    # so warm cached builds still audit every theorem's axioms against compiled .oleans.
    axiom_map = parse_axiom_report(build_output)
    if expected_theorems and any(t not in axiom_map for t in expected_theorems):
        query_lines = ["import TorchTitanProofs"] + [
            f"#print axioms {thm}" for thm in expected_theorems
        ]
        ax_proc = subprocess.run(
            [lake, "env", "lean", "--stdin"],
            cwd=proof_dir,
            input="\n".join(query_lines) + "\n",
            text=True,
            capture_output=True,
            check=False,
        )
        ax_out = "\n".join(
            s for s in (ax_proc.stdout.strip(), ax_proc.stderr.strip()) if s
        )
        if ax_proc.returncode != 0:
            errors.append(
                f"Kernel axiom audit (`lake env lean --stdin`) failed (rc={ax_proc.returncode}): {ax_out}"
            )
        else:
            axiom_map.update(parse_axiom_report(ax_out))

    bad_axioms, missing_theorems = validate_axioms(axiom_map, expected_theorems)
    if bad_axioms:
        errors.append(f"Found {len(bad_axioms)} theorem(s) with disallowed axioms.")
    if missing_theorems:
        errors.append(
            f"{len(missing_theorems)} expected theorem(s) missing from `#print axioms` audit."
        )

    passed = not errors
    return AuditResult(
        mode=mode,
        passed=passed,
        duration_sec=time.monotonic() - t0,
        lean_version=lean_version,
        theorems_checked=len(axiom_map),
        expected_theorems=len(expected_theorems),
        forbidden_hits=forbidden_hits,
        bad_axioms=bad_axioms,
        missing_theorems=missing_theorems,
        errors=errors,
        build_output=build_output,
    )


def format_summary(result: AuditResult) -> str:
    """Format a human- and GitHub-Actions-friendly markdown/text summary."""
    if result.skipped:
        return (
            f"[lean-verify] mode=off -> skipped in {result.duration_sec:.2f}s "
            f"(set {ENV_MODE_VAR}=advisory or gate to enable)."
        )

    status = "PASS" if result.passed else ("ADVISORY-FAIL (non-blocking)" if result.mode == "advisory" else "FAIL (blocking)")
    lines = [
        f"### TorchTitan Lean 4 Verification: {status}",
        f"- **Mode:** `{result.mode}`",
        f"- **Duration:** `{result.duration_sec:.2f}s`",
        f"- **Toolchain:** `{result.lean_version or 'unavailable'}`",
        f"- **Theorems verified:** `{result.theorems_checked}/{result.expected_theorems}` (standard axioms only: `{', '.join(sorted(ALLOWED_AXIOMS))}`)",
        f"- **Forbidden source tokens (`sorry`/`admit`/`axiom`):** `{len(result.forbidden_hits)}`",
    ]
    if result.forbidden_hits:
        lines.append("\n**Forbidden tokens detected:**")
        for hit in result.forbidden_hits[:20]:
            lines.append(f"- `{hit}`")
    if result.bad_axioms:
        lines.append("\n**Disallowed axioms detected:**")
        for item in result.bad_axioms[:20]:
            lines.append(f"- `{item}`")
    if result.missing_theorems:
        lines.append("\n**Missing theorems from axiom audit:**")
        for item in result.missing_theorems[:20]:
            lines.append(f"- `{item}`")
    if result.errors:
        lines.append("\n**Errors:**")
        for err in result.errors:
            lines.append(f"- {err}")
    if not result.passed and result.build_output:
        tail = "\n".join(result.build_output.splitlines()[-40:])
        lines.append("\n<details><summary>Lean build output (last 40 lines)</summary>\n\n```text")
        lines.append(tail)
        lines.append("```\n</details>")
    return "\n".join(lines)


def exit_code_for_result(result: AuditResult) -> int:
    """Return process exit code according to 3-mode rollout semantics."""
    if result.mode in ("off", "advisory"):
        return 0
    return 0 if result.passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify TorchTitan <-> HuggingFace Lean 4 equivalence proofs."
    )
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default=None,
        help=f"Rollout mode (overrides {ENV_MODE_VAR}; default: off).",
    )
    parser.add_argument(
        "--proof-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to the Lean 4 proof package directory (default: lean_proofs/).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Run `lake clean` before `lake build` for a full clean build.",
    )
    parser.add_argument(
        "--summary-file",
        type=Path,
        default=None,
        help="Optional path to append the markdown summary (e.g. $GITHUB_STEP_SUMMARY).",
    )
    args = parser.parse_args(argv)

    try:
        mode = resolve_mode(args.mode)
    except ValueError as exc:
        print(f"[lean-verify] ERROR: {exc}", file=sys.stderr)
        return 2

    result = run_verification(args.proof_dir, mode, clean=args.clean)
    summary = format_summary(result)
    print(summary)

    if args.summary_file is not None:
        existing = (
            args.summary_file.read_text(encoding="utf-8")
            if args.summary_file.exists()
            else ""
        )
        args.summary_file.write_text(existing + summary + "\n", encoding="utf-8")

    return exit_code_for_result(result)


if __name__ == "__main__":
    sys.exit(main())
