# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Optional pytest/unittest wrapper for TorchTitan Lean 4 equivalence proofs.

Behavior is controlled by ``TORCHTITAN_LEAN_MODE``:
  - ``off`` (default): the Lean build test skips immediately so standard CPU/TPU
    CI never requires Lean to be installed. The pure-Python runner unit tests
    still execute (<50 ms) to guard the audit logic itself.
  - ``advisory``: runs ``lean_proofs/verify.py`` and prints the full summary
    while returning exit code 0 (report-only, non-blocking).
  - ``gate``: runs ``lean_proofs/verify.py`` and fails the test on any build,
    ``sorry``/``admit``/custom-axiom, or ``#print axioms`` violation.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
PROOF_DIR = REPO_ROOT / "lean_proofs"
VERIFY_SCRIPT = PROOF_DIR / "verify.py"


def _load_verify_module():
    spec = importlib.util.spec_from_file_location("lean_proofs_verify", VERIFY_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


lean_verify = _load_verify_module()


class TestLeanVerifyRunner(unittest.TestCase):
    """Fast pure-Python tests for the 3-mode Lean verification runner."""

    def test_off_mode_skips_immediately(self):
        result = lean_verify.run_verification(PROOF_DIR, "off")
        self.assertTrue(result.passed)
        self.assertTrue(result.skipped)
        self.assertEqual(lean_verify.exit_code_for_result(result), 0)

    def test_comment_stripping_ignores_docstrings_and_catches_code_sorry(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lean_file = tmp_path / "Sample.lean"
            lean_file.write_text(
                "/-! Zero `sorry` and no custom `axiom` in docs. -/\n"
                "-- another sorry comment\n"
                "theorem ok : True := trivial\n",
                encoding="utf-8",
            )
            self.assertEqual(lean_verify.scan_forbidden_tokens(tmp_path), [])

            lean_file.write_text(
                "/-! Nested /- comment sorry -/ still comment -/\n"
                "theorem bad : True := by sorry\n",
                encoding="utf-8",
            )
            hits = lean_verify.scan_forbidden_tokens(tmp_path)
            self.assertEqual(len(hits), 1)
            self.assertIn("Sample.lean:2", hits[0])
            self.assertIn("sorry", hits[0])

    def test_axiom_validation_rejects_sorry_ax_and_custom_axioms(self):
        output = (
            "info: 'M.good' depends on axioms: [propext, Quot.sound]\n"
            "info: 'M.bad' depends on axioms: [propext, sorryAx]\n"
        )
        axiom_map = lean_verify.parse_axiom_report(output)
        bad, missing = lean_verify.validate_axioms(axiom_map, ["M.good", "M.bad", "M.missing"])
        self.assertEqual(len(bad), 1)
        self.assertIn("sorryAx", bad[0])
        self.assertEqual(missing, ["M.missing"])

    def test_advisory_exits_zero_while_gate_exits_nonzero_on_failure(self):
        advisory_fail = lean_verify.AuditResult(
            mode="advisory", passed=False, errors=["synthetic failure"]
        )
        gate_fail = lean_verify.AuditResult(
            mode="gate", passed=False, errors=["synthetic failure"]
        )
        gate_pass = lean_verify.AuditResult(mode="gate", passed=True)
        self.assertEqual(lean_verify.exit_code_for_result(advisory_fail), 0)
        self.assertEqual(lean_verify.exit_code_for_result(gate_fail), 1)
        self.assertEqual(lean_verify.exit_code_for_result(gate_pass), 0)

    def test_proof_package_has_expected_theorems_and_no_forbidden_tokens(self):
        self.assertEqual(lean_verify.scan_forbidden_tokens(PROOF_DIR), [])
        targets = lean_verify.discover_print_axiom_targets(PROOF_DIR)
        self.assertGreaterEqual(len(targets), 25)


class TestLeanProofSuite(unittest.TestCase):
    """End-to-end Lean 4 proof check gated by ``TORCHTITAN_LEAN_MODE``."""

    def test_lean_proofs_suite(self):
        mode = lean_verify.resolve_mode()
        if mode == "off":
            self.skipTest(
                f"{lean_verify.ENV_MODE_VAR}=off "
                "(set advisory or gate to run Lean 4 proof verification)"
            )

        result = lean_verify.run_verification(PROOF_DIR, mode)
        summary = lean_verify.format_summary(result)
        print("\n" + summary)
        rc = lean_verify.exit_code_for_result(result)
        self.assertEqual(rc, 0, msg=summary)


if __name__ == "__main__":
    unittest.main()
