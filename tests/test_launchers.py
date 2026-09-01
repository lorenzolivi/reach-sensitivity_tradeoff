"""Fast launcher-contract tests that do not execute scientific workloads."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


class LauncherContractTests(unittest.TestCase):
    def test_exp1_without_optional_overrides_handles_empty_array(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            environment = {
                **os.environ,
                "FOREGROUND": "1",
                "PYTHON": "/bin/echo",
                "RESULTS_DIR": str(Path(temporary) / "results"),
            }
            completed = subprocess.run(
                ["bash", str(ROOT / "rst.sh"), "exp1", "smoke"],
                cwd=ROOT,
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--experiment exp1 --modality theory", completed.stdout)
        self.assertIn("--experiment exp1 --modality rnn", completed.stdout)

    def test_special_modes_are_mutually_exclusive(self) -> None:
        completed = subprocess.run(
            ["bash", str(ROOT / "rst.sh"), "exp1", "full"],
            cwd=ROOT,
            env={
                **os.environ,
                "X_CALIBRATION_ONLY": "1",
                "X_POWER_PILOT": "1",
            },
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("mutually exclusive", completed.stderr)

    def test_power_pilot_requires_full_exp1_profile(self) -> None:
        completed = subprocess.run(
            ["bash", str(ROOT / "rst.sh"), "exp1", "smoke"],
            cwd=ROOT,
            env={**os.environ, "X_POWER_PILOT": "1"},
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("requires the full profile", completed.stderr)

    def test_power_pilot_plotting_uses_separate_run_role(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            completed = subprocess.run(
                ["bash", str(ROOT / "plot_all.sh"), "exp1", "full"],
                cwd=ROOT,
                env={
                    **os.environ,
                    "X_POWER_PILOT": "1",
                    "PYTHON": "/bin/echo",
                    "RESULTS_DIR": str(Path(temporary) / "results"),
                },
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.count("--run-role power_pilot"), 2)

    def test_dispatcher_rejects_confirmatory_smoke_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_root = Path(temporary) / "results"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run.py"),
                    "--experiment", "exp1",
                    "--modality", "theory",
                    "--profile", "smoke",
                    "--output-root", str(output_root),
                    "--set", "exp1.confirmatory=true",
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertFalse((output_root / "exp1_smoke").exists())
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("full profile", completed.stderr)

    def test_exp1_freeze_does_not_block_analytic_companion(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_root = Path(temporary) / "results"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run.py"),
                    "--experiment", "exp3",
                    "--modality", "theory",
                    "--profile", "full",
                    "--output-root", str(output_root),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            summary = output_root / "exp3_full" / "theory" / "summary.json"
            self.assertTrue(summary.is_file())
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_retired_exp3_rnn_slot_is_rejected_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_root = Path(temporary) / "results"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run.py"),
                    "--experiment", "exp3",
                    "--modality", "rnn",
                    "--profile", "smoke",
                    "--output-root", str(output_root),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertFalse((output_root / "exp3_smoke").exists())
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Unsupported exp3/rnn", completed.stderr)


if __name__ == "__main__":
    unittest.main()
