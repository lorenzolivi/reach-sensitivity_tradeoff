"""Fast launcher-contract tests that do not execute scientific workloads."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


class LauncherContractTests(unittest.TestCase):
    def logging_environment(self, root: Path, **overrides) -> dict:
        fake = root / "fake-python"
        fake.write_text(
            '#!/usr/bin/env bash\n'
            'printf "workload stdout: %s\\n" "$*"\n'
            'printf "workload stderr\\n" >&2\n'
            'printf "unbuffered=%s\\n" "${PYTHONUNBUFFERED:-unset}"\n'
            'case "$1" in */plot.py) exit "${FAKE_PLOT_EXIT:-${FAKE_EXIT:-0}}";; esac\n'
            'exit "${FAKE_EXIT:-0}"\n'
        )
        fake.chmod(0o755)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("X_", "RST_")) and k != "FOREGROUND"}
        env.update(PYTHON=str(fake), RESULTS_DIR=str(root / "results"),
                   MPLCONFIGDIR=str(root / "mpl"), **overrides)
        return env

    def test_foreground_logs_both_streams_and_appends_each_attempt(self) -> None:
        for script, prefix in (("rst.sh", "rst"), ("plot_all.sh", "plot")):
            with self.subTest(script=script), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                env = self.logging_environment(root, X_RNN_ARM="1")
                log = root / "results" / f"{prefix}_exp2_acquisition_maintenance_smoke.log"
                for attempt in range(2):
                    completed = subprocess.run(["bash", str(ROOT / script), "exp1", "smoke"],
                                               cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
                    self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                    self.assertIn(str(log), completed.stdout)
                    self.assertIn("workload stderr", completed.stdout)
                    self.assertIn("workload stdout:", completed.stdout)
                    self.assertIn("unbuffered=1", completed.stdout)
                    text = log.read_text()
                    self.assertEqual(text.count("[start] time="), attempt + 1)
                    self.assertEqual(text.count("[exit] status=0 time="), attempt + 1)
                    self.assertIn("workload stderr", text)
                    self.assertIn("workload stdout:", text)

    def test_logging_preserves_workload_failure(self) -> None:
        for script, prefix in (("rst.sh", "rst"), ("plot_all.sh", "plot")):
            with self.subTest(script=script), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                env = self.logging_environment(root, X_RNN_ARM="1", FAKE_EXIT="7")
                completed = subprocess.run(["bash", str(ROOT / script), "exp1", "smoke"],
                                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(completed.returncode, 7, completed.stdout + completed.stderr)
                text = (root / "results" / f"{prefix}_exp2_acquisition_maintenance_smoke.log").read_text()
                self.assertIn("workload stderr", text)
                self.assertIn("[exit] status=7", text)
                self.assertNotIn("[done]", text)
                self.assertEqual(text.count("workload stdout:"), 1)

    def test_foreground_full_logs_follow_dataset_and_role(self) -> None:
        for script, prefix, dataset in (("rst.sh", "rst", "synthetic"),
                                       ("rst.sh", "rst", "electricity"),
                                       ("plot_all.sh", "plot", "synthetic"),
                                       ("plot_all.sh", "plot", "electricity")):
            with self.subTest(script=script, dataset=dataset), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                env = self.logging_environment(root, FOREGROUND="1", X_RNN_ARM="1", X_DATASET=dataset)
                completed = subprocess.run(["bash", str(ROOT / script), "exp1", "full"],
                                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                suffix = "_electricity" if dataset == "electricity" else ""
                log = root / "results" / f"{prefix}_exp2_acquisition_maintenance{suffix}_full.log"
                self.assertIn("[done]", log.read_text())
                self.assertFalse(list((root / "results").glob("*.pid")))

    def test_electricity_full_override_or_conflicting_dataset_fails_before_outputs(self) -> None:
        for profile, overrides in (("full", {"X_DATASET": "electricity", "X_RNN_SET": "rnn_arm.hidden_size=2048"}), ("smoke", {"X_RNN_SET": "rnn_arm.dataset=electricity"})):
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                env = self.logging_environment(root, **overrides)
                completed = subprocess.run(["bash", str(ROOT / "rst.sh"), "exp1", profile],
                                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(completed.returncode, 2)
                self.assertRegex(completed.stderr, "declared protocol|conflicts")
                self.assertNotIn("workload stdout", completed.stdout)
                self.assertFalse((root / "results").exists())

    def test_background_logs_append_with_exit_status_and_pid_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            log = root / "results" / "rst_exp2_acquisition_maintenance_full.log"
            pidfile = root / "results" / "rst_exp2_acquisition_maintenance_full.pid"
            for attempt, code in enumerate((0, 7), 1):
                env = self.logging_environment(root, X_RNN_ARM="1", FAKE_EXIT=str(code))
                completed = subprocess.run(["bash", str(ROOT / "rst.sh"), "exp1", "full"],
                                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                match = re.search(r"Started PID (\d+)\.", completed.stdout)
                self.assertIsNotNone(match)
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    text = log.read_text() if log.exists() else ""
                    if text.count("[exit]") == attempt and not pidfile.exists():
                        break
                    time.sleep(.02)
                else:
                    # This PID belongs to the fake workload launched by this test.
                    try:
                        os.kill(int(match.group(1)), 15)
                    except ProcessLookupError:
                        pass
                    self.fail("background launcher did not finish and clean its PID")
                self.assertIn(f"[exit] status={code}", text)
                self.assertEqual(text.count("[start] time="), attempt)
                self.assertEqual(text.count("workload stderr"), attempt)
                self.assertEqual(text.count("[done]"), 1)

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
        self.assertNotIn("--modality theory", completed.stdout)
        self.assertIn("--experiment exp1 --modality rnn", completed.stdout)
        self.assertIn("--rnn-arm", completed.stdout)
        self.assertIn("--run-role rnn_arm", completed.stdout)
        self.assertLess(completed.stdout.index("run.py"), completed.stdout.index("plot.py"))

    def test_plain_exp1_stops_on_simulation_or_analysis_failure(self) -> None:
        for simulation_code, plot_code in ((7, 0), (0, 9)):
            with self.subTest(simulation=simulation_code), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                env = self.logging_environment(root, FAKE_EXIT=str(simulation_code), FAKE_PLOT_EXIT=str(plot_code))
                completed = subprocess.run(["bash", str(ROOT/"rst.sh"), "exp1", "smoke"],
                                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(completed.returncode, simulation_code or plot_code)
                log = (root/"results"/"rst_exp2_acquisition_maintenance_smoke.log").read_text()
                self.assertNotIn("[done] exp1/smoke", log)
                self.assertEqual("plot.py" in log, not bool(simulation_code))

    def test_plain_full_background_runs_analysis_before_final_exit(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            env = self.logging_environment(root)
            completed = subprocess.run(["bash", str(ROOT/"rst.sh"), "exp1", "full"],
                                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(completed.returncode, 0, completed.stdout+completed.stderr)
            log = root/"results"/"rst_exp2_acquisition_maintenance_full.log"
            pidfile = root/"results"/"rst_exp2_acquisition_maintenance_full.pid"
            deadline = time.monotonic()+10
            while time.monotonic() < deadline:
                output = log.read_text() if log.exists() else ""
                if "plot.py" in output and "[done] exp1/full" in output and not pidfile.exists():
                    break
                time.sleep(.02)
            else:
                self.fail("plain full did not complete simulation and analysis")
            self.assertLess(output.index("run.py"), output.index("plot.py"))
            self.assertEqual(output.count("--rnn-arm"), 1)
            self.assertEqual(output.count("--run-role rnn_arm"), 1)
            self.assertTrue((root/"results"/"plot_exp2_acquisition_maintenance_full.log").exists())
            self.assertNotIn("--rnn-probe-qualify", output)
            self.assertNotIn("--rnn-bank-only", output)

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
        self.assertIn("invalid choice", completed.stderr)

    def test_retired_roles_fail_before_work(self) -> None:
        for script in ("rst.sh", "plot_all.sh"):
            for setting in ("X_CALIBRATION_ONLY", "X_POWER_PILOT", "X_RNN_BANK_ONLY"):
                with self.subTest(script=script, setting=setting), tempfile.TemporaryDirectory() as temp:
                    env = self.logging_environment(Path(temp), **{setting: "1"})
                    result = subprocess.run(["bash", str(ROOT/script), "exp1", "smoke"],
                                            cwd=ROOT, env=env, text=True, capture_output=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("retired workflow", result.stderr)
                    self.assertNotIn("workload stdout", result.stdout)

    def test_all_plotting_covers_the_three_paper_experiments(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root/"results"/"rnn_decoupling_smoke_fixture"
            archive.mkdir(parents=True)
            (archive/"windows.csv").write_text("control,seed\n")
            env = self.logging_environment(root)
            result = subprocess.run(["bash", str(ROOT/"plot_all.sh"), "all", "smoke"],
                                    cwd=ROOT, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("rstlib.analysis.plot_rnn_decoupling", result.stdout)
            self.assertIn("--experiment exp1 --modality rnn", result.stdout)
            self.assertIn("--experiment exp2 --modality rnn", result.stdout)
            self.assertNotIn("--modality theory", result.stdout)

    def test_decoupling_discovers_canonical_timestamped_and_legacy_archives(self) -> None:
        for name in ("exp1_decoupling_smoke", "exp1_decoupling_smoke_fixture",
                     "rnn_decoupling_smoke_fixture"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                archive = root / "results" / name
                archive.mkdir(parents=True)
                (archive / "windows.csv").write_text("fixture\n")
                result = subprocess.run(["bash", str(ROOT/"plot_all.sh"), "exp0", "smoke"],
                    env=self.logging_environment(root), cwd=ROOT, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                self.assertIn(str(archive), result.stdout)
                self.assertTrue((root/"results"/"plot_exp1_decoupling_smoke.log").exists())

    def test_decoupling_distinct_archives_require_explicit_source_but_symlinks_do_not(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            canonical = root / "results" / "exp1_decoupling_smoke"
            legacy = root / "results" / "rnn_decoupling_smoke_previous"
            for archive in (canonical, legacy):
                archive.mkdir(parents=True)
                (archive / "windows.csv").write_text("fixture\n")
            command = ["bash", str(ROOT/"plot_all.sh"), "exp0", "smoke"]
            env = self.logging_environment(root)
            result = subprocess.run(command, env=env, cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 2, result.stdout+result.stderr)
            self.assertIn("set X_DECOUPLING_SOURCE", result.stdout+result.stderr)
            self.assertNotIn("workload stdout", result.stdout)
            result = subprocess.run(command, env={**env,"X_DECOUPLING_SOURCE":str(canonical)},
                                    cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            (legacy/"windows.csv").unlink()
            legacy.rmdir()
            legacy.symlink_to(canonical.name, target_is_directory=True)
            result = subprocess.run(command, env=env, cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    def test_spectral_routes_use_paper_names_and_read_legacy_imports(self) -> None:
        for command, name, log_label in (
                ("exp0", "exp1_decoupling_smoke", "exp1_decoupling"),
                ("exp1", "exp2_acquisition_maintenance_smoke", "exp2_acquisition_maintenance"),
                ("exp1", "exp1_rnn_smoke", "exp2_acquisition_maintenance")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                archive = root / "results" / name
                if command == "exp1":
                    archive = archive / "rnn"
                archive.mkdir(parents=True)
                if command == "exp0":
                    (archive/"windows.csv").write_text("fixture\n")
                result = subprocess.run(["bash", str(ROOT/"plot_all.sh"), command, "smoke"],
                    env=self.logging_environment(root, X_SPECTRAL_REGIME="1"),
                    cwd=ROOT, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                self.assertIn(str(archive), result.stdout)
                self.assertTrue((root/"results"/f"plot_{log_label}_spectral_regime_smoke.log").exists())


if __name__ == "__main__":
    unittest.main()
