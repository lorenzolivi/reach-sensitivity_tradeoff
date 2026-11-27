"""Fixed follow-up campaigns route separately from light saved-data analysis."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from rstlib.core.io_utils import experiment_run_name

ROOT = Path(__file__).resolve().parents[1]


class FollowupLauncherTests(unittest.TestCase):
    def launch(self, directory, stage, launcher="rst.sh", **overrides):
        fake = directory / "fake-python"
        fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$FAKE_ARGUMENTS"\necho "follow-up output"\nexit "${FAKE_EXIT:-0}"\n')
        fake.chmod(0o755)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("X_", "R_", "RST_"))
               and k not in ("FOREGROUND", "DEVICE")}
        env.update(PYTHON=str(fake), RESULTS_DIR=str(directory),
                   FAKE_ARGUMENTS=str(directory / "args.txt"),
                   X_NAV_STAGE=stage, DEVICE="cpu", FOREGROUND="1")
        env.update(overrides)
        return subprocess.run(["bash", str(ROOT / launcher), "exp2", "smoke"],
                              cwd=directory, env=env, capture_output=True,
                              text=True, timeout=10)

    def test_default_parents_output_and_plain_root_logs(self):
        for stage in ("fiber", "precision"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                result = self.launch(folder, stage)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                args = (folder / "args.txt").read_text().splitlines()
                self.assertEqual(args[:2], ["-m", f"rstlib.experiments.rnn_navigation_{stage}"])
                self.assertEqual(args[args.index("--source") + 1], str(folder / "exp3_navigation_development_smoke/rnn"))
                self.assertEqual(args[args.index("--reach-source") + 1], str(folder / "exp3_navigation_reach_smoke/rnn"))
                self.assertEqual(args[args.index("--output") + 1], str(folder / f"exp3_navigation_{stage}_smoke/rnn"))
                self.assertNotIn("--resume", args)
                log = folder / f"rst_exp3_navigation_{stage}_smoke.log"
                self.assertIn("[exit] status=0", log.read_text())
                self.assertFalse(Path(str(log) + ".gz").exists())

    def test_explicit_parent_paths_resume_and_failure_exit(self):
        for stage in ("fiber", "precision"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                result = self.launch(folder, stage, X_NAV_RESUME="1",
                    X_NAV_SOURCE="development bank/rnn", X_NAV_REACH_SOURCE="reach bank/rnn",
                    DEVICE="cuda", FAKE_EXIT="7")
                self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
                args = (folder / "args.txt").read_text().splitlines()
                self.assertEqual(args[args.index("--source") + 1], "development bank/rnn")
                self.assertEqual(args[args.index("--reach-source") + 1], "reach bank/rnn")
                self.assertEqual(args[args.index("--device") + 1], "cuda")
                self.assertIn("--resume", args)
                self.assertIn("[exit] status=7", (folder / f"rst_exp3_navigation_{stage}_smoke.log").read_text())

    def test_legacy_parents_and_interrupted_output_keep_their_existing_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for stage in ("development", "reach", "fiber"):
                archive = folder / f"exp2_{stage}_smoke/rnn"
                archive.mkdir(parents=True)
                (archive/"receipt").write_bytes(b"original archive")
            result = self.launch(folder, "fiber")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((folder/"args.txt").exists())
            result = self.launch(folder, "fiber", X_NAV_RESUME="1")
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            args = (folder/"args.txt").read_text().splitlines()
            for option, stage in (("--source", "development"), ("--reach-source", "reach"),
                                  ("--output", "fiber")):
                self.assertEqual(args[args.index(option)+1], str(folder/f"exp2_{stage}_smoke/rnn"))
                self.assertEqual((folder/f"exp2_{stage}_smoke/rnn/receipt").read_bytes(), b"original archive")

    def test_two_distinct_parent_archives_fail_before_a_workload(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("exp3_navigation_development_smoke", "exp2_development_smoke"):
                (folder/name/"rnn").mkdir(parents=True)
            result = self.launch(folder, "fiber")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((folder/"args.txt").exists())
            self.assertIn("ambiguous", result.stdout+result.stderr)

    def test_recipes_and_wrong_parent_option_are_rejected_before_execution(self):
        changes = [{"X_NAV_SET": "navigation.seed=1"},
                   {"X_NAV_CHECK_SET": "readout.test_samples=256"},
                   {"X_NAV_AUDIT_SET": "lyapunov_all=true"},
                   {"X_NAV_SCALING_SET": "test_samples=256"},
                   {"X_DATASET": "electricity"}, {"DEVICE": "mps"}]
        for stage in ("fiber", "precision"):
            for override in changes:
                with self.subTest(stage=stage, override=override), tempfile.TemporaryDirectory() as tmp:
                    folder = Path(tmp)
                    result = self.launch(folder, stage, **override)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse((folder / "args.txt").exists())
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = self.launch(folder, "reach", X_NAV_REACH_SOURCE="unrelated")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((folder / "args.txt").exists())

    def test_existing_followup_requires_explicit_resume(self):
        for stage in ("fiber", "precision"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                target = folder / f"exp3_navigation_{stage}_smoke/rnn"
                target.mkdir(parents=True)
                (target / "receipt").write_text("existing")
                result = self.launch(folder, stage)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((folder / "args.txt").exists())
                self.assertEqual((target / "receipt").read_text(), "existing")

    def test_plot_launcher_uses_saved_data_dispatch_and_root_logs(self):
        for stage in ("fiber", "precision"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                result = self.launch(folder, stage, "plot_all.sh")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                args = (folder / "args.txt").read_text().splitlines()
                self.assertTrue(args[0].endswith("plot.py"))
                self.assertEqual(args[args.index("--navigation-stage") + 1], stage)
                self.assertNotIn("-m", args)
                self.assertNotIn("--device", args)
                self.assertIn("[exit] status=0", (folder / f"plot_exp3_navigation_{stage}_smoke.log").read_text())
                self.assertEqual(experiment_run_name("exp2", "smoke", navigation_stage=stage),
                                 f"exp3_navigation_{stage}_smoke")

    def test_identity_routes_to_followup_analysis_without_loading_training_bank(self):
        from rstlib.analysis import plot_rnn_navigation
        for stage in ("fiber", "precision"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder / f"{stage}_identity.json.gz").write_bytes(b"routing marker")
                module = types.ModuleType("rstlib.analysis.navigation_followup")
                fn = Mock(return_value=[folder / "figure.png"])
                setattr(module, f"analyze_{stage}", fn)
                with patch.dict(sys.modules, {module.__name__: module}):
                    paths = plot_rnn_navigation.plot(folder, dpi=600)
                self.assertEqual(paths, [folder / "figure.png"])
                fn.assert_called_once_with(folder, folder, dpi=600)


if __name__ == "__main__":
    unittest.main()
