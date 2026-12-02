"""The main Pareto result is explicit saved-data analysis, with separate phases."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class NavigationFrontLauncherTests(unittest.TestCase):
    def launch(self, directory, *, command="exp2", profile="full", **overrides):
        fake = directory / "fake-python"
        fake.write_text(
            '#!/bin/bash\nprintf "CALL\\n" >> "$FAKE_ARGUMENTS"\n'
            'printf "%s\\n" "$@" >> "$FAKE_ARGUMENTS"\n'
            'printf "saved-data analysis output\\n"\nexit "${FAKE_EXIT:-0}"\n'
        )
        fake.chmod(0o755)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("X_", "RST_"))
               and k not in ("DPI", "OUTDIR", "RESULTS_DIR", "PROFILE")}
        env.update(PYTHON=str(fake), RESULTS_DIR=str(directory),
                   MPLCONFIGDIR=str(directory / "mplcache"),
                   FAKE_ARGUMENTS=str(directory / "args.txt"), X_NAV_STAGE="pareto")
        env.update(overrides)
        return subprocess.run(["bash", str(ROOT / "plot_all.sh"), command, profile],
                              cwd=directory, env=env, text=True,
                              capture_output=True, timeout=10)

    @staticmethod
    def calls(directory):
        return [part.strip().splitlines() for part in
                (directory / "args.txt").read_text().split("CALL\n") if part.strip()]

    def test_default_uses_analysis_module_and_phase_specific_plain_log(self):
        with tempfile.TemporaryDirectory(prefix="pareto path ") as tmp:
            root = Path(tmp)
            result = self.launch(root)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(self.calls(root), [[
                "-m", "rstlib.analysis.plot_navigation_front",
                "--profile", "full", "--results-root", str(root),
                "--phase", "development", "--dpi", "600",
            ]])
            log = root / "plot_exp3_pareto_front_development_full.log"
            self.assertIn("[exit] status=0", log.read_text())
            self.assertFalse(Path(str(log) + ".gz").exists())
            self.assertFalse((root / "exp3_navigation_pareto_full").exists())

    def test_registered_validation_bootstrap_is_explicit_and_failure_propagates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.launch(root, X_NAV_PARETO_PHASE="validation",
                                 X_NAV_REGISTERED_ONLY="1", X_NAV_PARETO_REPLICATES="3000",
                                 DPI="450", FAKE_EXIT="7")
            self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
            args = self.calls(root)[0]
            self.assertEqual(args[args.index("--phase") + 1], "validation")
            self.assertEqual(args[args.index("--replicates") + 1], "3000")
            self.assertEqual(args[args.index("--dpi") + 1], "450")
            self.assertNotIn("--export-manuscript", args)
            self.assertNotIn("--resume", args)
            self.assertNotIn("--device", args)
            self.assertIn("[exit] status=7",
                          (root / "plot_exp3_pareto_front_validation_full.log").read_text())
            self.assertFalse((root / "plot_exp3_pareto_front_development_full.log").exists())

    def test_full_validation_front_uses_only_the_uniform_instrument(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.launch(root, X_NAV_PARETO_PHASE="validation")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(self.calls(root), [["-m", "scripts.navigation_validation_workflow",
                "plot", "--results-root", str(root), "--dpi", "600"]])

    def test_full_uniform_export_uses_saved_publication_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.launch(root, X_NAV_PARETO_PHASE="validation", X_NAV_PARETO_EXPORT="1")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(self.calls(root), [["-m", "scripts.navigation_validation_workflow",
                "plot", "--export-manuscript", "--results-root", str(root), "--dpi", "600"]])

    def test_wrong_phase_export_or_stage_is_rejected_before_dispatch(self):
        cases = [
            dict(X_NAV_PARETO_PHASE="pilot"),
            dict(X_NAV_PARETO_PHASE="development", X_NAV_PARETO_EXPORT="1"),
            dict(X_NAV_PARETO_PHASE="validation", X_NAV_REGISTERED_ONLY="1", X_NAV_PARETO_EXPORT="1"),
            dict(X_NAV_PARETO_EXPORT="yes"),
            dict(profile="smoke", X_NAV_PARETO_EXPORT="1"),
            dict(X_NAV_PARETO_PHASE="validation", X_NAV_PARETO_REPLICATES="1000"),
            dict(X_NAV_STAGE="validation", X_NAV_PARETO_PHASE="validation"),
            dict(X_NAV_STAGE="plan", X_NAV_PARETO_REPLICATES="1000"),
            dict(command="exp1"),
            dict(X_DATASET="electricity"),
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                result = self.launch(root, **overrides)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertFalse((root / "args.txt").exists())

    def test_all_keeps_the_other_dispatchers_and_uses_valid_ignored_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "rnn_decoupling_full_fixture"
            source.mkdir()
            (source / "windows.csv").write_text("fixture\n")
            result = self.launch(root, command="all")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            decoupling, maintenance, navigation = self.calls(root)
            self.assertEqual(decoupling[:2], ["-m", "rstlib.analysis.plot_rnn_decoupling"])
            self.assertTrue(maintenance[0].endswith("plot.py"))
            self.assertEqual(maintenance[maintenance.index("--experiment") + 1], "exp1")
            self.assertEqual(maintenance[maintenance.index("--navigation-stage") + 1], "plan")
            self.assertEqual(navigation[:2], ["-m", "rstlib.analysis.plot_navigation_front"])
            self.assertNotIn("run.py", " ".join(sum(self.calls(root), [])))

    def test_existing_navigation_plot_route_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.launch(root, X_NAV_STAGE="validation", profile="smoke")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            args = self.calls(root)[0]
            self.assertTrue(args[0].endswith("plot.py"))
            self.assertEqual(args[args.index("--navigation-stage") + 1], "validation")
            self.assertNotIn("--export-manuscript", args)
            self.assertIn("[exit] status=0", (root / "plot_exp3_navigation_validation_smoke.log").read_text())


if __name__ == "__main__":
    unittest.main()
