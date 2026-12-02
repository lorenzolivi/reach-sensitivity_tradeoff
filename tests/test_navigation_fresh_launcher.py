"""Fresh pilot routing and preserved historical coverage configuration."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from rstlib.experiments import rnn_navigation_coverage as coverage


ROOT = Path(__file__).resolve().parents[1]


class FreshNavigationLauncherTests(unittest.TestCase):
    def environment(self, directory, **overrides):
        fake = directory / "fake-python"
        fake.write_text(
            '#!/bin/bash\n'
            'printf "%s\\n" "$@" > "$FAKE_ARGUMENTS"\n'
            'printf "fresh output\\n"\n'
            'printf "fresh stderr\\n" >&2\n'
            'exit "${FAKE_EXIT:-0}"\n'
        )
        fake.chmod(0o755)
        env = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("X_", "R_", "RST_"))
            and key not in ("FOREGROUND", "DEVICE", "OUTDIR", "RESULTS_DIR")
        }
        env.update(PYTHON=str(fake), RESULTS_DIR=str(directory),
                   FAKE_ARGUMENTS=str(directory / "arguments.txt"), **overrides)
        return env

    def launch(self, profile, env, cwd=ROOT):
        return subprocess.run(["bash", str(ROOT / "rst.sh"), "exp2", profile],
                              cwd=cwd, env=env, capture_output=True, text=True, timeout=10)

    def arguments(self, directory):
        return (directory / "arguments.txt").read_text().splitlines()

    def test_default_results_pipeline_requires_no_output_root_environment(self):
        for stage in ("pilot", "development"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                env = self.environment(directory, X_NAV_STAGE=stage, DEVICE="cpu")
                env.pop("RESULTS_DIR")
                (directory / "scripts").mkdir()
                shutil.copyfile(ROOT / "scripts/pipeline_options.sh", directory / "scripts/pipeline_options.sh")
                for script in ("rst.sh", "plot_all.sh"):
                    local = directory / script
                    local.write_text((ROOT / script).read_text())
                    result = subprocess.run(["bash", str(local), "exp2", "smoke"], cwd=ROOT,
                        env=env, capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    args = self.arguments(directory)
                    if script == "plot_all.sh":
                        self.assertEqual(args[args.index("--results-root") + 1], str(directory / "results"))
                        self.assertEqual(args[args.index("--navigation-stage") + 1], stage)
                    else:
                        self.assertEqual(args[args.index("--output-root") + 1], str(directory / "results"))

    def test_fresh_pilot_trains_without_source_archive_and_has_plain_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            result = self.launch("smoke", self.environment(directory, X_NAV_STAGE="pilot", DEVICE="cpu"), cwd=directory)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            args = self.arguments(directory)
            self.assertEqual(args, [str(ROOT / "run.py"), "--experiment", "exp2", "--modality", "rnn",
                "--profile", "smoke", "--output-root", str(directory), "--dataset", "synthetic",
                "--set", "navigation.stage=pilot", "--set", "navigation.device=cpu"])
            self.assertNotIn("--source", args)
            log = (directory / "rst_exp3_navigation_pilot_smoke.log").read_text()
            self.assertIn("fresh stderr", log)
            self.assertIn("[exit] status=0", log)
            self.assertFalse(list(directory.glob("*.log.gz")))

    def test_existing_scientific_output_is_rejected_before_background_launch(self):
        for stage in ("pilot", "development"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                target = directory / f"exp3_navigation_{stage}_full/rnn"
                target.mkdir(parents=True)
                evidence = target / "bank_records.json.gz"
                evidence.write_bytes(b"preserve me")
                result = self.launch("full", self.environment(directory, X_NAV_STAGE=stage))
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("Preserve or remove the previous stage output", result.stderr)
                self.assertFalse((directory / "arguments.txt").exists())
                self.assertFalse(list(directory.glob("*.pid")))
                self.assertEqual(evidence.read_bytes(), b"preserve me")



class CoverageConfigurationTests(unittest.TestCase):
    def test_coverage_is_four_physical_points_with_disjoint_seed_and_center_only(self):
        for profile, seed in (("full", 805210050), ("smoke", 1205210050)):
            cfg = coverage.coverage_config(profile, device="cpu")
            nav = cfg["navigation"]
            self.assertEqual(nav["stage"], "pilot")
            self.assertEqual(nav["kappa_values"], [.01, .02])
            self.assertEqual(nav["eta_values"], [.003, .005196152423])
            self.assertEqual(nav["seed"] + nav["pilot_seed_offset"], seed)
            self.assertEqual(nav["pilot_response_branches"], ["center"])
            self.assertEqual(nav["pilot_seeds"], 1)

    def test_coverage_cli_uses_shared_runtime_without_source_argument(self):
        with patch.object(coverage.navigation, "run") as run:
            coverage.main(["--profile", "smoke", "--output", "/tmp/coverage-test/rnn", "--device", "cpu", "--resume"])
        self.assertTrue(run.call_args.kwargs["config"]["navigation"]["resume"])
        self.assertEqual(run.call_args.kwargs["output_dir"], Path("/tmp/coverage-test/rnn"))

    def test_resolved_coverage_budget_excludes_four_kick_branches(self):
        cfg = coverage.navigation.resolved_config(coverage.coverage_config("full"))
        candidates = coverage.navigation.candidate_grid(cfg)
        self.assertEqual(len(candidates), 4)
        self.assertTrue(all(row["outside_navigation_chart"] for row in candidates))
        self.assertEqual(cfg["budget"]["by_stage"]["pilot"], 4 * (1864 + 800))
        self.assertEqual(coverage.navigation.phase_seeds(cfg, "pilot"), [805210050])

    def test_standard_fresh_pilot_and_coverage_reserve_different_seeds(self):
        standard = coverage.load_profile("full")
        standard["navigation"]["stage"] = "pilot"
        cfg = coverage.navigation.resolved_config(standard)
        self.assertEqual(coverage.navigation.phase_seeds(cfg, "pilot"), [805310050])
        self.assertEqual(cfg["budget"]["by_stage"]["pilot"], 21 * (1864 + 5 * 800))

    def test_fixed_recipe_cannot_be_overridden(self):
        for spec in ("navigation.stage=development", "navigation.seed=1", "navigation.eta_values=.003",
                     "navigation.pilot_seed_offset=2500000", "shared.device=cpu"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                coverage.coverage_config("full", overrides=[spec])


if __name__ == "__main__":
    unittest.main()
