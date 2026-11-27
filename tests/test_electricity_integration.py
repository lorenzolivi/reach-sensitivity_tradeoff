"""Real-task plumbing using a labeled generated fixture, not dataset evidence."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.core.real_data import (
    SPLITS, PREPARATION_VERSION, load_dataset, real_batch, sha256,
    forecast_task_design,
)
from rstlib.core.io_utils import experiment_run_name
from rstlib.profiles import apply_dataset
from rstlib.experiments import rnn_command as rnn
from test_rnn_command import tiny_config, ROOT


class ElectricityIntegrationTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / "fixture.npz"
        n = 16000
        rng = np.random.default_rng(71)
        self.values = (np.sin(np.arange(n)[:, None] / 12) + rng.normal(0, .1, (n, 2))).astype("float32")
        self.write_fixture()

    def write_fixture(self):
        np.savez_compressed(self.path, values=self.values, valid=np.ones_like(self.values, dtype=bool),
                            timestamps=np.arange(len(self.values)) * 60)
        self.path.with_suffix(".json").write_text(json.dumps({
            "splits": SPLITS, "preparation_version": PREPARATION_VERSION,
            "prepared_sha256": sha256(self.path), "dataset": "electricity",
            "source": "generated test fixture, not UCI observations",
        }))
        load_dataset.cache_clear()

    def tearDown(self):
        load_dataset.cache_clear()
        self.temp.cleanup()

    def config(self):
        config = tiny_config()
        apply_dataset(config, "rnn_arm", "electricity")
        config["rnn_arm"].update(data_path=str(self.path), forecast_context_hours=8,
                                 forecast_horizons=[2, 4], tail_bootstrap=20)
        return config

    def test_actual_targets_and_all_horizons_respect_cutoff(self):
        cfg = self.config()["rnn_arm"]
        for future in (False, True):
            x, y, meta = real_batch(cfg, 12, 8, 4, 71, horizons=[2, 4],
                                    split="test", cutoff=14000, future=future,
                                    return_metadata=True)
            np.testing.assert_array_equal(y[:, -1], self.values[meta["target_rows"], meta["clients"][:, None]])
            np.testing.assert_array_equal(x[:, -1, 0], self.values[meta["origins"], meta["clients"]])
            self.assertTrue(np.all(meta["origins"] >= 14000) if future else
                            np.all(meta["target_rows"] < 14000))
            self.assertTrue(np.all(y[:, :-1] == 0))

    def test_reference_uses_only_training_labels(self):
        cfg = self.config()["rnn_arm"]
        old = forecast_task_design(cfg, [2, 4])["reference_variances"]
        self.values[8000:] *= 100
        self.write_fixture()
        self.assertEqual(old, forecast_task_design(cfg, [2, 4])["reference_variances"])

    def test_configuration_fails_without_data_or_for_test_selection(self):
        for change in ({"data_path": str(self.root / "missing.npz")},
                       {"input_dim": 1}, {"real_score_split": "test"},
                       {"forecast_horizons": [4, 2]}):
            cfg = self.config()
            cfg["rnn_arm"].update(change)
            with self.assertRaises((ValueError, FileNotFoundError)):
                rnn.resolved_config(cfg)

    def test_rnn_real_training_clones_share_streams(self):
        import torch
        cfg = rnn.resolved_config(self.config())
        state = rnn.new_state(cfg, "cpu", .009, 51)
        budget = rnn.Budget(cfg)
        rnn.train(state, 2, cfg, budget)
        twin = rnn.clone_state(state, cfg)
        for s in (state, twin):
            rnn.train(s, 1, cfg, budget)
        for k, v in state["model"].state_dict().items():
            self.assertTrue(torch.equal(v, twin["model"].state_dict()[k]))
        scores, raw = rnn.score(state, cfg, 123)
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(raw.shape, (2, cfg["batch_size"] * cfg["evaluation_batches"], 2))
        self.assertFalse(cfg["task_design"]["forecast_horizon_is_theoretical_reach"])

    def test_rnn_snapshot_uses_fixed_real_reference(self):
        cfg = rnn.resolved_config(self.config())
        state = rnn.new_state(cfg, "cpu", .009, 51)
        rnn.train(state, 1, cfg, rnn.Budget(cfg))
        with patch.object(rnn, "real_batch", wraps=real_batch) as batches:
            rnn.snapshot(state, cfg)
        self.assertEqual(batches.call_args.kwargs["split"], "probe")


    def test_dataset_output_names_and_shell_routes(self):
        self.assertEqual(experiment_run_name("exp1", "full", rnn_arm=True,
                         dataset="electricity"), "exp2_acquisition_maintenance_electricity_full")
        for experiment in ("exp1", "exp2"):
            for script in ("rst.sh", "plot_all.sh"):
                env = {k: v for k, v in os.environ.items() if not k.startswith("X_")}
                env.update(X_DATASET="electricity", PYTHON="/bin/echo", FOREGROUND="1",
                           RESULTS_DIR=str(self.root / "echo"), MPLCONFIGDIR=str(self.root / "mpl"))
                result = subprocess.run(["bash", str(ROOT / script), experiment, "smoke"],
                                        cwd=ROOT, env=env, capture_output=True, text=True)
                if experiment == "exp2":
                    self.assertEqual(result.returncode, 2)
                    self.assertNotIn("run.py", result.stdout)
                    self.assertNotIn("plot.py", result.stdout)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("--dataset electricity", result.stdout)
                    self.assertNotIn("--modality theory", result.stdout)


if __name__ == "__main__":
    unittest.main()
