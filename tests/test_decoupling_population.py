"""All-neuron measurements without modifying the historical subset or Exp1."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from diagnostics.rnn_decoupling import configuration, measure, shared, source_hashes
from rstlib.core.decoupling_population import full_population_row, population_tau
from rstlib.core.rnn_command import fitted_law, law_samples
from rstlib.analysis.plot_rnn_decoupling import analyze, main as plot_decoupling
from rstlib.analysis.rnn_decoupling_review import fit_free_review
from test_rnn_decoupling_diagnostic import tiny_config
from test_rnn_decoupling_review import artifact_fixture


class PopulationTests(unittest.TestCase):
    def fixture(self):
        cfg = tiny_config()
        tau = np.tile(np.geomspace(11., 10000., 16), (4, 1))
        arrays = dict(tau_all=tau, mask_active=np.arange(16) < 8)
        row = dict(optimizer_state_complete=True, numerical_resolved=True,
                   active_fraction=.5, population_turnover_fraction=.25)
        return cfg, row, arrays

    def test_all_neurons_match_direct_fit_and_ignore_gradient_mask(self):
        cfg, row, arrays = self.fixture()
        before = arrays["tau_all"].copy()
        result = full_population_row(row, arrays, cfg)
        expected = fitted_law(law_samples(before, cfg), cfg)
        self.assertEqual(result["beta_hat"], expected["beta_hat"])
        self.assertEqual(result["tau_q95"], np.quantile(before, .95))
        self.assertEqual(result["n_population_units"], 16)
        self.assertIsNone(result["population_turnover_fraction"])
        self.assertEqual(result["gradient_subset_population_turnover_fraction"], .25)
        arrays["mask_active"][:] = False
        self.assertEqual(result, full_population_row(row, arrays, cfg))
        np.testing.assert_array_equal(arrays["tau_all"], before)
        self.assertEqual(row["active_fraction"], .5)

    def test_invalid_previously_excluded_neuron_is_not_hidden(self):
        cfg, row, arrays = self.fixture()
        arrays["tau_all"][:, -1] = np.nan
        result = full_population_row(row, arrays, cfg)
        self.assertFalse(result["valid"])
        self.assertFalse(result["q95_resolved"])
        self.assertFalse(result["tilt_resolved"])

    def test_optimizer_amplitudes_recorded_without_rescaling_decay_times(self):
        cfg, row, arrays = self.fixture()
        arrays["lambda_all"] = np.geomspace(1e-5, 1e3, 16)
        first = full_population_row(row, arrays, cfg)
        arrays["lambda_all"] *= 100
        second = full_population_row(row, arrays, cfg)
        self.assertTrue(first["optimizer_amplitudes_resolved"])
        self.assertEqual(first["beta_hat"], second["beta_hat"])
        self.assertEqual(first["tau_q95"], second["tau_q95"])
        self.assertAlmostEqual(second["optimizer_lambda_min"], 100*first["optimizer_lambda_min"])

    def test_tail_interval_and_distinct_unit_minimum_remain(self):
        cfg, row, arrays = self.fixture()
        arrays["tau_all"][:, :14] = 1.
        result = full_population_row(row, arrays, cfg)
        self.assertEqual(result["tail_mass_given_population"], 2/16)
        self.assertTrue(result["q95_resolved"])
        self.assertFalse(result["valid"])
        self.assertFalse(result["tilt_resolved"])

    def test_legacy_default_and_new_diagnostic_contract(self):
        cfg, row, arrays = self.fixture()
        legacy = dict(cfg)
        legacy.pop("decoupling_population")
        self.assertEqual(population_tau(arrays, legacy).shape, (4, 8))
        self.assertEqual(population_tau(arrays, cfg).shape, (4, 16))
        self.assertEqual(configuration()["decoupling_population"], "all_neurons")
        self.assertIn("rstlib/core/decoupling_population.py", source_hashes())
        with self.assertRaises(ValueError):
            population_tau(arrays, {**cfg, "decoupling_population": "guess"})

    def test_diagnostic_measure_uses_all_neurons(self):
        cfg, row, arrays = self.fixture()
        torch = shared._torch()
        state = dict(device="cpu", seed=cfg["seed"], model=lambda x: torch.zeros((2,8,1)))
        with patch.object(shared, "measure", return_value=(row, arrays)), patch.object(
                shared, "batch", return_value=(torch.zeros((2,8,1)), torch.zeros((2,8,2)))):
            result = measure(state, cfg, None, Path("unused"))
        self.assertEqual(result["tau_q95"], np.quantile(arrays["tau_all"], .95))

    def test_paper_plot_creates_first_summary_for_native_all_neuron_run(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            cfg = artifact_fixture(root)
            self.assertEqual(cfg["decoupling_population"], "all_neurons")
            self.assertFalse((root/"summary.json").exists())
            plot_decoupling([str(root), "--paper-population"])
            self.assertTrue((root/"summary.json").is_file())
            self.assertTrue((root/"exp1_response.png").is_file())

    def test_correction_preserves_legacy_artifacts_and_records_raw_provenance(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            cfg = artifact_fixture(root)
            cfg.pop("decoupling_population")
            (root/"resolved_config.json").write_text(json.dumps(cfg))
            # The historical fixture lacks the optimizer flag; an incomplete
            # measurement must remain unresolved, not be inferred from beta.
            analyze(root)
            originals = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
            plot_decoupling([str(root), "--paper-population"])
            corrected = json.loads((root/"all_neurons/summary.json").read_text())
            for p, fingerprint in originals.items():
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), fingerprint, p)
            self.assertEqual(len(corrected["provenance"]["spectrum_sha256"]), 120)
            self.assertFalse(corrected["primary_contrasts_supported"])
            self.assertIn("Post-run", corrected["scope"])
            self.assertTrue((root/"all_neurons/population_comparison.csv").is_file())
            from PIL import Image
            for p in (root/"all_neurons").glob("*.png"):
                with Image.open(p) as image:
                    self.assertAlmostEqual(image.info["dpi"][0], 400, places=1)

    def test_fit_free_review_uses_same_population_as_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = artifact_fixture(root)
            import csv
            with (root/"windows.csv").open() as stream:
                windows = list(csv.DictReader(stream))
            corrected = []
            for row in windows:
                with np.load(root/row["spectrum"]) as arrays:
                    row["optimizer_state_complete"] = True
                    corrected.append(full_population_row(row, arrays, cfg))
            review = fit_free_review(root, corrected, cfg)
            self.assertLess(review["max_mean_matching_residual"], 1e-10)
            self.assertEqual(review["rows"][0]["n_center"], 4*cfg["hidden_size"])
