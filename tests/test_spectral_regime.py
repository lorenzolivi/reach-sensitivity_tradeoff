"""Numerical and archive-integrity checks for the offline spectral evidence."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from rstlib.analysis import spectral_regime as analysis


def write_rows(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fixture_config():
    return dict(control_values=[.003], response_evaluation_seeds=6,
                tau_min=10., tau_max=120000., minimum_active_units=4,
                minimum_tail_units=4, beta_resolution_floor=.02,
                beta_fit_upper=2., family_ks_tolerance=.15,
                population_estimand="all_neurons",
                measurement_estimand="all_neuron_tail_interval")


class SpectralArithmeticTests(unittest.TestCase):
    def test_empirical_ccdf_is_strict_at_ties_and_keeps_outer_observations(self):
        values = np.array([[1., 10., 10.], [100., 120000., 240000.]])
        grid = np.array([.5, 1., 10., 100., 120000., 240000., 1e6])
        np.testing.assert_allclose(analysis.ccdf(values, grid),
                                   [1., 5/6, 3/6, 2/6, 1/6, 0., 0.])

    def test_empirical_ccdf_never_silently_drops_invalid_values(self):
        for values in ([], [1., np.nan], [1., np.inf], [1., 0.], [1., -1.]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                analysis.ccdf(values, np.array([1., 10.]))

    def test_truncated_pareto_survival_matches_integrated_density(self):
        lower, upper, beta = 10., 120000., .6
        grid = np.array([1., lower, 30., 1000., 30000., upper, 1e6])
        expected = (np.clip(grid, lower, upper)**(-beta) - upper**(-beta)) / (
            lower**(-beta) - upper**(-beta))
        result = analysis.pareto_survival(grid, beta, lower, upper)
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)
        self.assertEqual(result[0], 1.)
        self.assertEqual(result[-1], 0.)
        self.assertTrue(np.all(np.diff(result) <= 0))

    def test_zero_exponent_limit_is_log_uniform_with_correct_cutoffs(self):
        lower, upper = 10., 120000.
        grid = lower * (upper/lower)**np.array([0., .25, .5, .75, 1.])
        for beta in (0., 1e-12, -1e-12):
            with self.subTest(beta=beta):
                np.testing.assert_allclose(
                    analysis.pareto_survival(grid, beta, lower, upper),
                    [1., .75, .5, .25, 0.], atol=1e-12)

    def test_light_tailed_reference_has_declared_median_and_exponential_decay(self):
        median = 25.
        grid = np.array([0., median/2, median, 2*median, 4*median, 1000*median])
        result = analysis.light_tailed_reference(grid, median)
        np.testing.assert_allclose(result[:5], [1., np.sqrt(.5), .5, .25, .0625])
        self.assertEqual(result[0], 1.)
        self.assertLess(result[-1], 1e-200)
        self.assertTrue(np.all(np.diff(result) < 0))
        # A change of time units preserves the median-matched reference.
        np.testing.assert_allclose(analysis.light_tailed_reference(grid*7, median*7), result)

    def test_light_tailed_reference_rejects_invalid_scale_or_grid(self):
        for median in (0., -1., np.nan, np.inf, -np.inf):
            with self.subTest(median=median), self.assertRaises(ValueError):
                analysis.light_tailed_reference(np.array([0., 10.]), median)
        for grid in ([0., -1.], [0., np.nan], [0., np.inf], [0., -np.inf]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                analysis.light_tailed_reference(np.asarray(grid), 10.)

    def test_retention_of_single_time_scale_and_mixture(self):
        lags = np.array([0., 1., 10., 100.])
        np.testing.assert_allclose(
            analysis.retention_envelope(np.full((3, 7), 10.), lags),
            np.exp(-lags/10.), rtol=1e-14)
        mixture = np.array([[1., 10., 100.], [1., 10., 100.]])
        expected = (np.exp(-lags) + np.exp(-lags/10.) + np.exp(-lags/100.))/3
        np.testing.assert_allclose(analysis.retention_envelope(mixture, lags), expected)
        # Repeating snapshots cannot invent additional spectral mass.
        np.testing.assert_allclose(
            analysis.retention_envelope(np.tile(mixture, (4, 1)), lags), expected)

    def test_retention_requires_complete_snapshot_neuron_arrays(self):
        for values in ([], [1., 2.], np.empty((0, 2)), [[1., np.nan]],
                       [[1., np.inf]], [[1., 0.]], [[1., -1.]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                analysis.retention_envelope(values, np.array([1., 10.]))

    def test_power_law_fit_recovers_exponent_and_amplitude(self):
        lags = np.logspace(0, 6, 301)
        result = analysis.log_fit(lags, 2.5*lags**(-.7))
        self.assertAlmostEqual(result["slope"], -.7, places=12)
        self.assertAlmostEqual(result["exponent"], .7, places=12)
        self.assertAlmostEqual(result["intercept"], np.log10(2.5), places=12)
        self.assertAlmostEqual(result["r_squared"], 1., places=12)
        self.assertLess(result["max_abs_log10_residual"], 1e-12)

    def test_exponential_has_window_dependent_log_log_slope(self):
        lags = np.logspace(0, 5, 251)
        curve = np.exp(-lags/1000.)
        early = analysis.log_fit(lags, curve, (10., 100.))
        later = analysis.log_fit(lags, curve, (100., 1000.))
        self.assertAlmostEqual(later["exponent"]/early["exponent"], 10., places=10)
        self.assertGreater(later["max_abs_log10_residual"], .01)
        self.assertLess(later["r_squared"], .99)

    def test_log_fit_returns_unresolved_instead_of_dropping_bad_lag(self):
        lags = np.logspace(2, 4, 11)
        for bad in (np.nan, np.inf, 0., -1.):
            values = lags**(-.5)
            values[5] = bad
            with self.subTest(bad=bad):
                result = analysis.log_fit(lags, values)
                self.assertIsNone(result["slope"])
                self.assertIsNone(result["r_squared"])
                self.assertEqual(result["n_grid_points"], 11)
        self.assertIsNone(analysis.log_fit(lags, lags**(-.5), (100., 110.))["slope"])


class SpectralArchiveTests(unittest.TestCase):
    def test_analysis_keeps_missing_invalid_and_unresolved_planned_cases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = fixture_config()
            (root/"resolved_config.json").write_text(json.dumps(cfg))
            rows = [dict(control_index=0, replica=r, seed=100+r) for r in range(5)]
            write_rows(root/"validation_origins.csv", rows)
            directory = root/"measurements"
            directory.mkdir()
            beta, lower, upper = .6, cfg["tau_min"], cfg["tau_max"]
            probabilities = (np.arange(64)+.5)/64
            tau = (lower**(-beta)-probabilities*(lower**(-beta)-upper**(-beta)))**(-1/beta)
            arrays = [np.tile(tau, (4, 1)), np.full((4, 64), 119000.),
                      np.array([[10., np.nan]]), np.array([[10., -1.]])]
            for replica, array in enumerate(arrays):
                np.savez_compressed(directory/f"validation_c0_s{100+replica}_late.npz", tau_all=array)
            # Rendering is unrelated to bookkeeping and would dominate this small test.
            with mock.patch.object(analysis, "render", return_value=[]):
                summary = analysis.analyze(root, "exp1")
            group = summary["groups"][0]
            self.assertEqual(group["planned"], 6)
            self.assertEqual(group["raw_available"], 2)
            self.assertEqual(group["model_resolved"], 1)
            self.assertEqual(group["plot_n"], 1)
            self.assertEqual(group["omitted_unresolved"], 1)
            self.assertEqual(group["raw_statistics"]["q95"]["n"], 2)
            self.assertEqual(group["prototype"]["type"], "median_matched_exponential")
            self.assertIs(group["prototype"]["is_empirical"], False)
            # Match the displayed network, not the omitted extreme spectrum.
            self.assertAlmostEqual(group["prototype"]["median_tau"], np.median(tau))
            self.assertAlmostEqual(group["prototype"]["scale"],
                                   group["prototype"]["median_tau"]/np.log(2.))
            output = root/"spectral_regime"
            with (output/"per_seed.csv").open() as stream:
                output_rows = list(csv.DictReader(stream))
            self.assertEqual(len(output_rows), 6)
            self.assertEqual([r["raw_status"] for r in output_rows],
                             ["finite_positive", "finite_positive", "invalid_raw_spectrum",
                              "invalid_raw_spectrum", "missing", "missing"])
            with np.load(output/"curves.npz", allow_pickle=False) as curves:
                self.assertNotIn("envelope", curves.files)
                self.assertEqual(curves["full_ccdf"].shape[0], 6)
                self.assertTrue(np.isfinite(curves["full_ccdf"][:2]).all())
                self.assertTrue(np.isnan(curves["full_ccdf"][2:]).all())
                self.assertTrue(np.isnan(curves["model_ccdf"][1:]).all())
                # Its figure omission cannot erase the raw unresolved spectrum.
                np.testing.assert_allclose(curves["full_ccdf"][1],
                                           (curves["full_tau_grid"] < 119000.).astype(float))
                np.testing.assert_array_equal(curves["plot_included"],
                                              [True, False, False, False, False, False])
                self.assertEqual(curves["prototype_ccdf"].shape,
                                 (1, len(curves["full_tau_grid"])))
                expected = np.exp(-curves["full_tau_grid"]/group["prototype"]["scale"])
                np.testing.assert_allclose(curves["prototype_ccdf"][0], expected)
                np.testing.assert_array_equal(curves["replica"], np.arange(6))
            self.assertFalse((output/"envelope_fits.csv").exists())
            self.assertEqual(len(summary["input_sha256"]), 6)  # config, table, four raw archives
            self.assertEqual(json.loads((output/"summary.json").read_text())["groups"][0]["planned"], 6)

    def test_exp0_selects_only_center_at_primary_time_and_preserves_missing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = dict(control_values=[.003, .081], replicas=2, seed=100,
                       replica_seed_stride=10, primary_response_time=800)
            base = dict(control_index=0, replica=0, seed=100, spectrum="spectra/real.npz")
            rows = [{**base, "branch": "center", "elapsed_updates": 800},
                    {**base, "branch": "center", "elapsed_updates": 200},
                    {**base, "branch": "kick", "elapsed_updates": 800}]
            write_rows(root/"windows.csv", rows)
            records, source = analysis.archive_records(root, "exp0", cfg)
            self.assertEqual(source, root/"windows.csv")
            self.assertEqual(len(records), 4)
            self.assertEqual(records[0]["source"], "spectra/real.npz")
            self.assertEqual(records[-1]["source"], "spectra/c1_r1_center_t800.npz")
            self.assertEqual(records[-1]["seed"], 110)

    def test_duplicate_or_unplanned_cases_cannot_be_silently_selected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = fixture_config()
            row = dict(control_index=0, replica=0, seed=100)
            for rows in ([row, row], [row, {**row, "control_index": 5}],
                         [row, {**row, "replica": 20}]):
                write_rows(root/"validation_origins.csv", rows)
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    analysis.archive_records(root, "exp1", cfg)

    def test_exp0_rejects_parent_path_and_symlink_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base/"archive"
            root.mkdir()
            external = base/"outside.npz"
            np.savez_compressed(external, tau_all=np.ones((2, 2)))
            (root/"linked.npz").symlink_to(external)
            cfg = dict(control_values=[.003], replicas=1, seed=100,
                       replica_seed_stride=10, primary_response_time=800)
            for path in ("../outside.npz", "linked.npz", str(external)):
                rows = [dict(control_index=0, replica=0, seed=100, branch="center",
                             elapsed_updates=800, spectrum=path)]
                write_rows(root/"windows.csv", rows)
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "outside"):
                    analysis.archive_records(root, "exp0", cfg)


if __name__ == "__main__":
    unittest.main()
