import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rstlib.core.rnn_command import fitted_law, law_samples
from rstlib.experiments.navigation_spectrum_comparison import (
    compare_reset_spectrum, summarize_comparisons,
)


class MatchedSpectrumComparisonTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(population_estimand="all_neurons",
            measurement_estimand="all_neuron_tail_interval", tau_min=1., tau_max=1000.,
            minimum_active_units=3, beta_resolution_floor=.001, beta_fit_upper=5.,
            family_ks_tolerance=.2)
        self.tau = np.array([[2., 3., 5., 10.], [2.1, 3.1, 5.1, 12.]])

    def archive(self, directory):
        path = Path(directory) / "origin_frozen.npz"
        np.savez_compressed(path, tau_all=self.tau, mask_population=np.ones(4, bool),
                            model_sha256=np.asarray("origin"))
        return path

    def matched(self):
        return dict(pooled_fit=fitted_law(law_samples(self.tau, self.cfg), self.cfg),
            tau_max=float(self.tau.max()), tau_q99=float(np.quantile(self.tau, .99)),
            trajectories=[], window_start=128, window_stop=256, window_steps=128,
            trajectory_count=2)

    def test_same_checkpoint_reports_declared_margins_and_zero_differences(self):
        with tempfile.TemporaryDirectory() as directory:
            row = compare_reset_spectrum(self.matched(), self.archive(directory), self.cfg,
                                        expected_model_sha256="origin")
        self.assertEqual(row["status"], "compared")
        self.assertEqual(row["beta_absolute_margin"], .02)
        self.assertEqual(row["log_tau_q99_absolute_margin"], math.log(1.5))
        self.assertEqual(row["reset"]["tau_q99"], np.quantile(self.tau, .99, method="linear"))
        for value in row["differences"].values():
            self.assertEqual(value["difference"], 0.)
            self.assertTrue(value["within_declared_margin"])

    def test_maximum_and_q99_have_distinct_paired_log_differences(self):
        matched = self.matched()
        matched["tau_max"] *= 2
        matched["tau_q99"] *= 1.2
        matched["pooled_fit"]["beta_hat"] += .03
        with tempfile.TemporaryDirectory() as directory:
            row = compare_reset_spectrum(matched, self.archive(directory), self.cfg,
                                        expected_model_sha256="origin")
        self.assertFalse(row["differences"]["beta"]["within_declared_margin"])
        self.assertAlmostEqual(row["differences"]["log_tau_max"]["difference"], math.log(2))
        self.assertFalse(row["differences"]["log_tau_max"]["within_declared_margin"])
        self.assertTrue(row["differences"]["log_tau_q99"]["within_declared_margin"])

    def test_center_branch_cannot_be_used_as_origin(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "identical checkpoint"):
                compare_reset_spectrum(self.matched(), self.archive(directory), self.cfg,
                                       expected_model_sha256="center-after-800")

    def test_unresolved_fit_does_not_become_agreement(self):
        matched = self.matched()
        matched["pooled_fit"]["numerical_resolved"] = False
        with tempfile.TemporaryDirectory() as directory:
            row = compare_reset_spectrum(matched, self.archive(directory), self.cfg,
                                        expected_model_sha256="origin")
        self.assertIsNone(row["differences"]["beta"]["within_declared_margin"])
        summary = summarize_comparisons([dict(candidate_id="a", seed=1, dtype="float32",
                                               spectrum_comparison=row)])
        beta = next(r for r in summary["distributions"] if r["coordinate"] == "beta")
        self.assertEqual((beta["total"], beta["resolved"], beta["unavailable"]), (1, 0, 1))

    def test_missing_measurement_stays_in_summary(self):
        row = compare_reset_spectrum(None, "/unused", self.cfg, expected_model_sha256="origin")
        summary = summarize_comparisons([dict(candidate_id="a", seed=1, dtype="float32",
                                               spectrum_comparison=row)])
        self.assertEqual(summary["comparisons"][0]["status"], "unavailable")
        self.assertTrue(all(r["unavailable"] == 1 for r in summary["distributions"]))

    def test_training_failure_before_measurement_keeps_planned_denominator(self):
        planned = [dict(candidate_id="a", seed=1, status="numerical_failure")]
        report = summarize_comparisons([], planned_networks=planned,
                                       precisions=["float32", "float64"])
        self.assertEqual(report["planned_precision_measurements"], 2)
        self.assertEqual(len(report["comparisons"]), 2)
        self.assertTrue(all(r["unavailable"] == 1 for r in report["distributions"]))


if __name__ == "__main__":
    unittest.main()
