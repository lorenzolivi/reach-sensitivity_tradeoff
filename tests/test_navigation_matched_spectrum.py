"""The matched estimator preserves the declared spectral-law convention."""
import json
import unittest

import numpy as np

from rstlib.core.rnn_command import fitted_law, law_samples
from rstlib.experiments.navigation_matched_spectrum import (
    fit_spectrum, spectrum_settings, summarize_rates,
)


class MatchedSpectrumTests(unittest.TestCase):
    def config(self, **updates):
        cfg = dict(tau_min=1., tau_max=1000., minimum_active_units=3,
                   beta_resolution_floor=.001, beta_fit_upper=10.,
                   family_ks_tolerance=.5, population_estimand="all_neurons")
        cfg.update(updates)
        return spectrum_settings(cfg)

    def test_fixed_support_fit_is_the_existing_pooled_estimator(self):
        tau = np.asarray([[2., 4., 8., 16.], [3., 6., 12., 24.]])
        cfg = self.config()
        expected = fitted_law(law_samples(tau, cfg), cfg)
        actual = fit_spectrum(tau, cfg)
        for key in ("beta_hat", "fitted_fisher_information", "empirical_tilt_information",
                    "family_ks", "family_adequate", "numerical_resolved"):
            self.assertEqual(actual[key], expected[key])
        self.assertEqual(actual["independent_input_trajectories"], 2)

    def test_conditional_tail_does_not_relabel_outside_support_as_failure(self):
        tau = np.asarray([[.5, 2., 4., 8., 16.], [2000., 3., 6., 12., 24.]])
        cfg = self.config(measurement_estimand="all_neuron_tail_interval")
        result = fit_spectrum(tau, cfg)
        self.assertEqual(result["all_neuron_interval_mass"], .8)
        self.assertEqual(result["n_distinct_tail_neurons"], 4)
        self.assertTrue(result["numerical_resolved"])
        self.assertEqual(result["beta_hat"], fitted_law(law_samples(tau, cfg), cfg)["beta_hat"])

    def test_unresolved_fit_keeps_extreme_diagnostics_and_json_nulls(self):
        cfg = self.config()
        report, arrays = summarize_rates(np.asarray([[10., 20., 30.]]), 10, 20,
                                        [-.1], cfg)
        self.assertFalse(report["pooled_fit"]["numerical_resolved"])
        self.assertIsNone(report["pooled_fit"]["beta_hat"])
        self.assertEqual(report["trajectories"][0]["tau_max"], 1.)
        self.assertAlmostEqual(report["trajectories"][0]["exponent_retention_ratio"], .1)
        json.dumps(report, allow_nan=False)
        self.assertEqual(arrays["tau_by_trajectory"].shape, (1, 3))

    def test_q99_is_linear_and_retention_uses_each_trajectory_maximum(self):
        tau = np.asarray([[1., 2., 3., 1000.], [1., 4., 5., 20.]])
        count = 17
        report, arrays = summarize_rates(count / tau, 8, 25, [-.002, -.1])
        np.testing.assert_allclose(arrays["tau_q99"], np.quantile(tau, .99, axis=1, method="linear"))
        np.testing.assert_allclose(arrays["retention_exponents"], [-.001, -.05])
        np.testing.assert_allclose(arrays["exponent_retention_ratios"], [2., 2.])
        self.assertNotEqual(report["tau_q99"], report["tau_max"])
        self.assertEqual(report["trajectory_count"], 2)

    def test_invalid_sufficient_statistics_are_rejected(self):
        for sums in (np.asarray([[0., 1.]]), np.asarray([[np.nan, 1.]]), np.asarray([1., 2.])):
            with self.assertRaisesRegex(ValueError, "sufficient statistics"):
                summarize_rates(sums, 0, 10, [-.1])
        with self.assertRaisesRegex(ValueError, "all-neuron"):
            self.config(population_estimand="currently_active_endpoint_median_rule")


if __name__ == "__main__":
    unittest.main()
