"""Fixed-tail membership, distinct-neuron counts and numerical support checks."""

import unittest
import numpy as np
from rstlib.core.rnn_command import law_estimator, fitted_law, law_samples, tail_observation_counts, window_law
from rstlib.experiments import rnn_command as rnn
from test_rnn_command import tiny_config


def tail_config():
    config = tiny_config()
    config["rnn_arm"].update(
        measurement_estimand="active_tail_interval",
        measurement_tau_min=10.0,
        measurement_tau_max=120000.0,
        tail_bootstrap=40,
        epsilon_place=0.01,
    )
    return config


def tail_samples(beta, n=128):
    q = (np.arange(n) + 0.5) / n
    return 10 * np.exp(-np.log1p(q * np.expm1(-beta * np.log(12000))) / beta)


class TailInstrumentTests(unittest.TestCase):
    def setUp(self):
        self.cfg = rnn.resolved_config(tail_config())

    def test_fixed_interval_masses_no_clipping_and_known_beta(self):
        tau = np.tile(np.r_[2, 10, tail_samples(0.4), 120000, 200000], (4, 1))
        rms = rates = np.ones(tau.shape[1])
        mask = np.ones(tau.shape[1], bool)
        before = tau.copy()
        row, arrays = window_law(tau, rms, rates, mask, mask, self.cfg)
        self.assertEqual(row["estimator_class"], law_estimator(self.cfg))
        self.assertAlmostEqual(row["beta_hat"], 0.4, places=3)
        self.assertAlmostEqual(row["tail_mass_given_active"], 128 / 132)
        self.assertAlmostEqual(row["fraction_at_or_above_upper"], 2 / 132)
        self.assertEqual(row["n_tail_unit_trajectories"], 128)
        self.assertEqual(row["active_fraction"], 1.0)
        self.assertAlmostEqual(
            row["fisher_information"], np.var(np.log(tail_samples(0.4)))
        )
        self.assertNotIn("n_eff_independent_units", row)
        np.testing.assert_array_equal(tau, before)
        np.testing.assert_array_equal(arrays["tau_all"], before)

    def test_invalid_active_measurements_not_conditioned_away(self):
        for invalid in (float("nan"), float("inf"), 0, -1):
            row = fitted_law(
                law_samples(np.r_[tail_samples(0.4), invalid], self.cfg), self.cfg
            )
            self.assertFalse(row["estimator_resolved"])

    def test_repeated_tail_snapshots_do_not_multiply_resolution(self):
        tau = np.tile(np.r_[2, tail_samples(0.4), 200000], (4, 1))
        a = tail_observation_counts(tau, self.cfg)
        b = tail_observation_counts(np.tile(tau, (3, 1)), self.cfg)
        self.assertEqual(a["n_tail_unit_trajectories"], 128)
        self.assertEqual(a["n_tail_unit_trajectories"], b["n_tail_unit_trajectories"])
        self.assertEqual(b["n_fit_samples"], 3 * a["n_fit_samples"])
        self.assertEqual(tail_observation_counts(np.ones((4, 16)), self.cfg)["n_fit_samples"], 0)

    def test_distinct_tail_unit_minimum_not_pooled_count(self):
        tau = np.tile(np.r_[tail_samples(0.4, 4), np.ones(12)], (20, 1))
        ones = np.ones(16)
        row, _ = window_law(
            tau, ones, ones, ones.astype(bool), ones.astype(bool), self.cfg
        )
        self.assertFalse(row["estimator_resolved"])
        self.assertEqual(row["failure"], "insufficient_distinct_tail_units")


if __name__ == "__main__":
    unittest.main()
