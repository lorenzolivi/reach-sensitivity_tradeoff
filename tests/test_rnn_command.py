"""Bounded RNN instrument and branch mechanics, not scientific certification."""

from pathlib import Path
import unittest
import numpy as np
from rstlib.core.rnn_command import fitted_law, window_law
from rstlib.profiles import load_profile
from rstlib.experiments import rnn_command as rnn


ROOT = Path(__file__).resolve().parents[1]


def tiny_config():
    config = load_profile("smoke")
    config["rnn_arm"].update(
        measurement_estimand="full_active_population",
        epsilon_place=0.0025,
        task_diagnostics=False,
        minimum_tail_units=8,
        measurement_support="declared",
        measurement_tau_min=1.0,
        measurement_tau_max=10000.0,
        hidden_size=16,
        minimum_active_units=8,
        batch_size=2,
        train_steps=2,
        frozen_settle_steps=2,
        readout_batches=1,
        evaluation_batches=1,
        task_time_constant=1.0,
        reach_task_time_constant=2.0,
        task_burnin_times=2.0,
        scored_input_steps=8,
        settle_steps=[1, 2],
        measurement_steps=4,
        probe_batch_size=2,
        probe_scored_steps=8,
        rayleigh_samples=8,
        bootstrap=50,
    )
    return config


def quantiles(beta, n=512):
    u = (np.arange(n) + 0.5) / n
    return np.exp(-np.log1p(-u * (-np.expm1(-beta * np.log(10000)))) / beta)


class RNNInstrumentTests(unittest.TestCase):
    def setUp(self):
        self.cfg = rnn.resolved_config(tiny_config())

    def test_measured_fisher_and_known_family(self):
        tau = quantiles(0.5)
        row = fitted_law(tau, self.cfg)
        self.assertTrue(row["estimator_resolved"])
        self.assertAlmostEqual(row["beta_hat"], 0.5, places=3)
        self.assertAlmostEqual(row["fisher_information"], np.var(np.log(tau)))
        self.assertNotAlmostEqual(
            row["fisher_information"], row["beta_hat"] ** -2, places=1
        )

    def test_no_clipping_or_silent_support_filtering(self):
        tau = quantiles(0.5)
        for invalid in (1.0, 10000.0, 0.0, float("nan"), float("inf")):
            values = tau.copy()
            values[0] = invalid
            row = fitted_law(values, self.cfg)
            self.assertFalse(row["estimator_resolved"])
            self.assertTrue(np.isnan(row["fisher_information"]))
            self.assertLess(row["support_fraction"], 1)

    def test_family_shape_and_beta_floor_fail_honestly(self):
        self.assertFalse(fitted_law(np.full(32, 4.0), self.cfg)["estimator_resolved"])
        row = fitted_law(quantiles(0.001), self.cfg)
        self.assertEqual(row["failure"], "beta_unresolved")

    def test_population_rule_preserves_raw_and_cohort(self):
        tau = np.tile(quantiles(0.5, 16), (4, 1))
        rms = np.arange(1.0, 17.0)
        cohort = np.ones(16, dtype=bool)
        previous = np.zeros(16, dtype=bool)
        legacy = {**self.cfg, "population_estimand": "currently_active_endpoint_median_rule",
                  "optimizer_rate_contract": "projected_rate_spread_cap"}
        row, raw = window_law(tau, rms, np.ones(16), cohort, previous, legacy)
        self.assertEqual(row["population_size"], 8)
        self.assertEqual(row["population_turnover_fraction"], 0.5)
        np.testing.assert_array_equal(raw["tau_all"], tau)
        np.testing.assert_array_equal(raw["mask_cohort"], cohort)
        self.assertTrue(np.array_equal(raw["mask_active"], rms >= 8.5))
        self.assertNotEqual(row["beta_hat"], row["all_beta_diagnostic"])

    def test_within_window_drift_and_rate_spread_are_gated(self):
        tau = np.tile(quantiles(0.5, 32), (4, 1))
        rms = np.ones(32)
        mask = np.ones(32, dtype=bool)
        good, _ = window_law(tau, rms, rms, mask, mask, self.cfg)
        self.assertTrue(good["valid"])
        tau[2:] = quantiles(0.8, 32)
        bad, _ = window_law(tau, rms, rms, mask, mask, self.cfg)
        self.assertFalse(bad["valid"])
        self.assertGreater(
            bad["within_window_ks"], self.cfg["stationarity_ks_tolerance"]
        )
        rates = np.geomspace(1.0, 10000.0, 32)
        legacy = {**self.cfg, "optimizer_rate_contract": "projected_rate_spread_cap"}
        bad, _ = window_law(
            np.tile(quantiles(0.5, 32), (4, 1)), rms, rates, mask, mask, legacy
        )
        self.assertFalse(bad["valid"])


    def test_config_refuses_reuse_fallback_and_invalid_durations(self):
        for update in (
            {"calibration_source": "old"},
            {"confirmatory": True},
            {"allow_diagnostic_selection": True},
            {"settle_steps": [2, 2]},
            {"probe_log_step": 0.2},
            {"minimum_active_units": 100},
        ):
            config = tiny_config()
            config["rnn_arm"].update(update)
            with self.assertRaises(ValueError):
                rnn.resolved_config(config)

    def test_budget_rejects_excess_optimizer_updates(self):
        budget = rnn.Budget(self.cfg)
        budget.reserve(budget.maximum)
        with self.assertRaises(RuntimeError):
            budget.reserve(1)


if __name__ == "__main__":
    unittest.main()
