"""All-neuron measurements must drive the live campaign, not only its plots."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.core.io_utils import write_csv
from rstlib.core.rnn_command import (
    ALL_NEURONS, LEGACY_POPULATION, FINITE_POSITIVE_RATES, LEGACY_CAPPED_RATES,
    fitted_law, law_samples, population_mask, population_tau, window_law,
)
from rstlib.core.rnn_response import action, command_target
from rstlib.experiments import rnn_command as shared, rnn_response as campaign
from rstlib.analysis.plot_rnn_response import population_audit, optimizer_rate_diagnostics
from rstlib.profiles import load_profile
from test_rnn_response import tiny_campaign


class AllNeuronTests(unittest.TestCase):
    def setUp(self):
        config = tiny_campaign()
        config["rnn_arm"].update(measurement_estimand="all_neuron_tail_interval",
                                 measurement_tau_min=10., measurement_tau_max=120000.)
        self.cfg = campaign.resolved_config(config)
        n = self.cfg["hidden_size"]
        q = (np.arange(n)+.5)/n
        self.tau = np.tile(10*np.exp(-np.log1p(q*np.expm1(-.5*np.log(12000)))/.5), (4, 1))
        self.mask = np.ones(n, dtype=bool)
        self.rms = np.arange(1., n+1)

    def measure(self, cfg=None, tau=None, rms=None, rates=None):
        return window_law(self.tau if tau is None else tau,
                          self.rms if rms is None else rms,
                          np.ones(len(self.rms)) if rates is None else rates,
                          self.mask, self.mask, self.cfg if cfg is None else cfg)

    def test_all_neurons_included_independently_of_gradient_rank(self):
        expected = fitted_law(law_samples(self.tau, self.cfg), self.cfg)
        for rms in (self.rms, self.rms[::-1], np.zeros_like(self.rms)):
            row, raw = self.measure(rms=rms)
            self.assertEqual(row["population_size"], len(rms))
            self.assertEqual(row["population_fraction"], 1)
            self.assertEqual(row["population_turnover_fraction"], 0)
            self.assertEqual(row["beta_hat"], expected["beta_hat"])
            self.assertEqual(row["fitted_fisher_information"], expected["fitted_fisher_information"])
            np.testing.assert_array_equal(population_tau(raw, self.cfg), self.tau)
            np.testing.assert_array_equal(raw["tau_all"], self.tau)
        self.assertFalse(raw["mask_active"].any())
        self.assertTrue(raw["mask_population"].all())

    def test_tail_mass_uses_all_neurons_and_invalid_low_gradient_unit_is_not_hidden(self):
        tau = self.tau.copy()
        tau[:, 0] = 2
        row, _ = self.measure(tau=tau)
        self.assertEqual(row["tail_mass_given_population"], 15/16)
        self.assertEqual(row["tail_mass_given_active"], 1)
        for invalid in (np.nan, np.inf, 0., -1.):
            tau[:, 0] = invalid
            row, _ = self.measure(tau=tau)
            self.assertFalse(row["numerical_resolved"])

    def test_optimizer_spread_is_diagnostic_without_removing_low_gradient_units(self):
        rates = np.ones(len(self.rms))
        rates[0] = 1e8
        row, raw = self.measure(rates=rates)
        self.assertGreater(row["lambda_central_ratio"], self.cfg["max_lambda_central_ratio"])
        self.assertTrue(row["valid"])
        self.assertTrue(row["optimizer_amplitudes_resolved"])
        self.assertTrue(row["lambda_spread_exceeds_reference"])
        self.assertEqual(row["optimizer_lambda_min"], 1)
        self.assertEqual(row["optimizer_lambda_max"], 1e8)
        self.assertEqual(row["population_size"], len(rates))
        np.testing.assert_array_equal(raw["lambda_all"], rates)
        row.update(optimizer_state_complete=True, boundary_hit_fraction=0)
        with patch.object(shared, "measure", return_value=(row, raw)):
            observed, _ = campaign.observe(None, self.cfg, None, None)
        self.assertTrue(observed["valid"])

    def test_bad_optimizer_projections_and_missing_state_remain_invalid(self):
        for value in (np.nan, np.inf, -np.inf, 0., -1.):
            with self.subTest(value=value):
                rates = np.ones(len(self.rms)); rates[0] = value
                row, raw = self.measure(rates=rates)
                self.assertFalse(row["optimizer_amplitudes_resolved"])
                self.assertFalse(row["valid"])
                self.assertIsNone(row["lambda_spread_exceeds_reference"])
                row.update(optimizer_state_complete=True, boundary_hit_fraction=0)
                with patch.object(shared, "measure", return_value=(row, raw)):
                    observed, _ = campaign.observe(None, self.cfg, None, None)
                self.assertFalse(observed["valid"])
        row, raw = self.measure()
        row.update(optimizer_state_complete=False, boundary_hit_fraction=0)
        with patch.object(shared, "measure", return_value=(row, raw)):
            observed, _ = campaign.observe(None, self.cfg, None, None)
        self.assertFalse(observed["valid"])
        row["optimizer_state_complete"] = True
        row.pop("optimizer_amplitudes_resolved")
        with patch.object(shared, "measure", return_value=(row, raw)):
            observed, _ = campaign.observe(None, self.cfg, None, None)
        self.assertFalse(observed["valid"])

    def test_historical_all_neuron_contract_still_applies_its_cap(self):
        legacy = {k: v for k, v in self.cfg.items() if k != "optimizer_rate_contract"}
        row, _ = self.measure(cfg=legacy, rates=np.geomspace(1, 1e6, len(self.rms)))
        self.assertTrue(row["optimizer_amplitudes_resolved"])
        self.assertEqual(row["optimizer_rate_contract"], LEGACY_CAPPED_RATES)
        self.assertFalse(row["valid"])
        with tempfile.TemporaryDirectory() as temp:
            result = optimizer_rate_diagnostics(temp, legacy)
        self.assertEqual(result["contract"], LEGACY_CAPPED_RATES)
        self.assertEqual(result["groups"], [])

    def test_rate_diagnostics_count_exceedances_without_changing_validity(self):
        rates = np.ones(len(self.rms)); rates[0] = 1e8
        row, _ = self.measure(rates=rates)
        row.update(optimizer_state_complete=True, seed=42, control_index=0)
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            write_csv(p/"fit_origins.csv", [row])
            result = optimizer_rate_diagnostics(p, self.cfg)
            self.assertEqual(result["contract"], FINITE_POSITIVE_RATES)
            group = result["groups"][0]
            self.assertEqual(group["spread_exceedance_windows"], 1)
            self.assertEqual(group["seeds_with_spread_exceedance"], 1)
            self.assertEqual(group["unresolved_rate_windows"], 0)
            self.assertEqual(group["optimizer_lambda_max"], 1e8)
            row["optimizer_amplitudes_resolved"] = False
            write_csv(p/"fit_origins.csv", [row])
            with self.assertRaisesRegex(ValueError, "validity contract mismatch"):
                optimizer_rate_diagnostics(p, self.cfg)

    def test_archive_population_contract_is_explicit_and_legacy_is_not_relabeled(self):
        legacy = {k: v for k, v in self.cfg.items() if k not in ("population_estimand", "optimizer_rate_contract")}
        old, raw = self.measure(cfg=legacy)
        self.assertEqual(old["population_estimand"], LEGACY_POPULATION)
        self.assertEqual(old["population_size"], 8)
        np.testing.assert_array_equal(population_tau(raw, legacy), self.tau[:, self.rms >= 8.5])
        with self.assertRaisesRegex(ValueError, "exclude"):
            population_mask(raw, self.cfg)
        raw.pop("mask_population")
        with self.assertRaisesRegex(ValueError, "relabel"):
            population_mask(raw, self.cfg)

    def test_live_observation_target_and_action_use_all_population(self):
        row, raw = self.measure()
        row.update(optimizer_state_complete=True, boundary_hit_fraction=0)
        with patch.object(shared, "measure", return_value=(row, raw)):
            observed, _ = campaign.observe(None, self.cfg, None, None)
        self.assertEqual(observed["tau_q95"], np.quantile(self.tau, .95))
        old, _ = self.measure(cfg={**self.cfg, "population_estimand": LEGACY_POPULATION,
                                  "optimizer_rate_contract": LEGACY_CAPPED_RATES})
        target = command_target(observed["beta_hat"], self.cfg)
        old_target = command_target(old["beta_hat"], self.cfg)
        self.assertNotEqual(target, old_target)
        z = np.log(.009)
        self.assertEqual(action(observed["beta_hat"], target, z, 0, self.cfg),
                         action(fitted_law(law_samples(self.tau, self.cfg), self.cfg)["beta_hat"], target, z, 0, self.cfg))

    def test_metadata_audit_refuses_subset_rows_under_new_contract(self):
        row, _ = self.measure()
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            write_csv(p/"fit_origins.csv", [row])
            self.assertEqual(population_audit(p, self.cfg)["measured_rows"], 1)
            row["population_size"] //= 2
            write_csv(p/"fit_origins.csv", [row])
            with self.assertRaisesRegex(ValueError, "all-neuron contract"):
                population_audit(p, self.cfg)
            legacy = {k: v for k, v in self.cfg.items() if k != "population_estimand"}
            self.assertEqual(population_audit(p, legacy)["status"], "legacy_subset_contract")

    def test_future_profiles_keep_budget_but_require_new_population_and_fresh_seeds(self):
        for profile in ("smoke", "full"):
            config = load_profile(profile)
            cfg = campaign.resolved_config(config)
            self.assertEqual(cfg["population_estimand"], ALL_NEURONS)
            self.assertEqual(cfg["measurement_estimand"], "all_neuron_tail_interval")
            self.assertEqual(cfg["optimizer_rate_contract"], FINITE_POSITIVE_RATES)
            self.assertNotIn(cfg["seed"], (402609280, 292001))
            config["rnn_arm"]["population_estimand"] = LEGACY_POPULATION
            with self.assertRaisesRegex(ValueError, "all.neuron"):
                campaign.resolved_config(config)
        self.assertEqual(cfg["budget"]["maximum_optimizer_updates"], 1783168)
        self.assertEqual(cfg["evaluation_seeds"], 24)
        config = load_profile("full")
        config["rnn_arm"].pop("optimizer_rate_contract")
        with self.assertRaisesRegex(ValueError, "finite positive rates"):
            campaign.resolved_config(config)


if __name__ == "__main__":
    unittest.main()
