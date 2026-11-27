"""Offline evidence reporting must not turn statistical output into verdicts."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rstlib.analysis import rnn_holding as analysis
from rstlib.analysis.plot_rnn_response import kernel_contrasts
from rstlib.core import rnn_holding as contract
from rstlib.core.rnn_reach import acquisition_missing_sensitivity
from rstlib.experiments.rnn_response import resolved_config, freeze_predictions
from rstlib.profiles import load_profile
from test_rnn_holding import config


class OfflineReviewTests(unittest.TestCase):
    def setUp(self):
        self.cfg = resolved_config(config())

    def test_profiles_declare_offline_review_without_changing_budget(self):
        for profile in ("smoke", "full"):
            cfg = resolved_config(load_profile(profile))
            self.assertTrue(contract.offline_review(cfg))
        self.assertEqual(cfg["seed"], 602610050)
        self.assertEqual(cfg["evaluation_seeds"], 24)
        self.assertEqual(cfg["budget"]["maximum_optimizer_updates"], 1783168)
        with self.assertRaisesRegex(ValueError, "interpretation"):
            contract.offline_review({"scientific_interpretation": "typo"})
        c = config()
        c["rnn_arm"]["command_hold_blocks"] = 0
        with self.assertRaisesRegex(ValueError, "acquisition-and-hold"):
            resolved_config(c)

    def test_strong_and_reversed_evidence_have_no_automatic_verdict(self):
        cfg = {**self.cfg, "evaluation_seeds": 16}
        seeds = contract.campaign_seeds(cfg, "validation")
        for favorable in (True, False):
            endpoints = {("primary", seed, strategy, "on"):
                         dict(joint_success=(strategy == "rsb") == favorable)
                         for seed in seeds for strategy in ("rsb", "fisher")}
            result = analysis.contrast(endpoints, seeds, "primary", "joint_success", cfg)
            self.assertAlmostEqual(result["event_exact_two_sided_p"], 2/2**16)
            self.assertEqual(result["rsb_only"], 16 if favorable else 0)
            self.assertEqual(result["n_planned"], 16)
            for key in ("supported", "reliability_passed"):
                self.assertNotIn(key, result)
            criterion = result["registered_criterion"]
            self.assertEqual(criterion["status"], "met" if favorable else "not_met")
            self.assertEqual(criterion["basis"], "configured_size_analogue")
            self.assertIn("configured-size analogue", "\n".join(analysis.registered_criterion_report(criterion)))

    def test_missing_pairs_do_not_suppress_observed_tests_or_shrink_denominator(self):
        cfg = {**self.cfg, "evaluation_seeds": 8, "minimum_evaluation_seeds": 1000}
        seeds = contract.campaign_seeds(cfg, "validation")
        endpoints = {("primary", s, strategy, "on"): dict(joint_success=strategy == "rsb")
                     for s in seeds[:2] for strategy in ("rsb", "fisher")}
        r = analysis.contrast(endpoints, seeds, "primary", "joint_success", cfg)
        self.assertEqual((r["n_resolved"], r["n_unknown"], r["n_planned"]), (2, 6, 8))
        self.assertEqual(r["event_exact_two_sided_p"], .5)
        self.assertEqual(r["missing_outcome_sensitivity"]["adverse_assignment"]["fisher_only"], 6)
        self.assertEqual(r["registered_criterion"]["status"], "not_met")
        self.assertEqual(r["required_resolved"], 1000)

    def test_registered_audit_retains_both_completeness_and_adverse_test(self):
        cfg = {**self.cfg, "evaluation_seeds": 24}
        seeds = contract.campaign_seeds(cfg, "validation")
        for observed, favorable in ((22, 22), (21, 21), (22, 12), (22, 0)):
            with self.subTest(observed=observed, favorable=favorable):
                endpoints = {("primary", seed, strategy, "on"):
                             dict(joint_success=(strategy == "rsb") == (i < favorable))
                             for i, seed in enumerate(seeds[:observed]) for strategy in ("rsb", "fisher")}
                r = analysis.contrast(endpoints, seeds, "primary", "joint_success", cfg)
                audit = r["registered_criterion"]
                self.assertEqual(audit["registered_on"], "2026-09-27")
                self.assertEqual(audit["basis"], "registered_full_sample_size")
                self.assertEqual(audit["required_resolved"], 22)
                self.assertEqual(audit["resolution_requirement_met"], observed >= 22)
                self.assertEqual(audit["status"], "met" if observed == favorable == 22 else "not_met")
                self.assertAlmostEqual(audit["alpha"], .05)
                legacy = analysis.contrast(endpoints, seeds, "primary", "joint_success",
                    {k: v for k, v in cfg.items() if k != "scientific_interpretation"})
                self.assertEqual(audit["status"] == "met", legacy["supported"])
                if observed == favorable == 21:
                    self.assertTrue(audit["all_assignment_test_met"])
                text = "\n".join(analysis.registered_criterion_report(audit))
                self.assertIn("Registered criterion (27 Sept)", text)
                self.assertNotIn("configured-size analogue", text)

    def test_secondary_and_component_statistics_are_not_registered_primary_criteria(self):
        seeds = contract.campaign_seeds(self.cfg, "validation")
        for budget, field in (("secondary", "joint_success"), ("primary", "acquisition_event")):
            r = analysis.contrast({}, seeds, budget, field, self.cfg)
            self.assertNotIn("registered_criterion", r)
            self.assertNotIn("supported", r)
            self.assertNotIn("supported_for_every_assignment", r["missing_outcome_sensitivity"])

    def test_historical_verdict_rule_is_preserved(self):
        cfg = {k: v for k, v in self.cfg.items() if k != "scientific_interpretation"}
        cfg["evaluation_seeds"] = 24
        seeds = contract.campaign_seeds(cfg, "validation")
        endpoints = {("primary", s, strategy, "on"): dict(joint_success=strategy == "rsb")
                     for s in seeds[:-2] for strategy in ("rsb", "fisher")}
        r = analysis.contrast(endpoints, seeds, "primary", "joint_success", cfg)
        self.assertTrue(r["supported"])
        self.assertTrue(r["reliability_passed"])
        self.assertIn("highest_supported_claim", analysis.interpretation_metadata(cfg))
        pairs = r["pairs"]
        legacy = acquisition_missing_sensitivity(pairs)
        offline = acquisition_missing_sensitivity(pairs, alpha=None)
        legacy.pop("supported_for_every_assignment")
        self.assertEqual(legacy, offline)

    def test_reach_reports_observed_subset_and_adverse_tests_with_missing_seed(self):
        cfg = {**self.cfg, "kernel_taus": [3], "reach_primary_taus": [3]}
        seeds = contract.campaign_seeds(cfg, "validation")
        rows = [dict(phase="validation", control_index=i, seed=s, tau=3, score=value)
                for s in seeds[:2] for i, value in ((0, .2), (3, .7))]
        r = kernel_contrasts(rows, cfg)
        cell = r["cells"][0]
        self.assertEqual(cell["n_unresolved"], 1)
        self.assertEqual(cell["exact_two_sided_sign_p"], .5)
        self.assertIsNotNone(cell["worst_case_holm_sign_p"])
        self.assertIn("Observed-subset", r["missing_data_scope"])
        legacy = {k: v for k, v in cfg.items() if k != "scientific_interpretation"}
        self.assertIsNone(kernel_contrasts(rows, legacy)["cells"][0]["exact_two_sided_sign_p"])

    def test_selection_and_frozen_forecasts_do_not_depend_on_interpretation(self):
        bases, responses = [], []
        for i, beta in enumerate((.65, .4, .25, .15)):
            for seed in contract.campaign_seeds(self.cfg, "fit"):
                bases.append(dict(control_index=i, seed=seed, valid=True, beta_hat=beta,
                                  fitted_fisher_information=1/beta, task_score=.9))
                for t in self.cfg["response_times"]:
                    for d in (-1, 0, 1):
                        responses.append(dict(control_index=i, seed=seed, valid=True,
                            elapsed_updates=t, direction=d, origin_beta=beta,
                            beta_hat=beta-d*.1*self.cfg["probe_log_step"]))
        frozen = freeze_predictions(bases, responses, self.cfg)
        legacy = {**self.cfg, "scientific_interpretation": contract.LEGACY_INTERPRETATION}
        self.assertEqual(frozen, freeze_predictions(bases, responses, legacy))
        result = dict(selection=frozen["selection"],
                      selection_rationale=analysis.selection_rationale(frozen["selection"], self.cfg))
        text = "\n".join(analysis.selection_report(result))
        self.assertIn("Fit-bank measurements only", text)
        self.assertIn("nomination proxy", text)
        self.assertIn("RSB exclusions", text)
        self.assertIn(str(self.cfg["fisher_information_cap"]), text)

    def test_incomplete_report_still_requests_human_review(self):
        result = dict(simulation_status="fit_incomplete", **analysis.interpretation_metadata(self.cfg),
            population_audit=dict(scope="all neurons"),
            optimizer_rate_diagnostics=dict(scope="rates diagnostic", groups=[]),
            training_safeguard_diagnostics=dict(status="not_declared"),
            numerical_failures={})
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"resolved_config.json").write_text(json.dumps(self.cfg))
            with patch.object(analysis, "analyze", return_value=result), \
                 patch("rstlib.analysis.plot_rnn_response.failure_report", return_value=[]):
                paths = analysis.plot(p, p)
            self.assertTrue(all(f.exists() for f in paths))
            text = (p/"rnn_report.md").read_text()
            self.assertIn("pending joint offline review", text)
            self.assertIn("Registered criterion (27 Sept): not evaluated", text)
            self.assertNotIn("Headline:", text)
            persisted = json.loads((p/"analysis_summary.json").read_text())
            self.assertNotIn("highest_supported_claim", persisted)


if __name__ == "__main__":
    unittest.main()
