"""Pure prospective-navigation tests; these never train a network."""

from copy import deepcopy
import math
import unittest

import numpy as np

from rstlib.core import rnn_navigation as nav


class NavigationContractTests(unittest.TestCase):
    def setUp(self):
        self.candidates = nav.physical_chart([.5, 1., 2.], [.001, .003, .009])
        self.seeds = list(range(10))
        self.validation = list(range(100, 124))
        self.cfg = nav.navigation_config(bootstrap_replicates=300, minimum_informative_fibers=0)
        # Explicit fictional assumptions for deterministic fixtures, not empirical claims.
        self.power_review = dict(positive_resolved_accuracy=.8, negative_resolved_accuracy=.8,
                                 positive_unknown_fraction=0., negative_unknown_fraction=0.)
        values = [(10, 12, 10), (20, 24, 8), (30, 36, 7),
                  (15, 18, 9), (25, 30, 6), (40, 48, 4),
                  (18, 22, 8.5), (35, 42, 5), (50, 60, 3)]
        self.records = []
        for seed in self.seeds:
            for candidate, (low, high, stability) in zip(self.candidates, values):
                self.records.append(dict(candidate_id=candidate["candidate_id"], seed=seed,
                    beta=.4, information=1/stability, information_source="fitted_truncated_pareto_scalar",
                    task_score=.95, origin_task_score=.96, central_task_score=.95, stationary=True,
                    gain_kappa=.1, gain_eta=-.2, support_valid=True,
                    optimizer_state_complete=True, numerical_resolved=True,
                    horizon=dict(status="interval", lower=low, upper=high)))
        self.requirements = [dict(id="easy", kind="comfortable", minimum_horizon=8, minimum_stability=7),
                             dict(id="edge", kind="near_envelope", minimum_horizon=35, minimum_stability=2.8),
                             dict(id="none", kind="infeasible", minimum_horizon=100, minimum_stability=20),
                             dict(id="middle", kind="interior", minimum_horizon=23, minimum_stability=5.5)]

    def freeze(self):
        return nav.freeze_navigation(self.records, self.candidates, self.requirements,
                                     self.seeds, self.validation, self.cfg, reviewed=True, power_review=self.power_review)

    def validation_records(self):
        base = self.records[:len(self.candidates)]
        return [{**deepcopy(row), "seed": seed} for seed in self.validation for row in base]

    def test_chart_and_budget_and_exact_power(self):
        self.assertEqual(sum(c["interior"] for c in self.candidates), 1)
        self.assertEqual(nav.log_control_coordinates(1, .009), [0., 0.])
        self.assertAlmostEqual(nav.directional_gain(dict(gain_kappa=3, gain_eta=4)), 5)
        budget = nav.planned_training_budget()
        self.assertEqual(budget["total_updates"], 4186896)
        self.assertEqual(budget["development_updates"], 1231440)
        reduced = nav.planned_training_budget(validation_response_candidate_count=5)
        self.assertEqual(reduced["total_updates"], 2650896)
        self.assertEqual(reduced["validation_origin_updates"], 939456)
        self.assertEqual(reduced["validation_response_updates"], 480000)
        power = nav.prospective_power()
        self.assertEqual(power["critical_successes"], 17)
        self.assertAlmostEqual(power["class_power"]["0.8"], .9108287412262636)
        qualification = nav.power_qualification()
        self.assertTrue(qualification["conditionally_qualified"])
        self.assertFalse(qualification["reviewed_with_development"])
        self.assertGreater(qualification["dependence_agnostic_joint_power_bounds"][0], .8)
        combination = next(r for r in power["joint_power"] if
                           r["true_positive_accuracy"] == r["true_negative_accuracy"] == .9)
        self.assertLess(combination["intersection_power_bounds"][0], combination["independence_reference"])
        self.assertLess(combination["independence_reference"], combination["intersection_power_bounds"][1])

    def test_freeze_is_deterministic_explicit_and_immutable(self):
        with self.assertRaisesRegex(ValueError, "explicit development review"):
            nav.freeze_navigation(self.records, self.candidates, self.requirements, self.seeds, self.validation, self.cfg)
        frozen = self.freeze()
        self.assertTrue(nav.validate_freeze(frozen, self.records))
        self.assertEqual(frozen["freeze_sha256"], self.freeze()["freeze_sha256"])
        selections = {s["requirement_id"]: s["selected_candidate_id"] for s in frozen["selections"]}
        self.assertEqual(selections["middle"], "k000_e002")
        self.assertGreaterEqual(len({v for v in selections.values() if v is not None}), 2)
        broken = deepcopy(frozen)
        broken["selections"][0]["selected_candidate_id"] = "k002_e002"
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            nav.validate_freeze(broken)
        records = deepcopy(self.records)
        records[0]["task_score"] = .9
        with self.assertRaisesRegex(ValueError, "does not replay"):
            nav.validate_freeze(frozen, records)

    def test_missing_is_unqualified_not_a_negative_prediction(self):
        with self.assertRaisesRegex(ValueError, "development bank incomplete"):
            nav.summarize_development(self.records[:-1], self.candidates, self.seeds, self.cfg)
        records = deepcopy(self.records)
        missing = "k001_e000"
        for row in records:
            if row["candidate_id"] == missing:
                row.update(beta=None, information=None, task_score=None, origin_task_score=None,
                           stationary=None, gain_kappa=None, gain_eta=None, support_valid=None,
                           optimizer_state_complete=None, numerical_resolved=False,
                           horizon=dict(status="unresolved", lower=None, upper=None))
        frozen = nav.freeze_navigation(records, self.candidates, self.requirements, self.seeds,
                                       self.validation, self.cfg, reviewed=True, power_review=self.power_review)
        negative = next(s for s in frozen["selections"] if not s["predicted_feasible"])
        self.assertIsNone(negative["candidate_predictions"][missing])
        self.assertIn(missing, negative["unqualified_candidate_ids"])
        self.assertNotEqual(negative["negative_candidate_id"], missing)
        self.assertIn("qualified chart", negative["negative_scope"])

    def test_horizon_bounds_do_not_become_midpoints_or_false_failures(self):
        row = deepcopy(self.records[0])
        req = dict(minimum_horizon=11, minimum_stability=1)
        self.assertIsNone(nav.requirement_outcome(row, req, self.cfg))
        req["minimum_horizon"] = 10
        self.assertIs(nav.requirement_outcome(row, req, self.cfg), True)
        req["minimum_horizon"] = 12
        self.assertIs(nav.requirement_outcome(row, req, self.cfg), False)
        row["horizon"] = dict(status="right_censored", lower=12, upper=None)
        self.assertIs(nav.requirement_outcome(row, req, self.cfg), True)
        req["minimum_horizon"] = 20
        self.assertIsNone(nav.requirement_outcome(row, req, self.cfg))
        row["horizon"] = dict(status="left_censored", lower=None, upper=12)
        self.assertIs(nav.requirement_outcome(row, req, self.cfg), False)
        self.assertEqual(nav.horizon_log_bounds(row["horizon"]), [None, math.log(12)])

    def test_observed_violation_resolves_unknown_but_numerical_failure_does_not(self):
        row = deepcopy(self.records[0])
        row.update(information=None, gain_eta=None, numerical_resolved=False,
                   horizon=dict(status="unresolved", lower=None, upper=None))
        req = self.requirements[0]
        self.assertIsNone(nav.requirement_outcome(row, req, self.cfg))
        row["task_score"] = -20
        self.assertIs(nav.requirement_outcome(row, req, self.cfg), False)
        row["information_source"] = "empirical_local_law"
        with self.assertRaisesRegex(ValueError, "declared fitted scalar"):
            nav.requirement_outcome(row, req, self.cfg)

    def test_finite_unqualified_spectral_fit_cannot_certify_attainment_or_failure(self):
        row = deepcopy(self.records[0])
        row.update(numerical_resolved=False, beta=-100, information=1e9)
        self.assertIsNone(nav.requirement_outcome(row, self.requirements[0], self.cfg))
        row.update(task_score=-2)
        self.assertIs(nav.requirement_outcome(row, self.requirements[0], self.cfg), False)
        records = deepcopy(self.records)
        for record in records:
            record.update(numerical_resolved=None)
        summary = nav.summarize_development(records, self.candidates, self.seeds, self.cfg)
        for candidate in summary["candidates"]:
            self.assertIsNone(candidate["admissible"])
            self.assertEqual(candidate["metrics"]["beta"]["mean_interval"], [None, None])
            self.assertEqual(candidate["gain"]["mean_vector_norm_confidence_interval"], [None, None])

    def test_validation_is_all_planned_seeds_and_never_reselects(self):
        frozen = self.freeze()
        records = self.validation_records()
        result = nav.evaluate_navigation(frozen, records)
        self.assertEqual(result["positive_class"]["successes"], 24)
        self.assertEqual(result["negative_class"]["successes"], 24)
        self.assertTrue(result["primary"]["rejected"])
        selected = next(s["selected_candidate_id"] for s in frozen["selections"] if s["requirement_id"] == "middle")
        records = [r for r in records if not (r["seed"] == 100 and r["candidate_id"] == selected)]
        result = nav.evaluate_navigation(frozen, records)
        self.assertEqual(result["positive_class"]["n_planned"], 24)
        self.assertEqual(result["positive_class"]["successes"], 23)
        self.assertEqual(result["positive_class"]["unresolved"], 1)
        self.assertEqual(result["negative_class"]["unresolved"], int(selected == frozen["selections"][2]["negative_candidate_id"]))
        self.assertEqual(result["full_chart_negative_descriptive"]["unresolved"], 1)
        self.assertIsNone(result["seed_results"][0]["positive_class_success"])
        # An unselected point cannot rescue a failed frozen selection.
        records.append({**deepcopy(self.records[0]), "seed": 100, "candidate_id": selected, "task_score": -.1})
        result = nav.evaluate_navigation(frozen, records)
        self.assertEqual(result["positive_class"]["failures"], 1)
        self.assertEqual(result["negative_class"]["successes"], 24)

    def test_iut_requires_both_classes_and_unknowns_are_adverse_only_in_test(self):
        frozen = self.freeze()
        records = self.validation_records()
        # Eight counterexamples at the frozen nearest candidate leave only
        # sixteen successes, below the prospective majority-test boundary.
        nearest = next(s["negative_candidate_id"] for s in frozen["selections"] if not s["predicted_feasible"])
        for row in records:
            if row["seed"] in range(100, 108) and row["candidate_id"] == nearest:
                row["horizon"] = dict(status="right_censored", lower=200, upper=None)
                row["information"] = .01
        result = nav.evaluate_navigation(frozen, records)
        self.assertEqual(result["negative_class"]["successes"], 16)
        self.assertFalse(result["primary"]["rejected"])
        self.assertEqual(result["primary"]["p_value"], result["negative_class"]["conservative_exact_one_sided_p"])
        empty = nav.evaluate_navigation(frozen, [])
        self.assertEqual(empty["positive_class"]["unresolved"], 24)
        self.assertEqual(empty["positive_class"]["failures"], 0)
        self.assertEqual(empty["primary"]["p_value"], 1)

    def test_bootstrap_predictive_variation_is_not_mean_uncertainty(self):
        records = deepcopy(self.records)
        for row in records:
            row["task_score"] = .8+.03*row["seed"]
            row["origin_task_score"] = row["task_score"]
            row["central_task_score"] = row["task_score"]
        summary = nav.summarize_development(records, self.candidates, self.seeds, self.cfg)
        first = summary["candidates"][0]["metrics"]["task"]
        ci, pi = first["mean_confidence_interval"], first["new_seed_prediction_interval"]
        self.assertGreater(pi[1]-pi[0], ci[1]-ci[0])
        for candidate in summary["candidates"]:
            self.assertEqual(candidate["metrics"]["task"], first)
        self.assertEqual(summary["bootstrap"]["unit"], "whole independent development seed, paired across chart")

    def test_gain_is_norm_of_mean_vector_not_mean_of_norm(self):
        records = deepcopy(self.records)
        for row in records:
            row["gain_kappa"] = .2 if row["seed"] < len(self.seeds)/2 else -.2
            row["gain_eta"] = 0.
        summary = nav.summarize_development(records, self.candidates, self.seeds, self.cfg)
        gain = summary["candidates"][0]["gain"]
        self.assertAlmostEqual(gain["norm_of_mean_vector"], 0)
        self.assertLess(gain["mean_vector_norm_confidence_interval"][0], self.cfg["gain_floor"])

    def test_vector_confidence_ball_cannot_certify_cancelled_noisy_gain(self):
        records = deepcopy(self.records)
        rng = np.random.default_rng(587)
        vectors = rng.normal(size=(len(self.seeds), 2))
        vectors -= vectors.mean(axis=0)
        for row in records:
            row["gain_kappa"], row["gain_eta"] = vectors[row["seed"]]
        summary = nav.summarize_development(records, self.candidates, self.seeds, self.cfg)
        gain = summary["candidates"][0]["gain"]
        self.assertAlmostEqual(gain["norm_of_mean_vector"], 0.)
        self.assertGreater(gain["bootstrap_vector_radius"], .04)
        self.assertEqual(gain["mean_vector_norm_confidence_interval"][0], 0.)
        self.assertIsNot(gain["verified"], True)

    def test_comparators_are_scalar_and_measured_crossing_only(self):
        frozen = self.freeze()
        self.assertEqual(frozen["comparators"]["fisher"]["selected_candidate_id"], "k002_e002")
        self.assertIsNone(frozen["comparators"]["lyapunov"]["selected_candidate_id"])
        records = deepcopy(self.records)
        route = [c["candidate_id"] for c in self.candidates[:3]]
        for row in records:
            if row["candidate_id"] in route:
                index = route.index(row["candidate_id"])
                row.update(beta=.6+.4*index, lyapunov_exponent=-.4+.4*index, lyapunov_converged=True)
        summary = nav.summarize_development(records, self.candidates, self.seeds, self.cfg)
        review = dict(candidate_ids=route, orientation=1, beta_equivalence_margin=.1)
        comparators = nav.freeze_comparators(summary, self.candidates, records, self.seeds, self.cfg, review)
        lyap = comparators["lyapunov"]
        self.assertEqual(lyap["status"], "crossing_resolved")
        self.assertAlmostEqual(lyap["crossing_beta"], 1)
        self.assertEqual(lyap["crossing_beta_interval"], [1., 1.])
        self.assertTrue(lyap["interval_inside_beta_one_margin"])
        self.assertEqual(lyap["selected_candidate_id"], route[1])
        wrong_orientation = nav.freeze_comparators(summary, self.candidates, records, self.seeds, self.cfg,
                                                   {**review, "orientation": -1})
        self.assertIsNone(wrong_orientation["lyapunov"]["selected_candidate_id"])
        records[0]["lyapunov_converged"] = False
        unresolved = nav.freeze_comparators(summary, self.candidates, records, self.seeds, self.cfg, review)
        self.assertEqual(unresolved["lyapunov"]["status"], "crossing_measurements_unresolved")
        self.assertIsNone(unresolved["lyapunov"]["selected_candidate_id"])

    def test_prediction_coverage_and_attainment_keep_missing_seed(self):
        frozen = self.freeze()
        records = [r for r in self.validation_records() if r["seed"] != 100]
        result = nav.evaluate_navigation(frozen, records)
        for candidate in result["coordinate_prediction_coverage"]["candidates"]:
            for metric in candidate["metrics"].values():
                self.assertEqual(metric["planned"], 24)
                self.assertEqual(metric["covered"], 23)
                self.assertEqual(metric["unresolved"], 1)
        self.assertEqual(len(result["attainment_table"]["rows"]), 13)
        for row in result["attainment_table"]["rows"]:
            self.assertEqual(row["n_planned"], 24)
            self.assertEqual(row["unresolved"], 1)

    def test_comparator_cap_violation_is_separate_from_reach_stability_task(self):
        frozen = self.freeze()
        records = self.validation_records()
        fisher = frozen["comparators"]["fisher"]["selected_candidate_id"]
        for row in records:
            if row["candidate_id"] == fisher:
                row["beta"] = 1.
        result = nav.evaluate_navigation(frozen, records)
        row = next(r for r in result["attainment_table"]["rows"] if r["selector"] == "fisher" and r["requirement_id"] == "edge")
        self.assertEqual(row["attained"], 0)
        self.assertEqual(row["reach_stability_task_attained"], 24)
        self.assertEqual(row["band_constraints_violated"], 24)
        # Stability-first now chooses a different near-envelope point, so this
        # comparator violation must not contaminate its primary endpoint.
        self.assertEqual(result["positive_class"]["successes"], 24)
        selected = next(s["selected_candidate_id"] for s in frozen["selections"] if s["requirement_id"] == "edge")
        for record in records:
            if record["candidate_id"] == selected:
                record["beta"] = 1.
        self.assertEqual(nav.evaluate_navigation(frozen, records)["positive_class"]["successes"], 0)

    def test_validation_lyapunov_uses_frozen_route_without_reselection_or_primary_gate(self):
        route = [c["candidate_id"] for c in self.candidates[:3]]
        for row in self.records:
            if row["candidate_id"] in route:
                index = route.index(row["candidate_id"])
                row.update(beta=.3+.2*index, lyapunov_exponent=-.4+.4*index, lyapunov_converged=True)
        review = dict(candidate_ids=route, orientation=1, beta_equivalence_margin=.1)
        frozen = nav.freeze_navigation(self.records, self.candidates, self.requirements,
            self.seeds, self.validation, self.cfg, reviewed=True, lyapunov_review=review, power_review=self.power_review)
        records = self.validation_records()
        for row in records:
            if row["candidate_id"] in route:
                row["lyapunov_exponent"] -= .3
        evaluation = nav.evaluate_navigation(frozen, records)
        result = evaluation["validation_lyapunov"]
        self.assertEqual(result["status"], "crossing_resolved")
        self.assertAlmostEqual(result["crossing_beta"], .65)
        self.assertFalse(result["interval_inside_beta_one_margin"])
        self.assertEqual(result["frozen_selected_candidate_id"], route[1])
        self.assertNotIn("selected_candidate_id", result)
        self.assertEqual(result["planned_route_measurements"], 24*3)
        self.assertEqual(evaluation["positive_class"]["successes"], 24)
        records[0]["lyapunov_converged"] = None
        evaluation = nav.evaluate_navigation(frozen, records)
        self.assertEqual(evaluation["validation_lyapunov"]["status"], "crossing_measurements_unresolved")
        self.assertEqual(evaluation["positive_class"]["successes"], 24)

    def test_coordinate_errors_are_interval_sets_and_keep_unknown_seed(self):
        frozen = self.freeze()
        records = [r for r in self.validation_records() if r["seed"] != 100]
        evaluation = nav.evaluate_navigation(frozen, records)
        rows = evaluation["coordinate_prediction_errors"]["rows"]
        self.assertEqual(len(rows), 24*9)
        missing = next(r for r in rows if r["seed"] == 100)
        self.assertTrue(all(bounds == [None, None] for bounds in missing["observed_minus_frozen_mean_interval"].values()))
        known = next(r for r in rows if r["seed"] == 101)
        errors = known["observed_minus_frozen_mean_interval"]
        self.assertLess(errors["reach"][0], 0)
        self.assertGreater(errors["reach"][1], 0)
        self.assertEqual(errors["stability"], [0., 0.])

    def test_gain_is_verified_across_the_bank_not_passed_per_network(self):
        frozen = self.freeze()
        records = self.validation_records()
        for row in records:
            row["gain_kappa"] = -.03 if row["seed"] < 104 else .2
            row["gain_eta"] = 0.
        result = nav.evaluate_navigation(frozen, records)
        self.assertEqual(result["positive_class"]["successes"], 24)
        self.assertTrue(result["validation_bank_gain"]["all_positive_selection_gains_verified"])
        self.assertTrue(result["validation_bank_gain"]["required_for_dynamical_requirements_claim"])
        self.assertFalse(result["validation_bank_gain"]["primary_accuracy_test_component"])
        for row in records:
            row.update(gain_kappa=0., gain_eta=0.)
        result = nav.evaluate_navigation(frozen, records)
        self.assertTrue(result["primary"]["rejected"])
        self.assertFalse(result["validation_bank_gain"]["all_positive_selection_gains_verified"])

    def test_unavailable_response_does_not_erase_observed_origin_endpoint(self):
        frozen = self.freeze()
        records = self.validation_records()
        selected = next(s["selected_candidate_id"] for s in frozen["selections"] if s["predicted_feasible"])
        for row in records:
            if row["candidate_id"] == selected and row["seed"] == 100:
                row.update(origin_numerical_resolved=True, numerical_resolved=False,
                           response_numerical_resolved=False, gain_kappa=None, gain_eta=None,
                           central_task_score=None)
        result = nav.evaluate_navigation(frozen, records)
        self.assertEqual(result["positive_class"]["successes"], 24)
        bank = next(r for r in result["validation_bank_gain"]["candidates"] if r["candidate_id"] == selected)
        self.assertEqual(bank["n_planned"], 24)
        self.assertEqual(bank["n_resolved"], 23)
        self.assertTrue(bank["verified"])
        self.assertEqual(bank["task_retention"]["unresolved"], 1)
        self.assertTrue(result["validation_bank_gain"]["all_positive_selection_gains_verified"])

    def test_response_task_retention_is_separate_from_origin_accuracy(self):
        frozen = self.freeze()
        records = self.validation_records()
        for row in records:
            row["central_task_score"] = -5.
        result = nav.evaluate_navigation(frozen, records)
        self.assertEqual(result["positive_class"]["successes"], 24)
        self.assertTrue(all(r["task_retention"]["violated"] == 24 for r in result["validation_bank_gain"]["candidates"]))

    def test_development_retention_loss_is_not_a_hidden_selection_filter(self):
        baseline = self.freeze()
        for row in self.records:
            if row["seed"] == self.seeds[0]:
                row["central_task_score"] = -5.
        frozen = self.freeze()
        self.assertEqual(frozen["selections"], baseline["selections"])
        self.assertEqual(frozen["comparators"], baseline["comparators"])
        for candidate in frozen["development"]["candidates"]:
            self.assertTrue(candidate["admissible"])
            self.assertTrue(candidate["common_measurement_qualified"])
            self.assertEqual(candidate["response_task_retention"]["violated"], 1)
            self.assertEqual(candidate["response_task_retention"]["n_planned"], len(self.seeds))

    def test_full_chart_counterexample_is_descriptive_not_a_primary_witness(self):
        frozen = self.freeze()
        records = self.validation_records()
        nearest = next(s["negative_candidate_id"] for s in frozen["selections"] if not s["predicted_feasible"])
        self.assertNotEqual(nearest, "k000_e000")
        for row in records:
            if row["candidate_id"] == "k000_e000":
                row.update(horizon=dict(status="right_censored", lower=200, upper=None), information=.01)
        result = nav.evaluate_navigation(frozen, records)
        self.assertEqual(result["negative_class"]["successes"], 24)
        self.assertEqual(result["full_chart_negative_descriptive"]["counterexample_observed"], 24)
        self.assertTrue(result["primary"]["rejected"])

    def test_negative_candidate_uses_shortfall_and_id_tie_break(self):
        for row in self.records:
            if row["candidate_id"] == "k000_e000":
                row.update(horizon=dict(status="interval", lower=18, upper=22), information=1/8.5)
        frozen = self.freeze()
        negative = next(s for s in frozen["selections"] if not s["predicted_feasible"])
        self.assertEqual(negative["negative_candidate_id"], "k000_e000")
        self.assertAlmostEqual(negative["negative_selection_cost"],
                               (1-math.log(18)/math.log(100))**2+(1-8.5/20)**2)

    def test_positive_margin_is_relative_to_prediction_bound_and_reviewed(self):
        frozen = self.freeze()
        for selection in frozen["selections"]:
            if selection["predicted_feasible"]:
                slack = selection["selected_prediction_relative_slack"]
                self.assertGreaterEqual(slack["reach"], .02)
                self.assertGreaterEqual(slack["stability"], .02)
        self.assertTrue(frozen["power_qualification"]["reviewed_with_development"])
        # A pair on the old mean/front boundary cannot pass without a fresh-seed
        # predictive margin, even though its mean coordinates attain the pair.
        self.requirements[1]["minimum_horizon"] = 40
        with self.assertRaisesRegex(ValueError, "at least two qualified"):
            self.freeze()

    def test_response_subset_is_prospective_union_and_power_is_conditional(self):
        fixture = dict(development=dict(candidates=[dict(candidate_id="a", admissible=True),
                                                    dict(candidate_id="b", admissible=False)]),
                       selections=[dict(predicted_feasible=True, selected_candidate_id="a")],
                       comparators=dict(fisher=dict(selected_candidate_id="b"), lyapunov=dict(selected_candidate_id=None)))
        self.assertEqual(nav.validation_response_candidates(fixture), ["a", "b"])
        with self.assertRaisesRegex(ValueError, "invalid navigation protocol"):
            nav.navigation_config(positive_accuracy_threshold=.75)
        low_power = nav.navigation_config(planning_positive_accuracy=.7, planning_negative_accuracy=.7, minimum_informative_fibers=0)
        self.assertFalse(nav.power_qualification(low_power)["conditionally_qualified"])
        with self.assertRaisesRegex(ValueError, "joint-power requirement"):
            nav.freeze_navigation(self.records, self.candidates, self.requirements,
                                  self.seeds, self.validation, low_power, reviewed=True,
                                  power_review={**self.power_review, "positive_resolved_accuracy": .7, "negative_resolved_accuracy": .7})

    def test_selective_response_bank_keeps_origin_only_negative_endpoint_complete(self):
        # The closest negative point can be excluded by the development gain
        # floor. It still gets an origin measurement, not five validation kicks.
        for row in self.records:
            if row["candidate_id"] == "k000_e000":
                row.update(gain_kappa=0., gain_eta=0., information=1/8.5,
                           horizon=dict(status="interval", lower=18, upper=22))
        frozen = self.freeze()
        nearest = next(s["negative_candidate_id"] for s in frozen["selections"] if not s["predicted_feasible"])
        self.assertEqual(nearest, "k000_e000")
        self.assertNotIn(nearest, frozen["validation_response_candidate_ids"])
        records = self.validation_records()
        for row in records:
            if row["candidate_id"] not in frozen["validation_response_candidate_ids"]:
                for field in ("gain_kappa", "gain_eta", "central_task_score"):
                    row.pop(field, None)
                row.update(response_planned=False, response_numerical_resolved=None,
                           response_status="not_planned_by_frozen_union")
        result = nav.evaluate_navigation(frozen, records)
        self.assertEqual(result["positive_class"]["successes"], 24)
        self.assertEqual(result["negative_class"]["successes"], 24)
        self.assertEqual(result["full_chart_negative_descriptive"]["excluded"], 24)
        gain = result["validation_bank_gain"]
        self.assertNotIn(nearest, [r["candidate_id"] for r in gain["candidates"]])
        self.assertTrue(gain["all_positive_selection_gains_verified"])

    def test_conditional_origin_mask_is_joint_and_keeps_censoring_and_violations(self):
        key = self.candidates[0]["candidate_id"]
        rows = [r for r in self.records if r["candidate_id"] == key]
        rows[0].update(information=None, numerical_resolved=False,
                       horizon=dict(status="exact", lower=10000, upper=10000))
        summary = nav.summarize_development(self.records, self.candidates, self.seeds, self.cfg)["candidates"][0]
        self.assertTrue(summary["origin_resolution"]["usable"])
        self.assertEqual(summary["origin_resolution"]["unresolved_seed_ids"], [0])
        self.assertEqual(summary["metrics"]["reach"]["n_resolved"], 9)
        self.assertEqual(summary["metrics"]["reach"]["mean_interval"], [math.log(10), math.log(12)])
        self.assertTrue(summary["admissible"])
        # An observed censored horizon remains a measurement, not a missing row.
        rows[1]["horizon"] = dict(status="right_censored", lower=12, upper=None)
        summary = nav.summarize_development(self.records, self.candidates, self.seeds, self.cfg)["candidates"][0]
        self.assertEqual(summary["metrics"]["reach"]["n_resolved"], 9)
        self.assertIsNone(summary["metrics"]["reach"]["mean_interval"][1])
        # A known violation in the partially missing row still disqualifies it.
        rows[0]["task_score"] = -3.
        summary = nav.summarize_development(self.records, self.candidates, self.seeds, self.cfg)["candidates"][0]
        self.assertTrue(summary["known_origin_violation"])
        self.assertFalse(summary["origin_qualified"])

    def test_conditional_bootstrap_uses_original_shared_seed_indices(self):
        bounds = [[float(value), float(value)] for value in (1, 10, 100, 1000)]
        indices = np.asarray([[0, 1, 1, 2], [1, 2, 3, 3]])
        predictive = np.asarray([0, 1, 2, 3])
        a = nav._summary_bounds(bounds, indices, predictive, .95, [False, True, True, True])
        b = nav._summary_bounds(bounds, indices, predictive, .95, [True, False, True, True])
        # Identical seed draws, candidate-specific missing weights: the first
        # replicate contains seed 1 twice, not a compacted-array replacement.
        self.assertEqual(a["mean_confidence_interval"], [40., 527.5])
        self.assertEqual(b["mean_confidence_interval"], [50.5, 700.])
        self.assertEqual(a["new_seed_prediction_interval"], [10., 1000.])
        self.assertEqual(b["new_seed_prediction_interval"], [1., 1000.])

    def test_bank_gain_requires_22_of_24_joint_vectors_and_reports_conditional_scope(self):
        frozen = self.freeze()
        selected = next(s["selected_candidate_id"] for s in frozen["selections"] if s["predicted_feasible"])
        records = self.validation_records()
        for row in records:
            if row["candidate_id"] == selected and row["seed"] < 102:
                row.update(gain_eta=None)
        result = nav.evaluate_navigation(frozen, records)
        gain = next(r for r in result["validation_bank_gain"]["candidates"] if r["candidate_id"] == selected)
        self.assertEqual(gain["n_resolved"], 22)
        self.assertEqual(gain["n_planned"], 24)
        self.assertEqual(gain["unresolved_seed_ids"], [100, 101])
        self.assertTrue(gain["verified"])
        self.assertIn("conditional", gain["estimation_scope"])
        next(r for r in records if r["candidate_id"] == selected and r["seed"] == 102)["gain_kappa"] = None
        gain = next(r for r in nav.evaluate_navigation(frozen, records)["validation_bank_gain"]["candidates"] if r["candidate_id"] == selected)
        self.assertEqual(gain["n_resolved"], 21)
        self.assertFalse(gain["usable"])
        self.assertIsNone(gain["verified"])

    def test_complete_positive_banks_are_an_explicit_selection_domain(self):
        baseline = self.freeze()
        before = next(s for s in baseline["selections"] if s["requirement_id"] == "easy")
        row = next(r for r in self.records if r["candidate_id"] == before["selected_candidate_id"] and r["seed"] == 0)
        row.update(gain_eta=None, response_numerical_resolved=False, origin_numerical_resolved=True)
        frozen = self.freeze()
        after = next(s for s in frozen["selections"] if s["requirement_id"] == "easy")
        self.assertNotEqual(after["selected_candidate_id"], before["selected_candidate_id"])
        self.assertIn(before["selected_candidate_id"], after["qualified_candidate_ids"])
        self.assertTrue(after["selected_bank_fully_resolved"])
        self.assertNotIn(before["selected_candidate_id"], after["selection_candidate_ids"])
        self.assertEqual(after["selection_domain"], "fully_resolved_qualified_banks")
        self.assertLess(after["anchor_stability_prediction_lower_bound"], before["anchor_stability_prediction_lower_bound"])

    def test_unqualified_negative_chart_witnesses_are_visible(self):
        key = "k001_e000"
        for row in self.records:
            if row["candidate_id"] == key:
                row.update(horizon=dict(status="right_censored", lower=200, upper=None), information=.01)
                if row["seed"] < 2:
                    row.update(numerical_resolved=False)
        frozen = self.freeze()
        negative = next(s for s in frozen["selections"] if not s["predicted_feasible"])
        self.assertIsNone(negative["candidate_predictions"][key])
        self.assertIn(key, negative["unqualified_candidate_ids"])
        evidence = [r for r in frozen["development_negative_chart"]["rows"] if r["candidate_id"] == key]
        self.assertEqual(sum(r["reach_stability_attained"] is True for r in evidence), 8)
        self.assertTrue(all(r["development_qualified"] is False for r in evidence))
        records = self.validation_records()
        for row in records:
            if row["candidate_id"] == key:
                row.update(numerical_resolved=True)
        result = nav.evaluate_navigation(frozen, records)
        self.assertEqual(result["negative_class"]["successes"], 24)
        self.assertEqual(result["full_chart_negative_descriptive"]["counterexample_observed"], 24)
        evidence = [r for r in result["full_chart_negative_descriptive"]["rows"] if r["candidate_id"] == key]
        self.assertTrue(all(r["reach_stability_attained"] is True for r in evidence))

    def test_negative_domain_does_not_exclude_a_witness_by_upper_beta_margin(self):
        frozen = self.freeze()
        nearest = next(s["negative_candidate_id"] for s in frozen["selections"] if not s["predicted_feasible"])
        records = self.validation_records()
        for row in records:
            if row["candidate_id"] == nearest:
                row.update(beta=1.1, information=.01,
                           horizon=dict(status="right_censored", lower=200, upper=None))
        result = nav.evaluate_navigation(frozen, records)
        self.assertEqual(result["negative_class"]["failures"], 24)
        for row in self.records:
            if row["candidate_id"] == "k001_e000":
                row.update(beta=1.1, information=.01,
                           horizon=dict(status="right_censored", lower=200, upper=None))
        with self.assertRaisesRegex(ValueError, "known exclusion for every qualified"):
            self.freeze()

    def test_missingness_review_deduplicates_controls_and_counts_unknowns_before_power(self):
        frozen = self.freeze()
        selections, requirements = deepcopy(frozen["selections"]), deepcopy(self.requirements)
        easy = next(s for s in selections if s["requirement_id"] == "easy")
        next(s for s in selections if s["requirement_id"] == "edge")["selected_candidate_id"] = easy["selected_candidate_id"]
        next(r for r in requirements if r["id"] == "edge").update(minimum_horizon=8, minimum_stability=7)
        for row in self.records:
            if row["candidate_id"] == easy["selected_candidate_id"] and row["seed"] == 0:
                row.update(numerical_resolved=False, horizon=dict(status="unresolved", lower=None, upper=None))
        review = dict(positive_resolved_accuracy=.9, negative_resolved_accuracy=.9,
                      positive_unknown_fraction=.1, negative_unknown_fraction=0., unknown_budget_reviewed=True)
        result = nav.review_missingness(self.records, self.candidates, requirements, selections, self.seeds, self.cfg, review)
        self.assertEqual(result["unique_positive_control_count"], 2)
        self.assertAlmostEqual(result["positive_conservative_union_unknown_fraction"], .1)
        self.assertAlmostEqual(result["classes"]["positive"]["paired_observed_unknown_fraction"], .1)
        self.assertAlmostEqual(result["classes"]["positive"]["net_planning_accuracy"], .81)
        self.assertAlmostEqual(result["classes"]["positive"]["expected_unknowns_under_review"], 2.4)
        self.assertTrue(result["expected_unknown_threshold_exceeded"])
        with self.assertRaisesRegex(ValueError, "below the conservative empirical rate"):
            nav.review_missingness(self.records, self.candidates, requirements, selections, self.seeds,
                                   self.cfg, {**review, "positive_unknown_fraction": .01})
        with self.assertRaisesRegex(ValueError, "explicit power_review.unknown_budget_reviewed"):
            nav.review_missingness(self.records, self.candidates, requirements, selections, self.seeds,
                                   self.cfg, {**review, "unknown_budget_reviewed": False})

    def test_prefreeze_sample_size_and_explicit_power_review_are_frozen(self):
        with self.assertRaisesRegex(ValueError, "explicit power_review"):
            nav.freeze_navigation(self.records, self.candidates, self.requirements, self.seeds,
                                  self.validation, self.cfg, reviewed=True)
        cfg = nav.navigation_config(**{**self.cfg, "validation_seed_count": 32})
        review = dict(positive_resolved_accuracy=.9, negative_resolved_accuracy=.9,
                      positive_unknown_fraction=.1, negative_unknown_fraction=.1, unknown_budget_reviewed=True)
        frozen = nav.freeze_navigation(self.records, self.candidates, self.requirements, self.seeds,
                                      list(range(100, 132)), cfg, reviewed=True, power_review=review)
        self.assertEqual(nav.prospective_power(32)["critical_successes"], 22)
        self.assertEqual(frozen["power_qualification"]["positive_critical_successes"], 22)
        self.assertAlmostEqual(frozen["power_qualification"]["assumed_positive_class_accuracy"], .81)
        self.assertTrue(nav.validate_freeze(frozen, self.records))
        self.assertEqual(frozen["missingness_review"]["classes"]["positive"]["expected_unknowns_under_review"], 3.2)
        self.assertEqual(nav.evaluate_navigation(frozen, [])["positive_class"]["n_planned"], 32)

    def test_power_review_uses_net_accuracy_and_handles_boundary_assumptions(self):
        review = dict(positive_resolved_accuracy=.8, negative_resolved_accuracy=.8,
                      positive_unknown_fraction=.1, negative_unknown_fraction=.1, unknown_budget_reviewed=True)
        with self.assertRaisesRegex(ValueError, "net prospective class accuracies after unknowns"):
            nav.freeze_navigation(self.records, self.candidates, self.requirements, self.seeds,
                                  self.validation, self.cfg, reviewed=True, power_review=review)
        # Perfect prospective accuracy is a mathematical assumption, never an
        # inference from the noiseless fixture. Its power must be well-defined.
        perfect = nav.freeze_navigation(self.records, self.candidates, self.requirements, self.seeds,
            self.validation, self.cfg, reviewed=True,
            power_review={**self.power_review, "positive_resolved_accuracy": 1., "negative_resolved_accuracy": 1.})
        self.assertEqual(perfect["power_qualification"]["dependence_agnostic_joint_power_bounds"], [1., 1.])
        self.assertEqual(nav.prospective_power(32, true_accuracies=[1.])["class_power"]["1.0"], 1.)


class NavigationMeasuredPrefixTests(unittest.TestCase):
    def setUp(self):
        fixture = NavigationContractTests()
        fixture.setUp()
        self.candidates, self.records = fixture.candidates, fixture.records
        self.seeds, self.validation = fixture.seeds, fixture.validation
        self.requirements, self.cfg, self.power_review = fixture.requirements, fixture.cfg, fixture.power_review
        means = [[.60, .20, .10, .0], [.65, .40, .20, .0], [.70, .65, .30, .0],
                 [.62, .30, .20, .0], [.68, .60, .30, .0], [.75, .70, .54, .0],
                 [.64, .40, .30, .0], [.72, .68, .52, .0], [.80, .75, .53, .0]]
        for index, row in enumerate(self.records):
            row["reach_prefix"] = dict(threshold=.5, scores=[dict(tau=tau, mean=mean,
                simultaneous_interval=[mean-.005, mean+.005]) for tau, mean in zip([8, 23, 35, 100], means[index%9])])
            # The requested-prefix endpoint must survive an unresolved maximum.
            row["horizon"] = dict(status="unresolved", lower=None, upper=None)

    def freeze(self):
        return nav.freeze_navigation(self.records, self.candidates, self.requirements,
            self.seeds, self.validation, self.cfg, reviewed=True, power_review=self.power_review)

    def test_short_prefix_survives_unresolved_later_scores(self):
        row = deepcopy(self.records[4])
        row["reach_prefix"]["scores"][2]["simultaneous_interval"] = [.4, .6]
        self.assertIs(nav.requirement_outcome(row, self.requirements[3], self.cfg), True)
        self.assertIs(nav.requirement_outcome(row, self.requirements[1], self.cfg), None)
        row["reach_prefix"]["scores"][0]["simultaneous_interval"] = [.1, .2]
        self.assertIs(nav.requirement_outcome(row, self.requirements[1], self.cfg), False)

    def test_exact_measured_grid_required_without_interpolation(self):
        with self.assertRaisesRegex(ValueError, "measured prefix grid point"):
            nav.requirement_outcome(self.records[0], dict(minimum_horizon=9, minimum_stability=1), self.cfg)
        reqs = deepcopy(self.requirements)
        reqs[0]["minimum_horizon"] = 9
        with self.assertRaisesRegex(ValueError, "measured prefix grid point"):
            nav.freeze_navigation(self.records, self.candidates, reqs, self.seeds, self.validation,
                self.cfg, reviewed=True, power_review=self.power_review)

    def test_measurement_resolution_does_not_require_a_maximum_horizon(self):
        summary = nav.summarize_development(self.records, self.candidates, self.seeds, self.cfg)
        self.assertEqual(summary["reach_endpoint"], "measured_prefix_score")
        self.assertEqual(summary["measured_prefix_grid"], [8, 23, 35, 100])
        self.assertTrue(all(row["origin_resolution"]["fully_resolved"] for row in summary["candidates"]))
        self.assertEqual(summary["candidates"][4]["reach_prefix"]["scores"][1]["new_seed_prediction_interval"], [.595, .605])

    def test_legacy_and_new_measurements_cannot_be_mixed(self):
        self.records[0].pop("reach_prefix")
        self.records[0]["horizon"] = dict(status="right_censored", lower=8, upper=None)
        with self.assertRaisesRegex(ValueError, "cannot mix legacy"):
            nav.summarize_development(self.records, self.candidates, self.seeds, self.cfg)
        self.records[0]["numerical_resolved"] = False
        with self.assertRaisesRegex(ValueError, "cannot mix legacy"):
            nav.summarize_development(self.records, self.candidates, self.seeds, self.cfg)
        self.records[0]["horizon"] = dict(status="unresolved", lower=None, upper=None)
        # Genuine unavailable observations remain in the planned denominator.
        summary = nav.summarize_development(self.records, self.candidates, self.seeds, self.cfg)
        self.assertEqual(summary["candidates"][0]["origin_resolution"]["n_unresolved"], 1)

    def test_score_margin_and_reach_only_ties_are_fixed(self):
        frozen = self.freeze()
        self.assertTrue(nav.validate_freeze(frozen, self.records))
        self.assertIn(">=.51", frozen["reach_margin_definition"])
        self.assertEqual(frozen["comparators"]["reach"]["attained_prefix"], 35)
        # Three candidates reach the same grid prefix: candidate ID, not the
        # better stability, response or an extrapolated horizon, settles the tie.
        self.assertEqual(frozen["comparators"]["reach"]["selected_candidate_id"], "k001_e002")
        selected = next(row for row in frozen["selections"] if row["requirement_id"] == "middle")
        self.assertEqual(selected["selected_candidate_id"], "k000_e002")
        summary = frozen["development"]["candidates"][4]
        modified = deepcopy(summary)
        modified["reach_prefix"]["scores"][1]["new_seed_prediction_interval"] = [.509, .7]
        self.assertIsNone(nav._summary_requirement(modified, self.requirements[3], relative_slack=.02))
        modified["reach_prefix"]["scores"][1]["new_seed_prediction_interval"] = [.51, .7]
        self.assertIs(nav._summary_requirement(modified, self.requirements[3], relative_slack=.02), True)

    def test_four_way_breakdown_preserves_absolute_primary(self):
        frozen = self.freeze()
        records = [{**deepcopy(row), "seed": seed} for seed in self.validation for row in self.records[:9]]
        selected = next(row["selected_candidate_id"] for row in frozen["selections"] if row["requirement_id"] == "middle")
        for row in records:
            if row["seed"] == 100 and row["candidate_id"] == selected:
                row["reach_prefix"]["scores"][1]["simultaneous_interval"] = [.1, .2]
            if row["seed"] == 101:
                row["task_score"] = -.1
            if row["seed"] == 102 and row["candidate_id"] == selected:
                row["reach_prefix"]["scores"][1]["simultaneous_interval"] = [.4, .6]
        result = nav.evaluate_navigation(frozen, records)
        counts = next(row["counts"] for row in result["selection_diagnostics"]["requirements"] if row["requirement_id"] == "middle")
        self.assertEqual(counts, dict(selection_attains=21, another_attains_selection_misses=1, no_point_attains=1, unresolved=1))
        self.assertEqual(result["positive_class"]["successes"], 21)
        self.assertEqual(result["positive_class"]["failures"], 2)
        self.assertEqual(result["positive_class"]["unresolved"], 1)

    def test_validation_cannot_change_the_frozen_measurement_convention(self):
        frozen = self.freeze()
        records = [{**deepcopy(row), "seed": seed} for seed in self.validation for row in self.records[:9]]
        records[0].pop("reach_prefix")
        records[0]["horizon"] = dict(status="right_censored", lower=10000, upper=None)
        with self.assertRaisesRegex(ValueError, "cannot substitute legacy"):
            nav.evaluate_navigation(frozen, records)

    def test_untrusted_legacy_failure_cannot_supply_negative_primary_evidence(self):
        frozen = self.freeze()
        records = [{**deepcopy(row), "seed": seed} for seed in self.validation for row in self.records[:9]]
        nearest = next(row["negative_candidate_id"] for row in frozen["selections"] if not row["predicted_feasible"])
        row = next(row for row in records if row["seed"] == 100 and row["candidate_id"] == nearest)
        row.pop("reach_prefix")
        row.update(numerical_resolved=False, horizon=dict(status="left_censored", lower=None, upper=8))
        # Without a schema guard, the old reach failure would resolve the new
        # negative endpoint as success despite the unavailable prefix data.
        with self.assertRaisesRegex(ValueError, "cannot substitute legacy"):
            nav.evaluate_navigation(frozen, records)
        row["horizon"] = dict(status="unresolved", lower=None, upper=None)
        result = nav.evaluate_navigation(frozen, records)
        self.assertIsNone(result["seed_results"][0]["negative_class_success"])
        self.assertEqual(result["negative_class"]["unresolved"], 1)


if __name__ == "__main__":
    unittest.main()
