"""Prospective epsilon selection, paired fibers, and prediction-bound diagnostics."""
from copy import deepcopy
import unittest

from rstlib.core import rnn_navigation as nav
from tests import test_rnn_navigation as fixtures


class ParetoSelectionTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.NavigationMeasuredPrefixTests()
        fixture.setUp()
        self.records, self.candidates = fixture.records, fixture.candidates
        self.seeds, self.validation = fixture.seeds, fixture.validation
        self.requirements, self.power = fixture.requirements, fixture.power_review
        self.cfg = nav.navigation_config(bootstrap_replicates=300)
        self.anchor, self.realization = "k000_e002", "k001_e001"
        for row in self.records:
            if row["candidate_id"] == self.realization:
                source = next(r for r in self.records if r["candidate_id"] == self.anchor and r["seed"] == row["seed"])
                row["information"] = source["information"]
                row["reach_prefix"] = deepcopy(source["reach_prefix"])
                row["gain_kappa"] = .3

    def freeze(self):
        return nav.freeze_navigation(self.records, self.candidates, self.requirements, self.seeds,
            self.validation, self.cfg, reviewed=True, power_review=self.power)

    def validation_records(self):
        base = [row for row in self.records if row["seed"] == self.seeds[0]]
        return [{**deepcopy(row), "seed": seed} for seed in self.validation for row in base]

    def test_two_stages_and_frozen_response_union(self):
        frozen = self.freeze()
        selection = next(row for row in frozen["selections"] if row["requirement_id"] == "middle")
        self.assertEqual(selection["anchor_candidate_id"], self.anchor)
        self.assertEqual(selection["selected_candidate_id"], self.realization)
        self.assertEqual(selection["fiber"]["comparator_candidate_id"], self.anchor)
        self.assertTrue(frozen["fiber_protocol"]["two_stage_claim_qualified"])
        self.assertTrue(set(selection["fiber"]["member_candidate_ids"]) <= set(frozen["validation_response_candidate_ids"]))
        result = nav.evaluate_navigation(frozen, self.validation_records())
        pair = next(row for row in result["fiber_validation"]["comparisons"] if row["requirement_id"] == "middle")
        self.assertTrue(pair["paired_secondary_supported"])
        self.assertGreater(pair["gain_difference"]["confidence_interval"][0], 0)
        self.assertEqual(pair["beta_difference"]["n_planned"], 24)
        self.assertEqual(result["positive_class"]["successes"], 24)

    def test_front_diversity_counts_anchors_separately_from_realizations(self):
        frozen = self.freeze()
        summaries = {row["candidate_id"]: row for row in frozen["development"]["candidates"]}
        positive = [deepcopy(row) for row in frozen["selections"] if row["predicted_feasible"]]
        # A genuine front design can share a final physical realization within
        # approximate fibers; the first-stage objectives still differ.
        for row in positive:
            row["selected_candidate_id"] = self.realization
        report = nav._first_stage_navigation(positive, summaries)
        self.assertGreaterEqual(report["distinct_anchor_count"], 2)
        self.assertGreaterEqual(report["distinct_measured_objective_count"], 2)
        self.assertEqual(report["distinct_final_realization_count"], 1)
        self.assertTrue(report["anchor_coordinate_differences"])
        # Distinct fiber realizations of a single anchor cannot pass that gate.
        for index, row in enumerate(positive):
            row["anchor_candidate_id"] = self.anchor
            row["selected_candidate_id"] = self.candidates[index]["candidate_id"]
        with self.assertRaisesRegex(ValueError, "distinct first-stage anchors"):
            nav._first_stage_navigation(positive, summaries)
        # Nor can different IDs whose measured objective coordinates coincide.
        positive[1]["anchor_candidate_id"] = self.realization
        with self.assertRaisesRegex(ValueError, "distinct measured first-stage objective"):
            nav._first_stage_navigation(positive, summaries)

    def test_secondary_requires_preservation_against_anchor_too(self):
        comparator = "k002_e000"
        for row in self.records:
            if row["candidate_id"] == comparator:
                source = next(record for record in self.records if record["candidate_id"] == self.anchor and record["seed"] == row["seed"])
                row["information"] = source["information"]
                row["reach_prefix"] = deepcopy(source["reach_prefix"])
                row["gain_kappa"] = .05
        frozen = self.freeze()
        records = self.validation_records()
        for row in records:
            if row["candidate_id"] == self.anchor:
                row["beta"] += .03
        result = nav.evaluate_navigation(frozen, records)
        pair = next(row for row in result["fiber_validation"]["comparisons"] if row["requirement_id"] == "middle")
        self.assertEqual(pair["comparator_candidate_id"], comparator)
        self.assertTrue(pair["beta_equivalent"])
        self.assertTrue(pair["gain_difference"]["improvement"])
        self.assertFalse(pair["selected_vs_anchor"]["beta_equivalent"])
        self.assertFalse(pair["paired_secondary_supported"])

    def test_stability_and_reach_priorities_differ_without_unqualified_means(self):
        self.requirements[0]["minimum_stability"] = 5.
        frozen = self.freeze()
        easy = next(row for row in frozen["selections"] if row["requirement_id"] == "easy")
        self.assertNotEqual(easy["anchor_candidate_id"], easy["reach_first_candidate_id"])
        development = {row["candidate_id"]: row for row in frozen["development"]["candidates"]}
        feasible = easy["selection_candidate_ids"]
        self.assertEqual(easy["anchor_stability_prediction_lower_bound"], max(
            development[key]["metrics"]["stability"]["new_seed_prediction_interval"][0] for key in feasible))
        # A high development mean cannot compensate for a failing prediction bound.
        key = self.anchor
        one = next(row for row in self.records if row["candidate_id"] == key and row["seed"] == 0)
        one["reach_prefix"]["scores"][1]["simultaneous_interval"] = [.49, .50]
        one["reach_prefix"]["scores"][1]["mean"] = .495
        self.cfg["minimum_informative_fibers"] = 0
        with self.assertRaisesRegex(ValueError, "at least two qualified"):
            self.freeze()
        summary = next(row for row in nav.summarize_development(self.records, self.candidates, self.seeds, self.cfg)["candidates"] if row["candidate_id"] == key)
        self.assertGreater(nav._summary_reach_interval(summary, self.requirements[3], "mean_interval")[0], .51)
        self.assertIsNot(nav._summary_requirement(summary, self.requirements[3], relative_slack=.02), True)

    def test_overlap_without_paired_beta_equivalence_is_not_a_fiber(self):
        for row in self.records:
            if row["candidate_id"] == self.realization:
                row["beta"] += .03
        with self.assertRaisesRegex(ValueError, "informative approximate fibers"):
            self.freeze()
        self.cfg["minimum_informative_fibers"] = 0
        frozen = self.freeze()
        self.assertFalse(frozen["fiber_protocol"]["two_stage_claim_qualified"])
        middle = next(row for row in frozen["selections"] if row["requirement_id"] == "middle")
        pair = next(row for row in middle["fiber"]["comparisons"] if row["candidate_id"] == self.realization)
        self.assertTrue(pair["prediction_intervals_overlap"]["reach"])
        self.assertFalse(pair["beta_equivalent"])

    def test_overlapping_predictions_do_not_hide_objective_degradation(self):
        for row in self.records:
            if row["candidate_id"] in (self.anchor, self.realization):
                point = row["reach_prefix"]["scores"][1]
                mean = .65 if row["candidate_id"] == self.anchor else .62
                point.update(mean=mean, simultaneous_interval=[mean-.05, mean+.05])
        self.cfg["minimum_informative_fibers"] = 0
        frozen = self.freeze()
        middle = next(row for row in frozen["selections"] if row["requirement_id"] == "middle")
        pair = next(row for row in middle["fiber"]["comparisons"] if row["candidate_id"] == self.realization)
        self.assertTrue(pair["prediction_intervals_overlap"]["reach"])
        self.assertTrue(pair["beta_equivalent"])
        self.assertIsNot(pair["reach_retained"], True)
        self.assertNotIn(self.realization, middle["fiber"]["member_candidate_ids"])

    def test_response_union_explicitly_keeps_fiber_and_both_epsilon_choices(self):
        frozen = dict(development=dict(candidates=[dict(candidate_id="a", admissible=True)]),
            selections=[dict(predicted_feasible=True, selected_candidate_id="a", anchor_candidate_id="b",
                reach_first_candidate_id="c", fiber=dict(member_candidate_ids=["a", "d"]))],
            comparators=dict(fisher=dict(selected_candidate_id="e")))
        self.assertEqual(nav.validation_response_candidates(frozen), ["a", "b", "c", "d", "e"])

    def test_chart_boundary_can_realize_interior_front_point(self):
        boundary = "k002_e000"
        for row in self.records:
            if row["candidate_id"] == boundary:
                source = next(r for r in self.records if r["candidate_id"] == self.anchor and r["seed"] == row["seed"])
                row["information"] = source["information"]
                row["reach_prefix"] = deepcopy(source["reach_prefix"])
                row["gain_kappa"] = .5
        frozen = self.freeze()
        middle = next(row for row in frozen["selections"] if row["requirement_id"] == "middle")
        self.assertEqual(middle["selected_candidate_id"], boundary)
        self.assertTrue(middle["objective_interior"])
        self.assertFalse(middle["physical_chart_interior"])

    def test_pairwise_missingness_is_accounted_for_and_not_replaced(self):
        frozen = self.freeze()
        records = self.validation_records()
        for row in records:
            if row["candidate_id"] == self.realization and row["seed"] < 103:
                row.update(gain_kappa=None, response_numerical_resolved=False, origin_numerical_resolved=True)
        report = nav.evaluate_navigation(frozen, records)
        pair = next(row for row in report["fiber_validation"]["comparisons"] if row["requirement_id"] == "middle")
        self.assertEqual(pair["gain_difference"]["n_resolved"], 21)
        self.assertEqual(pair["gain_difference"]["n_planned"], 24)
        self.assertIsNone(pair["gain_difference"]["improvement"])
        self.assertEqual(report["positive_class"]["successes"], 24)

    def test_paired_equivalence_uses_within_seed_differences(self):
        for row in self.records:
            if row["candidate_id"] in (self.anchor, self.realization):
                row["beta"] += .02*row["seed"] + (.01 if row["candidate_id"] == self.realization else 0.)
        frozen = self.freeze()
        middle = next(row for row in frozen["selections"] if row["requirement_id"] == "middle")
        pair = next(row for row in middle["fiber"]["comparisons"] if row["candidate_id"] == self.realization)
        self.assertTrue(pair["beta_equivalent"])
        self.assertAlmostEqual(pair["beta_difference"]["mean_confidence_interval"][0], .01)
        self.assertAlmostEqual(pair["beta_difference"]["mean_confidence_interval"][1], .01)

    def test_validation_compares_norms_of_signed_bank_means(self):
        frozen = self.freeze()
        records = self.validation_records()
        for row in records:
            if row["candidate_id"] == self.realization:
                sign = 1 if row["seed"] % 2 else -1
                row["gain_kappa"], row["gain_eta"] = .3*sign, -.2*sign
        result = nav.evaluate_navigation(frozen, records)
        pair = next(row for row in result["fiber_validation"]["comparisons"] if row["requirement_id"] == "middle")
        self.assertLess(pair["gain_difference"]["mean_difference"], 0)
        self.assertIsNot(pair["gain_difference"]["improvement"], True)
        self.assertEqual(result["positive_class"]["successes"], 24)

    def test_loo_reports_extreme_miss_and_does_not_assert_nominal_coverage(self):
        record = next(row for row in self.records if row["candidate_id"] == self.anchor and row["seed"] == 0)
        record["beta"] = .3
        report = nav.development_prediction_coverage(self.records, self.candidates, self.seeds, self.cfg, self.requirements)
        beta = next(row for row in report["candidates"] if row["candidate_id"] == self.anchor and row["metric"] == "beta")
        self.assertEqual(beta["n_planned"], 10)
        self.assertEqual(beta["below_bound"], 1)
        self.assertNotIn("confidence_interval", beta)
        self.assertIn("overlapping folds", report["scope"])


if __name__ == "__main__":
    unittest.main()
