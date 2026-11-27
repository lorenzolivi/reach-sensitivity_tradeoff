import copy
import json
import math
import unittest

import numpy as np

from diagnostics.navigation_local_exchange import analyze, horizon_summary
from rstlib.core.measurement import truncated_pareto_fisher


WINDOW = (10., 120000.)
TAUS = np.geomspace(10., 1000., 10)


def record(cid, kappa, eta, seed, beta, *, canonical=False, logh=None, factors=None, taus=TAUS):
    logh = 2.4/beta if logh is None else logh
    factors = np.ones(8) if factors is None else np.asarray(factors)
    scores = .5+.1*(logh*factors[:, None]-np.log(taus)[None, :])
    return dict(candidate_id=cid, kappa_act=kappa, eta_G=eta, seed=seed,
                beta_diagnostic=beta,
                information_diagnostic=(truncated_pareto_fisher(beta, *WINDOW) if canonical else 1/beta**2),
                status="complete", numerical_resolved=True,
                reach_precision=dict(taus=list(taus), threshold=.5, replicate_scores=scores.tolist()))


def pair(*, canonical=False, factors=None, seeds=(10, 20, 30, 40)):
    rows = []
    for s, seed in enumerate(seeds):
        for cid, eta, beta in (("a", .003, .7), ("b", .009, .5)):
            rows.append(record(cid, .0025, eta, seed, beta*(1+.01*s), canonical=canonical, factors=factors))
    return rows


class NavigationLocalExchangeTests(unittest.TestCase):
    def test_later_response_failure_preserves_completed_origin_measurements(self):
        baseline = pair()
        failed = copy.deepcopy(baseline)
        for row in failed:
            row.update(status="numerical_failure", numerical_resolved=False,
                       origin_numerical_resolved=True, kernel_numerical_resolved=True)
        self.assertEqual(analyze(baseline, ["a", "b"], WINDOW, replicates=80),
                         analyze(failed, ["a", "b"], WINDOW, replicates=80))

    def test_failed_reach_cannot_reuse_stale_scores_or_erase_the_spectrum(self):
        rows = pair()
        for row in rows:
            if row["candidate_id"] == "b":
                row["kernel_numerical_resolved"] = False
        result = analyze(rows, ["a", "b"], WINDOW, replicates=80)
        control = next(r for r in result["controls"] if r["control_id"] == "b")
        self.assertEqual((control["n_spectrum"], control["n_reach"]), (4, 0))
        self.assertEqual(result["contrasts"][0]["nested_exchange_lower"], "-inf")
        self.assertEqual(result["contrasts"][0]["nested_exchange_upper"], "inf")

    def test_explicit_origin_failure_overrides_legacy_flag_without_erasing_valid_reach(self):
        rows = pair()
        for row in rows:
            if row["candidate_id"] == "b":
                row.update(origin_numerical_resolved=False, kernel_numerical_resolved=True)
        result = analyze(rows, ["a", "b"], WINDOW, replicates=80)
        control = next(r for r in result["controls"] if r["control_id"] == "b")
        self.assertEqual((control["n_spectrum"], control["n_reach"]), (0, 4))
        self.assertIsNone(control["median_log_stability"])
        self.assertEqual(result["contrasts"][0]["nested_exchange_lower"], "-inf")

    def test_exact_unbounded_proxy_has_minus_half_and_finite_window_has_exact_own_reference(self):
        unbounded = analyze(pair(), ["a", "b"], WINDOW, replicates=80, seed=9)["contrasts"][0]
        self.assertAlmostEqual(unbounded["point_exchange"], -.5)
        self.assertAlmostEqual(unbounded["point_r_H"], 1.)
        self.assertAlmostEqual(unbounded["point_gamma_c"], 2.)
        finite = analyze(pair(canonical=True), ["a", "b"], WINDOW, replicates=80, seed=9)["contrasts"][0]
        self.assertAlmostEqual(finite["point_exchange"], finite["point_model_reference"])
        self.assertAlmostEqual(finite["point_r_H"], 1.)
        self.assertNotAlmostEqual(finite["point_gamma_c"], 2.)
        self.assertAlmostEqual(finite["point_exchange"], -1/finite["point_gamma_c"])
        self.assertFalse(finite["denominator_interval_contains_zero"])
        self.assertAlmostEqual(finite["allpairs_model_reference"], finite["point_model_reference"])
        self.assertAlmostEqual(finite["allpairs_gamma_c"], finite["point_gamma_c"])
        self.assertAlmostEqual(finite["nested_proxy_residual_lower"], 0., places=12)
        self.assertAlmostEqual(finite["nested_proxy_residual_upper"], 0., places=12)

    def test_shared_stream_draws_preserve_exact_covariance(self):
        # Stream error multiplies log H identically at both controls. It must
        # cancel from the paired log(log H) difference under joint resampling.
        factors = np.linspace(.8, 1.2, 8)
        result = analyze(pair(factors=factors), ["a", "b"], WINDOW, replicates=200, seed=7)
        row = result["contrasts"][0]
        self.assertAlmostEqual(row["nested_exchange_lower"], -.5, places=12)
        self.assertAlmostEqual(row["nested_exchange_upper"], -.5, places=12)
        self.assertEqual(row["nested_point_resolved_fraction"], 1.)

    def test_censored_resamples_are_kept_as_bounds_not_dropped(self):
        rows = []
        for seed in (10, 20, 30):
            rows.append(record("a", .0025, .003, seed, .7, logh=4.))
            # Mean is just below the ceiling, but many stream resamples cross.
            rows.append(record("b", .0025, .009, seed, .5, logh=6.8,
                               factors=[.8, .8, .8, .8, 1.2, 1.2, 1.2, 1.2]))
        result = analyze(rows, ["a", "b"], WINDOW, replicates=400, seed=5)
        row = result["contrasts"][0]
        self.assertEqual(row["n_complete_pairs"], 3)
        self.assertEqual(row["nested_exchange_lower"], "-inf")
        self.assertEqual(row["nested_exchange_status"], "unbounded")
        self.assertGreater(row["nested_censored_fraction"], .1)
        self.assertLess(row["nested_point_resolved_fraction"], 1.)
        self.assertIsInstance(row["restricted_exchange_lower"], float)
        self.assertIsInstance(row["restricted_exchange_upper"], float)
        json.dumps(result, allow_nan=False)

    def test_both_mean_curves_censored_restricted_plateau_is_only_secondary(self):
        rows = [record(cid, .0025, eta, seed, beta, logh=9.)
                for seed in (10, 20, 30)
                for cid, eta, beta in (("a", .003, .7), ("b", .009, .5))]
        row = analyze(rows, ["a", "b"], WINDOW, replicates=80)["contrasts"][0]
        self.assertEqual(row["n_complete_pairs"], 0)
        self.assertIsNone(row["point_exchange"])
        self.assertEqual((row["nested_exchange_lower"], row["nested_exchange_upper"]), ("-inf", "inf"))
        self.assertAlmostEqual(row["restricted_exchange"], 0.)
        self.assertEqual(row["restricted_capped_seed_count"], 3)
        self.assertIsNotNone(row["allpairs_model_reference"])
        self.assertEqual((row["nested_proxy_residual_lower"], row["nested_proxy_residual_upper"]), ("-inf", "inf"))

    def test_zero_or_sign_uncertain_denominator_is_unbounded(self):
        rows = pair()
        for row in rows:
            row["information_diagnostic"] = 4.
        contrast = analyze(rows, ["a", "b"], WINDOW, replicates=70)["contrasts"][0]
        self.assertTrue(contrast["denominator_interval_contains_zero"])
        self.assertIsNone(contrast["point_exchange"])
        self.assertEqual((contrast["nested_exchange_lower"], contrast["nested_exchange_upper"]), ("-inf", "inf"))
        near = pair()
        for row in near:
            row["information_diagnostic"] = 4.
            if row["candidate_id"] == "b":
                row["information_diagnostic"] *= math.exp(-.02 if row["seed"] in (10, 20, 30) else .02)
        uncertain = analyze(near, ["a", "b"], WINDOW, replicates=200)["contrasts"][0]
        self.assertIsNotNone(uncertain["point_exchange"])
        self.assertGreater(uncertain["delta_log_stability"], 0.)
        self.assertTrue(uncertain["denominator_interval_contains_zero"])
        self.assertEqual((uncertain["nested_exchange_lower"], uncertain["nested_exchange_upper"]), ("-inf", "inf"))

    def test_fixed_control_graph_has_all_33_edges_and_only_two_front_edges(self):
        rows = []
        for k, kappa in enumerate((.00125, .0025, .005)):
            controls = [(f"k{k}_e{j}", .003*3**(j/2)) for j in range(7)]
            if k == 1:
                controls.append(("fiber", .0049))
            for cid, eta in controls:
                for seed in (10, 20):
                    rows.append(record(cid, kappa, eta, seed, .5))
        original = copy.deepcopy(rows)
        result = analyze(rows, ["k2_e0", "k2_e1", "k2_e2"], WINDOW, replicates=20)
        meta = result["metadata"]
        self.assertEqual((meta["n_controls"], meta["n_edges"], meta["n_diffusion_edges"], meta["n_drift_edges"], meta["n_front_edges"]), (22, 33, 19, 14, 2))
        coords = {r["control_id"]: r for r in result["controls"]}
        for edge in result["contrasts"]:
            a, b = coords[edge["first_control"]], coords[edge["second_control"]]
            if edge["path_axis"] == "diffusion":
                self.assertEqual(a["kappa"], b["kappa"])
                self.assertLess(a["eta"], b["eta"])
            else:
                self.assertEqual(a["eta"], b["eta"])
                self.assertLess(a["kappa"], b["kappa"])
        self.assertEqual(rows, original)
        self.assertEqual(len(result["seed_pairs"]), 66)

    def test_missing_planned_seed_is_explicit_and_not_removed_from_nested_inference(self):
        rows = [r for r in pair() if not (r["candidate_id"] == "b" and r["seed"] == 10)]
        result = analyze(rows, ["a", "b"], WINDOW, replicates=100, seed=2)
        edge = result["contrasts"][0]
        self.assertEqual((edge["n_planned"], edge["n_complete_pairs"]), (4, 3))
        self.assertIsNotNone(edge["point_exchange"])
        self.assertIsNone(edge["delta_log_stability"])
        self.assertEqual((edge["nested_exchange_lower"], edge["nested_exchange_upper"]), ("-inf", "inf"))
        self.assertGreater(edge["nested_unavailable_fraction"], .5)
        missing = next(r for r in result["seed_pairs"] if r["seed"] == 10)
        self.assertFalse(missing["second_present"])
        self.assertEqual(missing["second_horizon_status"], "unavailable")
        json.dumps(result, allow_nan=False)

    def test_horizon_crossing_matches_archived_no_later_pass_convention(self):
        taus = [10., 100., 1000.]
        monotone = horizon_summary(taus, [.8, .6, .4])
        self.assertAlmostEqual(monotone["horizon"], math.sqrt(100*1000))
        recrossing = horizon_summary(taus, [.8, .4, .7])
        self.assertIsNone(recrossing["horizon"])
        self.assertEqual(recrossing["status"], "nonmonotone")
        self.assertAlmostEqual(recrossing["horizon_lower"], 10.)
        self.assertAlmostEqual(recrossing["horizon_upper"], 100.)
        left = horizon_summary(taus, [.2, .1, .0])
        self.assertEqual(left["log_reach_lower"], "-inf")
        self.assertAlmostEqual(left["horizon_lower"], 1.)
        right = horizon_summary(taus, [.9, .8, .7])
        self.assertEqual(right["horizon_upper"], "inf")
        self.assertAlmostEqual(right["horizon_lower"], 1000.)

    def test_duplicate_and_unpaired_instruments_are_rejected(self):
        rows = pair()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            analyze(rows+[rows[0]], [], WINDOW, replicates=20)
        rows[0]["reach_precision"]["replicate_scores"].pop()
        with self.assertRaisesRegex(ValueError, "common grid"):
            analyze(rows, [], WINDOW, replicates=20)

    def test_median_robustness_preserves_censored_seed_without_losing_typical_cost(self):
        rows = pair(seeds=tuple(range(10)))
        for row in rows:
            if row["candidate_id"] == "b" and row["seed"] == 0:
                row["reach_precision"]["replicate_scores"] = np.full((8, len(TAUS)), .8).tolist()
        result = analyze(rows, ["a", "b"], WINDOW, replicates=500, seed=4)
        edge = result["contrasts"][0]
        self.assertEqual((edge["n_planned"], edge["n_complete_pairs"]), (10, 9))
        self.assertEqual(edge["nested_exchange_lower"], "-inf")
        self.assertAlmostEqual(edge["median_per_seed_exchange"], -.5)
        self.assertAlmostEqual(edge["nested_median_exchange_lower"], -.5)
        self.assertAlmostEqual(edge["nested_median_exchange_upper"], -.5)
        self.assertAlmostEqual(edge["median_model_reference"], -.5)
        self.assertEqual(edge["median_scope"], "exploratory_typical_network_cost_not_ratio_of_mean_increments")
        self.assertEqual(len(result["seed_pairs"]), 10)

    def test_median_undefined_per_seed_ratios_remain_bounds(self):
        rows = pair()
        for row in rows:
            row["information_diagnostic"] = 4.
        edge = analyze(rows, ["a", "b"], WINDOW, replicates=50)["contrasts"][0]
        self.assertIsNone(edge["median_per_seed_exchange"])
        self.assertFalse(edge["median_mean_curve_point_identified"])
        self.assertEqual((edge["median_mean_curve_point_lower"], edge["median_mean_curve_point_upper"]), ("-inf", "inf"))
        self.assertEqual((edge["nested_median_exchange_lower"], edge["nested_median_exchange_upper"]), ("-inf", "inf"))
        self.assertIsNone(edge["median_model_reference"])

    def test_coordinate_median_retains_censored_seed_and_nested_open_bound(self):
        rows = [record("a", .0025, .003, seed, .6, logh=logh)
                for seed, logh in zip((10, 20, 30, 40), (4., 5., 6., 9.))]
        control = analyze(rows, [], WINDOW, replicates=600, seed=5)["controls"][0]
        expected = (math.log(5.)+math.log(6.))/2
        self.assertEqual(control["n_planned"], 4)
        self.assertEqual(control["n_right_censored"], 1)
        self.assertTrue(control["median_log_reach_point_identified"])
        self.assertAlmostEqual(control["median_log_reach"], expected)
        self.assertAlmostEqual(control["median_log_reach_point_lower"], expected)
        self.assertAlmostEqual(control["median_log_reach_point_upper"], expected)
        self.assertEqual(control["median_log_reach_upper"], "inf")
        self.assertAlmostEqual(control["median_log_stability"], math.log(.6**2))

    def test_coordinate_medians_do_not_drop_missing_planned_networks(self):
        rows = [r for r in pair() if not (r["candidate_id"] == "b" and r["seed"] in (10, 20))]
        result = analyze(rows, [], WINDOW, replicates=200, seed=8)
        control = next(r for r in result["controls"] if r["control_id"] == "b")
        self.assertEqual((control["n_planned"], control["n_present"]), (4, 2))
        for field in ("median_log_stability", "median_log_reach"):
            self.assertIsNone(control[field])
            self.assertFalse(control[field+"_point_identified"])
            self.assertEqual((control[field+"_point_lower"], control[field+"_point_upper"]),
                             ("-inf", "inf"))
            self.assertEqual((control[field+"_lower"], control[field+"_upper"]), ("-inf", "inf"))
        json.dumps(result, allow_nan=False)

    def test_coordinate_median_slope_is_distinct_from_paired_median_cost(self):
        rows = []
        for i, seed in enumerate((10, 20, 30)):
            for cid, eta, logh, logs in (("a", .003, (3., 6., 4.)[i], -2.),
                                         ("b", .009, (5., 4., 6.)[i], (-1., -.5, -1.5)[i])):
                row = record(cid, .0025, eta, seed, .6, logh=logh)
                row["information_diagnostic"] = math.exp(-logs)
                rows.append(row)
        result = analyze(rows, [], WINDOW, replicates=60, seed=8)
        a, b = result["controls"]
        coordinate_slope = ((b["median_log_reach"]-a["median_log_reach"])
                            / (b["median_log_stability"]-a["median_log_stability"]))
        paired_median = result["contrasts"][0]["median_per_seed_exchange"]
        self.assertAlmostEqual(coordinate_slope, math.log(5/4))
        self.assertAlmostEqual(paired_median, math.log(5/3))
        self.assertNotAlmostEqual(coordinate_slope, paired_median)


if __name__ == "__main__":
    unittest.main()
