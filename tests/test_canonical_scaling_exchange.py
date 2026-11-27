import math
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from diagnostics.canonical_scaling_exchange import (
    exchange_groups, exchange_networks, exchange_secants, ols_slope, pair_secant, reach_law_table,
    tail_quantities, unit_bootstrap, local_gamma_c, exchange_components, response_components,
    joint_unit_bootstrap, slope_decomposition, horizon_bracket_secant, boundary_response_summary,
    load_boundary_responses,
    exchange_seed_components, full_spectrum_q99, measure_networks,
)
from rstlib.core.measurement import truncated_pareto_fisher


TAU_MIN, TAU_MAX = 10.0, 1.2e5
WIDTH = math.log(TAU_MAX / TAU_MIN)


def canonical_sample(beta, size, rng):
    u = rng.random(size)
    y = -np.log1p(u * np.expm1(-beta * WIDTH)) / beta
    return TAU_MIN * np.exp(y)


class TailQuantityTests(unittest.TestCase):
    def test_full_spectrum_quantile_is_not_the_conditional_window_quantile(self):
        tau = np.array([1., 10., 100., 1000., 120000., 1000000.])
        self.assertAlmostEqual(full_spectrum_q99(tau), np.quantile(tau, .99))
        self.assertGreater(full_spectrum_q99(tau), TAU_MAX)
        for invalid in ([], [10., math.nan], [10., 0.], [10., math.inf]):
            self.assertTrue(math.isnan(full_spectrum_q99(invalid)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"spectrum.npz"
            np.savez(path, tau_all=tau)
            bundle = dict(window=(TAU_MIN, TAU_MAX), ks_tolerance=.15, beta_floor=.02, beta_upper=2.,
                          networks=[dict(exclusion="", spectrum=str(path), archived={})])
            self.assertEqual(measure_networks(bundle)[0]["tau_q99_full"], full_spectrum_q99(tau))

    def test_local_canonical_exponent_has_window_limits_and_correct_derivative(self):
        self.assertAlmostEqual(local_gamma_c(1e-7, WIDTH), (1e-7*WIDTH)**2/10, delta=1e-20)
        self.assertAlmostEqual(local_gamma_c(10.0, WIDTH), 2.0, places=12)
        for beta in (.01, .1, .4, 1.0):
            step = 1e-5
            high = truncated_pareto_fisher(beta*math.exp(step), TAU_MIN, TAU_MAX)
            low = truncated_pareto_fisher(beta*math.exp(-step), TAU_MIN, TAU_MAX)
            numerical = -(math.log(high)-math.log(low))/(2*step)
            self.assertAlmostEqual(local_gamma_c(beta, WIDTH), numerical, delta=2e-6)
        self.assertTrue(math.isnan(local_gamma_c(0.0, WIDTH)))
    def test_canonical_sample_recovers_exponent_with_unit_variance_ratio(self):
        tau = canonical_sample(0.3, 200000, np.random.default_rng(3))
        q = tail_quantities(tau, TAU_MIN, TAU_MAX, ks_tolerance=0.15, beta_floor=0.02, beta_upper=2.0)
        self.assertTrue(q["resolved"])
        self.assertAlmostEqual(q["beta"], 0.3, delta=0.01)
        self.assertAlmostEqual(q["ratio"], 1.0, delta=0.03)
        self.assertLess(q["ks"], 0.01)
        self.assertFalse(q["flagged"])
        self.assertAlmostEqual(q["information"], truncated_pareto_fisher(q["beta"], TAU_MIN, TAU_MAX))
        self.assertAlmostEqual(q["inverse_square"] * q["truncation_ratio"], q["information"])
        self.assertLessEqual(q["n_window"], tau.size)

    def test_window_exclusions_are_counted_not_clipped(self):
        tau = np.array([1.0, 10.0, 50.0, 500.0, 5000.0, 1.2e5, 1e7, np.nan])
        q = tail_quantities(tau, TAU_MIN, TAU_MAX, ks_tolerance=0.15, beta_floor=0.02, beta_upper=2.0)
        self.assertEqual(q["n_window"], 3)
        self.assertAlmostEqual(q["window_mass"], 3 / 8)
        self.assertAlmostEqual(q["invalid_fraction"], 1 / 8)
        self.assertAlmostEqual(q["below_window_fraction"], 2 / 8)
        self.assertAlmostEqual(q["above_window_fraction"], 2 / 8)
        self.assertEqual(q["n_observations"], 8)

    def test_unresolved_exponent_is_reported_rather_than_dropped(self):
        tau = TAU_MIN * np.exp(np.random.default_rng(1).random(5000) * WIDTH)  # flat law: beta at the floor
        q = tail_quantities(tau, TAU_MIN, TAU_MAX, ks_tolerance=0.15, beta_floor=0.02, beta_upper=2.0)
        self.assertFalse(q["resolved"])
        self.assertEqual(q["failure"], "beta_unresolved")
        self.assertTrue(math.isfinite(q["variance"]))
        self.assertTrue(math.isnan(q["information"]))
        q = tail_quantities(np.array([50.0]), TAU_MIN, TAU_MAX, ks_tolerance=0.15, beta_floor=0.02, beta_upper=2.0)
        self.assertEqual(q["failure"], "insufficient_window_sample")


class StatisticsTests(unittest.TestCase):
    def test_variance_decomposition_is_joint_on_every_bootstrap_draw(self):
        points = []
        for seed in range(6):
            for beta in (.6, .3, .1):
                x = math.log(beta)+seed*.01
                li = -.7*x + seed*.02
                lr = -.4*x + seed*.03
                points.append(dict(unit=seed, log_beta=x, log_variance=li+lr, log_information=li, log_ratio=lr))
        boot = joint_unit_bootstrap(range(6), lambda units: slope_decomposition(points, units), 100, np.random.default_rng(1))
        self.assertLess(boot["max_identity_error"]["variance_identity_error"], 1e-12)
        stats = boot["statistics"]
        self.assertAlmostEqual(stats["gamma_variance_proxy"]["estimate"], stats["gamma_c_section"]["estimate"]-stats["slope_ratio"]["estimate"])
        self.assertEqual(boot["joint_finite_replicates"], 100)

    def test_zero_secant_denominators_are_unresolved_not_forced(self):
        result = exchange_components([0., 0.], [1., 1.], [-.2, -.2])
        self.assertTrue(math.isnan(result["measured_reach_exponent"]))
        self.assertTrue(math.isnan(result["effective_stability_exponent"]))
        self.assertAlmostEqual(result["paired_secant"], -5.)
        result = exchange_components([-.1], [.2], [0.])
        self.assertTrue(math.isnan(result["paired_secant"]))
        self.assertTrue(math.isnan(result["law_secant"]))

    def test_response_product_identity_preserves_the_observed_log_chart_exponent(self):
        result = response_components([-.2, -.4], [-.16, -.32], [.08, .16], [.22, .44])
        self.assertAlmostEqual(result["response_exponent_p"], .8)
        self.assertAlmostEqual(result["gamma_c_section"], .4)
        self.assertAlmostEqual(result["gamma_variance_proxy"], 1.1)
        self.assertAlmostEqual(result["fitted_product_exponent"], 1.2)
        self.assertAlmostEqual(result["spread_product_exponent"], .5)
        self.assertAlmostEqual(result["fitted_identity_error"], 0.)
        self.assertAlmostEqual(result["spread_identity_error"], 0.)
    def test_ols_slope_recovers_power_law_and_whole_unit_bootstrap_brackets_it(self):
        rng = np.random.default_rng(5)
        units = list(range(12))
        x = {u: np.log(np.array([0.6, 0.3, 0.15, 0.08]) * np.exp(0.05 * rng.standard_normal())) for u in units}
        y = {u: -2.3 * x[u] + 0.03 * rng.standard_normal(4) for u in units}

        def statistic(picked):
            return ols_slope(np.concatenate([x[u] for u in picked]), np.concatenate([y[u] for u in picked]))
        boot = unit_bootstrap(units, statistic, 300, rng)
        self.assertAlmostEqual(boot["estimate"], -2.3, delta=0.05)
        self.assertLessEqual(boot["lower"], boot["estimate"])
        self.assertGreaterEqual(boot["upper"], boot["estimate"])
        self.assertLess(boot["upper"] - boot["lower"], 0.1)
        self.assertEqual(boot["undefined_replicates"], 0)
        self.assertTrue(math.isnan(ols_slope([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])))

    def test_undefined_replicates_are_counted_and_interval_withheld(self):
        boot = unit_bootstrap([1, 2, 3], lambda picked: math.nan, 50, np.random.default_rng(0))
        self.assertEqual(boot["undefined_replicates"], 50)
        self.assertTrue(math.isnan(boot["lower"]) and math.isnan(boot["upper"]))

    def test_pair_secant_is_minus_half_for_the_reach_law_on_a_square_stability_axis(self):
        constant, narrow, broad = 5.0, 0.6, 0.4
        h_narrow, h_broad = math.exp(constant / narrow), math.exp(constant / broad)
        self.assertAlmostEqual(pair_secant(h_narrow, h_broad, narrow**2, broad**2), -0.5)
        self.assertTrue(math.isnan(pair_secant(h_narrow, h_broad, 1.0, 1.0)))
        self.assertTrue(math.isnan(pair_secant(math.nan, h_broad, narrow**2, broad**2)))


def _synthetic_navigation(constant=5.0, betas=(0.6, 0.5, 0.4), seeds=(1, 2, 3, 4), censor=()):
    """Two-axis exchange fixture: H = exp(A/beta), S_c = S_V = beta^2 exactly."""
    controls = {f"c{i}": dict(kappa=0.005, eta=0.003 * 3 ** (i / 2)) for i in range(len(betas))}
    rows, networks = [], []
    for i, beta in enumerate(betas):
        cid = f"c{i}"
        for j, seed in enumerate(seeds):
            b = beta * (1 + 0.02 * (j - 1.5))
            horizon = math.exp(constant / b)
            censored = (cid, seed) in censor
            precision = dict(descriptive_log_tau_interpolation=None if censored else horizon,
                             mean_horizon=dict(lower=31600.0 if censored else horizon / 1.3, upper=None if censored else horizon * 1.3,
                                               status="right_censored" if censored else "interval"),
                             uncertainty_horizon=dict(status="interval"), taus=[100.0, 31600.0], threshold=0.5, n_test_streams=8,
                             total_fit_samples=49152)
            record = dict(reach_precision=precision, reach_endpoint_contract="synthetic")
            base = dict(experiment="navigation", label="Experiment 3", section="kappa=0.005", kappa=0.005, eta=controls[cid]["eta"],
                        control_id=cid, seed=seed, seed_index=j + 1, kind="frozen", resolved=True)
            rows.append(dict(base, beta=b, variance=1 / b**2, information=1 / b**2, ks=0.05, flagged=False))
            networks.append(dict(base, record=record))
    bundle = dict(networks=networks, controls=controls, pareto={}, front=list(controls))
    return rows, bundle


class ExchangeTests(unittest.TestCase):
    def test_planned_seed_components_keep_censoring_missing_rows_and_raw_deltas(self):
        rows, bundle = _synthetic_navigation(censor={("c2", 4)})
        bundle["planned_seeds"] = [1, 2, 3, 4, 5]
        for row in rows:
            row["tau_q99_full"] = 1/row["beta"]**2
        # Seed 2 has a saved horizon interval but no interpolated point.
        for network in bundle["networks"]:
            if network["control_id"] == "c2" and network["seed"] == 2:
                network["record"]["reach_precision"]["descriptive_log_tau_interpolation"] = None
        networks = exchange_networks(rows, bundle)
        groups = exchange_groups(networks, bundle, replicates=20, rng=np.random.default_rng(0))
        components = exchange_seed_components(networks, groups, bundle)
        self.assertEqual(len(components), 3*2*5)
        ends = {r["seed"]: r for r in components if r["narrow_control"] == "c0" and r["broad_control"] == "c2"
                and r["stability_axis"] == "canonical"}
        self.assertEqual([ends[u]["pair_status"] for u in (1, 2, 4, 5)],
                         ["usable", "horizon_point_unavailable", "censored_horizon", "missing_network"])
        self.assertEqual(ends[4]["censor_status"], "broad")
        self.assertFalse(ends[4]["usable_for_aggregate"])
        self.assertTrue(math.isnan(ends[4]["measured_exchange"]))
        self.assertTrue(math.isfinite(ends[4]["delta_log_beta"]))
        self.assertTrue(math.isfinite(ends[4]["information_elasticity_secant"]))
        self.assertFalse(ends[5]["narrow_present"])
        usable = [r for r in ends.values() if r["usable_for_aggregate"]]
        reconstructed = exchange_components([r["delta_log_beta"] for r in usable],
            [r["delta_loglog_horizon_measured"] for r in usable], [r["delta_log_stability"] for r in usable])
        secants = exchange_secants(networks, groups, bundle, replicates=20, rng=np.random.default_rng(1))
        aggregate = next(r for r in secants if r["comparison"] == "front_ends" and r["stability_axis"] == "canonical")
        self.assertAlmostEqual(reconstructed["decomposed_exchange"], aggregate["measured_exchange"])
        self.assertAlmostEqual(ends[1]["tau_q99_full_ratio"], (ends[1]["narrow_beta"]/ends[1]["broad_beta"])**2)
        self.assertNotIn("reach_elasticity_secant_lower", ends[1])
        empirical = next(r for r in components if r["stability_axis"] == "empirical" and r["usable_for_aggregate"])
        self.assertNotIn("information_elasticity_secant", empirical)
        self.assertEqual(empirical["elasticity_coordinate"], "empirical_log_time_variance_proxy")
        self.assertAlmostEqual(empirical["variance_elasticity_secant"], 2.)
        group = next(r for r in groups if r["control_id"] == "c0")
        self.assertEqual(group["n_tau_q99_full"], 4)
        self.assertAlmostEqual(group["geometric_tau_q99_full"], math.exp(np.mean([
            math.log(r["tau_q99_full"]) for r in networks if r["control_id"] == "c0"])))

    def test_seed_with_equal_beta_retains_deltas_for_paired_aggregate(self):
        rows, bundle = _synthetic_navigation()
        first = next(r for r in rows if r["control_id"] == "c0" and r["seed"] == 1)
        last = next(r for r in rows if r["control_id"] == "c2" and r["seed"] == 1)
        last["beta"] = first["beta"]
        networks = exchange_networks(rows, bundle)
        groups = exchange_groups(networks, bundle, replicates=20, rng=np.random.default_rng(0))
        components = exchange_seed_components(networks, groups, bundle)
        pair = next(r for r in components if r["narrow_control"] == "c0" and r["broad_control"] == "c2"
                    and r["seed"] == 1 and r["stability_axis"] == "canonical")
        self.assertTrue(pair["usable_for_aggregate"])
        self.assertFalse(pair["per_seed_ratios_resolved"])
        self.assertTrue(math.isnan(pair["reach_elasticity_secant"]))
        self.assertTrue(math.isfinite(pair["measured_exchange"]))

    def test_missing_interpolation_is_distinct_from_right_censoring(self):
        rows, bundle = _synthetic_navigation()
        bundle["networks"][0]["record"]["reach_precision"]["descriptive_log_tau_interpolation"] = None
        networks = exchange_networks(rows, bundle)
        self.assertFalse(networks[0]["horizon_censored"])
        self.assertFalse(networks[0]["horizon_point_resolved"])
        groups = exchange_groups(networks, bundle, replicates=100, rng=np.random.default_rng(1))
        first = next(g for g in groups if g["control_id"] == "c0")
        self.assertEqual((first["n_censored"], first["n_uninterpolated"], first["n_uncensored"]), (0, 1, 3))
        result = exchange_secants(networks, groups, bundle, replicates=100, rng=np.random.default_rng(2))
        ends = next(r for r in result if r["comparison"] == "front_ends")
        self.assertEqual((ends["n_censored_narrow"], ends["n_uninterpolated_narrow"], ends["n_uncensored_pairs"]), (0, 1, 3))

    def test_joint_exchange_decomposes_reach_and_actual_stability_axis(self):
        rows, bundle = _synthetic_navigation()
        for row, network in zip(rows, bundle["networks"]):
            beta = row["beta"]
            row["information"] = beta**(-.9)
            row["variance"] = beta**(-1.3)
            horizon = math.exp(5/beta**.4)
            precision = network["record"]["reach_precision"]
            precision["descriptive_log_tau_interpolation"] = horizon
            precision["mean_horizon"].update(lower=horizon/1.1, upper=horizon*1.1)
        networks = exchange_networks(rows, bundle)
        groups = exchange_groups(networks, bundle, replicates=100, rng=np.random.default_rng(1))
        secants = exchange_secants(networks, groups, bundle, replicates=100, rng=np.random.default_rng(2))
        ends = {r["stability_axis"]: r for r in secants if r["comparison"] == "front_ends"}
        for axis, gamma in (("canonical", .9), ("empirical", 1.3)):
            r = ends[axis]
            named = "information_elasticity_secant" if axis == "canonical" else "variance_elasticity_secant"
            self.assertAlmostEqual(r[named], gamma)
            self.assertAlmostEqual(r["reach_elasticity_secant"], .4)
            self.assertAlmostEqual(r["decomposed_exchange"], r["measured_exchange"])
            self.assertAlmostEqual(r["measured_exchange"], r["paired_secant"])
            self.assertAlmostEqual(r["decomposed_exchange_lower"], r["measured_exchange_lower"])
            self.assertAlmostEqual(r["decomposed_exchange_upper"], r["measured_exchange_upper"])
            self.assertAlmostEqual(r["effective_stability_exponent"], gamma)
            self.assertAlmostEqual(r["measured_reach_exponent"], .4)
            self.assertAlmostEqual(r["paired_secant"], -.4/gamma)
            self.assertAlmostEqual(r["law_secant"], -1/gamma)
            self.assertAlmostEqual(r["a_minus_one"], -.6)
            self.assertAlmostEqual(r["exchange_minus_same_axis_reference"], .6/gamma)
            self.assertLess(r["joint_bootstrap_identity_error"]["exchange_identity_error"], 1e-12)
        self.assertEqual(ends["canonical"]["measured_reach_exponent_lower"], ends["empirical"]["measured_reach_exponent_lower"])
        self.assertEqual(ends["canonical"]["measured_reach_exponent_upper"], ends["empirical"]["measured_reach_exponent_upper"])

    def test_score_uncertainty_retains_unbounded_horizons(self):
        n = {1: dict(uncertainty_lower=100., uncertainty_upper=300., stability=2.)}
        b = {1: dict(uncertainty_lower=300., uncertainty_upper=None, stability=1.)}
        result = horizon_bracket_secant(n, b, [1], "stability", score_uncertainty=True)
        self.assertEqual(result["status"], "open")
        self.assertEqual(result["lower"], -math.inf)
        self.assertAlmostEqual(result["upper"], 0.)
        n[1]["uncertainty_upper"] = None
        result = horizon_bracket_secant(n, b, [1], "stability", score_uncertainty=True)
        self.assertEqual((result["lower"], result["upper"]), (-math.inf, math.inf))

    def test_law_comparison_uses_the_same_uncensored_pairs_as_measurement(self):
        rows, bundle = _synthetic_navigation(censor={("c2", 4)})
        # This unmatched pair has a different spectral change. It may enter the
        # censor-at-bound sensitivity, but not the complete-pair law reference.
        for row in rows:
            if row["control_id"] == "c2" and row["seed"] == 4:
                row.update(beta=0.8, information=10.0, variance=10.0)
        networks = exchange_networks(rows, bundle)
        groups = exchange_groups(networks, bundle, replicates=100, rng=np.random.default_rng(0))
        secants = exchange_secants(networks, groups, bundle, replicates=100, rng=np.random.default_rng(1))
        for axis in ("canonical", "empirical"):
            ends = next(s for s in secants if s["comparison"] == "front_ends" and s["stability_axis"] == axis)
            self.assertEqual(ends["n_uncensored_pairs"], 3)
            self.assertAlmostEqual(ends["law_secant"], -0.5)
            self.assertAlmostEqual(ends["shortfall_ratio"], 1.0)
            self.assertAlmostEqual(ends["paired_secant"] / ends["law_secant"], ends["shortfall_ratio"])
            pair = next(s for s in secants if s["comparison"] == "front_pair" and
                        s["narrow_control"] == "c0" and s["broad_control"] == "c2" and s["stability_axis"] == axis)
            self.assertEqual(ends["paired_secant_lower"], pair["paired_secant_lower"])
            self.assertEqual(ends["paired_secant_upper"], pair["paired_secant_upper"])

    def test_reach_law_with_square_stability_gives_minus_half_everywhere(self):
        rows, bundle = _synthetic_navigation()
        networks = exchange_networks(rows, bundle)
        groups = exchange_groups(networks, bundle, replicates=100, rng=np.random.default_rng(0))
        secants = exchange_secants(networks, groups, bundle, replicates=100, rng=np.random.default_rng(1))
        self.assertTrue(all(not n["horizon_censored"] for n in networks))
        for s in secants:
            self.assertAlmostEqual(s["paired_secant"], -0.5, places=6)
            if s["comparison"] != "front_regression":
                self.assertAlmostEqual(s["law_secant"], -0.5, places=6)
                self.assertAlmostEqual(s["geometric_secant"], -0.5, places=6)
                self.assertAlmostEqual(s["shortfall_ratio"], 1.0, places=6)
                self.assertLessEqual(s["bracket_secant_min"], s["paired_secant"])
                self.assertGreaterEqual(s["bracket_secant_max"], s["paired_secant"])
                self.assertEqual(s["n_uncensored_pairs"], 4)
        law = reach_law_table(groups, bundle)
        self.assertEqual(law[0]["anchor_control"], "c0")
        for item in law:
            self.assertAlmostEqual(item["mean_reach_constant"], 5.0, places=6)
            self.assertAlmostEqual(item["log_ratio_uncensored"], 0.0, delta=0.05)

    def test_censored_horizons_enter_only_as_lower_bounds(self):
        rows, bundle = _synthetic_navigation(censor={("c2", 4)})
        networks = exchange_networks(rows, bundle)
        censored = [n for n in networks if n["horizon_censored"]]
        self.assertEqual([(n["control_id"], n["seed"]) for n in censored], [("c2", 4)])
        self.assertTrue(math.isnan(censored[0]["horizon"]))
        self.assertAlmostEqual(censored[0]["log_horizon_lower_bound"], math.log(31600.0))
        groups = exchange_groups(networks, bundle, replicates=100, rng=np.random.default_rng(0))
        group = next(g for g in groups if g["control_id"] == "c2")
        self.assertEqual((group["n_resolved"], group["n_uncensored"], group["n_censored"]), (4, 3, 1))
        self.assertLess(group["geometric_mean_horizon_at_bound"], group["geometric_mean_horizon"])
        secants = exchange_secants(networks, groups, bundle, replicates=100, rng=np.random.default_rng(1))
        ends = next(s for s in secants if s["comparison"] == "front_ends" and s["stability_axis"] == "canonical")
        self.assertEqual((ends["n_uncensored_pairs"], ends["n_censored_narrow"], ends["n_censored_broad"]), (3, 0, 1))
        self.assertAlmostEqual(ends["paired_secant"], -0.5, places=6)
        # The censored seed's true horizon exceeds the bound, so entering the bound pulls the secant toward zero.
        self.assertGreater(ends["secant_censored_at_bound"], ends["paired_secant"])


class ResponseArchiveTests(unittest.TestCase):
    def test_maintenance_uses_each_probe_centers_spectrum_not_the_origin(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"resolved_config.json").write_text(json.dumps(dict(kappa_act=.0025, control_values=[.003, .081], family_ks_tolerance=.15)))
            rows = []
            for seed in (1, 2, 3):
                for control, beta in ((0, .5), (1, .1)):
                    for horizon in (800, 3200):
                        for direction in (-1, 0, 1):
                            rows.append(dict(phase="validation", control_index=control, seed=seed, elapsed_updates=horizon,
                                amplitude=.04, direction=direction, origin_beta=1.8,
                                beta_hat=beta+direction*.04*.2, fitted_fisher_information=1/beta,
                                empirical_tilt_information=.8/beta, family_ks=.05))
            with (root/"validation_responses.csv").open("w") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            observed, sources = load_boundary_responses(dict(maintenance=root), dict(maintenance={}))
            self.assertEqual(len(observed), 12)
            self.assertEqual({r["beta"] for r in observed}, {.5, .1})
            self.assertEqual({r["response_updates"] for r in observed}, {800, 3200})
            self.assertTrue(all(abs(r["gain"]-.2) < 1e-12 for r in observed))
            self.assertEqual(sources, [root/"validation_responses.csv"])
            # Preserve the planned denominator when one complete pair is unavailable.
            observed[0]["log_resolved"] = False
            summary = boundary_response_summary(observed, replicates=100, rng=np.random.default_rng(3))
            self.assertEqual(sorted(r["n_resolved_pairs"] for r in summary), [2, 3])
            self.assertTrue(all(r["n_planned_pairs"] == 3 for r in summary))


if __name__ == "__main__":
    unittest.main()
