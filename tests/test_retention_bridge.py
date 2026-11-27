"""Numerical and calibration invariants for the observational retention bridge."""
import math
import unittest

import numpy as np
from scipy.integrate import quad

from diagnostics.retention_bridge import (
    calibration_bound, canonical_curve, canonical_log_retention, empirical_curve,
    empirical_log_retention, empirical_window_curve, fit_common_log_b,
    leave_one_seed_out, predicted_horizon, retention_horizon,
)


def record(seed, control, budget, curve_id, horizon, **kwargs):
    return dict(seed=seed, control_id=control, budget=budget, curve_id=curve_id,
                horizon=horizon, **kwargs)


class RetentionMixtureTests(unittest.TestCase):
    def test_single_scale_and_root_beyond_largest_time_scale(self):
        curve = empirical_curve([5.])
        lags = np.array([0., 1., 5., 15., 5000.])
        np.testing.assert_allclose(curve(lags), -lags/5., atol=1e-14)
        solution = retention_horizon(-3., curve)
        self.assertEqual(solution["status"], "resolved")
        self.assertAlmostEqual(solution["horizon"], 15., places=10)
        self.assertGreater(solution["horizon"], curve.scale)
        self.assertGreater(solution["bracket_doublings"], 0)
        self.assertAlmostEqual(empirical_log_retention(2., [5.]), -.4)

    def test_log_mixture_retains_underflowed_tail_and_tiny_decay(self):
        curve = empirical_curve([1., 10.])
        self.assertAlmostEqual(curve(10000.), -1000.-math.log(2.), places=10)
        self.assertAlmostEqual(curve(1e-20), -.55e-20, delta=1e-34)
        self.assertEqual(curve(0.), 0.)

    def test_invalid_spectrum_never_silently_filtered(self):
        for values in ([], [0.], [-1., 10.], [math.nan, 10.], [math.inf, 10.]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                empirical_curve(values)
            with self.subTest(window_values=values), self.assertRaises(ValueError):
                empirical_window_curve(values, 1., 100.)
        for lag in (-1., math.nan, math.inf):
            with self.subTest(lag=lag), self.assertRaises(ValueError):
                empirical_curve([10.])(lag)

    def test_conditioned_window_is_explicit_and_normalized(self):
        curve = empirical_window_curve([1., 2., 4., 8., 16.], 2., 16.)
        np.testing.assert_array_equal(curve.tau, [4., 8.])
        self.assertEqual(curve.metadata["n_outside_window"], 3)
        self.assertEqual(curve.metadata["n_full_timescales"], 5)
        self.assertEqual(curve.metadata["window_mass"], .4)
        self.assertEqual(curve(0.), 0.)
        with self.assertRaises(ValueError):
            empirical_window_curve([1., 2.], 10., 100.)

    def test_canonical_beta_zero_matches_log_uniform_integral(self):
        low, high = 10., 1e5
        width = math.log(high/low)
        curve = canonical_curve(0., low, high)
        self.assertEqual(curve(0.), 0.)
        for lag in (1., 100., 10000., 2e5):
            expected = quad(lambda y: math.exp(-lag/(low*math.exp(y)))/width,
                            0., width, epsabs=1e-13)[0]
            self.assertAlmostEqual(curve(lag), math.log(expected), places=11)

    def test_canonical_quadrature_matches_independent_integral(self):
        low, high, beta = 10., 1e5, .43
        width = math.log(high/low)
        normalizer = -math.expm1(-beta*width)/beta
        curve = canonical_curve(beta, low, high)
        for lag in (1., 100., 10000., 3e5):
            expected = quad(lambda y: math.exp(-lag/(low*math.exp(y))-beta*y)/normalizer,
                            0., width, epsabs=1e-13)[0]
            self.assertAlmostEqual(curve(lag), math.log(expected), places=10)
            self.assertAlmostEqual(curve(lag), canonical_log_retention(lag, beta, low, high), places=13)
        target = curve(2*high)
        solution = retention_horizon(target, curve)
        self.assertEqual(solution["status"], "resolved")
        self.assertAlmostEqual(solution["horizon"]/high, 2., places=10)

    def test_invalid_targets_are_explicit_undefined_predictions(self):
        curve = empirical_curve([10.])
        for log_q in (0., .1, math.nan, math.inf, -math.inf):
            with self.subTest(log_q=log_q):
                result = retention_horizon(log_q, curve)
                self.assertEqual(result["status"], "undefined_target")
                self.assertIsNone(result["horizon"])
        self.assertEqual(predicted_horizon(10., 100., curve)["status"], "undefined_target")
        result = retention_horizon(-1000., curve)
        self.assertEqual(result["status"], "resolved")
        self.assertAlmostEqual(result["horizon"], 10000., places=7)
        with self.assertRaises(ValueError):
            predicted_horizon(-1., 0., curve)
        with self.assertRaises(ValueError):
            retention_horizon(-1., lambda lag: -1.-lag)

    def test_invalid_canonical_parameters(self):
        for beta, low, high in ((-1., 1., 10.), (math.inf, 1., 10.), (0., 2., 1.), (1., 0., 10.)):
            with self.subTest(beta=beta, low=low, high=high), self.assertRaises(ValueError):
                canonical_curve(beta, low, high)
        with self.assertRaises(ValueError):
            canonical_curve(.5, 1., 10., quadrature_order=3)


class CommonCalibrationTests(unittest.TestCase):
    def known_constant_data(self):
        log_b = -.7
        curves, rows = {}, []
        for seed in (11, 22, 33):
            for control, tau in (("A", 10.+seed), ("B", 100.+seed)):
                key = f"{seed}_{control}"
                curves[key] = empirical_curve([tau])
                for budget in (512, 4096, 16384):
                    horizon = tau*(math.log(budget)/2.-log_b)
                    rows.append(record(seed, control, budget, key, horizon,
                        horizon_lower=horizon/1.1, horizon_upper=horizon*1.1))
        return log_b, curves, rows

    def test_common_constant_recovered_and_predicts_held_out_seeds(self):
        log_b, curves, rows = self.known_constant_data()
        fit = fit_common_log_b(rows, curves)
        self.assertAlmostEqual(fit["log_b"], log_b, places=12)
        self.assertEqual(fit["n_calibration_seeds"], 3)
        self.assertEqual(fit["n_point_records"], 18)
        self.assertEqual(fit["n_bound_contradictions"], 0)
        self.assertEqual(len(fit["per_seed_log_b"]), 3)
        result = leave_one_seed_out(rows, curves)
        for predicted in result["predictions"]:
            self.assertEqual(predicted["prediction_status"], "resolved")
            self.assertAlmostEqual(predicted["common_log_b"], log_b, places=12)
            self.assertNotIn(predicted["held_out_seed"], predicted["calibration_seed_ids"])
            self.assertEqual(predicted["n_calibration_seeds"], 2)
            self.assertAlmostEqual(predicted["predicted_horizon"], predicted["observed_horizon"], places=7)

    def test_budgets_controls_and_seeds_have_balanced_weight(self):
        curve = empirical_curve([10.])
        rows = []
        # Seed 1 averages controls A=0 and B=2 to 1; seed 2 contributes 3.
        # Many budgets and duplicate rows at seed1/A must not change (1+3)/2.
        for budget in (1e4, 1e5, 1e6, 1e7):
            rows.extend([record(1, "A", budget, "same", 10.*math.log(budget)/2.)]*5)
        rows.append(record(1, "B", 1e6, "same", 10.*(math.log(1e6)/2.-2.)))
        rows.append(record(2, "A", 1e6, "same", 10.*(math.log(1e6)/2.-3.)))
        fit = fit_common_log_b(rows, {"same": curve})
        self.assertAlmostEqual(fit["log_b"], 2., places=12)
        self.assertEqual(fit["n_calibration_cells"], 6)
        self.assertEqual(fit["n_point_records"], 22)

    def test_entire_held_out_seed_is_excluded_from_calibration(self):
        _, curves, rows = self.known_constant_data()
        baseline = leave_one_seed_out(rows, curves)
        altered = [dict(r, horizon=r["horizon"]*10.) if r["seed"] == 11 else dict(r) for r in rows]
        changed = leave_one_seed_out(altered, curves)
        base_rows = {r["record_index"]: r for r in baseline["predictions"]}
        for row in changed["predictions"]:
            original = base_rows[row["record_index"]]
            if row["seed"] == 11:
                self.assertEqual(row["common_log_b"], original["common_log_b"])
                self.assertEqual(row["predicted_horizon"], original["predicted_horizon"])
            else:
                self.assertNotEqual(row["common_log_b"], original["common_log_b"])

    def test_censored_records_supply_bounds_but_not_point_fit(self):
        curve = empirical_curve([10.])
        offset = math.log(100.)/2.
        rows = [record(1, "A", 100., "curve", 20., horizon_lower=20.,
                       horizon_status="right_censored"),
                record(2, "A", 100., "curve", 10.)]
        fit = fit_common_log_b(rows, {"curve": curve})
        self.assertAlmostEqual(fit["log_b"], offset-1.)
        self.assertEqual(fit["n_point_records"], 1)
        self.assertEqual(fit["n_censored_records"], 1)
        self.assertEqual(fit["n_bound_contradictions"], 1)
        self.assertEqual(fit["n_censored_bound_contradictions"], 1)
        censored = fit["observations"][0]
        self.assertIsNone(censored["log_b_point"])
        self.assertEqual(censored["log_b_lower"], -math.inf)
        self.assertAlmostEqual(censored["log_b_upper"], offset-2.)
        predicted = leave_one_seed_out(rows, {"curve": curve})["predictions"]
        self.assertTrue(predicted[0]["observed_horizon_censored"])
        self.assertEqual(predicted[1]["prediction_status"], "no_uncensored_calibration")

    def test_bound_direction_and_missing_endpoints(self):
        curve = empirical_curve([10.])
        row = record(1, "A", 100., "curve", None, horizon_lower=10., horizon_upper=30.)
        bounds = calibration_bound(row, curve)
        offset = math.log(100.)/2.
        self.assertAlmostEqual(bounds["log_b_lower"], offset-3.)
        self.assertAlmostEqual(bounds["log_b_upper"], offset-1.)
        self.assertEqual(bounds["status"], "bounded")
        unavailable = calibration_bound(dict(row, horizon_lower=None, horizon_upper=None), curve)
        self.assertEqual(unavailable["status"], "measurement_bounds_unavailable")
        self.assertTrue(unavailable["upper_uses_only_zero_lag_normalization"])
        with self.assertRaises(ValueError):
            calibration_bound(dict(row, horizon_lower=40.), curve)

    def test_no_other_seed_or_only_censored_is_explicit(self):
        curve = empirical_curve([10.])
        rows = [record(1, "A", 100., "curve", 50., horizon_censored=True, horizon_lower=50.)]
        result = leave_one_seed_out(rows, {"curve": curve})
        self.assertEqual(result["full_data_calibration"]["status"], "no_uncensored_calibration")
        self.assertIsNone(result["full_data_calibration"]["log_b"])
        self.assertEqual(result["predictions"][0]["prediction_status"], "no_uncensored_calibration")
        self.assertIsNone(result["predictions"][0]["predicted_horizon"])


if __name__ == "__main__":
    unittest.main()
