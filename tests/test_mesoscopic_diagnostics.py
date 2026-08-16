import unittest

import numpy as np

from rstlib.core.mesoscopic_diagnostics import (
    actuator_fisher_instrument_calibration,
    actuator_beta_calibration_curve,
    actuator_finite_beta_calibration_curve,
    actuator_reference_beta_estimate,
    actuator_stationary_law_diagnostics,
    actuator_stationary_reference,
    apply_beta_calibration,
    empirical_closure_root,
    empirical_residual_symbol,
    invert_beta_calibration,
    residual_increment_diagnostics,
    saturating_restoring_drift,
)


class MesoscopicDiagnosticsTests(unittest.TestCase):
    def test_saturating_drift_has_stable_center_and_left_plateau(self):
        zeta = np.asarray([-100.0, -2.0, 100.0])
        drift = saturating_restoring_drift(zeta, 0.3, -2.0, 0.5)
        self.assertAlmostEqual(drift[0], 0.3)
        self.assertAlmostEqual(drift[1], 0.0)
        self.assertAlmostEqual(drift[2], -0.3)

    def test_zero_residual_recovers_drift_diffusion_root(self):
        increments = np.zeros(128)
        root = empirical_closure_root(
            increments, kappa=2.5e-4, eta_g=5.0e-4, beta_max=2.0
        )
        self.assertAlmostEqual(root, 0.5, places=8)

    def test_actuator_reference_is_normalized_and_symmetric(self):
        grid, density, cdf = actuator_stationary_reference(
            kappa=0.2,
            eta_g=0.1,
            zeta_star=-2.0,
            width=0.5,
            zeta_min=-5.0,
            zeta_max=1.0,
        )
        area = float(np.sum(
            0.5 * (density[:-1] + density[1:]) * np.diff(grid)
        ))
        mean = float(np.sum(
            0.5 * (
                grid[:-1] * density[:-1] + grid[1:] * density[1:]
            ) * np.diff(grid)
        ))
        self.assertAlmostEqual(area, 1.0, places=10)
        self.assertAlmostEqual(mean, -2.0, places=5)
        self.assertAlmostEqual(cdf[0], 0.0)
        self.assertAlmostEqual(cdf[-1], 1.0)

    def test_reference_quantiles_have_small_descriptive_ks_distance(self):
        grid, _, cdf = actuator_stationary_reference(
            kappa=2.5e-4,
            eta_g=7.5e-4,
            zeta_star=-2.7,
            width=0.5,
            zeta_min=-8.0,
            zeta_max=0.0,
        )
        quantiles = (np.arange(1000, dtype=float) + 0.5) / 1000.0
        samples = np.interp(quantiles, cdf, grid)
        result = actuator_stationary_law_diagnostics(
            samples,
            kappa=2.5e-4,
            eta_g=7.5e-4,
            zeta_star=-2.7,
            width=0.5,
            zeta_min=-8.0,
            zeta_max=0.0,
        )
        self.assertLess(result["actuator_reference_ks"], 0.002)

    def test_tail_estimator_recovers_reference_far_left_exponent(self):
        beta = 0.4
        estimate = actuator_reference_beta_estimate(
            kappa=2.5e-4,
            eta_g=2.5e-4 / beta,
            zeta_star=-2.7,
            width=0.5,
            tau_min=1.0,
            tau_max=5000.0,
            tail_fraction=0.30,
            estimator="truncated_tail_mle",
            sample_count=8192,
        )
        self.assertAlmostEqual(estimate, beta, delta=0.01)

    def test_reference_estimator_chart_is_invertible(self):
        curve = actuator_beta_calibration_curve(
            beta_min=0.15,
            beta_max=0.8,
            num_points=21,
            kappa=2.5e-4,
            zeta_star=-2.7,
            width=0.5,
            tau_min=1.0,
            tau_max=5000.0,
            tail_fraction=0.30,
            estimator="truncated_tail_mle",
            sample_count=4096,
        )
        self.assertTrue(curve["strictly_monotone"])
        middle = 10
        recovered = invert_beta_calibration(
            float(curve["estimator_beta"][middle]), curve
        )
        self.assertAlmostEqual(recovered, float(curve["theory_beta"][middle]))

    def test_finite_estimator_chart_records_sampling_bias_and_inverts(self):
        curve = actuator_finite_beta_calibration_curve(
            beta_min=0.2,
            beta_max=0.7,
            num_points=9,
            kappa=2.5e-4,
            zeta_star=-2.7,
            width=0.5,
            tau_min=1.0,
            tau_max=5000.0,
            tail_fraction=0.30,
            estimator="truncated_tail_mle",
            units_per_snapshot=256,
            calibration_replicates=64,
            seed=42,
        )
        self.assertTrue(curve["strictly_monotone"])
        self.assertTrue(np.all(curve["estimator_beta_std"] > 0.0))
        theory = 0.4
        beta_hat = apply_beta_calibration(theory, curve)
        recovered = invert_beta_calibration(beta_hat, curve)
        self.assertAlmostEqual(recovered, theory, places=10)

    def test_centering_removes_constant_optimizer_drift(self):
        increments = np.full(100, 0.02)
        self.assertAlmostEqual(empirical_residual_symbol(0.7, increments), 0.0)

    def test_residual_diagnostics_are_finite(self):
        rng = np.random.default_rng(4)
        increments = rng.normal(0.0, 0.01, size=2000)
        result = residual_increment_diagnostics(
            increments, beta_hat=0.4, kappa=2.5e-4, eta_g=5.0e-4
        )
        self.assertEqual(result["residual_increment_count"], 2000)
        self.assertGreater(result["residual_increment_std"], 0.0)
        self.assertTrue(np.isfinite(result["empirical_closure_beta"]))

    def test_fisher_instrument_calibration_compares_with_known_law(self):
        result = actuator_fisher_instrument_calibration(
            eta_values=[1.3e-3, 2.0e-3],
            kappa=2.5e-4,
            zeta_star=-2.7,
            width=0.5,
            tau_min=1.0,
            tau_max=5000.0,
            tail_fraction=0.30,
            estimator="truncated_tail_mle",
            units_per_snapshot=64,
            measurement_snapshots=4,
            replicates=2,
            relative_delta=0.05,
            scales=[0.5, 0.75, 1.0, 1.25],
            min_abs_delta_beta=1e-4,
            kl_method="kde",
            kl_bins=16,
            kl_grid_size=64,
            min_r_squared=0.0,
            max_relative_rmse=10.0,
            max_noise_fraction=10.0,
            max_fisher_fold_range=1000.0,
            max_reference_factor=1000.0,
            min_qualified_fraction=0.0,
            seed=14,
        )
        self.assertEqual(len(result["rows"]), 4)
        self.assertEqual(result["summary"]["num_points"], 2)
        self.assertFalse(result["summary"]["slope_gate_applied"])
        self.assertTrue(result["summary"]["slope_calibrated"])
        self.assertTrue(all(
            row["reference_fisher"] > 0.0 for row in result["rows"]
        ))


if __name__ == "__main__":
    unittest.main()
