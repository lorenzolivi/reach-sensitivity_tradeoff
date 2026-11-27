import unittest

import numpy as np

from rstlib.core.front_instruments import (
    estimate_cross_fitted_control_fisher,
    estimate_univariate_control_fisher,
    fit_psd_fisher_matrix,
    friedman_rafsky_divergence_1d,
    independent_score_cross_gram,
    lyapunov_crossing_equivalence,
    recover_latent_control_fisher,
    univariate_density_score_fisher,
)


class FriedmanRafskyTests(unittest.TestCase):
    def test_separated_samples_have_large_divergence(self) -> None:
        first = np.linspace(-2.0, -1.0, 100)
        second = np.linspace(1.0, 2.0, 100)
        estimate = friedman_rafsky_divergence_1d(first, second)
        self.assertGreater(estimate["divergence"], 0.95)
        self.assertEqual(estimate["cross_edges"], 1)
        self.assertEqual(estimate["quadratic_response"], 4.0 * estimate["divergence"])
        self.assertEqual(estimate["sample_fraction_alpha"], 0.5)

    def test_interleaved_samples_are_near_the_null(self) -> None:
        pooled = np.linspace(-1.0, 1.0, 200)
        estimate = friedman_rafsky_divergence_1d(pooled[::2], pooled[1::2])
        self.assertLess(estimate["divergence"], 0.02)

    def test_unbalanced_normalization_uses_sample_fraction(self) -> None:
        first = np.linspace(-2.0, -1.0, 50)
        second = np.linspace(1.0, 2.0, 150)
        estimate = friedman_rafsky_divergence_1d(first, second)
        alpha = 0.25
        self.assertAlmostEqual(estimate["sample_fraction_alpha"], alpha)
        self.assertAlmostEqual(
            estimate["quadratic_response"],
            estimate["divergence"] / (alpha * (1.0 - alpha)),
        )

    def test_empirical_normalization_against_gaussian_location_fisher(self) -> None:
        # I(mu)=1 for N(mu,1). Use independent laws, not interleaved quantiles.
        # h=0.4 keeps O(h^2) locality bias below this predeclared 15% tolerance;
        # twelve large banks resolve a factor-two error and an unbalanced 4D error.
        step, total, repeats = 0.4, 200000, 12
        for fraction in (0.5, 0.25):
            with self.subTest(sample_fraction=fraction):
                rng = np.random.default_rng(20260903)
                estimates = []
                for _ in range(repeats):
                    first = rng.normal(size=int(total * fraction))
                    second = rng.normal(loc=step, size=int(total * (1.0 - fraction)))
                    estimate = friedman_rafsky_divergence_1d(first, second)
                    # Clipping would introduce positive bias before averaging.
                    estimates.append(estimate["quadratic_response_raw"] / step**2)
                self.assertAlmostEqual(float(np.mean(estimates)), 1.0, delta=0.15)


class FisherMatrixFitTests(unittest.TestCase):
    def test_recovers_positive_definite_matrix(self) -> None:
        truth = np.array([[3.0, 0.4], [0.4, 1.5]])
        directions = np.array([
            [0.10, 0.00], [-0.10, 0.00],
            [0.00, 0.12], [0.00, -0.12],
            [0.08, 0.08], [-0.08, -0.08],
            [0.08, -0.08], [-0.08, 0.08],
        ])
        q = np.einsum("mi,ij,mj->m", directions, truth, directions)
        fit = fit_psd_fisher_matrix(directions, q)
        self.assertTrue(fit["resolved"])
        np.testing.assert_allclose(fit["matrix"], truth, rtol=1e-10, atol=1e-10)
        self.assertAlmostEqual(fit["relative_rmse"], 0.0, places=10)
        self.assertGreater(fit["determinant"], 0.0)

    def test_requires_full_quadratic_design_rank(self) -> None:
        directions = np.array([[0.1, 0.0], [0.2, 0.0], [-0.1, 0.0]])
        fit = fit_psd_fisher_matrix(directions, np.array([0.01, 0.04, 0.01]))
        self.assertFalse(fit["resolved"])
        self.assertLess(fit["design_rank"], 3)


class UnivariateDensityScoreFisherTests(unittest.TestCase):
    @staticmethod
    def _legendre_features(grid: np.ndarray) -> np.ndarray:
        x = grid
        return np.asarray([
            x,
            0.5 * (3.0 * x**2 - 1.0),
            0.5 * (5.0 * x**3 - 3.0 * x),
            (35.0 * x**4 - 30.0 * x**2 + 3.0) / 8.0,
            (63.0 * x**5 - 70.0 * x**3 + 15.0 * x) / 8.0,
        ])

    def test_recovers_full_five_parameter_fim_from_scalar_density(self) -> None:
        grid = np.linspace(-1.0, 1.0, 4001)
        center = np.full(grid.size, 0.5)
        features = self._legendre_features(grid)
        step = 2e-3

        def tilted(feature: np.ndarray, sign: float) -> np.ndarray:
            density = center * np.exp(sign * step * feature)
            return density / getattr(np, "trapezoid", np.trapz)(density, grid)

        minus = np.asarray([tilted(feature, -1.0) for feature in features])
        plus = np.asarray([tilted(feature, 1.0) for feature in features])
        estimate = univariate_density_score_fisher(
            grid, center, minus, plus, np.full(5, step)
        )
        truth = np.diag([1.0 / 3.0, 1.0 / 5.0, 1.0 / 7.0, 1.0 / 9.0, 1.0 / 11.0])
        self.assertEqual(estimate["dimension"], 5)
        self.assertEqual(estimate["number_unique_entries"], 15)
        self.assertEqual(estimate["required_laws_per_radius"], 11)
        self.assertEqual(estimate["numerical_rank"], 5)
        self.assertTrue(estimate["positive_definite"])
        np.testing.assert_allclose(
            estimate["matrix"], truth, rtol=2e-5, atol=6e-7
        )
        self.assertLess(estimate["representation_relative_difference"], 1e-5)
        self.assertLess(estimate["maximum_absolute_score_integral"], 1e-10)

    def test_does_not_lift_a_genuinely_unidentified_direction(self) -> None:
        grid = np.linspace(-1.0, 1.0, 3001)
        center = np.full(grid.size, 0.5)
        features = self._legendre_features(grid)
        features[4] = features[0] + features[1]
        step = 2e-3

        def tilted(feature: np.ndarray, sign: float) -> np.ndarray:
            density = center * np.exp(sign * step * feature)
            return density / getattr(np, "trapezoid", np.trapz)(density, grid)

        estimate = univariate_density_score_fisher(
            grid,
            center,
            np.asarray([tilted(feature, -1.0) for feature in features]),
            np.asarray([tilted(feature, 1.0) for feature in features]),
            np.full(5, step),
        )
        self.assertEqual(estimate["numerical_rank"], 4)
        self.assertFalse(estimate["positive_definite"])
        self.assertEqual(estimate["log_determinant"], float("-inf"))

    def test_kde_front_end_returns_multivariate_matrix(self) -> None:
        rng = np.random.default_rng(31)
        latent = rng.normal(size=5000)
        step = 0.04
        center = latent.copy()
        minus = [latent - step, np.exp(-step) * latent]
        plus = [latent + step, np.exp(step) * latent]
        estimate = estimate_univariate_control_fisher(
            center,
            minus,
            plus,
            np.full(2, step),
            bounds=(-5.0, 5.0),
            grid_size=384,
        )
        self.assertEqual(estimate["matrix"].shape, (2, 2))
        self.assertTrue(estimate["positive_definite"])
        np.testing.assert_allclose(
            estimate["matrix"], np.diag([1.0, 2.0]), rtol=0.20, atol=0.20
        )


class LatentControlFisherTests(unittest.TestCase):
    def test_recovers_five_dimensional_fisher_from_overcomplete_knob_map(self) -> None:
        truth = np.diag([1.0, 1.5, 2.0, 2.5, 3.0])
        jacobian = np.column_stack([
            np.diag([1.0, 0.8, 1.2, 0.9, 1.1]),
            np.asarray([0.2, -0.1, 0.3, 0.1, -0.2]),
        ])
        accessible = jacobian.T @ truth @ jacobian
        estimate = recover_latent_control_fisher(
            accessible, jacobian, maximum_condition_number=10.0,
            law_factors_through_omega=True,
        )
        self.assertTrue(estimate["identified"])
        self.assertEqual(estimate["jacobian_rank"], 5)
        np.testing.assert_allclose(estimate["matrix"], truth, rtol=1e-12, atol=1e-12)

    def test_rank_deficient_knob_map_fails_closed(self) -> None:
        jacobian = np.eye(5)
        jacobian[-1] = jacobian[0]
        accessible = jacobian.T @ np.eye(5) @ jacobian
        estimate = recover_latent_control_fisher(
            accessible, jacobian, maximum_condition_number=100.0,
            law_factors_through_omega=True,
        )
        self.assertFalse(estimate["identified"])
        self.assertFalse(estimate["resolved"])
        self.assertEqual(estimate["jacobian_rank"], 4)
        self.assertTrue(np.all(np.isnan(estimate["matrix"])))

    def test_full_rank_alone_cannot_establish_law_factorization(self) -> None:
        estimate = recover_latent_control_fisher(
            np.eye(5), np.eye(5), maximum_condition_number=10.0
        )
        self.assertEqual(estimate["jacobian_rank"], 5)
        self.assertFalse(estimate["identified"])
        self.assertFalse(estimate["law_factorization_declared"])


class IndependentScoreCrossGramTests(unittest.TestCase):
    def test_identical_exact_gradients_recover_full_fisher(self) -> None:
        grid = np.linspace(-1.0, 1.0, 4001)
        features = UnivariateDensityScoreFisherTests._legendre_features(grid)
        # At the uniform law, d_i sqrt(p) = sqrt(1/2) P_i / 2.
        gradients = features / np.sqrt(8.0)
        estimate = independent_score_cross_gram(grid, gradients, gradients)
        truth = np.diag(1.0 / np.arange(3.0, 12.0, 2.0))
        np.testing.assert_allclose(estimate["matrix"], truth, rtol=2e-5, atol=6e-7)
        np.testing.assert_allclose(estimate["self_minus_cross"], 0.0)
        self.assertTrue(estimate["resolved"])
        self.assertFalse(estimate["claim_ready"])

    def test_independent_zero_mean_noise_drops_out_in_expectation(self) -> None:
        grid = np.linspace(0.0, 1.0, 101)
        truth = np.full((1, grid.size), 0.5)
        self_means, cross_means = [], []
        # Enumerate independent Rademacher noises exactly, avoiding Monte Carlo.
        for sign_a in (-1.0, 1.0):
            for sign_b in (-1.0, 1.0):
                estimate = independent_score_cross_gram(
                    grid, truth + sign_a * 0.2, truth + sign_b * 0.2
                )
                cross_means.append(estimate["matrix"][0, 0])
                self_means.append(estimate["self_gram_mean"][0, 0])
                np.testing.assert_allclose(
                    estimate["self_gram_mean"] - estimate["matrix"],
                    estimate["self_minus_cross"], atol=1e-14,
                )
        self.assertAlmostEqual(float(np.mean(cross_means)), 1.0)
        self.assertAlmostEqual(float(np.mean(self_means)), 1.16)

    def test_negative_eigenvalues_are_not_projected_away(self) -> None:
        grid = np.linspace(0.0, 1.0, 101)
        first = np.asarray([np.ones(grid.size), grid - 0.5])
        second = first * np.asarray([1.0, -1.0])[:, None]
        estimate = independent_score_cross_gram(grid, first, second)
        self.assertLess(estimate["eigenvalues"][0], 0.0)
        self.assertEqual(estimate["negative_eigenvalues"], 1)
        self.assertFalse(estimate["resolved"])
        self.assertTrue(np.isnan(estimate["log_determinant"]))

    def test_kde_banks_share_frozen_settings(self) -> None:
        rng = np.random.default_rng(23)
        first, second = rng.normal(size=(2, 4000))
        step = 0.05
        args = (first, [first - step], [first + step],
                second, [second - step], [second + step], np.array([step]))
        settings = {"bounds": (-6.0, 6.0), "grid_size": 256, "bandwidth": 0.3}
        estimate = estimate_cross_fitted_control_fisher(*args, **settings)
        self.assertAlmostEqual(estimate["matrix"][0, 0], 1.0, delta=0.15)
        self.assertEqual(estimate["required_independent_banks"], 2)
        self.assertEqual(estimate["required_law_settings_per_radius"], 3)
        self.assertEqual(estimate["bandwidth"], 0.3)
        self.assertFalse(estimate["claim_ready"])
        with self.assertRaisesRegex(ValueError, "calibrated bandwidth"):
            estimate_cross_fitted_control_fisher(*args, **{**settings, "bandwidth": None})
        with self.assertRaisesRegex(ValueError, "fixed support"):
            estimate_cross_fitted_control_fisher(*args, **{**settings, "bounds": (-1.0, 1.0)})

    def test_invalid_gradient_banks_fail(self) -> None:
        grid = np.linspace(0.0, 1.0, 20)
        healthy = np.ones((2, grid.size))
        for malformed in (healthy[:, :-1], np.ones((1, grid.size)), healthy * np.nan):
            with self.assertRaises(ValueError):
                independent_score_cross_gram(grid, healthy, malformed)


class LyapunovEquivalenceTests(unittest.TestCase):
    def test_crossing_equivalent_to_one(self) -> None:
        beta = np.array([0.82, 0.90, 0.98, 1.06, 1.14])
        chi = 0.7 * (beta - 1.0)
        fit = lyapunov_crossing_equivalence(
            beta,
            chi,
            np.full(beta.size, 0.002),
            margin=0.04,
            bootstrap=500,
            seed=17,
        )
        self.assertTrue(fit["resolved"])
        self.assertTrue(fit["orientation_valid"])
        self.assertTrue(fit["equivalent"])
        self.assertAlmostEqual(fit["crossing_beta"], 1.0, places=12)

    def test_wrong_orientation_cannot_pass(self) -> None:
        beta = np.array([0.8, 0.9, 1.0, 1.1])
        chi = -(beta - 1.0)
        fit = lyapunov_crossing_equivalence(
            beta,
            chi,
            np.full(beta.size, 0.001),
            bootstrap=100,
        )
        self.assertFalse(fit["orientation_valid"])
        self.assertFalse(fit["equivalent"])


if __name__ == "__main__":
    unittest.main()
