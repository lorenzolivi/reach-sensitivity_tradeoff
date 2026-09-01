import unittest

import numpy as np

from rstlib.core.front_instruments import (
    fit_psd_fisher_matrix,
    friedman_rafsky_divergence_1d,
    lyapunov_crossing_equivalence,
)


class FriedmanRafskyTests(unittest.TestCase):
    def test_separated_samples_have_large_divergence(self) -> None:
        first = np.linspace(-2.0, -1.0, 100)
        second = np.linspace(1.0, 2.0, 100)
        estimate = friedman_rafsky_divergence_1d(first, second)
        self.assertGreater(estimate["divergence"], 0.95)
        self.assertEqual(estimate["cross_edges"], 1)
        self.assertEqual(estimate["quadratic_response"], 2.0 * estimate["divergence"])

    def test_interleaved_samples_are_near_the_null(self) -> None:
        pooled = np.linspace(-1.0, 1.0, 200)
        estimate = friedman_rafsky_divergence_1d(pooled[::2], pooled[1::2])
        self.assertLess(estimate["divergence"], 0.02)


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
        fit = fit_psd_fisher_matrix(directions, 0.5 * q)
        self.assertTrue(fit["resolved"])
        np.testing.assert_allclose(fit["matrix"], truth, rtol=1e-10, atol=1e-10)
        self.assertAlmostEqual(fit["relative_rmse"], 0.0, places=10)
        self.assertGreater(fit["determinant"], 0.0)

    def test_requires_full_quadratic_design_rank(self) -> None:
        directions = np.array([[0.1, 0.0], [0.2, 0.0], [-0.1, 0.0]])
        fit = fit_psd_fisher_matrix(directions, np.array([0.01, 0.04, 0.01]))
        self.assertFalse(fit["resolved"])
        self.assertLess(fit["design_rank"], 3)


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
