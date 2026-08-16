import unittest

from rstlib.core.math_utils import loglog_slope
from rstlib.core.reduced_reference import metrics_for_beta


class ReducedReferenceTests(unittest.TestCase):
    def test_reach_fisher_stability_slope_matches_theory(self) -> None:
        gamma = 2.5
        rows = [
            metrics_for_beta(
                beta=beta,
                gamma=gamma,
                alpha_jump=1.5,
                sample_size_n=4096,
            )
            for beta in (0.20, 0.30, 0.45, 0.70, 0.90)
        ]
        slope = loglog_slope(
            [row["fisher_stability"] for row in rows],
            [row["reach"] for row in rows],
        )
        self.assertAlmostEqual(slope, -1.0 / gamma, places=12)

    def test_metrics_validate_parameters(self) -> None:
        with self.assertRaises(ValueError):
            metrics_for_beta(beta=0.0, gamma=2.5, alpha_jump=1.5, sample_size_n=1024)
        with self.assertRaises(ValueError):
            metrics_for_beta(beta=0.5, gamma=0.0, alpha_jump=1.5, sample_size_n=1024)
        with self.assertRaises(ValueError):
            metrics_for_beta(beta=0.5, gamma=2.5, alpha_jump=1.0, sample_size_n=1024)


if __name__ == "__main__":
    unittest.main()
