import unittest

from diagnostics.fisher_scaling.model import (
    evaluate_fisher_scaling_bracket,
    fit_power_law_exponent,
    tail_score_second_moment,
)


class FisherScalingDiagnosticTests(unittest.TestCase):
    def test_canonical_numeric_fisher_matches_beta_inverse_square(self) -> None:
        for beta in (0.01, 0.05, 0.2):
            numeric = tail_score_second_moment(
                beta,
                1.0,
                cutoff=0.0,
                num_points=20_001,
            )
            exact = beta ** -2.0
            self.assertLess(abs(numeric - exact) / exact, 1.0e-5)

    def test_numerical_fit_recovers_gamma_three_minus_a(self) -> None:
        result = evaluate_fisher_scaling_bracket(
            a_values=(0.0, 0.5, 1.0),
            beta_min=1.0e-4,
            beta_max=2.0e-2,
            fit_beta_max=5.0e-3,
            num_beta=24,
            coarse_points=2_001,
            fine_points=10_001,
        )
        for row in result["fit_rows"]:
            self.assertLess(float(row["absolute_error"]), 3.0e-3)
            self.assertGreater(float(row["r_squared"]), 0.99999)
        self.assertTrue(
            result["summary"]["all_estimates_inside_bracket_with_tolerance"]
        )

    def test_power_law_fit_rejects_nonpositive_values(self) -> None:
        with self.assertRaises(ValueError):
            fit_power_law_exponent([0.1, 0.2, 0.3], [1.0, 0.0, 2.0])


if __name__ == "__main__":
    unittest.main()
