import math
import unittest

from rstlib.core.forced_spectrum import (
    hill_beta_estimator,
    random_matched_quantiles,
    time_constants_from_quantiles,
    truncated_tail_pareto_beta_mle,
    truncated_pareto_quantile,
)


class ForcedSpectrumTests(unittest.TestCase):
    def test_truncated_pareto_quantile_is_monotone(self) -> None:
        qs = [
            truncated_pareto_quantile(u, beta=0.7, tau_min=1.0, tau_max=100.0)
            for u in (0.1, 0.3, 0.6, 0.9)
        ]
        self.assertEqual(qs, sorted(qs))
        self.assertGreaterEqual(qs[0], 1.0)
        self.assertLessEqual(qs[-1], 100.0)

    def test_seeded_quantiles_are_reproducible(self) -> None:
        first = random_matched_quantiles(16, seed=123)
        second = random_matched_quantiles(16, seed=123)
        third = random_matched_quantiles(16, seed=456)
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)
        self.assertEqual(first, sorted(first))

    def test_hill_estimator_recovers_planted_beta(self) -> None:
        beta = 0.55
        quantiles = random_matched_quantiles(8192, seed=11)
        taus = time_constants_from_quantiles(
            beta=beta,
            quantiles=quantiles,
            tau_min=1.0,
            tau_max=100_000.0,
        )
        beta_hat = hill_beta_estimator(taus, tail_fraction=0.1)
        self.assertTrue(math.isfinite(beta_hat))
        self.assertLess(abs(beta_hat - beta), 0.10)

    def test_truncated_tail_mle_ignores_a_non_pareto_body(self) -> None:
        beta = 0.45
        quantiles = random_matched_quantiles(8192, seed=17)
        tail = time_constants_from_quantiles(
            beta=beta,
            quantiles=quantiles,
            tau_min=20.0,
            tau_max=5000.0,
        )
        # A compact body is not part of the asymptotic Pareto model.
        samples = [1.0 + 18.0 * i / 8191 for i in range(8192)] + tail
        beta_hat = truncated_tail_pareto_beta_mle(
            samples,
            tail_fraction=0.30,
            tau_min=1.0,
            tau_max=5000.0,
        )
        self.assertAlmostEqual(beta_hat, beta, delta=0.05)


if __name__ == "__main__":
    unittest.main()
