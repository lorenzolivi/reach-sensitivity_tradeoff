import unittest

import numpy as np

from rstlib.forced_spectrum import (
    time_constants_for_beta,
    truncated_pareto_beta_mle,
)
from rstlib.measurement import (
    fisher_information_kl,
    fit_gamma,
    gelr_effective_rates,
)


def _pareto_samples(beta, n, tau_min=1.0, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    return tau_min * (1.0 - u) ** (-1.0 / beta)


class MeasurementTests(unittest.TestCase):
    def test_fisher_information_decreases_with_beta(self) -> None:
        # I(beta) ~ beta^{-gamma} is decreasing in beta; the KL estimator must
        # reproduce that sign on measured spectra.
        d = 0.05
        i_small = fisher_information_kl(
            _pareto_samples(0.30, 40000, seed=1),
            _pareto_samples(0.30 + d, 40000, seed=2),
            0.30, 0.30 + d,
        )
        i_large = fisher_information_kl(
            _pareto_samples(0.70, 40000, seed=3),
            _pareto_samples(0.70 + d, 40000, seed=4),
            0.70, 0.70 + d,
        )
        self.assertGreater(i_small, 0.0)
        self.assertGreater(i_large, 0.0)
        self.assertGreater(i_small, i_large)

    def test_fit_gamma_recovers_exponent(self) -> None:
        gamma_true = 2.5
        betas = [0.2, 0.3, 0.45, 0.7, 0.9]
        fishers = [b ** (-gamma_true) for b in betas]
        self.assertAlmostEqual(fit_gamma(betas, fishers), gamma_true, places=6)

    def test_truncated_pareto_mle_recovers_controlled_spectrum(self) -> None:
        # The finite RNN spectrum is truncated by construction, so the MLE,
        # not Hill's unbounded-tail estimator, is the calibrated beta estimator.
        for beta in (0.25, 0.5, 0.85):
            tau = time_constants_for_beta(
                beta=beta,
                hidden_size=2048,
                tau_min=1.0,
                tau_max=2000.0,
            )
            beta_hat = truncated_pareto_beta_mle(tau, tau_min=1.0, tau_max=2000.0)
            self.assertAlmostEqual(beta_hat, beta, delta=0.02)

    def test_gelr_uniform_lambda_is_identity(self) -> None:
        tau = np.array([1.0, 5.0, 30.0, 200.0])
        out = gelr_effective_rates(tau, np.full_like(tau, 7.0))
        self.assertAlmostEqual(out["lambda_ratio"], 1.0, places=9)
        np.testing.assert_allclose(out["tau_gelr"], tau, rtol=1e-9)

    def test_gelr_spread_lambda_reported(self) -> None:
        tau = np.array([1.0, 5.0, 30.0, 200.0])
        lam = np.array([0.5, 1.0, 2.0, 4.0])
        out = gelr_effective_rates(tau, lam)
        self.assertGreater(out["lambda_ratio"], 1.0)
        self.assertEqual(out["lambda_min"], 0.5)
        self.assertEqual(out["lambda_max"], 4.0)


if __name__ == "__main__":
    unittest.main()
