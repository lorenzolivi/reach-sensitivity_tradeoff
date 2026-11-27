import unittest

import numpy as np

from rstlib.core.forced_spectrum import (
    time_constants_for_beta,
    truncated_pareto_beta_mle,
)
from rstlib.core.measurement import spectral_fisher_varlog, transport_time_constants, truncated_pareto_fisher, truncated_pareto_information_ratio


def _pareto_samples(beta, n, tau_min=1.0, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    return tau_min * (1.0 - u) ** (-1.0 / beta)


class MeasurementTests(unittest.TestCase):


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


    def test_transport_time_constant_matches_constant_gate_product(self) -> None:
        gate = 0.08
        gates = np.full((5, 17, 4), gate)
        tau = transport_time_constants(gates)
        expected = -1.0 / np.log1p(-gate)
        np.testing.assert_allclose(tau, np.full(4, expected), rtol=1e-12)


class SpectralFisherTests(unittest.TestCase):
    def test_varlog_is_empirical_tilt_information_not_fitted_pareto_information(self) -> None:
        log_tau = np.array([0.0, 0.0, 4.0, 4.0])
        estimate = spectral_fisher_varlog(np.exp(log_tau), tau_min=1.0)
        self.assertAlmostEqual(estimate, 4.0)
        self.assertGreater(estimate, 4.0**2 / 12.0)
        # Normalization Hessian of the empirical exponential-tilt family.
        step = 1e-4
        log_z_plus = np.log(np.mean(np.exp(-step * log_tau)))
        log_z_minus = np.log(np.mean(np.exp(step * log_tau)))
        self.assertAlmostEqual((log_z_plus + log_z_minus) / step**2, estimate, places=6)

    def test_varlog_increases_toward_small_beta(self) -> None:
        # I(beta) = Var(log tau) grows as beta -> 0 (broader spectrum).
        i_small = spectral_fisher_varlog(_pareto_samples(0.30, 60000, seed=1), tau_min=1.0)
        i_large = spectral_fisher_varlog(_pareto_samples(0.70, 60000, seed=2), tau_min=1.0)
        self.assertGreater(i_small, i_large)

    def test_varlog_matches_untruncated_pareto(self) -> None:
        # For an (effectively untruncated) Pareto, Var(log tau) ~ 1/beta^2.
        beta = 0.5
        i = spectral_fisher_varlog(_pareto_samples(beta, 200000, seed=3), tau_min=1.0)
        self.assertAlmostEqual(i, 1.0 / beta**2, delta=0.6)

    def test_truncated_pareto_fisher_diverges_and_saturates(self) -> None:
        # Increasing in 1/beta in the divergence regime; saturates at c^2/12 as beta->0.
        import math
        tmin, tmax = 1.0, 20000.0
        c = math.log(tmax / tmin)
        self.assertGreater(truncated_pareto_fisher(0.30, tmin, tmax),
                           truncated_pareto_fisher(0.60, tmin, tmax))
        self.assertAlmostEqual(truncated_pareto_fisher(1e-9, tmin, tmax), c * c / 12.0, places=3)

    def test_truncation_ratio_is_controlled_by_beta_c(self) -> None:
        # beta*c >> 1 approaches the untruncated Fisher information; beta*c << 1
        # lies in the finite-support saturation regime.
        ratio_wide = truncated_pareto_information_ratio(0.5, 1.0, np.exp(16.0))
        ratio_narrow = truncated_pareto_information_ratio(0.05, 1.0, np.exp(2.0))
        self.assertGreater(ratio_wide, 0.97)
        self.assertLess(ratio_narrow, 0.01)


if __name__ == "__main__":
    unittest.main()
