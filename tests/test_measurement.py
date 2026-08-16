import unittest

import numpy as np

from rstlib.core.forced_spectrum import (
    time_constants_for_beta,
    truncated_pareto_beta_mle,
)
from rstlib.core.measurement import (
    fisher_information_kl,
    fit_gamma,
    gelr_effective_rates,
    paired_fisher_information,
    pooled_quadratic_fisher_fit,
    pooled_signed_response_fit,
    quadratic_fisher_fit,
    signed_response_fit,
    spectral_fisher_varlog,
    symmetric_kl_spectra,
    transport_time_constants,
    truncated_pareto_fisher,
    truncated_pareto_information_ratio,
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
        np.testing.assert_allclose(out["tau_gelr"], tau)
        self.assertGreater(float(np.ptp(out["gelr_amplitude"])), 0.0)
        self.assertAlmostEqual(
            float(np.exp(np.mean(np.log(out["gelr_amplitude"])))),
            1.0,
            places=12,
        )

    def test_transport_time_constant_matches_constant_gate_product(self) -> None:
        gate = 0.08
        gates = np.full((5, 17, 4), gate)
        tau = transport_time_constants(gates)
        expected = -1.0 / np.log1p(-gate)
        np.testing.assert_allclose(tau, np.full(4, expected), rtol=1e-12)


class SpectralFisherTests(unittest.TestCase):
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

    def test_paired_kl_recovers_local_fisher_order(self) -> None:
        beta, delta = 0.6, 0.03
        a = _pareto_samples(beta, 200000, seed=10)
        b = _pareto_samples(beta + delta, 200000, seed=11)
        kl = symmetric_kl_spectra(a, b, n_bins=80)
        estimate = paired_fisher_information(np.array([delta]), np.array([kl]))
        self.assertGreater(estimate, 0.0)
        self.assertAlmostEqual(estimate, 1.0 / beta**2, delta=1.5)

    def test_paired_fisher_respects_average_symmetric_kl_convention(self) -> None:
        fisher = 3.5
        delta_betas = np.array([0.02, -0.04, 0.07])
        # symmetric_kl_spectra returns the average of the two directed KLs,
        # whose local expansion is 0.5 * I * (delta beta)^2.
        symmetric_kls = 0.5 * fisher * delta_betas**2
        estimate = paired_fisher_information(delta_betas, symmetric_kls)
        self.assertAlmostEqual(estimate, fisher, places=12)

    def test_quadratic_fisher_fit_recovers_slope_and_noise_floor(self) -> None:
        fisher = 7.5
        floor = 2.0e-5
        delta_betas = np.array([0.002, 0.004, 0.006, 0.008])
        symmetric_kls = 0.5 * (fisher * delta_betas**2 + floor)
        fit = quadratic_fisher_fit(delta_betas, symmetric_kls)
        self.assertTrue(fit["resolved"])
        self.assertEqual(fit["num_scales"], 4)
        self.assertAlmostEqual(fit["fisher"], fisher, places=10)
        self.assertAlmostEqual(fit["intercept"], floor, places=12)
        self.assertAlmostEqual(fit["relative_rmse"], 0.0, places=12)
        self.assertAlmostEqual(fit["r_squared"], 1.0, places=12)

    def test_quadratic_fisher_fit_requires_distinct_scales(self) -> None:
        fit = quadratic_fisher_fit(
            np.array([0.004, -0.004, 0.004]),
            np.array([1e-4, 1e-4, 1e-4]),
        )
        self.assertFalse(fit["resolved"])
        self.assertEqual(fit["num_scales"], 1)

    def test_signed_response_fit_recovers_broadening_derivative(self) -> None:
        spans = np.array([0.01, 0.02, 0.03, 0.04])
        derivative = -2.5
        delta_betas = derivative * spans + 3.0e-4
        fit = signed_response_fit(spans, delta_betas)
        self.assertTrue(fit["resolved"])
        self.assertTrue(fit["broadening"])
        self.assertAlmostEqual(fit["derivative"], derivative, places=12)
        self.assertAlmostEqual(fit["gain"], abs(derivative), places=12)
        self.assertAlmostEqual(
            fit["derivative_standard_error"], 0.0, places=12
        )
        self.assertAlmostEqual(fit["intercept"], 3.0e-4, places=12)
        self.assertAlmostEqual(fit["r_squared"], 1.0, places=12)

    def test_pooled_signed_response_uses_replicate_intercepts(self) -> None:
        spans = np.array([0.01, 0.02, 0.03, 0.04])
        derivative = -1.75
        groups = [derivative * spans + offset for offset in (0.002, -0.001, 0.0005)]
        fit = pooled_signed_response_fit([spans] * 3, groups)
        self.assertTrue(fit["broadening"])
        self.assertEqual(fit["num_replicates"], 3)
        self.assertAlmostEqual(fit["derivative"], derivative, places=12)
        self.assertAlmostEqual(
            fit["derivative_standard_error"], 0.0, places=12
        )
        self.assertAlmostEqual(fit["r_squared"], 1.0, places=12)

    def test_pooled_fisher_fit_uses_replicate_specific_floors(self) -> None:
        fisher = 6.0
        delta_betas = np.array([0.008, 0.012, 0.016, 0.020])
        floors = (2.0e-5, 8.0e-5, 1.5e-4)
        kl_groups = [
            0.5 * (fisher * delta_betas**2 + floor) for floor in floors
        ]
        fit = pooled_quadratic_fisher_fit(
            [delta_betas] * len(floors), kl_groups
        )
        self.assertTrue(fit["resolved"])
        self.assertEqual(fit["num_replicates"], 3)
        self.assertAlmostEqual(fit["fisher"], fisher, places=8)
        self.assertAlmostEqual(fit["r_squared"], 1.0, places=10)
        np.testing.assert_allclose(fit["intercepts"], floors, rtol=1e-7)

    def test_kde_kl_resolves_sub_bin_spectral_shift(self) -> None:
        tau = np.exp(np.linspace(0.0, 4.0, 64))
        shifted = tau * np.exp(0.01)
        value = symmetric_kl_spectra(
            tau, shifted, method="kde", log_bounds=(0.0, 4.1), kde_grid_size=128
        )
        self.assertGreater(value, 0.0)


if __name__ == "__main__":
    unittest.main()
