import unittest

import numpy as np

from rstlib.core.learnability import (
    effective_rank,
    horizon_inv_beta_slope,
    horizon_logN_slope,
    kappa_alpha,
    learnability_horizon,
    random_feature_decoder_r2,
)


def _clean_delay_line(u, D):
    """states[t,k] = u_{t-(k+1)}, k=0..D-1 (full-rank, lags 1..D perfectly present)."""
    T = len(u); X = np.zeros((T, D))
    for k in range(D):
        d = k + 1; X[d:, k] = u[:-d]
    return X


def _graded_delay_substrate(u, H, R, decay=0.03, noise=0.6, seed=0):
    """High-rank substrate: each unit is a random lag-mixture over lags 1..R with
    amplitude decaying in lag, plus noise. Higher lags are weaker -> resolving them
    needs more samples (sample-limited), and a larger reach R makes more lags
    present. The correct substrate for a *decoding* horizon (unlike a leaky bank)."""
    rng = np.random.default_rng(seed)
    T = len(u); lags = np.arange(1, R + 1)
    amp = np.exp(-decay * lags)
    C = rng.standard_normal((H, R)) * amp[None, :]
    Ufull = np.stack([np.concatenate([np.zeros(l), u[:T - l]]) for l in lags], axis=1)
    return Ufull @ C.T + noise * rng.standard_normal((T, H))


class LearnabilityTests(unittest.TestCase):
    def test_effective_rank_distinguishes_full_and_rank1(self) -> None:
        rng = np.random.default_rng(0)
        full = rng.standard_normal((2000, 32))
        self.assertGreater(effective_rank(full), 20.0)
        v = rng.standard_normal((2000, 1)); w = rng.standard_normal((1, 32))
        rank1 = v @ w + 1e-6 * rng.standard_normal((2000, 32))
        self.assertLess(effective_rank(rank1), 2.0)

    def test_decoder_recovers_nonlinear_target_not_noise(self) -> None:
        rng = np.random.default_rng(1)
        X = rng.standard_normal((4000, 12))
        y = np.tanh(X[:, 0] + 0.5 * X[:, 1]) + 0.3 * X[:, 2] * X[:, 3]
        n = 2000
        r2 = random_feature_decoder_r2(X[:n], y[:n], X[n:], y[n:], n_features=400, feature_scale=0.5, ridge=1e-2)
        self.assertGreater(r2, 0.6)
        ynoise = rng.standard_normal(4000)
        r2n = random_feature_decoder_r2(X[:n], ynoise[:n], X[n:], ynoise[n:], n_features=400, feature_scale=0.5, ridge=1e-2)
        self.assertLess(r2n, 0.15)

    def test_horizon_recovers_clean_delay_line_length(self) -> None:
        rng = np.random.default_rng(2)
        u = rng.standard_normal(4000)
        X = _clean_delay_line(u, D=10)
        out = learnability_horizon(
            X, u, sample_budget_N=700, lags=list(range(1, 21)),
            threshold=0.5, washout=25, n_features=300, feature_scale=0.3, ridge=1e-2,
        )
        # lags 1..10 present, 11..20 absent -> horizon near 10
        self.assertGreaterEqual(out["h_n"], 8.0)
        self.assertLessEqual(out["h_n"], 12.0)

    def test_horizon_increases_with_sample_budget_and_reach(self) -> None:
        rng = np.random.default_rng(3)
        u = rng.standard_normal(9000)
        lags = sorted({int(d) for d in np.round(np.geomspace(1, 120, 20)) if d >= 1})
        # (a) sample-limited: more samples -> longer resolvable horizon
        Xr = _graded_delay_substrate(u, H=128, R=120, seed=3)
        self.assertGreater(effective_rank(Xr), 10.0)  # high-rank substrate
        h_small = learnability_horizon(Xr, u, 400, lags, washout=130, n_features=300)["h_n"]
        h_large = learnability_horizon(Xr, u, 2500, lags, washout=130, n_features=300)["h_n"]
        self.assertGreater(h_large, h_small)
        # (b) reach-sensitive: larger reach R -> longer horizon at fixed N
        Xlow = _graded_delay_substrate(u, H=128, R=40, seed=4)
        Xhigh = _graded_delay_substrate(u, H=128, R=120, seed=4)
        h_lowR = learnability_horizon(Xlow, u, 1500, lags, washout=130, n_features=300)["h_n"]
        h_highR = learnability_horizon(Xhigh, u, 1500, lags, washout=130, n_features=300)["h_n"]
        self.assertGreater(h_highR, h_lowR)

    def test_scaling_fits_recover_planted_exponents(self) -> None:
        # Synthetic H_N = N^{1/(kappa_alpha beta)} : the two parameter-free slopes.
        alpha = 1.5; ka = kappa_alpha(alpha); N = 10000
        betas = [0.25, 0.4, 0.55, 0.7, 0.85]
        log_hn_fixed_N = [(np.log(N) / (ka * b)) for b in betas]
        self.assertAlmostEqual(horizon_inv_beta_slope(betas, log_hn_fixed_N), np.log(N) / ka, places=6)
        beta0 = 0.5; Ns = [1000, 4000, 16000, 64000]
        log_hn_fixed_beta = [(np.log(n) / (ka * beta0)) for n in Ns]
        self.assertAlmostEqual(horizon_logN_slope(Ns, log_hn_fixed_beta), 1.0 / (ka * beta0), places=6)


if __name__ == "__main__":
    unittest.main()
