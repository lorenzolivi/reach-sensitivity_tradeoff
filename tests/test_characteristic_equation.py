import math
import unittest

from rstlib.core.characteristic_equation import (
    CONTROL_KEYS,
    dphi_dbeta,
    grad_beta,
    has_positive_root,
    phi,
    solve_beta,
    steerability,
)


BASE_OMEGA = {
    "kappa": 2.0,
    "eta_g": 1.0,
    "eta_j": 1.0,
    "alpha_jump": 1.5,
    "lambda_temper": 2.0,
    "c_alpha": 1.0,
}


def _omega(**overrides):
    omega = dict(BASE_OMEGA)
    omega.update(overrides)
    return omega


class CharacteristicEquationTests(unittest.TestCase):
    def test_root_satisfies_characteristic_equation(self) -> None:
        beta = solve_beta(BASE_OMEGA)
        self.assertIsNotNone(beta)
        self.assertGreater(beta, 0.0)
        self.assertLess(beta, BASE_OMEGA["lambda_temper"])
        self.assertLess(abs(phi(beta, BASE_OMEGA)), 1e-8)

    def test_phi_is_convex_and_initial_slope_is_minus_kappa(self) -> None:
        # Phi'(0+) -> -kappa
        self.assertAlmostEqual(dphi_dbeta(1e-6, BASE_OMEGA), -BASE_OMEGA["kappa"], places=4)
        # strictly increasing derivative (convexity) across the domain
        betas = [0.2, 0.6, 1.0, 1.4, 1.8]
        slopes = [dphi_dbeta(b, BASE_OMEGA) for b in betas]
        self.assertEqual(slopes, sorted(slopes))

    def test_existence_threshold(self) -> None:
        self.assertTrue(has_positive_root(_omega(kappa=2.0)))     # anti-collapsed
        self.assertIsNotNone(solve_beta(_omega(kappa=2.0)))
        self.assertFalse(has_positive_root(_omega(kappa=8.0)))    # collapsed
        self.assertIsNone(solve_beta(_omega(kappa=8.0)))

    def test_ift_gradient_matches_finite_difference(self) -> None:
        omega = _omega(kappa=2.0)
        analytic = grad_beta(omega, CONTROL_KEYS)
        for key in CONTROL_KEYS:
            h = 1e-5 * max(1.0, abs(omega[key]))
            up = dict(omega); up[key] = omega[key] + h
            dn = dict(omega); dn[key] = omega[key] - h
            fd = (solve_beta(up) - solve_beta(dn)) / (2.0 * h)
            self.assertAlmostEqual(
                analytic[key], fd, delta=1e-3 * max(1.0, abs(fd)),
                msg=f"IFT vs FD mismatch for {key}: {analytic[key]} vs {fd}",
            )

    def test_decoupling_steerability_vanishes_as_beta_small(self) -> None:
        # Sweep eta_j upward at fixed kappa. This is the regular-broadening
        # route: beta decreases because the quadratic jump coefficient grows,
        # not because the restoring drift kappa is turned off.
        gamma = 2.5
        rows = []
        for eta_j in (1, 2, 5, 10, 20, 50, 100):
            omega = _omega(kappa=1.0, eta_j=eta_j)
            beta = solve_beta(omega)
            if beta is None:
                continue
            rows.append((beta, steerability(omega), beta ** (-gamma)))
        rows.sort()  # ascending beta
        betas = [r[0] for r in rows]
        steer = [r[1] for r in rows]
        fisher = [r[2] for r in rows]
        self.assertEqual(betas, sorted(betas))
        # steerability is smallest at the smallest beta (broadening edge)
        self.assertEqual(min(steer), steer[0])
        # Fisher information is largest at the smallest beta
        self.assertEqual(max(fisher), fisher[0])
        # and steerability genuinely trends to small values there
        self.assertLess(steer[0], steer[-1])


if __name__ == "__main__":
    unittest.main()
