import unittest

import numpy as np

from rstlib.core.mesoscopic_diagnostics import empirical_closure_root, empirical_residual_symbol, residual_increment_diagnostics


class MesoscopicDiagnosticsTests(unittest.TestCase):

    def test_zero_residual_recovers_drift_diffusion_root(self):
        increments = np.zeros(128)
        root = empirical_closure_root(
            increments, kappa=2.5e-4, eta_g=5.0e-4, beta_max=2.0
        )
        self.assertAlmostEqual(root, 0.5, places=8)


    def test_centering_removes_constant_optimizer_drift(self):
        increments = np.full(100, 0.02)
        self.assertAlmostEqual(empirical_residual_symbol(0.7, increments), 0.0)

    def test_residual_diagnostics_are_finite(self):
        rng = np.random.default_rng(4)
        increments = rng.normal(0.0, 0.01, size=2000)
        result = residual_increment_diagnostics(
            increments, beta_hat=0.4, kappa=2.5e-4, eta_g=5.0e-4
        )
        self.assertEqual(result["residual_increment_count"], 2000)
        self.assertGreater(result["residual_increment_std"], 0.0)
        self.assertTrue(np.isfinite(result["empirical_closure_beta"]))


if __name__ == "__main__":
    unittest.main()
