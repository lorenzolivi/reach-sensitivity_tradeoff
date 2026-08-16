import unittest

import numpy as np

from rstlib.core.operational import (
    covariance_maintenance_load,
    linearized_placement_effort,
    loglog_exponent,
    maintenance_load,
    maintenance_tolerance_radius,
)


class OperationalQuantitiesTests(unittest.TestCase):
    def test_linearized_placement_effort(self) -> None:
        self.assertAlmostEqual(linearized_placement_effort(0.2, 0.05), 4.0)
        self.assertEqual(linearized_placement_effort(0.2, 0.0), float("inf"))

    def test_maintenance_radius_and_load(self) -> None:
        self.assertAlmostEqual(maintenance_tolerance_radius(0.02, 4.0), 0.1)
        self.assertAlmostEqual(maintenance_load(0.01, 0.02), 0.5)

    def test_covariance_load_reduces_to_isotropic_formula(self) -> None:
        grad = np.array([3.0, 4.0])
        covariance = 0.04 * np.eye(2)
        value = covariance_maintenance_load(2.0, grad, covariance, 0.5)
        self.assertAlmostEqual(value, 2.0)

    def test_loglog_exponent(self) -> None:
        x = np.array([0.2, 0.3, 0.5, 0.8])
        y = 7.0 * x**1.75
        self.assertAlmostEqual(loglog_exponent(x, y), 1.75, places=10)

    def test_loglog_exponent_is_unresolved_without_x_variation(self) -> None:
        self.assertTrue(np.isnan(loglog_exponent(
            np.array([0.4, 0.4, 0.4]), np.array([1.0, 2.0, 3.0])
        )))


if __name__ == "__main__":
    unittest.main()
