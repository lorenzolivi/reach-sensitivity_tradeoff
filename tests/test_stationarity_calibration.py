import unittest

import numpy as np

from rstlib.core.measurement import empirical_ks_distance


class StationarityCalibrationTests(unittest.TestCase):


    def test_empirical_ks_detects_distribution_shift(self):
        rng = np.random.default_rng(12)
        baseline = np.exp(rng.normal(2.0, 0.4, size=4000))
        same = np.exp(rng.normal(2.0, 0.4, size=4000))
        shifted = np.exp(rng.normal(3.0, 0.4, size=4000))
        self.assertLess(empirical_ks_distance(baseline, same), 0.05)
        self.assertGreater(empirical_ks_distance(baseline, shifted), 0.70)


if __name__ == "__main__":
    unittest.main()
