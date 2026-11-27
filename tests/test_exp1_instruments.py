import unittest

import numpy as np

from rstlib.core.measurement import spectral_fisher_varlog, truncated_pareto_fisher


class ScalarFisherTests(unittest.TestCase):
    def test_analytic_uniform_transition_against_quadrature(self):
        z, w = np.polynomial.legendre.leggauss(192)
        for c in (1., 4., np.log(1e6), 32.):
            for x in (0., 1e-9, 1e-6, 2e-6, .001, .1, .100000001, 1., 30., 100.):
                y = (z+1)*c/2
                p = w*np.exp(-x*y/c)
                p /= p.sum()
                truth = p @ (y-p@y)**2
                result = truncated_pareto_fisher(x/c, 1., np.exp(c))
                self.assertGreater(result, 0.)
                self.assertAlmostEqual(result/truth, 1., delta=2e-10)

    def test_scalar_validation_does_not_drop_bad_data(self):
        for tau in ([1., np.inf], [1., np.nan], [-1., 1., 2.], [0., 1., 2.], [1.]):
            with self.assertRaises(ValueError):
                spectral_fisher_varlog(tau, 1.)
        for bound in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                spectral_fisher_varlog([1., 2.], bound)
        for args in ((-.1,1.,2.), (.1,0.,2.), (.1,2.,1.), (np.nan,1.,2.)):
            with self.assertRaises(ValueError):
                truncated_pareto_fisher(*args)

    def test_extreme_scale_invariance_without_ratio_overflow(self):
        tau = np.array([1e100, 1e101, 1e102])
        self.assertAlmostEqual(spectral_fisher_varlog(tau, 1e-300),
                               np.var(np.log(tau)), places=9)


if __name__ == "__main__":
    unittest.main()
