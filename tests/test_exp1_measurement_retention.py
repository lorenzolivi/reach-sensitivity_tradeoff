"""Degenerate tails are observations, never successful fits or skipped samples."""
import unittest

import numpy as np

from rstlib.core.forced_spectrum import beta_estimator, beta_fit_diagnostic, UnresolvedSpectrumError


class TailRetentionTests(unittest.TestCase):

    def test_undefined_tail_is_not_replaced_by_the_beta_floor(self):
        kwargs = dict(tail_fraction=.15, method='truncated_tail_mle', tau_min=1., tau_max=1e6)
        with self.assertRaises(UnresolvedSpectrumError):
            beta_estimator([1e6]*32, **kwargs)
        value, status = beta_fit_diagnostic([1e6]*32, **kwargs)
        self.assertTrue(np.isnan(value))
        self.assertIn('zero support width', status)
        value, status = beta_fit_diagnostic([10.]*27 + [5e5, 9e5, 9.9e5, 1e6, 1e6], **kwargs)
        self.assertEqual(value, 1e-12)
        self.assertEqual(status, 'floor_censored')
        with self.assertRaises(ValueError):
            beta_fit_diagnostic([10.]*32, **{**kwargs, 'tail_fraction': 2.})


if __name__ == '__main__':
    unittest.main()
