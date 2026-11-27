"""Distinguish the fitted information metric from measured log-time variance."""

import unittest
import numpy as np
from rstlib.core.measurement import truncated_pareto_fisher
from rstlib.core.rnn_command import fitted_law, FISHER_CONTRACT
from rstlib.core.strategy_comparison import truncated_pareto_symmetric_kl
from rstlib.experiments import rnn_command as rnn
from test_rnn_command import tiny_config


class MetricRevisionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = rnn.resolved_config(tiny_config())

    def test_distinct_objects_and_exact_fitted_metric_curvature(self):
        row = fitted_law(np.exp(np.linspace(0.1, 4, 1024)), self.cfg)
        b = row["beta_hat"]
        info = truncated_pareto_fisher(b, 1, 10000)
        self.assertEqual(row["fisher_contract"], FISHER_CONTRACT)
        self.assertEqual(row["fitted_fisher_information"], info)
        self.assertEqual(row["empirical_tilt_information"], row["fisher_information"])
        self.assertAlmostEqual(row["variance_ratio"], row["empirical_tilt_information"] / info)
        self.assertGreater(abs(row["variance_ratio"] - 1), 0.1)
        h = 1e-5
        self.assertAlmostEqual(2 * truncated_pareto_symmetric_kl(b, b + h, 1, 10000) / h**2,
                               info, delta=0.001)


if __name__ == "__main__":
    unittest.main()
