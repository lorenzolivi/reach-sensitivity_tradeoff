from __future__ import annotations

import unittest

import numpy as np

from rstlib.core.measurement import truncated_pareto_fisher
from rstlib.core.strategy_comparison import EXACT_LAW_ESTIMATOR, assert_matching_estimator_class, equal_kl_beta_target, select_strategies, truncated_pareto_symmetric_kl


class StrategySelectionTests(unittest.TestCase):
    def _candidate(self, index, beta, fisher, task, gain, valid=True):
        return {
            "control_index": index,
            "control_value": float(index + 1),
            "beta": beta,
            "reach": 1.0 / beta,
            "fisher_information": fisher,
            "fisher_stability": 1.0 / fisher,
            "task_score_selection": task,
            "steerability": gain,
            "steerability_lcb": gain,
            "instrument_valid": valid,
        }


    def test_truncated_pareto_kl_is_symmetric_and_has_finite_edge_limit(self):
        forward = truncated_pareto_symmetric_kl(0.2, 0.5, 1.0, 100.0)
        reverse = truncated_pareto_symmetric_kl(0.5, 0.2, 1.0, 100.0)
        edge = truncated_pareto_symmetric_kl(1.0e-12, 0.2, 1.0, 100.0)
        self.assertGreater(forward, 0.0)
        self.assertAlmostEqual(forward, reverse)
        self.assertTrue(np.isfinite(edge))
        self.assertEqual(
            truncated_pareto_symmetric_kl(0.4, 0.4, 1.0, 100.0), 0.0
        )
        beta = 0.4
        delta = 1.0e-4
        local_kl = truncated_pareto_symmetric_kl(
            beta, beta + delta, 1.0, 100.0
        )
        expected = 0.5 * truncated_pareto_fisher(
            beta, 1.0, 100.0
        ) * delta**2
        self.assertAlmostEqual(local_kl / expected, 1.0, places=3)

    def test_equal_kl_target_matches_registered_law_space_displacement(self):
        target = equal_kl_beta_target(
            0.2, 0.04, 1.0, 512.0, upper_beta=0.95
        )
        self.assertGreater(target, 0.2)
        self.assertAlmostEqual(
            truncated_pareto_symmetric_kl(0.2, target, 1.0, 512.0),
            0.04,
            places=10,
        )


    def test_kl_estimator_class_mismatch_fails_loudly(self):
        assert_matching_estimator_class(
            EXACT_LAW_ESTIMATOR,
            EXACT_LAW_ESTIMATOR,
            context="matched test",
        )
        with self.assertRaisesRegex(ValueError, "estimator-class mismatch"):
            assert_matching_estimator_class(
                "different_estimator",
                EXACT_LAW_ESTIMATOR,
                context="regression guard",
            )

    def test_both_strategies_use_the_same_task_feasible_domain(self):
        candidates = [
            self._candidate(0, 0.10, 100.0, 0.40, 0.01),  # largest I, task-infeasible
            self._candidate(1, 0.20, 25.0, 0.80, 0.02),
            self._candidate(2, 0.40, 6.25, 0.82, 0.20),
        ]
        selection = select_strategies(candidates, {
            "task_min_score": 0.70,
            "fisher_information_cap": 10.0,
            "steerability_floor": 0.10,
            "upper_beta_margin": 0.05,
            "allow_diagnostic_selection": False,
        })
        self.assertEqual(selection["fisher"]["control_index"], 1)
        self.assertEqual(selection["rsb"]["control_index"], 2)
        self.assertTrue(selection["selection_certified"])
        self.assertFalse(selection["candidates"][0]["common_feasible"])

    def test_diagnostic_fallback_cannot_certify_rsb(self):
        candidates = [
            self._candidate(0, 0.20, 8.0, 0.80, 0.0),
            self._candidate(1, 0.40, 4.0, 0.82, 0.0),
        ]
        selection = select_strategies(candidates, {
            "task_min_score": 0.70,
            "fisher_information_cap": 10.0,
            "steerability_floor": 0.10,
            "upper_beta_margin": 0.05,
            "allow_diagnostic_selection": True,
        })
        self.assertEqual(selection["status"], "diagnostic_rsb_fallback")
        self.assertFalse(selection["selection_certified"])
        self.assertIsNotNone(selection["rsb"])


if __name__ == "__main__":
    unittest.main()
