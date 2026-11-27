"""Shared task-score and finite-support numerical checks."""
from __future__ import annotations

import math
import unittest

import numpy as np

from rstlib.core.mechanism_pilot import task_scores

class SharedNumericsTests(unittest.TestCase):


    def test_wide_support_is_geometric_null_not_finite_support_null(self):
        from rstlib.core.measurement import truncated_pareto_fisher
        loads = [truncated_pareto_fisher(b, 1, math.exp(100)) * b*b for b in (0.3, 0.5)]
        np.testing.assert_allclose(loads, 1, atol=1e-9)


    def test_task_score_has_fixed_reference_even_for_constant_short_window(self):
        target = np.ones((5, 2))
        np.testing.assert_allclose(task_scores(target, target, [1, 4]), [1, 1])
        np.testing.assert_allclose(task_scores(target, target * 0, [1, 4]), [0, 0.75])
        with self.assertRaises(ValueError):
            task_scores(target, target, [0, 1])


if __name__ == "__main__":
    unittest.main()
