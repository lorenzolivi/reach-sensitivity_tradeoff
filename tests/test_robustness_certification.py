"""Targeted tests for the split placement certification and floor censoring."""

import unittest

import numpy as np

from rstlib.experiments.robustness_rnn import _baseline_valid, _finite_median


def _healthy_baseline(**overrides) -> dict:
    baseline = {
        "beta_hat": 0.4,
        "measurement_stationary": True,
        "effective_rank": 8.0,
        "support_fraction": 1.0,
        "lambda_ratio": 2.0,
        "boundary_hit_fraction": 0.0,
        "active_mask_fallback": False,
        "beta_measurement_samples": [0.39, 0.41, 0.40, 0.42],
    }
    baseline.update(overrides)
    return baseline


def _cfg(**overrides) -> dict:
    cfg = {
        "min_effective_rank": 3.0,
        "min_support_fraction": 0.8,
        "max_lambda_ratio": 50.0,
        "max_boundary_hit_fraction": 0.05,
        "maximum_law_floor_fraction": 0.25,
    }
    cfg.update(overrides)
    return cfg


class BaselineFloorCensoringTests(unittest.TestCase):
    def test_healthy_baseline_passes(self) -> None:
        valid, reasons = _baseline_valid(_healthy_baseline(), 0.8, _cfg())
        self.assertTrue(valid)
        self.assertEqual(reasons, "")

    def test_floor_pinned_snapshots_are_censored(self) -> None:
        baseline = _healthy_baseline(
            beta_measurement_samples=[1.0e-13, 1.0e-13, 0.40, 0.41],
        )
        valid, reasons = _baseline_valid(baseline, 0.8, _cfg())
        self.assertFalse(valid)
        self.assertIn("law_floor_censored", reasons)

    def test_floor_fraction_at_threshold_is_not_censored(self) -> None:
        baseline = _healthy_baseline(
            beta_measurement_samples=[1.0e-13, 0.40, 0.41, 0.42],
        )
        valid, reasons = _baseline_valid(baseline, 0.8, _cfg())
        self.assertTrue(valid)
        self.assertNotIn("law_floor_censored", reasons)

    def test_missing_samples_fall_back_to_beta_hat(self) -> None:
        pinned = _healthy_baseline(
            beta_hat=1.0e-13, beta_measurement_samples=[],
        )
        valid, reasons = _baseline_valid(pinned, 0.8, _cfg())
        self.assertFalse(valid)
        self.assertIn("law_floor_censored", reasons)


class FiniteMedianTests(unittest.TestCase):
    def test_median_over_finite_strategy_rows(self) -> None:
        rows = [
            {"strategy": "fisher", "law_placement_kl": 0.01},
            {"strategy": "fisher", "law_placement_kl": float("nan")},
            {"strategy": "fisher", "law_placement_kl": 0.03},
            {"strategy": "rsb", "law_placement_kl": 0.5},
        ]
        self.assertAlmostEqual(
            _finite_median(rows, "fisher", "law_placement_kl"), 0.02
        )
        self.assertAlmostEqual(
            _finite_median(rows, "rsb", "law_placement_kl"), 0.5
        )

    def test_no_finite_values_returns_none(self) -> None:
        rows = [{"strategy": "fisher", "law_placement_kl": float("nan")}]
        self.assertIsNone(_finite_median(rows, "fisher", "law_placement_kl"))


if __name__ == "__main__":
    unittest.main()
