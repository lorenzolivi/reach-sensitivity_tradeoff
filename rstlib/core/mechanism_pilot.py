"""Shared variance-normalized task score for the trained-network experiments."""

from __future__ import annotations

import numpy as np

TASK_CLAIM_CONTRACT = "shared_requirement_then_maintenance_then_parity"


def task_scores(targets: np.ndarray, predictions: np.ndarray, variances: list[float]) -> np.ndarray:
    """Variance-normalized skill; the reference is fixed, not fitted per window."""
    target, prediction, variance = np.asarray(targets), np.asarray(predictions), np.asarray(variances)
    if target.shape != prediction.shape or target.ndim != 2 or target.shape[1:] != variance.shape or np.any(variance <= 0):
        raise ValueError("task arrays and positive reference variances must match")
    return 1 - np.mean((target - prediction)**2, axis=0) / variance
