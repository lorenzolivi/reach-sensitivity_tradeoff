"""Small artifact readers and whole-seed summaries shared by paper analyses."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np

from rstlib.core.strategy_comparison import _bootstrap_mean_bounds


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                pass
    return rows


def estimate(values: list[float], cfg: dict, seed: int, threshold: float | None = None) -> dict:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    bounds = _bootstrap_mean_bounds(x, cfg["confidence"], cfg["bootstrap"], seed)
    ci, lower = bounds if bounds is not None else (None, None)
    result = {"estimate": float(x.mean()) if len(x) else None,
              "confidence_interval": list(ci) if ci is not None else None,
              "one_sided_lower_bound": lower, "n_independent_seeds": len(x)}
    if threshold is not None:
        p = None
        if len(x) >= cfg["minimum_evaluation_seeds"] and np.std(x) > 0:
            rng = np.random.default_rng(seed + 17)
            null_means = (x - x.mean())[rng.integers(len(x), size=(cfg["bootstrap"], len(x)))].mean(axis=1)
            p = float((1 + np.sum(null_means >= x.mean() - threshold)) / (cfg["bootstrap"] + 1))
        result.update(null_boundary=threshold, centered_bootstrap_one_sided_p=p,
                      p_resolution_floor=1 / (cfg["bootstrap"] + 1),
                      p_at_resolution_floor=bool(p is not None and p == 1 / (cfg["bootstrap"] + 1)),
                      p_scope="approximate whole-seed centered bootstrap; pilot only, not an exact small-n test")
    return result


def display(value) -> str:
    if value is None:
        return "not evaluated"
    if isinstance(value, (tuple, list)):
        return "[" + ", ".join(display(v) for v in value) + "]"
    return f"{value:.6g}" if np.isfinite(value) else "not evaluated"

