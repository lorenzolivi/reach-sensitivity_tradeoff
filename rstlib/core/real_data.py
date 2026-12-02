"""Readers for prepared v1 forecast data used by the shared RNN code."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

PREPARATION_VERSION = 1
SPLITS = {"train": (0.0, .45), "probe": (.45, .50), "development": (.50, .65),
          "pilot": (.65, .80), "test": (.80, 1.0)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=4)
def load_dataset(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    p = Path(path)
    meta = json.loads(p.with_suffix(".json").read_text())
    if meta["preparation_version"] != PREPARATION_VERSION or sha256(p) != meta["prepared_sha256"]:
        raise ValueError("electricity data checksum/preparation version mismatch")
    with np.load(p, allow_pickle=False) as data:
        x, valid, times = data["values"], data["valid"], data["timestamps"]
    return x, valid, times, meta


def data_identity(cfg: dict) -> dict:
    if cfg.get("dataset", "synthetic") == "synthetic":
        return {"dataset": "synthetic"}
    _, _, _, meta = load_dataset(str(Path(cfg["data_path"]).resolve()))
    return {"dataset": "electricity", **meta}


def split_bounds(cfg: dict, split: str) -> tuple[int, int]:
    x, _, _, meta = load_dataset(str(Path(cfg["data_path"]).resolve()))
    lo, hi = meta["splits"][split]
    return int(len(x) * lo), int(len(x) * hi)


def real_batch(cfg: dict, batch: int, length: int, horizon: int, seed: int,
               *, split: str = "train", cutoff: int | None = None,
               future: bool = False, horizons=None, return_metadata: bool = False):
    """Forecast load h hours ahead from actual past load and known calendar.

    A cutoff is a reveal time: updates see only targets strictly before it;
    scoring uses forecast origins at/after it. No target crosses split bounds.
    Each minibatch samples clients/windows, never treating them as inference units.
    """
    horizons = [horizon] if horizons is None else list(horizons)
    if (not horizons or any(not np.isfinite(h) or int(h) != h or h < 1 for h in horizons)
            or batch < 1 or length < 1):
        raise ValueError("forecast horizons, batch and context length must be positive integers")
    horizons = np.asarray(horizons, dtype=int)
    horizon = int(max(horizons))
    x, valid, times, _ = load_dataset(str(Path(cfg["data_path"]).resolve()))
    lo, hi = split_bounds(cfg, split)
    if cutoff is None:
        first, last = lo + length - 1, hi - horizon - 1
    elif future:
        first, last = max(lo + length - 1, cutoff), min(hi - horizon - 1, cutoff + int(cfg.get("forecast_score_hours", 168)) - 1)
    else:
        # Retraining may replay the revealed prefix, but never future labels.
        first, last = lo + length - 1, min(hi - horizon - 1, cutoff - horizon - 1)
        if cfg.get("real_recent_probe", False):
            first = max(first, last - int(cfg.get("forecast_score_hours", 168)) + 1)
    if last < first:
        raise ValueError(f"insufficient chronological support for {split}, cutoff={cutoff}")
    rng = np.random.default_rng(seed)
    windows, targets, origins, clients = [], [], [], []
    for _ in range(batch * 1000):
        origin = int(rng.integers(first, last + 1))
        client = int(rng.integers(x.shape[1]))
        start = origin - length + 1
        if not np.all(valid[start:origin + horizon + 1, client]):
            continue
        stamp = times[start:origin + 1]
        hours = stamp / 60.0
        features = [x[start:origin + 1, client]]
        for period in (24.0, 168.0, 365.25 * 24.0):
            features.extend((np.sin(2 * np.pi * hours / period), np.cos(2 * np.pi * hours / period)))
        features.append(np.ones(length))
        windows.append(np.stack(features, axis=1))
        target = np.zeros((length, len(horizons)), dtype=np.float32)
        target[-1] = x[origin + horizons, client]
        targets.append(target)
        origins.append(origin)
        clients.append(client)
        if len(windows) == batch:
            result = (np.asarray(windows, dtype=np.float32), np.asarray(targets))
            if return_metadata:
                return (*result, {"origins": np.asarray(origins), "clients": np.asarray(clients),
                                  "target_rows": np.asarray(origins)[:, None] + horizons,
                                  "split": split, "cutoff": cutoff})
            return result
    raise ValueError("not enough valid real-data windows; no synthetic fallback")


def forecast_task_design(cfg: dict, horizons) -> dict:
    """Reference error uses training targets only, never held-out variance."""
    values, valid, _, meta = load_dataset(str(Path(cfg["data_path"]).resolve()))
    lo, hi = split_bounds(cfg, "train")
    references = []
    for horizon in horizons:
        if not np.isfinite(horizon) or int(horizon) != horizon or horizon < 1:
            raise ValueError("forecast horizons must be positive integer hours")
        targets = values[lo + int(horizon):hi]
        observed = targets[valid[lo + int(horizon):hi]]
        mse_zero = float(np.mean(observed.astype(float) ** 2)) if observed.size else float("nan")
        if not np.isfinite(mse_zero) or mse_zero <= 0:
            raise ValueError("training partition cannot resolve the forecast reference error")
        references.append(mse_zero)
    return {
        "task": "electricity_future_load", "forecast_horizons_hours": list(map(int, horizons)),
        "reference_variances": references,
        "score_estimator": "one_minus_mse_over_training_zero_forecast_mse",
        "reference_scope": "fixed training-only baseline error; not held-out R-squared",
        "scoring": "last_context_output_only", "task_clock": "observed_hours",
        "forecast_horizon_is_theoretical_reach": False,
        "prepared_sha256": meta["prepared_sha256"],
    }


def validate_forecast_config(cfg: dict) -> dict:
    """Bind a development task to its data before allocating a network."""
    if cfg.get("dataset", "synthetic") not in {"synthetic", "electricity"}:
        raise ValueError("unknown dataset; no synthetic fallback")
    if cfg.get("dataset", "synthetic") == "synthetic":
        return {"dataset": "synthetic"}
    if cfg["input_dim"] != 8:
        raise ValueError("electricity requires eight causal input features")
    for key, expected in (("real_train_split", "train"), ("real_probe_split", "probe"),
                          ("real_score_split", "development")):
        if cfg.get(key, expected) != expected:
            raise ValueError(f"development electricity runs require {key}={expected}")
    return data_identity(cfg)


if __name__ == "__main__":
    raise SystemExit("The electricity data preparation command has been retired.")
