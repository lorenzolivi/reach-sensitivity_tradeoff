"""Versioned, chronological electricity forecasting data (NumPy only).

Download is explicit, never an implicit side effect of an experiment. The raw
UCI archive and prepared arrays remain outside git; manifests record provenance.
"""
from __future__ import annotations

import argparse
import calendar
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np

SOURCE = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
DOI = "10.24432/C58C86"
PREPARATION_VERSION = 1
SPLITS = {"train": (0.0, .45), "probe": (.45, .50), "development": (.50, .65),
          "pilot": (.65, .80), "test": (.80, 1.0)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_electricity(archive: Path, output: Path, clients: int = 16) -> dict:
    """Training-only eligibility in a fixed ID-ordered pool; no outcome selection."""
    if clients < 1 or clients > 370:
        raise ValueError("clients must be between 1 and 370")
    pool = min(370, max(32, 2 * clients))
    values, dates, valid = [], [], []
    with zipfile.ZipFile(archive) as z:
        member = next(n for n in z.namelist() if n.endswith("LD2011_2014.txt"))
        with z.open(member) as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig"), delimiter=";")
            header = next(reader)
            names = header[1:pool + 1]
            for row in reader:
                dates.append(np.datetime64(row[0]))
                values.append([float(x.replace(",", ".")) for x in row[1:pool + 1]])
    dates = np.asarray(dates, dtype="datetime64[m]")
    # Raw timestamps label interval ends. Form consecutive four-interval hours.
    count = len(values) // 4 * 4
    x = np.asarray(values[:count], dtype=np.float64).reshape(-1, 4, pool).mean(axis=1)
    dates = dates[:count].reshape(-1, 4)[:, -1]
    valid = np.isfinite(x)
    for col in range(pool):
        positive = np.flatnonzero(x[:, col] > 0.0)
        valid[:int(positive[0]) if positive.size else len(x), col] = False
    # UCI encodes DST transitions as zeros/aggregated hours. Exclude entire
    # transition days rather than interpreting those artefacts as input drift.
    for year in range(2011, 2015):
        for month in (3, 10):
            last = calendar.monthrange(year, month)[1]
            day = last - (calendar.weekday(year, month, last) + 1) % 7
            mask = dates.astype("datetime64[D]") == np.datetime64(f"{year}-{month:02d}-{day:02d}")
            valid[mask] = False
    end = int(len(x) * SPLITS["train"][1])
    means, scales, selected = [], [], []
    for col in range(pool):
        train = x[:end, col][valid[:end, col]]
        if train.size < 1000 or float(np.std(train)) <= 1e-8:
            continue
        selected.append(col)
        means.append(float(np.mean(train)))
        scales.append(float(np.std(train)))
        if len(selected) == clients:
            break
    if len(selected) != clients:
        raise ValueError("fixed client pool lacks sufficient training-only eligible series")
    x, valid = x[:, selected], valid[:, selected]
    x = ((x - means) / scales).astype(np.float32)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, values=x, valid=valid, timestamps=dates.astype(np.int64))
    manifest = {"dataset": "electricity", "preparation_version": PREPARATION_VERSION,
                "source": SOURCE, "doi": DOI, "license": "CC-BY-4.0",
                "raw_sha256": sha256(archive), "prepared_sha256": sha256(output),
                "clients": [names[i] for i in selected], "candidate_pool": names,
                "eligibility": "first IDs with >=1000 valid training hours and training std > 1e-8",
                "frequency": "hourly_mean_kW", "splits": SPLITS,
                "normalization": "per_client_training_only", "train_mean": means,
                "train_std": scales, "hours": len(x),
                "excluded": "preconnection intervals and whole Portuguese DST transition days"}
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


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


def reveal_cutoff(cfg: dict, block: int, total_blocks: int) -> int:
    lo, hi = split_bounds(cfg, str(cfg.get("real_evaluation_split", "test")))
    start = lo + int(cfg["sequence_length"]) + int(cfg["base_delay"]) + 24
    end = hi - int(cfg.get("forecast_score_hours", 168)) - int(cfg["base_delay"]) - 1
    if end <= start or total_blocks < 1:
        raise ValueError("real evaluation split cannot support reveal schedule")
    return int(start + (end - start) * block / total_blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/electricity.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/electricity.npz"))
    parser.add_argument("--clients", type=int, default=16)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download and not args.archive.exists():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.archive.with_suffix(".partial")
        urllib.request.urlretrieve(SOURCE, tmp)
        tmp.replace(args.archive)
    print(json.dumps(prepare_electricity(args.archive, args.output, args.clients), indent=2))


if __name__ == "__main__":
    main()
