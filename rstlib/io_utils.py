"""Small IO helpers.

Artifact-format policy (data generation):
  - Small, scalar-per-point tables  -> CSV  (human-readable, what plotting reads).
  - Run/summary metadata            -> JSON.
  - LARGE raw arrays (per-neuron time-scale spectra across replicas/seeds,
    Lyapunov tangent trajectories, FIM sample matrices, bootstrap draws)
    -> compressed .npz via save_arrays() (numpy.savez_compressed).

Rule of thumb: anything that scales with hidden_size x replicas x seeds x lag
goes to .npz, never CSV. The analysis stage plots from the small CSV/JSON
summaries and only loads .npz when it needs a full distribution.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Mapping, Any


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_arrays(path: Path, **arrays: Any) -> Path:
    """Write large raw arrays to a compressed .npz (numpy.savez_compressed).

    Lazy numpy import: the stdlib-only smoke scaffold never produces large
    arrays, so it never calls this. Full/DGX runs (which already depend on
    numpy/torch) use it for every per-neuron / per-replica raw output.
    """
    import numpy as np  # lazy; only needed for large-array runs

    ensure_dir(path.parent)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    np.savez_compressed(path, **arrays)
    return path


def load_arrays(path: Path) -> Mapping[str, Any]:
    """Load a compressed .npz written by save_arrays (for re-analysis)."""
    import numpy as np

    return dict(np.load(path, allow_pickle=False))
