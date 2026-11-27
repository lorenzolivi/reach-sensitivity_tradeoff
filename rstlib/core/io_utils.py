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
import os
from pathlib import Path
import re
from typing import Iterable, Mapping, Any


def decoupling_run_name(profile: str, dataset: str = "synthetic") -> str:
    """Name paper Exp1 outputs; a dataset name does not enable its adapter."""
    if profile not in {"smoke", "full"} or dataset not in {"synthetic", "electricity"}:
        raise ValueError("decoupling outputs require a supported dataset and smoke/full profile")
    suffix = "_electricity" if dataset == "electricity" else ""
    return f"exp1_decoupling{suffix}_{profile}"


def experiment_run_name(
    experiment: str,
    profile: str,
    *,
    calibration_only: bool = False,
    power_pilot: bool = False,
    mechanism_pilot: bool = False,
    rnn_arm: bool = False,
    rnn_candidate_bank: bool = False,
    rnn_benchmark: bool = False,
    rnn_preparation: bool = False,
    rnn_probe: bool = False,
    dataset: str = "synthetic",
    navigation_stage: str | None = None,
) -> str:
    """Return the artifact-directory name for one declared run role.

    Active maintenance and navigation outputs use paper Experiment 2 and 3
    numbering; historical ``exp1``/``exp2`` dispatch keys remain CLI contracts.
    """
    experiment = str(experiment)
    profile = str(profile)
    if navigation_stage is not None:
        if (experiment != "exp2" or dataset != "synthetic"
                or navigation_stage not in {"plan", "pilot", "coverage", "measurement", "readout", "reach", "fiber", "precision", "scaling", "exchange", "mechanism", "development", "freeze", "validation"}
                or any((calibration_only, power_pilot, mechanism_pilot, rnn_arm,
                        rnn_candidate_bank, rnn_benchmark, rnn_preparation, rnn_probe))):
            raise ValueError("physical navigation requires a separate synthetic Exp2 stage")
        return f"exp3_navigation_{navigation_stage}_{profile}"
    if dataset not in {"synthetic", "electricity"} or (dataset != "synthetic" and experiment not in {"exp1", "exp2"}):
        raise ValueError("dataset routes support Exp1 and Exp2 electricity")
    prefix = f"{experiment}_electricity" if dataset == "electricity" else experiment
    if rnn_probe and (not rnn_arm or rnn_candidate_bank or rnn_benchmark or rnn_preparation):
        raise ValueError("RNN probe qualification is separate from benchmark, bank and preparation roles")
    if rnn_preparation and (not rnn_arm or rnn_candidate_bank or rnn_benchmark):
        raise ValueError("RNN preparation is separate from benchmark and bank roles")
    if rnn_benchmark and (not rnn_arm or rnn_candidate_bank):
        raise ValueError("RNN benchmark requires the RNN arm and excludes the bank role")
    if rnn_candidate_bank and not rnn_arm:
        raise ValueError("RNN candidate bank requires the RNN arm")
    if rnn_arm:
        if experiment != "exp1" or calibration_only or power_pilot or mechanism_pilot:
            raise ValueError("bounded RNN arm is a separate Exp1 run role")
        if rnn_benchmark:
            if dataset != "synthetic":
                raise ValueError("the registered device benchmark is synthetic only")
            return f"exp1_rnn_benchmark_{profile}"
        if rnn_probe:
            if dataset != "synthetic":
                raise ValueError("the kernel-memory probe qualification is synthetic only")
            return f"exp1_rnn_probe_{profile}"
        if rnn_preparation:
            return f"{prefix}_rnn_preparation_{profile}"
        if rnn_candidate_bank:
            return f"{prefix}_rnn_bank_{profile}"
        dataset_suffix = "_electricity" if dataset == "electricity" else ""
        return f"exp2_acquisition_maintenance{dataset_suffix}_{profile}"
    if mechanism_pilot:
        if experiment != "exp1" or dataset != "synthetic" or calibration_only or power_pilot:
            raise ValueError("mechanism pilot is a separate synthetic Exp1 run role")
        return f"exp1_mechanism_{profile}"
    if calibration_only and power_pilot:
        raise ValueError("calibration-only and power-pilot modes are mutually exclusive")
    if (calibration_only or power_pilot) and experiment != "exp1":
        raise ValueError("special run roles are defined only for Experiment 1")
    if power_pilot and profile != "full":
        raise ValueError("the Experiment 1 power pilot requires the full profile")
    if calibration_only:
        return f"{prefix}_calibration_{profile}"
    if power_pilot:
        return f"{prefix}_power_pilot_{profile}"
    return f"{prefix}_{profile}"


def resolve_navigation_run(results_root, stage: str, profile: str) -> Path:
    """Find one navigation archive, allowing an unrenamed imported directory.

    Fresh locations use paper Experiment 3 numbering. Existing legacy outputs
    remain readable and resumable without copying or modifying their metadata.
    """
    root = Path(results_root)
    canonical = root / f"exp3_navigation_{stage}_{profile}" / "rnn"
    candidates = [canonical, root / f"exp2_{stage}_{profile}" / "rnn"]
    if stage in {"lyapunov_extension", "reach_extension", "front_refinement",
                 "lyapunov_calibration", "reach_calibration", "front_refinement_calibration"}:
        candidates.append(root / f"exp3_{stage}_{profile}" / "rnn")
    existing = [path for path in candidates if path.exists()]
    if len({path.resolve() for path in existing}) > 1:
        raise ValueError("ambiguous navigation archives: " + ", ".join(map(str, existing))
                         + "; use a results root containing only the intended bank")
    return existing[0] if existing else canonical


def resolve_navigation_path(path) -> Path:
    """Relocate an archived navigation path without rewriting its receipt.

    Normalize relative parent traversals first, then resolve a recognized run
    directory while preserving the path below it. Historical experiment IDs in
    arbitrary filenames, configuration identities, and maintenance paths are
    deliberately outside this filesystem lookup.
    """
    normalized = Path(os.path.normpath(str(Path(path).expanduser())))
    stages = ("plan", "pilot", "coverage", "measurement", "readout", "reach",
              "fiber", "precision", "scaling", "exchange", "mechanism", "audit",
              "development", "freeze", "validation", "lyapunov_extension",
              "reach_extension", "front_refinement", "lyapunov_calibration",
              "reach_calibration", "front_refinement_calibration")
    stage_expression = "|".join(stages)
    named_run = re.compile(rf"(?:exp2_|exp3_navigation_)({stage_expression})_(smoke|full)")
    old_supplement = re.compile(
        r"exp3_(lyapunov_extension|reach_extension|front_refinement|lyapunov_calibration|reach_calibration|front_refinement_calibration)_(smoke|full)")
    for index, component in enumerate(normalized.parts):
        match = named_run.fullmatch(component) or old_supplement.fullmatch(component)
        if match is None:
            continue
        root = Path(*normalized.parts[:index])
        run = resolve_navigation_run(root, match.group(1), match.group(2))
        return run.parent.joinpath(*normalized.parts[index + 1:])
    return normalized


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    ensure_dir(path.parent)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if not rows:
        temporary.write_text("")
        temporary.replace(path)
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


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
