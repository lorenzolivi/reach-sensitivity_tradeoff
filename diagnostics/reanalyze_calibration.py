#!/usr/bin/env python3
"""Recompute calibration decisions from saved trajectory artifacts.

This changes no trained trajectory or raw spectrum. It is intended for revisions
to deterministic qualification logic, so an expensive calibration need not be
rerun merely to refresh ``stationarity_points.csv`` and ``summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rstlib.core.io_utils import write_csv, write_json
from rstlib.experiments.stationarity_rnn import (
    CALIBRATION_PROTOCOL_VERSION,
    _aggregate_points,
    _calibration_summary,
    _enforce_fisher_instrument_readiness,
    _enforce_frozen_control_readiness,
)


def _read_csv(path: Path) -> list[dict]:
    rows = []
    with path.open() as stream:
        for raw in csv.DictReader(stream):
            row = {}
            for key, value in raw.items():
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    row[key] = value
            rows.append(row)
    return rows


def refresh(results_dir: Path) -> dict:
    config_path = results_dir / "resolved_config.json"
    trajectories_path = results_dir / "stationarity_trajectories.csv"
    summary_path = results_dir / "summary.json"
    for path in (config_path, trajectories_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(f"missing calibration artifact: {path}")

    config = json.loads(config_path.read_text())
    if int(config.get("calibration_protocol_version", 0)) != (
        CALIBRATION_PROTOCOL_VERSION
    ):
        raise ValueError(
            "saved trajectories predate the current fixed-population and "
            "matched-horizon protocol and cannot be repaired by deterministic reanalysis; "
            "rerun the calibration"
        )
    config.setdefault("purpose", "response_gate")
    trajectories = _read_csv(trajectories_path)
    previous = json.loads(summary_path.read_text())

    points = _aggregate_points(trajectories, config)
    decision = _calibration_summary(points, config)
    frozen = previous.get("frozen_optimizer_ablation")
    if frozen is not None:
        decision = _enforce_frozen_control_readiness(decision, frozen)
    fisher_instrument = previous.get("fisher_instrument_calibration")
    if fisher_instrument is not None:
        decision = _enforce_fisher_instrument_readiness(
            decision,
            fisher_instrument,
            bool(config.get("require_fisher_instrument_calibration", True)),
        )
    refreshed = {**previous, **decision}

    write_csv(results_dir / "stationarity_points.csv", points)
    write_json(summary_path, refreshed)

    metadata_path = results_dir / "run_metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        metadata["result"] = refreshed
        write_json(metadata_path, metadata)
    return refreshed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results_dir",
        nargs="?",
        default="results/exp1_calibration_smoke/rnn",
        type=Path,
    )
    args = parser.parse_args()
    summary = refresh(args.results_dir)
    print(
        "[ok] refreshed calibration decisions | "
        f"inferential={summary['ready_for_inferential_response']} "
        f"diagnostic={summary['ready_for_diagnostic_response']}"
    )


if __name__ == "__main__":
    main()
