"""Archived campaign identity checks; no training or plotting dependencies."""

import hashlib
import json
from pathlib import Path

from rstlib.core.rnn_response import CONTRACT
from rstlib.core.rnn_holding import campaign_seeds

REPLAY_TABLES = ("trials.csv", "timeline.csv", "fit_responses.csv", "validation_responses.csv")
ELECTRICITY_CONTRACTS = frozenset(("electricity_acquisition_hold_v1", "electricity_acquisition_hold_full_v1"))
CAMPAIGN_CONTRACTS = ELECTRICITY_CONTRACTS | {CONTRACT}


def _dataset(cfg):
    # Historical synthetic archives did not always record the dataset explicitly.
    return cfg.get("dataset", "electricity" if cfg.get("workflow_contract") in ELECTRICITY_CONTRACTS else "synthetic")


def archived_campaigns(roots):
    seen = set()
    for root in roots:
        root = Path(root)
        for name in ("resolved_config.json", "run_metadata.json"):
            for path in sorted(root.rglob(name)):
                directory = path.parent.resolve()
                if directory in seen:
                    continue
                data = json.loads(path.read_text())
                cfg = data.get("config", {}) if name == "run_metadata.json" else data
                if cfg.get("workflow_contract") in CAMPAIGN_CONTRACTS:
                    seen.add(directory)
                    yield directory, cfg


def seed_ranges(cfg):
    cfg = {**cfg, "evaluation_seeds": cfg.get("response_evaluation_seeds", cfg.get("evaluation_seeds"))}
    # Include per-step minibatch seed intervals, not just initialization seeds.
    extra = cfg.get("command_hold_blocks") or cfg.get("blocks_per_phase", 0)
    span = (cfg.get("train_steps", 0)+cfg.get("frozen_settle_steps", 0)+
            2*cfg.get("measurement_steps", 0)+max(max(cfg.get("response_times", [0])),
            (cfg.get("blocks_per_phase", 0)+extra)*cfg.get("command_block_steps", 0)))
    return tuple((seed, seed+max(1, span+1)) for phase in ("fit", "validation")
                 for seed in campaign_seeds(cfg, phase))


def assert_fresh_campaign(cfg, roots):
    """Refuse same-dataset seed reuse, including relocated and partial runs."""
    proposed = seed_ranges(cfg)
    for directory, old in archived_campaigns(roots):
        if _dataset(old) != _dataset(cfg):
            continue
        overlaps = any(max(a, c) < min(b, d) for a, b in proposed for c, d in seed_ranges(old))
        if int(old["seed"]) == int(cfg["seed"]) or overlaps:
            raise ValueError(f"full RNN campaign reuses an archived seed root or network seeds: {directory} "
                             f"(root {old['seed']}); declare a fresh, non-overlapping root")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def replay_audit(run_dir):
    """Compare persisted tables without mutating either run's provenance."""
    p = Path(run_dir).resolve()
    current = json.loads((p / "resolved_config.json").read_text())
    hashes = {name: file_hash(p / name) if (p / name).exists() else None for name in REPLAY_TABLES}
    matches = []
    for directory, cfg in archived_campaigns([p.parent.parent]):
        if directory == p or _dataset(cfg) != _dataset(current):
            continue
        equality = {name: (file_hash(directory / name) == value
                          if value is not None and (directory / name).exists() else None)
                    for name, value in hashes.items()}
        if any(value is True for value in equality.values()):
            matches.append(dict(directory=str(directory), seed_root=cfg["seed"], tables=equality,
                                same_seed_root=int(cfg["seed"]) == int(current["seed"]),
                                all_four_tables_identical=all(value is True for value in equality.values())))
    return dict(table_sha256=hashes, matches=matches,
                exact_command_response_replay=any(m["all_four_tables_identical"] and m["same_seed_root"] for m in matches),
                scope="byte equality within the available results tree; absence of a match does not establish independence")
