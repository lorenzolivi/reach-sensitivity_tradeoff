"""Fresh four-point upper-boundary coverage pilot, outside the navigation chart.

The shared pilot runtime owns training, matched driven measurements, immutable
seed accounting, compressed checkpoints and recovery. This entry point fixes a
separate control chart and seed; it never reads a preceding pilot archive.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rstlib.experiments import rnn_navigation as navigation
from rstlib.profiles import apply_override, load_profile


FIXED_KEYS = {
    "stage", "dataset", "seed", "kappa_values", "eta_values", "pilot_seeds",
    "pilot_seed_offset", "pilot_response_branches",
}


def coverage_config(profile, *, device="auto", resume=False, overrides=()):
    """Build a prospective coverage recipe without inheriting another run."""
    config = load_profile(profile)
    config["navigation"].update(
        stage="pilot", dataset="synthetic", device=device, resume=resume,
        kappa_values=[.01, .02], eta_values=[.003, .005196152423],
        pilot_seeds=1, pilot_seed_offset=2600000,
        pilot_response_branches=["center"],
    )
    for spec in overrides:
        key = spec.split("=", 1)[0]
        if "=" not in spec or not key.startswith("navigation."):
            raise ValueError("coverage overrides must be navigation.key=value")
        if key.removeprefix("navigation.") in FIXED_KEYS:
            raise ValueError("coverage fixes its chart, run role and disjoint pilot seed")
        apply_override(config, spec)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    try:
        config = coverage_config(args.profile, device=args.device,
                                 resume=args.resume, overrides=args.overrides)
    except ValueError as error:
        parser.error(str(error))
    navigation.run(config=config, output_dir=args.output)
    print(f"[ok] exp2 upper-boundary coverage/{args.profile} -> {args.output}")


if __name__ == "__main__":
    main()
