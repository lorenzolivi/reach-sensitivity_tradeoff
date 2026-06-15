#!/usr/bin/env python3
"""Entry point for the reach--sensitivity experimental validation harness.

The command-line axes are deliberately independent:

  --experiment  scientific claim to test: trade_off | front | endpoints
  --modality    implementation layer: theory | rnn
  --profile     workload scale: smoke | pilot | full

Smoke profiles are intended to run locally. The only active validation modality
is currently ``theory``; ``rnn`` is reserved for the future emergent-RNN backend.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from core.config import load_profile
from core.io_utils import ensure_dir, write_json


# Validation grid. The theory is about TRAINED multi-gate RNNs under SGD-like
# (AdamW) optimization with an EMERGENT spectral exponent beta.
#   V1 trade_off : susceptibility decoupling (characteristic equation + IFT).
#   V2 front     : analytic reach-Fisher front (the emergent-RNN measurement is
#                  the open milestone; see v2_validation_design.md).
#   V3 endpoints : Fisher / Lyapunov boundary reductions.
# The forced-spectrum RNN (experiments/front_rnn.py) is QUARANTINED sanity tooling
# ("can we recover a prescribed beta?") and is intentionally NOT in this grid.
EXPERIMENTS = {
    ("trade_off", "theory"): "experiments.trade_off",
    ("front", "theory"): "experiments.front_theory",
    ("endpoints", "theory"): "experiments.endpoints",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        required=True,
        choices=sorted({experiment for experiment, _ in EXPERIMENTS}),
        help="Scientific claim to test.",
    )
    parser.add_argument(
        "--modality",
        default="theory",
        choices=("theory", "rnn"),
        help=(
            "Implementation layer. 'theory' is the active characteristic-equation "
            "reference; 'rnn' is reserved for the future emergent-RNN backend and "
            "is currently unsupported."
        ),
    )
    parser.add_argument(
        "--profile",
        default="smoke",
        choices=("smoke", "pilot", "full"),
        help="Workload scale. Does not change which experiment is run.",
    )
    parser.add_argument(
        "--output-root",
        default="results",
        help="Directory where experiment outputs are written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_profile(args.profile)
    key = (args.experiment, args.modality)
    if key not in EXPERIMENTS:
        supported = ", ".join(f"{exp}/{mod}" for exp, mod in sorted(EXPERIMENTS))
        raise SystemExit(
            f"Unsupported experiment/modality {args.experiment}/{args.modality}. "
            f"Supported pairs: {supported}"
        )
    # One folder per experiment-run holds everything: data, summaries, figures.
    output_dir = Path(args.output_root) / f"{args.experiment}_{args.modality}_{args.profile}"
    ensure_dir(output_dir)

    module = importlib.import_module(EXPERIMENTS[key])
    result = module.run(config=config, output_dir=output_dir)

    write_json(
        output_dir / "run_metadata.json",
        {
            "experiment": args.experiment,
            "modality": args.modality,
            "profile": args.profile,
            "output_dir": str(output_dir),
            "result": result,
        },
    )
    print(f"[ok] {args.experiment}/{args.modality}/{args.profile} -> {output_dir}")


if __name__ == "__main__":
    main()
