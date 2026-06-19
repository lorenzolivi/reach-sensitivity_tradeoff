#!/usr/bin/env python3
"""Data-generation dispatcher for the reach--sensitivity validation.

Called by ``rst.sh``. Selects an experiment, a modality, and a profile, builds
the config from ``rstlib.profiles`` (with optional ``--set section.key=value``
overrides from the launcher), runs the experiment, and writes its artifacts to

    results/<experiment>_<profile>/<modality>/

The three experiments map one-to-one to the manuscript's three results:
  exp1 : the susceptibility decoupling (G = ||grad_omega beta|| collapses while
         the Fisher susceptibility I(beta) diverges).
  exp2 : the navigable Pareto front (moving along beta on the 2D reach--Fisher
         projection P_{R,S}, slope -1/gamma).
  exp3 : the endpoint reductions (det F at beta->0, Lambda at beta->1).
The free-gate ``emergent`` complement is also available.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from rstlib.io_utils import ensure_dir, write_json
from rstlib.profiles import apply_override, load_profile


# (experiment, modality) -> "module:run_callable" (None = not yet implemented).
DISPATCH = {
    ("exp1", "theory"): "rstlib.decoupling",      # decoupling via IFT / characteristic equation
    ("exp1", "rnn"): None,                          # empirical G + I estimators (planned)
    ("exp2", "theory"): "rstlib.front_theory",     # analytic reach--Fisher front
    ("exp2", "rnn"): "rstlib.controlled",          # controlled-spectrum front placement
    ("exp3", "theory"): "rstlib.endpoints_theory", # analytic endpoint reductions
    ("exp3", "rnn"): None,                          # det F + Lyapunov estimators (planned)
    ("emergent", "rnn"): "rstlib.emergent",        # free-gate ecological complement
}

EXPERIMENTS = sorted({exp for exp, _ in DISPATCH})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    p.add_argument("--modality", default="theory", choices=("theory", "rnn"))
    p.add_argument("--profile", default="smoke", choices=("smoke", "full"))
    p.add_argument("--output-root", default="results")
    p.add_argument(
        "--set", dest="overrides", action="append", default=[],
        metavar="section.key=value",
        help="Override a profile value (repeatable); e.g. --set controlled.num_beta=8",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    key = (args.experiment, args.modality)
    if key not in DISPATCH:
        supported = ", ".join(f"{e}/{m}" for e, m in sorted(DISPATCH))
        raise SystemExit(f"Unsupported {args.experiment}/{args.modality}. Supported: {supported}")

    output_dir = Path(args.output_root) / f"{args.experiment}_{args.profile}" / args.modality
    ensure_dir(output_dir)

    module_path = DISPATCH[key]
    if module_path is None:
        # Wired but not yet implemented: leave a clear marker so the launcher
        # continues and the gap is visible in the results tree.
        msg = (
            f"{args.experiment}/{args.modality} estimators are not yet implemented "
            f"(see experimental_validation_plan.md). No data generated."
        )
        write_json(output_dir / "NOT_IMPLEMENTED.json", {"experiment": args.experiment,
                   "modality": args.modality, "status": "planned", "note": msg})
        print(f"[skip] {msg}")
        return

    config = load_profile(args.profile)
    for spec in args.overrides:
        apply_override(config, spec)

    module = importlib.import_module(module_path)
    result = module.run(config=config, output_dir=output_dir)

    write_json(output_dir / "run_metadata.json", {
        "experiment": args.experiment, "modality": args.modality,
        "profile": args.profile, "module": module_path,
        "output_dir": str(output_dir), "result": result,
    })
    print(f"[ok] {args.experiment}/{args.modality}/{args.profile} -> {output_dir}")


if __name__ == "__main__":
    main()
