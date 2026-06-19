# The Reach-Sensitivity Trade-Off

Code accompanying the ongoing project:

**Lorenzo Livi**  
*The Reach-Sensitivity Trade-Off*

Preprint: forthcoming. Public manuscript links, DOI information, and the
preferred release citation will be added once the preprint is public. The
manuscript sources live in `latex/`.

This repository contains the experimental-validation harness for the
reach-sensitivity trade-off. The theory predicts that, in gated recurrent
networks trained by SGD-like dynamics under heavy-tailed forcing, temporal reach
can be increased only at the cost of parametric steerability and Fisher
stability. The experiments are designed to test that mechanism, measure the
reach-stability front, and relate its endpoints to the Fisher-information and
Lyapunov criticality criteria.

The current draft experimental plan is in `experimental_validation_plan.md`.
That file is temporary: once the design is stable, the relevant details should
move into the manuscript and the draft can be deleted.

## Running Experiments

Two launchers drive everything. `rst.sh` generates data; `plot_all.sh` renders
figures. Both take an experiment and a profile:

```bash
./rst.sh      exp2 smoke      # generate data for Experiment 2 (both modalities)
./plot_all.sh exp2 smoke      # render its figures (>=400 dpi; 600 for complex)
```

The three experiments map one-to-one to the manuscript's three results, and each
runs in two modalities (`theory` = analytic reference, `rnn` = trained network):

- `exp1` — the **susceptibility decoupling** (`G = ||grad_omega beta||` collapses
  while the Fisher susceptibility `I(beta)` diverges as `beta -> 0`).
- `exp2` — the **navigable Pareto front** (move along `beta` on the 2D
  reach–Fisher projection `P_{R,S}`, slope `-1/gamma`); the controlled-spectrum
  RNN is the workhorse.
- `exp3` — the **endpoint reductions** (`det F` at `beta -> 0`, `Lambda` at
  `beta -> 1`).
- `emergent` — the free-gate **ecological complement** (`beta` emerges from a
  swept knob, no spectral anchor).

```bash
./rst.sh exp1 smoke           # decoupling: theory (rnn estimators planned)
./rst.sh exp2 full            # Pareto front: theory + controlled rnn (background)
./rst.sh exp3 smoke           # endpoints: theory (rnn estimators planned)
./rst.sh emergent smoke       # free-gate complement
./rst.sh all smoke            # everything
```

Two profiles: `smoke` (reduced, laptop, pipeline + sign checks; runs in the
foreground) and `full` (publication-level, GPU/DGX, seeds/replicas/bootstrap;
runs in the background with `.log`/`.pid` next to `results/`). Each run writes to:

```text
results/<exp>_<profile>/<modality>/
```

containing CSV tables, JSON summaries, compressed `.npz` arrays, and (after
`plot_all.sh`) the rendered figures.

The complete per-profile setup lives in `rstlib/profiles.py`; the launchers
surface the headline knobs as env-overridable `--set section.key=value`
overrides (see `./rst.sh --help`). The controlled-spectrum RNN (`exp2/rnn`) is
the main workhorse for placing trained networks at known measured `beta`; the
free-gate `emergent` run is the ecological complement. The `exp1/rnn` and
`exp3/rnn` estimators (empirical `G`; `det F` / `Lambda`) are planned and wired
as clearly-marked placeholders. Reservoir memory-capacity and autocorrelation
observables are not treated as evidence; the forced-spectrum RNN remains as
quarantined `beta`-recovery sanity tooling only.

## Repository Structure

```text
.
├── rst.sh                          # data-generation launcher (exp x profile)
├── plot_all.sh                     # figure/analysis launcher
├── run.py                          # data-generation dispatcher (called by rst.sh)
├── plot.py                         # figure dispatcher (called by plot_all.sh)
├── generate_pareto_figures.py      # schematic manuscript figures
├── rstlib/                         # all library + experiment/plot logic
│   ├── profiles.py                 # smoke/full setup (single source of truth)
│   ├── characteristic_equation.py  # spectral equation root-find + IFT gradients
│   ├── forced_spectrum.py          # gate-spectrum construction + beta estimators
│   ├── learnability.py             # learnability-horizon estimator + guards
│   ├── measurement.py              # GELR combine, KL-Fisher, gamma fit
│   ├── reduced_reference.py        # closed-form reference curves
│   ├── io_utils.py / math_utils.py # CSV/JSON/NPZ + dependency-light numerics
│   ├── decoupling.py               # exp1 theory (susceptibility decoupling, IFT)
│   ├── front_theory.py             # exp2 theory (analytic reach–Fisher front)
│   ├── controlled.py               # exp2 rnn (controlled-spectrum placement)
│   ├── endpoints_theory.py         # exp3 theory (endpoint reductions)
│   ├── emergent.py                 # free-gate complement (rnn)
│   ├── plot_*.py                   # one plotter per experiment/modality
│   └── quarantine_*.py / rnn_backend.py  # quarantined forced-spectrum tooling
├── results/                        # generated outputs (gitignored)
├── latex/                          # manuscript sources (Overleaf-managed)
├── tests/                          # unit tests
├── experimental_validation_plan.md # temporary draft plan
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Requirements

Python 3.9+.

```bash
pip install -r requirements.txt
```

- Analytic generation uses the standard library plus the repository code.
- RNN generation requires PyTorch.
- Plotting requires Matplotlib and NumPy.

## Key Artifacts

Controlled-spectrum RNN runs write:

- `controlled_front.csv`: one row per measured beta point;
- `controlled_horizon_curve.csv`: held-out score by beta, lag/window, and sample
  budget;
- `summary.json`: validity gates, slopes, beta errors, rank, and drift;
- `controlled_spectra.npz`: spectra and beta traces.

Generated `results/` are kept out of git.

## Tests

```bash
python -m unittest discover -s tests
```

The tests cover the characteristic-equation backend, reduced reference curves,
beta-spectrum estimators, GELR/Fisher utilities, learnability-horizon helpers,
and RNN task-target construction.

## Citation

This repository currently ships with template citation metadata only. Public
manuscript links, DOI information, and the final preferred citation will be
added later. A machine-readable `CITATION.cff` file is included.

## License

Released under the MIT License. See `LICENSE`.
