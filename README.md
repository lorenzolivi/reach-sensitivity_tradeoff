# The Reach-Sensitivity Trade-Off

Code accompanying the ongoing project:

**Lorenzo Livi**  
*The Reach-Sensitivity Trade-Off*

Preprint: forthcoming.

This repository studies gated recurrent systems whose effective time-scale
spectra emerge from coupled network and AdamW dynamics. The empirical campaign
tests robust operating-band selection and, in one unified controlled campaign,
Pareto navigation plus the Fisher and Lyapunov boundary reductions. Trained-network experiments
use the manuscript's input- and state-dependent multi-gate DiagGate RNN.

## Install

Python 3.10+ is required.

```bash
python -m pip install -r requirements.txt
```

PyTorch is required for RNN runs. NumPy and Matplotlib are required for analysis
and plotting.

## Reproduce

`rst.sh` generates data; `plot_all.sh` renders figures from existing data.

```bash
./rst.sh exp1 smoke
./plot_all.sh exp1 smoke
```

The experiment names are:

```text
exp1       Fisher-only versus RSB passive-response and active-command comparison
exp2       controlled navigation plus empirical Fisher/Lyapunov reductions
exp3       analytic endpoint companion
emergent   free-gate ecological complement
all        all available experiments
```

Each command accepts `smoke` or `full`. Smoke runs in the foreground and checks
the full artifact path at reduced scale. Full runs use the publication profile
and launch in the background. Experiment 1 uses three publication-profile
stages: strategy-blind calibration, a disjoint power pilot, and the frozen
confirmatory run. The latter two remain blocked until their preceding review is
incorporated into the manuscript protocol and the corresponding freeze flag in
`rstlib/profiles.py` is set.

```bash
X_CALIBRATION_ONLY=1 ./rst.sh exp1 full
X_POWER_PILOT=1 ./rst.sh exp1 full
./rst.sh exp1 full
```

The first two stages write to `results/exp1_calibration_full/` and
`results/exp1_power_pilot_full/`. Calibration does not select or compare either
strategy. The power pilot uses a seed namespace disjoint from confirmation and
cannot produce a confirmatory claim.

The RNN device is selected automatically in the order CUDA, MPS, CPU. Override
it only when needed:

```bash
DEVICE=cpu ./rst.sh exp1 smoke
```

On macOS, one command can keep the machine awake through generation and
plotting:

```bash
caffeinate -dimsu /bin/zsh -lc 'DEVICE=cpu ./rst.sh exp1 smoke && ./plot_all.sh exp1 smoke'
```

Generated artifacts are written to:

```text
results/<experiment>_<profile>/<modality>/
```

The complete profile definitions live in `rstlib/profiles.py`. Run
`./rst.sh --help` for supported headline overrides.

## Repository Layout

The layout makes the division of labour structural: a simulation process that
writes artifacts and an analysis/plotting process that only reads them.
Changing a figure never requires rerunning an experiment.

```text
rst.sh, run.py         simulation launcher + dispatcher (writes results/)
plot_all.sh, plot.py   analysis/plotting launcher + dispatcher (reads results/)
rstlib/
  profiles.py          smoke/full experiment configurations (preregistered values)
  core/                shared theory, statistics, measurement, and I/O helpers
  experiments/         simulation drivers dispatched by run.py; never render figures
  analysis/            figure renderers dispatched by plot.py; read only persisted
                       artifacts, never import experiment drivers
                       (manuscript_figures.py draws the schematic latex/ figures)
  quarantine/          quarantined forced-spectrum tooling; no dispatch entry
diagnostics/           narrow verification scripts for specific assumptions
                       (fisher_scaling bracket; reanalyze_calibration)
tests/                 automated correctness tests for the library
                       (test_architecture.py enforces the layout contract above)
results/               generated experiment artifacts (per run directory)
latex/                 manuscript sources (managed on Overleaf; local copy)
```

`tests/` and `diagnostics/` differ in kind: tests are fast, deterministic
correctness checks of the code that run on every change; diagnostics are
scientific checks of specific modelling assumptions that produce artifacts of
their own.

### Adding Or Changing A Figure

Repository figures are generated only from persisted artifacts. When the
required measurements are already archived, add a module under
`rstlib/analysis/` whose `plot(run_dir, output_dir, dpi)` reads only those
artifact files, then register it in `plot.py` or expose a `main()`.
`rstlib/analysis/plot_spectra_overlay.py` is a worked example over the raw
spectra archived by resolved comparison runs (calibration-only and
gate-blocked runs have no trajectory-block spectra). The architecture tests
fail any figure module that imports experiment code.

Standalone entry points:

```bash
python -m rstlib.analysis.manuscript_figures     # schematic manuscript figures
python -m diagnostics.fisher_scaling.run         # Fisher-scaling bracket check
python -m diagnostics.reanalyze_calibration ...  # re-derive calibration verdicts
```

To render the disjoint power-pilot artifacts after that run:

```bash
X_POWER_PILOT=1 ./plot_all.sh exp1 full
```

## Tests

```bash
python -m unittest discover -s tests
python -m unittest diagnostics.fisher_scaling.test_model
```

## Citation And License

Citation metadata is provided in `CITATION.cff`. The project is released under
the MIT License; see `LICENSE`.
