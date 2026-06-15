# The Reach–Sensitivity Trade-Off

Code accompanying the ongoing project:

**Lorenzo Livi**
*The Reach–Sensitivity Trade-Off*

Preprint: forthcoming. Public manuscript links, DOI information, and the
preferred release citation will be added once the preprint is public. The
repository metadata is intentionally kept in template form until those details
are finalized. The manuscript sources live in `latex/`.

This repository contains the experimental-validation harness for the
reach–sensitivity trade-off. The theory predicts that, in gated recurrent
networks trained by SGD-like dynamics under heavy-tailed forcing, temporal
reach can be increased only at the cost of parametric steerability and Fisher
stability — a trade-off whose two classical limits are the Fisher-information
edge of criticality and the Lyapunov edge of chaos.

## What the harness verifies — three claims

The campaign is organized around three claims (one per paper contribution).
See `experimental_validation_plan.md` for the full plan.

- **V1 — the trade-off exists, from the susceptibility decoupling.** As reach is
  maximized (`β → 0`), parametric steerability `𝒢 = ‖∇_ω β‖` vanishes while the
  Fisher susceptibility `𝓘(β) = β^{-γ}` diverges — the two distinct
  sensitivities are simultaneously at play.
- **V2 — the trade-off is a navigable Pareto front.** Varying `β` across
  `(β_min, 1)` traces a front of architecture–optimizer pairs, none dominating
  another; the reach–Fisher-stability projection has slope `−1/γ`.
- **V3 — the two endpoints recover the classical criteria exactly.** The lower
  endpoint reproduces Fisher-information maximization (`det F → ∞`); the upper
  endpoint reproduces the maximum-Lyapunov-exponent criterion (`Λ → 0`).

## Two axes, two stages

The harness has two independent command-line axes:

- `--experiment {trade_off | front | endpoints}` — the scientific claim (V1/V2/V3).
- `--profile {smoke | pilot | full}` — workload size only (does not change which
  experiment runs).

Data generation and analysis are kept **separate**, because generation is slow
and portable while plotting is fast and local:

```bash
# 1) generate  (theory modality = the validated/analytic layer)
python run.py     --experiment trade_off --modality theory --profile full
python run.py     --experiment endpoints --modality theory --profile full

# 2) analyze   (fast, local; reads artifacts only, never regenerates)
python analyze.py --experiment trade_off --modality theory --profile full
```

Each run gets one folder, `results/<experiment>_<modality>_<profile>/`, holding
**everything for that run**: data, summaries, and figures. `run.py` writes the
data and summaries; `analyze.py` writes the figures into the same folder, as PNGs
at ≥400 dpi (600 dpi for scatter/colorbar/multi-panel figures; override `--dpi`).

The modality axis is intentional:

- `--modality theory` is the characteristic-equation reference and the analytic
  reach–Fisher curves. V1 (decoupling) is **validated** here; the analytic V2/V3
  curves are the theory's own predictions.
- The **emergent-RNN modality** — train multi-gate RNNs under SGD-like (AdamW)
  optimization, measure the *emergent* β from the GELR spectrum `μ=Λ·Γ`, and
  evaluate the learnability horizon `R_N` and Fisher stability at that β̂ — is the
  open V2/V3 milestone (`v2_validation_design.md`). It is **not yet built**.
- The forced-spectrum RNN (`experiments/front_rnn.py`) is **quarantined sanity
  tooling** ("can we recover a prescribed β?"), not validation evidence, and is
  not in the run grid. Reservoir memory-capacity and autocorrelation-reach proxies
  have been **pruned** from the validation path (they are not theory objects).

## Repository structure

```text
.
├── run.py                          # data generation entry point (experiment x profile)
├── analyze.py                      # analysis + plotting entry point (reads artifacts only)
├── configs/{smoke,pilot,full}.yaml # profiles: workload size + control vector
├── core/
│   ├── characteristic_equation.py  # real Phi(beta;omega) root-find + IFT steerability
│   ├── reduced_reference.py        # reduced closed-form reference curves
│   ├── sde_reference.py            # backward-compatible import shim
│   ├── forced_spectrum.py          # constructive gate-spectrum realization + beta estimators
│   ├── measurement.py              # GELR combine, KL-Fisher, gamma fit
│   ├── learnability.py             # learnability-horizon estimator + rank guard
│   ├── rnn_backend.py              # quarantined forced-spectrum sanity backend
│   ├── math_utils.py               # dependency-light numerics
│   ├── io_utils.py                 # CSV/JSON + compressed .npz (save_arrays)
│   └── config.py                   # profile loader (PyYAML or stdlib fallback)
├── experiments/
│   ├── trade_off.py                # V1: susceptibility decoupling
│   ├── front.py                    # V2 theory implementation (legacy import path)
│   ├── front_theory.py             # explicit alias for the theory modality
│   ├── front_rnn.py                # quarantined forced-spectrum beta-recovery sanity tool
│   ├── quarantine_observables.py   # pruned MC/autocorrelation diagnostics for quarantine only
│   └── endpoints.py                # V3: endpoint reductions
├── analysis/
│   ├── plotting.py                 # shared plotting helpers (style, IO, save_png)
│   ├── plot_trade_off.py           # V1 figure (decoupling)
│   ├── plot_front.py               # V2 figure (reach-Fisher front + CI)
│   └── plot_endpoints.py           # V3 figure (det F / Lambda)
├── tests/                          # unit tests (estimators, backend, IFT vs finite-diff)
├── experimental_validation_plan.md # the validation campaign plan
├── generate_pareto_figures.py      # schematic manuscript figures
├── latex/                          # manuscript sources (Overleaf-managed)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Requirements

```bash
pip install -r requirements.txt
```

Python 3.9+.

- **Generation** (`run.py`): the theory modality is **standard library only**.
  The RNN modality requires PyTorch.
- **Analysis** (`analyze.py`): requires Matplotlib and NumPy.

## Current scope

The harness is a runnable scaffold with one real theory backend in place.

- `core.characteristic_equation` is the **real** ground truth: it solves the
  spectral characteristic equation `Φ(β; ω) = η_G β² + Ψ*(β; ω) − κβ = 0`, with
  the closed-form tempered-stable adjoint jump symbol `Ψ*`, a bracketed
  root-find for `β(ω)` on `(0, λ)`, and the IFT steerability
  `𝒢 = ‖∇_ω β‖`. V1 uses it directly: the decoupling (`𝒢 → 0` while
  `𝓘 → ∞`) is measured, not assumed, and its IFT gradient is unit-tested
  against finite differences.
- **Aligned utilities** (`core.measurement`, `core.learnability`,
  `core.forced_spectrum`): the GELR combine `μ = Λ·Γ`, KL-measured Fisher /
  γ-fit, the β-estimator (truncated-Pareto MLE), and the learnability-horizon
  estimator (controlled-capacity decoder + rank guard + the two `R_N` scaling
  fits). Unit-tested without torch.
- **Open milestone — the emergent-RNN experiment (V2/V3).** Train multi-gate RNNs
  under SGD-like (AdamW) optimization, measure the *emergent* β from the GELR
  spectrum, then evaluate the learnability horizon `R_N` and Fisher stability at
  that β̂, and the `det F` / Lyapunov endpoints. This is the genuinely faithful
  RNN validation and is **not yet built** (`v2_validation_design.md`).

Pruned as not-theory-objects: reservoir baselines, reservoir memory capacity, and
the autocorrelation-reach proxy. Quarantined as non-evidence sanity tooling: the
forced-spectrum RNN (`experiments/front_rnn.py` + `core/rnn_backend.py`), whose
only legitimate role is checking that a *prescribed* β is recoverable — it is not
the paper's experiment, in which β **emerges** from training.

## Statistical validation policy

Full validation must be reported as an ensemble, not as a representative run.
For each operating point on the front, the full profile runs multiple independent
random seeds and replicas. The statistical unit is one complete quantile-homotopy
path: construct the whole `β_target` sweep with matched quantiles, train/measure it
under one seed/replica, compute the claim-level statistic on that path, and then
average those statistics across paths.

Minimum reporting standard for manuscript figures:

- report mean estimates with 95% confidence intervals across independent paths;
- report β̂ uncertainty from tail-threshold and bootstrap variation;
- report slope uncertainty for the reach--Fisher-stability front;
- report endpoint diagnostics (`det F`, `Λ_hat`) as seed-averaged curves with
  uncertainty bands;
- treat a claim as supported only if the uncertainty band preserves the predicted
  qualitative sign or scaling trend.

The smoke profile already exercises this bookkeeping at tiny scale. The full
profile currently specifies `seeds: 8`, `replicas: 10`, and `bootstrap: 1000`;
these values should be adjusted upward only if the pilot profile shows that the
tail or endpoint estimators remain unstable.

## Hardware and computational scope

- **CPU / Apple Silicon** (e.g. a MacBook): smoke profiles, the
  characteristic-equation backend, all analysis and plotting.
- **CUDA / DGX**: pilot and full profiles once the RNN backend lands —
  estimation (per-checkpoint tail fits, GELR spectra, `det F`, Lyapunov, and
  bootstrap CIs) is the dominant cost and scales with hidden width, replicas,
  seeds, and lag.

The natural split is: develop and validate on the laptop, run production
evidence on the DGX.

## Artifact-format policy

- Scalar-per-point tables → CSV; run/summary metadata → JSON. Plotting reads these.
- Large raw arrays (per-neuron spectra × replicas/seeds, Lyapunov tangents, FIM
  samples, bootstrap draws) → compressed `.npz` via `core.io_utils.save_arrays`
  (`numpy.savez_compressed`). Never dump large arrays to CSV.

Generated `results/` (data and figures) is kept out of git.

## Tests

```bash
python -m unittest discover -s tests
```

Covers the beta-spectrum estimators (including planted-`β` recovery tests), the
learnability-horizon estimator, the reduced reference curves, and the
characteristic-equation backend (`Φ(β_root)=0`, convexity, the existence
threshold, and the IFT gradient vs central finite differences).

## Citation

This repository currently ships with template citation metadata only. Public
manuscript links, DOI information, and the final preferred citation will be
added later. A machine-readable `CITATION.cff` file is included.

## License

Released under the MIT License. See `LICENSE`.
