# Experimental Validation Plan

This is the working plan for empirically validating the reach–sensitivity
trade-off. It is a project note: once the design is stable, the relevant parts
move into `sec:experiments` of the manuscript and this file can be deleted.

Every experiment below is run on **one object**: the realistic multi-gate RNN of the
paper, trained with AdamW, in which the order parameter `beta` is read from the
generalized-effective-learning-rate (GELR) spectrum `mu = Lambda * Gamma`. We do
not validate reservoirs, forced spectra as evidence, or decoder/autocorrelation
proxies (see *What is not evidence*).

Notation is kept identical to the manuscript:

- `beta` — order parameter, the tail exponent of the stationary log-effective-rate
  (GELR) law; `Phi(beta; omega) = eta_G beta^2 + Psi*(beta; omega) - kappa beta = 0`
  is the characteristic equation, `omega` the mesoscopic control vector.
- `G = ||grad_omega beta||` — **parametric steerability** (parametric
  susceptibility of the order parameter), the l2 norm of the IFT sensitivity
  gradient `d beta / d omega_j = - (d Phi / d omega_j) / (d Phi / d beta)`.
- `I(beta) = F_{beta beta}` — **distributional susceptibility**: the Fisher
  information of the stationary spectral law with respect to `beta`; broadening-edge
  scaling `I(beta) ~ C beta^{-gamma}` (`prop:fisher_scaling`).
- `S_F = 1 / I(beta) ~ beta^gamma` — **Fisher stability**.
- `R_N(beta) = log N / (kappa_alpha beta)` — **temporal reach** (the log of the
  sample-supported learnability horizon `H_N = N^{1/(kappa_alpha beta)}`),
  `kappa_alpha = alpha / (alpha - 1)`, `alpha` the driving-noise tail index.
- `N* = { omega : beta_min < beta(omega) < 1 }` — reach–sensitivity band (RSB)
  inside the anti-collapsed domain `A`; `M_L(beta) = 1 - beta` the upper margin.
- Objective map `Q_N(omega) = (R_N, S_F, G, M_L)` (`eq:pareto_map`); the Pareto
  front `P_N*` is its non-dominated image; the practically estimable **2D
  projection** is `P_{R,S} = { (S_F(beta), R_N(beta)) : beta in (beta_min, 1) }`
  (`eq:reach_fisher_projection`).
- `gamma` — Fisher exponent. For the controlled truncated-Pareto spectrum the
  rigorous value is `gamma = 2` (`prop:fisher_scaling`); `gamma in [2, 3]` is the
  conservative envelope for the full Lévy–Fokker–Planck density.

---

## The three experiments (one per theoretical result)

The introduction states three results; each maps to exactly one empirical experiment.
Each experiment runs in two modes — **smoke** (reduced, laptop, pipeline + sign check)
and **full** (publication-level, GPU, with seeds, replicas, and bootstrap CIs).

| # | Manuscript result | Empirical claim to establish | Experiment | What is new to build |
|---|---|---|---|---|
| **1** | Contribution (1): susceptibility decoupling | In a real AdamW-trained RNN, as `beta -> 0` the parametric susceptibility `G = ||grad_omega beta||` collapses **while** the distributional susceptibility `I(beta)` diverges — simultaneously, along the broadening direction. | analytic IFT layer (`rstlib.decoupling`, modality `theory`) + RNN-measured `G` and `I` on the trained networks of Experiment 2 | empirical `G` estimator (control-perturbation finite difference); `I` already exists (KL) |
| **2** | Contribution (2): navigable Pareto front | In a controlled-but-realistic RNN+AdamW, broadening the time-scale spectrum (smaller `beta`) moves the operating point **along the 2D front** `P_{R,S}`, with reach and Fisher stability in direct opposition at the predicted exchange rate `d log R_N / d log S_F = -1/gamma`. | controlled-spectrum RNN (`rstlib.controlled`, modality `rnn`) | implemented; reach axis must be made genuinely `beta`-limited |
| **3** | Contribution (3): endpoint reductions | A **specialization of Experiment 2 at the two ends of the front**: the lower end `beta -> 0` recovers the Fisher edge of criticality (`det F` grows like `beta^{-gamma}`), and the upper end `beta -> 1` recovers the Lyapunov edge of chaos (`Lambda -> 0`), compatible with `sec:departure_eoc`. | endpoint estimators layered on `rstlib.controlled` | `det F` estimator + maximum-Lyapunov estimator |

The experiments are cumulative: Experiment 2 produces the trained networks that Experiments 1 and 3
reuse. Run order is Experiment 2 (placement) → Experiment 1 (decoupling on the placed
networks) → Experiment 3 (endpoint estimators at the extreme placements).

---

## Experiment 1 — the susceptibility decoupling

**Goal.** Establish, on trained networks rather than only analytically, that the
two susceptibilities decouple: `G -> 0` and `I(beta) -> infinity` together as
`beta -> 0` (`cor:sensitivity_decoupling`). The decoupling is what separates the
two classical edges, so it underwrites Experiments 2–3.

**Two estimators (the core deliverable of this experiment).**

1. *Parametric susceptibility* `G = ||grad_omega beta||`. Two layers:
   - **Analytic / IFT (reference, solid):** `rstlib/characteristic_equation.py`
     computes `d beta / d omega_j = -(d Phi/d omega_j)/(d Phi/d beta)` and its norm,
     unit-tested against central finite differences. Run via
     `rst.sh exp1 <profile>` (modality theory).
   - **RNN-empirical (new):** at a trained operating point, perturb each mesoscopic
     control `omega_j` by `+/- delta` (the architecture/optimizer coordinates that
     enter `omega`: input/recurrent gain, gate-bias offset, the GELR rate factor),
     re-measure `beta_hat` after a short re-equilibration, and form the central
     finite-difference gradient `d beta_hat / d omega_j`; `G_hat` is its l2 norm.
     The prediction is that `G_hat` shrinks toward the broadening end.
2. *Distributional susceptibility* `I(beta) = F_{beta beta}`. Use the
   symmetric-KL Fisher between adjacent measured GELR spectra,
   `rstlib.measurement.fisher_information_kl`, optionally cross-checked against the
   analytic `I(beta) ~ C beta^{-gamma}`. The prediction is `I_hat` grows toward the
   broadening end, with a fitted exponent near `gamma`.

**Read-out.** Plot `G_hat(beta_hat)` and `I_hat(beta_hat)` (equivalently
`S_F = 1/I_hat`) over the placed `beta_hat` grid; the claim is supported if `G_hat`
decreases monotonically toward zero while `I_hat` increases without bound as
`beta_hat -> 0`, with the two trends statistically separated.

**Smoke.** `--profile smoke`. Small RNN (hidden ≈ 48), 4–5 placed `beta` points,
a 3-point control stencil for the finite difference, single seed. Success =
pipeline runs, gradient is finite, and the **signs** are right (`G` down, `I` up).

**Full.** `--profile full`. Hidden ≥ 1024, dense `beta` grid across
`(beta_min, 1)`, 5-point stencils, multiple seeds and replicas, bootstrap CIs on
both `G_hat` and `I_hat`, and a fit of `I_hat ~ beta^{-gamma}` with a CI on
`gamma`. Success = the collapse of `G` and the divergence of `I` each hold with
non-overlapping uncertainty bands, and the analytic IFT gradient lies inside the
empirical `G` CI on the regular broadening path.

---

## Experiment 2 — moving along the 2D Pareto front

**Goal.** Show that broadening the spectrum (smaller `beta`) is *movement along the
front* `P_{R,S}` of the paper: reach and Fisher stability trade off at the
predicted exchange rate. This is the causal, front-positioning experiment — `beta`
is controlled so the front coordinate is identifiable, but the network is real and
trained, and `beta_hat` is always measured **after** training.

**Experiment.** `rstlib/controlled.py`
(`rst.sh exp2 <profile>`). For each target `beta`,
matched quantiles build the gate time-scale spectrum, the multi-gate RNN is trained
end-to-end with AdamW (gates remain trainable; a weak anchor keeps the coordinate
identifiable), and the realized `beta_hat` is read from the GELR spectrum.

**Observables and predictions (same notation as the paper).**

- Place each trained network and read `beta_hat`. The scientific pairing uses the
  *measured* exponent: `(S_F(beta_hat), R_N(beta_hat))` with `S_F = beta_hat^gamma`
  and `R_N = log Hat_H_N`, where `Hat_H_N` is the learnability horizon measured by
  end-to-end trainability (largest lag resolvable at fixed budget `N`).
- **Front projection (`eq:reach_fisher_front`):** the `(S_F, R_N)` points trace a
  decreasing convex curve with slope `d log R_N / d log S_F = -1/gamma`
  (`gamma = 2` for the controlled Pareto).
- **Two parameter-free scalings:** at fixed `N`, `log Hat_H_N ~ 1/beta_hat` with
  slope `(log N)/kappa_alpha`; at fixed `beta_hat`, `log Hat_H_N ~ log N` with
  slope `1/(kappa_alpha beta_hat)`.

**Identifiability note (keep this explicit in the manuscript).** The recovery
`beta_hat ≈ beta_target` is a *control-quality check*, not a result — with the
anchor it is near-tautological. The evidence is the independently measured
`R_N(beta_hat)` scaling and the front slope; `beta_target` recovery only certifies
that the front coordinate was placed where intended.

**The reach axis must be `beta`-limited.** The current failure mode is a *flat*
reach axis: every network resolves the same lags, so `R_N` does not move with
`beta` and the slope is meaningless even when placement is perfect. A horizon task
is admissible only if (a) short windows are learnable across the whole `beta`
range, (b) long windows fail first for larger `beta`, (c) the held-out threshold
crossing moves monotonically with `beta_hat`, and (d) increasing `N` extends the
crossing at fixed `beta_hat`. Judge tasks by `controlled_horizon_curve.csv` (the
per-lag held-out curve), not by the fitted slope alone. Candidate tasks:
age-weighted / band-pass memory kernels and multi-kernel targets that cannot be
solved from the most recent part of the state.

**Smoke.** `--profile smoke`. 4 targets in `[0.3, 0.9]`, hidden ≈ 48, two budgets
`N`. Success = `>= 2` valid front points (validity gate below), placement accurate
(`|beta_hat - beta_target|` small), low `beta`-drift, healthy rank — i.e. the
pipeline and placement are sound. The slope is *not* expected to match `-1/2` at
this scale.

**Full.** `--profile full`. Hidden ≥ 1024, ≥ 12 targets spanning `(beta_min, 1)`,
a `beta`-limited horizon task, multiple seeds/replicas, several budgets `N`, and a
bootstrap CI on the front slope and on both scaling slopes. Success = the slope CI
contains `-1/gamma`, both scalings match their parameter-free predictions within
CI, and the horizon curves show the required monotone, `beta`-ordered crossings.

---

## Experiment 3 — endpoint reductions (specialization of Experiment 2)

**Goal.** At the two ends of the placed front, recover the two classical criteria
*as boundary reductions of the same construction* (`sec:departure_eoc`):

- **Lower end `beta -> 0` (Fisher edge of criticality).** The FIM determinant
  diverges along the order-parameter direction:
  `det F_z ~ C beta^{-gamma} det F_{xi xi}` with the transverse block `F_{xi xi}`
  regular (`prop:fisher_uncapped_limit`), so `det F` is driven to its supremum at
  the broadening edge. Estimator target: `det F_hat` rises like `beta^{-gamma}`
  toward the low-`beta` endpoint.
- **Upper end `beta -> 1` (Lyapunov edge of chaos).** Under the one-coordinate
  closure `beta(omega(theta)) = B(Lambda(theta))`, `B(0)=1`, `B'(0) > 0`
  (`prop:lyapunov_closure`), `beta = 1` pulls back to the marginal-stability locus
  `M_EOC = { theta : Lambda(theta) = 0 }`. Estimator target: the largest Lyapunov
  exponent `Lambda_hat -> 0` as `beta_hat -> 1`, with `Lambda_hat < 0` (ordered
  side) inside the band.

**Two estimators (the core deliverable of this experiment).**

1. *FIM determinant* `det F` (Fisher side). The FIM of the state law is
   `F_{ij}(theta) = E_{x ~ mu_theta}[ s_i s_j ]`, scores
   `s_i = d/d theta_i log mu_theta(x)` (`eq:eoc_state_fisher`). In the spectral
   coordinates `z = (beta, xi)`, the `beta`-`beta` entry is exactly the
   distributional susceptibility `I(beta)` of Experiment 1, so a tractable, manuscript-
   compatible estimator is `det F_hat = I_hat(beta) * det F_hat_{xi xi}`, where
   `I_hat` is the KL-Fisher (reused from Experiment 1) and `F_hat_{xi xi}` is the
   transverse block estimated from the body/scale coordinates of the measured
   spectral law (empirical score covariance over `xi`). Report `det F_hat` and check
   the `beta^{-gamma}` rise toward `beta -> 0`; the transverse block must stay
   regular (bounded determinant) for the reduction to hold.
2. *Maximum Lyapunov exponent* `Lambda` (Lyapunov side). Use Benettin
   tangent-evolution on the trained RNN: drive the network (input-driven setting of
   `ceni2020multistability`, or frozen-input for the autonomous map), co-evolve a
   tangent vector through the Jacobian of the gated update, renormalize
   periodically, and average the log growth rate. Report `Lambda_hat(beta_hat)` and
   check `Lambda_hat -> 0` as `beta_hat -> 1` with monotone approach (consistent
   with `B(0)=1`, `B'(0) > 0`).

Both estimators are evaluated **at the same placed networks as Experiment 2**, so the
endpoints are literally the extreme operating points of the validated front, not a
separate construction.

**Smoke.** `--profile smoke`. Few `beta` points near each end. `det F` from a small
state sample with the `I * det F_{xi xi}` proxy; `Lambda` from a short trajectory
with a handful of renormalizations. Success = `det F_hat` increases toward the low
end and `Lambda_hat` approaches `0` from below toward the high end (signs and
monotonicity only).

**Full.** `--profile full`. Dense `beta` grid near each boundary, the full score-
covariance FIM (not only the proxy) with a determinant CI on the low end, and long
multi-seed Lyapunov trajectories with a CI on the high end. Success = `det F_hat ~
beta^{-gamma}` toward `beta -> 0` with the transverse block certified regular, and
`Lambda_hat(beta_hat -> 1) -> 0` within CI with the predicted sign pattern across
the band.

---

## Validity gates (every reported RNN point must pass)

A point contributes to a front fit, a decoupling curve, or an endpoint curve only
if all hold:

- `0 < beta_hat < 1` (inside the RSB), and, for the controlled experiment,
  `|beta_hat - beta_target| <= tol` (placement accurate);
- the base task is learned;
- `beta_hat` is stationary over the late-training window;
- the horizon is off the lag floor and ceiling;
- the effective-rank guard (participation ratio) is healthy;
- the `beta` measured on the fresh horizon-task networks stays close to the base
  network's `beta` (`beta_drift` small) — so `(S_F, R_N)` is a single-`beta`
  pairing.

Smoke runs may emit out-of-gate points as labeled diagnostics; they never enter a
slope, a decoupling fit, or an endpoint fit.

## Key artifacts

- `controlled_front.csv` — one row per placed operating point (`beta_target`,
  `beta_hat`, `S_F`, `R_N`/horizon, rank, drift, validity flag).
- `controlled_horizon_curve.csv` — held-out score for every `beta`, lag/window, and
  budget `N` (the `beta`-limitation diagnostic for Experiment 2).
- `decoupling.csv` — `beta_hat`, `G_hat`, `I_hat` per point (Experiment 1).
- `endpoints.csv` — `beta_hat`, `det F_hat`, `Lambda_hat` per point (Experiment 3).
- `summary.json` — slopes, fitted `gamma`, validity-gate counts, predicted targets.
- `*_spectra.npz` — GELR spectra and `beta` traces for post-hoc checks.

## Reporting standard

Report path-level statistics, not representative single runs. A path is a full
`beta` sweep (controlled) or knob sweep (free-gate). Manuscript-grade minimum:
mean curves with CIs across independent paths; `beta` uncertainty from tail
threshold and bootstrap; front-slope and scaling-slope CIs; explicit validity-gate
counts; horizon curves shown as diagnostic panels whenever a slope is reported; and
a clear separation of analytic evidence (IFT), controlled-placement evidence
(Experiments 2–3), and free-gate ecological evidence.

## The free-gate complement (supporting, not one of the three experiments)

`rstlib/emergent.py` removes the spectral anchor and measures whatever
quasi-stationary GELR spectrum AdamW produces under a swept architecture/optimizer
knob. Its role is *ecological plausibility* — can realistic training land a usable
range of `beta` without prescribing the spectrum? — and it backstops Experiment 2's
identifiability caveat. A narrow or non-monotone emergent `beta` range is a
calibration issue for this complement, not a reason to doubt the controlled
placement workhorse. It is not itself one of the three validation experiments.

## What is not evidence

Useful diagnostics, but never the reach observable or a validation claim:

- reservoir memory capacity; autocorrelation horizon; frozen random-core decoding;
- forced-spectrum `beta` recovery presented as a result rather than a placement
  check;
- KL-Fisher fits on prescribed Pareto spectra presented as a *discovery* of
  `gamma > 2` (the controlled Pareto is `gamma = 2` by construction);
- any front slope reported without its companion `beta`-limited horizon curve.
