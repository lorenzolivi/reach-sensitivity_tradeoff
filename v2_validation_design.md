# V2 validation design — pinned to the manuscript's reach

## The object we must validate

The manuscript's temporal reach is **not** memory capacity and **not** an
autocorrelation horizon. It is the **learnability horizon** (sample-complexity),

    H_N(β) = N^{1/(κ_α β)},     R_N(β) = log H_N = (log N) / (κ_α β),     κ_α = α/(α-1),

(`eq:learnability_horizon`, line 582; `R_N = log N/(κ_α β)`, line 1466). `R_N` is
the log-reach used in the reach–Fisher front (`eq:reach_fisher_front`, slope
`-1/γ`). `α` is the driving-noise tail index (`α_jump`).

Lesson learned: a frozen **linear** readout horizon on a diagonal reservoir is a
*decoder/rank* observable, not `R_N` — it rank-collapses exactly like memory
capacity (participation ratio ~1.5; slope came out the wrong sign). So the
diagonal reservoir is the wrong substrate for the learnability horizon, and is
retained ONLY for spectral/autocorrelation calibration.

## The clean split (do not fuse these into one number)

| layer | claim | status |
|---|---|---|
| **V2-realization** | the RNN realizes and preserves a prescribed β | **strong** (pilot: β error ≈0.02, gate corr 0.999997) |
| **V2-dynamical-diagnostic** | autocorrelation reach increases as β↓ | **done**, label as *mechanistic diagnostic*, NOT `R_N` |
| **V2-learnability-horizon** | measured `Ĥ_N(β)` follows `N^{1/(κ_α β)}` | **to build** (trainability experiment, below) |
| **V2-front** | `(S_F=β̂^γ, R_N=log Ĥ_N)` points trace slope `-1/γ` | follows once `Ĥ_N` is measured |

The Fisher axis stays analytic `S_F = β̂^γ` (`prop:fisher_scaling`, γ=2 for the
forced Pareto); β̂ orders the networks along the front. Only the reach axis is
genuinely measured — by `Ĥ_N`, not the autocorrelation proxy.

## V2-learnability-horizon protocol (matches H_N)

For each realized β̂-network:

1. **Lag-task family.** Targets at lag ℓ, `y_t = u_{t-ℓ}` (copy) or a fixed
   nonlinear `f(u_{t-ℓ})`, ℓ on a log grid.
2. **Fixed sample budget N.** Train the decoder on exactly N samples; evaluate on
   held-out test. The horizon is where N samples no longer resolve the lag — this
   is what makes it the *sample-complexity* `H_N`, not a dynamical timescale.
3. **Decoder choice (this is the crux).** Freeze the recurrent core at β̂ (so β̂
   is not perturbed) and train a **controlled-capacity nonlinear decoder** (e.g.
   a small regularized MLP) on the frozen representation. A *linear* readout
   rank-collapses (the failure we just diagnosed); an *uncapped* decoder would be
   capacity-limited, not sample-limited. So the decoder must be nonlinear enough
   to avoid the rank bottleneck but regularized so the binding constraint is N.
4. **Horizon.** `Ĥ_N(β̂) = ` largest ℓ with held-out success ≥ θ (interpolate the
   threshold crossing in log ℓ). `R̂_N = log Ĥ_N`.

### Two checkable scalings (this is the real validation, not a single slope)

- **At fixed N:** `log Ĥ_N ∝ 1/β̂`, slope `(log N)/κ_α`.
- **At fixed β̂:** `log Ĥ_N ∝ log N`, slope `1/(κ_α β̂)`.

Both predicted constants are *known* from `κ_α = α/(α-1)` and `N`, so this is a
quantitative test with no free parameter — far stronger than matching one slope.

### Guards (so we don't re-measure a rank artifact)

- **Effective-rank guard.** Report the participation ratio of the frozen
  representation per β̂. If it collapses at small β̂, the decoder is rank-limited
  and `Ĥ_N` is untrustworthy there — flag rather than report a spurious horizon.
- **Decoder-capacity control.** Sweep N at one β̂ to confirm `Ĥ_N` is
  *N*-limited (grows with N), not capacity-limited (flat in N). If flat, the
  decoder is too strong/weak and the budget isn't binding.
- **β̂ stability.** Confirm freezing the core leaves β̂ unchanged during decoder
  training (no spectral drift).

## Findings from in-sandbox calibration (why V2b must train end-to-end)

We built the estimator (`core/learnability.py`, unit-tested: controlled-capacity
linear+nonlinear decoder, horizon extraction, effective-rank guard, both scaling
fits) and tried to calibrate `Ĥ_N` on *frozen* controlled substrates. All frozen
substrates fail, for instructive reasons:

- **Diagonal leaky bank, scalar input** — rank ~1.5 (the original failure).
- **Gated reservoir realizing β, scalar input** — still rank ~1.6: the slow units
  that carry long memory are gated *off* the recurrent mixing and become near
  scalar multiples of one slow integral. Even a pure ESN with scalar input is
  rank ~2.6 (a single input excites only a low-dimensional Krylov subspace).
- **Gated reservoir, multi-D input** — rank healthy (~21), but a *single delayed
  channel* cannot be resolved at budget N (interference from the other channels +
  recurrent mixing) → `Ĥ_N` floors.

Mechanism: a *random* core does not make a *specific* long-range dependency
linearly-or-nonlinearly decodable. Representing that dependency is precisely what
*training* does. So:

> **`Ĥ_N` is only meaningful on a network TRAINED to represent the dependency.**
> Freeze-then-decode on a random core measures interference/rank, not learnability.

This refines the protocol: V2b is a genuine **trainability experiment** — train the
multi-gate RNN end-to-end on the lag-ℓ task at budget N, sweep ℓ (and N), and read
off the largest learnable lag. The frozen-core + decoder route is retained only as
a *rank/interference guard*, not as the measurement. The estimator and guards are
ready; the experiment is torch + M5.

## What this is NOT

- Not a linear readout on frozen states (rank-limited → wrong object).
- Not the diagonal reservoir (degenerate substrate for decoding).
- Not the autocorrelation reach (dynamical proxy; keep as diagnostic).
- Not a floor-corrected autocorrelation slope tuned to `-0.5` (that was the drift).

## Manuscript framing

- **V1**: theory/IFT susceptibility decoupling (`cor:sensitivity_decoupling`) — solid.
- **V2a**: forced-spectrum RNN realizes β̂ accurately — solid.
- **V2b**: measured learnability horizon `Ĥ_N` scales as `N^{1/(κ_α β̂)}` — the
  empirical reach result.
- **V2c**: `(S_F, R_N)` points trace the `-1/γ` reach–Fisher front.
- **Autocorrelation reach**: mechanistic diagnostic explaining *why* smaller β
  carries longer temporal structure (supporting, not the reach claim).

Compute note: V2b is a trainability experiment (torch), cannot be pre-calibrated
on the diagonal reservoir, and must run on the RNN with the guards above.
