# Experimental Validation Plan — The Reach–Sensitivity Trade-Off

> **ALIGNMENT NOTE (read first).** The theory is about **trained multi-gate RNNs
> under SGD-like (AdamW) optimization**, where the spectral exponent β **emerges**
> from the coupled architecture–optimizer dynamics. Sections below that rely on
> *reservoirs*, *prescribed/forced spectra as evidence*, *memory capacity*, or the
> *autocorrelation reach* are **superseded and pruned** — those are not objects the
> theory invokes. The current authoritative plan is:
>
> - **V1 — susceptibility decoupling:** validated analytically via the
>   characteristic equation + IFT (`core/characteristic_equation.py`,
>   `experiments/trade_off.py`). Done.
> - **V2/V3 — emergent-RNN experiment (open):** train RNNs with AdamW, measure the
>   **emergent** β from the GELR spectrum `μ=Λ·Γ`, then evaluate the learnability
>   horizon `R_N` and Fisher stability at that β̂, and the `det F`/Lyapunov
>   endpoints. See `v2_validation_design.md`. Not yet built.
> - Forced-spectrum tooling is **quarantined** as a β-recovery sanity check, not
>   evidence.

## What the campaign verifies — three claims

The campaign verifies the paper's three contributions as three concrete claims about
one object: a single navigated Pareto front realized on the multi-gate RNN of the
manuscript. These three claims are the spine of the plan; everything below is the
working history that led to the current plan. Sections that prescribe spectra or
use reservoir-style observables are retained only as design notes until this file
is rewritten around the emergent-RNN experiment.

**V1 — The trade-off exists, and it originates from the susceptibility decoupling.**
*(verifies Contribution 1; `cor:sensitivity_decoupling`.)* Maximizing temporal reach
drives the order parameter `β → 0`. There the **two distinct sensitivities are
simultaneously at play**: parametric steerability `𝒢 = ‖∇_ω β‖` *vanishes* while the
Fisher susceptibility `𝓘(β)` of the stationary spectral law *diverges*. Showing both
are active — one collapsing, one blowing up, at the same place — is what establishes
the trade-off: reach can be bought only at the cost of steerability and Fisher
stability. *Currently verified by the analytic V1 backend
(`experiments/trade_off.py`); an RNN-level version would be a secondary diagnostic,
not the defining validation.*

**V2 — The trade-off gives rise to a navigable Pareto front.** *(verifies
Contribution 2; `def:rsb`, `cor:reach_sensitivity_tradeoff`.)* Varying `β` across
`(β_min, 1)` traces the front: **each β realizes a distinct architecture–optimizer
pair with a different operating condition** — a different balance of reach,
steerability, and Fisher stability. **No point on the front is "better" than another**;
they are all Pareto-optimal, differing only in which feature they favor. The front is
an object one *navigates*, not a single optimum to locate; the two RSB boundaries
`β = β_min` and `β = 1` map to its two endpoints. *Open: the faithful RNN
validation must train the multi-gate RNN with AdamW, measure the emergent β̂, and
evaluate the learnability horizon `R_N` at that β̂.*

**V3 — The two endpoints recover the two classical criteria exactly.** *(verifies
Contribution 3; `prop:fisher_uncapped_limit`, `prop:lyapunov_closure`.)* The **lower
endpoint** (`β ↓ β_min`) recovers **Fisher-information maximization** — the FIM
determinant diverges (`det F → ∞`), the edge-of-criticality criterion. The **upper
endpoint** (`β → 1`) recovers the **maximum-Lyapunov-exponent criterion** (`Λ → 0`,
edge of chaos). Both are certified by computing the actual diagnostics on the realized
RNNs, so the two most-used criticality prescriptions in recurrent ML appear as the two
endpoints of one front — not as rival, separately-posited targets. *Open for the
RNN validation: measure the endpoint diagnostics (`det F` and `Λ_hat`) directly
on trained networks ordered by emergent β̂.*

## Core technical problem: controlled realization of the front

The hard part is not drawing the analytic front. The hard part is realizing enough
points on it with actual multi-gate RNNs. A black-box knob search is too fragile:
there is no formal reason why an arbitrary physical knob should move the emergent
control vector `ω` smoothly, monotonically, or in the desired direction. The
superseded text below explored a constructive/forced-spectrum realization route;
the current plan instead treats β as an **emergent** property of the trained
architecture--optimizer system.

The controlled route uses the **learnable gates of the manuscript together with
AdamW** — not approximately constant gates. A trained per-neuron gate sets a
per-neuron lag-transport time constant: retention `1-s^{(q)}` applied over lag `ℓ`
gives `Γ^{(q)}_ℓ ≈ exp(-ℓ/τ_q)` with

```text
τ_q = -1 / log(1 - s̄_q)      (≈ 1/s̄_q for small gates),
```

so the gate supplies the transport factor `Γ`. AdamW supplies the per-parameter
adaptive rate `Λ^{(q)}`, and the two combine into the **generalized effective learning
rate** `μ^{(q)}_{t,ℓ} = Λ^{(q)} Γ^{(q)}` (`eq:GELR`) — the per-neuron, per-lag
time-scale population whose tail exponent *is* β. Plain SGD collapses `Λ → μ`
(constant) and removes the optimizer's half of the coupling, so the campaign uses
**AdamW**: it is what realizes the architecture–optimizer system the theory describes.

We can therefore **manufacture the GELR spectrum to a precise β**. Sample target
per-neuron time constants from a tempered-Pareto law with exponent `β_target`,

```text
p_β(τ) ∝ τ^{-1-β_target} exp(-τ/τ_λ),     τ ≥ τ_min,
```

and write them into the gate biases at initialization (and, in the anchored variant,
hold them with a weak spectral prior):

```text
s_q = 1 - exp(-1/τ_q),    gate_bias_q = logit(s_q),
β_target → {τ_q} → {s_q} → gate biases → RNN init/anchor θ_β.
```

This imposes the *transport* tail `Γ` directly; AdamW then supplies the adaptive base
rate `Λ`, and the realized GELR exponent `β̂` is measured on the trained network.
Here the learnability and anticollapse papers give the needed structural fact:
`Λ` is a Rayleigh-quotient projection of the optimizer preconditioner and is
sandwiched between finite positive constants. Therefore, in the GELR product
`μ = Λ·Γ`, the adaptive base rate can change amplitudes and prefactors but cannot
change the asymptotic tail exponent or scaling class imposed by the gate transport.
Thus the construction is expected to give `β̂≈β_target`; the experiment verifies the
finite-width accuracy of this prediction rather than treating tail inheritance as an
unsupported assumption. The construction realizes the *order-parameter coordinate*
that parametrizes the front; the emergent vector `ω` is measured afterward, not
assumed.

**Measure on the quasi-stationary spectrum.** The anticollapse stationary law is a
*late-training* object: the GELR time-scale population reaches a quasi-stationary
distribution only after the training transient. All of β̂, `𝒮_F`, reach, `det F`, and
`Λ_hat` are therefore measured **in the quasi-stationary regime**, certified by a
stationarity check — the windowed tail exponent `β̂(step)` plateaus and the KS
distance between successive spectral windows falls below a fixed threshold. Measuring
during the transient is excluded by protocol.

The experiment proceeds in five controlled layers.

1. **Reference front in the SDE.** First compute the front in the anticollapse SDE,
   where `ω` is directly controlled. This gives the analytic target curve
   `R_N ∝ 𝒮_F^{-1/γ}`, the predicted `𝒢(β)`, and the two boundary reductions.
2. **Constructive gate-spectrum realization.** Build a family of multi-gate RNNs
   indexed by target values `β_target∈(β_min,1)` using the quantile construction
   above. This is the primary navigation mechanism: moving along the front means
   changing the imposed gate time-scale exponent, not discovering it through an
   uncontrolled knob sweep.
3. **Quantile homotopy along the front.** To move from one point to the next, use the
   same underlying quantiles `u_q∈(0,1)` and transform

   ```text
   τ_q(β_new) = F^{-1}_{β_new}(u_q),
   gate_bias_q(β_new) = logit(1-exp(-1/τ_q(β_new))).
   ```

   This produces a smooth, neuron-matched path in network space. It avoids the
   variance of independently resampling a new RNN at every β and gives a genuine
   navigated path, not a cloud.
4. **Training variants, ordered by how controlled they are.** The operating model has
   **learnable** gates under AdamW (anchored / free below); frozen-gate is only a
   diagnostic baseline that isolates the imposed transport spectrum.
   - **Frozen-gate RNN:** gate biases fixed after construction; train readout and/or
     non-gate weights. A clean baseline isolating the imposed `Γ` spectrum — not the
     operating model.
   - **Anchored-gate RNN:** allow gates to train but add a weak spectral anchor that
     keeps the empirical `{τ_q}` distribution near the target law. This tests whether
     the front survives SGD-like training while remaining controlled.
   - **Free-gate RNN:** remove the anchor as a stress test. If the front disappears
     here, that is not a failure of the controlled validation; it says unconstrained
     SGD does not preserve the mesoscopic operating point.
5. **Endpoint certification by the two classical criteria (mandatory).** The front is
   the paper's object *only if* its two ends coincide with where the
   Fisher-information and Lyapunov criteria **independently** place criticality —
   each computed directly on the realized quasi-stationary RNNs, not inferred from β.
   - **Lower endpoint ↔ Fisher-information criterion.** Compute the state-distribution
     FIM determinant `det F` (the `livi2018edge` edge-of-criticality object) across
     the family; require it to diverge/peak and Fisher stability `𝒮_F = 1/𝓘 → 0` as
     `β_target ↓ β_min`. Corroborate with E3: a `det F`-maximizing tuner walks *to*
     this endpoint, confirming the Fisher edge is recovered as the lower-boundary
     reduction (`prop:fisher_uncapped_limit`).
   - **Upper endpoint ↔ Lyapunov criterion.** Compute the largest Lyapunov exponent
     `Λ_hat` of the trained recurrent dynamics (tangent propagation + QR
     re-normalization); require `Λ_hat → 0` as `β_target → 1`. If the one-coordinate
     closure holds for this architecture, `Λ_hat ≈ 0` at the endpoint
     (`prop:lyapunov_closure`); if not, the RSB trade-off still stands but the
     Lyapunov reduction is reported as *unrealized* for this architecture.

   This is the explicit content of "the two extremes relate to the Fisher and Lyapunov
   criteria": both classical diagnostics, run on the actual RNNs, must place
   criticality at our two endpoints.

This is the realistic standard of success. We do not need an uncontrolled
knob-to-`ω` inverse map. We need a controlled family of actual RNNs indexed by target
`β`, enough realized interior points to fit the reach--Fisher-stability exchange
rate once `Ĥ_N` is measured, and endpoint measurements showing that the Fisher and
Lyapunov criteria appear as the two boundary reductions when their respective
assumptions are enforced.

**Why an ML / physics / dynamical-systems reader should care.** Edge-of-chaos and
Fisher-peak tuning are standard heuristics for setting up RNNs and reservoirs, and
both target measure-zero surfaces with no robustness margin. In an *actual trained
gated RNN* the campaign shows that (i) those surfaces are the degenerate ends of one
finite band; (ii) sitting on either end forfeits something real — steerability at the
Fisher edge, reach at the Lyapunov edge; and (iii) operating inside the band is a
better, navigable regime with explicit margins. The deliverable is a concrete
principle — *navigate the band* — backed by measurement, not a new benchmark number.

**The realization, stated honestly.** We force the time-scale exponent β through the
gate spectrum; we do not force the full emergent control vector ω. The protocol
therefore realizes the front constructively in β and then accepts a network only
after the measured β̂, inferred ω, tail fit, Fisher stability, learnability horizon,
and Lyapunov diagnostic are consistent. The decisive front evidence is not supplied
by autocorrelation or memory capacity; it is supplied by the V2b measurement of
`Ĥ_N`, after which the constructed family, ordered by measured β̂, can be tested
against the reach–Fisher slope −1/γ.

**Testbed.** The multi-gate RNN already defined in the manuscript (`sec:rnn_sgd`) —
per-neuron gate as the primary model, shared gate as the architectural negative
control — actual RNNs trained by **AdamW** (so the GELR `μ = Λ·Γ` is fully realized),
in the ML-relevant regime. No GRU/LSTM, no benchmark sweep. The rest of this document
is the operational protocol that establishes the three claims: a small number of
decisive experiments, each isolating one and stating what would falsify it.

---

**Two controlled ingredients specific to this model.**

1. **Closed-form ground truth.** Because β is the unique positive root of the
   characteristic equation `Φ(β;ω) = η_G β² + Ψ*(β;ω) − κβ = 0`
   (`eq:characteristic_equation`), the theory gives analytic curves for
   β(ω), for steerability `𝒢 = ‖∇_ω β‖` via the IFT
   `∂β/∂ω_j = −∂_{ω_j}Φ / ∂_β Φ` (`eq:ift_sensitivity`, `prop:spectral_sensitivity`),
   and for `𝓘(β) ~ β^{−γ}`, γ∈[2,3] (`prop:fisher_scaling`, `rem:two_limits`).
   These cost almost nothing (1-D root-finds and derivatives of Φ). **Every
   experiment overlays simulated estimates on analytic curves; the falsifier is a
   departure of the simulated coupled system from its own mesoscopic prediction.**
2. **The gate spectrum as a constructive control.** The per-neuron gate lets us
   prescribe a heterogeneous time-scale population directly; a shared gate collapses
   that population. This is a first-class experiment (E2′), not just a configuration
   choice.

---

## 1. Model and controls

**Architecture (only this one).** The multi-gate RNN of `sec:rnn_sgd`,
`h_t = (1−s_t)⊙h_{t−1} + s_t⊙tanh(W_h x_t + U_h h_{t−1} + b_h)`, in two gate variants:

- **(A) per-neuron gate** `s_t ∈ (0,1)^H` — the diagonal-gate instantiation that
  produces the heterogeneous population of effective time scales. **Primary testbed.**
- **(B) shared gate** `s_t` scalar (one gate for all H neurons) — the collapse
  control.

Trained by **AdamW** (an adaptive SGD-like update, `eq:sgd_update`), with
**learnable** gates. The neuron-wise effective rate factorizes as
`μ^{(q)}_{t,ℓ} = Λ^{(q)} Γ^{(q)}` (GELR, `eq:GELR`): `Γ` the gate transport, `Λ` the
AdamW per-parameter rate. Plain SGD is the degenerate `Λ=μ` (constant) case that
removes the optimizer's half of the coupling — we use AdamW so the full per-neuron,
per-lag effective-rate spectrum arises. β is the tail exponent of that spectrum once
it reaches its **late-training quasi-stationary** form.

**Controlled realization vs emergent validation — read this first.**
`ω = (κ, η_G, η_J, α_jump, λ)` describes the *emergent* stationary law of the
effective-rate population. We do not assume that arbitrary training knobs map
cleanly to these controls. Instead we control the gate time-scale distribution
directly and then infer `ω_hat` afterwards.

| Quantity | How it is controlled or measured | Role |
|---|---|---|
| target exponent `β_target` | imposed by sampling gate time scales from a tempered Pareto law | navigation coordinate for the front |
| gate time scales `{τ_q}` | converted exactly to gate biases via `s_q=1-exp(-1/τ_q)` | constructive realization layer |
| recurrent gain / weight scale | calibrated separately; used to approach the Lyapunov endpoint | upper-boundary diagnostic |
| injected tail index `α_jump` | optional multiplier for checking `β_dim=1-1/α_jump` | floor-shift validation |
| emergent controls `ω_hat` | inferred from log-rate trajectories after training/relaxation | consistency check, not a dial |

### Realizing pairs that move along the front *(controlled version)*

The main sweep is a quantile homotopy in the imposed gate spectrum:

```text
u_q fixed across the sweep,
τ_q(β) = F^{-1}_β(u_q),
s_q(β) = 1-exp(-1/τ_q(β)),
gate_bias_q(β)=logit(s_q(β)).
```

This produces matched networks whose only intended mesoscopic change is the tail
exponent of the gate time-scale population. The validation loop is therefore

```text
target β → constructed gate spectrum → trained / relaxed RNN
         → measured β_hat, S_F_hat, dynamical diagnostics, Λ_hat, inferred ω_hat
         → V2b: measured learnability horizon H_hat_N.
```

The decisive evidence is not that uncontrolled knobs discover the front. It is
that the controlled family of actual RNNs first realizes an ordered `β_hat`
family, and then the measured learnability horizon on that family follows the
reference front `R_N ∝ 𝒮_F^{-1/γ}` with the predicted endpoint signatures. If the
measured `β_hat` does not track the constructed `β_target`, or if the inferred
`ω_hat` does not satisfy the characteristic equation, then the constructive
realization has failed and the experiment stops before any Pareto-front claim.

### Statistical validation rule

No manuscript claim is accepted from a single training run. The full validation is
an ensemble protocol. For each target point on the front, run multiple independent
random seeds and replicas; for the front itself, use the **complete quantile-homotopy
path** generated by one seed/replica as the statistical unit. That is, compute the
front slope, endpoint trends, β̂ tracking error, and retargeting metrics separately
for each path, then report means and 95% confidence intervals across paths.

This distinction matters. Pointwise bootstrap uncertainty answers whether a local
tail fit is stable; seed/replica uncertainty answers whether the scientific claim
survives different random initializations, optimizer noise, and finite-width
realizations. Both must be reported:

- β̂: tail-threshold uncertainty, bootstrap uncertainty, and seed/replica variation;
- reach--Fisher front: path-level slope mean and 95% CI, computed only after the
  V2b learnability horizon `Ĥ_N` is measured;
- V1 decoupling: seed-averaged curves for `𝒢`, Fisher stability, and reach, with
  the sign of the broadening trend preserved by the confidence band;
- V3 endpoints: seed-averaged `det F` and `Λ_hat` curves with uncertainty bands;
- E4 payoff, if run: task metrics reported as means with uncertainty, never as a
  single best seed.

The pilot profile exists to estimate these variances and freeze the minimum full-run
sizes. The full profile should be scaled only until the uncertainty bands are narrow
enough to decide the pre-registered signatures and falsifiers below.

---

## 2. What we measure (estimators vs analytic ground truth)

All simulated estimators come from one ensemble of rollouts per operating point.

| Quantity | Analytic ground truth | Simulated estimator |
|---|---|---|
| **β** | positive root of `Φ(β;ω)=0` | Hill/ML tail fit on the pooled **GELR effective-rate population** (per neuron, per lag; `μ = Λ·Γ`, `τ = 1/μ̄`), measured on the **late-training quasi-stationary spectrum**, `p(τ)~τ^{−1−β}` — **see tail protocol below** |
| **𝒢** (control-parameter steerability) `= ‖∇_ω β‖` | IFT: `−∂_{ω_j}Φ/∂_β Φ` | **SDE (T0) only**, where ω is a settable simulation parameter: `∂_{ω_j}β ≈ [β̂(ω+h e_j) − β̂(ω−h e_j)]/2h`, CRN across ± runs |
| **constructed-path response** | monotone change under the imposed β homotopy | **RNN (T1)**: `d β_hat / d β_target`, plus the cost of retargeting gate biases along the quantile homotopy |
| **𝓘(β)** | `β^{−γ}`, γ=2 normalized-tail (exact), γ∈[2,3] envelope | `𝓘̂ = 2·KL(p_β ‖ p_{β+δ})/δ²` from adjacent tail fits |
| **reach R_N** | `log N/(κ_α β)` | **V2b trainability horizon**: freeze the realized β̂-core, train a controlled-capacity decoder at fixed sample budget N over a log grid of lags, and estimate the largest learnable lag `Ĥ_N`; autocorrelation reach is reported separately as a mechanistic diagnostic, not as `R_N` |
| **Λ** (Lyapunov endpoint diagnostic) | under the one-coordinate closure, `β≈1` corresponds to `Λ≈0` | largest finite-time / conditional Lyapunov exponent of the trained recurrent dynamics, computed with tangent propagation and QR re-normalization under the chosen autonomous or input-driven protocol |

**Steerability — what is tested where.** The analytic steerability
`𝒢=‖∇_ωβ‖` is tested cleanly only in the SDE, where `ω` is a controlled variable.
The forced-spectrum RNN does not estimate an unknown knob-to-`ω` Jacobian. Instead,
it tests the operational consequence: as the lower edge is approached, retargeting
the realized spectral exponent becomes increasingly ineffective or costly, while
Fisher stability simultaneously collapses. This is measured through the constructed
β-homotopy (`dβ_hat/dβ_target`) and through retargeting cost, not by pretending that
gate-bias changes are identical to control-parameter perturbations.

**Tail-estimator protocol (pre-registered — this is the statistical bottleneck).**
β̂ is where a reviewer will attack, so fix the procedure in advance: (i) automatic
tail-threshold `x_min` by the Clauset–Shalizi–Newman KS-minimization, reported with a
**Hill stability plot** (β̂ vs `x_min`) to show a plateau; (ii) **bootstrap CIs** on
β̂ over replicas and over `x_min`; (iii) cross-check the pure-power-law fit against
**truncated / tempered-Pareto** fits (the model has tempering λ), reporting the
preferred form by AIC and confirming β̂ is stable across them; (iv) a goodness-of-fit
p-value. All downstream β-ordering uses the same frozen procedure.

Derived: **Fisher stability** `𝒮_F = 1/𝓘̂`; **robustness** = behavior retention
under fixed-norm parameter perturbation (theory: fragility ∝ 𝓘); **adaptability**
= control effort to re-tune the constructed spectrum to a new β target.

---

## 3. Testbed ladder (all cheap; cost is estimation, not size)

- **T0 — anticollapse SDE.** Directly simulate the Lévy-driven log-rate process
  `ζ_q = log μ̄_q`; validates the stationary-law layer (β-root, tail, IFT
  sensitivities, Fisher scaling) in isolation. Cheapest.
- **T1 — forced-spectrum multi-gate RNN.** Gate time scales are prescribed from a
  tempered Pareto law with chosen `β_target`; gate biases are fixed or weakly
  anchored. This is the first RNN experiment and the primary front-revealing test.
- **T1-free — released-gate multi-gate RNN.** Same initialization, but gate biases
  are allowed to drift under SGD. This is a stress test of whether unconstrained
  training preserves the constructed operating point.
- **T1-shared — shared-gate variant.** Same network, scalar gate; the collapse
  contrast (E2′).
- **T2 — per-neuron RNN on the composite task.** The payoff (E4).

Pilot first: smallest (H, sequence length T) at which β̂ is stable against the
analytic root. Do not scale past it — resolution of β, not size, is what we buy.

---

## 4. The master ensemble (one object, four harvests)

K ≈ 12–20 operating points realized as a **quantile homotopy** in the prescribed
gate time-scale spectrum, spanning target exponents from the interior toward the
Fisher side and up to the β≈1 side. At each target β, M replicas share the same
underlying quantiles but differ in random recurrent/readout initialization.
Harvest β̂, 𝓘̂, dynamical-memory diagnostics, retargeting cost, and Λ̂ from the
same runs. This forced-spectrum ensemble yields **E0, E1, E2, E2′, E3L, E5, and
the realization layer for V2b**. The measured reach–Fisher front itself requires
the separate learnability-horizon experiment, because the manuscript's reach is
`R_N=log H_N`, not memory capacity or autocorrelation.
For reporting, the complete β-homotopy produced by one seed/replica is treated as
one independent path. Front slopes and endpoint trends are first computed per path
and only then averaged across paths.

---

## 5. Experiments — what / why / how

### E0 — Forced-spectrum multi-gate RNN realizes the β-homotopy *(first experiment)*
- **What.** Build actual multi-gate RNNs whose gate time-scale population has a
  prescribed tail exponent β by construction, then sweep β through the RSB and
  verify that the trained network realizes and preserves the ordered β̂-family.
- **Why.** This is the controlled realization experiment. It avoids the impossible
  assumption that arbitrary training knobs invert to `ω`, while still using the real
  multi-gate architecture. It supplies the networks on which the actual
  learnability-horizon front will be measured.
- **How.** For each target β, sample fixed quantiles `u_q`, set
  `τ_q(β)=F^{-1}_β(u_q)`, convert them to gates
  `s_q=1-exp(-1/τ_q)`, and set `gate_bias_q=logit(s_q)`. Use frozen gates first;
  train readout and/or non-gate weights. Then repeat with weakly anchored gates.
  Measure β̂, Fisher stability `𝒮_F`, autocorrelation reach as a dynamical
  diagnostic, and Λ̂.
- **Signature.** β̂ tracks β_target; autocorrelation reach increases as β̂
  decreases; moving β changes the network features as predicted. The frozen-gate
  case is the cleanest expected success.
- **Falsifier.** β̂ does not track β_target, the time-scale tail is not recovered, or
  the dynamical-memory diagnostic has the wrong sign even in the frozen-gate family.

### E1 — The mesoscopic reduction holds *(foundation)*
- **What.** Measured β̂ matches the analytic root of `Φ(β; ω_inferred)=0`, where ω
  is *inferred* (not set) by fitting the SDE to the measured log-rate trajectories.
- **Why.** Everything downstream assumes the RNN's effective-rate population obeys
  the modeled stationary law (`eq:left_tail`, `eq:characteristic_equation`).
- **How.** Use the forced-spectrum sweep from E0; for each network infer ω from the
  log-rate trajectories and overlay β̂ on the analytic root. This closes the loop
  target β → constructed gate spectrum → trained / relaxed RNN → inferred ω →
  predicted β → measured β̂.
- **Signature.** β̂ tracks the root across the realized cloud; clean `τ^{−1−β}` tail.
- **Falsifier.** β̂ departs from the root, or no power-law tail emerges.

### E2 — The susceptibility decoupling *(the linchpin)*
- **What.** As β↓0, `𝒢̂ → 0` while `𝓘̂ ~ β^{−γ} → ∞`.
- **Why.** `cor:sensitivity_decoupling`, `prop:vanishing_parametric_sensitivity`,
  `prop:fisher_scaling` — the central mechanism, with a sign.
- **How.** On T0, plot analytic / finite-difference `𝒢(β)` and `𝓘(β)` directly. On
  the forced-spectrum RNN, plot the operational counterparts: Fisher stability,
  retargeting cost, and `dβ_hat/dβ_target` along the quantile homotopy. Fit
  `log 𝓘̂` vs `log β̂` on the small-β tail.
- **Signature.** T0 shows the exact decoupling; T1 shows the same Fisher divergence
  and increasing retargeting difficulty as β decreases; **γ ∈ [2,3]**.
- **Falsifier.** Fisher stability does not collapse as β decreases, γ lies outside
  [2,3], or the forced-spectrum RNN remains equally easy to retarget at the lower
  edge.

### E2′ — Heterogeneity generates the band *(per-neuron vs shared gate)*
- **What.** The per-neuron gate produces a broad time-scale population with
  well-defined β and the decoupling; the shared gate collapses it to a single
  coordinate with no band.
- **Why.** The per-neuron gating *is* the stated source of the heterogeneous time
  scales; collapsing it should recover the single-time-scale regime the Lyapunov
  reduction assumes (`subsec:lyap_eoc`, `prop:lyapunov_closure`).
- **How.** Run T1 vs T1-shared at matched controls; compare the `{τ_q}`
  distributions, β̂, and whether 𝒢̂/𝓘̂ exhibit the decoupling.
- **Signature.** Per-neuron: broad power-law tail, decoupling present. Shared:
  degenerate population, no power-law tail, behavior reducible to one effective rate.
- **Falsifier.** Shared gate still produces a broad band, or per-neuron fails to.

### E3 — Fisher-peak tuning walks into the excluded edge
- **What.** Maximizing Fisher information drifts the per-neuron RNN to β↓0 and
  halts where steerability has collapsed.
- **Why.** `prop:fisher_uncapped_limit` — the Fisher edge is the uncapped
  lower-boundary reduction; failure mode = high distinguishability, weak steerability.
- **How.** In T0, run uncapped Fisher maximization in the controlled ω-space. In the
  forced-spectrum RNN, compare the Fisher objective across the constructed β-family:
  the maximum should occur at the smallest available β, i.e. the lower endpoint of
  the constructed sweep.
- **Signature.** Fisher maximization selects the smallest β available; the endpoint
  has maximal 𝓘̂, minimal Fisher stability, and poor retargetability.
- **Falsifier.** Tuner lands at a steerable interior point.

### E3L — The Lyapunov edge is the upper endpoint
- **What.** As the continuation path approaches the upper end of the broad band,
  `β_hat → 1` and the measured largest Lyapunov exponent approaches zero.
- **Why.** `prop:lyapunov_closure` — the Lyapunov edge of chaos is not assumed to be
  identical to the RSB boundary in general. It is recovered only when the trained
  RNN realizes the one-coordinate spectral closure in which the broad time-scale
  population is effectively summarized by a single marginal stability coordinate.
- **How.** Along the high-β end of the continuation path, compute the largest
  finite-time / conditional Lyapunov exponent of the trained recurrent dynamics using
  tangent propagation and QR re-normalization. Use the protocol appropriate to the
  setting: autonomous dynamics for frozen recurrent maps, input-driven conditional
  exponents for driven tasks. Plot `Λ_hat` against `1−β_hat` and compare with
  recurrent-gain / spectral-radius proxies only as diagnostics, not as definitions.
- **Signature.** Near the upper endpoint, `β_hat≈1` and the confidence interval for
  `Λ_hat` contains zero, while the same networks remain away from the Fisher-fragile
  lower edge. The shared-gate control should make this relation sharper, because it
  deliberately collapses the population toward the single-time-scale regime.
- **Falsifier.** `β_hat≈1` is reached but `Λ_hat` remains clearly negative or positive,
  or `Λ_hat≈0` occurs at β values unrelated to the upper boundary. In that case the
  one-coordinate Lyapunov closure is not realized by this architecture/knob regime,
  even if the RSB trade-off itself is still observed.

### E4 — The payoff: navigating the band beats the edges *(headline)*
- **What.** An RSB-interior point dominates both edges on a task rewarding reach
  **and** adaptability **and** robustness.
- **Why.** `cor:reach_sensitivity_tradeoff`, `def:rsb`, the Pareto reading — the
  band is operational because all three margins stay positive.
- **How.** Composite task on the per-neuron RNN:
  1. **Reach phase** — long-delay recall/integration at horizon H₁.
  2. **Adaptation checkpoint** — horizon shifts to H₂; re-tune via the broadening
     control κ only (no full retrain); measure success/cost.
  3. **Robustness** — fixed-norm weight perturbation throughout; measure retention.
  Three capacity-matched models at β ≈ β_min, interior, β ≈ 1; score = combined
  (reach, adapt, retention).
- **E4a companion (from master ensemble).** Measured reach vs `𝒮_F = 1/𝓘̂` over
  the sweep; fit log–log slope = **−1/γ** (`eq:reach_fisher_front`); edges as
  zero-margin endpoints.
- **Signature.** Broadening-edge model wins phase 1 but **cannot be re-tuned**
  (β stuck) and degrades most under perturbation; β=1 model robust/steerable but
  **shorter reach within the broad side** (not collapsed or pathological — it is the
  benign moment-transition boundary); **interior gives up little reach while staying
  re-tunable and robust → best combined score.** Front shows clean −1/γ slope.
- **Falsifier.** An edge model ties the interior; or no −1/γ regime in the front.

### E5 — Boundaries move where the theory says *(confirmatory)*
- **What.** The lower floor tracks the predicted threshold laws.
- **Why.** `def:rsb`: `β_dim = 1 − 1/α_jump` (parameter-free), `β_dist = S_max^{−1/γ}`.
- **How — note the asymmetry of effort.**
  - **α_jump (a real physical multiplier):** inject α-stable gradient noise of
    controlled tail index and re-run the continuation; check the binding floor tracks
    `1 − 1/α_jump`. This is genuine experimentation and the strong test.
  - **S_max (post-processing, not an experiment):** with γ fixed from E2, `β_dist =
    S_max^{−1/γ}` is a *tolerance analysis* on data already collected — re-thresholding,
    not new runs. It only becomes a physical experiment if a **capped-Fisher training
    objective** is actually implemented; otherwise present it as analytic and label
    it as such.
- **Signature.** Floor tracks `1 − 1/α_jump` across the injected α sweep.
- **Falsifier.** Floor does not track `1 − 1/α_jump`.

---

## 6. Compute plan and discipline

**Cost driver.** Statistical estimation, not model size: the dominant term is
estimating β̂, Fisher stability, reach, and Λ̂ across K forced-spectrum operating
points and M replicas. The analytic side is free.

**Discipline (anti-bloat, applied to FLOPs):**
- **Pilot** to fix minimal (H, T) with β̂ stable against the analytic root; freeze.
- **Matched quantiles** across β values — the same `u_q` are reused along the
  homotopy, reducing variance across the front.
- **Reuse rollouts** across β̂, 𝓘̂, reach.
- **Bounded, pre-registered grid** (report as a table):

| Parameter | Symbol | Planned value |
|---|---|---|
| operating points (forced β homotopy) | K | 12–20 |
| replicas per point | M | set by target Var(β̂) ≈ β²/k_tail |
| forced-spectrum variants | — | frozen gates, anchored gates, free gates |
| independent seeds | — | ≥ 8 for full validation, adjusted by pilot variance |
| bootstrap samples | — | ≥ 1000 for full validation |
| confidence level | — | 95% intervals reported on all claim-level quantities |
| hidden width / seq length | H, T | from pilot |
| gate variants | — | per-neuron (primary), shared (E2′) |
| E5 multiplier | — | 3–4 α_jump (S_max is post-processing) |

**Sequencing (all DGX; first tier bounded and self-contained):**
1. **T0 SDE** → analytic front, exact decoupling, and reference endpoint behavior.
2. **T1 forced-spectrum / T1-shared** → E0, E1, E2, E2′, E3L, E4a.
3. **T2** → E3 (Fisher-peak drift), E3L (Lyapunov endpoint), E4 (payoff).

**Priority tiers — the theory must not depend on E4.**
- **Minimum convincing package: E0 + E1 + E2 + E2′ + V2b.** The forced-spectrum RNN
  realizes the β-homotopy (E0), the stationary law holds (E1), the decoupling has
  teeth (E2), heterogeneity is the architectural cause (E2′, the clean negative
  control), and the measured learnability horizon follows
  `H_N = N^{1/(κ_α β̂)}` (V2b). This package validates the trade-off geometry
  without the composite task.
- **Headline if it works: E4.** The operational payoff is the most compelling story,
  but it is ambitious and the theory's correctness does not rest on it — run it after
  the minimum package lands.
- **Supporting: E3, E3L, E5(α_jump).**

---

## 7. Deliverables (figures → manuscript)

- **F0 (E0):** forced-spectrum multi-gate RNN β-realization: β̂-vs-β_target with
  seed/replica uncertainty, plus autocorrelation reach as a mechanistic diagnostic
  (explicitly labeled as not `R_N`).
- **F1 (E1):** β̂ vs analytic Φ-root using inferred ω; tail inset.
- **F2 (E2):** SDE 𝒢(β) and RNN Fisher stability / retargeting cost over β; γ-fit
  with CI. *Key figure.*
- **F2′ (E2′):** `{τ_q}` distributions and decoupling, per-neuron vs shared gate.
- **F3 (E3):** Fisher-peak β-trajectory and 𝒢̂ collapse; interior contrast.
- **F3L (E3L):** `Λ_hat` versus `1−β_hat` near the upper endpoint; CI showing whether
  `Λ_hat≈0` coincides with `β_hat≈1`.
- **F4 (V2b/E4):** measured learnability horizon `Ĥ_N` across β̂ and N, showing
  `log Ĥ_N ∝ 1/β̂` at fixed N and `log Ĥ_N ∝ log N` at fixed β̂; the
  reach–𝒮_F front with slope −1/γ is plotted only from this measured `R_N`.
- **F5 (E5):** measured floor vs `1 − 1/α_jump` (physical); `S_max^{−1/γ}` overlaid
  as the analytic tolerance curve, labeled as post-processing.

Each figure carries one claim and one falsifier. The analytic ground truth runs
under every simulated curve, the forced gate spectrum ties heterogeneity to the band,
and the headline (E4) is engineered so the interior can only win if the theory is
right — all on the single multi-gate RNN, no benchmark sweep.

**The decisive evidence, stated once.** Forced-spectrum multi-gate RNNs first
realize an ordered β̂-family. On that family, the measured learnability horizon
`Ĥ_N` scales as `N^{1/(κ_α β̂)}` and therefore traces the predicted
reach–Fisher-stability curve with slope −1/γ, while the lower edge shows Fisher
instability and retargeting difficulty. If that holds, the Pareto-front story is
experimentally believable — independent of whether the composite-task payoff lands.
