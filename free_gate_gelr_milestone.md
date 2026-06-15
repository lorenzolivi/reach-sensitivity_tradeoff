# Milestone: free-gate emergent-GELR (where measuring γ becomes real)

## Why this milestone exists

The current RNN front **prescribes** a truncated-Pareto gate spectrum. A Pareto's
Fisher in β is the rigorous normalized-tail case **γ = 2** (`prop:fisher_scaling`),
so:

- the forced-Pareto front targets slope **−1/2**, not the full-density envelope −1/γ
  with γ ∈ (2, 3];
- a γ "measured" by KL across prescribed spectra only **recovers ≈ 2** — a
  consistency check, **not a discovery** (verified: KL-Fisher on a pure Pareto
  returns γ ≈ 1.96).

To measure a γ that can genuinely exceed 2 — the conservative envelope of the full
Lévy–Fokker–Planck stationary density — the spectrum must be **emergent**, i.e. not
prescribed. That is this milestone.

## What changes

| Axis | Forced-Pareto (now) | Free-gate emergent-GELR (this milestone) |
|---|---|---|
| β | prescribed, MLE-recovered | **emergent**: free gates relax under AdamW; measure quasi-stationary β |
| reach | memory capacity (already emergent) | unchanged |
| Fisher Î(β) | KL on prescribed Pareto → γ≈2 (circular) | **KL on emergent GELR spectra → γ can exceed 2 (non-circular)** |
| Λ (AdamW) | bypassed (`lambda_mode: uniform`) | **enters legitimately** (`lambda_mode: adamw`), winsorized, sandwich-checked |

Concretely: `gate_mode: free` (no anchor), `lambda_mode: adamw`, and β is read from
the trained network's quasi-stationary GELR spectrum rather than from `β_target`.

## Staging (don't turn everything on at once)

1. **Free gates, uniform Λ.** Initialize gate spectra across the band, train freely,
   measure the quasi-stationary spectrum. Question: does the emergent gate spectrum
   still span a β range, and does KL-Fisher give γ ≈ 2 (Pareto-like) or already
   deviate? This isolates "gates relax somewhere useful" from Λ effects.
2. **Free gates, AdamW Λ (winsorized).** Turn on `lambda_mode: adamw` with Λ
   clipping. Question: does γ move into (2, 3]? Does the sandwich hold numerically
   (`lambda_ratio` bounded after winsorization)?

## Prerequisites / guards (each is a gate, not a nice-to-have)

- **Emergent β must span a range.** Free gates can collapse to a single β (no
  spread → no front). Initialize across the band and verify the post-training β
  spread before computing any slope. If it collapses, the front is undefined — fix
  initialization/regularization first.
- **Λ must satisfy the sandwich numerically.** Report `lambda_ratio` after
  winsorization; if it's large (the pilot saw raw ≈ 128), the GELR β is dominated by
  the optimizer, not Γ, and β is untrustworthy. Gate the result on a bounded Λ ratio.
- **KL-Fisher needs precision.** γ from histogram-KL is high-variance; it needs
  large H, many β points, and enough samples per spectrum. Validate the estimator's
  variance (bootstrap the γ fit) before trusting a γ > 2 claim.
- **β window must stay realizable.** Keep away from the broadening edge where the
  finite spectrum + estimator cannot resolve tiny β (consistent with the β_min floor).

## Validation criteria (what "done" looks like)

- emergent β spans a usable interval with quasi-stationary plateau;
- `lambda_ratio` bounded (sandwich holds) so GELR β is trustworthy;
- KL-Fisher `gamma_measured ∈ [2, 3]` with a bootstrap CI that excludes the
  degenerate γ = 2 only if the data genuinely support it;
- front slope = −1/`gamma_measured` with a path-level CI;
- reach (MC) decreasing with β (longer memory at the broadening edge).

Until then, the forced-Pareto front validates the **γ = 2 / slope −1/2** rigorous
case with **reach (MC)** as the genuinely measured axis — which is a clean,
achievable V2 result on its own.
