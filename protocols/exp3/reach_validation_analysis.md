# Saved-validation reach supplement

Declared 26 November 2026, after inspecting the original validation results and the longer-probe development calibration, before collecting extended validation scores. The question is how much the longer probe resolves reach and the paired relative exchange rates on the original frozen networks. The original navigation attainment analysis remains the registered primary evidence.

## Cohort and comparisons

Use the six controls and all 24 paired validation seeds in [the measurement protocol](reach_validation.json). Each endpoint uses the extended probe at the same total fitting budget of 49,152 rows. Match candidate ID, seed and frozen model fingerprint to the original validation record before combining reach scores with its chart-spectrum Fisher stability.

| Role in this supplement | From | To | Reason for inclusion |
|---|---|---|---|
| Main | P1 (`k002_e000`) | P2 (`k002_e001`) | First segment of the registered navigation path |
| Main | P2 (`k002_e001`) | P3 (`k002_e002`) | Second registered path segment, with an open lower rate bound under the original probe |
| Descriptive | P2 (`k002_e001`) | `k001_e000` | Diagonal segment of the previously observed partial validation boundary, whose first segment is P1 to P2 |
| Descriptive | `k001_e000` | `k001_e001` | Wider fixed-drift secant across the intervening fiber control, ending at a control with 12 of 24 original curves right-censored |
| Descriptive | P3 (`k002_e002`) | `k002_e003` | Next measured diffusion setting at the same drift, ending at a control with 15 of 24 original curves right-censored |

Report all five segments regardless of sign, censoring, spectral diagnostics or observed dominance. The three descriptive segments were chosen for this supplement. The endpoint for each main segment is its own paired median rate. Compare the two segments individually.

## Reach and control summaries

Use the mean held-out reconstruction score across the eight streams at each of the twelve target time constants. Interpolate the first crossing of 0.5 linearly in log time constant if the curve passes at the preceding target and never passes again after the crossing. A curve passing through 100,000 contributes a lower bound of 100,000 and an open upper end. A first-target failure keeps its upper bound. A later return above threshold keeps the first prefix bracket without an interpolated point. Unavailable curves keep unknown bounds. Apply these rules again in each resample.

For each control, tabulate original-to-extended crossing status for all 24 paired networks. Include newly identified and newly unresolved crossings, along with separate counts of finite and open upper bounds from each probe's conditional 95% simultaneous score bands. Report nonmonotone curves, missing measurements and spectral family diagnostics. The score bands describe eight test streams conditional on a fitted readout and frozen network. They answer a different question from a population interval on a median rate.

Show the six extended control summaries in a dedicated panel. Compute median bounds across seeds in $x=\log\widehat{\mathcal S}_{\mathrm F,c}$ and $z=\log\log\widehat{\mathcal H}_N$, then exponentiate for the plotted Fisher stability and logarithmic reach. Show unresolved bounds. Use original reach only for labeled instrument comparisons on the same network. The two probes used different histories, warm-ups and evaluation lengths. Keep the registered chart and the fresh mapping cohort in their own panels.

## Paired relative exchange rates

Use the original manuscript's chart-spectrum stability $\widehat{\mathcal S}_{\mathrm F,c}=1/\widehat{\mathcal I}_c$ from the frozen validation origin. For each directed segment $a\to b$ and seed $i$, form $(z_{bi}-z_{ai})/(x_{bi}-x_{ai})$. Given reach-coordinate bounds $[L_a,U_a]$ and $[L_b,U_b]$, the numerator lies in $[L_b-U_a,U_b-L_a]$. Divide by the signed log-stability difference and order the endpoints. An unavailable spectrum or a nonfinite or numerically zero denominator ($|x_b-x_a|\leq10^{-12}$) leaves the rate open in both directions. Retain family-fit flags under the original chart's numerical-resolution rule. Matched-drive spectra belong to the separate instrument diagnostics.

Take the median lower and median upper endpoint over **all 24 seed rates** using the usual even-sample median. Report a point only when both endpoints are finite and coincide to the original numerical tolerance of $10^{-12}$. Report the counts of point-identified, interval-valued and unavailable rates, and the number of valid stability denominators. Keep one-sided and fully open bounds throughout. Alongside each measured rate give the median per-seed finite-window model reference $-\Delta\log\widehat\beta_T/\Delta x$ on the same chart, with unresolved denominators retained.

Use the manuscript's 2,000 nested bootstrap draws and RNG seed 20261427. In each draw resample 24 whole seeds with replacement, jointly across all six controls. For each sampled seed occurrence resample eight whole evaluation-stream indices with replacement, shared across controls and target time constants. Recompute crossings, per-seed rate bounds and the median endpoints. Use the inverse empirical CDF to report the 2.5th percentile of the lower endpoints and the 97.5th percentile of the upper endpoints, including infinities. Reuse the seed draws for the reference. Report these pointwise 95% intervals separately from the median identification bounds. They describe seed and evaluation-stream variability conditional on the saved fits and chart spectra.

An interval wholly below or above zero supports that direction on that segment. An interval including zero leaves the direction unresolved. Preserve any open endpoint even if the sign resolves. A finite descriptive crossing, a negative rate or overlap with the model reference alone cannot establish agreement in magnitude.

The built-in reach-extension report supplies score bands and matched-drive diagnostics. The five-segment publication table and panel require the paired-median analysis above, including the explicit diagonal. Its saved-data inputs are the verified extension score matrices and the original chart records. The reported comparisons can therefore be computed after measurement without rerunning networks.
