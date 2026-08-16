# Experiment 1 Confirmatory Freeze Record

**Status: DEVELOPMENT, NOT FROZEN**
**Protocol version: 9**

This tracked file records only the confirmatory freeze for Experiment 1. The
scientific rationale and complete experimental plan live in the manuscript.
Generated results remain under `results/` and are not copied here or into the
README.

The reduced smoke validates the complete machinery on the truth-known
canonical layer and honest gate behavior on the realistic arm. Its realistic
comparison is expected to remain unresolved and is not evidence for or against
the scientific claim. Scientific calibration, power, and the freeze decision
occur at the publication profile. Power planning is computed and reported only
at the publication profile; non-publication runs suppress `recommended_pairs`
entirely so that no smoke-derived sample size exists to anchor on.

## Fixed Scientific Contrast

- Both strategies select from the same stationary, instrument-valid,
  task-feasible operating domain.
- Fisher-only maximizes measured scalar Fisher information. RSB maximizes reach
  subject to the registered Fisher, directional-steerability, and upper-boundary
  margins.
- Experiment 1 separates passive attenuation from active command authority.
  Fixed-target noise in the declared control coordinate and the canonical
  physical-displacement arm are mechanism demonstrations, not RSB-superiority
  endpoints.
- The common primary arm alternates the commanded fitted tail-exponent law
  between the operating law and a displaced law without physically moving the
  system. Controller-on and controller-off branches start from the same
  checkpoint and use matched stochastic continuations.
- The command is exactly `4 * epsilon_KL` from the operating law in fixed-support
  symmetric KL. It therefore starts outside the command region by a declared
  margin and is approximately two local Fisher radii away.
- The realistic DiagGate + AdamW layer uses a deterministic interior-seeking
  displaced state. Its fixed reference is the symmetric-KL midpoint of the
  registered beta interval `[0.05, 1 - upper_beta_margin]`. The command then
  alternates between that displaced state and the checkpoint's operating law
  for a registered integer number of complete cycles. The target rule uses no
  task or trajectory outcome.
- Independent training seed is the replication unit. Matched trajectories are
  averaged within seed before paired inference. Every path count and every
  pre-command placement failure is reported.

## Primary Causal Estimand

For strategy `s` and controller mode `m` in `{on, off}`, let

```text
L[s,m] = time-normalized AUC of D_sym(p_beta(t), p_command(t))
B[s]   = L[s,off] - L[s,on]
Delta_track = B[RSB] - B[Fisher].
```

Thus `B[s]` is the reduction in continuous command-tracking loss caused by
feedback, and `Delta_track > 0` means that feedback creates a larger tracking
benefit for RSB than for Fisher-only. Spontaneous AdamW relaxation appears in
the off branch and is not credited as controller authority.

The restricted time `Q[s,m]` inside the thresholded command region remains a
supporting endpoint. Its analogous difference-in-differences is reported, but
it is not part of the confirmatory intersection-union test. Command switches,
phase-relative occupancy, and controller energy are also supporting outcomes.
Static first-acquisition and spontaneous-acquisition times are not computed for
the alternating arm because a target return would make those labels ambiguous.

## Confirmatory Decision

The confirmatory claim is one intersection-union test. All four one-sided
conditions must pass:

1. RSB nominal task performance is non-inferior to Fisher-only.
2. The causal continuous-tracking contrast `Delta_track` is positive.
3. RSB controller-on task-performance AUC during command tracking is
   non-inferior to Fisher-only controller-on AUC.
4. RSB controller-on task-performance AUC is non-inferior to its own nominal
   task score.

The proposed full-profile margins are `delta_task = 0.03` for the two
between-strategy task comparisons and `delta_ret = 0.03` for RSB task retention.
Nominal task performance uses every paired finite baseline, whether or not its
command path can be executed. Tracking and command-period task outcomes use
jointly observed controller-on/off command paths. Each endpoint reports its own
numerator and the original planned seed denominator.

The conjunction can pass only if the fixed-denominator evaluation-reliability
gate also passes. The proposed floor is `0.90`, applied separately to paired
nominal baselines, each strategy's and joint technical measurability, each
strategy's and joint placement certification, each strategy's command geometry,
joint command geometry, each strategy's and joint actuator reachability, and
observed paired command endpoints. A surviving complete-case subset cannot
certify the claim.

If the Fisher-only comparator cannot be instantiated at the registered scale,
the prescription-level claim is withheld. The placement failure is reported as
the scientific result for that branch; no easier comparator, replacement seed
cohort, or post-hoc operating point is substituted.

## KL Contract And Scope

The KL tolerance is never calibrated. The reduced-width development smoke uses
`epsilon_KL = 0.02`; the proposed publication-profile value is `0.01`. The
freeze review must ratify or revise the publication value before confirmatory
outcomes are generated.

Law placement uses its own tolerance, `epsilon_place`, distinct from the
maintenance tolerance by design: `epsilon_place` bounds how far a realized
evaluation baseline law may start from its strategy's selected law
(fixed-support symmetric KL), whereas `epsilon_KL` bounds how far a law may
wander during maintenance. Evaluation certification is split accordingly:
`instrument_certified` records baseline health (stationarity, rank, support,
sandwich, clipping), `law_placement_certified` records
`KL(realized, selected) <= epsilon_place`, and the reliability gate consumes
their conjunction. Per-strategy placement-error distributions are reported as
mechanistic outcomes on the fixed denominator. The development smoke uses
`epsilon_place = 0.02`; the freeze review ratifies the publication value as a
decision, not a default, and may set it equal to `epsilon_KL` only explicitly.
The numerical floor-incidence threshold is a separate frozen validity rule; it
cannot be changed after the publication-profile pilot has been inspected.

A baseline law whose snapshot estimates pin at the numerical beta floor beyond
a registered fraction is flagged `law_floor_censored` and is not treated as an
ordinary estimate: such replicas fail validity at selection and evaluation
alike, rather than entering fits or KL comparisons silently.

The primary loss compares fitted fixed-support truncated-Pareto laws. It
certifies tracking of the fitted tail-exponent law, not unrestricted full
spectral shape. Native AdamW full-spectrum KL is reported alongside fitted-law
KL as a diagnostic. Their ratio and signed difference compare non-equivalent
estimators and are not interpreted as an additive decomposition.

Every KL comparison declares both law-estimator classes. Comparisons fail
loudly unless the classes match. In particular, instantaneous-checkpoint versus
pooled-window KL is prohibited.

## Canonical Mechanism Arms

The fixed-target control-noise arm remains a negative control. On finite
support, vanishing pullback can make the Fisher edge passively resistant to
noise transmitted through the same suppressed control channel. A Fisher-only
advantage there is predicted attenuation, not active controllability.

The equal-KL physical-displacement recovery arm is preserved. Its controller-on
comparison displays passive immunity versus active paralysis directly. A
matched controller-off branch supplies the same causal baseline as the
realistic layer while retaining the original mechanism estimand.

## Realistic DiagGate + AdamW Arm

For every technically measurable evaluation checkpoint, the pooled baseline fit
defines an analytic interior-seeking displaced law at exactly
`4 * epsilon_KL`. The command alternates between that law and the checkpoint's
operating law. The network is not injected into either target. It must track
the alternating command through the declared `eta_G` actuator while continuing
end-to-end DiagGate training with AdamW.

Controller-on and controller-off branches clone the same model and complete
AdamW state, active-unit identities, minibatch seeds, and actuator-noise seed.
The off branch disables only feedback actions. The native-AdamW negative
control is open loop in both strategy paths.

Each command block has the registered order

```text
measure previous pooled law -> choose action -> hold through settle updates
-> estimate the next pooled law over a fixed measurement window.
```

The action is therefore evaluated only after the calibrated response time. The
command window is exactly one final baseline native window: duration, retained
late-snapshot offsets, snapshot count, active-unit mask, and pooled-law fit all
match. The same estimator is used across strategies, controller modes, blocks,
and command-cadence calibration. Within-window beta traces, pooled subwindow
fits, trend diagnostics, and estimator-floor incidence are archived. During
cadence calibration they are binding branch-law resolution checks: an
incomplete or nonstationary pooled window, excessive estimator-floor incidence,
or a law outside the registered command interval cannot contribute a response
to the cadence fit. They do not provide a second acceptance route.

Command phase duration is derived at the strategy-blind reference after the
cadence passes. Let `D_ref` be the largest reference-seed log-control distance
needed to realize the registered equal-KL command under the median signed gain
measured at the accepted cadence. For `C` complete cycles, per-action limit
`a_max`, total squared-action budget `E_max`, settle duration `h_set`, and
measurement duration `h_meas`, the phase dwell is

```text
d_set  = ceil(a * h_set / (h_set + h_meas))
d_slew = ceil(D_ref / a_max)
d_E    = ceil(2 * C * D_ref^2 / E_max)
d      = max(1, d_set, d_slew, d_E).
```

The energy term is the Cauchy--Schwarz lower bound for all outward and return
legs. The predicted reference endpoint must also retain the registered actuator
margin. Thus the neutral reference can traverse each phase within actuator
bounds and under both action-rate and total-energy limits, and the horizon
`2 * C * d` contains only complete cycles. Per-strategy phase feasibility is
reported afterward as a diagnostic; it does not retune the strategy-blind
schedule.

Controller gain signs follow the registered componentwise sensitivity table.
For the declared broadening route, the registered sign is
`partial beta / partial log(eta_G) < 0`; command-cadence calibration must confirm
that sign at the operating cadence before any active command path can launch.

Actuator reachability is a pre-command check, not a trajectory outcome. Using
the same registered signed local gain as the controller, both the operating law
and the displaced law must map inside the declared actuator bounds by a fixed
log-coordinate margin for both strategies. Failure suppresses the affected
path, is logged per command, and remains a failure in the planned denominator.

Pre-command stationarity, support, rank, sandwich, and boundary diagnostics are
placement outcomes. Technical measurability, placement certification, command
geometry, and command-cadence readiness are separate fields. Missing paths
remain in the planned denominator and in the reliability gate.

## Strategy-Blind Calibration And Freeze

Before either strategy selector is invoked, the registered operating ladder is
measured and the fixed symmetric-KL midpoint of the registered beta interval is
located in that law-space map. The calibration cell is the adjacent pair of
instrument-valid controls that brackets this fixed law-space midpoint; exact
truncated-Pareto symmetric KL supplies the registered tie-break if more than
one pair brackets it. The geometric control midpoint of that cell is the
noncandidate reference. Failure to find a valid bracket blocks calibration.
The calibration response seed roots are disjoint from task calibration, the
operating-domain map, and evaluation. Neither strategy identity nor any
comparative outcome is available when the reference or schedule is chosen, and
calibration cannot change `epsilon_KL`, task margins, strategy constraints,
command magnitude, command rule, feedback gain, action limits, or energy
budgets.

Passive-noise calibration may set only the native-AdamW audit cadence and
horizon. Command-cadence calibration clones a reference checkpoint into the
two endpoints of the law-space-bracketing cell under common random numbers.
Their geometric midpoint is the noncandidate reference, so the perturbation is
symmetric in log control without an independently tunable step. Settle
candidates are registered as multiples of the linearized actuator relaxation
time `tau_act = w_act / kappa_act`; the two independent long candidates are
exactly `2 * tau_act` and `3 * tau_act`. For every registered settle candidate,
both branches must pass the binding law-resolution checks, settle, and then use
the exact baseline-matched pooled measurement window. The two longest
registered candidates must first
agree pathwise with each other, agree with the externally registered route
sign on the required fraction of paths, and agree in median response within the
registered relative-error tolerance. Only after that independent long-horizon
check may the longest candidate serve as the response reference. The smallest
candidate satisfying the same valid-path, expected-sign, pathwise-sign, and
relative-error thresholds is selected. A weak response, a wrong-signed
response, disagreement between the two long candidates, or the absence of any
admissible cadence blocks the active command arm.

The publication calibration is run at the publication architecture and task.
Calibration data never enter comparative endpoints.

## Development Change Record

Protocol 5 used threshold command-region occupancy as the primary endpoint and
measured the RNN immediately after short action intervals. Development smoke
showed that the threshold endpoint was coarse and that the observed dynamic
response could lag the cross-sectional route gain used by the controller.
Protocol 6 therefore promotes continuous KL tracking loss, adds a blind
step-response cadence calibration, enforces action--settle--measure ordering,
and adds RSB task retention as a fourth safeguard. No confirmatory protocol was
frozen and no publication-profile comparison was run under protocol 5.

Developmental protocol-6 smoke exposed two further design defects. First, its
longest cadence candidate was compared with itself, so the calibration could
not fail at that candidate and never tested the registered route sign. Second,
a static interior command could be acquired by monotone controller-off AdamW
drift, correctly making the causal difference-in-differences unfavorable even
when RSB had lower absolute loss. Protocol 7 requires two mutually consistent,
correctly signed long calibration candidates; blocks the active arm on
calibration failure; preregisters actuator reachability with margin; and uses a
complete-cycle alternating command whose phase duration is tied to the
calibrated settle time. No confirmatory run was performed under protocol 6.

Developmental protocol-7 smoke then showed that the command instrument remained
underdosed and not estimator-matched. Its 60-update command fit was compared
with a 300-update baseline-native target, its free calibration perturbation did
not use the full registered central cell, its longest settle candidate covered
less than half of the actuator's linearized relaxation time, and its fixed
two-block phase could not traverse the declared command under the action and
energy limits. Protocol 8 makes the pooled estimators exact matches, anchors
the calibration branches to the central-cell endpoints, spans two actuator
relaxation times, archives within-window diagnostics, and proves phase
feasibility at the neutral reference from settling, slew, and energy bounds.
It also reports each endpoint's identifiability independently while retaining
the unchanged four-way conjunction. No confirmatory run was performed under
protocol 7.

Developmental protocol-8 smoke then exposed two remaining calibration defects.
The settle responses changed sign through the ladder and the independently
long 3000- and 4000-update responses disagreed, so the corrected convergence
gate refused the cadence. The logged actuator relaxation time showed that the
ladder was still expressed in profile-specific update counts rather than in
the mechanism's own time units. In addition, the control-index central cell
placed the reference near the beta estimator floor, while the fixed command-law
midpoint lay in a different cell. Protocol 9 selects the blind reference by a
pre-selector law-space bracket, registers the settle ladder in actuator
relaxation-time units with an independent `{2 tau_act, 3 tau_act}` long pair,
and makes branch stationarity and estimator resolution binding for cadence
eligibility. The reduced smoke architecture is deliberately unchanged. No
confirmatory run was performed under protocol 8.

A pre-freeze implementation audit of protocol 9 added an explicit
publication-profile power-pilot role, a separate artifact directory, and a
fixed seed namespace disjoint from confirmation. It also made the reviewed
calibration-schedule state a distinct gate from the final preregistration
freeze. These are workflow safeguards: the estimand, four-way IUT, margins, and
scientific thresholds are unchanged, so the protocol version remains 9. No
publication-profile pilot or confirmatory run preceded this correction.

## Pending Freeze

| Quantity | Canonical | DiagGate + AdamW |
|---|---:|---:|
| `epsilon_KL` | PENDING (`0.01` proposed) | PENDING (`0.01` proposed) |
| `epsilon_place` | N/A | PENDING (`0.02` proposed) |
| Maximum law-floor incidence | N/A | PENDING (`0.25` proposed) |
| Passive-noise scale / native cadence | PENDING | PENDING |
| Publication calibration schedule reviewed | PENDING | PENDING |
| Command settle / measurement cadence | analytic / N/A | PENDING |
| Command phase dwell / cycles / horizon | PENDING | PENDING |
| Blind-reference log displacement / phase-feasibility proof | N/A | PENDING |
| Registered route sign / cadence thresholds | N/A | PENDING |
| Actuator bounds / log margin | N/A | PENDING |
| Independent evaluation seed pairs | PENDING | PENDING |
| Pilot / confirmation seed namespaces | FIXED (`+100000000` / base) | FIXED (`+100000000` / base) |
| Task margins (`delta_task`, `delta_ret`) | PENDING | PENDING |
| Command beta interval / midpoint rule | N/A | PENDING (`[0.05, 0.95]` proposed) |
| Evaluation-reliability floor | N/A | PENDING (`0.90` proposed) |
| Freeze commit and date | PENDING | PENDING |

The publication-profile calibration-only run computes no strategy comparison:

```bash
X_CALIBRATION_ONLY=1 ./rst.sh exp1 full
```

After the reviewed calibration values have been entered in `rstlib/profiles.py`
and `calibration_schedule_frozen` has been set to `True`, the named
nonconfirmatory pilot is:

```bash
X_POWER_PILOT=1 ./rst.sh exp1 full
```

It writes to `results/exp1_power_pilot_full/`, sets `confirmatory = false`, and
adds the fixed `power_pilot_seed_offset = 100000000` to every stochastic seed
root. The later confirmatory run uses the unshifted registered roots, so pilot
observations cannot reappear in confirmatory inference. Calibration-only and
power-pilot modes are mutually exclusive.

Power is not inferred from the reduced smoke. The disjoint publication-profile
development pilot estimates the covariance of the four confirmatory contrasts.
The frozen seed count is the
larger of 24 and a 20% inflation of that estimated requirement rounded up to a
multiple of four. Reviewed values must replace every pending entry and be
committed before `preregistration_frozen` is set to `True` in
`rstlib/profiles.py`. The full pipeline enforces this gate.
